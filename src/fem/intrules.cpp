#include "intrules.h"

#include <cmath>
#include <map>
#include <mutex>
#include <utility>
#include <algorithm>

namespace {

// Квадратура Гаусса–Лежандра с n точками на [0, 1] точна до степени 2n - 1.
// Многочлен P_n ортогонален всем многочленам степени меньше n на [-1, 1].
// Его корни служат узлами квадратуры. Уточняем их шагом Ньютона t -= P_n(t) / P_n'(t).
void GaussLegendre(int n, std::vector<double>& x, std::vector<double>& w) {
    x.resize(n);
    w.resize(n);
    const double pi = std::acos(-1.0);

    for (int i = 0; i < n; ++i) {
        // При t = cos(theta) угол i-го корня лежит между pi*(i+0.5)/(n+0.5)
        // и pi*(i+1)/(n+0.5), где i начинается с нуля (NIST DLMF 18.16.4).
        // Берем середину интервала по theta и вычисляем ее косинус.
        double t = std::cos(pi * (i + 0.75) / (n + 0.5));
        double dp = 1.0;

        for (int it = 0; it < 100; ++it) {
            // P_n(t) по рекуррентной формуле (k + 1) P_{k+1} = (2k + 1) t P_k - k P_{k-1}, затем P_n'(t)
            double p0 = 1.0, p1 = t;

            for (int k = 2; k <= n; ++k) {
                const double p2 = ((2.0 * k - 1.0) * t * p1 - (k - 1.0) * p0) / k;
                p0 = p1;
                p1 = p2;
            }

            dp = n * (t * p1 - p0) / (t * t - 1.0);

            const double dt = p1 / dp;
            t -= dt;
            
            if (std::abs(dt) < 1e-15)
                break;
        }

        // Переход с [-1, 1] на [0, 1]: x = (1 - t) / 2 (по возрастанию), веса делятся на 2
        x[i] = 0.5 * (1.0 - t);
        w[i] = 1.0 / ((1.0 - t * t) * dp * dp);
    }
}

// Формула Гаусса на [0, 1], точная для степени deg
void Gauss(int deg, std::vector<double>& x, std::vector<double>& w) {
    GaussLegendre(deg / 2 + 1, x, w);
}

} // namespace

const std::vector<IntegrationPoint>& IntRule(Geometry g, int order) {
    static std::map<std::pair<Geometry, int>, std::vector<IntegrationPoint>> cache;

    // Кэш общий для всех потоков (сборка идет параллельно). Ссылки на элементы std::map при вставке
    // не портятся, поэтому блокировка нужна только на время поиска и вставки
    static std::mutex mutex;
    const std::lock_guard<std::mutex> lock(mutex);

    order = std::max(order, 0);
    const auto it = cache.find({g, order});
    if (it != cache.end())
        return it->second;

    std::vector<IntegrationPoint> rule;
    std::vector<double> xu, wu, xv, wv;

    switch (g) {
        case Geometry::Segment:
            Gauss(order, xu, wu);
            for (int i = 0; i < xu.size(); ++i)
                rule.push_back({xu[i], 0.0, 0.0, wu[i]});
            break;

        case Geometry::Quad:
            Gauss(order, xu, wu);
            for (int i = 0; i < xu.size(); ++i)
                for (int j = 0; j < xu.size(); ++j)
                    rule.push_back({xu[i], xu[j], 0.0, wu[i] * wu[j]});
            break;

        case Geometry::Triangle:
            if (order <= 1) {
                rule.push_back({1.0 / 3.0, 1.0 / 3.0, 0.0, 0.5});
                break;
            }

            if (order == 2) {
                constexpr double a = 1.0 / 6.0;
                constexpr double b = 2.0 / 3.0;
                constexpr double weight = 1.0 / 6.0;

                rule = {
                    {a, a, 0.0, weight},
                    {b, a, 0.0, weight},
                    {a, b, 0.0, weight},
                };
                break;
            }
    }

    return cache.emplace(std::make_pair(g, order), std::move(rule)).first->second;
}

IntegrationPoint ReferenceCenter(Geometry g) {
    switch (g) {
        case Geometry::Segment:     return {0.5, 0.0, 0.0, 1.0};
        case Geometry::Triangle:    return {1.0 / 3.0, 1.0 / 3.0, 0.0, 0.5};
        case Geometry::Quad:        return {0.5, 0.5, 0.0, 1.0};
    }
    return {};
}

IntegrationPoint ReferenceNode(Geometry g, int k) {
    // Угловые узлы в порядке VTK
    static const double seg[2][2] = {{0, 0}, {1, 0}};
    static const double tri[3][2] = {{0, 0}, {1, 0}, {0, 1}};
    static const double quad[4][2] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};

    switch (g) {
        case Geometry::Segment:  return {seg[k][0], seg[k][1], 0.0, 0.0};
        case Geometry::Triangle: return {tri[k][0], tri[k][1], 0.0, 0.0};
        case Geometry::Quad:     return {quad[k][0], quad[k][1], 0.0, 0.0};
        default:                 return {};
    }
}
