#include "profile.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <numbers>

#include "common/common.h"
#include "fem/fem.h"

namespace {

struct Box {
    static constexpr double inf = std::numeric_limits<double>::infinity();
    Point lo = {inf, inf, 0.0};
    Point hi = {-inf, -inf, 0.0};

    void Extend(const Point& p) {
        for (int d = 0; d < 2; ++d) {
            lo[d] = std::min(lo[d], p[d]);
            hi[d] = std::max(hi[d], p[d]);
        }
    }

    bool Contains(const Point& p, double tol) const {
        return p.x >= lo.x - tol && p.x <= hi.x + tol &&
               p.y >= lo.y - tol && p.y <= hi.y + tol;
    }
};

// k-d дерево делит ячейки по центрам их прямоугольников. Границы поддерева
// охватывают ячейки целиком, в том числе пересекающие плоскость разделения.
class CellTree {
    public:
        explicit CellTree(const Mesh& mesh) : mesh(mesh) {
            cells.reserve(mesh.GetNE());
            for (int i = 0; i < mesh.GetNE(); ++i) {
                Cell cell{i, {}};
                for (int v : mesh.GetElement(i).v)
                    cell.box.Extend(mesh.GetVertex(v));
                cells.push_back(cell);
            }
            Build(0, mesh.GetNE());
            const Box& box = Bounds();
            const double extent = std::max(box.hi.x - box.lo.x, box.hi.y - box.lo.y);
            const double coordinate = std::max({std::abs(box.lo.x), std::abs(box.hi.x),
                                                std::abs(box.lo.y), std::abs(box.hi.y)});
            tolerance = std::max(1e-10 * extent, 8.0 * std::numeric_limits<double>::epsilon() * coordinate);
        }

        const Box& Bounds() const { return nodes.front().box; }

        int Find(const Point& p, Transformation& transform, IntegrationPoint& ip) const {
            return FindInNode(0, p, transform, ip);
        }

    private:
        struct Cell {
            int element;
            Box box;
        };
        struct Node {
            Box box;
            int begin;
            int end;
            int left = -1;
            int right = -1;
        };

        int Build(int begin, int end) {
            Node node{{}, begin, end};
            for (int i = begin; i < end; ++i) {
                node.box.Extend(cells[i].box.lo);
                node.box.Extend(cells[i].box.hi);
            }
            const int id = nodes.size();
            nodes.push_back(node);
            if (end - begin <= 8)
                return id;

            const int axis = (node.box.hi.x - node.box.lo.x < node.box.hi.y - node.box.lo.y) ? 1 : 0;
            const int mid = begin + (end - begin) / 2;
            std::nth_element(cells.begin() + begin, cells.begin() + mid, cells.begin() + end,
                             [axis](const Cell& a, const Cell& b) {
                                 const double na = std::lerp(a.box.lo[axis], a.box.hi[axis], 0.5);
                                 const double nb = std::lerp(b.box.lo[axis], b.box.hi[axis], 0.5);
                                 return na == nb ? a.element < b.element : na < nb;
                             });
            const int left = Build(begin, mid);
            const int right = Build(mid, end);
            nodes[id].left = left;
            nodes[id].right = right;
            return id;
        }

        int FindInNode(int id, const Point& p, Transformation& transform, IntegrationPoint& ip) const {
            const Node& node = nodes[id];
            if (!node.box.Contains(p, tolerance))
                return -1;
            if (node.left >= 0) {
                const int left = FindInNode(node.left, p, transform, ip);
                return left >= 0 ? left : FindInNode(node.right, p, transform, ip);
            }

            constexpr double ref_tol = 1e-10;
            for (int i = node.begin; i < node.end; ++i) {
                const Cell& cell = cells[i];
                if (!cell.box.Contains(p, tolerance))
                    continue;
                mesh.GetElementTransformation(cell.element, transform);
                if (!transform.TransformBack(p, ip))
                    continue;
                if (!(ip.x >= -ref_tol && ip.y >= -ref_tol &&
                      ip.x <= 1.0 + ref_tol && ip.y <= 1.0 + ref_tol))
                    continue;
                if (transform.GetGeometry() == Geometry::Triangle && ip.x + ip.y > 1.0 + ref_tol)
                    continue;
                return cell.element;
            }
            return -1;
        }

        const Mesh& mesh;
        std::vector<Cell> cells;
        std::vector<Node> nodes;
        double tolerance = 0.0;
};

std::optional<std::array<double, 2>> IntersectBox(const Box& box, const Point& origin, const Point& direction) {
    double first = -Box::inf, last = Box::inf;
    for (int d = 0; d < 2; ++d) {
        if (direction[d] == 0.0) {
            if (origin[d] < box.lo[d] || origin[d] > box.hi[d])
                return std::nullopt;
            continue;
        }
        double enter = (box.lo[d] - origin[d]) / direction[d];
        double leave = (box.hi[d] - origin[d]) / direction[d];
        if (enter > leave)
            std::swap(enter, leave);
        first = std::max(first, enter);
        last = std::min(last, leave);
    }
    if (first > last)
        return std::nullopt;
    return std::array<double, 2>{first, last};
}

struct Sample {
    double s = 0.0;
    Point p;
    int element = -1;
    std::array<double, 2> u = {};
    StrainStress smoothed;
    StrainStress raw;
};

} // namespace

void SaveLineProfile(const std::string& filename, const Mesh& mesh, const ProfileParam& param, const FemParam& fem,
                     const std::vector<double>& u, const std::vector<double>& strain,
                     const std::vector<double>& stress) {
    const CellTree tree(mesh);
    const Material mat(fem);
    const double angle = std::remainder(param.angle_deg, 360.0) * std::numbers::pi / 180.0;
    Point direction(std::cos(angle), std::sin(angle), 0.0);
    for (int d = 0; d < 2; ++d)
        if (std::abs(direction[d]) < 8.0 * std::numeric_limits<double>::epsilon())
            direction[d] = 0.0;
    const Point origin(param.origin[0], param.origin[1], 0.0);
    const auto range = param.s_range ? param.s_range : IntersectBox(tree.Bounds(), origin, direction);

    int count = 0;
    if (range) {
        if (!std::isfinite((*range)[0]) || !std::isfinite((*range)[1]))
            ComplainAndExit("[profile] s_range: computed bounds are not finite");
        count = (*range)[0] == (*range)[1] ? 1 : param.samples;
    }
    std::vector<Sample> samples(count);
    int inside_count = 0;

    #pragma omp parallel for schedule(static) reduction(+:inside_count) if(count > 32)
    for (int i = 0; i < count; ++i) {
        Sample& sample = samples[i];
        const double fraction = count == 1 ? 0.0 : static_cast<double>(i) / (count - 1);
        sample.s = std::lerp((*range)[0], (*range)[1], fraction);
        sample.p = Point(std::fma(sample.s, direction.x, origin.x),
                         std::fma(sample.s, direction.y, origin.y), 0.0);

        Transformation transform;
        IntegrationPoint ip;
        sample.element = tree.Find(sample.p, transform, ip);
        if (sample.element < 0)
            continue;
        ++inside_count;
        transform.SetIntPoint(ip);
        double shape[Transformation::MAX_NODES];
        transform.CalcShape(shape);
        const Element& e = mesh.GetElement(sample.element);
        for (int a = 0; a < e.size(); ++a) {
            const int v = e[a];
            for (int c = 0; c < 2; ++c)
                sample.u[c] += shape[a] * u[2 * v + c];
            for (int c = 0; c < 3; ++c) {
                sample.smoothed.strain[c] += shape[a] * strain[3 * v + c];
                sample.smoothed.stress[c] += shape[a] * stress[3 * v + c];
            }
        }
        sample.raw = EvaluateElementStrainStress(e, transform, mat, u);
    }

    std::ofstream out(filename);
    if (!out)
        ComplainAndExit(std::format("Cannot open profile file {}", filename));
    out.imbue(std::locale::classic());
    out << std::setprecision(std::numeric_limits<double>::max_digits10)
        << "s,x,y,inside,ux,uy,eps_xx,eps_yy,gamma_xy,sigma_xx,sigma_yy,tau_xy,element"
        << ",raw_eps_xx,raw_eps_yy,raw_gamma_xy,raw_sigma_xx,raw_sigma_yy,raw_tau_xy\n";

    auto write_values = [&](const auto& values, bool inside) {
        for (double value : values)
            out << ',' << (inside ? value : std::numeric_limits<double>::quiet_NaN());
    };
    for (const Sample& sample : samples) {
        const bool inside = sample.element >= 0;
        out << sample.s << ',' << sample.p.x << ',' << sample.p.y << ',' << inside;
        write_values(sample.u, inside);
        write_values(sample.smoothed.strain, inside);
        write_values(sample.smoothed.stress, inside);
        out << ',' << sample.element;
        write_values(sample.raw.strain, inside);
        write_values(sample.raw.stress, inside);
        out << '\n';
    }
    out.close();
    if (!out)
        ComplainAndExit(std::format("Cannot write profile file {}", filename));
    Message(std::format("Saved {} ({} of {} points inside the mesh)\n", filename, inside_count, count));
}
