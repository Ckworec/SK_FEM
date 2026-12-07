#include "mesh.h"

#include <vector>
#include <map>
#include <set>
#include <array>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <format>

#include "common/common.h"
#include "geometry.h"
#include "readers/reader.h"

namespace {

// Ребра элемента по угловым узлам
const std::vector<std::vector<int>>& Edges(Geometry g) {
    static const std::vector<std::vector<int>> seg = {{0, 1}};
    static const std::vector<std::vector<int>> tri = {{0, 1}, {1, 2}, {2, 0}};
    static const std::vector<std::vector<int>> quad = {{0, 1}, {1, 2}, {2, 3}, {3, 0}};
    switch (g) {
        case Geometry::Segment:     return seg;
        case Geometry::Triangle:    return tri;
        case Geometry::Quad:        return quad;
    }
    return seg;
}

// Тип ячейки VTK по форме и числу узлов
// Имя массива для VTK legacy: имя читается до пробела, поэтому пробел, %, " и все байты вне печатного ASCII
// (в том числе UTF-8 кириллицы) кодируются как %XX - так пишет и читает сам VTK (vtkDataWriter::EncodeString,
// vtkDataReader::DecodeString), в ParaView имя показывается исходным
std::string VtkName(const std::string& name) {
    static const char hex[] = "0123456789ABCDEF";
    std::string out;
    for (unsigned char ch : name) {
        if (ch > ' ' && ch < 127 && ch != '%' && ch != '"') {
            out += static_cast<char>(ch);
        } else {
            out += '%';
            out += hex[ch >> 4];
            out += hex[ch & 15];
        }
    }
    return out;
}

int VtkType(const Element& e) {
    switch (e.geom) {
        case Geometry::Segment:     return 3;     // VTK_LINE
        case Geometry::Triangle:    return 5;     // VTK_TRIANGLE
        case Geometry::Quad:        return 9;     // VTK_QUAD
    }
    return 0;
}

// Отсортированные угловые узлы стороны - ключ для сравнения сторон разных элементов
std::vector<int> FacetKey(const Element& e, const std::vector<int>& local) {
    std::vector<int> key;
    for (int k : local)
        key.push_back(e[k]);
    std::sort(key.begin(), key.end());
    return key;
}

// ---------- Генератор треугольной сетки ----------

// Ориентированное ребро a -> b; во фронте неразбитая область слева от него.
// attr, value - граничное условие и его значение (для ребер исходной границы), внутренние ребра - Attr::INNER
struct FrontEdge {
    int a;
    int b;
    int attr;
    std::array<double, 2> value;
};

struct BoundaryNodeData {
    std::array<bool, 2> fixed{};
    std::array<double, 2> displacement{};
    std::array<double, 2> traction{};
};

// Генератор треугольной сетки в плоскости z = const продвигающимся фронтом
class Triangulator {
    public:
        // Упорядочивает контуры границы и заполняет по ним фронт
        Triangulator(Boundary boundary, const MeshParam& param);

        // Строит сетку, исправляет ее (если param.fix) и возвращает
        Mesh Run();

    private:
        // Исправление сетки
        int FlipEdges();
        void RemoveUnusedVertices();
        void Smooth(int iterations);

        // Продвигающийся фронт
        void AddFrontEdge(int a, int b, int attr = Attr::INNER, std::array<double, 2> value = {0.0, 0.0});
        void RemoveFrontEdge(int idx);
        void AdvanceFront();
        bool TryAdvance(int idx);
        bool IsValidTriangle(int a, int b, int c, const Point& pc) const;

        // Поле размеров: размер элемента = наименьший target_size среди его вершин
        void InitTargetSizes();
        void RefineBoundary();
        void ApplyVertexConditions(Mesh& mesh) const;
        double SizeAt(const Point& p) const;

        std::vector<FrontEdge> front;   // ориентированные ребра фронта, неразбитая область слева
        std::vector<FrontEdge> bnd;     // граничные ребра после разбиения границы, с граничными условиями
        int n_boundary = 0;             // граничные вершины - первые n_boundary в verts
        double z0 = 0.0;                // плоскость сетки

        std::vector<Vertex> verts;
        std::vector<BoundaryNodeData> node_data;
        std::vector<NodeRestraint> point_restraints;
        std::vector<std::array<int, 3>> tris;   // треугольники, вершины против часовой

        int space_dim;
        MeshParam param;
};

Triangulator::Triangulator(Boundary boundary, const MeshParam& param)
    : verts(std::move(boundary.verts)), point_restraints(std::move(boundary.point_restraints)),
      space_dim(boundary.space_dim), param(param) {
    const std::vector<Element>& edges = boundary.edges;
    const int n = verts.size();

    if (n < 3)
        ComplainAndExit("Boundary must have at least 3 vertices");
    for (const NodeRestraint& restraint : point_restraints)
        if (restraint.v < 0 || restraint.v >= n)
            ComplainAndExit("Point restraint references an invalid boundary vertex");

    if (!boundary.vertex_conditions.empty()) {
        if (boundary.vertex_conditions.size() != verts.size())
            ComplainAndExit("Expected one boundary condition per vertex");
        node_data.resize(n);
        for (int v = 0; v < n; ++v) {
            const auto& [attr, value] = boundary.vertex_conditions[v];
            BoundaryNodeData& data = node_data[v];
            const bool fixed = attr == Attr::DIRICHLET || attr == Attr::FIXED;
            data.fixed = {fixed || attr == Attr::FIXED_X, fixed || attr == Attr::FIXED_Y};
            if (attr == Attr::DIRICHLET)
                data.displacement = value;
            if (attr == Attr::NEUMANN || attr == Attr::INNER)
                data.traction = value;
        }
    }

    for (const Element& e : edges) {
        if (e.geom != Geometry::Segment || e.size() != 2)
            ComplainAndExit("Boundary edges must be linear segments");
        if (e[0] < 0 || e[0] >= n || e[1] < 0 || e[1] >= n || e[0] == e[1])
            ComplainAndExit(std::format("Invalid boundary edge {} - {} ({} vertices)", e[0], e[1], n));
    }

    double extent = 0.0;
    for (const Vertex& v : verts)
        extent = std::max({extent, std::abs(v.x - verts[0].x), std::abs(v.y - verts[0].y)});

    z0 = verts[0].z;
    for (const Vertex& v : verts)
        if (std::abs(v.z - z0) > 1e-9 * extent)
            ComplainAndExit("Boundary is not planar (z differs between vertices): curved surfaces are not supported yet");

    for (Vertex& v : verts)
        v.marker = 1;

    // Строим таблицу соседей для каждой вершины и номера ребер, ведущих к соседям
    // На данный момент у нас есть только граница => у каждой вершины 2 соседа и 2 инцендентных ребра
    std::vector<std::array<int, 2>> adj(n, {-1, -1});
    std::vector<std::array<int, 2>> adj_edge(n, {-1, -1});

    auto add = [&](int u, int w, int e) {
        const int slot = adj[u][0] == -1 ? 0 : adj[u][1] == -1 ? 1 : -1;
        if (slot < 0)
            ComplainAndExit("Vertex with more than 2 boundary edges");

        adj[u][slot] = w;
        adj_edge[u][slot] = e;
    };

    for (int e = 0; e < edges.size(); ++e) {
        add(edges[e][0], edges[e][1], e);
        add(edges[e][1], edges[e][0], e);
    }

    // Обходим контуры: вершины в порядке обхода, условие и его значение на ребре k -> k + 1 контура
    struct Loop {
        std::vector<int> v;
        std::vector<int> attr;
        std::vector<std::array<double, 2>> value;
        double area = 0.0;
    };
    std::vector<Loop> loops;
    std::vector<char> visited(n, 0);

    for (int start = 0; start < n; ++start) {
        if (visited[start])
            continue;

        Loop loop;
        int prev = -1, cur = start;

        do {
            if (adj[cur][1] == -1)
                ComplainAndExit("Open boundary");

            visited[cur] = 1;
            loop.v.push_back(cur);

            const int slot = (adj[cur][0] != prev) ? 0 : 1;
            const Element& edge = edges[adj_edge[cur][slot]];
            loop.attr.push_back(edge.attr == Attr::INNER ? Attr::DEFAULT_BOUNDARY : edge.attr);
            loop.value.push_back(edge.value);

            prev = cur;
            cur = adj[cur][slot];
        } while (cur != start && loop.v.size() <= n);

        if (cur != start)
            ComplainAndExit("Boundary is not a set of closed loops");

        // Площадь по формуле шнурков в координатах относительно первой вершины.
        const int m = loop.v.size();
        const Point& origin = verts[loop.v.front()];
        for (int j = 0; j < m; ++j) {
            const Vertex& p = verts[loop.v[j]];
            const Vertex& q = verts[loop.v[(j + 1) % m]];
            loop.area += Orient(origin, p, q);
        }
        loop.area /= 2.0;

        if (std::abs(loop.area) < 1e-10)
            ComplainAndExit("0 area");

        loops.push_back(std::move(loop));
    }

    // Внешний контур - с наибольшей площадью
    int outer = 0;
    for (int i = 1; i < loops.size(); ++i)
        if (std::abs(loops[i].area) > std::abs(loops[outer].area))
            outer = i;

    // Для внешней границы задаем обход против часовой стрелке, для внутренних границ - по часовой стрелки.
    // Вершины не переставляем, а при неправильном обходе разворачиваем ребра фронта
    for (int i = 0; i < loops.size(); ++i) {
        const Loop& loop = loops[i];
        const int m = loop.v.size();
        const bool reversed = (loop.area < 0.0 && i == outer) || (loop.area > 0.0 && i != outer);

        for (int k = 0; k < m; ++k) {
            const int a = loop.v[k], b = loop.v[(k + 1) % m];
            if (reversed)
                AddFrontEdge(b, a, loop.attr[k], loop.value[k]);
            else
                AddFrontEdge(a, b, loop.attr[k], loop.value[k]);
        }
    }
}

Mesh Triangulator::Run() {
    AdvanceFront();

    // Удаляем вершины, которые не входят ни в один треугольник
    RemoveUnusedVertices();

    if (param.fix) {
        Message("Mesh fix:\n");

        // Чередуем перебросы ребер и сглаживание, пока перебросы что-то меняют
        int total_flips = 0;
        for (int round = 0; round < 10; ++round) {
            // Перебрасываем рёбра
            const int flips = FlipEdges();
            total_flips += flips;

            // Сдвигаем узлы в ЦМ его соседей
            Smooth(param.smooth_iterations);

            if (flips == 0)
                break;
        }

        Message(std::format("  edge flips: {}\n", total_flips));
    }

    Mesh mesh(2, space_dim);
    for (const Vertex& v : verts)
        mesh.AddVertex(v);
    for (const auto& t : tris)
        mesh.AddElement(Element(Geometry::Triangle, {t[0], t[1], t[2]}));
    for (const FrontEdge& e : bnd)
        mesh.AddBdrElement(Element(Geometry::Segment, {e.a, e.b}, e.attr, e.value));
    if (!node_data.empty())
        ApplyVertexConditions(mesh);
    for (const NodeRestraint& restraint : point_restraints)
        mesh.AddNodeRestraint(restraint);

    return mesh;
}

void Triangulator::ApplyVertexConditions(Mesh& mesh) const {
    std::vector<std::array<double, 2>> forces(node_data.size());
    for (const FrontEdge& e : bnd) {
        const double factor = std::sqrt(d2(verts[e.a], verts[e.b])) / 6.0;
        for (int c = 0; c < 2; ++c) {
            const double ta = node_data[e.a].traction[c];
            const double tb = node_data[e.b].traction[c];
            // Интегралы N_a t и N_b t на линейном ребре с линейной нагрузкой t.
            forces[e.a][c] += factor * (2.0 * ta + tb);
            forces[e.b][c] += factor * (ta + 2.0 * tb);
        }
    }
    for (int v = 0; v < node_data.size(); ++v) {
        const BoundaryNodeData& data = node_data[v];
        if (data.fixed[0] || data.fixed[1])
            mesh.AddNodeRestraint({v, data.fixed, data.displacement});
        if (forces[v][0] != 0.0 || forces[v][1] != 0.0)
            mesh.AddNodeForce({v, forces[v]});
    }
}

// Добавляет ориентированное ребро a->b во фронт. Если во фронте уже есть
// встречное ребро b->a, то оба ребра закрыты треугольниками и взаимно уничтожаются.
// attr, value - граничное условие и его значение (для ребер исходной границы), внутренние ребра - Attr::INNER
void Triangulator::AddFrontEdge(int a, int b, int attr, std::array<double, 2> value) {
    for (int i = 0; i < front.size(); ++i) {
        if (front[i].a == b && front[i].b == a) {
            RemoveFrontEdge(i);
            return;
        }
    }

    front.push_back({a, b, attr, value});
}

void Triangulator::RemoveFrontEdge(int idx) {
    front[idx] = front.back();
    front.pop_back();
}

// Проверяет, можно ли построить треугольник (a, b, c) на ребре фронта a->b.
// c - индекс существующей вершины или -1 для новой точки pc
bool Triangulator::IsValidTriangle(int a, int b, int c, const Point& pc) const {
    const Point& A = verts[a];
    const Point& B = verts[b];

    // Треугольник должен лежать слева от a->b и не быть вырожденным
    // Orient - векторное произведение AB * AC (> 0 если C лежит слева от AB),
    // если Orient(A, B, pc) <= 0.0, то треугольник вырожденный или лежит справа от a->b
    // Ограничение не просто < 0.0 т.к. мог бы пройти треугольник с очень маленькой площадью
    if (Orient(A, B, pc) <= 1e-10 * d2(A, B))
        return false;

    const double tol = 1e-6 * std::sqrt(d2(A, B));

    for (const FrontEdge& e : front) {
        // Треугольник (a, b, c) ориентирован против часовой стрелки,
        // его стороны — a→b, b→c, c→a. Значит, он лежит справа от направления a→c.
        // Если во фронте уже есть ребро a→c, то непокрытая область у него слева,
        // а справа уже стоят треугольники. Новый треугольник лёг бы поверх них.
        if (c >= 0 && ((e.a == a && e.b == c) || (e.a == c && e.b == b)))
            return false;

        const Point& P = verts[e.a];
        const Point& Q = verts[e.b];

        // Новые стороны a->c и c->b не должны пересекать фронт.
        // Сторона a–b уже есть, а стороны a–c и c–b появятся.
        // Ни одна из них не должна пересекать ни одно ребро фронта, иначе треугольник вылезет за фронт.
        // BoxesOverlap проверяет, пересекаются ли габаритные прямоугольники отрезков a–c и P–Q,
        // а SegmentsIntersect проверяет при помощи векторного произведения, пересекаются ли сами отрезки.
        // Двойная проверка нужна на случай, когда оба отрезка лежат на одной прямой (в этом случае 0.0 * 0.0 <= 0.0)
        // А прямоугольники проходят эту проверку, но не проходят некоторые другие
        // Сначала проверяем сторону a->c, потом c->b
        if (e.a != a && e.b != a && e.a != c && e.b != c && BoxesOverlap(A, pc, P, Q) && SegmentsIntersect(A, pc, P, Q))
            return false;

        if (e.a != b && e.b != b && e.a != c && e.b != c && BoxesOverlap(pc, B, P, Q) && SegmentsIntersect(pc, B, P, Q))
            return false;

        // Внутри треугольника не должно быть вершин фронта
        // Такая проверка нужна, чтобы маленькая дыра не оказалась внутри большого треугольника
        if (e.a != a && e.a != b && e.a != c && InTriangle(A, B, pc, P))
            return false;

        // Вершина фронта не должна лежать на новых сторонах, иначе остается петля нулевой площади
        // Пусть во фронте есть рёбра c→P и P→a, и точка P лежит ровно на отрезке a–c
        //    c
        //    |\ 
        //    P \ 
        //    |  \ 
        //    a---b
        // Пересечение не сработает: оба ребра содержат a или c и пропускаются.
        // InTriangle не сработает: P не строго внутри, а на границе.
        // Треугольник был бы построен, и во фронт добавилось бы a→c.
        // Остался бы контур a→c→P→a из трёх точек на одной прямой.
        // Его площадь нулевая, ни один нормальный треугольник в него не встанет,
        // и алгоритм на нём застрянет.
        if (e.a != a && e.a != b && e.a != c && (DistPointSegment(P, A, pc) < tol || DistPointSegment(P, pc, B) < tol))
            return false;
    }

    return true;
}

// Пытается построить треугольник на ребре фронта с индексом idx
bool Triangulator::TryAdvance(int idx) {
    const int a = front[idx].a;
    const int b = front[idx].b;
    const Vertex A = verts[a];
    const Vertex B = verts[b];
    const double L = std::sqrt(d2(A, B));

    // Идеальная точка для размера h: на нормали к ребру, внутрь области (влево).
    // Скачок размера относительно текущего ребра ограничен
    // Берем единичный вектор, перпендикулярный ребру влево
    const double nx = -(B.y - A.y) / L;
    const double ny = (B.x - A.x) / L;

    // Возвращает точку, которая дежит на серединном перпендикуляре к ребру
    // и удовлетворяет условию размера h (с учетом ограничений на скачок размера)
    auto ideal_point = [&](double h) {
        const double hc = std::max(0.6 * L, std::min(1.5 * L, h));
        const double height = std::sqrt(hc * hc - 0.25 * L * L); // длина высоты к ребру
        return Vertex(0.5 * (A.x + B.x) + nx * height, 0.5 * (A.y + B.y) + ny * height, z0, 0.0, 0);
    };

    // Размер элемента определяется наименьшим target_size среди его вершин:
    // сначала по концам ребра, затем с учетом размера в самой новой точке
    double h = std::min(A.target_size, B.target_size);
    Vertex P = ideal_point(h);

    const double h_p = SizeAt(P);
    if (h_p < h) {
        h = h_p;
        P = ideal_point(h);
    }

    P.target_size = SizeAt(P);
    const double hc = std::max(0.6 * L, std::min(1.5 * L, h));

    // Уникальные вершины фронта (можем брать только е.а, т.к. фронт замкнут)
    std::vector<int> fv;
    std::vector<char> seen(verts.size(), 0);
    for (const FrontEdge& e : front) {
        if (!seen[e.a]) {
            seen[e.a] = 1;
            fv.push_back(e.a);
        }
    }

    // Новая точка допустима, если она не слишком близко к фронту
    // Проверяем близка ли новая точка к какой либо вершине или ребру фронта
    // Если да, то точка плохая; если нет, то ок
    bool p_ok = true;
    for (int i = 0; i < front.size() && p_ok; ++i) {
        if (i == idx)
            continue;

        const Point& Q1 = verts[front[i].a];
        const Point& Q2 = verts[front[i].b];

        if (d2(P, Q1) < 0.36 * hc * hc || DistPointSegment(P, Q1, Q2) < 0.4 * hc)
            p_ok = false;
    }

    //
    auto commit = [&](int c) {
        if (c < 0) {
            verts.push_back(P);
            c = verts.size() - 1;
        }

        tris.push_back({a, b, c});

        RemoveFrontEdge(idx);
        AddFrontEdge(a, c);
        AddFrontEdge(c, b);
    };

    // 1) Новая точка, если она хорошо отделена от фронта
    // Если все проверки прошли, то можно строить треугольник с новой точкой
    if (p_ok && IsValidTriangle(a, b, -1, P)) {
        commit(-1);
        return true;
    }

    // 2) Существующие вершины фронта рядом (расстояние < hc) с идеальной точкой
    // Находим все точки, которые лежат в окрестности hc от идеальной точки
    // и все остальные, которые в целом подходят (не вершины исходного ребра, лежат слева от ребра)
    std::vector<int> nearby, others;
    for (int v : fv) {
        if (v == a || v == b || Orient(A, B, verts[v]) <= 0.0)
            continue;

        if (d2(verts[v], P) < hc * hc)
            nearby.push_back(v);
        else
            others.push_back(v);
    }

    // Сортируем по расстоянию до идеальной точки, чтобы сначала проверить ближайшие
    std::sort(nearby.begin(), nearby.end(), [&](int u, int w) {
        return d2(verts[u], P) < d2(verts[w], P);
    });

    // Находим первую ближайшую вершину, которая подходит для построения треугольника
    // и строим треугольник с ней
    for (int v : nearby) {
        if (IsValidTriangle(a, b, v, verts[v])) {
            commit(v);
            return true;
        }
    }

    // 3) Запасной вариант: любая видимая вершина фронта
    // Сортируем по качеству треугольника (чем выше качество, тем лучше)
    std::sort(others.begin(), others.end(), [&](int u, int w) {
        return Quality(A, B, verts[u]) > Quality(A, B, verts[w]);
    });

    // Строим треугольник с лучшим качеством, если он подходит
    // (не пересекает фронт, не содержит вершин фронта внутри)
    for (int v : others) {
        if (IsValidTriangle(a, b, v, verts[v])) {
            commit(v);
            return true;
        }
    }

    // Если все варианты не прошли, то треугольник на этом ребре фронта построить нельзя (на данный момент)
    return false;
}

// Граничным вершинам без заданного размера (target_size <= 0) назначает размер,
// интерполированный по вершинам с заданным размером (веса 1/d^2).
// Если размер не задан ни у одной вершины - среднюю длину двух граничных ребер вершины
void Triangulator::InitTargetSizes() {
    n_boundary = verts.size();

    std::vector<int> given;
    for (int i = 0; i < n_boundary; ++i)
        if (verts[i].target_size > 0.0)
            given.push_back(i);

    // Если у всех вершин есть target_size - ничего не делаем
    if (given.size() == n_boundary)
        return;

    // Если у некоторых вершин есть target_size - интерполируем по ним
    // Сначала считаем все размеры, потом записываем, чтобы новые значения не участвовали в интерполяции
    if (!given.empty()) {
        std::vector<double> sizes(n_boundary);
        for (int i = 0; i < n_boundary; ++i) {
            if (verts[i].target_size > 0.0)
                continue;

            sizes[i] = SizeAt(verts[i]);
        }

        for (int i = 0; i < n_boundary; ++i)
            if (verts[i].target_size <= 0.0)
                verts[i].target_size = sizes[i];

        return;
    }

    // Если у всех вершин нет target_size, то задаем среднюю длину двух граничных ребер вершины
    std::vector<double> len_sum(n_boundary, 0.0);
    std::vector<int> len_cnt(n_boundary, 0);

    for (const FrontEdge& e : front) {
        const double l = std::sqrt(d2(verts[e.a], verts[e.b]));
        len_sum[e.a] += l;
        len_sum[e.b] += l;
        ++len_cnt[e.a];
        ++len_cnt[e.b];
    }

    for (int i = 0; i < n_boundary; ++i)
        if (len_cnt[i] > 0)
            verts[i].target_size = len_sum[i] / len_cnt[i];
}

// Делит граничные ребра под target_size: вдоль ребра размер меняется линейно t(s) = target_size.a + k * s
// (s - расстояние от начала ребра, k = (t_s.b - t_s.a) / L, где L - длина ребра),
// число отрезков = ∫ ds / t(s), точки ставятся через равные приращения этого ∫,
// поэтому у вершины с меньшим размером отрезки мельче. Исходные вершины сохраняются,
// куски ребра наследуют его граничное условие и значение
void Triangulator::RefineBoundary() {
    std::vector<FrontEdge> old_front;
    old_front.swap(front);

    for (const FrontEdge& e : old_front) {
        const Vertex A = verts[e.a];
        const Vertex B = verts[e.b];
        const double L = std::sqrt(d2(A, B)); // длина ребра
        const double ta = A.target_size; // target_size в начале ребра
        const double k = (B.target_size - ta) / L; // на сколько должен меняться target_size за единицу длины
        const bool linear = std::abs(k) < 1e-12; // если target_size почти не меняется - делаем равные отрезки

        // Пусть target_size(s) — это скорость, с которой вы идёте вдоль ребра.
        // Тогда ∫ ds / target_size(s) — это время в пути (путь, делённый на скорость, сложенный по участкам).
        // Если ставить флажок каждую секунду, то там, где вы шли медленно, флажки окажутся близко друг к другу, а где быстро — далеко.
        // Если target_size ~ const, то ∫ ds / target_size = L / target_size, и флажки ставятся через равные отрезки.
        // Если target_size != const, то ∫ ds / target_size(s) from 0 to L = (1/k) * ln(target_size(L) / target_size.a).
        // n - число отрезков
        const double I = linear ? L / ta : std::log(B.target_size / ta) / k;
        const int n = std::max(1, (int)std::round(I));

        int prev = e.a;
        for (int j = 1; j < n; ++j) {
            // Пусть F(s) = (1/k) · ln(1 + k·s / a) - интеграл ∫ ds / target_size(s) from 0 to s.
            // Точку номер j ставим там, где счётчик дошёл до j · I / n.
            // Для этого уравнение F(s) = φ нужно решить относительно s: s = a · (e^(k·φ) − 1) / k
            const double phi = I * j / n;
            const double s = linear ? ta * phi : ta * (std::exp(k * phi) - 1.0) / k;
            const double t = s / L;

            verts.emplace_back(A.x + (B.x - A.x) * t, A.y + (B.y - A.y) * t, A.z + (B.z - A.z) * t, ta + k * s, 1);
            if (!node_data.empty()) {
                const BoundaryNodeData& a = node_data[e.a];
                const BoundaryNodeData& b = node_data[e.b];
                BoundaryNodeData data;
                for (int c = 0; c < 2; ++c) {
                    data.fixed[c] = a.fixed[c] && b.fixed[c];
                    if (data.fixed[c])
                        data.displacement[c] = std::lerp(a.displacement[c], b.displacement[c], t);
                    data.traction[c] = std::lerp(a.traction[c], b.traction[c], t);
                }
                node_data.push_back(data);
            }
            AddFrontEdge(prev, verts.size() - 1, e.attr, e.value);
            prev = verts.size() - 1;
        }

        AddFrontEdge(prev, e.b, e.attr, e.value);
    }

    n_boundary = verts.size();
}

// Желаемый размер в произвольной точке: интерполяция target_size граничных вершин с весами 1/d^2.
// Вершины без размера (target_size <= 0) не учитываются
double Triangulator::SizeAt(const Point& p) const {
    double w_sum = 0.0, h_sum = 0.0;

    for (int i = 0; i < n_boundary; ++i) {
        if (verts[i].target_size <= 0.0)
            continue;

        const double dd = d2(p, verts[i]);
        if (dd < 1e-24)
            return verts[i].target_size;

        const double w = 1.0 / dd;
        w_sum += w;
        h_sum += w * verts[i].target_size;
    }

    return h_sum / w_sum;
}

// Основной цикл: пока фронт не пуст, строим треугольник на самом коротком ребре
void Triangulator::AdvanceFront() {
    InitTargetSizes();
    RefineBoundary();

    // После разбиения фронт - это граница сетки
    bnd = front;

    while (!front.empty()) {
        std::vector<int> order(front.size());
        for (int i = 0; i < order.size(); ++i)
            order[i] = i;

        // Сортируем индексы ребер по размеру
        std::sort(order.begin(), order.end(), [&](int i, int j) {
            return d2(verts[front[i].a], verts[front[i].b]) < d2(verts[front[j].a], verts[front[j].b]);
        });

        // Если на самом коротком ребре треугольник не строится - пробуем следующие
        bool advanced = false;
        for (int idx : order) {
            if (TryAdvance(idx)) {
                advanced = true;
                break;
            }
        }

        if (!advanced)
            ComplainAndExit("Advancing front got stuck");
    }
}

// Лапласово сглаживание внутренних вершин: вершина сдвигается в центр масс соседей,
// если при этом ни один инцидентный треугольник не выворачивается
void Triangulator::Smooth(int iterations) {
    const int n = verts.size();

    // Строим список соседей для каждой вершины. Внутреннее ребро u-w треугольники с двух сторон
    // обходят в разных направлениях (u->w и w->u), поэтому у внутренней вершины каждый сосед
    // записывается ровно один раз. У граничных вершин список неполный, но их и не двигаем
    std::vector<std::vector<int>> nb(n);
    for (const auto& t : tris)
        for (int k = 0; k < 3; ++k)
            nb[t[k]].push_back(t[(k + 1) % 3]);

    // Строим список треугольников для каждой вершины
    std::vector<std::vector<int>> vf(n);
    for (int f = 0; f < tris.size(); ++f)
        for (int v : tris[f])
            vf[v].push_back(f);

    // Все вершины проходятся iterations раз. Одного прохода обычно мало:
    // сдвинулась вершина, изменились центры её соседей, им тоже надо сдвинуться, и так далее.
    for (int it = 0; it < iterations; ++it) {
        for (int v = 0; v < n; ++v) {
            // marker != 0 (-> == 1) - граничная вершина, ее сдвиг - изменение формы области
            // второе условие - защита от деления на 0
            if (verts[v].marker != 0 || nb[v].empty())
                continue;

            // Считаем ЦМ соседей
            double x = 0.0, y = 0.0;
            for (int u : nb[v]) {
                x += verts[u].x;
                y += verts[u].y;
            }

            // Сдвигаем вершину в ЦМ соседей
            const Vertex old = verts[v];
            verts[v].x = x / nb[v].size();
            verts[v].y = y / nb[v].size();

            // Проверяем, не выворачиваются ли инцидентные треугольники
            for (int f : vf[v]) {
                const auto& t = tris[f];
                if (Orient(verts[t[0]], verts[t[1]], verts[t[2]]) <= 0.0) {
                    verts[v] = old;
                    break;
                }
            }
        }
    }
}

// Два треугольника с общим ребром вместе образуют четырёхугольник.
// Его можно разрезать на два треугольника двумя способами,
// по одной или по другой диагонали
//     p                        p
//    /|\                      / \ 
//   / | \                    /   \ 
//  /  |  \                  /     \ 
// u   |   v                u-------v
//  \  |  /                  \     /
//   \ | /                    \   /
//    \|/                      \ /
//     q                        q
int Triangulator::FlipEdges() {
    // Строим карту соответствий ребро -> треугольники, чтобы быстро находить соседние треугольники
    std::map<std::pair<int, int>, std::vector<int>> edge_faces;
    for (int f = 0; f < tris.size(); ++f) {
        const auto& t = tris[f];
        for (int k = 0; k < 3; ++k)
            edge_faces[{std::min(t[k], t[(k + 1) % 3]), std::max(t[k], t[(k + 1) % 3])}].push_back(f);
    }

    // Треугольник f (против часовой) содержит ребро x-y: возвращает его как u->v и третью вершину p
    auto orient_face = [&](int f, int x, int y, int& u, int& v, int& p) {
        const auto& t = tris[f];
        for (int k = 0; k < 3; ++k) {
            if ((t[k] == x && t[(k + 1) % 3] == y) || (t[k] == y && t[(k + 1) % 3] == x)) {
                u = t[k];
                v = t[(k + 1) % 3];
                p = t[(k + 2) % 3];
                return;
            }
        }
    };

    // За один проход каждый треугольник участвует не более чем в одном перебросе
    // После переброса треугольники f1 и f2 меняются,
    // но карта edge_faces об этом не знает.
    // Другие рёбра этих треугольников указывали бы в карте на устаревшие данные
    std::vector<char> touched(tris.size(), 0);
    int flips = 0;

    for (const auto& ef : edge_faces) {
        // Если ребро принадлежит не двум треугольникам, то оно граничное и его не трогаем
        if (ef.second.size() != 2)
            continue;

        // Проверяем менялись ли уже треугольники f1 и f2 в этом проходе
        const int f1 = ef.second[0];
        const int f2 = ef.second[1];
        if (touched[f1] || touched[f2])
            continue;

        // f1 = (u, v, p), f2 = (v, u, q); четырехугольник u-q-v-p
        int u = -1, v = -1, p = -1, u2 = -1, v2 = -1, q = -1;
        orient_face(f1, ef.first.first, ef.first.second, u, v, p);
        orient_face(f2, ef.first.first, ef.first.second, v2, u2, q);

        const Point& U = verts[u];
        const Point& V = verts[v];
        const Point& P = verts[p];
        const Point& Q = verts[q];

        // После переброса: (p, u, q) и (q, v, p). Оба должны быть положительно ориентированы
        // Если четырёхугольник невыпуклый, новая диагональ p–q проходит снаружи, и один из треугольников вывернется
        if (Orient(P, U, Q) <= 0.0 || Orient(Q, V, P) <= 0.0)
            continue;

        // Проверяем стоит ли перебрасывать, улучшиться ли качество
        const double q_old = std::min(Quality(U, V, P), Quality(V, U, Q));
        const double q_new = std::min(Quality(P, U, Q), Quality(Q, V, P));

        // Если улучшение существенное, то перебрасываем
        if (q_new > q_old + 1e-3) {
            tris[f1] = {p, u, q};
            tris[f2] = {q, v, p};
            touched[f1] = touched[f2] = 1;
            ++flips;
        }
    }

    return flips;
}

// Удаляет вершины, не входящие ни в один треугольник, и перенумеровывает остальные
void Triangulator::RemoveUnusedVertices() {
    std::vector<int> new_index(verts.size(), -1);
    // Сначала помечаем вершины, которые входят хотя бы в один треугольник
    for (const auto& t : tris)
        for (int v : t)
            new_index[v] = 0;

    int cnt = 0;

    // Сдвигаем используемые вершины в начало и перенумеровываем их
    for (int i = 0; i < verts.size(); ++i) {
        if (new_index[i] < 0)
            continue;

        new_index[i] = cnt;
        verts[cnt] = verts[i];
        if (i < node_data.size())
            node_data[cnt] = node_data[i];
        ++cnt;
    }

    // Если все вершины используются, то ничего не делаем
    if (cnt == verts.size())
        return;

    // Выводим информацию о том, сколько вершин было удалено
    Message(std::format("  Removed unused vertices: {}\n", verts.size() - cnt));

    // Уменьшаем размер массива вершин
    verts.resize(cnt);
    if (!node_data.empty())
        node_data.resize(std::count_if(new_index.begin(), new_index.begin() + node_data.size(),
                                       [](int v) { return v >= 0; }));

    // Перенумеровываем вершины в треугольниках
    for (auto& t : tris)
        for (int& v : t)
            v = new_index[v];
    for (NodeRestraint& restraint : point_restraints) {
        restraint.v = new_index[restraint.v];
        if (restraint.v < 0)
            ComplainAndExit("A vertex with a point restraint was removed by triangulation");
    }

    // и в граничных ребрах; ребра с удаленными вершинами выбрасываем
    std::vector<FrontEdge> kept;
    for (FrontEdge e : bnd) {
        e.a = new_index[e.a];
        e.b = new_index[e.b];
        if (e.a >= 0 && e.b >= 0)
            kept.push_back(e);
    }
    bnd = std::move(kept);
}

} // namespace

Mesh::Mesh(int dim, int space_dim) : dim(dim), space_dim(space_dim) {
    if (dim != 2 || space_dim < 2 || space_dim > 3)
        ComplainAndExit(std::format("Mesh: unsupported dimensions dim = {}, space_dim = {}", dim, space_dim));
}

int Mesh::AddVertex(const Vertex& v) {
    verts.push_back(v);
    return verts.size() - 1;
}

int Mesh::AddElement(Element e) {
    if (::Dimension(e.geom) != dim)
        ComplainAndExit(std::format("Mesh::AddElement: {} in a {}D mesh", GeometryName(e.geom), dim));

    elements.push_back(std::move(e));

    return elements.size() - 1;
}

int Mesh::AddBdrElement(Element e) {
    if (::Dimension(e.geom) != dim - 1)
        ComplainAndExit(std::format("Mesh::AddBdrElement: {} on the boundary of a {}D mesh", GeometryName(e.geom), dim));

    boundary.push_back(std::move(e));

    return boundary.size() - 1;
}

void Mesh::GetTransformation(const Element& e, int i, Transformation& T) const {
    if (space_dim != 2)
        ComplainAndExit("Mesh: transformations are supported only for meshes in the plane (space_dim = 2)");

    std::vector<Point> nodes;
    nodes.reserve(e.size());
    for (int v : e.v)
        nodes.push_back(verts[v]);

    T.Set(e.geom, std::move(nodes), i, e.attr);
}

void Mesh::GetElementTransformation(int i, Transformation& T) const {
    GetTransformation(elements[i], i, T);
}

void Mesh::GetBdrElementTransformation(int i, Transformation& T) const {
    GetTransformation(boundary[i], i, T);
}

void Mesh::Triangulation(Boundary boundary, const MeshParam& param) {
    Triangulator t(std::move(boundary), param);
    *this = t.Run();
}

void Mesh::Triangulation(const MeshParam& param) {
    const std::string ext = param.Extension();
    if (param.source != MeshSource::Triangulate || (ext != ".bdr" && ext != ".csv"))
        ComplainAndExit(std::format("Mesh::Triangulation: needs source = triangulate and a .bdr or .csv boundary file, got {}", param.file));

    const std::string filename = InputPath(param.file);
    Triangulation(ext == ".bdr" ? ReadBoundary(filename) : ReadCSV(filename), param);
}

void Mesh::AddNodeRestraint(const NodeRestraint& r) {
    if (r.v < 0 || r.v >= verts.size())
        ComplainAndExit(std::format("Mesh::AddNodeRestraint: vertex {} out of range ({} vertices)", r.v, verts.size()));
    node_restraints.push_back(r);
}

void Mesh::AddNodeForce(const NodeForce& f) {
    if (f.v < 0 || f.v >= verts.size())
        ComplainAndExit(std::format("Mesh::AddNodeForce: vertex {} out of range ({} vertices)", f.v, verts.size()));
    node_forces.push_back(f);
}

int Mesh::GenerateBoundary() {
    // Сторона k ячейки: углы k, k + 1
    auto side = [](const Element& e, int k) {
        return std::vector<int>{e[k], e[(k + 1) % e.Corners()]};
    };
    auto key = [](int a, int b) { return std::make_pair(std::min(a, b), std::max(a, b)); };

    std::map<std::pair<int, int>, int> count;
    for (const Element& e : elements)
        for (int k = 0; k < e.Corners(); ++k)
            ++count[key(e[k], e[(k + 1) % e.Corners()])];

    std::set<std::pair<int, int>> covered;
    for (const Element& b : boundary)
        covered.insert(key(b[0], b[1]));

    int added = 0;
    for (const Element& e : elements) {
        for (int k = 0; k < e.Corners(); ++k) {
            const auto s = side(e, k);
            if (count[key(s[0], s[1])] != 1 || !covered.insert(key(s[0], s[1])).second)
                continue;

            for (int v : s)
                verts[v].marker = 1;
            boundary.emplace_back(Geometry::Segment, s, Attr::DEFAULT_BOUNDARY);
            ++added;
        }
    }

    return added;
}

std::vector<std::vector<int>> Mesh::ColorElements() const {
    // Таблица соответсвия вершина - элемент
    std::vector<std::vector<int>> vert_elems(verts.size());
    for (int i = 0; i < elements.size(); ++i)
        for (int v : elements[i].v)
            vert_elems[v].push_back(i);

    // Жадная раскраска: ячейка получает наименьший цвет, которого нет у уже раскрашенных соседей
    // (ячеек с общей вершиной). used[c] == i - цвет c занят соседом ячейки i
    std::vector<int> color(elements.size(), -1);
    std::vector<int> used;
    std::vector<std::vector<int>> groups;

    for (int i = 0; i < elements.size(); ++i) {
        for (int v : elements[i].v) 
            for (int j : vert_elems[v])
                if (color[j] >= 0)
                    used[color[j]] = i;

        int c = 0;
        while (c < used.size() && used[c] == i)
            ++c;

        if (c == used.size()) {
            used.push_back(-1);
            groups.emplace_back();
        }

        color[i] = c;
        groups[c].push_back(i);
    }

    return groups;
}

int Mesh::Bandwidth() const {
    int bw = 0;
    for (const Element& e : elements) {
        const auto [lo, hi] = std::minmax_element(e.v.begin(), e.v.end());
        bw = std::max(bw, *hi - *lo);
    }
    return bw;
}

void Mesh::RenumberVertices() {
    const int n = verts.size();
    const int bw_old = Bandwidth();

    // Граф вершин: соседи - вершины общих ячеек (так же связаны строки и столбцы матрицы жесткости)
    std::vector<std::vector<int>> adj(n);
    for (const Element& e : elements)
        for (int a : e.v)
            for (int b : e.v)
                if (a != b)
                    adj[a].push_back(b);

    for (auto& a : adj) {
        std::sort(a.begin(), a.end());
        a.erase(std::unique(a.begin(), a.end()), a.end());
    }

    // Обход в ширину от start: возвращает вершины компоненты в порядке обхода, dist - номера уровней.
    // После использования dist нужно сбросить в -1
    std::vector<int> dist(n, -1);
    auto bfs = [&](int start) {
        std::vector<int> queue{start};
        dist[start] = 0;
        for (int q = 0; q < queue.size(); ++q)
            for (int w : adj[queue[q]])
                if (dist[w] < 0) {
                    dist[w] = dist[queue[q]] + 1;
                    queue.push_back(w);
                }
        return queue;
    };

    std::vector<int> order;     // порядок Катхилла-Макки
    order.reserve(n);
    std::vector<char> visited(n, 0);

    for (int s = 0; s < n; ++s) {
        if (visited[s])
            continue;

        // Псевдопериферийная вершина компоненты (алгоритм Джорджа-Лю): обход повторяется от вершины
        // последнего уровня с наименьшей степенью, пока растет число уровней. Чем "дальше" начальная вершина,
        // тем уже уровни обхода и, значит, лента
        int start = s, depth = -1;
        while (true) {
            const std::vector<int> comp = bfs(start);
            const int d = dist[comp.back()];
            int next = comp.back();
            for (int v : comp)
                if (dist[v] == d && adj[v].size() < adj[next].size())
                    next = v;
            for (int v : comp)
                dist[v] = -1;

            if (d <= depth)
                break;
            depth = d;
            start = next;
        }

        // Катхилл-Макки: обход в ширину, соседи каждой вершины добавляются по возрастанию степени
        const int first = order.size();
        order.push_back(start);
        visited[start] = 1;
        for (int q = first; q < order.size(); ++q) {
            std::vector<int> nb;
            for (int w : adj[order[q]])
                if (!visited[w]) {
                    visited[w] = 1;
                    nb.push_back(w);
                }
            std::stable_sort(nb.begin(), nb.end(), [&](int a, int b) { return adj[a].size() < adj[b].size(); });
            order.insert(order.end(), nb.begin(), nb.end());
        }
    }

    // Обратный порядок (Reverse CM): ширина ленты та же, но меньше заполнение при разложении матрицы
    std::vector<int> new_index(n);
    for (int i = 0; i < n; ++i)
        new_index[order[i]] = n - 1 - i;

    // RCM - эвристика: на уже хорошо упорядоченной сетке (например, структурированной) лента может стать шире.
    // Тогда нумерацию не меняем
    int bw_new = 0;
    for (const Element& e : elements) {
        int lo = n, hi = -1;
        for (int v : e.v) {
            lo = std::min(lo, new_index[v]);
            hi = std::max(hi, new_index[v]);
        }
        bw_new = std::max(bw_new, hi - lo);
    }
    if (bw_new >= bw_old) {
        Message(std::format("Renumbering (RCM): bandwidth {} would become {}, numbering kept\n", bw_old, bw_new));
        return;
    }

    std::vector<Vertex> new_verts(n);
    for (int i = 0; i < n; ++i)
        new_verts[new_index[i]] = verts[i];
    verts = std::move(new_verts);

    // Ячейки и граничные элементы - по наименьшему номеру вершины, чтобы соседние в памяти элементы
    // работали с соседними строками матрицы
    auto renumber = [&](std::vector<Element>& list) {
        for (Element& e : list)
            for (int& v : e.v)
                v = new_index[v];
        std::stable_sort(list.begin(), list.end(), [](const Element& a, const Element& b) {
            return *std::min_element(a.v.begin(), a.v.end()) < *std::min_element(b.v.begin(), b.v.end());
        });
    };
    renumber(elements);
    renumber(boundary);
    for (NodeRestraint& r : node_restraints)
        r.v = new_index[r.v];
    for (NodeForce& f : node_forces)
        f.v = new_index[f.v];

    Message(std::format("Renumbering (RCM): bandwidth {} -> {}\n", bw_old, Bandwidth()));
}

bool Mesh::CheckMesh(const MeshParam& param) const {
    const int n = verts.size();
    const double bad_quality = param.bad_quality; // порог плохого элемента
    // Допустимый диапазон size / target_size
    const double r_low = 1.0 - param.size_spread, r_high = 1.0 + param.size_spread;

    // Проверяем, что число узлов элемента поддерживается, а индексы его узлов корректны:
    // неотрицательные, меньше n, все разные
    auto valid = [&](const Element& e) {
        if (!IsSupportedElement(e.geom, e.size()))
            return false;
        for (int k = 0; k < e.size(); ++k) {
            if (e[k] < 0 || e[k] >= n)
                return false;
            for (int j = 0; j < k; ++j)
                if (e[j] == e[k])
                    return false;
        }
        return true;
    };

    // Сторона (отсортированные угловые узлы) -> число ячеек, в которые она входит
    std::map<std::vector<int>, int> facet_count;
    // Для плоских элементов - ориентированные ребра: соседние элементы, обходимые в одну сторону
    // (против часовой), проходят общее ребро в разных направлениях
    std::set<std::pair<int, int>> directed;
    std::vector<char> used(n, 0), corner(n, 0);

    // Переменные для статистики
    int bad_index = 0, inverted = 0, inconsistent = 0, bad = 0, n_valid = 0;
    double q_min = 1.0, q_sum = 0.0, measure = 0.0;
    double r_min = 1e300, r_max = 0.0, r_sum = 0.0;
    int r_cnt = 0, off_size = 0;
    std::map<Geometry, int> n_geom;

    // Проверяем все ячейки на адекватность
    for (int i = 0; i < elements.size(); ++i) {
        const Element& e = elements[i];
        ++n_geom[e.geom];
        if (!valid(e)) {
            ++bad_index;
            continue;
        }
        ++n_valid;

        // used - помечаем узлы, которые входят хотя бы в одну ячейку, corner - угловые вершины (для формулы Эйлера)
        for (int v : e.v)
            used[v] = 1;
        for (int k = 0; k < e.Corners(); ++k)
            corner[e[k]] = 1;

        // facet_count - считаем, сколько ячеек инцидентно каждой стороне
        for (const auto& f : Edges(e.geom)) {
            if (!directed.insert({e[f[0]], e[f[1]]}).second)
                ++inconsistent;
            ++facet_count[FacetKey(e, f)];
        }

        measure += ElementMeasure(verts, e, space_dim);

        // Проверяем качество каждого элемента. Ячейка вывернута (или вырождена), если качество <= 0:
        // отрицательная площадь или невыпуклый четырехугольник
        const double q = ElementQuality(verts, e, space_dim);
        if (q <= 0.0)
            ++inverted;
        q_min = std::min(q_min, q);
        q_sum += q;
        if (q < bad_quality)
            ++bad;

        // Соответствие размеру: средняя длина ребра / наименьший target_size среди угловых вершин
        double target = verts[e[0]].target_size, length = 0.0;
        for (int k = 0; k < e.Corners(); ++k)
            target = std::min(target, verts[e[k]].target_size);
        for (const auto& ed : Edges(e.geom))
            length += Norm(Sub(verts[e[ed[1]]], verts[e[ed[0]]]));

        if (target > 0.0) {
            // Сравниваем полученные размеры элемента (среднюю длину ребра) с таргетом
            // Если ~1 то прекрасно, если сильно далеко от 1, то плохо
            const double r = length / Edges(e.geom).size() / target;

            r_min = std::min(r_min, r);
            r_max = std::max(r_max, r);
            r_sum += r;
            ++r_cnt;
            if (r < r_low || r > r_high)
                ++off_size;
        }
    }

    // Граничный элемент должен быть стороной ровно одной ячейки (не повторяться) и иметь граничное условие
    std::set<std::vector<int>> bdr_keys;
    int bad_bdr = 0, bad_attr = 0;
    for (const Element& b : boundary) {
        if (!valid(b)) {
            ++bad_bdr;
            continue;
        }

        std::vector<int> local(b.Corners());
        for (int k = 0; k < local.size(); ++k)
            local[k] = k;
        const std::vector<int> key = FacetKey(b, local);

        const auto it = facet_count.find(key);
        if (it == facet_count.end() || it->second != 1 || !bdr_keys.insert(key).second)
            ++bad_bdr;
        if (b.attr == Attr::INNER)
            ++bad_attr;
    }

    // Граничные ребра (входят в 1 ячейку) собираем в связные контуры
    std::vector<int> parent(n);
    for (int i = 0; i < n; ++i)
        parent[i] = i;

    // Найти корень группы
    auto find = [&](int x) {
        while (parent[x] != x)
            x = parent[x] = parent[parent[x]];
        return x;
    };

    int non_manifold = 0, open = 0;
    std::vector<char> on_boundary(n, 0);

    // Проверяем стороны на адекватность
    for (const auto& fc : facet_count) {
        // Есть ли у стороны больше 2 инцидентных ячеек (чего в сетке-многообразии быть не может)
        if (fc.second > 2) {
            ++non_manifold;
        } else if (fc.second == 1) {
            // Сторона одной ячейки - граница сетки. Если граничного элемента на ней нет,
            // то это дыра в сетке или пропущенное граничное условие
            if (!bdr_keys.count(fc.first))
                ++open;

            // Смотрим сколько всего у нас граничных контуров
            // Для этого строим дерево, пока оно не станет циклом
            const int a = fc.first[0], b = fc.first[1];
            on_boundary[a] = on_boundary[b] = 1;
            parent[find(a)] = find(b);
        }
    }

    int loops = 0, unused = 0, n_corners = 0;
    for (int i = 0; i < n; ++i) {
        if (on_boundary[i] && find(i) == i)
            ++loops;
        if (!used[i])
            ++unused;
        n_corners += corner[i];
    }

    // Для связной плоской области (или поверхности рода 0) с k граничными контурами формула Эйлера V - E + F = 2 - k,
    // V - угловые вершины
    const int euler = n_corners - (int)facet_count.size() + n_valid;
    const int euler_expected = 2 - loops;

    const bool ok = !elements.empty() && bad_index == 0 && inverted == 0 && inconsistent == 0 && non_manifold == 0 &&
                    open == 0 && bad_bdr == 0 && bad_attr == 0 && unused == 0 && euler == euler_expected;

    std::string kinds;
    for (const auto& [g, cnt] : n_geom)
        kinds += std::format("{}{} {}", kinds.empty() ? "" : ", ", cnt, GeometryName(g));

    // {:g} - 6 значащих цифр, как у std::cout по умолчанию
    const char* sides = "edges";
    std::string report = std::format("Mesh check ({}D in {}D): {} vertices, {} {}, {} elements ({}), {} boundary elements\n",
                                     dim, space_dim, n, facet_count.size(), sides, elements.size(), kinds, boundary.size());
    report += std::format("  area: {:g}\n", measure);
    report += std::format("  invalid elements: {}\n", bad_index);
    report += std::format("  inverted elements: {}\n", inverted);
    report += std::format("  inconsistently oriented elements: {}\n", inconsistent);
    report += std::format("  {} with more than 2 incident elements: {}\n", sides, non_manifold);
    report += std::format("  open {} without boundary element (holes inside mesh): {}\n", sides, open);
    report += std::format("  boundary elements not on mesh boundary or duplicated: {}\n", bad_bdr);
    report += std::format("  boundary elements without boundary condition: {}\n", bad_attr);
    report += std::format("  unused vertices: {}\n", unused);
    report += std::format("  boundary loops: {}, Euler characteristic: {} (expected {})\n", loops, euler, euler_expected);
    report += std::format("  quality: min {:g}, avg {:g}, below {:g}: {}\n",
                          q_min, n_valid == 0 ? 0.0 : q_sum / n_valid, bad_quality, bad);

    if (r_cnt > 0)
        report += std::format("  size / target: min {:g}, avg {:g}, max {:g}, outside [{:g}, {:g}]: {}\n",
                              r_min, r_sum / r_cnt, r_max, r_low, r_high, off_size);

    report += std::format("  result: {}\n", ok ? "OK" : "ERRORS");
    Message(report);

    return ok;
}

void Mesh::SaveVTK(const std::string& filename, const std::vector<PointField>& fields,
                   const std::vector<PointField>& cell_fields) const {
    std::ofstream out(filename);
    if (!out)
        ComplainAndExit(std::format("Cannot open file {}", filename));

    out.precision(15);

    out << "# vtk DataFile Version 3.0\n"
        << "Mesh\n"
        << "ASCII\n"
        << "DATASET UNSTRUCTURED_GRID\n";

    out << "POINTS " << verts.size() << " double\n";
    for (const Vertex& p : verts)
        out << p.x << " " << p.y << " " << p.z << "\n";

    // Ячейки: сначала элементы области, затем граничные элементы (с граничным условием), чтобы условия было видно в ParaView
    const int n_cells = elements.size() + boundary.size();

    // Размер списка ячеек: для каждой ячейки число вершин и сами индексы
    int cells_size = 0;
    for (const Element& e : elements)
        cells_size += e.size() + 1;
    for (const Element& e : boundary)
        cells_size += e.size() + 1;

    out << "\nCELLS " << n_cells << " " << cells_size << "\n";
    auto write_cell = [&](const Element& e) {
        out << e.size();
        for (int v : e.v)
            out << " " << v;
        out << "\n";
    };
    for (const Element& e : elements)
        write_cell(e);
    for (const Element& e : boundary)
        write_cell(e);

    out << "\nCELL_TYPES " << n_cells << "\n";
    for (const Element& e : elements)
        out << VtkType(e) << "\n";
    for (const Element& e : boundary)
        out << VtkType(e) << "\n";

    out << "\nPOINT_DATA " << verts.size() << "\n";
    out << "SCALARS value double 1\nLOOKUP_TABLE default\n";
    for (const Vertex& p : verts)
        out << p.val << "\n";

    // Узловые граничные условия
    if (!node_restraints.empty() || !node_forces.empty()) {
        std::vector<double> fixed(3 * verts.size(), 0.0), disp(3 * verts.size(), 0.0), force(3 * verts.size(), 0.0);
        for (const NodeRestraint& r : node_restraints)
            for (int c = 0; c < 2; ++c)
                if (r.fixed[c]) {
                    fixed[3 * r.v + c] = 1.0;
                    disp[3 * r.v + c] = r.value[c];
                }
        for (const NodeForce& f : node_forces)
            for (int c = 0; c < 2; ++c)
                force[3 * f.v + c] += f.force[c];

        for (const auto& [field_name, data] : {std::pair{"node_fixed", &fixed}, {"node_displacement", &disp},
                                                {"node_force", &force}}) {
            out << "VECTORS " << field_name << " double\n";
            for (int v = 0; v < verts.size(); ++v)
                out << (*data)[3 * v] << " " << (*data)[3 * v + 1] << " 0\n";
        }
    }

    for (const PointField& f : fields) {
        if (f.ncomp < 1 || f.ncomp > 3 || f.data.size() != f.ncomp * verts.size())
            ComplainAndExit(std::format("SaveVTK: field {} has {} values, expected {} x {}", f.name, f.data.size(), f.ncomp, verts.size()));

        if (f.ncomp == 1) {
            out << "SCALARS " << VtkName(f.name) << " double 1\nLOOKUP_TABLE default\n";
            for (double x : f.data)
                out << x << "\n";
        } else {
            out << "VECTORS " << VtkName(f.name) << " double\n";
            for (int v = 0; v < verts.size(); ++v)
                out << f.data[f.ncomp * v] << " " << f.data[f.ncomp * v + 1] << " "
                    << (f.ncomp == 3 ? f.data[f.ncomp * v + 2] : 0.0) << "\n";
        }
    }

    out << "\nCELL_DATA " << n_cells << "\n";

    // У граничных элементов качество не считаем, пишем 1, чтобы не сбивать диапазон шкалы
    out << "SCALARS quality double 1\nLOOKUP_TABLE default\n";
    for (const Element& e : elements)
        out << ElementQuality(verts, e, space_dim) << "\n";
    for (size_t i = 0; i < boundary.size(); ++i)
        out << 1.0 << "\n";

    // Граничное условие: у элементов области Attr::INNER
    out << "SCALARS attr int 1\nLOOKUP_TABLE default\n";
    for (const Element& e : elements)
        out << e.attr << "\n";
    for (const Element& e : boundary)
        out << e.attr << "\n";

    // Значение граничного условия (перемещение или нагрузка), z = 0; у элементов области 0
    out << "VECTORS bc_value double\n";
    for (const Element& e : elements)
        out << e.value[0] << " " << e.value[1] << " 0\n";
    for (const Element& e : boundary)
        out << e.value[0] << " " << e.value[1] << " 0\n";

    if (cell_fields.empty())
        return;

    // Ячейка области, которой принадлежит граничный элемент (содержит все его узлы); -1 - не нашлась
    std::vector<std::vector<int>> vert_elements(verts.size());
    for (int i = 0; i < elements.size(); ++i)
        for (int v : elements[i].v)
            vert_elements[v].push_back(i);

    std::vector<int> owner(boundary.size(), -1);
    for (int b = 0; b < boundary.size(); ++b) {
        const Element& be = boundary[b];
        for (int i : vert_elements[be[0]]) {
            const std::vector<int>& ev = elements[i].v;
            if (std::all_of(be.v.begin(), be.v.end(), [&](int v) { return std::find(ev.begin(), ev.end(), v) != ev.end(); })) {
                owner[b] = i;
                break;
            }
        }
    }

    for (const PointField& f : cell_fields) {
        if (f.ncomp < 1 || f.ncomp > 3 || f.data.size() != f.ncomp * elements.size())
            ComplainAndExit(std::format("SaveVTK: cell field {} has {} values, expected {} x {}", f.name, f.data.size(),
                                        f.ncomp, elements.size()));

        // Компонента c поля в ячейке области i; у граничного элемента без ячейки - 0
        auto value = [&](int i, int c) { return i < 0 || c >= f.ncomp ? 0.0 : f.data[f.ncomp * i + c]; };
        auto write = [&](int i) {
            out << value(i, 0);
            if (f.ncomp > 1)
                out << " " << value(i, 1) << " " << value(i, 2);
            out << "\n";
        };

        if (f.ncomp == 1)
            out << "SCALARS " << VtkName(f.name) << " double 1\nLOOKUP_TABLE default\n";
        else
            out << "VECTORS " << VtkName(f.name) << " double\n";
        for (int i = 0; i < elements.size(); ++i)
            write(i);
        for (int b = 0; b < boundary.size(); ++b)
            write(owner[b]);
    }
}
