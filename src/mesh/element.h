#ifndef ELEMENT_H
#define ELEMENT_H

#include <vector>
#include <array>
#include <utility>

// Граничное условие на граничном элементе (задача линейной теории упругости). Значение условия - Element::value
namespace Attr {
    constexpr int INNER     = -1; // элемент не граничный
    constexpr int FIXED     = 0;  // закрепление: перемещение (0, 0)
    constexpr int DIRICHLET = 1;  // заданное перемещение (ux, uy) = value
    constexpr int NEUMANN   = 2;  // приложенная распределенная нагрузка (fx, fy) = value, сила на единицу длины;
                                  // нулевая нагрузка - свободная граница
    constexpr int FIXED_X   = 3;  // каток: ux = 0, uy свободно
    constexpr int FIXED_Y   = 4;  // каток: uy = 0, ux свободно

    // Граничный элемент, для которого условие не задано, получает это значение
    constexpr int DEFAULT_BOUNDARY = NEUMANN;
}

// Точка в пространстве, в 2D z = 0
struct Point {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;

    Point() = default;
    Point(double x_val, double y_val, double z_val) : x(x_val), y(y_val), z(z_val) {}

    double operator[](int i) const { return i == 0 ? x : i == 1 ? y : z; }
    double& operator[](int i) { return i == 0 ? x : i == 1 ? y : z; }
};

struct Vertex : Point {
    double target_size = 0.0;   // желаемый размер элементов у вершины (для генератора), 0 - не задан
    int marker = 0;             // 0 - inside mesh, 1 - boundary point
    double val = 0.0;           // скалярное значение в узле (пишется в VTK как value)

    Vertex() = default;
    Vertex(double x_val, double y_val, double z_val, double target_size_val = 0.0, int marker_val = 0)
        : Point(x_val, y_val, z_val), target_size(target_size_val), marker(marker_val) {}
};

// Форма элемента
enum class Geometry { Segment, Triangle, Quad };

inline int Dimension(Geometry g) {
    switch (g) {
        case Geometry::Segment:     return 1;
        case Geometry::Triangle:
        case Geometry::Quad:        return 2;
    }
    return 0;
}

// Число угловых вершин
inline int Corners(Geometry g) {
    switch (g) {
        case Geometry::Segment:     return 2;
        case Geometry::Triangle:    return 3;
        case Geometry::Quad:        return 4;
    }
    return 0;
}

inline bool IsSimplex(Geometry g) {
    return g == Geometry::Segment || g == Geometry::Triangle;
}

inline const char* GeometryName(Geometry g) {
    switch (g) {
        case Geometry::Segment:     return "segment";
        case Geometry::Triangle:    return "triangle";
        case Geometry::Quad:        return "quad";
    }
    return "unknown";
}

// Поддерживаются только линейные элементы: число узлов равно числу угловых вершин
inline bool IsSupportedElement(Geometry g, int n_nodes) {
    return n_nodes == Corners(g);
}

// Элемент сетки любой размерности: ячейка области (Mesh::elements) или граничный элемент (Mesh::boundary).
// v - индексы угловых узлов в массиве вершин сетки в порядке VTK (элементы только линейные, size() == Corners())
struct Element {
    Geometry geom;
    std::vector<int> v;
    int attr;   // у граничных элементов - граничное условие (см. Attr), у ячеек области пока не используется (Attr::INNER)
    std::array<double, 2> value;    // значение граничного условия: перемещение для DIRICHLET, нагрузка для NEUMANN

    Element(Geometry g, std::vector<int> idx, int attr_val = Attr::INNER, std::array<double, 2> value_val = {0.0, 0.0})
        : geom(g), v(std::move(idx)), attr(attr_val), value(value_val) {}

    int Corners() const { return ::Corners(geom); }
    int size() const { return v.size(); }
    int operator[](int k) const { return v[k]; }
    int& operator[](int k) { return v[k]; }
};

#endif // ELEMENT_H
