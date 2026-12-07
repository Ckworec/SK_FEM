#ifndef GEOMETRY_H
#define GEOMETRY_H

#include <cmath>
#include <algorithm>
#include <vector>

#include "element.h"

// ---------- Векторы в пространстве ----------

inline Point Sub(const Point& a, const Point& b) {
    return Point(a.x - b.x, a.y - b.y, a.z - b.z);
}

inline double Dot(const Point& a, const Point& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Point Cross(const Point& a, const Point& b) {
    return Point(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

inline double Norm(const Point& a) {
    return std::sqrt(Dot(a, a));
}

// ---------- На плоскости (координаты x, y; генератор строит сетку в плоскости) ----------

inline double d2(const Point& a, const Point& b) {
    double dx = a.x - b.x;
    double dy = a.y - b.y;

    return dx * dx + dy * dy;
}

// > 0, если c слева от a→b
inline double Orient(const Point& a, const Point& b, const Point& c) {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

// пересечение отрезков; касание считаем пересечением (консервативно)
inline bool SegmentsIntersect(const Point& p1, const Point& p2, const Point& q1, const Point& q2) {
    double o1 = Orient(p1, p2, q1), o2 = Orient(p1, p2, q2);
    double o3 = Orient(q1, q2, p1), o4 = Orient(q1, q2, p2);
    return o1 * o2 <= 0.0 && o3 * o4 <= 0.0;
}

// пересекаются ли габаритные прямоугольники отрезков p1-p2 и q1-q2
inline bool BoxesOverlap(const Point& p1, const Point& p2, const Point& q1, const Point& q2) {
    return std::max(p1.x, p2.x) >= std::min(q1.x, q2.x) && std::max(q1.x, q2.x) >= std::min(p1.x, p2.x) &&
           std::max(p1.y, p2.y) >= std::min(q1.y, q2.y) && std::max(q1.y, q2.y) >= std::min(p1.y, p2.y);
}

// строго внутри треугольника abc (abc против часовой)
inline bool InTriangle(const Point& a, const Point& b, const Point& c, const Point& p) {
    return Orient(a, b, p) > 0 && Orient(b, c, p) > 0 && Orient(c, a, p) > 0;
}

// 1 для равностороннего, -> 0 для вырожденного
inline double Quality(const Point& a, const Point& b, const Point& c) {
    double S  = 0.5 * Orient(a, b, c);
    double l2 = d2(a,b) + d2(b,c) + d2(c,a);   // d2 — квадрат расстояния
    return 4.0 * std::sqrt(3.0) * S / l2;
}

// расстояние от точки p до отрезка [a, b]
inline double DistPointSegment(const Point& p, const Point& a, const Point& b) {
    double vx = b.x - a.x, vy = b.y - a.y;
    double l2 = vx * vx + vy * vy;
    double t = l2 > 0.0 ? ((p.x - a.x) * vx + (p.y - a.y) * vy) / l2 : 0.0;
    t = std::max(0.0, std::min(1.0, t));

    double dx = a.x + t * vx - p.x;
    double dy = a.y + t * vy - p.y;

    return std::sqrt(dx * dx + dy * dy);
}

// ---------- Мера и качество элемента ----------

// Нормаль Ньюэлла по координатам относительно первой вершины: направлена по обходу, длина - удвоенная площадь.
inline Point NewellNormal(const std::vector<Vertex>& verts, const Element& e) {
    const int m = e.Corners();
    const Point& origin = verts[e[0]];
    Point nrm(0.0, 0.0, 0.0);
    for (int k = 0; k < m; ++k) {
        const Point c = Cross(Sub(verts[e[k]], origin), Sub(verts[e[(k + 1) % m]], origin));
        nrm = Point(nrm.x + c.x, nrm.y + c.y, nrm.z + c.z);
    }
    return nrm;
}

// Мера элемента (длина, площадь) по угловым вершинам. Площадь плоского элемента в плоскости (space_dim = 2)
// со знаком (< 0 у вывернутого элемента), в пространстве - без знака
inline double ElementMeasure(const std::vector<Vertex>& verts, const Element& e, int space_dim) {
    auto P = [&](int k) -> const Point& { return verts[e[k]]; };

    switch (e.geom) {
        case Geometry::Segment:
            return Norm(Sub(P(1), P(0)));

        case Geometry::Triangle:
        case Geometry::Quad: {
            const Point nrm = NewellNormal(verts, e);
            return 0.5 * (space_dim == 2 ? nrm.z : Norm(nrm));
        }
    }

    return 0.0;
}

// Качество элемента по угловым вершинам: 1 - идеальный элемент, -> 0 - вырожденный, < 0 - вывернутый.
//   треугольник      - 4√3 S / Σ l^2 (как Quality выше)
//   четырехугольник  - наименьший синус угла при вершине (scaled Jacobian: 1 для прямоугольника, <= 0 для невыпуклого)
// Знак площади плоского элемента в плоскости (space_dim = 2) берется относительно оси z, в пространстве - относительно
// нормали элемента (нормаль Ньюэлла, направлена по обходу), поэтому там плоский элемент вывернутым не бывает
inline double ElementQuality(const std::vector<Vertex>& verts, const Element& e, int space_dim) {
    auto P = [&](int k) -> const Point& { return verts[e[k]]; };

    switch (e.geom) {
        case Geometry::Segment:
            return 1.0;

        case Geometry::Triangle:
        case Geometry::Quad: {
            const int m = e.Corners();
            Point nrm(0.0, 0.0, 1.0);
            if (space_dim == 3) {
                nrm = NewellNormal(verts, e);
                const double l = Norm(nrm);
                if (l <= 0.0)
                    return 0.0;
                nrm = Point(nrm.x / l, nrm.y / l, nrm.z / l);
            }

            if (e.geom == Geometry::Triangle) {
                const double S = 0.5 * Dot(Cross(Sub(P(1), P(0)), Sub(P(2), P(0))), nrm);
                const double l2 = Dot(Sub(P(1), P(0)), Sub(P(1), P(0))) + Dot(Sub(P(2), P(1)), Sub(P(2), P(1))) +
                                  Dot(Sub(P(0), P(2)), Sub(P(0), P(2)));
                return l2 > 0.0 ? 4.0 * std::sqrt(3.0) * S / l2 : 0.0;
            }

            double q = 1.0;
            for (int k = 0; k < m; ++k) {
                const Point a = Sub(P(k), P((k + m - 1) % m));
                const Point b = Sub(P((k + 1) % m), P(k));
                const double l = Norm(a) * Norm(b);
                if (l <= 0.0)
                    return 0.0;   // совпавшие вершины
                q = std::min(q, Dot(Cross(a, b), nrm) / l);
            }
            return q;
        }
    }

    return 0.0;
}

#endif // GEOMETRY_H
