#ifndef ELEMENT_MATH_H
#define ELEMENT_MATH_H

#include "transformation.h"

// Формулы для обычных вызовов МКЭ и для ядер SYCL.
namespace ElementMath {

using Grad = std::array<double, 2>;

inline void ReferenceShape(Geometry geom, const IntegrationPoint& ip, double* N, Grad* dN) {
    const double x = ip.x, y = ip.y;
    if (geom == Geometry::Quad) {
        N[0] = (1.0 - x) * (1.0 - y); dN[0] = {-(1.0 - y), -(1.0 - x)};
        N[1] = x * (1.0 - y);         dN[1] = { (1.0 - y), -x};
        N[2] = x * y;                 dN[2] = { y,          x};
        N[3] = (1.0 - x) * y;         dN[3] = {-y,          (1.0 - x)};
    } else {
        N[0] = 1.0 - x; dN[0] = {-1.0, 0.0};
        N[1] = x;       dN[1] = { 1.0, 0.0};
        if (geom == Geometry::Triangle) {
            N[0] -= y;
            dN[0][1] = -1.0;
            N[2] = y;
            dN[2] = {0.0, 1.0};
        }
    }
}

inline DenseMatrix Jacobian(const Point* nodes, int n, int dim, const Grad* dN) {
    DenseMatrix J{2, dim};
    // Сумма производных функций формы равна нулю, поэтому перенос узлов якобиан не меняет.
    for (int a = 1; a < n; ++a)
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < dim; ++j)
                J(i, j) += (nodes[a][i] - nodes[0][i]) * dN[a][j];
    return J;
}

inline double InvertPlaneJacobian(const DenseMatrix& J, DenseMatrix& inv) {
    const double det = J(0, 0) * J(1, 1) - J(0, 1) * J(1, 0);
    inv = {2, 2, {{J(1, 1) / det, -J(0, 1) / det}, {-J(1, 0) / det, J(0, 0) / det}}};
    return det;
}

inline void PhysicalGradient(const Grad* ref, const DenseMatrix& inv, int n, Grad* dN) {
    for (int a = 0; a < n; ++a)
        for (int i = 0; i < 2; ++i) {
            dN[a][i] = 0.0;
            for (int j = 0; j < inv.rows; ++j)
                dN[a][i] += inv(j, i) * ref[a][j];
        }
}

inline int StiffnessOrder(Geometry geom) {
    return geom == Geometry::Quad ? 2 : 0;
}

// Один вклад квадратуры в K = ∫ BᵀDB dΩ.
inline void AddStiffness(int n, const Grad* dN, const double (&D)[3][3], double w, double* K) {
    const int m = 2 * n;
    for (int b = 0; b < n; ++b) {
        const auto [bx, by] = dN[b];
        double DB[3][2];
        for (int r = 0; r < 3; ++r) {
            DB[r][0] = D[r][0] * bx + D[r][2] * by;
            DB[r][1] = D[r][1] * by + D[r][2] * bx;
        }
        for (int a = 0; a < n; ++a) {
            const auto [ax, ay] = dN[a];
            for (int j = 0; j < 2; ++j) {
                K[(2 * a) * m + 2 * b + j] += w * (ax * DB[0][j] + ay * DB[2][j]);
                K[(2 * a + 1) * m + 2 * b + j] += w * (ay * DB[1][j] + ax * DB[2][j]);
            }
        }
    }
}

inline void Strain(const int* vertices, int n, const Grad* dN, const double* u, double* eps) {
    eps[0] = eps[1] = eps[2] = 0.0;
    for (int b = 0; b < n; ++b) {
        const double ux = u[2 * vertices[b]], uy = u[2 * vertices[b] + 1];
        eps[0] += dN[b][0] * ux;
        eps[1] += dN[b][1] * uy;
        eps[2] += dN[b][1] * ux + dN[b][0] * uy;
    }
}

inline void AddElementFields(int n, const double* eps, const double (&D)[3][3], double* strain, double* stress) {
    for (int r = 0; r < 3; ++r) {
        strain[r] += eps[r] / n;
        for (int c = 0; c < 3; ++c)
            stress[r] += D[r][c] * eps[c] / n;
    }
}

}

#endif // ELEMENT_MATH_H
