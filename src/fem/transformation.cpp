#include "transformation.h"

#include <array>
#include <cmath>
#include <algorithm>
#include <format>

#include "common/common.h"
#include "element_math.h"

namespace {

using ElementMath::Grad;
using ElementMath::ReferenceShape;

// Weight и обратный (псевдообратный) якобиан по якобиану
void InvertJacobian(const DenseMatrix& J, double& weight, DenseMatrix& invJ) {
    invJ = DenseMatrix();
    invJ.rows = J.cols;
    invJ.cols = J.rows;

    // Двумерный элемент: J 2x2, invJ = J^-1, weight = det J
    if (J.cols == 2) {
        weight = ElementMath::InvertPlaneJacobian(J, invJ);
        return;
    }

    // Отрезок: J 2x1, G = J^T J = |dx/dξ|^2, weight = sqrt(G), invJ = G^-1 J^T
    const double G = J(0, 0) * J(0, 0) + J(1, 0) * J(1, 0);
    weight = std::sqrt(G);
    invJ(0, 0) = J(0, 0) / G;
    invJ(0, 1) = J(1, 0) / G;
}

} // namespace

void Transformation::Set(Geometry g, std::vector<Point> pts, int no, int attr_val) {
    if (pts.empty() || !IsSupportedElement(g, pts.size()))
        ComplainAndExit(std::format("Transformation: {} with {} nodes is not supported (only linear elements)", GeometryName(g), pts.size()));

    geom = g;
    dim = ::Dimension(g);
    elem_no = no;
    attr = attr_val;
    nodes = std::move(pts);
    origin = nodes.front();
    for (Point& node : nodes) {
        node.x -= origin.x;
        node.y -= origin.y;
    }

    SetIntPoint(ReferenceCenter(g));
}

void Transformation::Eval(const IntegrationPoint& p, Point* x, DenseMatrix& jac) const {
    double N[MAX_NODES];
    Grad dN[MAX_NODES];
    ReferenceShape(geom, p, N, dN);

    jac = ElementMath::Jacobian(nodes.data(), nodes.size(), dim, dN);
    if (x) {
        *x = {};
        for (int k = 0; k < nodes.size(); ++k)
            for (int i = 0; i < 2; ++i)
                (*x)[i] += nodes[k][i] * N[k];
    }
}

void Transformation::SetIntPoint(const IntegrationPoint& p) {
    ip = p;
    Eval(ip, nullptr, J);
    InvertJacobian(J, weight, invJ);
}

void Transformation::CalcShape(double* N) const {
    Grad dN[MAX_NODES];
    ReferenceShape(geom, ip, N, dN);
}

void Transformation::CalcPhysDShape(Grad* dN) const {
    double N[MAX_NODES];
    Grad dN_ref[MAX_NODES];
    ReferenceShape(geom, ip, N, dN_ref);

    ElementMath::PhysicalGradient(dN_ref, invJ, nodes.size(), dN);
}

Point Transformation::Transform(const IntegrationPoint& p) const {
    Point x;
    DenseMatrix jac;
    Eval(p, &x, jac);
    return Point(origin.x + x.x, origin.y + x.y, 0.0);
}

bool Transformation::TransformBack(const Point& x, IntegrationPoint& result) const {
    const Point target(x.x - origin.x, x.y - origin.y, 0.0);
    IntegrationPoint p = ReferenceCenter(geom);
    p.weight = 0.0;

    // Шаг Ньютона: ξ += invJ (x - x(ξ)). Координаты референсного элемента порядка 1,
    // поэтому критерий остановки - абсолютный по шагу
    for (int it = 0; it < 50; ++it) {
        Point xp;
        DenseMatrix jac, inv;
        double w;
        Eval(p, &xp, jac);
        InvertJacobian(jac, w, inv);

        double step[2] = {0.0, 0.0};
        for (int i = 0; i < dim; ++i)
            for (int j = 0; j < 2; ++j)
                step[i] += inv(i, j) * (target[j] - xp[j]);

        const double len = std::sqrt(step[0] * step[0] + step[1] * step[1]);
        if (!std::isfinite(len))
            return false;   // вырожденный элемент

        p.x += step[0];
        p.y += step[1];

        if (len < 1e-12) {
            result = p;
            return true;
        }
    }

    return false;
}
