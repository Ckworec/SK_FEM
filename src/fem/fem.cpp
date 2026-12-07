#include "fem.h"

#include <array>
#include <cmath>

#include "intrules.h"
#include "element_math.h"
#include "linear_solver/matrix.h"
#include "linear_solver/solver.h"
#include "common/common.h"

namespace {

constexpr int MAX_NODES = Transformation::MAX_NODES;
using ElementMath::Grad;

} // namespace

Material::Material(const FemParam& param) {
    const double E = param.E, nu = param.nu;

    if (param.plane == PlaneMode::Stress) {
        const double c = E / (1.0 - nu * nu);
        D[0][0] = D[1][1] = c;
        D[0][1] = D[1][0] = c * nu;
        D[2][2] = c * (1.0 - nu) / 2.0;
    } else {
        const double c = E / ((1.0 + nu) * (1.0 - 2.0 * nu));
        D[0][0] = D[1][1] = c * (1.0 - nu);
        D[0][1] = D[1][0] = c * nu;
        D[2][2] = c * (1.0 - 2.0 * nu) / 2.0;
    }
}

StrainStress EvaluateElementStrainStress(const Element& e, const Transformation& T,
                                         const Material& mat, const std::vector<double>& u) {
    Grad dN[MAX_NODES];
    T.CalcPhysDShape(dN);
    StrainStress result;
    ElementMath::Strain(e.v.data(), e.size(), dN, u.data(), result.strain.data());
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            result.stress[r] += mat.D[r][c] * result.strain[c];
    return result;
}

// Сборка локальной матрицы жесткости Kloc = (Bt D B) * integral(dS) по элементу = (Bt D B) S_elem
void ElementStiffness(Transformation& T, const Material& mat, std::vector<double>& K) {
    const int n = T.GetNNodes(), m = 2 * n;
    K.assign(m * m, 0.0);
    Grad dN[MAX_NODES];
    for (const IntegrationPoint& ip : IntRule(T.GetGeometry(), ElementMath::StiffnessOrder(T.GetGeometry()))) {
        T.SetIntPoint(ip);
        T.CalcPhysDShape(dN);
        ElementMath::AddStiffness(n, dN, mat.D, ip.weight * T.Weight(), K.data());
    }
}

void ElementMass(Transformation& T, std::vector<double>& M) {
    const int n = T.GetNNodes();
    M.assign(n * n, 0.0);
    double N[MAX_NODES];

    // N_a N_b - многочлен степени 2, плюс степень Weight у четырехугольника
    for (const IntegrationPoint& ip : IntRule(T.GetGeometry(), 2 + T.OrderW())) {
        T.SetIntPoint(ip);
        T.CalcShape(N);
        const double w = ip.weight * T.Weight();
        for (int a = 0; a < n; ++a)
            for (int b = 0; b < n; ++b)
                M[a * n + b] += w * N[a] * N[b];
    }
}

void AssembleRHS(const Mesh& mesh, std::vector<double>& rhs) {
    rhs.assign(2 * mesh.GetNV(), 0.0);
    Transformation T;
    double N[MAX_NODES];

    // Распределенная нагрузка на границе (сила распределена по ребру)
    for (int i = 0; i < mesh.GetNBE(); ++i) {
        const Element& e = mesh.GetBdrElement(i);
        if (e.attr != Attr::NEUMANN || (e.value[0] == 0.0 && e.value[1] == 0.0))
            continue;

        mesh.GetBdrElementTransformation(i, T);
        for (const IntegrationPoint& ip : IntRule(e.geom, 2)) {
            T.SetIntPoint(ip);
            T.CalcShape(N);
            const double w = ip.weight * T.Weight();
            for (int a = 0; a < e.size(); ++a)
                for (int c = 0; c < 2; ++c)
                    rhs[2 * e[a] + c] += w * N[a] * e.value[c];
        }
    }

    // Сосредоточенные силы в узлах (обе компоненты силы заданы уже в узле)
    for (const NodeForce& f : mesh.GetNodeForces())
        for (int i = 0; i < 2; ++i)
            rhs[2 * f.v + i] += f.force[i];
}

void ComputeElementStrainStress(const Mesh& mesh, const Material& mat, const std::vector<double>& u,
                                std::vector<double>& strain, std::vector<double>& stress) {
    const int ne = mesh.GetNE();
    strain.assign(3 * ne, 0.0);
    stress.assign(3 * ne, 0.0);

    Transformation T;
    Grad dN[MAX_NODES];

    for (int i = 0; i < ne; ++i) {
        const Element& e = mesh.GetElement(i);
        mesh.GetElementTransformation(i, T);

        for (int k = 0; k < e.size(); ++k) {
            T.SetIntPoint(ReferenceNode(e.geom, k));
            T.CalcPhysDShape(dN);

            double eps[3];
            ElementMath::Strain(e.v.data(), e.size(), dN, u.data(), eps);

            ElementMath::AddElementFields(e.size(), eps, mat.D, &strain[3 * i], &stress[3 * i]);
        }
    }
}

void ComputeConsistentStrainStress(const Mesh& mesh, const FemParam& param, const std::vector<double>& u,
                                   std::vector<double>& strain, std::vector<double>& stress) {
    const int nv = mesh.GetNV();
    const Material mat(param);

    // Результанты Σ_i = ∫ N_i ε_h dΩ по ячейкам для каждой компоненты ε (εxx, εyy, γxy)
    std::vector<double> R[3];
    for (auto& r : R)
        r.assign(nv, 0.0);

    Transformation T;
    double N[MAX_NODES];
    Grad dN[MAX_NODES];
    for (int i = 0; i < mesh.GetNE(); ++i) {
        const Element& e = mesh.GetElement(i);
        mesh.GetElementTransformation(i, T);

        // N_i - степени 1, ε_h - степени 0 (у треугольника ε_e постоянна и интеграл равен ε_e A / 3)
        for (const IntegrationPoint& ip : IntRule(e.geom, 2 + T.OrderW())) {
            T.SetIntPoint(ip);
            T.CalcShape(N);
            T.CalcPhysDShape(dN);
            const double w = ip.weight * T.Weight();

            double eps[3];
            ElementMath::Strain(e.v.data(), e.size(), dN, u.data(), eps);
            for (int a = 0; a < e.size(); ++a)
                for (int c = 0; c < 3; ++c)
                    R[c][e[a]] += w * N[a] * eps[c];
        }
    }

    // C ε = Σ: одна матрица масс, три правые части
    Message("Consistent resultants smoothing:\n");
    Matrix C;
    C.AssembleMass(mesh);

    CGSolver cg;
    cg.Init(C, param.solver);
    strain.assign(3 * nv, 0.0);
    std::vector<double> x;
    for (int c = 0; c < 3; ++c) {
        x.clear();
        if (!cg.Solve(R[c], x))
            Message("WARNING: CG did not converge for the consistent resultants, smoothed values are inaccurate\n");
        for (int v = 0; v < nv; ++v)
            strain[3 * v + c] = x[v];
    }
    cg.Destroy();

    // Напряжения в узлах σ = D ε
    stress.assign(3 * nv, 0.0);
    for (int v = 0; v < nv; ++v)
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                stress[3 * v + r] += mat.D[r][c] * strain[3 * v + c];
}
