#include "matrix.h"

#include <algorithm>
#include <cmath>
#include <format>

#include "boundary_conditions.h"
#include "common/common.h"

// Строит паттерн матрицы по сетке: считает сколько ненулевых элемнтов в строке
// и ставит индексы столбцов ненулевых элементов. vals заполняет нулями
void Matrix::BuildPattern(const Mesh& mesh, int dofs) {
    const int nv = mesh.GetNV();
    n = dofs * nv;

    // Строим матрицу соседей для каждой вершины
    std::vector<std::vector<int>> adj(nv);
    for (int i = 0; i < mesh.GetNE(); ++i) {
        const Element& e = mesh.GetElement(i);
        for (int a : e.v)
            for (int b : e.v)
                adj[a].push_back(b);
    }

    // Обе строки вершины v (строки 2v и 2v + 1) содержат столбцы 2w, 2w + 1 всех ее соседей w
    row_ptr.assign(n + 1, 0);
    for (int v = 0; v < nv; ++v) {
        auto& a = adj[v];
        if (a.empty())
            ComplainAndExit(std::format("Matrix: vertex {} does not belong to any element", v));

        std::sort(a.begin(), a.end());
        // Юник возвращает итератор на конец уникальных элементов (все уникальные элементы перебрасывает в начало, а повторы в конец)
        // Затем erase удаляет все элементы от итератора до конца вектора, оставляя только уникальные элементы
        a.erase(std::unique(a.begin(), a.end()), a.end());

        // Каждая из dofs строк вершины v содержит столбцы dofs * w + d всех ее соседей w
        for (int c = 0; c < dofs; ++c)
            row_ptr[dofs * v + c + 1] = row_ptr[dofs * v + c] + dofs * a.size();
    }

    // ПОмечаем где будут ненулевые столобцы в каждой строке
    col.resize(row_ptr[n]);
    for (int v = 0; v < nv; ++v) {
        for (int c = 0; c < dofs; ++c) {
            int pos = row_ptr[dofs * v + c];
            for (int w : adj[v])
                for (int d = 0; d < dofs; ++d)
                    col[pos++] = dofs * w + d;
        }
    }

    val.assign(col.size(), 0.0);
}

// Возвращает индекс элемента (i, j) в val, -1 если элемент матрицы нулевой
int Matrix::Find(int i, int j) const {
    const auto begin = col.begin() + row_ptr[i], end = col.begin() + row_ptr[i + 1];
    const auto it = std::lower_bound(begin, end, j);

    return it != end && *it == j ? it - col.begin() : -1;
}

void Matrix::AssembleMass(const Mesh& mesh) {
    if (mesh.SpaceDimension() != 2)
        ComplainAndExit("Matrix::AssembleMass: only meshes in the plane are supported");

    BuildPattern(mesh, 1);

    // Сборка последовательная: матрица масс дешевая (по одному значению на пару узлов ячейки)
    Transformation T;
    std::vector<double> M;
    for (int i = 0; i < mesh.GetNE(); ++i) {
        const Element& e = mesh.GetElement(i);
        mesh.GetElementTransformation(i, T);
        ElementMass(T, M);

        const int m = e.size();
        for (int a = 0; a < m; ++a)
            for (int b = 0; b < m; ++b)
                val[Find(e[a], e[b])] += M[a * m + b];
    }

    Message(std::format("Mass matrix: {} unknowns, {} nonzeros\n", n, val.size()));
}

DirichletConditions CollectDirichletConditions(const Mesh& mesh) {
    const std::size_t n = 2 * static_cast<std::size_t>(mesh.GetNV());
    std::vector<char> fixed(n, 0);
    std::vector<double> g(n, 0.0);
    auto set = [&](int dof, double value) {
        fixed[dof] = 1;
        g[dof] = value;
    };

    // Сначала заданные перемещения, затем закрепления - на общих вершинах закрепление перезаписывает перемещение
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < mesh.GetNBE(); ++i) {
            const Element& e = mesh.GetBdrElement(i);
            for (int v : e.v) {
                if (pass == 0 && e.attr == Attr::DIRICHLET) {
                    // Задаем вершине перемещения по каждому направлению
                    set(2 * v, e.value[0]);
                    set(2 * v + 1, e.value[1]);
                } else if (pass == 1 && e.attr == Attr::FIXED) { 
                    // Закрепляем вершину по обоим степеням свободы
                    set(2 * v, 0.0);
                    set(2 * v + 1, 0.0);
                } else if (pass == 1 && e.attr == Attr::FIXED_X) { // Отдельные фиксакции по направлению
                    set(2 * v, 0.0);
                } else if (pass == 1 && e.attr == Attr::FIXED_Y) {
                    set(2 * v + 1, 0.0);
                }
            }
        }
    }

    // Узловые закрепления (например, из файла FC) - последними, они важнее условий на граничных элементах
    for (const NodeRestraint& r : mesh.GetNodeRestraints())
        for (int c = 0; c < 2; ++c)
            if (r.fixed[c])
                set(2 * r.v + c, r.value[c]);

    const int n_fixed = std::count(fixed.begin(), fixed.end(), 1);
    if (n_fixed == 0)
        ComplainAndExit("No FIXED / DIRICHLET / FIXED_X / FIXED_Y boundary and no node restraints: "
                        "the body can move as a rigid body");

    return {std::move(fixed), std::move(g), n_fixed};
}

void Matrix::ApplyBoundaryConditions(const Mesh& mesh, std::vector<double>& rhs) {
    if (rhs.size() != n || rhs.size() != 2 * static_cast<std::size_t>(mesh.GetNV()))
        ComplainAndExit("Matrix::ApplyBoundaryConditions: incompatible matrix, mesh or RHS size");

    const auto conditions = CollectDirichletConditions(mesh);
    for (int i = 0; i < n; ++i)
        ApplyDirichletRow(i, row_ptr.data(), col.data(), val.data(),
                          conditions.fixed.data(), conditions.values.data(), rhs.data());
    Message(std::format("Boundary conditions: {} of {} unknowns fixed\n", conditions.count, n));
}

void Matrix::Mult(const std::vector<double>& x, std::vector<double>& y) const {
    y.resize(n);
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        for (int p = row_ptr[i]; p < row_ptr[i + 1]; ++p)
            s += val[p] * x[col[p]];
        y[i] = s;
    }
}

double Matrix::operator()(int i, int j) const {
    const int p = Find(i, j);
    return p < 0 ? 0.0 : val[p];
}

std::vector<double> Matrix::Diagonal() const {
    std::vector<double> d(n);
    for (int i = 0; i < n; ++i)
        d[i] = (*this)(i, i);
    return d;
}

double Matrix::Asymmetry() const {
    double diff = 0.0, max = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int p = row_ptr[i]; p < row_ptr[i + 1]; ++p) {
            diff = std::max(diff, std::abs(val[p] - (*this)(col[p], i)));
            max = std::max(max, std::abs(val[p]));
        }
    }
    return max > 0.0 ? diff / max : 0.0;
}
