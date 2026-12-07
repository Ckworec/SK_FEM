#ifndef MATRIX_H
#define MATRIX_H

#include <vector>

#include "mesh/mesh.h"
#include "fem/fem.h"

// Разреженная квадратная матрица в формате CSR.Здесь - глобальная матрица жесткости плоской задачи теории упругости:
// у вершины v степени свободы 2v (ux) и 2v + 1 (uy), портрет строится по связям вершин через общие ячейки
class Matrix {
    public:
        // Строит портрет по сетке и собирает глобальную матрицу жесткости из локальных (ElementStiffness).
        // Сборка на SYCL CPU: ячейки одного цвета (Mesh::ColorElements) не имеют общих вершин,
        // поэтому пишут в разные элементы матрицы и обрабатываются одновременно без блокировок
        void Assemble(const Mesh& mesh, const Material& mat);

        // Собирает глобальную матрицу масс C_ij = ∫ N_i N_j dΩ (одна степень свободы на вершину, размер - число вершин)
        // для метода согласованных результантов. C симметрична и положительно определена, C_ij != 0, только если
        // вершины i и j принадлежат одной ячейке
        void AssembleMass(const Mesh& mesh);

        // Главные граничные условия: FIXED (u = 0), DIRICHLET (u = value), FIXED_X (ux = 0), FIXED_Y (uy = 0)
        // на граничных элементах и узловые закрепления сетки (они важнее).
        // Строка и столбец закрепленной степени свободы k обнуляются (кроме диагонали), из правой части вычитается
        // столбец, умноженный на заданное значение, rhs[k] = A(k, k) * значение. Матрица остается симметричной
        // и положительно определенной. На вершине с несколькими условиями FIXED и катки важнее DIRICHLET.
        // Если ни одного закрепления нет, задача вырождена (жесткие смещения) - программа завершается с ошибкой
        void ApplyBoundaryConditions(const Mesh& mesh, std::vector<double>& rhs);

        // y = A x
        void Mult(const std::vector<double>& x, std::vector<double>& y) const;

        int Size() const { return n; }
        int NNZ() const { return val.size(); }

        // Элемент (i, j), 0 - если его нет в портрете
        double operator()(int i, int j) const;

        std::vector<double> Diagonal() const;

        // Наибольшая разность |A(i, j) - A(j, i)|, отнесенная к наибольшему |A(i, j)| (для проверки)
        double Asymmetry() const;

        const std::vector<int>& RowPtr() const { return row_ptr; }
        const std::vector<int>& Columns() const { return col; }
        const std::vector<double>& Values() const { return val; }

    private:
        // dofs - степеней свободы на вершину (2 - матрица жесткости, 1 - матрица масс)
        void BuildPattern(const Mesh& mesh, int dofs);

        // Номер элемента (i, j) в val, -1 - если его нет в портрете
        int Find(int i, int j) const;

        int n = 0;
        std::vector<int> row_ptr;
        std::vector<int> col;
        std::vector<double> val;
};

#endif // MATRIX_H
