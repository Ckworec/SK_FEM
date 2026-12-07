#ifndef FEM_H
#define FEM_H

#include <array>
#include <vector>

#include "mesh/mesh.h"
#include "transformation.h"
#include "driver/parametres.h"

// Плоская задача линейной теории упругости, толщина единичная.
// Неизвестные - перемещения узлов: у вершины v степени свободы 2v (ux) и 2v + 1 (uy).
// Деформации ε = (εxx, εyy, γxy), γxy = dux/dy + duy/dx; напряжения σ = (σxx, σyy, τxy) = D ε

// Матрица упругости D (3x3) для плоского напряженного или деформированного состояния
struct Material {
    explicit Material(const FemParam& param);

    double D[3][3] = {};
};

struct StrainStress {
    std::array<double, 3> strain = {};
    std::array<double, 3> stress = {};
};

struct ElementStrainStress {
    std::vector<double> strain;
    std::vector<double> stress;
};

// Деформации и напряжения в текущей точке ячейки по производным МКЭ-перемещений.
StrainStress EvaluateElementStrainStress(const Element& e, const Transformation& T,
                                         const Material& mat, const std::vector<double>& u);

// Локальная матрица жесткости ячейки K = ∫ B^T D B dΩ размером 2n x 2n (n - число узлов),
// хранится по строкам: K[(2a + i) * 2n + 2b + j] - связь компоненты i узла a с компонентой j узла b
void ElementStiffness(Transformation& T, const Material& mat, std::vector<double>& K);

// Локальная матрица масс ячейки M_ab = ∫ N_a N_b dΩ размером n x n (по строкам). У линейного треугольника площади A:
// A / 6 на диагонали, A / 12 вне ее
void ElementMass(Transformation& T, std::vector<double>& M);

// Вектор правой части (размер 2 * число вершин): распределенная нагрузка на граничных элементах NEUMANN
// ∫ N_a f ds и сосредоточенные силы в узлах. Закрепления учитываются при наложении условий Дирихле.
void AssembleRHS(const Mesh& mesh, std::vector<double>& rhs);

// Деформации и напряжения в вершинах методом согласованных результантов (L2-проекция разрывного поля ячеек
// на непрерывные функции формы). Для каждой компоненты ε_h ищутся узловые значения ε_j, для которых
// ∫ N_i (ε_h - Σ_j ε_j N_j) dΩ = 0 при всех i, то есть C ε = Σ, где C_ij = ∫ N_i N_j dΩ (Matrix::AssembleMass),
// Σ_i = ∫ N_i ε_h dΩ (у линейного треугольника - сумма ε_e A_e / 3 по ячейкам вершины). Системы решаются CG
// с параметрами param.solver. Проекция линейна, а D постоянна, поэтому напряжения в узлах - D ε
void ComputeConsistentStrainStress(const Mesh& mesh, const FemParam& param, const std::vector<double>& u,
                                   std::vector<double>& strain, std::vector<double>& stress);

// Деформации и напряжения в ячейках области без сглаживания между соседями: среднее по узлам ячейки
// (у линейного треугольника они постоянны в ячейке). strain, stress - по 3 компоненты на ячейку
void ComputeElementStrainStress(const Mesh& mesh, const Material& mat, const std::vector<double>& u,
                                std::vector<double>& strain, std::vector<double>& stress);

#endif // FEM_H
