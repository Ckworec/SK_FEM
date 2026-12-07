#include "driver.h"

#include <vector>
#include <utility>
#include <string>
#include <format>
#include <filesystem>

#include <omp.h>

#include "common/common.h"
#include "readers/reader.h"
#include "fem/fem.h"
#include "readers/profile.h"
#include "linear_solver/solver.h"

namespace {

// Решает задачу теории упругости на сетке: глобальная матрица жесткости, правая часть, главные условия, CG.
// u - перемещения в вершинах. Возвращает true, если CG сошелся
bool SolveElasticity(const Mesh& mesh, const FemParam& param, std::vector<double>& u,
                     ElementStrainStress& fields) {
    const Material mat(param);

    std::vector<double> rhs;
    AssembleRHS(mesh, rhs);

    CGSolver cg;
    cg.InitElasticity(mesh, mat, rhs, param.solver);
    u.clear();
    return cg.Solve(u, fields);
}

// Поля решения для VTK из уже вычисленных узловых значений
std::vector<PointField> SolutionFields(const std::vector<double>& u, const std::vector<double>& strain,
                                       const std::vector<double>& stress) {
    const int nv = u.size() / 2;
    std::vector<PointField> fields = {{"Перемещение", 2, u}};

    // Компонента c тензора из массива по 3 компоненты на вершину
    auto component = [&](const char* field_name, const std::vector<double>& data, int c) {
        PointField f{field_name, 1, std::vector<double>(nv)};
        for (int v = 0; v < nv; ++v)
            f.data[v] = data[3 * v + c];
        fields.push_back(std::move(f));
    };
    
    component("Деформация XX", strain, 0);
    component("Деформация YY", strain, 1);
    component("Деформация сдвига XY", strain, 2);
    component("Напряжение XX", stress, 0);
    component("Напряжение YY", stress, 1);
    component("Напряжение XY", stress, 2);

    return fields;
}

// Поля решения в ячейках для VTK: деформации и напряжения в каждой ячейке без усреднения между соседями
// (как значения по элементам в Fidesys). Видна зона, где величина меняет знак внутри одного-двух слоев ячеек
std::vector<PointField> ElementFields(const ElementStrainStress& values) {
    const auto& strain = values.strain;
    const auto& stress = values.stress;
    const int ne = strain.size() / 3;
    std::vector<PointField> fields;

    auto component = [&](const char* field_name, const std::vector<double>& data, int c) {
        PointField f{field_name, 1, std::vector<double>(ne)};
        for (int i = 0; i < ne; ++i)
            f.data[i] = data[3 * i + c];
        fields.push_back(std::move(f));
    };

    component("Деформация XX (элементы)", strain, 0);
    component("Деформация YY (элементы)", strain, 1);
    component("Деформация сдвига XY (элементы)", strain, 2);
    component("Напряжение XX (элементы)", stress, 0);
    component("Напряжение YY (элементы)", stress, 1);
    component("Напряжение XY (элементы)", stress, 2);

    return fields;
}

} // namespace

Driver::Driver(const std::string& param_file) : config(ReadRunParam(param_file)) {
    if (config.general.threads > 0)
        omp_set_num_threads(config.general.threads);
}

void Driver::CreateMesh() {
    const MeshParam& mesh_param = config.mesh;

    // Имя задачи - имя файла без папок и расширения: сетка и решение сохраняются в meshes/<name>.vtk, results/<name>.vtk
    name = std::filesystem::path(mesh_param.file).stem().string();

    Message(std::format("=== {} ===\n", name));
    mesh = std::make_unique<Mesh>();
    if (mesh_param.source == MeshSource::Triangulate) {
        mesh->Triangulation(mesh_param);   // внутри строится и исправляется сетка (если mesh_param.fix)
    } else if (mesh_param.Extension() == ".vtk") {
        *mesh = ReadVTK(InputPath(mesh_param.file));
    } else {
        FcModel model = ReadFC(InputPath(mesh_param.file));
        *mesh = std::move(model.mesh);
        file_E = model.E;
        file_nu = model.nu;
        file_plane = model.plane;
    }

    if (mesh_param.renumber)
        mesh->RenumberVertices();
    if (mesh_param.check_mesh && !mesh->CheckMesh(mesh_param))
        ComplainAndExit(std::format("Mesh check failed for {}. See the mesh report above.", name));
    const std::string path = MeshPath(name);
    mesh->SaveVTK(path);
    Message(std::format("Saved {}\n\n", path));
}

void Driver::Solve() {
    if (!mesh)
        ComplainAndExit("Driver::Solve: the mesh is not built, call CreateMesh first");

    fem_param = config.fem;

    // Материал и вид плоской задачи из входного файла (fc) важнее [fem]
    if (file_E)
        fem_param.E = *file_E;
    if (file_nu)
        fem_param.nu = *file_nu;
    if (file_plane)
        fem_param.plane = *file_plane;

    Message(std::format("=== {}: linear elasticity, plane {}, E = {:g}, nu = {:g}{} ===\n", name,
                        fem_param.plane == PlaneMode::Stress ? "stress" : "strain", fem_param.E, fem_param.nu,
                        file_E || file_nu || file_plane ? " (partly from the input file)" : ""));

    if (!SolveElasticity(*mesh, fem_param, solution, element_fields))
        Message("WARNING: CG did not converge, the solution is inaccurate\n");
}

void Driver::SaveSolution() const {
    if (solution.empty())
        ComplainAndExit("Driver::SaveSolution: no solution, call Solve first");

    const std::string path = ResultPath(name);
    std::vector<double> strain, stress;

    ComputeConsistentStrainStress(*mesh, fem_param, solution, strain, stress);
    mesh->SaveVTK(path, SolutionFields(solution, strain, stress), ElementFields(element_fields));

    if (config.general.profile)
        SaveLineProfile(std::filesystem::path(path).replace_extension(".profile.csv").string(),
                        *mesh, *config.general.profile, fem_param, solution, strain, stress);

    Message(std::format("Saved {}\n\n", path));
}

std::vector<double> Driver::GetStress() const {
    std::vector<double> strain, stress;
    ComputeConsistentStrainStress(*mesh, fem_param, solution, strain, stress);
    return stress;
}

std::vector<double> Driver::GetDeformations() const {
    std::vector<double> strain, stress;
    ComputeConsistentStrainStress(*mesh, fem_param, solution, strain, stress);
    return strain;
}
