#ifndef DRIVER_H
#define DRIVER_H

#include <string>
#include <vector>
#include <memory>
#include <optional>

#include "mesh/mesh.h"
#include "parametres.h"
#include "fem/fem.h"

// Хранит все данные расчета (параметры, сетку, решение) и запускает его этапы. main работает только через драйвер
class Driver {
    public:
        // Читает параметры запуска из TOML-файла и задает число потоков OpenMP.
        Driver(const std::string& param_file);

        // Получает сетку по [mesh] source и file: triangulate - генератор строит сетку по границе из .bdr или .csv;
        // read - готовая сетка из .vtk или .fc (CAE Fidesys, из него же материал и вид плоской задачи).
        // Затем перенумеровывает вершины (если [mesh] renumber), проверяет и сохраняет в meshes/<имя файла без расширения>.vtk
        void CreateMesh();

        // Решает задачу теории упругости на построенной сетке: сборка матрицы жесткости и правой части,
        // граничные условия, метод сопряженных градиентов. Перемещения сохраняются в драйвере
        void Solve();

        // Сохраняет решение в results/<имя>.vtk и, если задан [profile], в results/<имя>.profile.csv
        void SaveSolution() const;

        // Перемещения: ux, uy вершины v - [2v], [2v + 1]
        const std::vector<double>& GetDisplacements() const { return solution; }

        // Напряжения (σxx, σyy, τxy) и деформации (εxx, εyy, γxy) в вершинах, по 3 компоненты на вершину
        std::vector<double> GetStress() const;
        std::vector<double> GetDeformations() const;

    private:
        RunParam config;
        FemParam fem_param;

        // Материал и вид плоской задачи из входного файла (fc), если заданы - важнее [fem]
        std::optional<double> file_E, file_nu;
        std::optional<PlaneMode> file_plane;

        std::string name;               // имя задачи - входной файл без папок и расширения
        std::unique_ptr<Mesh> mesh = nullptr;
        std::vector<double> solution;   // перемещения в вершинах
        ElementStrainStress element_fields;
};

#endif // DRIVER_H
