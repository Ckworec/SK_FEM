#ifndef PARAM_H
#define PARAM_H

#include <array>
#include <optional>
#include <string>

// Параметры запуска читаются из TOML-файла (пример и описание полей - run/params.toml).
// RunParam загружает все секции из одного разбора файла.

// Откуда берется сетка: строится генератором по границе или читается готовой
enum class MeshSource { Triangulate, Read };

// Плоская задача теории упругости: плоское напряженное (тонкая пластина, σzz = 0)
// или плоское деформированное (длинное тело, εzz = 0) состояние
enum class PlaneMode { Stress, Strain };

enum class PreconditionerType { None, Jacobi };
enum class SolverDevice { CPU, GPU };

struct SolverParam {
    double tol = 1e-10;   // относительная невязка ||b - Ax|| / ||b||
    int max_iter = 10000;
    PreconditionerType preconditioner = PreconditionerType::Jacobi;
    SolverDevice device = SolverDevice::CPU;
    int work_group_size = 0; // 0 — выбрать размер рабочей группы автоматически
};

struct ProfileParam {
    double angle_deg = 0.0;
    std::array<double, 2> origin = {0.0, 0.0};
    int samples = 501;
    std::optional<std::array<double, 2>> s_range;
};

// Общие параметры расчета, хранятся в драйвере
class GeneralParam {
    public:
        GeneralParam() = default;
        explicit GeneralParam(const std::string& filename) { Read(filename); }

        void Read(const std::string& filename);

        // [general]
        int threads = 0;        // потоков OpenMP для вычисления профиля, 0 - по умолчанию
        std::optional<ProfileParam> profile;  // [profile]
};

// Параметры построения, исправления и проверки сетки, хранятся в сетке
class MeshParam {
    public:
        MeshParam() = default;
        explicit MeshParam(const std::string& filename) { Read(filename); }

        void Read(const std::string& filename);

        // [mesh]
        MeshSource source = MeshSource::Triangulate;
        std::string file;           // входной файл (путь относительно input_files), формат - по расширению:
                                    // triangulate - .bdr или .csv (граница), read - .vtk или .fc (готовая сетка)
        bool fix = true;           // исправлять ли сетку после построения (перебросы ребер и сглаживание)
        int smooth_iterations = 3;  // итераций лапласова сглаживания в каждом раунде исправления
        bool check_mesh = true;     // проверять ли сетку перед расчетом и печатать ли отчет (CheckMesh)
        double bad_quality = 0.3;   // элемент с качеством ниже порога считается плохим
        double size_spread = 0.5;   // допустимый разброс size / target_size: [1 - spread, 1 + spread]
        bool renumber = true;       // перенумеровывать ли вершины (RCM), чтобы матрица жесткости стала ленточной

        // Расширение file в нижнем регистре
        std::string Extension() const;
};

// Параметры задачи теории упругости и решателя, хранятся в драйвере
class FemParam {
    public:
        FemParam() = default;
        explicit FemParam(const std::string& filename) { Read(filename); }

        void Read(const std::string& filename);

        // [fem] - толщина единичная: нагрузка на границе задается на единицу длины
        double E = 2.1e11;                  // модуль Юнга
        double nu = 0.3;                    // коэффициент Пуассона
        PlaneMode plane = PlaneMode::Stress;

        // [solver] - метод сопряженных градиентов
        SolverParam solver;
};

struct RunParam {
    GeneralParam general;
    MeshParam mesh;
    FemParam fem;
};

RunParam ReadRunParam(const std::string& filename);

#endif // PARAM_H
