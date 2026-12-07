#ifndef SOLVER_H
#define SOLVER_H

#include <memory>
#include <vector>

class Matrix;
class Mesh;
class Preconditioner;
struct SolverParam;
struct Material;
struct ElementStrainStress;

// Метод сопряженных градиентов для симметричной положительно определенной матрицы.
// Порядок работы: Init - Solve (сколько угодно раз) - Destroy.
class CGSolver {
    public:
        CGSolver();
        ~CGSolver();

        // Загружает матрицу и готовит рабочие векторы на выбранном устройстве.
        void Init(const Matrix& A, const SolverParam& param);

        // Принимает владение предобусловливателем. nullptr задаёт обычный CG.
        void Init(const Matrix& A, const SolverParam& param, std::unique_ptr<Preconditioner> preconditioner);

        // Собирает и закрепляет систему упругости на устройстве, загружает объемные и граничные нагрузки.
        void InitElasticity(const Mesh& mesh, const Material& mat, const std::vector<double>& rhs,
                            const SolverParam& param);

        // Решает A x = b. x - начальное приближение (если размер не совпадает с матрицей - нулевое).
        // Возвращает true, если невязка стала меньше tol за max_iter итераций
        bool Solve(const std::vector<double>& b, std::vector<double>& x);
        // Для InitElasticity. Вычисляет поля по элементам на устройстве после последней итерации.
        bool Solve(std::vector<double>& x, ElementStrainStress& fields);

        // Освобождает предобусловливатель и рабочие векторы, отвязывает матрицу.
        void Destroy();

        int GetIterations() const { return iterations; }
        double GetResidual() const { return residual; }     // относительная невязка после Solve

    private:
        struct DeviceState;
        bool SolveImpl(std::vector<double>& x, ElementStrainStress* fields);
        std::unique_ptr<DeviceState> state;
        double tol = 1e-10;
        int max_iter = 10000;

        int iterations = 0;
        double residual = 0.0;
};

#endif // SOLVER_H
