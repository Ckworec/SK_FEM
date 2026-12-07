#ifndef PRECONDITIONER_H
#define PRECONDITIONER_H

#include <memory>
#include <string_view>

#include "sycl_solver_data.h"

enum class PreconditionerType;

// Предобусловливатель для CG задаёт симметричный положительно определённый оператор M^-1.
class Preconditioner {
    public:
        virtual ~Preconditioner() = default;

        // Готовит данные предобусловливателя в той же очереди, что использует CG.
        virtual void Init(sycl::queue& queue, DeviceCsr matrix) = 0;

        // Отправляет ядро для z = M^-1 r. r и z находятся в памяти устройства.
        virtual void ApplyPrecond(const double* r, double* z) const = 0;
        virtual std::string_view Name() const = 0;
};

class JacobiPreconditioner final : public Preconditioner {
    public:
        void Init(sycl::queue& queue, DeviceCsr matrix) override;
        void ApplyPrecond(const double* r, double* z) const override;
        std::string_view Name() const override { return "Jacobi"; }

    private:
        sycl::queue* queue = nullptr;
        std::size_t size = 0;
        std::unique_ptr<DeviceArray<double>> inv_diag;
};

std::unique_ptr<Preconditioner> MakePreconditioner(PreconditionerType type);

#endif // PRECONDITIONER_H
