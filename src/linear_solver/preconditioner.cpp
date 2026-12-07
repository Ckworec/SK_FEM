#include "preconditioner.h"

#include <stdexcept>
#include <utility>

#include "driver/parametres.h"

void JacobiPreconditioner::Init(sycl::queue& device_queue, DeviceCsr matrix) {
    auto diagonal = std::make_unique<DeviceArray<double>>(device_queue, matrix.size);

    if (matrix.size != 0) {
        DeviceArray<int> invalid(device_queue, 1);
        int* error = invalid.Get();
        double* inv = diagonal->Get();

        device_queue.fill(error, 0, 1);

        device_queue.parallel_for(sycl::range<1>{matrix.size}, [=](sycl::id<1> item) {
            const std::size_t row = item[0];
            double value = 0.0;

            for (int j = matrix.rows[row]; j < matrix.rows[row + 1]; ++j) {
                if (matrix.columns[j] == static_cast<int>(row)) {
                    value = matrix.values[j];
                    break;
                }
            }

            const double inverse = 1.0 / value;

            if (!(value > 0.0) || !sycl::isfinite(value) || !sycl::isfinite(inverse)) {
                using ErrorFlag = sycl::atomic_ref<int, sycl::memory_order::relaxed,
                    sycl::memory_scope::device, sycl::access::address_space::global_space>;

                ErrorFlag(*error).store(1);
                return;
            }
            inv[row] = inverse;
        });

        int host_error = 0;
        device_queue.memcpy(&host_error, error, sizeof(host_error)).wait_and_throw();

        if (host_error)
            throw std::runtime_error("JacobiPreconditioner: expected a finite positive diagonal with finite reciprocals");
    }

    inv_diag = std::move(diagonal);
    queue = &device_queue;
    size = matrix.size;
}

void JacobiPreconditioner::ApplyPrecond(const double* r, double* z) const {
    const double* inv = inv_diag->Get();
    
    queue->parallel_for(sycl::range<1>{size}, [=](sycl::id<1> i) {
        z[i] = inv[i] * r[i];
    });
}

std::unique_ptr<Preconditioner> MakePreconditioner(PreconditionerType type) {
    switch (type) {
        case PreconditionerType::None:
            return nullptr;
        case PreconditionerType::Jacobi:
            return std::make_unique<JacobiPreconditioner>();
    }
    throw std::invalid_argument("Unknown preconditioner type");
}
