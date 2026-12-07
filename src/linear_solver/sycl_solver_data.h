#ifndef SYCL_SOLVER_DATA_H
#define SYCL_SOLVER_DATA_H

#include <cstddef>
#include <new>

#include <sycl/sycl.hpp>

enum class SolverDevice;
sycl::queue MakeSolverQueue(SolverDevice type);

// Представление CSR в памяти устройства. Захватывается по значению в ядре.
struct DeviceCsr {
    const int* rows;
    const int* columns;
    const double* values;
    std::size_t size;

    double RowDot(std::size_t row, const double* x) const {
        double sum = 0.0;
        for (int j = rows[row]; j < rows[row + 1]; ++j)
            sum += values[j] * x[columns[j]];
        return sum;
    }
};

// Буфер выделяется при инициализации и живёт до освобождения решателя.
template<class T>
class DeviceArray {
    public:
        DeviceArray(sycl::queue& queue, std::size_t count)
            : queue(queue), data(count == 0 ? nullptr : sycl::malloc_device<T>(count, queue)) {
            if (count != 0 && !data)
                throw std::bad_alloc{};
        }

        DeviceArray(const DeviceArray&) = delete;
        DeviceArray& operator=(const DeviceArray&) = delete;

        ~DeviceArray() {
            if (data) {
                queue.wait();
                sycl::free(data, queue);
            }
        }

        T* Get() const { return data; }

    private:
        sycl::queue& queue;
        T* data;
};

struct DeviceMatrix {
    DeviceMatrix(sycl::queue& queue, std::size_t n, std::size_t nonzeros)
        : size(n), nnz(nonzeros), rows(queue, n + 1), columns(queue, nnz), values(queue, nnz) {}

    DeviceCsr View() const { return {rows.Get(), columns.Get(), values.Get(), size}; }

    const std::size_t size, nnz;
    DeviceArray<int> rows, columns;
    DeviceArray<double> values;
};

#endif // SYCL_SOLVER_DATA_H
