#include "solver.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <format>
#include <stdexcept>
#include <utility>

#include "common/common.h"
#include "matrix.h"
#include "driver/parametres.h"
#include "preconditioner.h"
#include "fem/sycl_fem.h"

sycl::queue MakeSolverQueue(SolverDevice type) {
    const bool gpu = type == SolverDevice::GPU;
    const auto device_type = gpu ? sycl::info::device_type::gpu : sycl::info::device_type::cpu;

    for (const sycl::device& device : sycl::device::get_devices(device_type)) {
        if (gpu && device.get_backend() != sycl::backend::ext_oneapi_cuda)
            continue;
        if (!device.has(sycl::aspect::fp64) || !device.has(sycl::aspect::usm_device_allocations))
            continue;

        auto on_async_error = [](sycl::exception_list errors) {
            if (errors.size() != 0)
                std::rethrow_exception(*errors.begin());
        };
        return sycl::queue{device, on_async_error, sycl::property::queue::in_order{}};
    }

    throw std::runtime_error(gpu ? "SYCL: no NVIDIA CUDA device with FP64 and device USM"
                                 : "SYCL: no CPU device with FP64 and device USM");
}

namespace {

using Clock = std::chrono::steady_clock;

std::size_t WorkGroupSize(const sycl::device& device, int requested) {
    const auto limit = device.get_info<sycl::info::device::max_work_group_size>();

    if (requested < 0 || static_cast<std::size_t>(requested) > limit)
        throw std::invalid_argument(std::format("[solver] work_group_size: expected 0 to {} for the selected device", limit));
    
    const std::size_t automatic = device.is_gpu() ? 128 : 64;

    return requested == 0 ? std::min(limit, automatic) : static_cast<std::size_t>(requested);
}

std::size_t WorkGroupCount(const sycl::device& device, std::size_t size, std::size_t local) {
    // Ограничиваем число частичных сумм. Обе редукции обходят данные с шагом всей сетки запуска.
    const std::size_t target_groups = 8 * device.get_info<sycl::info::device::max_compute_units>();

    return std::max(std::size_t{1}, std::min((size + local - 1) / local, target_groups));
}

struct Stats {
    double rr;
    double rz;
    double b2;
    double pap;
};

} // namespace

struct CGSolver::DeviceState {
    DeviceState(std::size_t n, const SolverParam& param, std::unique_ptr<Preconditioner> preconditioner)
        : queue(MakeSolverQueue(param.device)), size(n),
          local(WorkGroupSize(queue.get_device(), param.work_group_size)),
          groups(WorkGroupCount(queue.get_device(), size, local)),
          grid(sycl::range<1>{groups * local}, sycl::range<1>{local}),
          final_grid(sycl::range<1>{local}, sycl::range<1>{local}),
          b(queue, size), x(queue, size), r(queue, size), z(queue, preconditioner ? size : 0),
          p(queue, size), Ap(queue, size), partial(queue, groups), stats(queue, 1),
          precond(std::move(preconditioner)) {}

    void Prepare() {
        if (size == 0)
            return;

        queue.fill(stats.Get(), Stats{}, 1);

        if (precond)
            precond->Init(queue, matrix->View());

        queue.wait_and_throw();
    }

    void ReportSetup(SolverDevice device, double seconds) const {
        Message(std::format("SYCL {}: {}, work-group {}, CG setup {:.3f} s\n",
                            device == SolverDevice::CPU ? "CPU" : "GPU (CUDA)",
                            queue.get_device().get_info<sycl::info::device::name>(), local, seconds));
    }

    Stats ReadStats() {
        Stats result;

        queue.memcpy(&result, stats.Get(), sizeof(result)).wait_and_throw();

        return result;
    }

    void SpmvAndDot();

    template<bool Initial>
    void Measure(const double* z_or_r);

    sycl::queue queue;
    const std::size_t size, local, groups;
    const sycl::nd_range<1> grid, final_grid;
    std::unique_ptr<DeviceMatrix> matrix;
    std::unique_ptr<DeviceElasticity> elasticity;
    DeviceArray<double> b, x, r, z, p, Ap;
    DeviceArray<Stats> partial, stats;
    std::unique_ptr<Preconditioner> precond;
};

void CGSolver::DeviceState::SpmvAndDot() {
    const auto csr = matrix->View();
    const double* direction = p.Get();
    double* product = Ap.Get();
    Stats* sums = partial.Get();
    Stats* result = stats.Get();
    const auto slots = groups;

    // Рабочий элемент обрабатывает строки CSR и сразу накапливает свой вклад в p^T A p.
    queue.parallel_for(grid, [=](sycl::nd_item<1> item) {
        double sum = 0.0;

        for (std::size_t i = item.get_global_linear_id(); i < csr.size; i += item.get_global_range(0)) {
            const double value = csr.RowDot(i, direction);
            product[i] = value;
            sum += direction[i] * value;
        }

        const double total = sycl::reduce_over_group(item.get_group(), sum, sycl::plus<double>{});

        if (item.get_local_linear_id() == 0)
            sums[item.get_group_linear_id()].pap = total;
    });

    queue.parallel_for(final_grid, [=](sycl::nd_item<1> item) {
        const auto lane = item.get_local_linear_id();
        double sum = 0.0;

        for (std::size_t i = lane; i < slots; i += item.get_local_range(0))
            sum += sums[i].pap;
        
        const double total = sycl::reduce_over_group(item.get_group(), sum, sycl::plus<double>{});

        if (lane == 0)
            result->pap = total;
    });
}

template<bool Initial>
void CGSolver::DeviceState::Measure(const double* z_or_r) {
    const auto length = size;
    const auto slots = groups;
    const double* rhs = b.Get();
    const double* defect = r.Get();
    double* direction = p.Get();
    Stats* sums = partial.Get();
    Stats* result = stats.Get();

    // Норма невязки и скалярное произведение r^T z используют один проход по векторам.
    queue.parallel_for(grid, [=](sycl::nd_item<1> item) {
        double rr = 0.0, rz = 0.0, b2 = 0.0;

        for (std::size_t i = item.get_global_linear_id(); i < length; i += item.get_global_range(0)) {
            rr += defect[i] * defect[i];
            rz += defect[i] * z_or_r[i];

            if constexpr (Initial) {
                direction[i] = z_or_r[i];
                b2 += rhs[i] * rhs[i];
            }
        }

        const auto group = item.get_group();
        rr = sycl::reduce_over_group(group, rr, sycl::plus<double>{});
        rz = sycl::reduce_over_group(group, rz, sycl::plus<double>{});

        if constexpr (Initial)
            b2 = sycl::reduce_over_group(group, b2, sycl::plus<double>{});

        if (item.get_local_linear_id() == 0) {
            const auto i = item.get_group_linear_id();
            sums[i].rr = rr;
            sums[i].rz = rz;

            if constexpr (Initial)
                sums[i].b2 = b2;
        }
    });

    queue.parallel_for(final_grid, [=](sycl::nd_item<1> item) {
        const auto lane = item.get_local_linear_id();
        double rr = 0.0, rz = 0.0, b2 = 0.0;
        for (std::size_t i = lane; i < slots; i += item.get_local_range(0)) {
            rr += sums[i].rr;
            rz += sums[i].rz;
            if constexpr (Initial)
                b2 += sums[i].b2;
        }

        const auto group = item.get_group();
        rr = sycl::reduce_over_group(group, rr, sycl::plus<double>{});
        rz = sycl::reduce_over_group(group, rz, sycl::plus<double>{});

        if constexpr (Initial)
            b2 = sycl::reduce_over_group(group, b2, sycl::plus<double>{});
        if (lane == 0) {
            result->rr = rr;
            result->rz = rz;

            if constexpr (Initial)
                result->b2 = b2;
        }
    });
}

CGSolver::CGSolver() = default;
CGSolver::~CGSolver() = default;

void CGSolver::Init(const Matrix& matrix, const SolverParam& param) {
    Init(matrix, param, MakePreconditioner(param.preconditioner));
}

namespace {

void ValidateSolverParam(const SolverParam& param) {
    if (!(param.tol > 0.0) || !std::isfinite(param.tol) || param.max_iter <= 0)
        throw std::invalid_argument("CGSolver::Init: expected a finite positive tolerance and iteration limit > 0");
}

} // namespace

void CGSolver::Init(const Matrix& matrix, const SolverParam& param, std::unique_ptr<Preconditioner> preconditioner) {
    ValidateSolverParam(param);

    const auto start = Clock::now();
    auto next = std::make_unique<DeviceState>(matrix.Size(), param, std::move(preconditioner));
    auto& queue = next->queue;
    next->matrix = std::make_unique<DeviceMatrix>(queue, matrix.Size(), matrix.NNZ());

    if (matrix.Size() != 0)
        queue.copy(matrix.RowPtr().data(), next->matrix->rows.Get(), matrix.RowPtr().size());

    if (matrix.NNZ() != 0) {
        queue.copy(matrix.Columns().data(), next->matrix->columns.Get(), matrix.Columns().size());
        queue.copy(matrix.Values().data(), next->matrix->values.Get(), matrix.Values().size());
    }

    next->Prepare();
    next->ReportSetup(param.device, std::chrono::duration<double>(Clock::now() - start).count());
    tol = param.tol;
    max_iter = param.max_iter;
    state = std::move(next);
}

void CGSolver::InitElasticity(const Mesh& mesh, const Material& mat, const std::vector<double>& rhs,
                              const SolverParam& param) {
    ValidateSolverParam(param);

    const auto n = 2 * static_cast<std::size_t>(mesh.GetNV());

    if (rhs.size() != n)
        throw std::invalid_argument("CGSolver::InitElasticity: incompatible mesh and RHS size");

    const auto start = Clock::now();
    auto next = std::make_unique<DeviceState>(n, param, MakePreconditioner(param.preconditioner));
    auto& queue = next->queue;
    next->elasticity = std::make_unique<DeviceElasticity>(queue, mesh, mat);
    const auto assembly_start = Clock::now();
    next->matrix = next->elasticity->Assemble(mesh);

    if (n != 0)
        queue.copy(rhs.data(), next->b.Get(), n);

    ApplyDeviceBoundaryConditions(queue, mesh, *next->matrix, next->b.Get());
    const auto assembly_end = Clock::now();
    next->Prepare();
    const auto setup = (assembly_start - start) + (Clock::now() - assembly_end);
    next->ReportSetup(param.device, std::chrono::duration<double>(setup).count());
    tol = param.tol;
    max_iter = param.max_iter;
    state = std::move(next);
}

bool CGSolver::Solve(const std::vector<double>& b, std::vector<double>& x) {
    if (!state || state->elasticity)
        throw std::logic_error("CGSolver::Solve: call Init for a matrix and RHS solve");

    if (b.size() != state->size)
        throw std::invalid_argument(std::format("CGSolver::Solve: right-hand side size {} != {}", b.size(), state->size));
    
        if (!b.empty())
        state->queue.copy(b.data(), state->b.Get(), b.size());

    return SolveImpl(x, nullptr);
}

bool CGSolver::Solve(std::vector<double>& x, ElementStrainStress& fields) {
    if (!state || !state->elasticity)
        throw std::logic_error("CGSolver::Solve: call InitElasticity for an elasticity solve");

    return SolveImpl(x, &fields);
}

bool CGSolver::SolveImpl(std::vector<double>& x, ElementStrainStress* fields) {
    const auto n = state->size;
    iterations = 0;
    residual = 0.0;

    if (n == 0) {
        x.clear();
        return true;
    }

    const auto start = Clock::now();
    auto& queue = state->queue;
    const auto& precond = state->precond;
    const auto matrix = state->matrix->View();
    const double* rhs = state->b.Get();
    double* solution = state->x.Get();
    double* r = state->r.Get();
    double* z = state->z.Get();
    double* direction = state->p.Get();
    const double* product = state->Ap.Get();
    const Stats* device_stats = state->stats.Get();
    const double* z_or_r = precond ? z : r;
    const bool has_guess = x.size() == n;
    const sycl::range<1> vector_range{n};

    if (has_guess)
        queue.copy(x.data(), solution, n);
    else
        queue.fill(solution, 0.0, n);

    queue.parallel_for(vector_range, [=](sycl::id<1> i) {
        r[i] = rhs[i] - (has_guess ? matrix.RowDot(i[0], solution) : 0.0);
    });

    if (precond)
        precond->ApplyPrecond(r, z);

    state->Measure<true>(z_or_r);
    Stats latest = state->ReadStats();
    const double b_norm = std::sqrt(latest.b2);

    if (b_norm == 0.0) {
        x.assign(n, 0.0);
        if (fields) {
            if (has_guess)
                queue.fill(solution, 0.0, n);
            state->elasticity->ComputeElementStrainStress(solution, *fields);
        }
        return true;
    }

    if (!std::isfinite(b_norm))
        throw std::runtime_error("CGSolver: non-finite right-hand side norm");

    residual = std::sqrt(latest.rr) / b_norm;
    
    while (residual >= tol && iterations < max_iter) {
        const double rho = latest.rz;
        if (!(rho > 0.0) || !std::isfinite(rho))
            throw std::runtime_error("CGSolver: nonpositive or non-finite r^T z");

        state->SpmvAndDot();
        queue.parallel_for(vector_range, [=](sycl::id<1> i) {
            const double pap = device_stats->pap;
            const double alpha = rho / pap;

            if (pap > 0.0 && sycl::isfinite(pap) && sycl::isfinite(alpha)) {
                solution[i] += alpha * direction[i];
                r[i] -= alpha * product[i];
            }
        });

        if (precond)
            precond->ApplyPrecond(r, z);

        state->Measure<false>(z_or_r);
        latest = state->ReadStats(); // Единственное ожидание хоста на итерации.

        if (!(latest.pap > 0.0) || !std::isfinite(latest.pap) || !std::isfinite(rho / latest.pap))
            throw std::runtime_error(std::format("CGSolver: invalid p^T A p or alpha at iteration {}", iterations + 1));
        
        ++iterations;
        residual = std::sqrt(latest.rr) / b_norm;
        if (residual < tol || iterations == max_iter)
            break;

        const double beta = latest.rz / rho;
        if (!(beta > 0.0) || !std::isfinite(beta))
            throw std::runtime_error("CGSolver: nonpositive or non-finite beta");

        queue.parallel_for(vector_range, [=](sycl::id<1> i) {
            direction[i] = z_or_r[i] + beta * direction[i];
        });
    }
    
    if (!std::isfinite(residual))
        throw std::runtime_error("CGSolver: non-finite relative residual");

    const auto end = Clock::now();
    if (fields) {
        state->elasticity->ComputeElementStrainStress(solution, *fields);
        Message(std::format("SYCL element strain and stress: {:.3f} s\n",
                            std::chrono::duration<double>(Clock::now() - end).count()));
    }
    const auto download_start = Clock::now();
    x.resize(n);
    queue.copy(solution, x.data(), n).wait_and_throw();

    const bool ok = residual < tol;
    const std::string name = precond ? std::format("CG ({})", precond->Name()) : "CG";
    Message(std::format("{}: {} iterations, relative residual {:.3e}, time {:.3f} s{}\n",
                        name, iterations, residual, std::chrono::duration<double>((end - start) + (Clock::now() - download_start)).count(),
                        ok ? "" : std::format(" - NOT CONVERGED (tol {:g}, max_iter {})", tol, max_iter)));
    return ok;
}

void CGSolver::Destroy() {
    state.reset();
}
