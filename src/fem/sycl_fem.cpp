#include "sycl_fem.h"

#include <algorithm>
#include <chrono>
#include <format>
#include <limits>
#include <stdexcept>

#include "linear_solver/boundary_conditions.h"
#include "common/common.h"
#include "element_math.h"
#include "linear_solver/matrix.h"

namespace {

using Clock = std::chrono::steady_clock;
using ElementMath::Grad;
constexpr int MaxNodes = Transformation::MAX_NODES;

struct VertexIncidence {
    std::vector<std::size_t> starts;
    std::vector<std::size_t> candidates;
    std::vector<int> cells;

    explicit VertexIncidence(const Mesh& mesh)
        : starts(mesh.GetNV() + std::size_t{1}), candidates(starts.size()) {
        for (int i = 0; i < mesh.GetNE(); ++i) {
            const Element& e = mesh.GetElement(i);
            for (int v : e.v) {
                ++starts[v + 1];
                candidates[v + 1] += e.size();
            }
        }
        for (int v = 0; v < mesh.GetNV(); ++v) {
            if (starts[v + 1] == 0)
                ComplainAndExit(std::format("Matrix: vertex {} does not belong to any element", v));
            starts[v + 1] += starts[v];
            candidates[v + 1] += candidates[v];
        }
        cells.resize(starts.back());
        auto next = starts;
        for (int i = 0; i < mesh.GetNE(); ++i)
            for (int v : mesh.GetElement(i).v)
                cells[next[v]++] = i;
    }
};

std::unique_ptr<DeviceMatrix> BuildStiffnessPattern(sycl::queue& queue, const Mesh& mesh,
                                                    const DeviceElement* elements) {
    const auto nv = static_cast<std::size_t>(mesh.GetNV());
    if (nv == 0) {
        auto matrix = std::make_unique<DeviceMatrix>(queue, 0, 0);
        queue.fill(matrix->rows.Get(), 0, 1).wait_and_throw();
        return matrix;
    }
    if (nv > std::numeric_limits<int>::max() / 2)
        throw std::length_error("Stiffness matrix: too many degrees of freedom for CSR indices");

    const VertexIncidence incidence(mesh);
    std::vector<int> counts(nv), bases(nv);
    DeviceArray<std::size_t> starts(queue, nv + 1), candidate_starts(queue, nv + 1);
    DeviceArray<int> incident(queue, incidence.cells.size()), neighbors(queue, incidence.candidates.back());
    DeviceArray<int> vertex_counts(queue, nv), vertex_bases(queue, nv);
    queue.copy(incidence.starts.data(), starts.Get(), incidence.starts.size());
    queue.copy(incidence.candidates.data(), candidate_starts.Get(), incidence.candidates.size());
    queue.copy(incidence.cells.data(), incident.Get(), incidence.cells.size());

    const auto* begin = starts.Get();
    const auto* offsets = candidate_starts.Get();
    const int* incident_cells = incident.Get();
    int* adjacent = neighbors.Get();
    int* count = vertex_counts.Get();
    queue.parallel_for(sycl::range<1>{nv}, [=](sycl::id<1> item) {
        const auto v = item[0];
        int* row = adjacent + offsets[v];
        int size = 0;
        for (auto p = begin[v]; p < begin[v + 1]; ++p) {
            const auto& e = elements[incident_cells[p]];
            for (int k = 0; k < e.size; ++k) {
                // Короткий список соседей на вершину. Вставляем узлы по порядку, пропуская повторы.
                const int w = e.vertices[k];
                int first = 0, last = size;
                while (first < last) {
                    const int middle = first + (last - first) / 2;
                    if (row[middle] < w)
                        first = middle + 1;
                    else
                        last = middle;
                }
                if (first < size && row[first] == w)
                    continue;
                for (int j = size; j > first; --j)
                    row[j] = row[j - 1];
                row[first] = w;
                ++size;
            }
        }
        count[v] = size;
    });
    queue.copy(count, counts.data(), nv).wait_and_throw();

    // Один префиксный проход по размерам строк. Соседи и столбцы остаются на устройстве.
    std::size_t nnz = 0;
    for (std::size_t v = 0; v < nv; ++v) {
        bases[v] = static_cast<int>(nnz);
        nnz += 4 * static_cast<std::size_t>(counts[v]);
        if (nnz > std::numeric_limits<int>::max())
            throw std::length_error("Stiffness matrix: too many nonzeros for CSR indices");
    }
    auto matrix = std::make_unique<DeviceMatrix>(queue, 2 * nv, nnz);
    queue.copy(bases.data(), vertex_bases.Get(), nv);
    const int* base = vertex_bases.Get();
    int* rows = matrix->rows.Get();
    int* columns = matrix->columns.Get();
    queue.parallel_for(sycl::range<1>{nv}, [=](sycl::id<1> item) {
        const auto v = item[0];
        const auto* row = adjacent + offsets[v];
        const int size = count[v], start = base[v];
        rows[2 * v] = start;
        rows[2 * v + 1] = start + 2 * size;
        if (v + 1 == nv)
            rows[2 * nv] = start + 4 * size;
        for (int k = 0; k < size; ++k) {
            columns[start + 2 * k] = columns[start + 2 * (size + k)] = 2 * row[k];
            columns[start + 2 * k + 1] = columns[start + 2 * (size + k) + 1] = 2 * row[k] + 1;
        }
    });
    queue.wait_and_throw();
    return matrix;
}

struct ReferencePoints {
    IntegrationPoint points[MaxNodes] = {};
    int size = 0;
};

ReferencePoints StiffnessPoints(Geometry geom) {
    const auto& rule = IntRule(geom, ElementMath::StiffnessOrder(geom));
    ReferencePoints result;
    result.size = rule.size();
    std::copy(rule.begin(), rule.end(), result.points);
    return result;
}

ReferencePoints ReferenceNodes(Geometry geom) {
    ReferencePoints result;
    result.size = Corners(geom);
    for (int k = 0; k < result.size; ++k)
        result.points[k] = ReferenceNode(geom, k);
    return result;
}

double CellGradients(const Point* points, const DeviceElement& e, const IntegrationPoint& ip, Grad* gradients) {
    double shape[MaxNodes];
    Grad reference[MaxNodes];
    ElementMath::ReferenceShape(e.geom, ip, shape, reference);
    const DenseMatrix J = ElementMath::Jacobian(points, e.size, 2, reference);
    DenseMatrix inv;
    const double det = ElementMath::InvertPlaneJacobian(J, inv);
    ElementMath::PhysicalGradient(reference, inv, e.size, gradients);
    return det;
}

int FindColumn(const int* columns, int first, int last, int col) {
    while (first < last) {
        const int middle = first + (last - first) / 2;
        if (columns[middle] < col)
            first = middle + 1;
        else
            last = middle;
    }
    return first;
}

} // namespace

DeviceElasticity::DeviceElasticity(sycl::queue& queue, const Mesh& mesh, const Material& mat)
    : queue(queue), element_count(mesh.GetNE()), points(queue, mesh.GetNV()), elements(queue, element_count),
      material(mat) {
    if (mesh.SpaceDimension() != 2)
        ComplainAndExit("Matrix::Assemble: only meshes in the plane are supported");

    std::vector<Point> coordinates(mesh.GetVertices().begin(), mesh.GetVertices().end());
    std::vector<DeviceElement> cells(element_count);
    for (int i = 0; i < element_count; ++i) {
        const Element& e = mesh.GetElement(i);
        if (!IsSupportedElement(e.geom, e.size()) || Dimension(e.geom) != 2)
            ComplainAndExit(std::format("Matrix: unsupported element {}", i));
        for (int v : e.v)
            if (v < 0 || v >= mesh.GetNV())
                ComplainAndExit(std::format("Matrix: invalid vertex {} in element {}", v, i));
        cells[i] = {e.geom, e.size(), {}};
        std::copy(e.v.begin(), e.v.end(), cells[i].vertices);
    }
    if (!coordinates.empty())
        queue.copy(coordinates.data(), points.Get(), coordinates.size()).wait_and_throw();
    if (!cells.empty())
        queue.copy(cells.data(), elements.Get(), cells.size()).wait_and_throw();
}

std::unique_ptr<DeviceMatrix> DeviceElasticity::Assemble(const Mesh& mesh) const {
    const auto start = Clock::now();
    const auto* cells = elements.Get();
    auto matrix = BuildStiffnessPattern(queue, mesh, cells);
    const auto colors = mesh.ColorElements();
    std::vector<int> ordered;
    ordered.reserve(element_count);
    for (const auto& color : colors)
        ordered.insert(ordered.end(), color.begin(), color.end());
    const auto assembly_start = Clock::now();

    if (!ordered.empty()) {
        DeviceArray<int> device_order(queue, ordered.size());
        queue.copy(ordered.data(), device_order.Get(), ordered.size());
        queue.fill(matrix->values.Get(), 0.0, matrix->nnz);
        const ReferencePoints triangle = StiffnessPoints(Geometry::Triangle);
        const ReferencePoints quad = StiffnessPoints(Geometry::Quad);
        const auto mat = material;
        const int* order = device_order.Get();
        const Point* coordinates = points.Get();
        const int* rows = matrix->rows.Get();
        const int* columns = matrix->columns.Get();
        double* values = matrix->values.Get();

        std::size_t start_of_color = 0;
        for (const auto& color : colors) {
            const std::size_t offset = start_of_color;
            queue.parallel_for(sycl::range<1>{color.size()}, [=](sycl::id<1> item) {
                const auto& e = cells[order[offset + item[0]]];
                const auto& rule = e.geom == Geometry::Triangle ? triangle : quad;
                Point nodes[MaxNodes];
                for (int a = 0; a < e.size; ++a)
                    nodes[a] = coordinates[e.vertices[a]];

                double K[4 * MaxNodes * MaxNodes] = {};
                for (int k = 0; k < rule.size; ++k) {
                    const auto& ip = rule.points[k];
                    Grad dN[MaxNodes];
                    const double det = CellGradients(nodes, e, ip, dN);
                    ElementMath::AddStiffness(e.size, dN, mat.D, ip.weight * det, K);
                }

                const int width = 2 * e.size;
                for (int a = 0; a < e.size; ++a) {
                    const int row = 2 * e.vertices[a], row_width = rows[row + 1] - rows[row];
                    for (int b = 0; b < e.size; ++b) {
                        const int p = FindColumn(columns, rows[row], rows[row + 1], 2 * e.vertices[b]);
                        values[p]                 += K[2 * a * width + 2 * b];
                        values[p + 1]             += K[2 * a * width + 2 * b + 1];
                        values[p + row_width]     += K[(2 * a + 1) * width + 2 * b];
                        values[p + row_width + 1] += K[(2 * a + 1) * width + 2 * b + 1];
                    }
                }
            });
            // Очередь in_order выполняет цвета последовательно, внутри цвета общих вершин нет.
            start_of_color += color.size();
        }
        queue.wait_and_throw();
    }

    const auto end = Clock::now();
    Message(std::format("Stiffness matrix: {} unknowns, {} nonzeros, pattern and coloring: {:.3f} s, assembly: {:.3f} s\n",
                        matrix->size, matrix->nnz, std::chrono::duration<double>(assembly_start - start).count(),
                        std::chrono::duration<double>(end - assembly_start).count()));
    return matrix;
}

void DeviceElasticity::ComputeElementStrainStress(const double* u, ElementStrainStress& fields) const {
    const auto ne = static_cast<std::size_t>(element_count);
    fields.strain.resize(3 * ne);
    fields.stress.resize(3 * ne);
    if (ne == 0)
        return;

    DeviceArray<double> strain(queue, 3 * ne), stress(queue, 3 * ne);
    double* eps_out = strain.Get();
    double* sig_out = stress.Get();
    const ReferencePoints triangle = ReferenceNodes(Geometry::Triangle);
    const ReferencePoints quad = ReferenceNodes(Geometry::Quad);
    const Material mat = material;
    const auto* cells = elements.Get();
    const Point* coordinates = points.Get();
    queue.parallel_for(sycl::range<1>{ne}, [=](sycl::id<1> item) {
        const auto i = item[0];
        const auto& e = cells[i];
        const auto& nodes_ref = e.geom == Geometry::Triangle ? triangle : quad;
        Point nodes[MaxNodes];
        for (int a = 0; a < e.size; ++a)
            nodes[a] = coordinates[e.vertices[a]];

        double eps_mean[3] = {}, sig_mean[3] = {};
        const int samples = e.geom == Geometry::Triangle ? 1 : nodes_ref.size;
        for (int k = 0; k < samples; ++k) {
            Grad dN[MaxNodes];
            double eps[3];
            CellGradients(nodes, e, nodes_ref.points[k], dN);
            ElementMath::Strain(e.vertices, e.size, dN, u, eps);
            ElementMath::AddElementFields(samples, eps, mat.D, eps_mean, sig_mean);
        }
        for (int c = 0; c < 3; ++c) {
            eps_out[3 * i + c] = eps_mean[c];
            sig_out[3 * i + c] = sig_mean[c];
        }
    });
    queue.copy(eps_out, fields.strain.data(), fields.strain.size());
    queue.copy(sig_out, fields.stress.data(), fields.stress.size()).wait_and_throw();
}

void ApplyDeviceBoundaryConditions(sycl::queue& queue, const Mesh& mesh, DeviceMatrix& matrix, double* rhs) {
    const auto conditions = CollectDirichletConditions(mesh);
    DeviceArray<char> fixed(queue, matrix.size);
    DeviceArray<double> prescribed(queue, matrix.size);
    queue.copy(conditions.fixed.data(), fixed.Get(), matrix.size);
    queue.copy(conditions.values.data(), prescribed.Get(), matrix.size);
    const auto csr = matrix.View();
    double* values = matrix.values.Get();
    const char* mask = fixed.Get();
    const double* g = prescribed.Get();
    queue.parallel_for(sycl::range<1>{matrix.size}, [=](sycl::id<1> i) {
        ApplyDirichletRow(i[0], csr.rows, csr.columns, values, mask, g, rhs);
    }).wait_and_throw();
    Message(std::format("Boundary conditions: {} of {} unknowns fixed\n", conditions.count, matrix.size));
}

void Matrix::Assemble(const Mesh& mesh, const Material& mat) {
    auto queue = MakeSolverQueue(SolverDevice::CPU);
    const DeviceElasticity elasticity(queue, mesh, mat);
    const auto matrix = elasticity.Assemble(mesh);
    std::vector<int> rows(matrix->size + 1), columns(matrix->nnz);
    std::vector<double> values(matrix->nnz);
    queue.copy(matrix->rows.Get(), rows.data(), rows.size());
    if (matrix->nnz != 0) {
        queue.copy(matrix->columns.Get(), columns.data(), columns.size());
        queue.copy(matrix->values.Get(), values.data(), values.size());
    }
    queue.wait_and_throw();
    n = matrix->size;
    row_ptr = std::move(rows);
    col = std::move(columns);
    val = std::move(values);
}
