#ifndef SYCL_FEM_H
#define SYCL_FEM_H

#include <memory>

#include "fem.h"
#include "linear_solver/sycl_solver_data.h"

struct DeviceElement {
    Geometry geom;
    int size;
    int vertices[Transformation::MAX_NODES];
};

// Геометрия живёт на устройстве от сборки жёсткости до расчёта полей по элементам.
class DeviceElasticity {
    public:
        DeviceElasticity(sycl::queue& queue, const Mesh& mesh, const Material& mat);
        std::unique_ptr<DeviceMatrix> Assemble(const Mesh& mesh) const;
        void ComputeElementStrainStress(const double* displacement, ElementStrainStress& fields) const;

    private:
        sycl::queue& queue;
        int element_count;
        DeviceArray<Point> points;
        DeviceArray<DeviceElement> elements;
        Material material;
};

void ApplyDeviceBoundaryConditions(sycl::queue& queue, const Mesh& mesh, DeviceMatrix& matrix, double* rhs);

#endif // SYCL_FEM_H
