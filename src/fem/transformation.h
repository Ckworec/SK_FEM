#ifndef TRANSFORMATION_H
#define TRANSFORMATION_H

#include <vector>
#include <array>

#include "mesh/element.h"
#include "intrules.h"

// Плотная матрица размером до 2x2 (якобиан и обратный к нему)
struct DenseMatrix {
    int rows = 0;
    int cols = 0;
    double a[2][2] = {};

    double operator()(int i, int j) const { return a[i][j]; }
    double& operator()(int i, int j) { return a[i][j]; }
};

// Отображение референсного элемента в физический на плоскости (FEM пока только двумерный):
//   x(ξ) = Σ_k x_k N_k(ξ),
// где x_k - угловые узлы элемента, N_k - линейные (у четырехугольника билинейные) функции формы.
// Поддерживаются ячейки (треугольник, четырехугольник) и граничные отрезки - у них якобиан прямоугольный (2x1).
// Set задает элемент, SetIntPoint - точку на референсном элементе, после чего в этой точке доступны
// Jacobian, Weight и InverseJacobian. Интеграл по элементу: Σ_ip ip.weight * f(x(ip)) * Weight().
// Отображение изопараметрическое: функции формы N_k - это и базис перемещений в МКЭ (CalcShape, CalcPhysDShape)
class Transformation {
    public:
        static constexpr int MAX_NODES = 4;     // наибольшее число узлов среди поддерживаемых элементов (четырехугольник)

        // nodes - физические координаты узлов в порядке Element::v (z не используется). Текущая точка - центр элемента
        void Set(Geometry geom, std::vector<Point> nodes, int elem_no = -1, int attr = Attr::INNER);

        // Делает ip текущей точкой и считает в ней якобиан и связанные величины
        void SetIntPoint(const IntegrationPoint& ip);
        const IntegrationPoint& GetIntPoint() const { return ip; }

        // Образ точки ip референсного элемента; без аргумента - образ текущей точки
        Point Transform(const IntegrationPoint& ip) const;
        Point Transform() const { return Transform(ip); }

        // Якобиан J = dx/dξ (2 x dim) в текущей точке
        const DenseMatrix& Jacobian() const { return J; }

        // Множитель меры: det J для ячейки (со знаком, <= 0 у вывернутого элемента), длина dx/dξ для отрезка
        double Weight() const { return weight; }

        // Обратный якобиан dξ/dx (dim x 2), для отрезка - псевдообратный (J^T J)^-1 J^T.
        // Градиент функции в физических координатах: grad_x u = invJ^T grad_ξ u
        const DenseMatrix& InverseJacobian() const { return invJ; }

        // Функции формы N_k в текущей точке, k - узлы элемента в порядке Element::v (GetNNodes() штук)
        void CalcShape(double* N) const;

        // Градиенты функций формы по физическим координатам в текущей точке: dN[k] = (dN_k/dx, dN_k/dy) = invJ^T grad_ξ N_k
        void CalcPhysDShape(std::array<double, 2>* dN) const;

        // Обратное отображение методом Ньютона от центра элемента: ищет ip, для которого Transform(ip) = x.
        // Для отрезка находится точка, ближайшая к x (метод Гаусса-Ньютона).
        // Возвращает false, если метод не сошелся. Попадание ip в референсный элемент не проверяется
        bool TransformBack(const Point& x, IntegrationPoint& ip) const;

        Geometry GetGeometry() const { return geom; }
        int Dimension() const { return dim; }
        int GetNNodes() const { return nodes.size(); }
        int ElementNo() const { return elem_no; }
        int Attribute() const { return attr; }

        // Степень Weight() как многочлена (у ячейки): квадратура IntRule(geom, OrderW())
        // считает меру элемента точно. У треугольника и отрезка 0 (отображение аффинное), у четырехугольника - dim
        int OrderW() const { return IsSimplex(geom) ? 0 : dim; }

    private:
        // Образ точки p относительно origin (если x != nullptr) и якобиан в ней
        void Eval(const IntegrationPoint& p, Point* x, DenseMatrix& jac) const;

        Geometry geom = Geometry::Triangle;
        int dim = 0;
        int elem_no = -1;
        int attr = Attr::INNER;
        Point origin; // первый узел в глобальных координатах
        std::vector<Point> nodes; // узлы в координатах относительно origin

        IntegrationPoint ip;
        DenseMatrix J; // якобиан dx/dξ (2 x dim)
        DenseMatrix invJ; // обратный якобиан dξ/dx (dim x 2), для отрезка - псевдообратный (J^T J)^-1 J^T
        double weight = 0.0;
};

#endif // TRANSFORMATION_H
