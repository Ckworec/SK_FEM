#ifndef MESH_H
#define MESH_H

#include <vector>
#include <array>
#include <string>

#include "element.h"
#include "fem/transformation.h"
#include "driver/parametres.h"

// Узловое закрепление: fixed[c] задает компоненту перемещения, value[c] хранит ее значение.
struct NodeRestraint {
    int v;
    std::array<bool, 2> fixed;
    std::array<double, 2> value;
};

// Граница области для генератора: вершины и ребра между ними (Geometry::Segment с двумя узлами, attr - граничное условие,
// Attr::INNER - не задано, тогда Attr::DEFAULT_BOUNDARY). Ребра образуют замкнутые контуры, порядок и направление
// ребер любые. Контур с наибольшей площадью - внешний, остальные - дырки в нем.
// target_size вершины - желаемый размер элементов у нее; 0 - интерполируется по остальным вершинам
struct BoundaryVertexCondition {
    int attr;
    std::array<double, 2> value;
};

struct Boundary {
    std::vector<Vertex> verts;
    std::vector<Element> edges;
    int space_dim = 2;  // размерность пространства сетки: 3 - вершины заданы с координатой z
    std::vector<BoundaryVertexCondition> vertex_conditions;  // по индексу вершины, если условия заданы в узлах
    std::vector<NodeRestraint> point_restraints;  // только в исходных вершинах границы
};

// Поле в вершинах для SaveVTK: data[ncomp * v + c] - компонента c в вершине v.
// ncomp = 1 - скаляр, 2 - вектор в плоскости (z = 0), 3 - вектор
struct PointField {
    std::string name;
    int ncomp = 1;
    std::vector<double> data;
};

// Сосредоточенная сила (fx, fy) в узле v
struct NodeForce {
    int v;
    std::array<double, 2> force;
};

// Сетка: вершины, ячейки области размерности dim и граничные элементы размерности dim - 1
// с граничным условием в attr. Размерность пространства space_dim >= dim: при dim = 2, space_dim = 3 -
// поверхность в пространстве. Сетку строит генератор (Triangulation), читает ридер (ReadVTK, ReadFC)
// или собирает вызывающий через AddVertex / AddElement / AddBdrElement. Граничные условия задаются на граничных
// элементах (attr, value) и, дополнительно, в узлах (NodeRestraint, NodeForce)
class Mesh {
    public:
        // Пустая сетка: dim = 2 (треугольники, четырехугольники), space_dim = 2 или 3
        Mesh(int dim = 2, int space_dim = 2);

        // Заменяет содержимое сетки треугольной сеткой (dim = 2, space_dim = boundary.space_dim), построенной по границе
        // методом продвигающегося фронта; при param.fix исправляет ее (перебросы ребер и сглаживание).
        void Triangulation(Boundary boundary, const MeshParam& param = MeshParam());

        // То же по границе из CSV-файла param.file (param.source должен быть Triangulate)
        void Triangulation(const MeshParam& param);

        // Возвращают номер добавленной вершины / элемента
        int AddVertex(const Vertex& v);
        int AddElement(Element e);      // ячейка области, Dimension(e.geom) == dim
        int AddBdrElement(Element e);   // граничный элемент, Dimension(e.geom) == dim - 1
        void AddNodeRestraint(const NodeRestraint& r);
        void AddNodeForce(const NodeForce& f);

        // Добавляет граничные элементы (Attr::DEFAULT_BOUNDARY) на свободные стороны ячеек, у которых их еще нет.
        // Отрезок обходится в направлении обхода ячейки. Только для dim = 2. Возвращает число добавленных
        int GenerateBoundary();

        int Dimension() const { return dim; }
        int SpaceDimension() const { return space_dim; }

        int GetNV() const { return verts.size(); }
        int GetNE() const { return elements.size(); }
        int GetNBE() const { return boundary.size(); }

        const Vertex& GetVertex(int i) const { return verts[i]; }
        Vertex& GetVertex(int i) { return verts[i]; }
        const Element& GetElement(int i) const { return elements[i]; }
        const Element& GetBdrElement(int i) const { return boundary[i]; }
        Element& GetBdrElement(int i) { return boundary[i]; }
        const std::vector<NodeRestraint>& GetNodeRestraints() const { return node_restraints; }
        const std::vector<NodeForce>& GetNodeForces() const { return node_forces; }
        const std::vector<Vertex>& GetVertices() const { return verts; }

        // Отображение референсного элемента в i-ю ячейку / i-й граничный элемент.
        // FEM пока только двумерный: доступно лишь для плоских сеток (dim = space_dim = 2)
        void GetElementTransformation(int i, Transformation& T) const;
        void GetBdrElementTransformation(int i, Transformation& T) const;

        // Раскраска ячеек: у ячеек одного цвета нет общих вершин, поэтому их вклады в глобальную матрицу
        // не пересекаются и могут собираться параллельно. Возвращает номера ячеек по цветам
        std::vector<std::vector<int>> ColorElements() const;

        // Перенумеровывает вершины обратным алгоритмом Катхилла-Макки (RCM): соседние вершины получают близкие
        // номера, матрица жесткости становится ленточной. Ячейки затем упорядочиваются по наименьшему номеру вершины.
        // Если лента не сужается (сетка уже хорошо упорядочена), нумерация не меняется. Печатает ширину ленты до и после
        void RenumberVertices();

        // Ширина ленты по вершинам: наибольшая разность номеров вершин одной ячейки
        int Bandwidth() const;

        // Проверяет корректность и качество сетки и печатает отчет; пороги качества и размера - из param.
        // Возвращает true, если сетка корректна
        bool CheckMesh(const MeshParam& param = MeshParam()) const;

        // Сохраняет сетку в формате VTK (legacy ASCII, UNSTRUCTURED_GRID): ячейки, затем граничные элементы.
        // fields - дополнительные поля в вершинах (например, перемещения и напряжения). Узловые условия, если есть,
        // пишутся полями вершин node_fixed (1 - компонента закреплена), node_displacement и node_force.
        // cell_fields - поля в ячейках области (data[ncomp * i + c], i - номер ячейки, как в GetElement);
        // граничному элементу пишется значение ячейки области, которой он принадлежит
        void SaveVTK(const std::string& filename, const std::vector<PointField>& fields = {},
                     const std::vector<PointField>& cell_fields = {}) const;

    private:
        void GetTransformation(const Element& e, int i, Transformation& T) const;

        int dim;
        int space_dim;

        std::vector<Vertex> verts;
        std::vector<Element> elements;
        std::vector<Element> boundary;
        std::vector<NodeRestraint> node_restraints;
        std::vector<NodeForce> node_forces;
};

#endif // MESH_H
