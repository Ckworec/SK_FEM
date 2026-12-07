#include "reader.h"

#include <array>
#include <charconv>
#include <fstream>
#include <sstream>
#include <cstdlib>
#include <cctype>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <map>
#include <set>
#include <format>
#include <utility>
#include <limits>

#include "common/common.h"
#include "mesh/geometry.h"

namespace {

// Разбивает строку на поля. Если в строке есть ';' - делим по нему, а запятые считаем десятичными.
// Иначе делим по запятым, табуляциям и пробелам
std::vector<std::string> SplitLine(std::string line) {
    const bool semicolon = line.find(';') != std::string::npos;

    for (char& c : line) {
        if (semicolon) {
            if (c == ',')
                c = '.';
            else if (c == ';')
                c = ' ';
        } else if (c == ',') {
            c = ' ';
        }
    }

    std::vector<std::string> fields;
    std::istringstream ss(line);
    std::string f;
    while (ss >> f)
        fields.push_back(f);

    return fields;
}

bool ParseDouble(const std::string& s, double& value) {
    char* end = nullptr;
    value = std::strtod(s.c_str(), &end);
    return end != s.c_str() && *end == '\0' && std::isfinite(value);
}

// Строка данных и ее номер в файле (для сообщений об ошибках)
struct Row {
    int line;
    std::vector<double> values;
};

// Читает CSV с обязательным заголовком: первая непустая строка, не являющаяся комментарием, - имена колонок
// (в нижнем регистре, без кавычек). В каждой следующей строке столько же чисел, сколько колонок
std::vector<Row> ReadTable(const std::string& filename, std::vector<std::string>& columns) {
    std::ifstream in(filename);
    if (!in)
        ComplainAndExit(std::format("Cannot open file {}", filename));

    std::vector<Row> rows;
    std::string line;
    columns.clear();

    for (int line_no = 1; std::getline(in, line); ++line_no) {
        // BOM в начале файла (Excel сохраняет CSV в UTF-8 с BOM)
        if (line_no == 1 && line.compare(0, 3, "\xEF\xBB\xBF") == 0)
            line.erase(0, 3);

        const auto fields = SplitLine(line);
        if (fields.empty() || fields[0][0] == '#')
            continue;

        const std::string where = std::format("{}, line {}", filename, line_no);

        if (columns.empty()) {
            for (std::string f : fields) {
                std::erase(f, '"');
                std::transform(f.begin(), f.end(), f.begin(), [](unsigned char c) { return std::tolower(c); });
                columns.push_back(f);
            }

            double v;
            if (ParseDouble(columns[0], v))
                ComplainAndExit(std::format("{}: header with column names is required", where));
            continue;
        }

        Row row{line_no, {}};
        for (const auto& f : fields) {
            double v;
            if (!ParseDouble(f, v))
                ComplainAndExit(std::format("{}: not a number \"{}\"", where, f));
            row.values.push_back(v);
        }

        if (row.values.size() != columns.size())
            ComplainAndExit(std::format("{}: expected {} columns, got {}", where, columns.size(), row.values.size()));

        rows.push_back(std::move(row));
    }

    if (columns.empty())
        ComplainAndExit(std::format("{}: empty file", filename));

    return rows;
}

} // namespace

Boundary ReadBoundary(const std::string& filename) {
    std::ifstream in(filename);
    if (!in)
        ComplainAndExit(std::format("Cannot open file {}", filename));

    int line_no = 0;
    auto where = [&] { return std::format("{}, line {}", filename, line_no); };
    auto read_row = [&] {
        std::string line;
        while (std::getline(in, line)) {
            if (++line_no == 1 && line.starts_with("\xEF\xBB\xBF"))
                line.erase(0, 3);
            const auto comment = line.find('#');
            if (comment != std::string::npos)
                line.resize(comment);
            auto fields = SplitLine(std::move(line));
            if (!fields.empty())
                return fields;
        }
        if (in.bad())
            ComplainAndExit(std::format("Cannot read file {}", filename));
        return std::vector<std::string>{};
    };
    auto integer = [&](const std::string& field, const char* name) {
        int value = 0;
        const char* end = field.data() + field.size();
        const auto [ptr, ec] = std::from_chars(field.data(), end, value);
        if (ec != std::errc{} || ptr != end)
            ComplainAndExit(std::format("{}: {} must be an integer", where(), name));
        return value;
    };
    auto number = [&](const std::string& field, const char* name) {
        double value = 0.0;
        if (!ParseDouble(field, value))
            ComplainAndExit(std::format("{}: {} must be a finite number", where(), name));
        return value;
    };

    const auto count = read_row();
    if (count.size() != 1)
        ComplainAndExit(std::format("{}: expected the vertex count on a separate line", filename));
    const int n = integer(count[0], "vertex count");
    if (n < 3)
        ComplainAndExit(std::format("{}: expected at least three vertices", where()));

    Boundary b;
    for (int i = 0; i < n; ++i) {
        const auto fields = read_row();
        if (fields.size() != 3)
            ComplainAndExit(std::format("{}: expected x y z for vertex {}", where(), i));
        const double x = number(fields[0], "x");
        const double y = number(fields[1], "y");
        const double z = number(fields[2], "z");
        b.verts.emplace_back(x, y, z, 0.0, 1);
        if (z != 0.0)
            b.space_dim = 3;
    }

    auto check_edge = [&](int a, int end) {
        if (a < 0 || a >= n || end < 0 || end >= n || a == end)
            ComplainAndExit(std::format("{}: invalid edge {} - {} (vertex indices are 0 to {})", where(), a, end, n - 1));
    };
    auto check_condition = [&](int attr, const std::array<double, 2>& value, double size) {
        if (attr < Attr::INNER || attr > Attr::FIXED_Y)
            ComplainAndExit(std::format("{}: unknown boundary condition {}", where(), attr));
        if (attr != Attr::DIRICHLET && attr != Attr::NEUMANN && attr != Attr::INNER &&
            (value[0] != 0.0 || value[1] != 0.0))
            ComplainAndExit(std::format("{}: nonzero values require a displacement or traction condition", where()));
        if (size < 0.0)
            ComplainAndExit(std::format("{}: size must be nonnegative", where()));
    };

    auto fields = read_row();
    if (fields.size() == 2) {
        std::vector<int> degree(n, 0);
        std::set<std::pair<int, int>> edges;
        for (; fields.size() == 2; fields = read_row()) {
            const int a = integer(fields[0], "a");
            const int end = integer(fields[1], "b");
            check_edge(a, end);
            if (!edges.emplace(std::min(a, end), std::max(a, end)).second)
                ComplainAndExit(std::format("{}: duplicate boundary edge {} - {}", where(), a, end));
            ++degree[a];
            ++degree[end];
            b.edges.emplace_back(Geometry::Segment, std::vector<int>{a, end}, Attr::DEFAULT_BOUNDARY);
        }
        for (int v = 0; v < n; ++v)
            if (degree[v] != 2)
                ComplainAndExit(std::format("{}: vertex {} needs two boundary edges", filename, v));

        b.vertex_conditions.resize(n);
        std::vector<bool> seen(n, false);
        for (int row = 0; row < n; ++row, fields = read_row()) {
            if (fields.size() != 5)
                ComplainAndExit(std::format("{}: expected a bdr_cond size value_x value_y", where()));
            const int a = integer(fields[0], "a");
            if (a < 0 || a >= n || seen[a])
                ComplainAndExit(std::format("{}: invalid or duplicate vertex index {} in boundary conditions", where(), a));
            const int attr = integer(fields[1], "bdr_cond");
            const double size = number(fields[2], "size");
            const std::array<double, 2> value = {number(fields[3], "value_x"), number(fields[4], "value_y")};
            check_condition(attr, value, size);
            seen[a] = true;
            b.verts[a].target_size = size;
            b.vertex_conditions[a] = {attr, value};
        }
        if (!fields.empty())
            ComplainAndExit(std::format("{}: unexpected data after {} vertex conditions", where(), n));
        return b;
    }

    std::vector<char> incoming(n, 0), outgoing(n, 0);
    std::vector<char> fixed(n, 0);
    for (; !fields.empty(); fields = read_row()) {
        if (fields[0] == "fix") {
            if (fields.size() != 3)
                ComplainAndExit(std::format("{}: expected fix vertex condition", where()));
            const int v = integer(fields[1], "vertex");
            const int attr = integer(fields[2], "condition");
            if (v < 0 || v >= n || fixed[v])
                ComplainAndExit(std::format("{}: invalid or duplicate point restraint", where()));
            if (attr != Attr::FIXED && attr != Attr::FIXED_X && attr != Attr::FIXED_Y)
                ComplainAndExit(std::format("{}: point restraint condition must be 0, 3 or 4", where()));
            fixed[v] = 1;
            b.point_restraints.push_back({v, {attr != Attr::FIXED_Y, attr != Attr::FIXED_X}, {0.0, 0.0}});
            continue;
        }
        if (fields.size() != 6)
            ComplainAndExit(std::format("{}: expected a b bdr_cond value_x value_y size", where()));
        const int a = integer(fields[0], "a");
        const int end = integer(fields[1], "b");
        const int attr = integer(fields[2], "bdr_cond");
        const std::array<double, 2> value = {number(fields[3], "value_x"), number(fields[4], "value_y")};
        const double size = number(fields[5], "size");

        check_edge(a, end);
        if (outgoing[a] || incoming[end])
            ComplainAndExit(std::format("{}: each vertex must have one incoming and one outgoing edge", where()));
        check_condition(attr, value, size);

        outgoing[a] = 1;
        incoming[end] = 1;
        b.verts[a].target_size = size;
        b.edges.emplace_back(Geometry::Segment, std::vector<int>{a, end}, attr, value);
    }

    for (int v = 0; v < n; ++v)
        if (!outgoing[v] || !incoming[v])
            ComplainAndExit(std::format("{}: vertex {} needs one incoming and one outgoing edge", filename, v));

    return b;
}

Boundary ReadCSV(const std::string& filename) {
    std::vector<std::string> columns;
    const auto rows = ReadTable(filename, columns);

    // Номер колонки по имени
    const std::set<std::string> known = {"x1", "y1", "z1", "x2", "y2", "z2", "h1", "h2", "attr", "ux", "uy", "fx", "fy"};
    std::map<std::string, int> col;
    for (int i = 0; i < columns.size(); ++i) {
        if (!known.count(columns[i]))
            ComplainAndExit(std::format("{}: unknown column \"{}\", expected x1, y1, x2, y2 and optionally z1, z2, h1, h2, attr, ux, uy, fx, fy",
                                        filename, columns[i]));
        if (!col.emplace(columns[i], i).second)
            ComplainAndExit(std::format("{}: duplicate column \"{}\"", filename, columns[i]));
    }

    for (const char* name : {"x1", "y1", "x2", "y2"})
        if (!col.count(name))
            ComplainAndExit(std::format("{}: missing column \"{}\"", filename, name));

    const bool has_z = col.count("z1") > 0, has_h = col.count("h1") > 0, has_attr = col.count("attr") > 0;
    if (has_z != (col.count("z2") > 0))
        ComplainAndExit(std::format("{}: columns z1 and z2 must be given together", filename));
    if (has_h != (col.count("h2") > 0))
        ComplainAndExit(std::format("{}: columns h1 and h2 must be given together", filename));

    const bool has_u = col.count("ux") > 0, has_f = col.count("fx") > 0;
    if (has_u != (col.count("uy") > 0))
        ComplainAndExit(std::format("{}: columns ux and uy must be given together", filename));
    if (has_f != (col.count("fy") > 0))
        ComplainAndExit(std::format("{}: columns fx and fy must be given together", filename));

    if (rows.empty())
        ComplainAndExit(std::format("{}: no edges", filename));

    // Концы ребер: точка 2i - начало ребра i, 2i + 1 - конец; h - размер в нем
    std::vector<Point> pts;
    std::vector<double> h;
    std::vector<int> attrs;
    std::vector<std::array<double, 2>> values;
    for (const Row& r : rows) {
        const std::string where = std::format("{}, line {}", filename, r.line);
        auto get = [&](const char* name) { return r.values[col.at(name)]; };

        pts.emplace_back(get("x1"), get("y1"), has_z ? get("z1") : 0.0);
        pts.emplace_back(get("x2"), get("y2"), has_z ? get("z2") : 0.0);

        for (const char* name : {"h1", "h2"}) {
            h.push_back(has_h ? get(name) : 0.0);
            if (h.back() < 0.0)
                ComplainAndExit(std::format("{}: negative size {}", where, name));
        }

        const double attr = has_attr ? get("attr") : Attr::INNER;
        if (attr < Attr::INNER || attr != std::floor(attr))
            ComplainAndExit(std::format("{}: attr must be an integer >= {}", where, Attr::INNER));
        attrs.push_back((int)attr);

        // Значение условия: перемещение - только у DIRICHLET, нагрузка - только у NEUMANN (в том числе по умолчанию)
        const int bc = attrs.back() == Attr::INNER ? Attr::DEFAULT_BOUNDARY : attrs.back();
        std::array<double, 2> value = {0.0, 0.0};
        if (has_u && (get("ux") != 0.0 || get("uy") != 0.0)) {
            if (bc != Attr::DIRICHLET)
                ComplainAndExit(std::format("{}: displacement ux, uy is allowed only on edges with attr = {}", where, Attr::DIRICHLET));
            value = {get("ux"), get("uy")};
        }
        if (has_f && (get("fx") != 0.0 || get("fy") != 0.0)) {
            if (bc != Attr::NEUMANN)
                ComplainAndExit(std::format("{}: load fx, fy is allowed only on edges with attr = {}", where, Attr::NEUMANN));
            value = {get("fx"), get("fy")};
        }
        values.push_back(value);
    }

    // Точность совпадения концов - от размера области
    Point lo = pts[0], hi = pts[0];
    for (const Point& p : pts) {
        for (int d = 0; d < 3; ++d) {
            lo[d] = std::min(lo[d], p[d]);
            hi[d] = std::max(hi[d], p[d]);
        }
    }
    const double tol = 1e-9 * Norm(Sub(hi, lo));

    // Склеиваем совпадающие концы в вершины: идем по концам в порядке возрастания x
    // и сравниваем с предыдущими, пока разница по x не больше tol
    std::vector<int> order(pts.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int i, int j) { return pts[i].x < pts[j].x; });

    Boundary b;
    b.space_dim = has_z ? 3 : 2;
    std::vector<int> id(pts.size(), -1);

    for (int oi = 0; oi < order.size(); ++oi) {
        const int p = order[oi];
        for (int oj = oi - 1; oj >= 0 && pts[p].x - pts[order[oj]].x <= tol; --oj) {
            if (Norm(Sub(pts[p], pts[order[oj]])) <= tol) {
                id[p] = id[order[oj]];
                break;
            }
        }

        if (id[p] < 0) {
            id[p] = b.verts.size();
            b.verts.emplace_back(pts[p].x, pts[p].y, pts[p].z, 0.0, 1);
        }

        // Размер вершины - наименьший заданный (> 0) у сходящихся в ней ребер
        double& size = b.verts[id[p]].target_size;
        if (h[p] > 0.0 && (size == 0.0 || h[p] < size))
            size = h[p];
    }

    std::set<std::pair<int, int>> seen;
    for (int i = 0; i < rows.size(); ++i) {
        const std::string where = std::format("{}, line {}", filename, rows[i].line);
        const int v1 = id[2 * i], v2 = id[2 * i + 1];

        if (v1 == v2)
            ComplainAndExit(std::format("{}: both ends of the edge are the same point", where));
        if (!seen.insert({std::min(v1, v2), std::max(v1, v2)}).second)
            ComplainAndExit(std::format("{}: duplicate edge", where));

        b.edges.emplace_back(Geometry::Segment, std::vector<int>{v1, v2}, attrs[i], values[i]);
    }

    return b;
}

namespace {

// Геометрия ячейки по коду типа VTK; false - тип не поддерживается (VTK_VERTEX = 1 пропускается отдельно)
bool VtkGeometry(int type, Geometry& g) {
    switch (type) {
        case 3:  g = Geometry::Segment;     return true;  // VTK_LINE
        case 5:  g = Geometry::Triangle;    return true;  // VTK_TRIANGLE
        case 9:  g = Geometry::Quad;        return true;  // VTK_QUAD
    }
    return false;
}

std::string Upper(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::toupper(c); });
    return s;
}

// Читает count чисел из потока VTK
template <typename T>
std::vector<T> ReadValues(std::istream& in, long long count, const std::string& filename, const std::string& what) {
    std::vector<T> values(count);
    for (T& v : values)
        if (!(in >> v))
            ComplainAndExit(std::format("{}: cannot read {} ({} values expected)", filename, what, count));
    return values;
}

} // namespace

Mesh ReadVTK(const std::string& filename) {
    std::ifstream in(filename);
    if (!in)
        ComplainAndExit(std::format("Cannot open file {}", filename));

    // Заголовок: версия, название, ASCII, DATASET UNSTRUCTURED_GRID
    std::string line, word, kind;
    std::getline(in, line);
    if (line.rfind("# vtk DataFile", 0) != 0)
        ComplainAndExit(std::format("{}: not a legacy VTK file", filename));
    std::getline(in, line);

    in >> word;
    if (Upper(word) != "ASCII")
        ComplainAndExit(std::format("{}: only ASCII VTK files are supported", filename));
    in >> word >> kind;
    if (Upper(word) != "DATASET" || Upper(kind) != "UNSTRUCTURED_GRID")
        ComplainAndExit(std::format("{}: expected DATASET UNSTRUCTURED_GRID", filename));

    std::vector<double> xyz;                    // координаты точек подряд
    std::vector<std::vector<int>> cells;        // узлы ячеек
    std::vector<int> types;                     // коды типов ячеек
    std::vector<double> attr, bc_value;         // данные ячеек: attr и bc_value (по 3 компоненты)
    std::vector<double> node_fixed, node_disp, node_force;  // узловые условия (по 3 компоненты)
    bool cell_section = false;                  // массивы относятся к ячейкам (CELL_DATA) или к точкам (POINT_DATA)
    long long data_count = 0;                   // число точек или ячеек в текущем разделе данных
    auto store_data = [&](const std::string& name, long long components, std::vector<double> values) {
        if (cell_section) {
            if (name == "attr" && components == 1)
                attr = std::move(values);
            else if (name == "bc_value" && components == 3)
                bc_value = std::move(values);
        } else if (components == 3) {
            if (name == "node_fixed")
                node_fixed = std::move(values);
            else if (name == "node_displacement")
                node_disp = std::move(values);
            else if (name == "node_force")
                node_force = std::move(values);
        }
    };

    while (in >> word) {
        word = Upper(word);

        if (word == "POINTS") {
            long long n;
            in >> n >> kind;
            xyz = ReadValues<double>(in, 3 * n, filename, "POINTS");
        } else if (word == "CELLS") {
            // Следующее слово - OFFSETS (VTK 5.x) или число узлов первой ячейки (до версии 5). Назад по потоку
            // не возвращаемся: tellg / seekg в текстовом режиме ненадежны с переводами строк Windows
            long long a, b;
            if (!(in >> a >> b >> word) || a < 0 || b < 0)
                ComplainAndExit(std::format("{}: invalid CELLS header", filename));

            if (Upper(word) == "OFFSETS") {
                // VTK 5.x: a смещений (ячеек + 1), затем b узлов подряд
                in >> kind;
                const auto offsets = ReadValues<long long>(in, a, filename, "OFFSETS");
                if (offsets.empty() || offsets.front() != 0 || offsets.back() != b ||
                    !std::is_sorted(offsets.begin(), offsets.end()))
                    ComplainAndExit(std::format("{}: OFFSETS must be nondecreasing, start at 0 and end at {}", filename, b));

                if (!(in >> word >> kind) || Upper(word) != "CONNECTIVITY")
                    ComplainAndExit(std::format("{}: expected CONNECTIVITY after OFFSETS", filename));
                const auto conn = ReadValues<int>(in, b, filename, "CONNECTIVITY");

                cells.resize(offsets.size() - 1);
                for (std::size_t i = 0; i < cells.size(); ++i)
                    cells[i].assign(conn.begin() + offsets[i], conn.begin() + offsets[i + 1]);
            } else {
                // До версии 5: у каждой ячейки число узлов, затем узлы
                cells.assign(a, {});
                for (long long i = 0; i < a; ++i) {
                    long long k;
                    if (i == 0) {
                        char* end = nullptr;
                        k = std::strtoll(word.c_str(), &end, 10);
                        if (end == word.c_str() || *end != '\0')
                            ComplainAndExit(std::format("{}: cannot read CELLS", filename));
                    } else if (!(in >> k)) {
                        ComplainAndExit(std::format("{}: cannot read CELLS", filename));
                    }
                    const auto v = ReadValues<long long>(in, k, filename, "CELLS");
                    cells[i].assign(v.begin(), v.end());
                }
            }
        } else if (word == "CELL_TYPES") {
            long long n;
            in >> n;
            types = ReadValues<int>(in, n, filename, "CELL_TYPES");
        } else if (word == "POINT_DATA" || word == "CELL_DATA") {
            cell_section = word == "CELL_DATA";
            in >> data_count;
        } else if (word == "SCALARS") {
            // SCALARS имя тип [число компонент], затем LOOKUP_TABLE имя
            std::getline(in, line);
            std::istringstream ss(line);
            std::string name, type;
            int ncomp = 1;
            ss >> name >> type >> ncomp;
            in >> word >> kind;
            store_data(name, ncomp, ReadValues<double>(in, data_count * ncomp, filename, "SCALARS " + name));
        } else if (word == "VECTORS" || word == "NORMALS") {
            std::string name;
            in >> name >> kind;
            store_data(name, 3, ReadValues<double>(in, 3 * data_count, filename, "VECTORS " + name));
        } else if (word == "FIELD") {
            // FIELD имя число_массивов, у каждого массива: имя компоненты кортежи тип
            int arrays;
            in >> word >> arrays;
            for (int k = 0; k < arrays; ++k) {
                std::string name, type;
                long long ncomp, ntuples;
                if (!(in >> name >> ncomp >> ntuples >> type) || ncomp <= 0 || ntuples < 0 ||
                    ntuples > std::numeric_limits<long long>::max() / ncomp)
                    ComplainAndExit(std::format("{}: invalid FIELD array header", filename));
                auto values = ReadValues<double>(in, ncomp * ntuples, filename, "FIELD " + name);
                if (ntuples == data_count)
                    store_data(name, ncomp, std::move(values));
            }
        } else if (word == "METADATA") {
            // Блок метаданных VTK 5.x заканчивается пустой строкой
            std::getline(in, line);
            while (std::getline(in, line) && line.find_first_not_of(" \t\r") != std::string::npos) {}
        } else {
            ComplainAndExit(std::format("{}: unsupported VTK keyword \"{}\"", filename, word));
        }
    }

    if (xyz.empty() || cells.empty())
        ComplainAndExit(std::format("{}: no POINTS or CELLS", filename));
    if (types.size() != cells.size())
        ComplainAndExit(std::format("{}: {} cells but {} cell types", filename, cells.size(), types.size()));

    // Геометрии ячеек и размерность сетки
    const int n_points = xyz.size() / 3;
    std::vector<Geometry> geom(cells.size(), Geometry::Segment);
    std::vector<char> known(cells.size(), 0);
    int dim = 0;
    for (int i = 0; i < cells.size(); ++i) {
        if (types[i] == 1)  // VTK_VERTEX
            continue;
        if (!VtkGeometry(types[i], geom[i]))
            ComplainAndExit(std::format("{}: unsupported VTK cell type {} (cell {})", filename, types[i], i));
        if (!IsSupportedElement(geom[i], cells[i].size()))
            ComplainAndExit(std::format("{}: {} with {} nodes is not supported (cell {})", filename,
                                        GeometryName(geom[i]), cells[i].size(), i));
        for (int v : cells[i])
            if (v < 0 || v >= n_points)
                ComplainAndExit(std::format("{}: cell {} refers to point {} ({} points)", filename, i, v, n_points));

        known[i] = 1;
        dim = std::max(dim, Dimension(geom[i]));
    }
    if (dim < 2)
        ComplainAndExit(std::format("{}: no 2D cells", filename));

    // Плоская сетка, если z у всех точек 0 (с точностью до размера области)
    double extent = 0.0, z_max = 0.0;
    for (int p = 0; p < n_points; ++p) {
        for (int d = 0; d < 3; ++d)
            extent = std::max(extent, std::abs(xyz[3 * p + d] - xyz[d]));
        z_max = std::max(z_max, std::abs(xyz[3 * p + 2]));
    }
    const int space_dim = z_max > 1e-12 * extent ? 3 : dim;

    Mesh mesh(dim, space_dim);
    for (int p = 0; p < n_points; ++p)
        mesh.AddVertex(Vertex(xyz[3 * p], xyz[3 * p + 1], xyz[3 * p + 2]));

    const bool has_attr = attr.size() == cells.size(), has_value = bc_value.size() == 3 * cells.size();
    int skipped = 0;
    for (int i = 0; i < cells.size(); ++i) {
        const int d = known[i] ? Dimension(geom[i]) : -1;
        if (d == dim) {
            mesh.AddElement(Element(geom[i], cells[i]));
        } else if (d == dim - 1) {
            int a = has_attr ? (int)attr[i] : Attr::INNER;
            if (a == Attr::INNER)
                a = Attr::DEFAULT_BOUNDARY;
            const std::array<double, 2> value = has_value ? std::array<double, 2>{bc_value[3 * i], bc_value[3 * i + 1]}
                                                           : std::array<double, 2>{0.0, 0.0};
            for (int v : cells[i])
                mesh.GetVertex(v).marker = 1;
            mesh.AddBdrElement(Element(geom[i], cells[i], a, value));
        } else {
            ++skipped;
        }
    }

    // Узловые условия, если файл записан с ними (Mesh::SaveVTK)
    const size_t n3 = 3 * (size_t)n_points;
    if (node_fixed.size() == n3) {
        for (int p = 0; p < n_points; ++p) {
            NodeRestraint r{p, {node_fixed[3 * p] != 0.0, node_fixed[3 * p + 1] != 0.0}, {0.0, 0.0}};
            if (node_disp.size() == n3)
                r.value = {node_disp[3 * p], node_disp[3 * p + 1]};
            if (r.fixed[0] || r.fixed[1])
                mesh.AddNodeRestraint(r);
        }
    }
    if (node_force.size() == n3)
        for (int p = 0; p < n_points; ++p)
            if (node_force[3 * p] != 0.0 || node_force[3 * p + 1] != 0.0)
                mesh.AddNodeForce({p, {node_force[3 * p], node_force[3 * p + 1]}});

    Message(std::format("Read {}: {} vertices, {} elements, {} boundary elements, {} node restraints, {} node forces{}{}\n",
                        filename, mesh.GetNV(), mesh.GetNE(), mesh.GetNBE(), mesh.GetNodeRestraints().size(),
                        mesh.GetNodeForces().size(), skipped > 0 ? std::format(", {} cells skipped", skipped) : "",
                        has_attr ? "" : " (no attr data: default boundary conditions)"));

    // Граничных ячеек в файле нет - строим граничные элементы по свободным сторонам (свободная граница)
    if (mesh.GetNBE() == 0 && dim == 2)
        Message(std::format("  no boundary cells in the file: {} boundary elements generated (free boundary)\n",
                            mesh.GenerateBoundary()));

    return mesh;
}
