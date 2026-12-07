#include "reader.h"

#include <fstream>
#include <sstream>
#include <cstring>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <algorithm>
#include <unordered_map>
#include <map>
#include <set>
#include <format>

#include "common/common.h"
#include "mesh/geometry.h"

namespace {

// ---------- JSON ----------

// Значение JSON: объект хранит поля в порядке файла
struct Json {
    enum class Type { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool boolean = false;
    double number = 0.0;
    std::string str;
    std::vector<Json> items;                            // элементы массива
    std::vector<std::pair<std::string, Json>> fields;   // поля объекта

    bool Is(Type t) const { return type == t; }

    // Поле объекта, nullptr - если его нет
    const Json* Find(const std::string& key) const {
        for (const auto& [k, v] : fields)
            if (k == key)
                return &v;
        return nullptr;
    }
};

// Разбор JSON рекурсивным спуском
class JsonParser {
    public:
        JsonParser(const std::string& text, const std::string& filename) : s(text), filename(filename) {}

        Json Parse() {
            Json v = Value();
            Skip();
            if (pos != s.size())
                Fail("extra data after the JSON value");
            return v;
        }

    private:
        void Skip() {
            while (pos < s.size() && std::isspace((unsigned char)s[pos]))
                ++pos;
        }

        void Fail(const std::string& what) const {
            ComplainAndExit(std::format("{}: invalid JSON at byte {}: {}", filename, pos, what));
        }

        void Expect(char c) {
            Skip();
            if (pos >= s.size() || s[pos] != c)
                Fail(std::format("expected '{}'", c));
            ++pos;
        }

        bool Accept(char c) {
            Skip();
            if (pos < s.size() && s[pos] == c) {
                ++pos;
                return true;
            }
            return false;
        }

        Json Value() {
            Skip();
            if (pos >= s.size())
                Fail("unexpected end of file");

            Json v;
            const char c = s[pos];
            if (c == '{') {
                v.type = Json::Type::Object;
                ++pos;
                if (Accept('}'))
                    return v;
                do {
                    Skip();
                    std::string key = String();
                    Expect(':');
                    v.fields.emplace_back(std::move(key), Value());
                } while (Accept(','));
                Expect('}');
            } else if (c == '[') {
                v.type = Json::Type::Array;
                ++pos;
                if (Accept(']'))
                    return v;
                do {
                    v.items.push_back(Value());
                } while (Accept(','));
                Expect(']');
            } else if (c == '"') {
                v.type = Json::Type::String;
                v.str = String();
            } else if (s.compare(pos, 4, "true") == 0) {
                v.type = Json::Type::Bool;
                v.boolean = true;
                pos += 4;
            } else if (s.compare(pos, 5, "false") == 0) {
                v.type = Json::Type::Bool;
                pos += 5;
            } else if (s.compare(pos, 4, "null") == 0) {
                pos += 4;
            } else {
                char* end = nullptr;
                v.number = std::strtod(s.c_str() + pos, &end);
                if (end == s.c_str() + pos)
                    Fail("unexpected character");
                v.type = Json::Type::Number;
                pos = end - s.c_str();
            }
            return v;
        }

        // Четыре шестнадцатеричные цифры после \u
        unsigned Hex4() {
            if (pos + 4 > s.size())
                Fail("bad \\u escape");
            unsigned cp = 0;
            for (int k = 0; k < 4; ++k) {
                const char h = s[pos++];
                cp = cp * 16 + (std::isdigit((unsigned char)h) ? h - '0' : (std::tolower((unsigned char)h) - 'a' + 10));
            }
            return cp;
        }

        std::string String() {
            if (pos >= s.size() || s[pos] != '"')
                Fail("expected a string");
            ++pos;

            std::string out;
            while (true) {
                const size_t q = s.find_first_of("\"\\", pos);
                if (q == std::string::npos)
                    Fail("unterminated string");
                out.append(s, pos, q - pos);
                pos = q + 1;
                if (s[q] == '"')
                    return out;

                if (pos >= s.size())
                    Fail("unterminated string");
                const char e = s[pos++];
                switch (e) {
                    case '"': case '\\': case '/': out += e; break;
                    case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case 'n': out += '\n'; break;
                    case 'r': out += '\r'; break;
                    case 't': out += '\t'; break;
                    case 'u': {
                        unsigned cp = Hex4();
                        if (cp >= 0xD800 && cp < 0xDC00 && s.compare(pos, 2, "\\u") == 0) {   // суррогатная пара
                            pos += 2;
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (Hex4() - 0xDC00);
                        }
                        // В UTF-8
                        if (cp < 0x80) {
                            out += (char)cp;
                        } else if (cp < 0x800) {
                            out += (char)(0xC0 | (cp >> 6));
                            out += (char)(0x80 | (cp & 0x3F));
                        } else if (cp < 0x10000) {
                            out += (char)(0xE0 | (cp >> 12));
                            out += (char)(0x80 | ((cp >> 6) & 0x3F));
                            out += (char)(0x80 | (cp & 0x3F));
                        } else {
                            out += (char)(0xF0 | (cp >> 18));
                            out += (char)(0x80 | ((cp >> 12) & 0x3F));
                            out += (char)(0x80 | ((cp >> 6) & 0x3F));
                            out += (char)(0x80 | (cp & 0x3F));
                        }
                        break;
                    }
                    default:
                        Fail("bad escape in string");
                }
            }
        }

        const std::string& s;
        const std::string& filename;
        size_t pos = 0;
};

// ---------- Бинарные поля ----------

// Размеры типов в бинарных полях (header.types)
struct FcTypes {
    int char_size = 1;
    int int_size = 4;
    int double_size = 8;
};

class FcFile {
    public:
        explicit FcFile(const std::string& filename) : filename(filename) {}

        void Fail(const std::string& what) const {
            ComplainAndExit(std::format("{}: {}", filename, what));
        }

        // Обязательное поле объекта
        const Json& At(const Json& obj, const std::string& key, const std::string& where) const {
            const Json* v = obj.Find(key);
            if (!v)
                Fail(std::format("{}: missing field \"{}\"", where, key));
            return *v;
        }

        std::vector<unsigned char> Base64(const std::string& text, const std::string& what) const {
            static const std::string alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            int table[256];
            std::fill(table, table + 256, -1);
            for (int i = 0; i < 64; ++i)
                table[(unsigned char)alphabet[i]] = i;

            std::vector<unsigned char> out;
            out.reserve(text.size() * 3 / 4);
            unsigned buf = 0;
            int bits = 0;
            for (unsigned char c : text) {
                if (c == '=')
                    break;
                if (std::isspace(c))
                    continue;
                if (table[c] < 0)
                    Fail(std::format("{}: invalid Base64", what));
                buf = (buf << 6) | table[c];
                bits += 6;
                if (bits >= 8) {
                    bits -= 8;
                    out.push_back((buf >> bits) & 0xFF);
                }
            }
            return out;
        }

        // Целые числа: строка Base64 (size байт на число, little-endian; 1 байт - без знака) или массив JSON
        std::vector<long long> Ints(const Json& v, int size, const std::string& what) const {
            std::vector<long long> out;
            if (v.Is(Json::Type::Array)) {
                for (const Json& x : v.items)
                    out.push_back((long long)x.number);
                return out;
            }
            if (!v.Is(Json::Type::String))
                Fail(std::format("{}: expected a Base64 string or an array", what));

            const auto bytes = Base64(v.str, what);
            if (bytes.size() % size != 0)
                Fail(std::format("{}: {} bytes is not a multiple of {}", what, bytes.size(), size));

            for (size_t i = 0; i < bytes.size(); i += size) {
                switch (size) {
                    case 1: out.push_back(bytes[i]); break;
                    case 2: { int16_t x; std::memcpy(&x, &bytes[i], 2); out.push_back(x); break; }
                    case 4: { int32_t x; std::memcpy(&x, &bytes[i], 4); out.push_back(x); break; }
                    case 8: { int64_t x; std::memcpy(&x, &bytes[i], 8); out.push_back(x); break; }
                    default: Fail(std::format("{}: unsupported integer size {}", what, size));
                }
            }
            return out;
        }

        // Вещественные числа: строка Base64 (double), массив JSON или одно число
        std::vector<double> Doubles(const Json& v, const std::string& what) const {
            std::vector<double> out;
            if (v.Is(Json::Type::Number))
                return {v.number};
            if (v.Is(Json::Type::Array)) {
                for (const Json& x : v.items)
                    out.push_back(x.number);
                return out;
            }
            if (!v.Is(Json::Type::String))
                Fail(std::format("{}: expected a Base64 string or an array", what));

            const auto bytes = Base64(v.str, what);
            if (types.double_size != 8 || bytes.size() % 8 != 0)
                Fail(std::format("{}: {} bytes is not a multiple of 8 (double size {})", what, bytes.size(), types.double_size));
            out.resize(bytes.size() / 8);
            std::memcpy(out.data(), bytes.data(), bytes.size());
            return out;
        }

        // Значение компоненты c граничного условия или нагрузки (data[c], тип зависимости dependency_type[c]):
        // nullopt - компонента неактивна. Поддерживаются только константы
        std::optional<double> Component(const Json& obj, int c, const std::string& what) const {
            const Json& data = At(obj, "data", what);
            if (!data.Is(Json::Type::Array) || c >= data.items.size())
                return std::nullopt;

            if (const Json* dep = obj.Find("dependency_type"); dep && dep->Is(Json::Type::Array) && c < dep->items.size()) {
                const Json* d = &dep->items[c];
                if (d->Is(Json::Type::Array)) {
                    if (d->items.size() != 1)
                        Fail(std::format("{}: component {}: only constant values are supported", what, c));
                    d = &d->items[0];
                }
                if (d->Is(Json::Type::String) && d->str.empty())
                    return std::nullopt;
                if (!d->Is(Json::Type::Number) || d->number != 0)
                    Fail(std::format("{}: component {}: only constant values are supported (dependency type {})", what, c,
                                     d->Is(Json::Type::Number) ? std::format("{}", d->number) : "\"" + d->str + "\""));
            }

            const Json& x = data.items[c];
            if (x.Is(Json::Type::String) && x.str.empty())
                return std::nullopt;
            const auto values = Doubles(x, std::format("{}: data[{}]", what, c));
            if (values.size() != 1)
                Fail(std::format("{}: component {}: expected one constant value, got {}", what, c, values.size()));
            return values[0];
        }

        // Объекты apply_to: строка "all" - все (возвращается пустой массив и all = true), иначе целые числа
        std::vector<long long> ApplyTo(const Json& obj, const std::string& what, bool& all) const {
            const Json& a = At(obj, "apply_to", what);
            all = a.Is(Json::Type::String) && a.str == "all";
            return all ? std::vector<long long>{} : Ints(a, types.int_size, what + ": apply_to");
        }

        FcTypes types;
        std::string filename;
};

// Число узлов элемента по типу FC; 0 - тип не поддерживается
int FcNodes(int type) {
    switch (type) {
        case 10: return 3;      // TRI3
        case 11: return 6;      // TRI6
        case 12: return 4;      // QUAD4
        case 13: return 8;      // QUAD8
        case 38: case 40: case 82: case 99: case 100: case 101: case 105:
                 return 1;      // сосредоточенные массы и точки
    }
    return 0;
}

// Геометрия элемента по типу FC; false - элемент не входит в сетку (не поддерживается или точечный)
bool FcGeometry(int type, Geometry& g) {
    switch (type) {
        case 10: case 11: g = Geometry::Triangle;  return true;
        case 12: case 13: g = Geometry::Quad;      return true;
    }
    return false;
}

} // namespace

FcModel ReadFC(const std::string& filename) {
    std::ifstream in(filename, std::ios::binary);
    if (!in)
        ComplainAndExit(std::format("Cannot open file {}", filename));
    std::stringstream buffer;
    buffer << in.rdbuf();
    std::string text = buffer.str();
    if (text.compare(0, 3, "\xEF\xBB\xBF") == 0)     // BOM
        text.erase(0, 3);

    const Json root = JsonParser(text, filename).Parse();
    text.clear();
    text.shrink_to_fit();

    FcFile fc(filename);
    if (!root.Is(Json::Type::Object))
        fc.Fail("the root must be a JSON object");

    // header.types - размеры типов в бинарных полях
    if (const Json* header = root.Find("header"))
        if (const Json* types = header->Find("types")) {
            if (const Json* v = types->Find("char"))
                fc.types.char_size = (int)v->number;
            if (const Json* v = types->Find("int"))
                fc.types.int_size = (int)v->number;
            if (const Json* v = types->Find("double"))
                fc.types.double_size = (int)v->number;
        }

    // ---------- Сетка ----------
    const Json& m = fc.At(root, "mesh", "root");
    const auto nids = fc.Ints(fc.At(m, "nids", "mesh"), fc.types.int_size, "mesh.nids");
    const auto xyz = fc.Doubles(fc.At(m, "nodes", "mesh"), "mesh.nodes");
    const auto elemids = fc.Ints(fc.At(m, "elemids", "mesh"), fc.types.int_size, "mesh.elemids");
    const auto elem_types = fc.Ints(fc.At(m, "elem_types", "mesh"), fc.types.char_size, "mesh.elem_types");
    const auto elems = fc.Ints(fc.At(m, "elems", "mesh"), fc.types.int_size, "mesh.elems");
    std::vector<long long> elem_blocks;
    if (const Json* b = m.Find("elem_blocks"))
        elem_blocks = fc.Ints(*b, fc.types.int_size, "mesh.elem_blocks");

    const int n_nodes = nids.size();
    if (const Json* c = m.Find("nodes_count"); c && (int)c->number != n_nodes)
        fc.Fail(std::format("mesh: nodes_count {} != {} node ids", (int)c->number, n_nodes));
    if (elem_types.size() != elemids.size())
        fc.Fail(std::format("mesh: {} element ids but {} element types", elemids.size(), elem_types.size()));

    // Координаты: x y z (или x y) на узел
    int nc = 0;
    if (xyz.size() == 3 * (size_t)n_nodes)
        nc = 3;
    else if (xyz.size() == 2 * (size_t)n_nodes)
        nc = 2;
    else
        fc.Fail(std::format("mesh: {} coordinates for {} nodes", xyz.size(), n_nodes));

    std::unordered_map<long long, int> node_index;
    for (int i = 0; i < n_nodes; ++i)
        if (!node_index.emplace(nids[i], i).second)
            fc.Fail(std::format("mesh: duplicate node id {}", nids[i]));

    // Элементы: узлы подряд, число узлов - по типу
    struct Cell {
        long long id;
        Geometry geom;
        std::vector<int> v;
        long long block;
    };
    std::vector<Cell> cells;
    int dim = 0, skipped = 0;
    size_t off = 0;
    for (size_t i = 0; i < elemids.size(); ++i) {
        const int type = elem_types[i];
        const int k = FcNodes(type);
        if (k == 0)
            fc.Fail(std::format("mesh: element {} has unsupported type {} (only 2D elements are supported)", elemids[i], type));
        if (off + k > elems.size())
            fc.Fail("mesh: elems array is shorter than the element types require");

        Geometry g;
        if (FcGeometry(type, g)) {
            if (!IsSupportedElement(g, k))
                fc.Fail(std::format("mesh: element {} is a {} with {} nodes, only linear elements are supported",
                                    elemids[i], GeometryName(g), k));
            Cell c{elemids[i], g, {}, i < elem_blocks.size() ? elem_blocks[i] : -1};
            for (int j = 0; j < k; ++j) {
                const auto it = node_index.find(elems[off + j]);
                if (it == node_index.end())
                    fc.Fail(std::format("mesh: element {} refers to unknown node id {}", elemids[i], elems[off + j]));
                c.v.push_back(it->second);
            }
            dim = std::max(dim, Dimension(g));
            cells.push_back(std::move(c));
        } else {
            ++skipped;
        }
        off += k;
    }
    if (off != elems.size())
        fc.Fail(std::format("mesh: elems has {} node ids, element types require {}", elems.size(), off));
    if (dim < 2)
        fc.Fail("mesh: no 2D elements");

    double extent = 0.0, z_max = 0.0;
    for (int i = 0; i < n_nodes; ++i)
        for (int d = 0; d < nc; ++d) {
            extent = std::max(extent, std::abs(xyz[nc * i + d] - xyz[d]));
            if (d == 2)
                z_max = std::max(z_max, std::abs(xyz[nc * i + 2]));
        }
    const int space_dim = z_max > 1e-12 * extent ? 3 : dim;

    FcModel model{Mesh(dim, space_dim)};
    Mesh& mesh = model.mesh;
    for (int i = 0; i < n_nodes; ++i)
        mesh.AddVertex(Vertex(xyz[nc * i], xyz[nc * i + 1], nc == 3 ? xyz[nc * i + 2] : 0.0));

    std::unordered_map<long long, int> elem_index;   // id элемента -> номер ячейки сетки
    std::set<long long> blocks_used;
    for (const Cell& c : cells) {
        if (Dimension(c.geom) != dim) {
            ++skipped;
            continue;
        }
        elem_index[c.id] = mesh.AddElement(Element(c.geom, c.v));
        blocks_used.insert(c.block);
    }

    // ---------- Материал и настройки ----------
    std::map<long long, long long> block_material;
    if (const Json* blocks = root.Find("blocks"); blocks && blocks->Is(Json::Type::Array))
        for (const Json& b : blocks->items)
            if (const Json* id = b.Find("id"); id)
                if (const Json* mat = b.Find("material_id"); mat)
                    block_material[(long long)id->number] = (long long)mat->number;

    std::set<long long> materials_used;
    for (long long b : blocks_used)
        if (block_material.count(b))
            materials_used.insert(block_material[b]);

    if (const Json* materials = root.Find("materials"); materials && materials->Is(Json::Type::Array)) {
        for (const Json& mat : materials->items) {
            const Json* id = mat.Find("id");
            const Json* elasticity = mat.Find("elasticity");
            if (!id || !elasticity || !materials_used.count((long long)id->number))
                continue;
            if (!elasticity->Is(Json::Type::Array) || elasticity->items.empty())
                continue;

            const std::string what = std::format("material {}: elasticity", (long long)id->number);
            const Json& group = elasticity->items[0];
            if (const Json* type = group.Find("type")) {
                const Json& t = type->Is(Json::Type::Array) && !type->items.empty() ? type->items[0] : *type;
                if (t.number != 0)
                    fc.Fail(std::format("{}: only ISOTROPIC (type 0) is supported, got type {}", what, t.number));
            }

            const Json& constants = fc.At(group, "constants", what);
            const auto names = fc.Ints(fc.At(group, "const_names", what), fc.types.int_size, what + ": const_names");
            const Json* const_types = group.Find("const_types");
            std::optional<double> E, nu;
            for (size_t i = 0; i < names.size() && i < constants.items.size(); ++i) {
                if (names[i] != 0 && names[i] != 1)
                    continue;
                if (const_types && i < const_types->items.size()) {
                    const Json& ct = const_types->items[i];
                    const Json& t = ct.Is(Json::Type::Array) && !ct.items.empty() ? ct.items[0] : ct;
                    if (t.Is(Json::Type::Number) && t.number != 0)
                        fc.Fail(std::format("{}: only constant E and nu are supported", what));
                }
                const auto values = fc.Doubles(constants.items[i], what + ": constants");
                if (values.size() != 1)
                    fc.Fail(std::format("{}: only constant E and nu are supported", what));
                (names[i] == 0 ? E : nu) = values[0];
            }

            if ((model.E && E && *model.E != *E) || (model.nu && nu && *model.nu != *nu))
                fc.Fail("elements use different materials: only one material is supported");
            if (E)
                model.E = E;
            if (nu)
                model.nu = nu;
        }
    }

    if (const Json* settings = root.Find("settings")) {
        if (const Json* t = settings->Find("type"); t && t->Is(Json::Type::String) && t->str != "static")
            Message(std::format("WARNING: {}: analysis type \"{}\", solving a static problem\n", filename, t->str));
        if (const Json* p = settings->Find("plane_state"); p && p->Is(Json::Type::String) && dim == 2) {
            if (p->str == "p-stress")
                model.plane = PlaneMode::Stress;
            else if (p->str == "p-strain")
                model.plane = PlaneMode::Strain;
            else
                fc.Fail(std::format("settings.plane_state \"{}\" is not supported (p-stress or p-strain)", p->str));
        }
    }

    // ---------- Граничные условия ----------
    // Вся граница сначала свободная, нагрузки на ребра записываются в ее граничные элементы
    mesh.GenerateBoundary();
    auto key = [](int a, int b) { return std::make_pair(std::min(a, b), std::max(a, b)); };
    std::map<std::pair<int, int>, int> bdr_index;
    for (int i = 0; i < mesh.GetNBE(); ++i)
        bdr_index[key(mesh.GetBdrElement(i)[0], mesh.GetBdrElement(i)[1])] = i;

    // Закрепления: flag[c] = 1 (Displacement) по x (c = 0) и y (c = 1), значение - data[c]
    std::map<int, NodeRestraint> restraints;
    if (const Json* list = root.Find("restraints"); list && list->Is(Json::Type::Array)) {
        for (const Json& r : list->items) {
            const std::string what = std::format("restraint {}", r.Find("id") ? (long long)r.Find("id")->number : -1);
            const auto flag = fc.Ints(fc.At(r, "flag", what), fc.types.int_size, what + ": flag");
            std::array<bool, 2> fixed = {false, false};
            std::array<double, 2> value = {0.0, 0.0};
            for (int c = 0; c < 2 && c < flag.size(); ++c) {
                if (flag[c] == 0)
                    continue;
                if (flag[c] != 1)
                    fc.Fail(std::format("{}: flag {} is not supported (only Displacement = 1)", what, flag[c]));
                fixed[c] = true;
                value[c] = fc.Component(r, c, what).value_or(0.0);
            }
            if (!fixed[0] && !fixed[1])
                continue;

            bool all = false;
            auto ids = fc.ApplyTo(r, what, all);
            if (all)
                for (long long id : nids)
                    ids.push_back(id);
            for (long long id : ids) {
                const auto it = node_index.find(id);
                if (it == node_index.end())
                    fc.Fail(std::format("{}: unknown node id {}", what, id));
                NodeRestraint& nr = restraints.try_emplace(it->second, NodeRestraint{it->second, {false, false}, {0.0, 0.0}})
                                        .first->second;
                for (int c = 0; c < 2; ++c)
                    if (fixed[c]) {
                        nr.fixed[c] = true;
                        nr.value[c] = value[c];
                    }
            }
        }
    }
    for (const auto& [v, r] : restraints)
        mesh.AddNodeRestraint(r);

    // Нагрузки на ребра: сначала собираем все ребра (id элемента, номер), чтобы определить нумерацию
    const Json* loads = root.Find("loads");
    std::vector<const Json*> load_list;
    if (loads && loads->Is(Json::Type::Array))
        for (const Json& l : loads->items)
            load_list.push_back(&l);

    auto load_type = [&](const Json& l) { return (int)fc.At(l, "type", "load").number; };
    auto load_name = [&](const Json& l) {
        return std::format("load {} (type {})", l.Find("id") ? (long long)l.Find("id")->number : -1, load_type(l));
    };
    auto is_segment = [](int t) { return t == 2 || t == 31 || t == 32; };

    std::vector<std::pair<int, long long>> all_sides;   // (ячейка, номер ребра из файла)
    std::vector<std::vector<std::pair<int, long long>>> load_sides(load_list.size());
    for (size_t li = 0; li < load_list.size(); ++li) {
        const Json& l = *load_list[li];
        if (!is_segment(load_type(l)))
            continue;
        bool all = false;
        const auto pairs = fc.ApplyTo(l, load_name(l), all);
        if (all || pairs.size() % 2 != 0)
            fc.Fail(std::format("{}: apply_to must be (element id, edge number) pairs", load_name(l)));
        for (size_t k = 0; k < pairs.size(); k += 2) {
            const auto it = elem_index.find(pairs[k]);
            if (it == elem_index.end())
                fc.Fail(std::format("{}: unknown element id {}", load_name(l), pairs[k]));
            load_sides[li].emplace_back(it->second, pairs[k + 1]);
            all_sides.emplace_back(it->second, pairs[k + 1]);
        }
    }

    // Нумерация ребер: подходит, если все ребра нагрузок существуют и лежат на границе. Сначала с 1 (Cubit, Exodus)
    auto side_ok = [&](int e, long long s, int base) {
        const Element& el = mesh.GetElement(e);
        const long long k = s - base;
        return k >= 0 && k < el.Corners() && bdr_index.count(key(el[k], el[(k + 1) % el.Corners()]));
    };
    int base = -1;
    for (int b : {1, 0}) {
        if (std::all_of(all_sides.begin(), all_sides.end(), [&](const auto& p) { return side_ok(p.first, p.second, b); })) {
            base = b;
            break;
        }
    }
    if (!all_sides.empty() && base < 0)
        fc.Fail("loads on edges: some edges are not on the mesh boundary for both 0- and 1-based edge numbering");

    int n_side_loads = 0, n_node_forces = 0;
    for (size_t li = 0; li < load_list.size(); ++li) {
        const Json& l = *load_list[li];
        const int type = load_type(l);
        const std::string what = load_name(l);

        if (type == 5) {    // NodeForce
            const std::array<double, 2> f = {fc.Component(l, 0, what).value_or(0.0), fc.Component(l, 1, what).value_or(0.0)};
            bool all = false;
            auto ids = fc.ApplyTo(l, what, all);
            if (all)
                ids.assign(nids.begin(), nids.end());
            for (long long id : ids) {
                const auto it = node_index.find(id);
                if (it == node_index.end())
                    fc.Fail(std::format("{}: unknown node id {}", what, id));
                mesh.AddNodeForce({it->second, f});
                ++n_node_forces;
            }
            continue;
        }

        if (!is_segment(type))
            fc.Fail(std::format("{}: load type is not supported (supported: 2, 5, 31, 32)", what));

        // Ребро (углы a -> b в порядке обхода ячейки) и внешняя нормаль к его хорде
        struct Side {
            int bdr;
            double length;
            Point normal;
        };
        std::vector<Side> sides;
        double total = 0.0;
        for (const auto& [e, s] : load_sides[li]) {
            const Element& el = mesh.GetElement(e);
            const int k = s - base;
            const Point a = mesh.GetVertex(el[k]), b = mesh.GetVertex(el[(k + 1) % el.Corners()]);
            const double len = std::hypot(b.x - a.x, b.y - a.y);
            const double orient = ElementMeasure(mesh.GetVertices(), el, 2) > 0.0 ? 1.0 : -1.0;
            sides.push_back({bdr_index[key(el[k], el[(k + 1) % el.Corners()])], len,
                             Point(orient * (b.y - a.y) / len, -orient * (b.x - a.x) / len, 0.0)});
            total += len;
        }

        for (const Side& s : sides) {
            std::array<double, 2> t;
            if (type == 2) {            // SegmentDeadStress: давление p, нагрузка -p n
                const double p = fc.Component(l, 0, what).value_or(0.0);
                t = {-p * s.normal.x, -p * s.normal.y};
            } else {                    // 31 - сила на единицу длины, 32 - равнодействующая на все ребра
                t = {fc.Component(l, 0, what).value_or(0.0), fc.Component(l, 1, what).value_or(0.0)};
                if (type == 32)
                    t = {t[0] / total, t[1] / total};
            }

            Element& b = mesh.GetBdrElement(s.bdr);
            b.attr = Attr::NEUMANN;
            b.value[0] += t[0];
            b.value[1] += t[1];
            ++n_side_loads;
        }
    }

    Message(std::format("Read {}: {} nodes, {} elements{}, {} boundary edges; {} restrained nodes, {} node forces, "
                        "{} loaded edges{}{}{}\n",
                        filename, mesh.GetNV(), mesh.GetNE(), skipped > 0 ? std::format(" ({} skipped)", skipped) : "",
                        mesh.GetNBE(), restraints.size(), n_node_forces, n_side_loads,
                        base >= 0 ? std::format(" (edge numbering from {})", base) : "",
                        model.E ? std::format(", E = {:g}", *model.E) : "", model.nu ? std::format(", nu = {:g}", *model.nu) : ""));

    return model;
}
