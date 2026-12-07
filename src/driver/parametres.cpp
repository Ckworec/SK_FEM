#include "parametres.h"

#include <format>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <limits>

#include "toml.hpp"

#include "common/common.h"

namespace {

// Число из toml: целое (E = 210000000000) или с плавающей точкой (E = 2.1e11)
double Number(const toml::value& v) {
    return v.is_integer() ? (double)v.as_integer() : v.as_floating();
}

int Integer(const toml::value& section, const char* section_name, const char* key, int minimum) {
    const auto value = section.at(key).as_integer();
    if (value < minimum || value > std::numeric_limits<int>::max())
        ComplainAndExit(std::format("[{}] {}: expected an integer in [{}, {}]",
                                    section_name, key, minimum, std::numeric_limits<int>::max()));
    return static_cast<int>(value);
}

GeneralParam ReadGeneral(const toml::value& toml) {
    GeneralParam param;

    // [general]
    const toml::value& general = toml.at("general");
    param.threads = Integer(general, "general", "threads", 0);

    if (toml.contains("profile")) {
        const toml::value& section = toml.at("profile");
        ProfileParam& cfg = param.profile.emplace();
        cfg.angle_deg = Number(section.at("angle_deg"));
        if (!std::isfinite(cfg.angle_deg))
            ComplainAndExit("[profile] angle_deg: expected a finite number");

        auto read_pair = [&](const char* key) {
            const toml::array& values = section.at(key).as_array();
            if (values.size() != 2)
                ComplainAndExit(std::format("[profile] {}: expected two numbers", key));
            const std::array<double, 2> pair = {Number(values[0]), Number(values[1])};
            if (!std::isfinite(pair[0]) || !std::isfinite(pair[1]))
                ComplainAndExit(std::format("[profile] {}: expected finite numbers", key));
            return pair;
        };
        if (section.contains("origin"))
            cfg.origin = read_pair("origin");
        if (section.contains("s_range")) {
            cfg.s_range = read_pair("s_range");
            if ((*cfg.s_range)[0] >= (*cfg.s_range)[1])
                ComplainAndExit("[profile] s_range: expected s_min < s_max");
        }
        if (section.contains("samples"))
            cfg.samples = Integer(section, "profile", "samples", 2);
    }
    return param;
}

MeshParam ReadMesh(const toml::value& toml) {
    MeshParam param;
    // [mesh]
    const toml::value& mesh = toml.at("mesh");

    const std::string& src = mesh.at("source").as_string();
    if (src == "triangulate")
        param.source = MeshSource::Triangulate;
    else if (src == "read")
        param.source = MeshSource::Read;
    else
        ComplainAndExit(std::format("[mesh] source: unknown \"{}\", expected triangulate or read", src));

    param.file = mesh.at("file").as_string();
    if (param.file.empty())
        ComplainAndExit("[mesh] file: input file is not set");

    const std::string ext = param.Extension();
    if (param.source == MeshSource::Triangulate && ext != ".bdr" && ext != ".csv")
        ComplainAndExit(std::format("[mesh] file: source = \"triangulate\" needs a .bdr or .csv boundary file, got \"{}\"", param.file));
    if (param.source == MeshSource::Read && ext != ".vtk" && ext != ".fc")
        ComplainAndExit(std::format("[mesh] file: source = \"read\" needs a mesh .vtk or .fc file, got \"{}\"", param.file));

    param.fix = mesh.at("fix").as_boolean();
    param.smooth_iterations = Integer(mesh, "mesh", "smooth_iterations", 0);
    param.check_mesh = mesh.at("check_mesh").as_boolean();
    param.bad_quality = mesh.at("bad_quality").as_floating();
    param.size_spread = mesh.at("size_spread").as_floating();
    param.renumber = mesh.at("renumber").as_boolean();

    if (!(param.bad_quality >= 0.0 && param.bad_quality <= 1.0))
        ComplainAndExit("[mesh] bad_quality: expected a number in [0, 1]");
    if (!std::isfinite(param.size_spread) || param.size_spread < 0.0)
        ComplainAndExit("[mesh] size_spread: expected a finite number >= 0");
    return param;
}

FemParam ReadFem(const toml::value& toml) {
    FemParam param;
    // [fem]
    const toml::value& fem = toml.at("fem");

    param.E = Number(fem.at("E"));
    param.nu = Number(fem.at("nu"));

    const std::string& mode = fem.at("plane").as_string();
    if (mode == "stress")
        param.plane = PlaneMode::Stress;
    else if (mode == "strain")
        param.plane = PlaneMode::Strain;
    else
        ComplainAndExit(std::format("[fem] plane: unknown mode \"{}\", expected stress or strain", mode));

    if (fem.contains("smoothing")) {
        const std::string& smooth = fem.at("smoothing").as_string();
        if (smooth != "consistent")
            ComplainAndExit(std::format("[fem] smoothing: unsupported value \"{}\". Remove this setting to use the consistent resultants method.", smooth));
    }

    if (!std::isfinite(param.E) || param.E <= 0.0)
        ComplainAndExit("[fem] E: expected a finite number > 0");
    if (!(param.nu > -1.0 && param.nu < 0.5))
        ComplainAndExit("[fem] nu: expected a number in (-1, 0.5)");

    // [solver]
    const toml::value& solver_section = toml.at("solver");
    SolverParam& solver = param.solver;

    solver.tol = Number(solver_section.at("tol"));
    solver.max_iter = Integer(solver_section, "solver", "max_iter", 1);

    const std::string& precond = solver_section.at("preconditioner").as_string();
    if (precond == "jacobi")
        solver.preconditioner = PreconditionerType::Jacobi;
    else if (precond == "none")
        solver.preconditioner = PreconditionerType::None;
    else
        ComplainAndExit(std::format("[solver] preconditioner: unknown \"{}\", expected jacobi or none", precond));

    if (solver_section.contains("device")) {
        const std::string& device = solver_section.at("device").as_string();
        if (device == "cpu")
            solver.device = SolverDevice::CPU;
        else if (device == "gpu")
            solver.device = SolverDevice::GPU;
        else
            ComplainAndExit(std::format("[solver] device: unknown \"{}\", expected cpu or gpu", device));
    }
    if (solver_section.contains("work_group_size"))
        solver.work_group_size = Integer(solver_section, "solver", "work_group_size", 0);

    if (!std::isfinite(solver.tol) || solver.tol <= 0.0)
        ComplainAndExit("[solver] tol: expected a finite number > 0");
    return param;
}

} // namespace

void GeneralParam::Read(const std::string& filename) {
    *this = ReadGeneral(toml::parse(filename));
}

void MeshParam::Read(const std::string& filename) {
    *this = ReadMesh(toml::parse(filename));
}

std::string MeshParam::Extension() const {
    std::string ext = std::filesystem::path(file).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return std::tolower(c); });
    return ext;
}

void FemParam::Read(const std::string& filename) {
    *this = ReadFem(toml::parse(filename));
}

RunParam ReadRunParam(const std::string& filename) {
    const auto toml = toml::parse(filename);
    return {ReadGeneral(toml), ReadMesh(toml), ReadFem(toml)};
}
