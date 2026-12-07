#include "common.h"

#include <iostream>
#include <fstream>
#include <cstdlib>
#include <filesystem>
#include <format>

namespace {

// Файл открывается с очисткой при первом обращении.
// Каждая запись сбрасывается на диск (std::endl), чтобы лог не терялся при падении программы
std::ofstream& Log() {
    static std::ofstream log("log.txt", std::ios::trunc);
    return log;
}

} // namespace

void Message(const std::string& msg) {
    std::cout << msg << std::flush;
    Log() << msg << std::flush;
}

void ComplainAndExit(const std::string& msg) {
    std::cout << "##################################\n" <<
                 "#                                #\n" <<
                 "#           Fatal error          #\n" <<
                 "#                                #\n" <<
                 "##################################\n";
    Log() << "##################################\n" <<
             "#                                #\n" <<
             "#           Fatal error          #\n" <<
             "#                                #\n" <<
             "##################################\n";
    std::cerr << "ERROR: " << msg << std::endl;
    Log() << "ERROR: " << msg << std::endl;
    std::exit(1);
}

std::string InputPath(const std::string& file) {
    return (std::filesystem::path(INPUT_DIR) / file).string();
}

namespace {

// dir/<name>.vtk, папка создается, если ее нет
std::string OutputPath(const char* dir, const std::string& name) {
    const std::filesystem::path path = std::filesystem::path(dir) / (name + ".vtk");

    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    if (ec)
        ComplainAndExit(std::format("Cannot create directory {}: {}", path.parent_path().string(), ec.message()));

    return path.string();
}

} // namespace

std::string MeshPath(const std::string& name) {
    return OutputPath(MESH_DIR, name);
}

std::string ResultPath(const std::string& name) {
    return OutputPath(RESULT_DIR, name);
}
