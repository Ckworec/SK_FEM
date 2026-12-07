#ifndef COMMON_H
#define COMMON_H

#include <string>

// Печатает сообщение в консоль и дописывает его в log.txt (в папке запуска).
// log.txt очищается при первом сообщении за запуск, поэтому в нем только текущий запуск
void Message(const std::string& msg);

// Печатает ошибку в консоль и log.txt и завершает программу с кодом 1
void ComplainAndExit(const std::string& msg);

// Папки относительно папки запуска (run): входные файлы и сохраняемые сетки
constexpr const char* INPUT_DIR = "input_files";
constexpr const char* MESH_DIR = "meshes";
constexpr const char* RESULT_DIR = "results";

// Путь к входному файлу: file берется относительно INPUT_DIR (абсолютный путь не меняется)
std::string InputPath(const std::string& file);

// Путь для сохранения сетки: MESH_DIR/<name>.vtk. Папка создается, если ее нет
std::string MeshPath(const std::string& name);

// Путь для сохранения решения: RESULT_DIR/<name>.vtk. Папка создается, если ее нет
std::string ResultPath(const std::string& name);

#endif // COMMON_H
