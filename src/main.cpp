#include <string>
#include <exception>

#include "common/common.h"
#include "driver/driver.h"

// FEM [params.toml] читает сетку или строит её по контуру, затем решает задачу упругости.
// Сетка сохраняется в meshes/<имя>.vtk, решение - в results/<имя>.vtk.
int main(int argc, char* argv[]) {
    if (argc > 2)
        ComplainAndExit("Usage: FEM [params.toml]");

    const std::string param_file = argc == 2 ? argv[1] : "params.toml";

    try {
        Driver driver(param_file);

        driver.CreateMesh();
        driver.Solve();
        driver.SaveSolution();

        return 0;
    } catch (const std::exception& ex) {
        ComplainAndExit(ex.what());
    }
}
