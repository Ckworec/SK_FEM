#ifndef BOUNDARY_CONDITIONS_H
#define BOUNDARY_CONDITIONS_H

#include <vector>

class Mesh;

struct DirichletConditions {
    std::vector<char> fixed;
    std::vector<double> values;
    int count;
};

DirichletConditions CollectDirichletConditions(const Mesh& mesh);

// В каждой строке меняются только её собственные значения и соответствующая компонента RHS.
inline void ApplyDirichletRow(int i, const int* rows, const int* cols, double* values,
                              const char* fixed, const double* prescribed, double* rhs) {
    if (fixed[i]) {
        double diagonal = 0.0;
        for (int p = rows[i]; p < rows[i + 1]; ++p) {
            if (cols[p] == i)
                diagonal = values[p];
            else
                values[p] = 0.0;
        }
        rhs[i] = diagonal * prescribed[i];
    } else {
        for (int p = rows[i]; p < rows[i + 1]; ++p) {
            const int j = cols[p];
            if (fixed[j]) {
                rhs[i] -= values[p] * prescribed[j];
                values[p] = 0.0;
            }
        }
    }
}

#endif // BOUNDARY_CONDITIONS_H
