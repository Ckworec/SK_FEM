#ifndef PROFILE_H
#define PROFILE_H

#include <string>
#include <vector>

#include "mesh/mesh.h"
#include "driver/parametres.h"

// Записывает перемещения, сглаженные и поэлементные поля на прямой в CSV.
// Для точек вне области сохраняет координаты и NaN вместо значений.
void SaveLineProfile(const std::string& filename, const Mesh& mesh, const ProfileParam& param, const FemParam& fem,
                     const std::vector<double>& u, const std::vector<double>& strain,
                     const std::vector<double>& stress);

#endif // PROFILE_H
