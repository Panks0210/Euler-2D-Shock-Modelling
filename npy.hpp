// npy.hpp — minimal writer for NumPy .npy files (float64, C order)
#pragma once
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace euler {

inline void write_npy_f64(const std::string& path, const std::vector<double>& data,
                          const std::vector<size_t>& shape) {
    std::string shp = "(";
    for (size_t k = 0; k < shape.size(); ++k) shp += std::to_string(shape[k]) + (shape.size() == 1 || k + 1 < shape.size() ? ", " : "");
    shp += ")";
    std::string header = "{'descr': '<f8', 'fortran_order': False, 'shape': " + shp + ", }";
    const size_t total = 10 + header.size() + 1;
    header.append((64 - total % 64) % 64, ' ');
    header += '\n';
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    const char magic[] = "\x93NUMPY";
    f.write(magic, 6);
    const char ver[2] = {1, 0};
    f.write(ver, 2);
    const unsigned short hl = static_cast<unsigned short>(header.size());
    f.write(reinterpret_cast<const char*>(&hl), 2);
    f.write(header.data(), header.size());
    f.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(double));
}

}  // namespace euler
