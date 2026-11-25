#pragma once

#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace matrix_ood {

namespace fs = std::filesystem;
static_assert(std::endian::native == std::endian::little);

template <class T>
struct Vectors {
    uint32_t rows, cols;
    std::vector<T> values;
};

template <class T>
Vectors<T> read_vectors(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    uint32_t shape[2];
    if (!in.read(reinterpret_cast<char*>(shape), sizeof(shape)) || !shape[0] || !shape[1])
        throw std::runtime_error("Invalid matrix header in " + path.string());
    const auto entries = uint64_t(shape[0]) * shape[1];
    const auto bytes = fs::file_size(path);
    if ((bytes - sizeof(shape)) % sizeof(T) || entries != (bytes - sizeof(shape)) / sizeof(T) ||
        entries > size_t(std::numeric_limits<std::streamsize>::max()) / sizeof(T))
        throw std::runtime_error("Unexpected matrix size in " + path.string());
    Vectors<T> result{shape[0], shape[1], std::vector<T>(entries)};
    if (!in.read(reinterpret_cast<char*>(result.values.data()), entries * sizeof(T)))
        throw std::runtime_error("Failed to read " + path.string());
    if constexpr (std::is_floating_point_v<T>) {
        for (const auto value : result.values)
            if (!std::isfinite(value)) throw std::runtime_error("Nonfinite coordinate in " + path.string());
    }
    return result;
}

}  // namespace matrix_ood
