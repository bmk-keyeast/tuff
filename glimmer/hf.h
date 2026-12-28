// A Hugging Face snapshot directory: config.json and memory-mapped safetensors, read row by row as floats. Matrices are
// stored as BF16/F16/F32 or as Meta's INT4 (`<name>.weight_packed`: codes, the even column in the low nibble;
// `_scale`, `_offset` fp16 per 256 columns; value = (code + offset) * scale).
#pragma once
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

#include "../engine/json.h"

namespace glimmer {
using tuff::Json;
using V = std::vector<float>;

inline float half(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 1023;
    if (e == 0) return (s ? -1.0f : 1.0f) * m * 0x1p-24f;
    const uint32_t u = s | (e == 31 ? 255u : e + 112) << 23 | m << 13;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct Snapshot {
    struct Entry { const uint8_t* data; std::string dtype; std::vector<int64_t> shape; };
    std::map<std::string, Entry> t;
    Json config;

    explicit Snapshot(const std::string& dir) {
        std::ifstream f(dir + "/config.json");
        if (!f) throw std::runtime_error("no config.json in " + dir);
        std::stringstream ss;
        ss << f.rdbuf();
        config = Json::parse(ss.str());
        for (auto& e : std::filesystem::directory_iterator(dir))
            if (e.path().extension() == ".safetensors") add(e.path().string());
        if (t.empty()) throw std::runtime_error("no safetensors in " + dir);
    }

    // name without ".weight"; tensors such as base_kernel have no suffix in the file either
    bool has(const std::string& n) const { return t.count(n + ".weight") || t.count(n + ".weight_packed") || t.count(n); }

    std::vector<int64_t> shape(const std::string& n) const {
        if (auto it = t.find(n + ".weight_packed"); it != t.end()) return {it->second.shape[0], it->second.shape[1] * 2};
        return plain(n).shape;
    }

    // rows [r, r + n) of a matrix (or the whole of a vector: r = 0, n = 1) into d
    void rows(const std::string& name, int64_t r, int64_t n, float* d) const {
        if (auto it = t.find(name + ".weight_packed"); it != t.end()) {
            const int64_t K = it->second.shape[1] * 2;
            const Entry &se = t.at(name + ".weight_scale"), &oe = t.at(name + ".weight_offset");
            const int64_t G = se.shape[1], g = K / G;
            const uint16_t *S = (const uint16_t*)se.data, *O = (const uint16_t*)oe.data;
            for (int64_t i = r; i < r + n; i++)
                for (int64_t b = 0; b < G; b++) {
                    const float s = half(S[i * G + b]), o = half(O[i * G + b]);
                    float lut[16];
                    for (int q = 0; q < 16; q++) lut[q] = (q + o) * s;
                    const uint8_t* p = it->second.data + (i * K + b * g) / 2;
                    for (int64_t j = 0; j < g; j += 2, p++, d += 2) d[0] = lut[*p & 15], d[1] = lut[*p >> 4];
                }
            return;
        }
        const Entry& e = plain(name);
        int64_t w = 1;
        for (size_t i = e.shape.size() > 1 ? 1 : 0; i < e.shape.size(); i++) w *= e.shape[i];
        const int64_t a = r * w, m = n * w;
        if (e.dtype == "F32") std::memcpy(d, e.data + a * 4, m * 4);
        else if (e.dtype == "F16") for (int64_t i = 0; i < m; i++) d[i] = half(((const uint16_t*)e.data)[a + i]);
        else if (e.dtype == "BF16") for (int64_t i = 0; i < m; i++) {
            const uint32_t u = (uint32_t)((const uint16_t*)e.data)[a + i] << 16;
            std::memcpy(d + i, &u, 4);
        }
        else throw std::runtime_error(name + ": dtype " + e.dtype);
    }

    V all(const std::string& name) const {
        const auto s = shape(name);
        int64_t n = 1;
        for (auto x : s) n *= x;
        V v(n);
        rows(name, 0, s.size() > 1 ? s[0] : 1, v.data());
        return v;
    }

  private:
    const Entry& plain(const std::string& n) const {
        auto it = t.find(n + ".weight");
        if (it == t.end()) it = t.find(n);
        if (it == t.end()) throw std::runtime_error("no tensor " + n);
        return it->second;
    }
    void add(const std::string& path) {
        const int fd = open(path.c_str(), O_RDONLY);
        struct stat st;
        if (fd < 0 || fstat(fd, &st)) throw std::runtime_error("cannot open " + path);
        const uint8_t* p = (const uint8_t*)mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);     // kept for the process
        close(fd);
        if (p == MAP_FAILED) throw std::runtime_error("cannot map " + path);
        uint64_t n;
        std::memcpy(&n, p, 8);
        if (n + 8 > (uint64_t)st.st_size) throw std::runtime_error("bad header: " + path);
        const Json h = Json::parse(std::string((const char*)p + 8, n));
        for (auto& [k, v] : h.obj) {
            if (k == "__metadata__") continue;
            Entry e{p + 8 + n + (size_t)v["data_offsets"][0].num, v["dtype"].str, {}};
            for (auto& x : v["shape"].arr) e.shape.push_back((int64_t)x.num);
            if (8 + n + v["data_offsets"][1].num > (double)st.st_size) throw std::runtime_error("truncated: " + path);
            t[k] = e;
        }
    }
};

}  // namespace glimmer
