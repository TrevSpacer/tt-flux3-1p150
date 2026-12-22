// Copyright 2026 TrevSpacer
// SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
// No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>
#include <nlohmann/json.hpp>

namespace ttflux3 {

struct StTensorInfo {
    std::string dtype; // "BF16", "F32", "F16"
    std::vector<uint64_t> shape;
    const uint8_t* data;
    size_t nbytes;
};

class SafeTensorsReader {
public:
    void add_file(const std::string& path) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Cannot open safetensors: " + path);
        struct stat st{};
        ::fstat(fd, &st);
        size_t sz = static_cast<size_t>(st.st_size);
        void* addr = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (addr == MAP_FAILED) throw std::runtime_error("mmap failed: " + path);
        mmaps_.push_back({addr, sz});

        const uint8_t* base = static_cast<const uint8_t*>(addr);
        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, base, 8);
        auto j = nlohmann::json::parse(base + 8, base + 8 + hdr_len);
        const uint8_t* data_base = base + 8 + hdr_len;
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (it.key() == "__metadata__") continue;
            const auto& v = it.value();
            auto offs = v.at("data_offsets").get<std::vector<uint64_t>>();
            StTensorInfo info;
            info.dtype = v.at("dtype").get<std::string>();
            info.shape = v.at("shape").get<std::vector<uint64_t>>();
            info.data = data_base + offs[0];
            info.nbytes = static_cast<size_t>(offs[1] - offs[0]);
            tensors_[it.key()] = info;
        }
    }

    void add_dir_or_file(const std::string& path) {
        namespace fs = std::filesystem;
        if (fs::is_regular_file(path)) {
            add_file(path);
            return;
        }
        // Check for *.safetensors.index.json or all *.safetensors in directory
        for (const auto& entry : fs::directory_iterator(path)) {
            if (entry.path().extension() == ".safetensors") {
                add_file(entry.path().string());
            }
        }
    }

    ~SafeTensorsReader() {
        for (auto& m : mmaps_) ::munmap(m.first, m.second);
    }

    bool has(const std::string& name) const { return tensors_.count(name) > 0; }
    const StTensorInfo& info(const std::string& name) const { return tensors_.at(name); }

    std::vector<float> read_f32(const std::string& name) const {
        const auto& t = tensors_.at(name);
        size_t n = 1;
        for (auto d : t.shape) n *= d;
        std::vector<float> out(n);
        if (t.dtype == "F32") {
            std::memcpy(out.data(), t.data, n * sizeof(float));
        } else if (t.dtype == "BF16") {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(t.data);
            for (size_t i = 0; i < n; ++i) {
                uint32_t u = static_cast<uint32_t>(src[i]) << 16;
                std::memcpy(&out[i], &u, 4);
            }
        } else if (t.dtype == "F16") {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(t.data);
            for (size_t i = 0; i < n; ++i) {
                uint16_t h = src[i];
                uint32_t sign = (uint32_t(h & 0x8000u)) << 16;
                uint32_t exp  = (h >> 10) & 0x1fu;
                uint32_t mant = h & 0x3ffu;
                uint32_t f;
                if (exp == 0) {
                    if (mant == 0) f = sign;
                    else {
                        exp = 127 - 14;
                        while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
                        mant &= 0x3ffu;
                        f = sign | (exp << 23) | (mant << 13);
                    }
                } else if (exp == 31) {
                    f = sign | 0x7f800000u | (mant << 13);
                } else {
                    f = sign | ((exp + 112) << 23) | (mant << 13);
                }
                std::memcpy(&out[i], &f, 4);
            }
        } else {
            throw std::runtime_error("Unsupported safetensors dtype " + t.dtype + " for " + name);
        }
        return out;
    }

    // Read [N, K] linear weight and transpose to [K, N] (optionally pad K to 32, N to n_align)
    std::vector<float> read_linear_T(const std::string& name, uint32_t& out_K, uint32_t& out_N, uint32_t n_align = 32) const {
        const auto& t = tensors_.at(name);
        if (t.shape.size() != 2) throw std::runtime_error("Expected 2D weight: " + name);
        uint32_t N = static_cast<uint32_t>(t.shape[0]);
        uint32_t K = static_cast<uint32_t>(t.shape[1]);
        uint32_t Kp = ((K + 31) / 32) * 32;
        uint32_t Np = ((N + n_align - 1) / n_align) * n_align;
        auto raw = read_f32(name);
        std::vector<float> out(size_t(Kp) * Np, 0.0f);
        for (uint32_t n = 0; n < N; ++n) {
            const float* src = raw.data() + size_t(n) * K;
            for (uint32_t k = 0; k < K; ++k) {
                out[size_t(k) * Np + n] = src[k];
            }
        }
        out_K = Kp;
        out_N = Np;
        return out;
    }

    // Read multiple [Ni, K] weights, transpose and horizontally concatenate into [Kp, Np_sum]
    std::vector<float> read_linear_concat_T(
        const std::vector<std::string>& names, uint32_t& out_K, uint32_t& out_N, uint32_t n_align = 32) const {
        uint32_t K = 0, N_sum = 0;
        for (const auto& nm : names) {
            const auto& t = tensors_.at(nm);
            if (K == 0) K = static_cast<uint32_t>(t.shape[1]);
            else if (K != t.shape[1]) throw std::runtime_error("K mismatch in concat: " + nm);
            N_sum += static_cast<uint32_t>(t.shape[0]);
        }
        uint32_t Kp = ((K + 31) / 32) * 32;
        uint32_t Np = ((N_sum + n_align - 1) / n_align) * n_align;
        std::vector<float> out(size_t(Kp) * Np, 0.0f);
        uint32_t col_off = 0;
        for (const auto& nm : names) {
            const auto& t = tensors_.at(nm);
            uint32_t Ni = static_cast<uint32_t>(t.shape[0]);
            auto raw = read_f32(nm);
            for (uint32_t n = 0; n < Ni; ++n) {
                const float* src = raw.data() + size_t(n) * K;
                for (uint32_t k = 0; k < K; ++k) {
                    out[size_t(k) * Np + (col_off + n)] = src[k];
                }
            }
            col_off += Ni;
        }
        out_K = Kp;
        out_N = Np;
        return out;
    }

private:
    std::vector<std::pair<void*, size_t>> mmaps_;
    std::unordered_map<std::string, StTensorInfo> tensors_;
};

} // namespace ttflux3
