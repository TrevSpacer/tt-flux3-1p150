// Copyright 2026 TrevSpacer
// SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
// No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>
#include <zlib.h>

#include <nlohmann/json.hpp>
#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_buffer.hpp>
#include <tt-metalium/memory_pin.hpp>
#include <ttnn/tensor/host_buffer/functions.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/types.hpp>
#include <ttnn/types.hpp>

namespace ttflux3 {

constexpr uint64_t TTF3_ALIGN = 4096;
constexpr uint32_t TTF3_VERSION = 1;
constexpr uint32_t DRAM_BANKS = 8;

struct alignas(64) Ttf3Header {
    char     magic[8];
    uint32_t version;
    uint32_t num_tensors;
    uint64_t manifest_offset;
    uint64_t manifest_size;
    uint64_t data_offset;
    uint64_t total_file_size;
    uint64_t reserved[2];
};
static_assert(sizeof(Ttf3Header) == 64, "Ttf3Header must be 64 bytes");

enum class MemKind : uint8_t {
    DRAM_INTERLEAVED = 0,
    DRAM_WIDTH_SHARDED_8 = 1,
    L1_INTERLEAVED = 2,
    HOST_ONLY = 3,
};

inline std::string dtype_to_str(tt::tt_metal::DataType dt) {
    using tt::tt_metal::DataType;
    switch (dt) {
        case DataType::BFLOAT16:  return "bf16";
        case DataType::BFLOAT8_B: return "bfp8";
        case DataType::BFLOAT4_B: return "bfp4";
        case DataType::FLOAT32:   return "f32";
        case DataType::UINT32:    return "u32";
        case DataType::INT32:     return "i32";
        case DataType::UINT16:    return "u16";
        case DataType::UINT8:     return "u8";
        default: throw std::runtime_error("Unsupported DataType in ttf3");
    }
}

inline tt::tt_metal::DataType str_to_dtype(const std::string& s) {
    using tt::tt_metal::DataType;
    if (s == "bf16") return DataType::BFLOAT16;
    if (s == "bfp8") return DataType::BFLOAT8_B;
    if (s == "bfp4") return DataType::BFLOAT4_B;
    if (s == "f32")  return DataType::FLOAT32;
    if (s == "u32")  return DataType::UINT32;
    if (s == "i32")  return DataType::INT32;
    if (s == "u16")  return DataType::UINT16;
    if (s == "u8")   return DataType::UINT8;
    throw std::runtime_error("Unknown dtype: " + s);
}

inline std::string mem_to_str(MemKind m) {
    switch (m) {
        case MemKind::DRAM_INTERLEAVED:     return "dram";
        case MemKind::DRAM_WIDTH_SHARDED_8: return "dram_wsh8";
        case MemKind::L1_INTERLEAVED:       return "l1";
        case MemKind::HOST_ONLY:            return "host";
    }
    return "dram";
}

inline MemKind str_to_mem(const std::string& s) {
    if (s == "dram")      return MemKind::DRAM_INTERLEAVED;
    if (s == "dram_wsh8") return MemKind::DRAM_WIDTH_SHARDED_8;
    if (s == "l1")        return MemKind::L1_INTERLEAVED;
    if (s == "host")      return MemKind::HOST_ONLY;
    throw std::runtime_error("Unknown mem kind: " + s);
}

inline tt::tt_metal::MemoryConfig make_mem_config(MemKind m, const ttnn::Shape& shape) {
    using namespace tt::tt_metal;
    if (m == MemKind::DRAM_INTERLEAVED) {
        return MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM);
    }
    if (m == MemKind::L1_INTERLEAVED) {
        return MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::L1);
    }
    if (m == MemKind::DRAM_WIDTH_SHARDED_8) {
        uint32_t rank = shape.rank();
        uint32_t H = 1;
        for (uint32_t i = 0; i + 1 < rank; ++i) H *= shape[i];
        uint32_t W = shape[rank - 1];
        if (W % (32 * DRAM_BANKS) != 0) {
            throw std::runtime_error("DRAM_WIDTH_SHARDED_8 requires W % 256 == 0");
        }
        CoreRangeSet dram_grid(std::set<CoreRange>{CoreRange({0, 0}, {DRAM_BANKS - 1, 0})});
        ShardSpec ss(dram_grid, {H, W / DRAM_BANKS}, ShardOrientation::ROW_MAJOR);
        return MemoryConfig(TensorMemoryLayout::WIDTH_SHARDED, BufferType::DRAM, ss);
    }
    return MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM);
}

struct TensorEntry {
    std::string name;
    std::vector<uint32_t> shape;
    tt::tt_metal::DataType dtype;
    tt::tt_metal::Layout layout;
    MemKind mem;
    uint64_t offset;
    uint64_t size;
    uint32_t crc32;
};

class Ttf3Writer {
public:
    explicit Ttf3Writer(const std::string& path, nlohmann::json meta = nlohmann::json::object())
        : path_(path), meta_(std::move(meta)) {
        fd_ = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd_ < 0) throw std::runtime_error("Failed to open for write: " + path);
        // Reserve 4096 bytes for header + padding so first tensor payload is 4096B aligned
        std::vector<uint8_t> zeros(TTF3_ALIGN, 0);
        write_all(zeros.data(), zeros.size());
        cur_offset_ = TTF3_ALIGN;
    }

    ~Ttf3Writer() {
        if (fd_ >= 0) ::close(fd_);
    }

    // Pre-tilize & pre-pack a float32 host array into exact tt-metal device layout (no device required!)
    void add_f32_packed(
        const std::string& name,
        const std::vector<float>& data,
        const std::vector<uint32_t>& shape_vec,
        tt::tt_metal::DataType dtype,
        tt::tt_metal::Layout layout,
        MemKind mem) {
        using namespace tt::tt_metal;
        ttsl::SmallVector<uint32_t> sv(shape_vec.begin(), shape_vec.end());
        ttnn::Shape shape(sv);
        // Always pack host tensor using interleaved spec (physical tile bytes are identical; mem_cfg applied at DMA!)
        TensorSpec spec(shape, TensorLayout(dtype, PageConfig(layout), MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM)));
        auto host_t = ttnn::Tensor::from_vector<float>(data, spec, nullptr);
        auto hb = tt::tt_metal::host_buffer::get_host_buffer(host_t);
        auto bytes = hb.view_bytes();
        add_raw_bytes(name, bytes.data(), bytes.size(), shape_vec, dtype, layout, mem);
    }

    // Add pre-packed host Tensor directly (e.g. from prepare_conv3d_weights)
    void add_host_tensor(const std::string& name, const ttnn::Tensor& host_t, MemKind mem) {
        auto hb = tt::tt_metal::host_buffer::get_host_buffer(host_t);
        auto bytes = hb.view_bytes();
        const auto& ls = host_t.logical_shape();
        std::vector<uint32_t> sv(ls.rank());
        for (uint32_t i = 0; i < ls.rank(); ++i) sv[i] = ls[i];
        add_raw_bytes(name, bytes.data(), bytes.size(), sv, host_t.dtype(), host_t.layout(), mem);
    }

    // Add raw bytes (for HOST_ONLY tables like bf16 embed_tokens or pre-packed buffers)
    void add_raw_bytes(
        const std::string& name,
        const void* data,
        size_t nbytes,
        const std::vector<uint32_t>& shape_vec,
        tt::tt_metal::DataType dtype,
        tt::tt_metal::Layout layout,
        MemKind mem) {
        pad_to_align();
        uint64_t off = cur_offset_;
        write_all(data, nbytes);
        cur_offset_ += nbytes;
        uint32_t crc = static_cast<uint32_t>(::crc32(0L, reinterpret_cast<const Bytef*>(data), static_cast<uInt>(nbytes)));
        entries_.push_back(TensorEntry{name, shape_vec, dtype, layout, mem, off, nbytes, crc});
    }

    void finalize() {
        pad_to_align();
        uint64_t manifest_off = cur_offset_;
        nlohmann::json j;
        j["meta"] = meta_;
        j["tensors"] = nlohmann::json::array();
        for (const auto& e : entries_) {
            j["tensors"].push_back({
                {"name", e.name},
                {"shape", e.shape},
                {"dtype", dtype_to_str(e.dtype)},
                {"layout", e.layout == tt::tt_metal::Layout::TILE ? "tile" : "rm"},
                {"mem", mem_to_str(e.mem)},
                {"offset", e.offset},
                {"size", e.size},
                {"crc32", e.crc32},
            });
        }
        std::string jstr = j.dump();
        write_all(jstr.data(), jstr.size());
        cur_offset_ += jstr.size();

        Ttf3Header hdr{};
        std::memcpy(hdr.magic, "TTF3BIN1", 8);
        hdr.version = TTF3_VERSION;
        hdr.num_tensors = static_cast<uint32_t>(entries_.size());
        hdr.manifest_offset = manifest_off;
        hdr.manifest_size = jstr.size();
        hdr.data_offset = TTF3_ALIGN;
        hdr.total_file_size = cur_offset_;

        if (::pwrite(fd_, &hdr, sizeof(hdr), 0) != sizeof(hdr)) {
            throw std::runtime_error("Failed to write Ttf3Header");
        }
        ::fsync(fd_);
        ::close(fd_);
        fd_ = -1;
    }

private:
    void write_all(const void* ptr, size_t n) {
        const uint8_t* p = static_cast<const uint8_t*>(ptr);
        while (n > 0) {
            ssize_t w = ::write(fd_, p, n);
            if (w <= 0) throw std::runtime_error("write() failed on " + path_);
            p += w;
            n -= static_cast<size_t>(w);
        }
    }

    void pad_to_align() {
        uint64_t rem = cur_offset_ % TTF3_ALIGN;
        if (rem != 0) {
            size_t pad = static_cast<size_t>(TTF3_ALIGN - rem);
            std::vector<uint8_t> zeros(pad, 0);
            write_all(zeros.data(), pad);
            cur_offset_ += pad;
        }
    }

    std::string path_;
    nlohmann::json meta_;
    int fd_ = -1;
    uint64_t cur_offset_ = 0;
    std::vector<TensorEntry> entries_;
};

class Ttf3Reader {
public:
    explicit Ttf3Reader(const std::string& path) : path_(path) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Failed to open ttf3: " + path);
        struct stat st{};
        if (::fstat(fd, &st) != 0) {
            ::close(fd);
            throw std::runtime_error("fstat failed: " + path);
        }
        size_ = static_cast<size_t>(st.st_size);
        void* addr = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (addr == MAP_FAILED) throw std::runtime_error("mmap failed: " + path);
        ::madvise(addr, size_, MADV_SEQUENTIAL);
#ifdef MADV_HUGEPAGE
        ::madvise(addr, size_, MADV_HUGEPAGE);
#endif
        size_t sz_copy = size_;
        mmap_owner_ = std::shared_ptr<void>(addr, [sz_copy](void* p) {
            if (p) ::munmap(p, sz_copy);
        });
        base_ = static_cast<const uint8_t*>(addr);

        if (size_ < sizeof(Ttf3Header)) throw std::runtime_error("Truncated ttf3 header: " + path);
        Ttf3Header hdr{};
        std::memcpy(&hdr, base_, sizeof(hdr));
        if (std::memcmp(hdr.magic, "TTF3BIN1", 8) != 0 || hdr.version != TTF3_VERSION) {
            throw std::runtime_error("Invalid ttf3 magic/version: " + path);
        }
        if (hdr.manifest_offset + hdr.manifest_size > size_) {
            throw std::runtime_error("Manifest out of bounds: " + path);
        }
        auto j = nlohmann::json::parse(base_ + hdr.manifest_offset, base_ + hdr.manifest_offset + hdr.manifest_size);
        meta_ = j.value("meta", nlohmann::json::object());
        for (const auto& t : j.at("tensors")) {
            TensorEntry e;
            e.name = t.at("name").get<std::string>();
            e.shape = t.at("shape").get<std::vector<uint32_t>>();
            e.dtype = str_to_dtype(t.at("dtype").get<std::string>());
            e.layout = (t.at("layout").get<std::string>() == "tile")
                           ? tt::tt_metal::Layout::TILE
                           : tt::tt_metal::Layout::ROW_MAJOR;
            e.mem = str_to_mem(t.at("mem").get<std::string>());
            e.offset = t.at("offset").get<uint64_t>();
            e.size = t.at("size").get<uint64_t>();
            e.crc32 = t.at("crc32").get<uint32_t>();
            if (e.offset + e.size > size_) throw std::runtime_error("Tensor OOB: " + e.name);
            index_[e.name] = e;
            order_.push_back(e.name);
        }
    }

    const nlohmann::json& meta() const { return meta_; }
    bool has(const std::string& name) const { return index_.count(name) > 0; }
    const TensorEntry& entry(const std::string& name) const { return index_.at(name); }
    const std::vector<std::string>& names() const { return order_; }

    // Zero-copy mmap pointer for host-only tensors!
    template <typename T>
    std::pair<const T*, size_t> host_span(const std::string& name) const {
        const auto& e = index_.at(name);
        return {reinterpret_cast<const T*>(base_ + e.offset), e.size / sizeof(T)};
    }

    // Zero-copy mmap -> HostBuffer -> MeshDevice DMA upload!
    ttnn::Tensor load_device(
        const std::string& name,
        tt::tt_metal::distributed::MeshDevice* dev,
        std::optional<MemKind> mem_override = std::nullopt,
        bool verify_crc = false) const {
        using namespace tt::tt_metal;
        const auto& e = index_.at(name);
        const uint8_t* ptr = base_ + e.offset;
        if (verify_crc) {
            uint32_t got = static_cast<uint32_t>(::crc32(0L, ptr, static_cast<uInt>(e.size)));
            if (got != e.crc32) throw std::runtime_error("CRC32 mismatch on " + name);
        }
        ttsl::SmallVector<uint32_t> sv(e.shape.begin(), e.shape.end());
        ttnn::Shape shape(sv);
        MemKind mk = mem_override.value_or(e.mem);
        MemoryConfig dev_mem = make_mem_config(mk, shape);
        MemoryConfig host_mem(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM);
        TensorSpec host_spec(shape, TensorLayout(e.dtype, PageConfig(e.layout), host_mem));

        MemoryPin pin(mmap_owner_);
        HostBuffer hb;
        uint8_t* mut_ptr = const_cast<uint8_t*>(ptr); // borrowed read-only mmap pinned for DMA
        switch (e.dtype) {
            case DataType::FLOAT32:
                hb = HostBuffer(ttsl::Span<float>(reinterpret_cast<float*>(mut_ptr), e.size / sizeof(float)), pin);
                break;
            case DataType::BFLOAT16:
                hb = HostBuffer(ttsl::Span<bfloat16>(reinterpret_cast<bfloat16*>(mut_ptr), e.size / sizeof(bfloat16)), pin);
                break;
            case DataType::BFLOAT8_B:
            case DataType::BFLOAT4_B:
            case DataType::UINT32:
                hb = HostBuffer(ttsl::Span<uint32_t>(reinterpret_cast<uint32_t*>(mut_ptr), e.size / sizeof(uint32_t)), pin);
                break;
            case DataType::INT32:
                hb = HostBuffer(ttsl::Span<int32_t>(reinterpret_cast<int32_t*>(mut_ptr), e.size / sizeof(int32_t)), pin);
                break;
            case DataType::UINT16:
                hb = HostBuffer(ttsl::Span<uint16_t>(reinterpret_cast<uint16_t*>(mut_ptr), e.size / sizeof(uint16_t)), pin);
                break;
            case DataType::UINT8:
                hb = HostBuffer(ttsl::Span<uint8_t>(mut_ptr, e.size), pin);
                break;
            default:
                throw std::runtime_error("Unsupported dtype in load_device");
        }
        ttnn::Tensor host_t(std::move(hb), host_spec);
        return host_t.to_device(dev, dev_mem);
    }

private:
    std::string path_;
    size_t size_ = 0;
    std::shared_ptr<void> mmap_owner_;
    const uint8_t* base_ = nullptr;
    nlohmann::json meta_;
    std::unordered_map<std::string, TensorEntry> index_;
    std::vector<std::string> order_;
};

} // namespace ttflux3
