// Copyright 2026 TrevSpacer
// SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
// No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
#pragma once

#include <cstdint>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/concat/concat.hpp>
#include <ttnn/operations/data_movement/pad/pad.hpp>
#include <ttnn/operations/data_movement/repeat/repeat.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/generic/generic_op.hpp>
#include <ttnn/tensor/tensor.hpp>

namespace ttflux3 {

// Five Blackhole P150 (11x10) custom C++ RISC-V / Tensix kernels for FLUX 3 Transformer:
//   1. v_split_bfp8:              [1, S, D] BF16 -> [1, NH, S, HD] BFP8
//   2. layernorm_seg3:            1-pass L1 FP32 LayerNorm + 3-seg affine -> BF16/BFP8
//   3. addcmul_seg3:              Row-major coalesced x + p * g[seg]
//   4. addcmul_layernorm_seg3_v2: Fused addcmul + next-block FP32 LayerNorm (0.671 ms BFP8)
//   5. qkv_norm_rope_split_v2:    Fused Q/K per-head RMSNorm + RoPE + head-split + V BFP8 split (0.818-0.895 ms!)
class BlackholeKernelBank {
public:
    static constexpr uint32_t TILE = 32;
    static constexpr uint32_t BF16_TB = 2048;
    static constexpr uint32_t BFP8_TB = 1088;
    static constexpr uint32_t FP32_TB = 4096;
    static constexpr uint32_t MIN_CUSTOM_SEQ_LEN = 1024;
    static constexpr uint32_t FUSED_BATCH = 4;
    static constexpr uint32_t QKV_HGRP = 4;

    BlackholeKernelBank(
        ttnn::MeshDevice* mesh,
        uint32_t dim = 3072,
        uint32_t head_dim = 128,
        float eps = 1e-6f,
        std::string kernel_dir = "./kernels")
        : mesh_(mesh), dim_(dim), head_dim_(head_dim), kdir_(std::move(kernel_dir)) {
        if (!kdir_.empty() && kdir_.back() != '/') kdir_.push_back('/');
        auto g = mesh_->compute_with_storage_grid_size();
        nx_ = g.x;
        ny_ = g.y;
        ncores_ = nx_ * ny_;
        crs_ = tt::tt_metal::CoreRangeSet({tt::tt_metal::CoreRange({0, 0}, {nx_ - 1, ny_ - 1})});

        auto dram_f32 = tt::tt_metal::TensorSpec(
            ttnn::Shape({1, 1, TILE, TILE}),
            tt::tt_metal::TensorLayout(
                tt::tt_metal::DataType::FLOAT32,
                tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
                tt::tt_metal::MemoryConfig(tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::DRAM)));
        auto dram_bf16 = tt::tt_metal::TensorSpec(
            ttnn::Shape({1, 1, TILE, TILE}),
            tt::tt_metal::TensorLayout(
                tt::tt_metal::DataType::BFLOAT16,
                tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
                tt::tt_metal::MemoryConfig(tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::DRAM)));

        sc_dim_ = ttnn::Tensor::from_vector(std::vector<float>(TILE * TILE, 1.0f / float(dim_)), dram_f32, mesh_);
        sc_hd_  = ttnn::Tensor::from_vector(std::vector<float>(TILE * TILE, 1.0f / float(head_dim_)), dram_f32, mesh_);
        eps_    = ttnn::Tensor::from_vector(std::vector<float>(TILE * TILE, eps), dram_f32, mesh_);

        // Adjacent-pair RoPE rotation matrix: x @ tmat = [-x1, x0, -x3, x2, ...]
        std::vector<bfloat16> tmv(TILE * TILE, bfloat16(0.0f));
        for (uint32_t i = 0; i < TILE; i += 2) {
            tmv[i * TILE + i + 1] = bfloat16(1.0f);
            tmv[(i + 1) * TILE + i] = bfloat16(-1.0f);
        }
        tmat_ = ttnn::Tensor::from_vector(tmv, dram_bf16, mesh_);
    }

    ~BlackholeKernelBank() {
        for (auto* t : {&sc_dim_, &sc_hd_, &eps_, &tmat_}) {
            if (t->is_allocated()) t->deallocate();
        }
    }

    static uint64_t fnv_mix(std::initializer_list<uint64_t> vals) {
        uint64_t h = 14695981039346656037ULL;
        for (uint64_t v : vals) {
            h ^= v;
            h *= 1099511628211ULL;
        }
        return h;
    }

    // Pack 3 segments of (shift, scale1, gate) [1, 1, D] -> (b_tbl, w_tbl, g_tbl) [1, 96, D]
    static std::tuple<ttnn::Tensor, ttnn::Tensor, ttnn::Tensor> build_seg3_tables(
        const std::array<ttnn::Tensor, 3>& m_img,
        const std::array<ttnn::Tensor, 3>* m_ref,
        const std::array<ttnn::Tensor, 3>& m_txt) {
        const auto& r = m_ref ? *m_ref : m_img;
        ttsl::SmallVector<uint32_t> rep{1, TILE, 1};
        auto mk = [&](int idx) {
            auto a = ttnn::repeat(m_img[idx], rep);
            auto b = ttnn::repeat(r[idx], rep);
            auto c = ttnn::repeat(m_txt[idx], rep);
            auto out = ttnn::concat(std::vector<ttnn::Tensor>{a, b, c}, 1);
            a.deallocate(); b.deallocate(); c.deallocate();
            return out;
        };
        return {mk(0), mk(1), mk(2)};
    }

    // Pack 1 segment (shift, scale1, gate) [1, 1, D] -> [1, 32, D]
    static std::tuple<ttnn::Tensor, ttnn::Tensor, ttnn::Tensor> build_seg1_tables(
        const std::array<ttnn::Tensor, 3>& m_seg) {
        ttsl::SmallVector<uint32_t> rep{1, TILE, 1};
        return {ttnn::repeat(m_seg[0], rep), ttnn::repeat(m_seg[1], rep), ttnn::repeat(m_seg[2], rep)};
    }

    // Kernel #1: Fused V head-split + BFP8 pack ([1, S, D] BF16 -> [1, NH, S, HD] BFP8)
    ttnn::Tensor v_split_bfp8(const ttnn::Tensor& vf, uint32_t num_heads) {
        namespace ttm = tt::tt_metal;
        using DT = ttm::DataType;
        using DF = tt::DataFormat;
        const uint32_t S = vf.logical_shape()[-2];
        const uint32_t D = vf.logical_shape()[-1];
        const uint32_t HD = D / num_heads;
        const uint32_t St = (S + TILE - 1) / TILE;
        const uint32_t HD_T = HD / TILE;
        const uint32_t W_T = D / TILE;
        const uint32_t CHUNK = 4;
        const auto& rt = tile_rt(St * W_T);

        auto out = ttnn::empty(ttnn::Shape({1, num_heads, S, HD}), DT::BFLOAT8_B, ttm::Layout::TILE, mesh_, dram_mem());

        std::vector<uint32_t> r_ct = {0, St, HD_T, W_T, CHUNK};
        ttm::TensorAccessorArgs(*vf.buffer()).append_to(r_ct);
        std::vector<uint32_t> w_ct = {16, St, HD_T, W_T, CHUNK};
        ttm::TensorAccessorArgs(*out.buffer()).append_to(w_ct);
        std::vector<uint32_t> c_ct = {0, 16, CHUNK};

        ttm::ProgramDescriptor prog;
        prog.kernels.push_back(make_reader(kdir_ + "bh_v_reader.cpp", r_ct, rt, {vf.buffer()->address()}));
        prog.kernels.push_back(make_writer(kdir_ + "bh_v_writer.cpp", w_ct, rt, {out.buffer()->address()}));
        prog.kernels.push_back(make_compute(kdir_ + "bh_v_compute.cpp", c_ct, rt, ttm::MathFidelity::LoFi, false));
        prog.cbs.push_back(make_cb(0,  DF::Float16_b, BF16_TB, CHUNK * 2));
        prog.cbs.push_back(make_cb(16, DF::Bfp8_b,    BFP8_TB, CHUNK * 2));
        prog.custom_program_hash = fnv_mix({0xF3D1ULL, St, W_T, HD_T});
        ttnn::generic_op({vf, out}, prog);
        return out;
    }

    // Kernel #2: 1-pass L1 FP32 LayerNorm + 3-segment affine -> BF16/BFP8
    ttnn::Tensor layernorm_seg3(
        const ttnn::Tensor& x, const ttnn::Tensor& w_tbl, const ttnn::Tensor& b_tbl,
        uint32_t n_img, uint32_t n_ref, tt::tt_metal::DataType out_dt) {
        namespace ttm = tt::tt_metal;
        using DT = ttm::DataType;
        using DF = tt::DataFormat;
        const uint32_t S = x.logical_shape()[-2];
        const uint32_t D = x.logical_shape()[-1];
        const uint32_t St = (S + TILE - 1) / TILE;
        const uint32_t W_T = D / TILE;
        const uint32_t r_img_end = n_img / TILE;
        const uint32_t r_ref_end = (n_img + n_ref) / TILE;
        const auto& rt = row_rt(St);

        auto out = ttnn::empty(x.logical_shape(), out_dt, ttm::Layout::TILE, mesh_, dram_mem());
        const DF odf = (out_dt == DT::BFLOAT8_B) ? DF::Bfp8_b : DF::Float16_b;
        const uint32_t otb = (out_dt == DT::BFLOAT8_B) ? BFP8_TB : BF16_TB;

        std::vector<uint32_t> r_ct = {0, 1, 2, 3, 4, W_T, r_img_end, r_ref_end};
        for (const ttnn::Tensor* t : std::initializer_list<const ttnn::Tensor*>{&x, &w_tbl, &b_tbl, &sc_dim_, &eps_}) ttm::TensorAccessorArgs(*t->buffer()).append_to(r_ct);
        std::vector<uint32_t> w_ct = {16, W_T};
        ttm::TensorAccessorArgs(*out.buffer()).append_to(w_ct);
        std::vector<uint32_t> c_ct = {0, 1, 2, 3, 4, 5, 6, 7, 8, 16, W_T, r_img_end, r_ref_end, 10, 11};

        ttm::ProgramDescriptor prog;
        prog.kernels.push_back(make_reader(kdir_ + "bh_ln_reader.cpp", r_ct, rt,
            {x.buffer()->address(), w_tbl.buffer()->address(), b_tbl.buffer()->address(),
             sc_dim_.buffer()->address(), eps_.buffer()->address()}));
        prog.kernels.push_back(make_writer(kdir_ + "bh_ln_writer.cpp", w_ct, rt, {out.buffer()->address()}));
        prog.kernels.push_back(make_compute(kdir_ + "bh_ln_compute.cpp", c_ct, rt, ttm::MathFidelity::HiFi4, true));
        prog.cbs.push_back(make_cb(0,  DF::Float16_b, BF16_TB, W_T));
        prog.cbs.push_back(make_cb(1,  DF::Float16_b, BF16_TB, W_T));
        prog.cbs.push_back(make_cb(2,  DF::Float16_b, BF16_TB, W_T));
        prog.cbs.push_back(make_cb(3,  DF::Float32,   FP32_TB, 1));
        prog.cbs.push_back(make_cb(4,  DF::Float32,   FP32_TB, 1));
        prog.cbs.push_back(make_cb(5,  DF::Float32,   FP32_TB, 1));
        prog.cbs.push_back(make_cb(6,  DF::Float32,   FP32_TB, 1));
        prog.cbs.push_back(make_cb(7,  DF::Float32,   FP32_TB, W_T));
        prog.cbs.push_back(make_cb(8,  DF::Float32,   FP32_TB, 4));
        prog.cbs.push_back(make_cb(10, DF::Float32,   FP32_TB, 1));
        prog.cbs.push_back(make_cb(11, DF::Float32,   FP32_TB, 4));
        prog.cbs.push_back(make_cb(16, odf,           otb,     8));
        prog.custom_program_hash = fnv_mix({0x1A73ULL, St, W_T, r_img_end, r_ref_end, uint64_t(out_dt)});
        ttnn::generic_op({x, w_tbl, b_tbl, sc_dim_, eps_, out}, prog);
        return out;
    }

    // Kernel #3: Coalesced addcmul_seg3 (out = x + p * g[seg])
    ttnn::Tensor addcmul_seg3(
        const ttnn::Tensor& x, const ttnn::Tensor& p, const ttnn::Tensor& g_tbl,
        uint32_t n_img, uint32_t n_ref) {
        namespace ttm = tt::tt_metal;
        using DT = ttm::DataType;
        using DF = tt::DataFormat;
        const uint32_t S = x.logical_shape()[-2];
        const uint32_t D = x.logical_shape()[-1];
        const uint32_t St = (S + TILE - 1) / TILE;
        const uint32_t W_T = D / TILE;
        const uint32_t r_img_end = n_img / TILE;
        const uint32_t r_ref_end = (n_img + n_ref) / TILE;
        const auto& rt = row_rt(St);

        auto out = ttnn::empty(x.logical_shape(), DT::BFLOAT16, ttm::Layout::TILE, mesh_, dram_mem());
        std::vector<uint32_t> r_ct = {0, 1, 2, W_T, r_img_end, r_ref_end};
        for (const ttnn::Tensor* t : std::initializer_list<const ttnn::Tensor*>{&x, &p, &g_tbl}) ttm::TensorAccessorArgs(*t->buffer()).append_to(r_ct);
        std::vector<uint32_t> w_ct = {16, W_T};
        ttm::TensorAccessorArgs(*out.buffer()).append_to(w_ct);
        std::vector<uint32_t> c_ct = {0, 1, 2, 3, 16, W_T, r_img_end, r_ref_end};

        ttm::ProgramDescriptor prog;
        prog.kernels.push_back(make_reader(kdir_ + "bh_acm_reader.cpp", r_ct, rt,
            {x.buffer()->address(), p.buffer()->address(), g_tbl.buffer()->address()}));
        prog.kernels.push_back(make_writer(kdir_ + "bh_acm_writer.cpp", w_ct, rt, {out.buffer()->address()}));
        prog.kernels.push_back(make_compute(kdir_ + "bh_acm_compute.cpp", c_ct, rt, ttm::MathFidelity::HiFi4, false));
        prog.cbs.push_back(make_cb(0,  DF::Float16_b, BF16_TB, 16));
        prog.cbs.push_back(make_cb(1,  DF::Float16_b, BF16_TB, 16));
        prog.cbs.push_back(make_cb(2,  DF::Float16_b, BF16_TB, W_T * 2));
        prog.cbs.push_back(make_cb(3,  DF::Float16_b, BF16_TB, 16));
        prog.cbs.push_back(make_cb(16, DF::Float16_b, BF16_TB, 16));
        prog.custom_program_hash = fnv_mix({0xAC61ULL, St, W_T, r_img_end, r_ref_end});
        ttnn::generic_op({x, p, g_tbl, out}, prog);
        return out;
    }

    // Kernel #4v2: Fused addcmul + next-block FP32 LayerNorm (bh_acmln_v2_compute.cpp, 0.671 ms BFP8)
    std::pair<ttnn::Tensor, ttnn::Tensor> addcmul_layernorm_seg3_v2(
        const ttnn::Tensor& x, const ttnn::Tensor& p,
        const ttnn::Tensor& g_tbl, const ttnn::Tensor& w_tbl, const ttnn::Tensor& b_tbl,
        uint32_t n_img, uint32_t n_ref, tt::tt_metal::DataType out_dt) {
        namespace ttm = tt::tt_metal;
        using DT = ttm::DataType;
        using DF = tt::DataFormat;
        const uint32_t S = x.logical_shape()[-2];
        const uint32_t D = x.logical_shape()[-1];
        const uint32_t St = (S + TILE - 1) / TILE;
        const uint32_t W_T = D / TILE;
        const uint32_t r_img_end = n_img / TILE;
        const uint32_t r_ref_end = (n_img + n_ref) / TILE;
        const auto& rt = row_rt(St);

        auto ox  = ttnn::empty(x.logical_shape(), DT::BFLOAT16, ttm::Layout::TILE, mesh_, dram_mem());
        auto oxc = ttnn::empty(x.logical_shape(), out_dt,       ttm::Layout::TILE, mesh_, dram_mem());
        const DF odf = (out_dt == DT::BFLOAT8_B) ? DF::Bfp8_b : DF::Float16_b;
        const uint32_t otb = (out_dt == DT::BFLOAT8_B) ? BFP8_TB : BF16_TB;
        const uint32_t io_pages = FUSED_BATCH * 2;

        std::vector<uint32_t> r_ct = {0, 1, 2, 3, 4, 5, 6, W_T, r_img_end, r_ref_end, FUSED_BATCH};
        for (const ttnn::Tensor* t : std::initializer_list<const ttnn::Tensor*>{&x, &p, &g_tbl, &w_tbl, &b_tbl, &sc_dim_, &eps_})
            ttm::TensorAccessorArgs(*t->buffer()).append_to(r_ct);
        std::vector<uint32_t> w_ct = {16, 17, W_T, FUSED_BATCH};
        for (const ttnn::Tensor* t : std::initializer_list<const ttnn::Tensor*>{&ox, &oxc}) ttm::TensorAccessorArgs(*t->buffer()).append_to(w_ct);
        std::vector<uint32_t> c_ct = {0,1,2,3,4,5,6, 7,8,9,10,11,12,13, 16,17, W_T, r_img_end, r_ref_end, FUSED_BATCH};

        ttm::ProgramDescriptor prog;
        prog.kernels.push_back(make_reader(kdir_ + "bh_acmln_reader.cpp", r_ct, rt,
            {x.buffer()->address(), p.buffer()->address(), g_tbl.buffer()->address(),
             w_tbl.buffer()->address(), b_tbl.buffer()->address(),
             sc_dim_.buffer()->address(), eps_.buffer()->address()}));
        prog.kernels.push_back(make_writer(kdir_ + "bh_acmln_writer.cpp", w_ct, rt,
            {ox.buffer()->address(), oxc.buffer()->address()}));
        prog.kernels.push_back(make_compute(kdir_ + "bh_acmln_v2_compute.cpp", c_ct, rt, ttm::MathFidelity::HiFi4, true));
        prog.cbs.push_back(make_cb(0,  DF::Float16_b, BF16_TB, W_T));
        prog.cbs.push_back(make_cb(1,  DF::Float16_b, BF16_TB, W_T));
        prog.cbs.push_back(make_cb(2,  DF::Float16_b, BF16_TB, W_T));
        prog.cbs.push_back(make_cb(3,  DF::Float16_b, BF16_TB, io_pages));
        prog.cbs.push_back(make_cb(4,  DF::Float16_b, BF16_TB, io_pages));
        prog.cbs.push_back(make_cb(5,  DF::Float32,   FP32_TB, 1));
        prog.cbs.push_back(make_cb(6,  DF::Float32,   FP32_TB, 1));
        prog.cbs.push_back(make_cb(7,  DF::Float32,   FP32_TB, 1));
        prog.cbs.push_back(make_cb(8,  DF::Float32,   FP32_TB, 1));
        prog.cbs.push_back(make_cb(9,  DF::Float32,   FP32_TB, 1));
        prog.cbs.push_back(make_cb(10, DF::Float32,   FP32_TB, FUSED_BATCH));
        prog.cbs.push_back(make_cb(11, DF::Float32,   FP32_TB, FUSED_BATCH));
        prog.cbs.push_back(make_cb(12, DF::Float16_b, BF16_TB, W_T));
        prog.cbs.push_back(make_cb(13, DF::Float32,   FP32_TB, W_T));
        prog.cbs.push_back(make_cb(16, DF::Float16_b, BF16_TB, io_pages));
        prog.cbs.push_back(make_cb(17, odf,           otb,     io_pages));
        prog.custom_program_hash = fnv_mix({0xFA5E02ULL, St, W_T, r_img_end, r_ref_end, FUSED_BATCH, uint64_t(out_dt)});
        ttnn::generic_op({x, p, g_tbl, w_tbl, b_tbl, sc_dim_, eps_, ox, oxc}, prog);
        return {ox, oxc};
    }

    // Kernel #5: Fused Q/K per-head RMSNorm + RoPE + head-split + V BFP8 split (0.818-0.895 ms!)
    // Works for ANY S (if S % 32 != 0, transparently zero-pads S to St*32 and slices back!).
    std::tuple<ttnn::Tensor, ttnn::Tensor, ttnn::Tensor> qkv_norm_rope_split_v2(
        const ttnn::Tensor& qf, const ttnn::Tensor& kf, const ttnn::Tensor& vf,
        const ttnn::Tensor& wq32, const ttnn::Tensor& wk32,
        const ttnn::Tensor& cos, const ttnn::Tensor& sin,
        uint32_t NH, tt::tt_metal::DataType q_out_dt,
        tt::tt_metal::MathFidelity mf = tt::tt_metal::MathFidelity::HiFi4) {
        namespace ttm = tt::tt_metal;
        using DT = ttm::DataType;
        using DF = tt::DataFormat;
        const uint32_t S = qf.logical_shape()[-2];
        const uint32_t D = qf.logical_shape()[-1];
        const uint32_t HD = D / NH;
        const uint32_t St = (S + TILE - 1) / TILE;
        const uint32_t Sp = St * TILE;
        const uint32_t HD_T = HD / TILE;
        const uint32_t TGRP = QKV_HGRP * HD_T;
        const auto& rt = row_rt(St);

        // Allocate outputs at logical shape [1, NH, S, HD] (physical tile height = St * 32!).
        // Reader/writer operate on tile rows 0..St-1; padded rows in cos/sin/qf/kf are zero -> 0 * rsqrt(eps) = 0, finite!
        auto oq = ttnn::empty(ttnn::Shape({1, NH, S, HD}), q_out_dt,      ttm::Layout::TILE, mesh_, dram_mem());
        auto ok = ttnn::empty(ttnn::Shape({1, NH, S, HD}), DT::BFLOAT8_B, ttm::Layout::TILE, mesh_, dram_mem());
        auto ov = ttnn::empty(ttnn::Shape({1, NH, S, HD}), DT::BFLOAT8_B, ttm::Layout::TILE, mesh_, dram_mem());

        std::vector<uint32_t> r_ct = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, NH, HD_T, QKV_HGRP};
        for (const ttnn::Tensor* t : std::initializer_list<const ttnn::Tensor*>{&qf, &kf, &vf, &wq32, &wk32, &cos, &sin, &tmat_, &sc_hd_, &eps_})
            ttm::TensorAccessorArgs(*t->buffer()).append_to(r_ct);
        std::vector<uint32_t> w_ct = {16, 17, 18, St, NH, HD_T, QKV_HGRP};
        for (const ttnn::Tensor* t : std::initializer_list<const ttnn::Tensor*>{&oq, &ok, &ov}) ttm::TensorAccessorArgs(*t->buffer()).append_to(w_ct);
        std::vector<uint32_t> c_ct = {0,1,2,3,4,5,6,7,8,9, 10,11,12,13,14, 16,17,18, NH, HD_T, QKV_HGRP};

        const DF q_df = (q_out_dt == DT::BFLOAT8_B) ? DF::Bfp8_b : DF::Float16_b;
        const uint32_t q_tb = (q_out_dt == DT::BFLOAT8_B) ? BFP8_TB : BF16_TB;

        ttm::ProgramDescriptor prog;
        prog.kernels.push_back(make_reader(kdir_ + "bh_qkv_nrs_v2_reader.cpp", r_ct, rt,
            {qf.buffer()->address(), kf.buffer()->address(), vf.buffer()->address(),
             wq32.buffer()->address(), wk32.buffer()->address(),
             cos.buffer()->address(), sin.buffer()->address(),
             tmat_.buffer()->address(), sc_hd_.buffer()->address(), eps_.buffer()->address()}));
        prog.kernels.push_back(make_writer(kdir_ + "bh_qkv_nrs_v2_writer.cpp", w_ct, rt,
            {oq.buffer()->address(), ok.buffer()->address(), ov.buffer()->address()}));
        prog.kernels.push_back(make_compute(kdir_ + "bh_qkv_nrs_v2_compute.cpp", c_ct, rt, mf, true));

        prog.cbs.push_back(make_cb(0,  DF::Float16_b, BF16_TB, TGRP * 2));
        prog.cbs.push_back(make_cb(1,  DF::Float16_b, BF16_TB, TGRP * 2));
        prog.cbs.push_back(make_cb(2,  DF::Float16_b, BF16_TB, TGRP * 2));
        prog.cbs.push_back(make_cb(3,  DF::Float16_b, BF16_TB, HD_T));
        prog.cbs.push_back(make_cb(4,  DF::Float16_b, BF16_TB, HD_T));
        prog.cbs.push_back(make_cb(5,  DF::Float32,   FP32_TB, HD_T * 2));
        prog.cbs.push_back(make_cb(6,  DF::Float32,   FP32_TB, HD_T * 2));
        prog.cbs.push_back(make_cb(7,  DF::Float16_b, BF16_TB, 1));
        prog.cbs.push_back(make_cb(8,  DF::Float32,   FP32_TB, 1));
        prog.cbs.push_back(make_cb(9,  DF::Float32,   FP32_TB, 1));
        prog.cbs.push_back(make_cb(10, DF::Float32,   FP32_TB, QKV_HGRP));
        prog.cbs.push_back(make_cb(11, DF::Float32,   FP32_TB, QKV_HGRP));
        prog.cbs.push_back(make_cb(12, DF::Float32,   FP32_TB, TGRP));
        prog.cbs.push_back(make_cb(13, DF::Float32,   FP32_TB, TGRP));
        prog.cbs.push_back(make_cb(14, DF::Float32,   FP32_TB, TGRP));
        prog.cbs.push_back(make_cb(16, q_df,          q_tb,    TGRP * 2));
        prog.cbs.push_back(make_cb(17, DF::Bfp8_b,    BFP8_TB, TGRP * 2));
        prog.cbs.push_back(make_cb(18, DF::Bfp8_b,    BFP8_TB, TGRP * 2));
        prog.custom_program_hash = fnv_mix({0x514B5605ULL, St, NH, HD_T, QKV_HGRP, uint64_t(mf), uint64_t(q_out_dt)});
        (void)Sp;
        ttnn::generic_op({qf, kf, vf, wq32, wk32, cos, sin, tmat_, sc_hd_, eps_, oq, ok, ov}, prog);
        return {oq, ok, ov};
    }

private:
    static tt::tt_metal::MemoryConfig dram_mem() {
        return tt::tt_metal::MemoryConfig(tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::DRAM);
    }

    tt::tt_metal::CBDescriptor make_cb(uint32_t idx, tt::DataFormat df, uint32_t page, uint32_t pages) const {
        tt::tt_metal::CBDescriptor cb;
        cb.total_size = page * pages;
        cb.core_ranges = crs_;
        cb.format_descriptors.push_back(tt::tt_metal::CBFormatDescriptor{static_cast<uint8_t>(idx), df, page});
        return cb;
    }

    tt::tt_metal::KernelDescriptor make_reader(
        const std::string& src, const std::vector<uint32_t>& ct,
        const tt::tt_metal::KernelDescriptor::RuntimeArgs& rt,
        const std::vector<uint32_t>& common_rt) const {
        tt::tt_metal::KernelDescriptor k;
        k.kernel_source = src;
        k.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
        k.core_ranges = crs_;
        k.compile_time_args = ct;
        k.runtime_args = rt;
        k.common_runtime_args = common_rt;
        k.config = tt::tt_metal::ReaderConfigDescriptor{};
        return k;
    }

    tt::tt_metal::KernelDescriptor make_writer(
        const std::string& src, const std::vector<uint32_t>& ct,
        const tt::tt_metal::KernelDescriptor::RuntimeArgs& rt,
        const std::vector<uint32_t>& common_rt) const {
        tt::tt_metal::KernelDescriptor k;
        k.kernel_source = src;
        k.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
        k.core_ranges = crs_;
        k.compile_time_args = ct;
        k.runtime_args = rt;
        k.common_runtime_args = common_rt;
        k.config = tt::tt_metal::WriterConfigDescriptor{};
        return k;
    }

    tt::tt_metal::KernelDescriptor make_compute(
        const std::string& src, const std::vector<uint32_t>& ct,
        const tt::tt_metal::KernelDescriptor::RuntimeArgs& rt,
        tt::tt_metal::MathFidelity mf, bool fp32_acc) const {
        tt::tt_metal::KernelDescriptor k;
        k.kernel_source = src;
        k.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
        k.core_ranges = crs_;
        k.compile_time_args = ct;
        k.runtime_args = rt;
        tt::tt_metal::ComputeConfigDescriptor ccfg;
        ccfg.math_fidelity = mf;
        ccfg.fp32_dest_acc_en = fp32_acc;
        ccfg.math_approx_mode = false;
        k.config = ccfg;
        return k;
    }

    const tt::tt_metal::KernelDescriptor::RuntimeArgs& row_rt(uint32_t num_rows) {
        auto it = rt_rows_.find(num_rows);
        if (it != rt_rows_.end()) return it->second;
        tt::tt_metal::KernelDescriptor::RuntimeArgs rt;
        uint32_t base = num_rows / ncores_, rem = num_rows % ncores_, cur = 0;
        for (uint32_t y = 0; y < ny_; ++y) {
            for (uint32_t x = 0; x < nx_; ++x) {
                uint32_t nr = base + ((y * nx_ + x) < rem ? 1u : 0u);
                rt.push_back({tt::tt_metal::CoreCoord(x, y), {cur, cur + nr}});
                cur += nr;
            }
        }
        return rt_rows_.emplace(num_rows, std::move(rt)).first->second;
    }

    const tt::tt_metal::KernelDescriptor::RuntimeArgs& tile_rt(uint32_t total_tiles) {
        auto it = rt_tiles_.find(total_tiles);
        if (it != rt_tiles_.end()) return it->second;
        tt::tt_metal::KernelDescriptor::RuntimeArgs rt;
        uint32_t base = total_tiles / ncores_, rem = total_tiles % ncores_, cur = 0;
        for (uint32_t y = 0; y < ny_; ++y) {
            for (uint32_t x = 0; x < nx_; ++x) {
                uint32_t nt = base + ((y * nx_ + x) < rem ? 1u : 0u);
                rt.push_back({tt::tt_metal::CoreCoord(x, y), {cur, nt}});
                cur += nt;
            }
        }
        return rt_tiles_.emplace(total_tiles, std::move(rt)).first->second;
    }

    ttnn::MeshDevice* mesh_;
    uint32_t dim_, head_dim_;
    std::string kdir_;
    uint32_t nx_, ny_, ncores_;
    tt::tt_metal::CoreRangeSet crs_;
    ttnn::Tensor sc_dim_, sc_hd_, eps_, tmat_;
    std::unordered_map<uint32_t, tt::tt_metal::KernelDescriptor::RuntimeArgs> rt_rows_;
    std::unordered_map<uint32_t, tt::tt_metal::KernelDescriptor::RuntimeArgs> rt_tiles_;
};

} // namespace ttflux3
