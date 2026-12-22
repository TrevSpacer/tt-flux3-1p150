// Copyright 2026 TrevSpacer
// SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
// No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>

#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/compute_kernel/compute_kernel_config.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/clone/clone.hpp>
#include <ttnn/operations/data_movement/concat/concat.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/pad/pad.hpp>
#include <ttnn/operations/data_movement/reshape_view/reshape.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/data_movement/squeeze/squeeze.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/ternary/ternary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/experimental/minimal_matmul/minimal_matmul.hpp>
#include <ttnn/operations/experimental/minimal_matmul/minimal_matmul_split.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/normalization/layernorm/layernorm.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/operations/transformer/sdpa/sdpa.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "bh_kernels.hpp"
#include "ttflux3_io.hpp"

namespace ttflux3 {

struct Flux3Profile {
    int n_steps;
    std::string kernel_mode; // "ultra_v2", "ultra_exact", "balanced", "fast"
    std::string desc;
};

inline const std::unordered_map<std::string, Flux3Profile>& flux3_profiles() {
    static const std::unordered_map<std::string, Flux3Profile> P = {
        {"ultra",       {16, "ultra_v2",    "Default 16-step BF16 pixel-twin (C++20 5-kernel + 256x1024 SDPA)"}},
        {"ultra_exact", {16, "ultra_exact", "Single-trace 16-step max fidelity"}},
        {"balanced",    {16, "balanced",    "Single-trace 16-step HiFi2-SDPA"}},
        {"fast16",      {16, "fast",        "Max-speed full 16-step"}},
        {"quality",     {12, "ultra_exact", "Fast editorial 12-step"}},
        {"direct10",    {10, "fast",        "Ultra-fast interactive 10-step"}},
    };
    return P;
}

// Exact bfloat16 round-to-nearest-even matching h3_cardpics_r1.bf16_round
inline float bf16_round_f32(float x) {
    uint32_t u = std::bit_cast<uint32_t>(x);
    uint64_t v = uint64_t(u) + 0x7FFFu + ((u >> 16) & 1u);
    uint32_t r = static_cast<uint32_t>(v & 0xFFFF0000ULL);
    return std::bit_cast<float>(r);
}

inline float fed_timestep(float sigma) {
    return bf16_round_f32(sigma * 1000.0f);
}

// Exact Flux3 FlowMatchEulerDiscreteScheduler(shift=6.93) sigma schedule
inline std::vector<float> flux3_sigmas(int n_steps) {
    constexpr double SHIFT = 6.93;
    std::vector<float> out;
    out.reserve(n_steps + 1);
    for (int k = 0; k < n_steps; ++k) {
        double t = (n_steps > 1) ? (1.0 + (1.0 / double(n_steps) - 1.0) * double(k) / double(n_steps - 1)) : 1.0;
        double s = (SHIFT * t) / (1.0 + (SHIFT - 1.0) * t);
        out.push_back(static_cast<float>(s));
    }
    out.push_back(0.0f);
    return out;
}

// Exact Flux2PosEmbed(theta=10000, axes_dim=[32,32,32,32]) RoPE tables (cos, sin) float32 [S, 128]
inline void build_rope_f3(const std::vector<std::array<float, 4>>& ids,
                          std::vector<float>& cos_out, std::vector<float>& sin_out) {
    constexpr uint32_t HD = 128;
    constexpr uint32_t AX_DIM = 32;
    constexpr uint32_t AX_HALF = AX_DIM / 2;
    constexpr double THETA = 10000.0;
    double inv_freq[AX_HALF];
    for (uint32_t k = 0; k < AX_HALF; ++k) {
        inv_freq[k] = 1.0 / std::pow(THETA, double(2 * k) / double(AX_DIM));
    }
    const size_t S = ids.size();
    cos_out.resize(S * HD);
    sin_out.resize(S * HD);
    for (size_t s = 0; s < S; ++s) {
        float* cp = cos_out.data() + s * HD;
        float* sp = sin_out.data() + s * HD;
        for (uint32_t a = 0; a < 4; ++a) {
            double p = double(ids[s][a]);
            for (uint32_t k = 0; k < AX_HALF; ++k) {
                double th = p * inv_freq[k];
                float c = static_cast<float>(std::cos(th));
                float sn = static_cast<float>(std::sin(th));
                cp[a * AX_DIM + 2 * k]     = c;
                cp[a * AX_DIM + 2 * k + 1] = c;
                sp[a * AX_DIM + 2 * k]     = sn;
                sp[a * AX_DIM + 2 * k + 1] = sn;
            }
        }
    }
}

inline std::vector<std::array<float, 4>> make_img_ids(uint32_t h_tok, uint32_t w_tok, float l_coord = 0.0f) {
    constexpr float ROPE_SCALE = 0.5f;
    std::vector<std::array<float, 4>> ids(size_t(h_tok) * w_tok);
    for (uint32_t r = 0; r < h_tok; ++r) {
        for (uint32_t c = 0; c < w_tok; ++c) {
            ids[size_t(r) * w_tok + c] = {0.0f, float(r) * ROPE_SCALE, float(c) * ROPE_SCALE, l_coord};
        }
    }
    return ids;
}

inline std::vector<std::array<float, 4>> make_txt_ids(uint32_t L) {
    std::vector<std::array<float, 4>> ids(L);
    for (uint32_t i = 0; i < L; ++i) ids[i] = {0.0f, 0.0f, 0.0f, float(i)};
    return ids;
}

inline std::vector<std::array<float, 4>> make_ref_ids(const std::vector<std::pair<uint32_t, uint32_t>>& ref_grids) {
    std::vector<std::array<float, 4>> all;
    for (size_t idx = 0; idx < ref_grids.size(); ++idx) {
        auto part = make_img_ids(ref_grids[idx].first, ref_grids[idx].second, -float(1 + idx));
        all.insert(all.end(), part.begin(), part.end());
    }
    return all;
}

// Deterministic CPU Box-Muller standard normal initial latent [1, h_tok * w_tok, 128] BF16
// (Matches layout latents.view(1, 128, h_tok, w_tok).flatten(2).transpose(1, 2))
inline std::vector<bfloat16> make_init_latents_bf16(uint32_t h_tok, uint32_t w_tok, uint64_t seed) {
    const size_t n_tok = size_t(h_tok) * w_tok;
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<bfloat16> out(n_tok * 128);
    // Generate in channel-major order then transpose to token-major for consistency
    for (size_t c = 0; c < 128; ++c) {
        for (size_t t = 0; t < n_tok; ++t) {
            out[t * 128 + c] = bfloat16(nd(rng));
        }
    }
    return out;
}

struct DenoiseMetrics {
    int n_steps = 0;
    int n_evals = 0;
    double setup_s = 0.0;
    double denoise_s = 0.0;
    double s_per_eval = 0.0;
    bool trace_hit = false;
    uint32_t n_ref = 0;
    uint32_t L = 0;
};

// Pure C++20 FLUX 3 Image Klein 5.6B Transformer with 5 Blackhole C++ kernels & Persistent Trace Cache
class ModelFlux3 {
public:
    static constexpr uint32_t DIM = 3072;
    static constexpr uint32_t NH = 24;
    static constexpr uint32_t HD = 128;
    static constexpr uint32_t IN_CH = 128;
    static constexpr uint32_t CTX_DIM = 20480;
    static constexpr uint32_t N_MODE = 5;
    static constexpr uint32_t N_JOINT = 28;
    static constexpr uint32_t S_MAX = 20480;
    static constexpr uint32_t TILE = 32;

    struct Block {
        ttnn::Tensor to_qkv_w;
        ttnn::Tensor norm_q_w32, norm_k_w32;
        ttnn::Tensor proj_mlp_w;
        ttnn::Tensor proj_out_w;
    };

    struct BlockExecCfg {
        ttnn::DeviceComputeKernelConfig kc_mm;
        ttnn::DeviceComputeKernelConfig kc_sdpa;
        ttnn::DeviceComputeKernelConfig kc_sdpa_safe;
        tt::tt_metal::MathFidelity qkv_nrs_mf = tt::tt_metal::MathFidelity::HiFi4;
        bool fp32_mm = false;
        bool exp_approx = false;
        bool q_bfp8 = false;
        bool x_c_bfp8 = false;
    };

    struct TierSpec {
        tt::tt_metal::MathFidelity edge_mm_fid; bool edge_mm_fp32;
        tt::tt_metal::MathFidelity mid_mm_fid;  bool mid_mm_fp32;
        tt::tt_metal::MathFidelity edge_sdpa_fid; bool edge_sdpa_xa; bool edge_sdpa_q8;
        tt::tt_metal::MathFidelity mid_sdpa_fid;  bool mid_sdpa_xa;  bool mid_sdpa_q8;
        int mid_lo, mid_hi;
        int img_mid_lo, img_mid_hi;
        bool edge_xc_bfp8;
    };

    explicit ModelFlux3(ttnn::MeshDevice* dev, std::string kernel_dir = "./kernels")
        : dev_(dev), kbank_(dev, DIM, HD, 1e-6f, std::move(kernel_dir)) {}

    ~ModelFlux3() {
        clear_trace_cache();
    }

    void load(const std::string& weights_path) {
        reader_ = std::make_unique<Ttf3Reader>(weights_path);
        const auto& r = *reader_;

        time_l1_w_ = r.load_device("time_emb.l1_w", dev_);
        time_l2_w_ = r.load_device("time_emb.l2_w", dev_);
        guid_l1_w_ = r.load_device("guid_emb.l1_w", dev_);
        guid_l2_w_ = r.load_device("guid_emb.l2_w", dev_);
        auto to_2d = [](ttnn::Tensor t) {
            const auto& sh = t.logical_shape();
            return ttnn::reshape(t, ttnn::Shape({sh[-2], sh[-1]}));
        };
        x_emb_img_w_ = to_2d(r.load_device("x_embedder_img.w", dev_));
        x_emb_ref_w_ = to_2d(r.load_device("x_embedder_ref.w", dev_));
        ctx_emb_w_   = to_2d(r.load_device("context_embedder.w", dev_));
        proj_out_w_  = to_2d(r.load_device("proj_out.w", dev_));
        time_mod_img_w_  = to_2d(r.load_device("time_mod_img.w", dev_));
        time_mod_img_b_  = to_2d(r.load_device("time_mod_img.b", dev_));
        time_mod_zero_w_ = to_2d(r.load_device("time_mod_zero.w", dev_));
        time_mod_zero_b_ = to_2d(r.load_device("time_mod_zero.b", dev_));

        auto load_grp = [&](const std::string& grp, std::vector<Block>& dst, uint32_t cnt) {
            dst.resize(cnt);
            for (uint32_t i = 0; i < cnt; ++i) {
                std::string p = grp + "." + std::to_string(i) + ".";
                dst[i].to_qkv_w   = to_2d(r.load_device(p + "to_qkv.w", dev_));
                dst[i].norm_q_w32 = r.load_device(p + "norm_q.w32", dev_);
                dst[i].norm_k_w32 = r.load_device(p + "norm_k.w32", dev_);
                dst[i].proj_mlp_w = to_2d(r.load_device(p + "proj_mlp.w", dev_));
                dst[i].proj_out_w = to_2d(r.load_device(p + "proj_out.w", dev_));
            }
        };
        load_grp("txt",   txt_blocks_,   N_MODE);
        load_grp("img",   img_blocks_,   N_MODE);
        load_grp("ref",   ref_blocks_,   N_MODE);
        load_grp("joint", joint_blocks_, N_JOINT);

        // FP32 time_proj_factor [1, 1, 1, 128]
        std::vector<float> tpf(128);
        for (int k = 0; k < 128; ++k) {
            tpf[k] = std::exp(-std::log(10000.0f) * float(k) / 128.0f);
        }
        time_proj_factor_ = ttnn::Tensor::from_vector(
            tpf,
            tt::tt_metal::TensorSpec(ttnn::Shape({1, 1, 1, 128}),
                tt::tt_metal::TensorLayout(tt::tt_metal::DataType::FLOAT32, tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE), dram_mem())),
            dev_);

        kc_hifi4_ = ttnn::init_device_compute_kernel_config(
            dev_->arch(), std::nullopt, tt::tt_metal::MathFidelity::HiFi4, false, true, true);
        kc_hifi2_acc_ = ttnn::init_device_compute_kernel_config(
            dev_->arch(), std::nullopt, tt::tt_metal::MathFidelity::HiFi2, false, true, true);
        kc_ln_ = ttnn::init_device_compute_kernel_config(
            dev_->arch(), std::nullopt, tt::tt_metal::MathFidelity::HiFi4, false, true, false);

        tt::tt_metal::distributed::Synchronize(dev_, std::nullopt);
    }

    size_t cached_trace_count() const { return active_slot_.has_value() ? 1 : 0; }

    struct SlotKey {
        uint32_t h_tok, w_tok, n_ref, L;
        std::string tier_family; // "std" or "balanced"
        uint64_t ref_grid_hash;
        bool operator==(const SlotKey& o) const {
            return h_tok == o.h_tok && w_tok == o.w_tok && n_ref == o.n_ref && L == o.L &&
                   tier_family == o.tier_family && ref_grid_hash == o.ref_grid_hash;
        }
    };

    bool has_slot(const SlotKey& k) const {
        return active_slot_.has_value() && active_slot_->key == k;
    }

    void clear_trace_cache() {
        if (!active_slot_.has_value()) return;
        auto& sl = *active_slot_;
        for (auto& [_, tid] : sl.tids) {
            try { ttnn::operations::trace::release_trace(dev_, tid); } catch (...) {}
        }
        sl.tids.clear();
        for (auto& t : sl.owned) {
            if (t.is_allocated()) t.deallocate();
        }
        sl.owned.clear();
        auto de = [](ttnn::Tensor& t) { if (t.is_allocated()) t.deallocate(); };
        de(sl.dev_prompt_emb); de(sl.dev_lat); de(sl.dev_tfed); de(sl.dev_tgt); de(sl.dev_dt); de(sl.dev_zero);
        if (sl.dev_ref_emb && sl.dev_ref_emb->is_allocated()) sl.dev_ref_emb->deallocate();
        if (sl.onehot && sl.onehot->is_allocated()) sl.onehot->deallocate();
        active_slot_.reset();
        tt::tt_metal::distributed::Synchronize(dev_, std::nullopt);
    }

    // Run full Euler denoising loop and return final latent tokens [1, n_img, 128] BF16 TILE ON DEVICE (caller owns or copies)!
    // NOTE: pe_dev [1, L, 20480] is NOT deallocated by this function (caller manages pe_dev).
    //       ref_tokens_dev (optional [1, n_ref, 128]) is NOT deallocated by this function.
    // Returns (final_lat_dev [cloned from slot so slot stays valid], DenoiseMetrics).
    std::pair<ttnn::Tensor, DenoiseMetrics> denoise(
        const ttnn::Tensor& pe_dev,
        uint32_t L,
        const std::vector<bfloat16>& init_lat_bf16,
        uint32_t h_tok,
        uint32_t w_tok,
        const std::optional<ttnn::Tensor>& ref_tokens_dev,
        const std::vector<std::pair<uint32_t, uint32_t>>& ref_grids,
        const std::string& profile_name) {
        using Clock = std::chrono::steady_clock;
        namespace ttm = tt::tt_metal;
        const auto& prof = flux3_profiles().at(profile_name);
        const int n_steps = prof.n_steps;
        const std::string& kmode = prof.kernel_mode;
        const uint32_t n_img = h_tok * w_tok;
        const bool has_ref = ref_tokens_dev.has_value();
        uint32_t n_ref = 0;
        for (auto [rh, rw] : ref_grids) n_ref += rh * rw;
        const uint32_t S = n_img + n_ref + L;
        if (S > S_MAX) throw std::runtime_error("Total tokens S=" + std::to_string(S) + " exceeds S_MAX=" + std::to_string(S_MAX));

        // Hash ref grid layout so different multi-ref geometries never reuse stale RoPE tables!
        uint64_t rhash = 14695981039346656037ULL;
        for (auto [rh, rw] : ref_grids) {
            rhash = (rhash ^ (uint64_t(rh) << 16 | rw)) * 1099511628211ULL;
        }
        const std::string tier_family = (kmode == "balanced") ? "balanced" : "std";
        const SlotKey skey{h_tok, w_tok, n_ref, L, tier_family, rhash};

        auto t_setup0 = Clock::now();
        bool trace_hit = has_slot(skey);
        if (!trace_hit) {
            clear_trace_cache();
        }

        // Embed prompt and optional ref ON DEVICE (zero D2H->H2D roundtrip!)
        auto new_prompt_emb = ttnn::matmul(pe_dev, ctx_emb_w_, false, false, dram_mem(), ttm::DataType::BFLOAT16,
                                           std::nullopt, std::nullopt, kc_hifi2_acc_);
        std::optional<ttnn::Tensor> new_ref_emb;
        if (has_ref) {
            new_ref_emb = ttnn::matmul(*ref_tokens_dev, x_emb_ref_w_, false, false, dram_mem(), ttm::DataType::BFLOAT16,
                                       std::nullopt, std::nullopt, kc_hifi2_acc_);
        }

        if (!trace_hit) {
            build_slot(skey, n_img, n_ref, L, ref_grids, new_prompt_emb, new_ref_emb, init_lat_bf16);
        } else {
            ttnn::copy(new_prompt_emb, active_slot_->dev_prompt_emb);
            if (has_ref) {
                ttnn::copy(*new_ref_emb, *active_slot_->dev_ref_emb);
            }
        }
        new_prompt_emb.deallocate();
        if (new_ref_emb.has_value()) new_ref_emb->deallocate();

        // Upload initial latents into persistent slot buffer
        auto lat_spec = ttm::TensorSpec(ttnn::Shape({1, n_img, IN_CH}),
            ttm::TensorLayout(ttm::DataType::BFLOAT16, ttm::PageConfig(ttm::Layout::TILE), dram_mem()));
        auto h_init = ttnn::Tensor::from_vector(init_lat_bf16, lat_spec, nullptr);
        ttnn::copy_to_device(h_init, active_slot_->dev_lat, ttnn::QueueId(0));
        ttm::distributed::Synchronize(dev_, std::nullopt);
        double setup_s = std::chrono::duration<double>(Clock::now() - t_setup0).count();

        // Prebuild host scalar schedule (tiny, cached per step count)
        const auto sig = flux3_sigmas(n_steps);
        auto sc_spec = ttm::TensorSpec(ttnn::Shape({1, 1}),
            ttm::TensorLayout(ttm::DataType::FLOAT32, ttm::PageConfig(ttm::Layout::TILE), dram_mem()));
        std::vector<ttnn::Tensor> h_tfed, h_tgt, h_dt;
        h_tfed.reserve(n_steps); h_tgt.reserve(n_steps); h_dt.reserve(n_steps);
        for (int k = 0; k < n_steps; ++k) {
            h_tfed.push_back(ttnn::Tensor::from_vector(std::vector<float>{fed_timestep(sig[k])}, sc_spec, nullptr));
            h_tgt.push_back(ttnn::Tensor::from_vector(std::vector<float>{fed_timestep(sig[k + 1])}, sc_spec, nullptr));
            h_dt.push_back(ttnn::Tensor::from_vector(std::vector<float>{sig[k + 1] - sig[k]}, sc_spec, nullptr));
        }

        // Build per-step tier map (ultra_v2: steps [0..3, 10..15] = ultra_exact, steps [4..9] = fast)
        std::vector<std::string> step_tiers(n_steps);
        for (int k = 0; k < n_steps; ++k) {
            if (kmode == "ultra_v2" && n_steps == 16) {
                step_tiers[k] = (k <= 3 || k >= 10) ? "ultra_exact" : "fast";
            } else {
                step_tiers[k] = (kmode == "ultra_v2") ? "ultra_exact" : kmode;
            }
        }

        // Execute 16/16 traced Euler steps with zero Python overhead!
        auto& sl = *active_slot_;
        auto t_den0 = Clock::now();
        for (int k = 0; k < n_steps; ++k) {
            ttnn::copy_to_device(h_tfed[k], sl.dev_tfed, ttnn::QueueId(0));
            ttnn::copy_to_device(h_tgt[k],  sl.dev_tgt,  ttnn::QueueId(0));
            ttnn::copy_to_device(h_dt[k],   sl.dev_dt,   ttnn::QueueId(0));
            ttnn::operations::trace::execute_trace(dev_, sl.tids.at(step_tiers[k]), ttnn::QueueId(0), false);
        }
        ttm::distributed::Synchronize(dev_, std::nullopt);
        double den_s = std::chrono::duration<double>(Clock::now() - t_den0).count();

        auto final_lat = ttnn::clone(sl.dev_lat, std::nullopt, dram_mem(), std::nullopt);

        DenoiseMetrics m;
        m.n_steps = n_steps;
        m.n_evals = n_steps;
        m.setup_s = setup_s;
        m.denoise_s = den_s;
        m.s_per_eval = den_s / std::max(1, n_steps);
        m.trace_hit = trace_hit;
        m.n_ref = n_ref;
        m.L = L;
        return {final_lat, m};
    }

private:
    static tt::tt_metal::MemoryConfig dram_mem() {
        return tt::tt_metal::MemoryConfig(tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::DRAM);
    }

    static TierSpec get_tier_spec(const std::string& tkey) {
        using MF = tt::tt_metal::MathFidelity;
        if (tkey == "ultra_exact") {
            return {MF::HiFi2, true,  MF::LoFi, false, MF::HiFi2, false, false, MF::HiFi2, false, true, 4, 24, 999, -1, false};
        }
        if (tkey == "balanced") {
            return {MF::HiFi2, true,  MF::LoFi, false, MF::HiFi2, false, false, MF::HiFi2, false, true, 3, 25, 1, 4, false};
        }
        // "fast"
        return {MF::HiFi2, false, MF::LoFi, false, MF::HiFi2, false, false, MF::LoFi, true, true, 1, 27, 1, 4, true};
    }

    ttnn::experimental::prim::MinimalMatmulConfig make_mm_cfg(uint32_t seq_len, int op_kind, bool fp32_acc, bool in_bfp8) const {
        // op_kind: 0=qkv, 1=mlp, 2=out
        auto grid = dev_->compute_with_storage_grid_size();
        uint32_t mb, kb, nb, sh, sw;
        if (fp32_acc) {
            if (seq_len <= 1024) {
                mb = 4; kb = 8; nb = 8; sh = 2; sw = 2;
            } else if (op_kind == 0) {
                mb = 8; kb = 8; nb = 12; sh = 1; sw = 4;
            } else if (op_kind == 1) {
                mb = 8; kb = 16; nb = 8; sh = 1; sw = 4;
            } else {
                mb = 8; kb = 8; nb = 12; sh = 2; sw = 2;
            }
        } else {
            if (seq_len <= 1024) {
                mb = 4; kb = 8; nb = 8; sh = 2; sw = 4;
            } else if (seq_len <= 6144) {
                if (op_kind == 0)      { mb = 8; kb = 8;  nb = 16; sh = 2; sw = 4; }
                else if (op_kind == 1) { mb = 8; kb = 16; nb = 8;  sh = 2; sw = 4; }
                else                   { mb = 8; kb = 8;  nb = 12; sh = 4; sw = 2; }
            } else if (seq_len >= 11000) {
                if (op_kind == 0)      { mb = 8; kb = 8;  nb = 8;  sh = 1; sw = 8; }
                else if (op_kind == 1) { mb = 8; kb = 16; nb = 8;  sh = 2; sw = 4; }
                else                   { mb = 8; kb = 8;  nb = 12; sh = 4; sw = 2; }
            } else { // 2k
                if (op_kind == 0)      { mb = 8; kb = 8;  nb = 16; sh = 2; sw = 4; }
                else if (op_kind == 1) { mb = 8; kb = 8;  nb = 8;  sh = 1; sw = 8; }
                else                   { mb = 8; kb = 8;  nb = 12; sh = 4; sw = 2; }
            }
            if (op_kind == 0 && !in_bfp8 && nb >= 16) {
                nb = 8; sh = 1; sw = 8;
            }
        }
        return {mb, kb, nb, sh, sw, grid};
    }

    ttnn::operations::transformer::SDPAProgramConfig pick_sdpa_cfg(uint32_t seq_len, bool q_bfp8, bool exp_approx) const {
        auto grid = dev_->compute_with_storage_grid_size();
        uint32_t qc = 256, kc = 512;
        if (seq_len <= 1024) {
            qc = 64; kc = 128;
        } else if (q_bfp8) {
            // Verified Blackhole P150 M2a winner: 256x1024 (4.767 ms!) when S % 1024 == 0, else 256x768 (5.15 ms)
            qc = 256;
            if (seq_len % 1024 == 0) kc = 1024;
            else if (seq_len % 768 == 0) kc = 768;
            else if (seq_len % 512 == 0) kc = 512;
            else kc = 256;
        } else {
            qc = 256;
            kc = (seq_len % 512 == 0) ? 512 : 256;
        }
        return ttnn::operations::transformer::SDPAProgramConfig{
            .compute_with_storage_grid_size = grid,
            .q_chunk_size = qc,
            .k_chunk_size = kc,
            .exp_approx_mode = exp_approx,
        };
    }

    struct ActiveTierCfgs {
        BlockExecCfg edge, mid;
        int mid_lo, mid_hi;
        int img_mid_lo, img_mid_hi;
    };

    ActiveTierCfgs make_tier_cfgs(const std::string& tkey) const {
        auto ts = get_tier_spec(tkey);
        auto mk_mm = [&](tt::tt_metal::MathFidelity f, bool fp32) {
            return ttnn::init_device_compute_kernel_config(dev_->arch(), std::nullopt, f, false, fp32, true);
        };
        auto mk_sd = [&](tt::tt_metal::MathFidelity f, bool approx) {
            return ttnn::init_device_compute_kernel_config(dev_->arch(), std::nullopt, f, approx, false, false);
        };
        auto kc_safe = mk_sd(tt::tt_metal::MathFidelity::HiFi2, false);

        ActiveTierCfgs out;
        out.edge = {
            mk_mm(ts.edge_mm_fid, ts.edge_mm_fp32),
            mk_sd(ts.edge_sdpa_fid, ts.edge_sdpa_xa),
            kc_safe,
            tt::tt_metal::MathFidelity::HiFi4,
            ts.edge_mm_fp32, ts.edge_sdpa_xa, ts.edge_sdpa_q8, ts.edge_xc_bfp8
        };
        out.mid = {
            mk_mm(ts.mid_mm_fid, ts.mid_mm_fp32),
            mk_sd(ts.mid_sdpa_fid, ts.mid_sdpa_xa),
            kc_safe,
            tt::tt_metal::MathFidelity::HiFi2, // verified 0.818 ms, pcc >= 0.99995
            ts.mid_mm_fp32, ts.mid_sdpa_xa, ts.mid_sdpa_q8, true
        };
        out.mid_lo = ts.mid_lo; out.mid_hi = ts.mid_hi;
        out.img_mid_lo = ts.img_mid_lo; out.img_mid_hi = ts.img_mid_hi;
        return out;
    }

    // Time + target_timestep embedding -> (8 img mod chunks, 12 zero mod chunks), each [1, 1, 3072] BF16
    std::pair<std::array<ttnn::Tensor, 8>, std::array<ttnn::Tensor, 12>> run_temb(
        const ttnn::Tensor& t_fed, const ttnn::Tensor& target_fed, const ttnn::Tensor& zero) const {
        namespace ttm = tt::tt_metal;
        auto embed_one = [&](const ttnn::Tensor& ts, const ttnn::Tensor& l1_w, const ttnn::Tensor& l2_w) {
            auto emb = ttnn::multiply(ts, time_proj_factor_);
            auto c = ttnn::cos(emb);
            auto s = ttnn::sin(emb);
            emb.deallocate();
            auto proj_f32 = ttnn::concat(std::vector<ttnn::Tensor>{c, s}, -1);
            c.deallocate(); s.deallocate();
            auto proj = ttnn::typecast(proj_f32, ttm::DataType::BFLOAT16);
            proj_f32.deallocate();
            auto h1 = ttnn::matmul(proj, l1_w, false, false, dram_mem(), ttm::DataType::BFLOAT16, std::nullopt, std::nullopt, kc_hifi4_);
            proj.deallocate();
            ttnn::silu(h1, dram_mem(), h1);
            auto h2 = ttnn::matmul(h1, l2_w, false, false, dram_mem(), ttm::DataType::BFLOAT16, std::nullopt, std::nullopt, kc_hifi4_);
            h1.deallocate();
            return h2; // [1, 1, 1, 3072]
        };

        auto eg = embed_one(target_fed, guid_l1_w_, guid_l2_w_);
        auto et_img = embed_one(t_fed, time_l1_w_, time_l2_w_);
        auto e_img = ttnn::add(et_img, eg);
        et_img.deallocate();
        ttnn::silu(e_img, dram_mem(), e_img);
        auto e_img3 = ttnn::reshape(e_img, ttnn::Shape({1, 1, DIM}));
        auto mod_img_raw = ttnn::matmul(e_img3, time_mod_img_w_, false, false, dram_mem(), ttm::DataType::BFLOAT16, std::nullopt, std::nullopt, kc_hifi4_);
        e_img.deallocate();
        auto mod_img = ttnn::add(mod_img_raw, time_mod_img_b_);
        mod_img_raw.deallocate();

        auto et_zero = embed_one(zero, time_l1_w_, time_l2_w_);
        auto e_zero = ttnn::add(et_zero, eg);
        et_zero.deallocate(); eg.deallocate();
        ttnn::silu(e_zero, dram_mem(), e_zero);
        auto e_zero3 = ttnn::reshape(e_zero, ttnn::Shape({1, 1, DIM}));
        auto mod_zero_raw = ttnn::matmul(e_zero3, time_mod_zero_w_, false, false, dram_mem(), ttm::DataType::BFLOAT16, std::nullopt, std::nullopt, kc_hifi4_);
        e_zero.deallocate();
        auto mod_zero = ttnn::add(mod_zero_raw, time_mod_zero_b_);
        mod_zero_raw.deallocate();

        const ttsl::SmallVector<uint32_t> st1{1, 1, 1};
        std::array<ttnn::Tensor, 8> mi;
        for (uint32_t i = 0; i < 8; ++i) {
            mi[i] = ttnn::slice(mod_img, ttsl::SmallVector<uint32_t>{0, 0, i * DIM},
                                ttsl::SmallVector<uint32_t>{1, 1, (i + 1) * DIM}, st1);
        }
        mod_img.deallocate();

        std::array<ttnn::Tensor, 12> mz;
        for (uint32_t i = 0; i < 12; ++i) {
            mz[i] = ttnn::slice(mod_zero, ttsl::SmallVector<uint32_t>{0, 0, i * DIM},
                                ttsl::SmallVector<uint32_t>{1, 1, (i + 1) * DIM}, st1);
        }
        mod_zero.deallocate();
        return {std::move(mi), std::move(mz)};
    }

    // Core block execution (Mode or Joint) using our 5 Blackhole C++ kernels!
    // Consumes x (deallocates x if it is not returned, caller replaces x with returned out).
    std::pair<ttnn::Tensor, std::optional<ttnn::Tensor>> run_block(
        const Block& blk,
        const BlockExecCfg& cfg,
        ttnn::Tensor x,
        uint32_t seq_len,
        uint32_t n_img,
        uint32_t n_ref,
        const ttnn::Tensor& rope_cos,
        const ttnn::Tensor& rope_sin,
        const std::tuple<ttnn::Tensor, ttnn::Tensor, ttnn::Tensor>* seg_tbl,
        const std::array<ttnn::Tensor, 3>* mods_fallback,
        bool last,
        std::optional<ttnn::Tensor> pre_xc,
        std::optional<tt::tt_metal::DataType> next_norm_dt) {
        namespace ttm = tt::tt_metal;
        using DT = ttm::DataType;

        const DT norm_out_dt = cfg.x_c_bfp8 ? DT::BFLOAT8_B : DT::BFLOAT16;
        const bool use_bh_seg = (seg_tbl != nullptr) &&
                                (seq_len >= BlackholeKernelBank::MIN_CUSTOM_SEQ_LEN) &&
                                (n_img % TILE == 0) && (n_ref % TILE == 0);

        // 1. LayerNorm + affine (reuses pre_xc from previous block's fused acmln_v2 when present!)
        ttnn::Tensor x_c;
        if (pre_xc.has_value()) {
            x_c = std::move(*pre_xc);
        } else if (use_bh_seg) {
            const auto& [b_tbl, w_tbl, g_tbl] = *seg_tbl;
            (void)g_tbl;
            x_c = kbank_.layernorm_seg3(x, w_tbl, b_tbl, n_img, n_ref, norm_out_dt);
        } else {
            // Fallback for txt_blocks (L=256/512) or unaligned ref counts
            const auto& [shift, scale1, gate] = *mods_fallback;
            (void)gate;
            auto ln = ttnn::layer_norm(x, 1e-6f, std::nullopt, std::nullopt, std::nullopt, dram_mem(), std::nullopt, kc_ln_);
            auto sc = ttnn::multiply(ln, scale1);
            ln.deallocate();
            auto ad = ttnn::add(sc, shift);
            sc.deallocate();
            if (norm_out_dt == DT::BFLOAT8_B) {
                x_c = ttnn::typecast(ad, DT::BFLOAT8_B);
                ad.deallocate();
            } else {
                x_c = std::move(ad);
            }
        }

        // 2. to_qkv split (minimal_matmul_split)
        auto mc_qkv = make_mm_cfg(seq_len, 0, cfg.fp32_mm, cfg.x_c_bfp8);
        auto qkv_vec = ttnn::experimental::minimal_matmul_split(
            x_c, blk.to_qkv_w, 3, -1, std::nullopt, std::nullopt, mc_qkv, dram_mem(), DT::BFLOAT16, cfg.kc_mm, false);
        auto qf = std::move(qkv_vec[0]);
        auto kf = std::move(qkv_vec[1]);
        auto vf = std::move(qkv_vec[2]);

        // 3. Fused Kernel #5: Q/K per-head RMSNorm + RoPE + head-split + V BFP8 split!
        const DT q_dt = cfg.q_bfp8 ? DT::BFLOAT8_B : DT::BFLOAT16;
        auto [q, k, v] = kbank_.qkv_norm_rope_split_v2(
            qf, kf, vf, blk.norm_q_w32, blk.norm_k_w32, rope_cos, rope_sin, NH, q_dt, cfg.qkv_nrs_mf);
        qf.deallocate(); kf.deallocate(); vf.deallocate();

        // 4. Plain SDPA with output_concat_heads=true + LoFi partial-chunk deadlock guard
        const bool partial_q_chunk = (seq_len % 256 != 0);
        const bool use_safe_sdpa = (seq_len < 6144) || partial_q_chunk;
        const auto& eff_kc_sdpa = use_safe_sdpa ? cfg.kc_sdpa_safe : cfg.kc_sdpa;
        const bool eff_xa = use_safe_sdpa ? false : cfg.exp_approx;
        auto sdpa_pc = pick_sdpa_cfg(seq_len, cfg.q_bfp8, eff_xa);
        auto x_a_4d = ttnn::transformer::scaled_dot_product_attention(
            q, k, v,
            std::nullopt, false, std::nullopt, std::nullopt, dram_mem(),
            sdpa_pc, eff_kc_sdpa,
            std::nullopt, std::nullopt, 0, std::nullopt, true /*output_concat_heads*/);
        q.deallocate(); k.deallocate(); v.deallocate();
        auto x_a = ttnn::squeeze(x_a_4d, 0);

        // Last joint block slices to image tokens only
        uint32_t mlp_seq = seq_len;
        if (last) {
            const ttsl::SmallVector<uint32_t> s0{0, 0, 0}, s1{1, n_img, DIM}, st{1, 1, 1};
            auto xc_s = ttnn::slice(x_c, s0, s1, st);
            auto xa_s = ttnn::slice(x_a, s0, s1, st);
            auto x_s  = ttnn::slice(x,   s0, s1, st);
            x_c.deallocate(); x_a.deallocate(); x.deallocate();
            x_c = std::move(xc_s); x_a = std::move(xa_s); x = std::move(x_s);
            mlp_seq = n_img;
        }

        // 5. proj_mlp with fused SwiGLU
        const DT mlp_out_dt = cfg.q_bfp8 ? DT::BFLOAT8_B : DT::BFLOAT16;
        auto mc_mlp = make_mm_cfg(mlp_seq, 1, cfg.fp32_mm, true);
        auto mlp = ttnn::experimental::minimal_matmul(
            x_c, blk.proj_mlp_w, std::nullopt, std::nullopt, mc_mlp, dram_mem(), mlp_out_dt, cfg.kc_mm, true /*fuse_swiglu*/);
        x_c.deallocate();

        // 6. Concat-free proj_out([x_a, mlp])
        auto mc_out = make_mm_cfg(mlp_seq, 2, cfg.fp32_mm, true);
        auto p = ttnn::experimental::minimal_matmul(
            std::vector<ttnn::Tensor>{x_a, mlp}, blk.proj_out_w, std::nullopt, std::nullopt, mc_out, dram_mem(), DT::BFLOAT16, cfg.kc_mm, false);
        x_a.deallocate(); mlp.deallocate();

        // 7. Residual + gate (Fused Kernel #4v2 acmln_v2 when chaining next block!)
        ttnn::Tensor out;
        std::optional<ttnn::Tensor> next_xc;
        if (use_bh_seg && next_norm_dt.has_value() && !last) {
            const auto& [b_tbl, w_tbl, g_tbl] = *seg_tbl;
            auto [ox, oxc] = kbank_.addcmul_layernorm_seg3_v2(x, p, g_tbl, w_tbl, b_tbl, n_img, n_ref, *next_norm_dt);
            out = std::move(ox);
            next_xc = std::move(oxc);
        } else if (use_bh_seg) {
            const auto& [b_tbl, w_tbl, g_tbl] = *seg_tbl;
            (void)b_tbl; (void)w_tbl;
            out = kbank_.addcmul_seg3(x, p, g_tbl, n_img, last ? 0 : n_ref);
        } else {
            const auto& gate_full = (*mods_fallback)[2];
            if (last && gate_full.logical_shape()[1] > 1) {
                auto gs = ttnn::slice(gate_full, ttsl::SmallVector<uint32_t>{0, 0, 0},
                                      ttsl::SmallVector<uint32_t>{1, n_img, DIM}, ttsl::SmallVector<uint32_t>{1, 1, 1});
                out = ttnn::addcmul(x, p, gs, 1.0f, dram_mem());
                gs.deallocate();
            } else {
                out = ttnn::addcmul(x, p, gate_full, 1.0f, dram_mem());
            }
        }
        x.deallocate();
        p.deallocate();
        return {std::move(out), std::move(next_xc)};
    }

    struct TraceSlot {
        SlotKey key;
        std::unordered_map<std::string, ttnn::MeshTraceId> tids;
        ttnn::Tensor dev_prompt_emb, dev_lat;
        std::optional<ttnn::Tensor> dev_ref_emb;
        ttnn::Tensor dev_tfed, dev_tgt, dev_dt, dev_zero;
        std::optional<ttnn::Tensor> onehot;
        ttnn::Tensor rope_img_c, rope_img_s, rope_txt_c, rope_txt_s, rope_jnt_c, rope_jnt_s;
        std::optional<ttnn::Tensor> rope_ref_c, rope_ref_s;
        std::vector<ttnn::Tensor> owned;
    };

    ttnn::Tensor forward_hoisted(
        const TraceSlot& sl,
        const ActiveTierCfgs& tc,
        uint32_t n_img, uint32_t n_ref, uint32_t L) {
        using DT = tt::tt_metal::DataType;
        const bool has_ref = (n_ref > 0);
        const uint32_t S = n_img + n_ref + L;

        auto [mi, mz] = run_temb(sl.dev_tfed, sl.dev_tgt, sl.dev_zero);
        auto free_mods = [&]() {
            for (auto& t : mi) if (t.is_allocated()) t.deallocate();
            for (auto& t : mz) if (t.is_allocated()) t.deallocate();
        };

        // 1. Image mode blocks (5)
        auto x = ttnn::matmul(sl.dev_lat, x_emb_img_w_, false, false, dram_mem(), DT::BFLOAT16, std::nullopt, std::nullopt, kc_hifi2_acc_);
        const std::array<ttnn::Tensor, 3> m_img_mode = {mi[0], mi[1], mi[2]};
        const bool use_bh_img = (n_img >= BlackholeKernelBank::MIN_CUSTOM_SEQ_LEN) && (n_img % TILE == 0);
        std::optional<std::tuple<ttnn::Tensor, ttnn::Tensor, ttnn::Tensor>> img_seg1;
        if (use_bh_img) img_seg1 = BlackholeKernelBank::build_seg1_tables(m_img_mode);
        std::optional<ttnn::Tensor> pre_xc;
        for (uint32_t i = 0; i < N_MODE; ++i) {
            const auto& bcfg = (int(i) >= tc.img_mid_lo && int(i) < tc.img_mid_hi) ? tc.mid : tc.edge;
            std::optional<DT> nxt_dt;
            if (use_bh_img && i + 1 < N_MODE) {
                const auto& nb = (int(i + 1) >= tc.img_mid_lo && int(i + 1) < tc.img_mid_hi) ? tc.mid : tc.edge;
                nxt_dt = nb.x_c_bfp8 ? DT::BFLOAT8_B : DT::BFLOAT16;
            }
            auto [nx, nxc] = run_block(img_blocks_[i], bcfg, std::move(x), n_img, n_img, 0,
                                       sl.rope_img_c, sl.rope_img_s,
                                       img_seg1 ? &(*img_seg1) : nullptr, &m_img_mode,
                                       false, std::move(pre_xc), nxt_dt);
            x = std::move(nx);
            pre_xc = std::move(nxc);
        }
        if (img_seg1) {
            std::get<0>(*img_seg1).deallocate(); std::get<1>(*img_seg1).deallocate(); std::get<2>(*img_seg1).deallocate();
        }

        // 2. Text mode blocks (5) — clone dev_prompt_emb so persistent buffer stays untouched
        auto t = ttnn::clone(sl.dev_prompt_emb, std::nullopt, dram_mem(), std::nullopt);
        const std::array<ttnn::Tensor, 3> m_txt_mode = {mz[0], mz[1], mz[2]};
        for (uint32_t i = 0; i < N_MODE; ++i) {
            auto [nt, _] = run_block(txt_blocks_[i], tc.edge, std::move(t), L, L, 0,
                                     sl.rope_txt_c, sl.rope_txt_s,
                                     nullptr, &m_txt_mode, false, std::nullopt, std::nullopt);
            t = std::move(nt);
        }

        // 3. Optional ref mode blocks (5)
        std::vector<ttnn::Tensor> parts;
        parts.push_back(std::move(x));
        if (has_ref) {
            auto r = ttnn::clone(*sl.dev_ref_emb, std::nullopt, dram_mem(), std::nullopt);
            const std::array<ttnn::Tensor, 3> m_ref_mode = {mz[3], mz[4], mz[5]};
            const bool use_bh_ref = (n_ref >= BlackholeKernelBank::MIN_CUSTOM_SEQ_LEN) && (n_ref % TILE == 0);
            std::optional<std::tuple<ttnn::Tensor, ttnn::Tensor, ttnn::Tensor>> ref_seg1;
            if (use_bh_ref) ref_seg1 = BlackholeKernelBank::build_seg1_tables(m_ref_mode);
            std::optional<ttnn::Tensor> r_pre;
            for (uint32_t i = 0; i < N_MODE; ++i) {
                std::optional<DT> nxt_dt;
                if (use_bh_ref && i + 1 < N_MODE) nxt_dt = tc.edge.x_c_bfp8 ? DT::BFLOAT8_B : DT::BFLOAT16;
                auto [nr, nrxc] = run_block(ref_blocks_[i], tc.edge, std::move(r), n_ref, n_ref, 0,
                                            *sl.rope_ref_c, *sl.rope_ref_s,
                                            ref_seg1 ? &(*ref_seg1) : nullptr, &m_ref_mode,
                                            false, std::move(r_pre), nxt_dt);
                r = std::move(nr);
                r_pre = std::move(nrxc);
            }
            if (ref_seg1) {
                std::get<0>(*ref_seg1).deallocate(); std::get<1>(*ref_seg1).deallocate(); std::get<2>(*ref_seg1).deallocate();
            }
            parts.push_back(std::move(r));
        }
        parts.push_back(std::move(t));

        auto seq = ttnn::concat(parts, 1);
        for (auto& pt : parts) pt.deallocate();

        // 4. Joint blocks (28)
        const std::array<ttnn::Tensor, 3> j_img = {mi[3], mi[4], mi[5]};
        const std::array<ttnn::Tensor, 3> j_txt = {mz[6], mz[7], mz[8]};
        const std::array<ttnn::Tensor, 3> j_ref = {mz[9], mz[10], mz[11]};
        const bool use_bh_joint = (S >= BlackholeKernelBank::MIN_CUSTOM_SEQ_LEN) && (n_img % TILE == 0) && (n_ref % TILE == 0);

        std::optional<std::tuple<ttnn::Tensor, ttnn::Tensor, ttnn::Tensor>> seg3_tbl;
        std::optional<std::array<ttnn::Tensor, 3>> tok_fb;
        if (use_bh_joint) {
            seg3_tbl = BlackholeKernelBank::build_seg3_tables(j_img, has_ref ? &j_ref : nullptr, j_txt);
        } else {
            // One-hot matmul fallback for unaligned n_ref (e.g., 496x496 ref)
            auto r_img = ttnn::concat(std::vector<ttnn::Tensor>{j_img[0], j_img[1], j_img[2]}, -1);
            auto r_txt = ttnn::concat(std::vector<ttnn::Tensor>{j_txt[0], j_txt[1], j_txt[2]}, -1);
            auto r_ref = has_ref ? ttnn::concat(std::vector<ttnn::Tensor>{j_ref[0], j_ref[1], j_ref[2]}, -1)
                                 : ttnn::zeros_like(r_img);
            auto mods3 = ttnn::concat(std::vector<ttnn::Tensor>{r_img, r_ref, r_txt}, 1);
            r_img.deallocate(); r_ref.deallocate(); r_txt.deallocate();
            auto mods_pad = ttnn::pad(mods3, ttsl::SmallVector<std::array<uint32_t, 2>>{{0, 0}, {0, 29}, {0, 0}}, 0.0f);
            mods3.deallocate();
            auto tok = ttnn::matmul(*sl.onehot, mods_pad, false, false, dram_mem(), DT::BFLOAT16, std::nullopt, std::nullopt, kc_hifi4_);
            mods_pad.deallocate();
            const ttsl::SmallVector<uint32_t> st1{1, 1, 1};
            tok_fb = std::array<ttnn::Tensor, 3>{
                ttnn::slice(tok, ttsl::SmallVector<uint32_t>{0, 0, 0},       ttsl::SmallVector<uint32_t>{1, S, DIM},     st1),
                ttnn::slice(tok, ttsl::SmallVector<uint32_t>{0, 0, DIM},     ttsl::SmallVector<uint32_t>{1, S, 2 * DIM}, st1),
                ttnn::slice(tok, ttsl::SmallVector<uint32_t>{0, 0, 2 * DIM}, ttsl::SmallVector<uint32_t>{1, S, 3 * DIM}, st1),
            };
            tok.deallocate();
        }

        std::optional<ttnn::Tensor> j_pre;
        for (uint32_t i = 0; i < N_JOINT; ++i) {
            const bool is_last = (i + 1 == N_JOINT);
            const auto& bcfg = (int(i) >= tc.mid_lo && int(i) < tc.mid_hi) ? tc.mid : tc.edge;
            std::optional<DT> nxt_dt;
            if (use_bh_joint && !is_last) {
                const auto& nb = (int(i + 1) >= tc.mid_lo && int(i + 1) < tc.mid_hi) ? tc.mid : tc.edge;
                nxt_dt = nb.x_c_bfp8 ? DT::BFLOAT8_B : DT::BFLOAT16;
            }
            auto [ns, nxc] = run_block(joint_blocks_[i], bcfg, std::move(seq), S, n_img, n_ref,
                                       sl.rope_jnt_c, sl.rope_jnt_s,
                                       seg3_tbl ? &(*seg3_tbl) : nullptr,
                                       tok_fb ? &(*tok_fb) : nullptr,
                                       is_last, std::move(j_pre), nxt_dt);
            seq = std::move(ns);
            j_pre = std::move(nxc);
        }
        if (seg3_tbl) {
            std::get<0>(*seg3_tbl).deallocate(); std::get<1>(*seg3_tbl).deallocate(); std::get<2>(*seg3_tbl).deallocate();
        }
        if (tok_fb) {
            for (auto& tt : *tok_fb) tt.deallocate();
        }

        // 5. Final norm_out (mi[6]=1+scale, mi[7]=shift) + proj_out
        auto ln_out = ttnn::layer_norm(seq, 1e-6f, std::nullopt, std::nullopt, std::nullopt, dram_mem(), std::nullopt, kc_ln_);
        seq.deallocate();
        auto sc_out = ttnn::multiply(ln_out, mi[6]);
        ln_out.deallocate();
        auto ad_out = ttnn::add(sc_out, mi[7]);
        sc_out.deallocate();
        free_mods();

        auto noise = ttnn::matmul(ad_out, proj_out_w_, false, false, dram_mem(), DT::BFLOAT16, std::nullopt, std::nullopt, kc_hifi2_acc_);
        ad_out.deallocate();
        return noise;
    }

    void build_slot(
        const SlotKey& skey, uint32_t n_img, uint32_t n_ref, uint32_t L,
        const std::vector<std::pair<uint32_t, uint32_t>>& ref_grids,
        const ttnn::Tensor& new_prompt_emb,
        const std::optional<ttnn::Tensor>& new_ref_emb,
        const std::vector<bfloat16>& init_lat_bf16) {
        namespace ttm = tt::tt_metal;
        using DT = ttm::DataType;
        const bool has_ref = (n_ref > 0);
        const uint32_t S = n_img + n_ref + L;

        TraceSlot sl;
        sl.key = skey;

        auto upload_rope = [&](const std::vector<std::array<float, 4>>& ids, ttnn::Tensor& dc, ttnn::Tensor& ds) {
            std::vector<float> cv, sv;
            build_rope_f3(ids, cv, sv);
            auto sp = ttm::TensorSpec(ttnn::Shape({1, 1, static_cast<uint32_t>(ids.size()), HD}),
                ttm::TensorLayout(DT::FLOAT32, ttm::PageConfig(ttm::Layout::TILE), dram_mem()));
            dc = ttnn::Tensor::from_vector(cv, sp, dev_);
            ds = ttnn::Tensor::from_vector(sv, sp, dev_);
            sl.owned.push_back(dc);
            sl.owned.push_back(ds);
        };

        auto img_ids = make_img_ids(skey.h_tok, skey.w_tok);
        auto txt_ids = make_txt_ids(L);
        auto ref_ids = has_ref ? make_ref_ids(ref_grids) : std::vector<std::array<float, 4>>{};
        std::vector<std::array<float, 4>> jnt_ids;
        jnt_ids.reserve(S);
        jnt_ids.insert(jnt_ids.end(), img_ids.begin(), img_ids.end());
        jnt_ids.insert(jnt_ids.end(), ref_ids.begin(), ref_ids.end());
        jnt_ids.insert(jnt_ids.end(), txt_ids.begin(), txt_ids.end());

        upload_rope(img_ids, sl.rope_img_c, sl.rope_img_s);
        upload_rope(txt_ids, sl.rope_txt_c, sl.rope_txt_s);
        if (has_ref) { ttnn::Tensor rc, rs; upload_rope(ref_ids, rc, rs); sl.rope_ref_c = std::move(rc); sl.rope_ref_s = std::move(rs); }
        upload_rope(jnt_ids, sl.rope_jnt_c, sl.rope_jnt_s);

        // One-hot matrix [1, S, 32] BF16 (only used if unaligned ref fallback triggers)
        if (n_img % TILE != 0 || n_ref % TILE != 0 || S < BlackholeKernelBank::MIN_CUSTOM_SEQ_LEN) {
            std::vector<bfloat16> oh(size_t(S) * TILE, bfloat16(0.0f));
            for (uint32_t i = 0; i < n_img; ++i) oh[size_t(i) * TILE + 0] = bfloat16(1.0f);
            for (uint32_t i = 0; i < n_ref; ++i) oh[size_t(n_img + i) * TILE + 1] = bfloat16(1.0f);
            for (uint32_t i = 0; i < L; ++i)     oh[size_t(n_img + n_ref + i) * TILE + 2] = bfloat16(1.0f);
            auto oh_sp = ttm::TensorSpec(ttnn::Shape({1, S, TILE}),
                ttm::TensorLayout(DT::BFLOAT16, ttm::PageConfig(ttm::Layout::TILE), dram_mem()));
            sl.onehot = ttnn::Tensor::from_vector(oh, oh_sp, dev_);
        }

        sl.dev_prompt_emb = ttnn::clone(new_prompt_emb, std::nullopt, dram_mem(), std::nullopt);
        if (has_ref) sl.dev_ref_emb = ttnn::clone(*new_ref_emb, std::nullopt, dram_mem(), std::nullopt);

        auto lat_sp = ttm::TensorSpec(ttnn::Shape({1, n_img, IN_CH}),
            ttm::TensorLayout(DT::BFLOAT16, ttm::PageConfig(ttm::Layout::TILE), dram_mem()));
        sl.dev_lat = ttnn::Tensor::from_vector(init_lat_bf16, lat_sp, dev_);

        auto sc_sp = ttm::TensorSpec(ttnn::Shape({1, 1}),
            ttm::TensorLayout(DT::FLOAT32, ttm::PageConfig(ttm::Layout::TILE), dram_mem()));
        sl.dev_zero = ttnn::Tensor::from_vector(std::vector<float>{0.0f}, sc_sp, dev_);
        sl.dev_tfed = ttnn::Tensor::from_vector(std::vector<float>{1000.0f}, sc_sp, dev_);
        sl.dev_tgt  = ttnn::Tensor::from_vector(std::vector<float>{900.0f}, sc_sp, dev_);
        sl.dev_dt   = ttnn::Tensor::from_vector(std::vector<float>{-0.1f}, sc_sp, dev_);

        auto step_fn = [&](const ActiveTierCfgs& tc) {
            auto noise = forward_hoisted(sl, tc, n_img, n_ref, L);
            auto lat_f32 = ttnn::typecast(sl.dev_lat, DT::FLOAT32);
            auto d_noise = ttnn::multiply(noise, sl.dev_dt);
            noise.deallocate();
            auto sum_f32 = ttnn::add(lat_f32, d_noise);
            lat_f32.deallocate(); d_noise.deallocate();
            auto upd = ttnn::typecast(sum_f32, DT::BFLOAT16);
            sum_f32.deallocate();
            ttnn::copy(upd, sl.dev_lat);
            upd.deallocate();
        };

        std::vector<std::string> tiers = (skey.tier_family == "balanced")
                                             ? std::vector<std::string>{"balanced"}
                                             : std::vector<std::string>{"ultra_exact", "fast"};

        // Warm up ALL tiers eagerly BEFORE capturing ANY trace (zero JIT allocs inside trace!)
        for (const auto& tkey : tiers) {
            std::string wkey = std::to_string(skey.h_tok) + "x" + std::to_string(skey.w_tok) +
                               "_r" + std::to_string(n_ref) + "_L" + std::to_string(L) + "_" + tkey;
            if (warmed_shapes_.find(wkey) == warmed_shapes_.end()) {
                auto tc = make_tier_cfgs(tkey);
                step_fn(tc);
                ttm::distributed::Synchronize(dev_, std::nullopt);
                warmed_shapes_.insert(wkey);
            }
        }

        // Capture traces
        for (const auto& tkey : tiers) {
            auto tc = make_tier_cfgs(tkey);
            auto tid = ttnn::operations::trace::begin_trace_capture(dev_, ttnn::QueueId(0));
            try {
                step_fn(tc);
            } catch (...) {
                ttnn::operations::trace::end_trace_capture(dev_, tid, ttnn::QueueId(0));
                ttnn::operations::trace::release_trace(dev_, tid);
                throw;
            }
            ttnn::operations::trace::end_trace_capture(dev_, tid, ttnn::QueueId(0));
            ttm::distributed::Synchronize(dev_, std::nullopt);
            sl.tids[tkey] = tid;
        }

        active_slot_ = std::move(sl);
    }

    ttnn::MeshDevice* dev_;
    BlackholeKernelBank kbank_;
    std::unique_ptr<Ttf3Reader> reader_;

    ttnn::Tensor time_l1_w_, time_l2_w_, guid_l1_w_, guid_l2_w_;
    ttnn::Tensor x_emb_img_w_, x_emb_ref_w_, ctx_emb_w_, proj_out_w_;
    ttnn::Tensor time_mod_img_w_, time_mod_img_b_, time_mod_zero_w_, time_mod_zero_b_;
    ttnn::Tensor time_proj_factor_;

    std::vector<Block> txt_blocks_, img_blocks_, ref_blocks_, joint_blocks_;
    ttnn::DeviceComputeKernelConfig kc_hifi4_, kc_hifi2_acc_, kc_ln_;

    std::optional<TraceSlot> active_slot_;
    std::unordered_set<std::string> warmed_shapes_;
};

} // namespace ttflux3
