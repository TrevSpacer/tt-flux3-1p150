// Copyright 2026 TrevSpacer
// SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
// No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>
#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/compute_kernel/compute_kernel_config.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/data_movement/clone/clone.hpp>
#include <ttnn/operations/data_movement/concat/concat.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/pad/pad.hpp>
#include <ttnn/operations/data_movement/permute/permute.hpp>
#include <ttnn/operations/data_movement/reshape_view/reshape.hpp>
#include <ttnn/operations/data_movement/sharded/interleaved_to_sharded/interleaved_to_sharded.hpp>
#include <ttnn/operations/data_movement/sharded/sharded_to_interleaved/sharded_to_interleaved.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/embedding/embedding.hpp>
#include <ttnn/operations/experimental/paged_cache/paged_cache.hpp>
#include <ttnn/operations/generic/generic_op.hpp>
#include <ttnn/operations/kv_cache/kv_cache.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/normalization/layernorm/layernorm.hpp>
#include <ttnn/operations/normalization/rmsnorm/rmsnorm.hpp>
#include <ttnn/operations/reduction/argmax/argmax.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/operations/transformer/sdpa/sdpa.hpp>
#include <ttnn/operations/transformer/sdpa_decode/sdpa_decode.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/tensor/types.hpp>
#include <ttnn/types.hpp>

#include "bpe_tokenizer.hpp"
#include "ttflux3_io.hpp"

namespace ttflux3 {

struct PupConfig {
    int bfp4_mlp_lo = 32;  // layers [lo, hi) use BFP4 DRAM-sharded MLPs (32..32 = All-BFP8)
    int bfp4_mlp_hi = 32;
    bool bfp4_mlp_lofi = true; // true = LoFi (155+75 us), false = HiFi2 (183+91 us)
    uint32_t tcap = 2560;      // persistent KV cache length (multiple of 32)
    bool load_vit = true;
    std::string kernel_dir = "./kernels";
};

struct PupMetrics {
    double prefill_s = 0.0;
    double decode_s = 0.0;
    double total_s = 0.0;
    double median_ms_tok = 0.0;
    int in_tokens = 0;
    int out_tokens = 0;
    std::string stopped;
    std::vector<int> token_ids;
};

class PupModel {
public:
    static constexpr uint32_t D = 4096;
    static constexpr uint32_t M = 12288;
    static constexpr uint32_t VOCAB = 248320;
    static constexpr uint32_t N_LAYERS = 32;
    static constexpr uint32_t NH = 16;
    static constexpr uint32_t NKV = 4;
    static constexpr uint32_t HD = 256;
    static constexpr uint32_t ROPE_DIM = 64; // 0.25 * 256
    static constexpr uint32_t KD = 128;
    static constexpr uint32_t NK = 16;
    static constexpr uint32_t NV = 32;
    static constexpr uint32_t VD = 128;
    static constexpr uint32_t C_QKV = 8192;
    static constexpr float EPS = 1e-6f;
    static constexpr float ROPE_THETA = 1e7f;
    static constexpr int EOS_1 = 248044;
    static constexpr int EOS_2 = 248046;
    static constexpr int IMG_PAD_ID = 248056;

    PupModel(tt::tt_metal::distributed::MeshDevice* dev, const PupConfig& cfg = {})
        : dev_(dev), cfg_(cfg) {
        using namespace tt::tt_metal;
        grid_ = dev_->compute_with_storage_grid_size();
        l1_inter_ = MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::L1);
        dram_inter_ = MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM);
        kc_h2_ = ttnn::init_device_compute_kernel_config(dev_->arch(), std::nullopt, MathFidelity::HiFi2, false, true, true);
        kc_lofi_ = ttnn::init_device_compute_kernel_config(dev_->arch(), std::nullopt, MathFidelity::LoFi, false, true, true);
        kc_sdpa_ = ttnn::init_device_compute_kernel_config(dev_->arch(), std::nullopt, MathFidelity::HiFi2, false, true, false);
        kc_norm_ = ttnn::init_device_compute_kernel_config(dev_->arch(), std::nullopt, MathFidelity::HiFi4, false, true, false);

        // Prebuild optimal 1D-mcast and DRAM-sharded program configs (measured 375-410 GB/s!)
        cfg1d_in_all_  = make_1d_cfg(4096, 12544, 4);
        cfg1d_qkv_     = make_1d_cfg(4096, 10240, 4);
        cfg1d_4096_    = make_1d_cfg(4096, 4096,  4);
        cfg1d_mlp_gu_  = make_1d_cfg(4096, 24576, 8);
        cfg1d_mlp_dn_  = make_1d_cfg(12288, 4096, 8);
        cfg1d_lm_ch_   = make_1d_cfg(4096, 62080, 16);

        // DRAM-sharded wpb=2 (16 workers) for BFP4 MLPs (155.5 us gu, 74.7 us down!)
        auto grid8  = make_rect_grid(8, grid_.x);
        auto grid16 = make_rect_grid(16, grid_.x);
        in0_sh_4096_  = MemoryConfig(TensorMemoryLayout::WIDTH_SHARDED, BufferType::L1, ShardSpec(grid8, {32, 4096 / 8}, ShardOrientation::ROW_MAJOR));
        in0_sh_12288_ = MemoryConfig(TensorMemoryLayout::WIDTH_SHARDED, BufferType::L1, ShardSpec(grid8, {32, 12288 / 8}, ShardOrientation::ROW_MAJOR));
        out_sh_24576_ = MemoryConfig(TensorMemoryLayout::WIDTH_SHARDED, BufferType::L1, ShardSpec(grid16, {32, 24576 / 16}, ShardOrientation::ROW_MAJOR));
        out_sh_4096_  = MemoryConfig(TensorMemoryLayout::WIDTH_SHARDED, BufferType::L1, ShardSpec(grid16, {32, 4096 / 16}, ShardOrientation::ROW_MAJOR));

        dcfg_gu_ = ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig{
            .in0_block_w = 4, .per_core_M = 1, .per_core_N = 48, .fused_activation = std::nullopt, .num_workers_per_dram_bank = 2};
        dcfg_dn_ = ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig{
            .in0_block_w = 16, .per_core_M = 1, .per_core_N = 8, .fused_activation = std::nullopt, .num_workers_per_dram_bank = 2};

        // 32 cores for bh_pup_gdn_step
        gdn_cores_ = CoreRangeSet(std::set<CoreRange>{CoreRange({0, 0}, {10, 1}), CoreRange({0, 2}, {9, 2})});
        for (uint32_t y = 0; y < 2; ++y)
            for (uint32_t x = 0; x < 11; ++x) gdn_core_list_.push_back({x, y});
        for (uint32_t x = 0; x < 10; ++x) gdn_core_list_.push_back({x, 2});
    }

    ~PupModel() {
        release_trace();
    }

    double load(
        const std::string& weights_dir,
        const std::string& tok_path,
        const std::string& sys_prompts_path) {
        auto t0 = std::chrono::steady_clock::now();

        tok_.load(tok_path);
        {
            std::ifstream f(sys_prompts_path);
            if (!f) throw std::runtime_error("Cannot open system_prompts.json: " + sys_prompts_path);
            auto j = nlohmann::json::parse(f);
            sys_t2i_ = j.at("t2i").get<std::string>();
            sys_i2i_ = j.at("i2i").get<std::string>();
        }

        std::string unified = weights_dir + "/pup_lm.ttflux3";
        bool use_unified = (cfg_.bfp4_mlp_lo == 4 && cfg_.bfp4_mlp_hi == 28 && ::access(unified.c_str(), R_OK) == 0);
        if (use_unified) {
            base_r_ = std::make_unique<Ttf3Reader>(unified);
            mlp8_src_ = base_r_.get();
            mlp4_src_ = base_r_.get();
        } else {
            base_r_ = std::make_unique<Ttf3Reader>(weights_dir + "/pup_lm_base.ttflux3");
            mlp8_r_ = std::make_unique<Ttf3Reader>(weights_dir + "/pup_mlp_bfp8.ttflux3");
            mlp4_r_ = std::make_unique<Ttf3Reader>(weights_dir + "/pup_mlp_bfp4.ttflux3");
            mlp8_src_ = mlp8_r_.get();
            mlp4_src_ = mlp4_r_.get();
        }

        // Zero-copy host pointer to embed_tokens BF16 table + upload device copy!
        auto [emb_ptr, emb_cnt] = base_r_->host_span<uint16_t>("embed_tokens");
        emb_host_bf16_ = emb_ptr;
        emb_table_ = base_r_->load_device("embed_tokens", dev_);
        final_norm_ = base_r_->load_device("norm", dev_);
        for (int c = 0; c < 4; ++c) {
            lm_head_[c] = base_r_->load_device("lm_head_" + std::to_string(c), dev_);
        }

        layers_.resize(N_LAYERS);
        for (uint32_t i = 0; i < N_LAYERS; ++i) {
            auto& ly = layers_[i];
            std::string p = "l" + std::to_string(i) + ".";
            ly.is_attn = (i % 4 == 3);
            ly.is_bfp4_mlp = (int(i) >= cfg_.bfp4_mlp_lo && int(i) < cfg_.bfp4_mlp_hi);
            ly.in_norm = base_r_->load_device(p + "in_norm", dev_);
            ly.post_norm = base_r_->load_device(p + "post_norm", dev_);

            const auto& mr = ly.is_bfp4_mlp ? *mlp4_src_ : *mlp8_src_;
            ly.mlp_gu = mr.load_device(p + "mlp.gu", dev_);
            ly.mlp_down = mr.load_device(p + "mlp.down", dev_);

            if (!ly.is_attn) {
                ly.in_all = base_r_->load_device(p + "in_all", dev_);
                ly.out = base_r_->load_device(p + "out", dev_);
                ly.conv_w = base_r_->load_device(p + "conv_w", dev_);
                ly.gdn_params = base_r_->load_device(p + "gdn_params", dev_);
                // Host pointers for fast AVX-512 GDN prefill
                ly.conv_w_raw = base_r_->host_span<float>(p + "conv_w_raw").first;
                ly.gdn_params_host = base_r_->host_span<float>(p + "gdn_params").first;
                // Persistent FP32 decode states
                ly.S = make_zeros_dev({1, NV, KD, VD}, tt::tt_metal::DataType::FLOAT32, tt::tt_metal::Layout::TILE, dram_inter_);
                ly.conv_hist = make_zeros_dev({NV, 3 * 384}, tt::tt_metal::DataType::FLOAT32, tt::tt_metal::Layout::ROW_MAJOR, dram_inter_);
            } else {
                ly.qkv = base_r_->load_device(p + "qkv", dev_);
                ly.o = base_r_->load_device(p + "o", dev_);
                ly.q_norm = base_r_->load_device(p + "q_norm", dev_);
                ly.k_norm = base_r_->load_device(p + "k_norm", dev_);
                // Persistent BF16 KV cache [1, 4, tcap, 256]
                ly.K_cache = make_zeros_dev({1, NKV, cfg_.tcap, HD}, tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, dram_inter_);
                ly.V_cache = make_zeros_dev({1, NKV, cfg_.tcap, HD}, tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, dram_inter_);
            }
        }

        // Persistent decode input & scratch tensors
        in_h_       = make_zeros_dev({1, 1, 32, D}, tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, dram_inter_);
        in_cos_     = make_zeros_dev({1, 1, 1, ROPE_DIM}, tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, dram_inter_);
        in_sin_     = make_zeros_dev({1, 1, 1, ROPE_DIM}, tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, dram_inter_);
        in_cur_pos_ = ttnn::Tensor::from_vector<int32_t>(
            std::vector<int32_t>{0},
            tt::tt_metal::TensorSpec(ttnn::Shape({1}), tt::tt_metal::TensorLayout(tt::tt_metal::DataType::INT32, tt::tt_metal::PageConfig(tt::tt_metal::Layout::ROW_MAJOR), dram_inter_)),
            dev_);
        // gdn_out_buf_ allocated transiently in L1 only during PUP decode (frees L1 for 256x1024 FLUX 3 SDPA!)

        // Load optional 27L ViT
        if (cfg_.load_vit) {
            load_vit(weights_dir + "/pup_vit.ttflux3");
        }

        tt::tt_metal::distributed::Finish(dev_->mesh_command_queue());
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

    void release_trace() {
        if (decode_tid_.has_value()) {
            try {
                ttnn::operations::trace::release_trace(dev_, *decode_tid_);
            } catch (...) {}
            decode_tid_.reset();
            trace_out_id_.reset();
        }
        if (gdn_out_buf_ && gdn_out_buf_->is_allocated()) { gdn_out_buf_->deallocate(); gdn_out_buf_.reset(); }
    }

    // Main upsample API (T2I; I2I ViT embeds passed via optional vis_embeds/vis_grids!)
    std::pair<std::string, PupMetrics> upsample_t2i(const std::string& prompt, int max_new_tokens = 512) {
        return upsample_internal(prompt, {}, {}, max_new_tokens);
    }

    std::pair<std::string, PupMetrics> upsample_i2i(
        const std::string& prompt,
        const std::vector<std::vector<uint8_t>>& rgb_images,
        const std::vector<std::pair<int, int>>& hw_list,
        int max_new_tokens = 512,
        int ref_area = 262144) {
        std::vector<std::vector<float>> vis_embeds;
        std::vector<std::pair<int, int>> vis_grids;
        for (size_t i = 0; i < rgb_images.size(); ++i) {
            auto [emb, mh, mw] = encode_vit_image(rgb_images[i].data(), hw_list[i].second, hw_list[i].first, ref_area);
            vis_embeds.push_back(std::move(emb));
            vis_grids.push_back({mh, mw});
        }
        return upsample_internal(prompt, vis_embeds, vis_grids, max_new_tokens);
    }

private:
    struct Layer {
        bool is_attn = false;
        bool is_bfp4_mlp = false;
        ttnn::Tensor in_norm, post_norm;
        ttnn::Tensor mlp_gu, mlp_down;
        // GDN
        ttnn::Tensor in_all, out, conv_w, gdn_params;
        ttnn::Tensor S, conv_hist;
        const float* conv_w_raw = nullptr;
        const float* gdn_params_host = nullptr;
        // Full Attention
        ttnn::Tensor qkv, o, q_norm, k_norm;
        ttnn::Tensor K_cache, V_cache;
    };

    struct VitBlock {
        ttnn::Tensor n1_w, n1_b, n2_w, n2_b;
        ttnn::Tensor qkv_w, qkv_b, proj_w, proj_b;
        ttnn::Tensor fc1_w, fc1_b, fc2_w, fc2_b;
    };

    static tt::tt_metal::CoreRangeSet make_rect_grid(uint32_t n_cores, uint32_t max_x) {
        std::set<tt::tt_metal::CoreRange> ranges;
        uint32_t full_rows = n_cores / max_x;
        uint32_t rem = n_cores % max_x;
        if (full_rows > 0) ranges.insert(tt::tt_metal::CoreRange({0, 0}, {max_x - 1, full_rows - 1}));
        if (rem > 0) ranges.insert(tt::tt_metal::CoreRange({0, full_rows}, {rem - 1, full_rows}));
        return tt::tt_metal::CoreRangeSet(ranges);
    }

    ttnn::operations::matmul::MatmulMultiCoreReuseMultiCast1DProgramConfig make_1d_cfg(
        uint32_t K, uint32_t N, uint32_t ibw) const {
        uint32_t ntiles = (N + 31) / 32;
        uint32_t max_c = grid_.x * grid_.y;
        uint32_t best_cols = 1, best_rows = 1, best_pcn = ntiles;
        for (uint32_t c = std::min(ntiles, max_c); c >= 1; --c) {
            uint32_t pcn = (ntiles + c - 1) / c;
            uint32_t cols = std::min<uint32_t>(grid_.x, c);
            uint32_t rows = (c + cols - 1) / cols;
            if (rows <= grid_.y && pcn * c >= ntiles) {
                best_cols = cols; best_rows = rows; best_pcn = pcn;
                break;
            }
        }
        uint32_t osw = 1;
        for (uint32_t w : {4u, 3u, 2u, 1u}) if (best_pcn % w == 0) { osw = w; break; }
        return ttnn::operations::matmul::MatmulMultiCoreReuseMultiCast1DProgramConfig{
            .compute_with_storage_grid_size = tt::tt_metal::CoreCoord{best_cols, best_rows},
            .in0_block_w = ibw,
            .out_subblock_h = 1,
            .out_subblock_w = osw,
            .out_block_h = 1,
            .out_block_w = best_pcn,
            .per_core_M = 1,
            .per_core_N = best_pcn,
            .fuse_batch = true,
            .fused_activation = std::nullopt,
            .mcast_in0 = true,
        };
    }

    ttnn::Tensor make_zeros_dev(
        const std::vector<uint32_t>& shape_v,
        tt::tt_metal::DataType dt,
        tt::tt_metal::Layout lay,
        const tt::tt_metal::MemoryConfig& mem) const {
        size_t vol = 1;
        for (auto d : shape_v) vol *= d;
        std::vector<float> z(vol, 0.0f);
        ttsl::SmallVector<uint32_t> sv(shape_v.begin(), shape_v.end());
        tt::tt_metal::TensorSpec spec(ttnn::Shape(sv), tt::tt_metal::TensorLayout(dt, tt::tt_metal::PageConfig(lay), mem));
        return ttnn::Tensor::from_vector<float>(z, spec, dev_);
    }

    void write_f32_to_dev(const std::vector<float>& data, ttnn::Tensor& dst) const {
        tt::tt_metal::TensorSpec spec(
            dst.logical_shape(),
            tt::tt_metal::TensorLayout(dst.dtype(), tt::tt_metal::PageConfig(dst.layout()), dram_inter_));
        auto host_t = ttnn::Tensor::from_vector<float>(data, spec, nullptr);
        ttnn::copy_to_device(host_t, dst, ttnn::QueueId(0));
    }

    void write_i32_to_dev(int32_t val, ttnn::Tensor& dst) const {
        std::vector<int32_t> v{val};
        tt::tt_metal::TensorSpec spec(
            dst.logical_shape(),
            tt::tt_metal::TensorLayout(tt::tt_metal::DataType::INT32, tt::tt_metal::PageConfig(tt::tt_metal::Layout::ROW_MAJOR), dram_inter_));
        auto host_t = ttnn::Tensor::from_vector<int32_t>(v, spec, nullptr);
        ttnn::copy_to_device(host_t, dst, ttnn::QueueId(0));
    }

    static void rope_tables_1tok(int p0, int p1, int p2, float* cos64, float* sin64) {
        // Exact Qwen3_5 interleaved mRoPE: partial=0.25 -> dim=64, 32 freqs, mrope_section=(11,11,10)
        float inv[32];
        for (int i = 0; i < 32; ++i) {
            inv[i] = 1.0f / std::pow(ROPE_THETA, float(2 * i) / 64.0f);
        }
        int pos3[3] = {p0, p1, p2};
        float c0[32], s0[32];
        for (int i = 0; i < 32; ++i) {
            int axis = 0;
            if (i % 3 == 1 && i < 11 * 3) axis = 1;
            else if (i % 3 == 2 && i < 10 * 3) axis = 2;
            float ang = float(pos3[axis]) * inv[i];
            c0[i] = std::cos(ang);
            s0[i] = std::sin(ang);
        }
        for (int i = 0; i < 32; ++i) {
            cos64[i] = cos64[32 + i] = c0[i];
            sin64[i] = sin64[32 + i] = s0[i];
        }
    }

    void lookup_embed_f32(int tok_id, float* dst) const {
        const uint16_t* row = emb_host_bf16_ + size_t(tok_id) * D;
        for (uint32_t i = 0; i < D; ++i) {
            uint32_t u = uint32_t(row[i]) << 16;
            std::memcpy(&dst[i], &u, 4);
        }
    }

    // Launch custom 32-core Blackhole fused GDN decode kernel
    void run_gdn_kernel(const ttnn::Tensor& all_p, const Layer& ly) const {
        using namespace tt::tt_metal;
        auto make_cb = [&](uint32_t idx, uint32_t num_pages, tt::DataFormat df, uint32_t page_sz) {
            return CBDescriptor{
                .total_size = num_pages * page_sz,
                .core_ranges = gdn_cores_,
                .format_descriptors = {CBFormatDescriptor{static_cast<uint8_t>(idx), df, page_sz}},
            };
        };
        constexpr uint32_t F32_SZ = 4096, BF16_SZ = 2048;
        ProgramDescriptor desc;
        desc.cbs = {
            make_cb(0,  4,  tt::DataFormat::Float32,  F32_SZ),
            make_cb(1,  4,  tt::DataFormat::Float32,  F32_SZ),
            make_cb(2,  4,  tt::DataFormat::Float32,  F32_SZ),
            make_cb(3,  4,  tt::DataFormat::Float32,  F32_SZ),
            make_cb(4,  4,  tt::DataFormat::Float32,  F32_SZ),
            make_cb(5,  16, tt::DataFormat::Float32,  F32_SZ),
            make_cb(6,  1,  tt::DataFormat::Float32,  F32_SZ),
            make_cb(7,  1,  tt::DataFormat::Float32,  F32_SZ),
            make_cb(8,  1,  tt::DataFormat::Float32,  F32_SZ),
            make_cb(9,  4,  tt::DataFormat::Float32,  F32_SZ),
            make_cb(10, 4,  tt::DataFormat::Float32,  F32_SZ),
            make_cb(11, 4,  tt::DataFormat::Float32,  F32_SZ),
            make_cb(12, 1,  tt::DataFormat::Float32,  F32_SZ),
            make_cb(13, 1,  tt::DataFormat::Float32,  F32_SZ),
            make_cb(14, 4,  tt::DataFormat::Float32,  F32_SZ),
            make_cb(15, 4,  tt::DataFormat::Float32,  F32_SZ),
            make_cb(16, 4,  tt::DataFormat::Float32,  F32_SZ),
            make_cb(17, 4,  tt::DataFormat::Float32,  F32_SZ),
            make_cb(18, 4,  tt::DataFormat::Float32,  F32_SZ),
            make_cb(19, 2,  tt::DataFormat::Float32,  F32_SZ),
            make_cb(20, 8,  tt::DataFormat::Float32,  F32_SZ),
            make_cb(21, 4,  tt::DataFormat::Float16_b, BF16_SZ),
            make_cb(22, 13, tt::DataFormat::Float32,  F32_SZ),
            make_cb(23, 1,  tt::DataFormat::Float32,  F32_SZ),
        };
        std::vector<uint32_t> r_ct, w_ct;
        TensorAccessorArgs(*all_p.buffer()).append_to(r_ct);
        TensorAccessorArgs(*ly.conv_hist.buffer()).append_to(r_ct);
        TensorAccessorArgs(*ly.conv_w.buffer()).append_to(r_ct);
        TensorAccessorArgs(*ly.gdn_params.buffer()).append_to(r_ct);
        TensorAccessorArgs(*ly.S.buffer()).append_to(r_ct);
        TensorAccessorArgs(*ly.S.buffer()).append_to(w_ct);
        TensorAccessorArgs(*gdn_out_buf_->buffer()).append_to(w_ct);

        KernelDescriptor::RuntimeArgs r_rt, w_rt;
        for (uint32_t h = 0; h < 32; ++h) {
            r_rt.push_back({gdn_core_list_[h], {
                all_p.buffer()->address(), ly.conv_hist.buffer()->address(),
                ly.conv_w.buffer()->address(), ly.gdn_params.buffer()->address(),
                ly.S.buffer()->address(), h}});
            w_rt.push_back({gdn_core_list_[h], {
                ly.S.buffer()->address(), gdn_out_buf_->buffer()->address(), h}});
        }
        ComputeConfigDescriptor c_cfg;
        c_cfg.math_fidelity = MathFidelity::HiFi4;
        c_cfg.fp32_dest_acc_en = true;
        c_cfg.math_approx_mode = false;
        const std::string kbase = (!cfg_.kernel_dir.empty() && cfg_.kernel_dir.back() == '/') ? cfg_.kernel_dir : (cfg_.kernel_dir + "/");
        KernelDescriptor k_r{.kernel_source = kbase + "bh_pup_gdn_reader.cpp", .source_type = KernelDescriptor::SourceType::FILE_PATH, .core_ranges = gdn_cores_, .compile_time_args = r_ct, .runtime_args = r_rt, .config = ReaderConfigDescriptor{}};
        KernelDescriptor k_c{.kernel_source = kbase + "bh_pup_gdn_compute.cpp", .source_type = KernelDescriptor::SourceType::FILE_PATH, .core_ranges = gdn_cores_, .config = c_cfg};
        KernelDescriptor k_w{.kernel_source = kbase + "bh_pup_gdn_writer.cpp", .source_type = KernelDescriptor::SourceType::FILE_PATH, .core_ranges = gdn_cores_, .compile_time_args = w_ct, .runtime_args = w_rt, .config = WriterConfigDescriptor{}};
        desc.kernels = {k_r, k_c, k_w};
        std::vector<ttnn::Tensor> io = {all_p, ly.conv_hist, ly.conv_w, ly.gdn_params, ly.S, *gdn_out_buf_};
        (void)ttnn::generic_op(io, desc);
    }

    // Apply partial RoPE (r=64) to x [1, 1, H, 256] (decode) or [1, H, Tp, 256] (prefill)
    ttnn::Tensor apply_partial_rope(const ttnn::Tensor& x, const ttnn::Tensor& cos, const ttnn::Tensor& sin, const tt::tt_metal::MemoryConfig& mem) const {
        auto s = x.logical_shape();
        uint32_t d0 = s[0], d1 = s[1], d2 = s[2];
        ttsl::SmallVector<uint32_t> step{1, 1, 1, 1};
        auto xr = ttnn::slice(x, ttsl::SmallVector<uint32_t>{0, 0, 0, 0}, ttsl::SmallVector<uint32_t>{d0, d1, d2, ROPE_DIM}, step, mem);
        auto x_pass = ttnn::slice(x, ttsl::SmallVector<uint32_t>{0, 0, 0, ROPE_DIM}, ttsl::SmallVector<uint32_t>{d0, d1, d2, HD}, step, mem);
        auto x1 = ttnn::slice(xr, ttsl::SmallVector<uint32_t>{0, 0, 0, 0}, ttsl::SmallVector<uint32_t>{d0, d1, d2, 32}, step, mem);
        auto x2 = ttnn::slice(xr, ttsl::SmallVector<uint32_t>{0, 0, 0, 32}, ttsl::SmallVector<uint32_t>{d0, d1, d2, ROPE_DIM}, step, mem);
        auto neg_x2 = ttnn::neg(x2, mem);
        auto rot = ttnn::concat(std::vector<ttnn::Tensor>{neg_x2, x1}, -1, mem);
        auto x_rot = ttnn::add(ttnn::multiply(xr, cos, std::nullopt, mem), ttnn::multiply(rot, sin, std::nullopt, mem), std::nullopt, mem);
        return ttnn::concat(std::vector<ttnn::Tensor>{x_rot, x_pass}, -1, mem);
    }

    // Single traced decode step (all 32 layers + 4-chunk lm_head + argmax + on-card embedding -> in_h_)
    ttnn::Tensor decode_step_graph() {
        using namespace tt::tt_metal;
        ttsl::SmallVector<uint32_t> step4{1, 1, 1, 1};
        auto kc_mlp4 = cfg_.bfp4_mlp_lofi ? kc_lofi_ : kc_h2_;

        ttnn::Tensor h = in_h_; // [1, 1, 32, 4096] BF16 L1
        for (uint32_t i = 0; i < N_LAYERS; ++i) {
            const auto& ly = layers_[i];
            auto n = ttnn::rms_norm(h, EPS, ly.in_norm, std::nullopt, std::nullopt, l1_inter_, std::nullopt, kc_norm_);

            ttnn::Tensor attn_out;
            if (!ly.is_attn) {
                // 1) Merged GDN in_proj (141 us, 395 GB/s!)
                auto all_p = ttnn::matmul(n, ly.in_all, false, false, l1_inter_, DataType::BFLOAT16, cfg1d_in_all_, std::nullopt, kc_h2_);
                n.deallocate();
                run_gdn_kernel(all_p, ly);
                all_p.deallocate();
                attn_out = ttnn::matmul(*gdn_out_buf_, ly.out, false, false, dram_inter_, DataType::BFLOAT16, cfg1d_4096_, std::nullopt, kc_h2_);
            } else {
                // 1) Merged de-interleaved qkv [q(4096) | gate(4096) | k(1024) | v(1024)] (117 us!)
                auto qkv = ttnn::matmul(n, ly.qkv, false, false, l1_inter_, DataType::BFLOAT16, cfg1d_qkv_, std::nullopt, kc_h2_);
                n.deallocate();
                auto q_s = ttnn::slice(qkv, ttsl::SmallVector<uint32_t>{0,0,0,0}, ttsl::SmallVector<uint32_t>{1,1,1,4096}, step4, dram_inter_);
                auto gate = ttnn::slice(qkv, ttsl::SmallVector<uint32_t>{0,0,0,4096}, ttsl::SmallVector<uint32_t>{1,1,1,8192}, step4, dram_inter_);
                auto k_s = ttnn::slice(qkv, ttsl::SmallVector<uint32_t>{0,0,0,8192}, ttsl::SmallVector<uint32_t>{1,1,1,9216}, step4, dram_inter_);
                auto v_s = ttnn::slice(qkv, ttsl::SmallVector<uint32_t>{0,0,0,9216}, ttsl::SmallVector<uint32_t>{1,1,1,10240}, step4, dram_inter_);
                qkv.deallocate();

                auto q_raw = ttnn::reshape(q_s, ttnn::Shape({1, 1, NH, HD}));
                auto k_raw = ttnn::reshape(k_s, ttnn::Shape({1, 1, NKV, HD}));
                auto v_raw = ttnn::reshape(v_s, ttnn::Shape({1, 1, NKV, HD}));

                auto qn = ttnn::rms_norm(q_raw, EPS, ly.q_norm, std::nullopt, std::nullopt, dram_inter_, std::nullopt, kc_norm_);
                auto kn = ttnn::rms_norm(k_raw, EPS, ly.k_norm, std::nullopt, std::nullopt, dram_inter_, std::nullopt, kc_norm_);
                q_s.deallocate(); k_s.deallocate();
                auto q_dram = apply_partial_rope(qn, in_cos_, in_sin_, dram_inter_);
                auto k_rot  = apply_partial_rope(kn, in_cos_, in_sin_, dram_inter_);
                qn.deallocate(); kn.deallocate();

                // Update KV cache at in_cur_pos_ (1-row in-place via HEIGHT_SHARDED 1-core L1!)
                MemoryConfig kv_sh_mem(TensorMemoryLayout::HEIGHT_SHARDED, BufferType::L1,
                    ShardSpec(CoreRangeSet(CoreRange({0, 0}, {0, 0})), {32, HD}, ShardOrientation::ROW_MAJOR));
                auto k_sh = ttnn::interleaved_to_sharded(k_rot, kv_sh_mem);
                auto v_sh = ttnn::interleaved_to_sharded(v_raw, kv_sh_mem);
                k_rot.deallocate(); v_s.deallocate();
                ttnn::experimental::paged_update_cache(
                    ly.K_cache, k_sh, {}, in_cur_pos_, false, std::nullopt, 0, std::nullopt, std::nullopt);
                ttnn::experimental::paged_update_cache(
                    ly.V_cache, v_sh, {}, in_cur_pos_, false, std::nullopt, 0, std::nullopt, std::nullopt);
                k_sh.deallocate(); v_sh.deallocate();

                // Fast BF16 sdpa_decode (explicit k_chunk_size=128 keeps static CBs well inside L1!)
                ttnn::operations::transformer::SDPAProgramConfig sdpa_pcfg{
                    .compute_with_storage_grid_size = grid_,
                    .q_chunk_size = 32,
                    .k_chunk_size = 128,
                };
                auto sdpa_out = ttnn::transformer::scaled_dot_product_attention_decode(
                    q_dram, ly.K_cache, ly.V_cache, true, std::nullopt, {}, in_cur_pos_,
                    std::nullopt, 1.0f / 16.0f, std::nullopt, dram_inter_, sdpa_pcfg, kc_sdpa_);
                q_dram.deallocate();

                auto out_flat = ttnn::reshape(sdpa_out, ttnn::Shape({1, 1, 1, D}));
                auto sig_g = ttnn::sigmoid(gate, static_cast<int32_t>(ttnn::operations::unary::VecMode::RC), ttnn::operations::unary::SigmoidMode::ACCURATE, dram_inter_);
                gate.deallocate();
                auto gated = ttnn::multiply(out_flat, sig_g, std::nullopt, dram_inter_);
                sdpa_out.deallocate(); sig_g.deallocate();
                auto gated32 = ttnn::pad(gated, ttsl::SmallVector<std::array<uint32_t, 2>>{{0,0},{0,0},{0,31},{0,0}}, 0.0f);
                gated.deallocate();
                attn_out = ttnn::matmul(gated32, ly.o, false, false, dram_inter_, DataType::BFLOAT16, cfg1d_4096_, std::nullopt, kc_h2_);
                gated32.deallocate();
            }
            auto h_a = ttnn::add(h, attn_out, std::nullopt, dram_inter_);
            if (i > 0) h.deallocate();
            attn_out.deallocate();
            h = h_a;

            // MLP
            auto n2 = ttnn::rms_norm(h, EPS, ly.post_norm, std::nullopt, std::nullopt, l1_inter_, std::nullopt, kc_norm_);
            ttnn::Tensor mlp_out;
            if (ly.is_bfp4_mlp) {
                auto n2_sh = ttnn::interleaved_to_sharded(n2, in0_sh_4096_);
                n2.deallocate();
                auto gu_sh = ttnn::matmul(n2_sh, ly.mlp_gu, false, false, out_sh_24576_, DataType::BFLOAT16, dcfg_gu_, std::nullopt, kc_mlp4);
                n2_sh.deallocate();
                auto gu = ttnn::sharded_to_interleaved(gu_sh, l1_inter_);
                gu_sh.deallocate();
                auto gate = ttnn::slice(gu, ttsl::SmallVector<uint32_t>{0,0,0,0}, ttsl::SmallVector<uint32_t>{1,1,32,M}, step4, l1_inter_);
                auto up   = ttnn::slice(gu, ttsl::SmallVector<uint32_t>{0,0,0,M}, ttsl::SmallVector<uint32_t>{1,1,32,2*M}, step4, l1_inter_);
                gu.deallocate();
                auto sg = ttnn::silu(gate, l1_inter_);
                gate.deallocate();
                auto act = ttnn::multiply(sg, up, std::nullopt, l1_inter_);
                sg.deallocate(); up.deallocate();
                auto act_sh = ttnn::interleaved_to_sharded(act, in0_sh_12288_);
                act.deallocate();
                auto dn_sh = ttnn::matmul(act_sh, ly.mlp_down, false, false, out_sh_4096_, DataType::BFLOAT16, dcfg_dn_, std::nullopt, kc_mlp4);
                act_sh.deallocate();
                mlp_out = ttnn::sharded_to_interleaved(dn_sh, dram_inter_);
                dn_sh.deallocate();
            } else {
                auto gu = ttnn::matmul(n2, ly.mlp_gu, false, false, l1_inter_, DataType::BFLOAT16, cfg1d_mlp_gu_, std::nullopt, kc_h2_);
                n2.deallocate();
                auto gate = ttnn::slice(gu, ttsl::SmallVector<uint32_t>{0,0,0,0}, ttsl::SmallVector<uint32_t>{1,1,32,M}, step4, l1_inter_);
                auto up   = ttnn::slice(gu, ttsl::SmallVector<uint32_t>{0,0,0,M}, ttsl::SmallVector<uint32_t>{1,1,32,2*M}, step4, l1_inter_);
                gu.deallocate();
                auto sg = ttnn::silu(gate, l1_inter_);
                gate.deallocate();
                auto act = ttnn::multiply(sg, up, std::nullopt, l1_inter_);
                sg.deallocate(); up.deallocate();
                mlp_out = ttnn::matmul(act, ly.mlp_down, false, false, dram_inter_, DataType::BFLOAT16, cfg1d_mlp_dn_, std::nullopt, kc_h2_);
                act.deallocate();
            }
            auto h_m = ttnn::add(h, mlp_out, std::nullopt, dram_inter_);
            h.deallocate(); mlp_out.deallocate();
            h = h_m;
        }

        auto h_fin = ttnn::rms_norm(h, EPS, final_norm_, std::nullopt, std::nullopt, l1_inter_, std::nullopt, kc_norm_);

        // 4-chunk 1D-mcast lm_head (2.91 ms!) + argmax + on-card embedding -> copy to in_h_
        std::vector<ttnn::Tensor> parts;
        parts.reserve(4);
        for (int c = 0; c < 4; ++c) {
            auto y = ttnn::matmul(h_fin, lm_head_[c], false, false, dram_inter_, DataType::BFLOAT16, cfg1d_lm_ch_, std::nullopt, kc_h2_);
            parts.push_back(ttnn::slice(y, ttsl::SmallVector<uint32_t>{0,0,0,0}, ttsl::SmallVector<uint32_t>{1,1,1,62080}, step4, dram_inter_));
        }
        auto logits = ttnn::concat(parts, -1, dram_inter_);
        auto rm = ttnn::to_layout(logits, Layout::ROW_MAJOR);
        auto tok_id = ttnn::argmax(rm, -1, false);
        auto emb = ttnn::embedding(ttnn::reshape(tok_id, ttnn::Shape({1, 1})), emb_table_, std::nullopt, Layout::TILE);
        auto emb32 = ttnn::pad(ttnn::reshape(emb, ttnn::Shape({1, 1, 1, D})), ttsl::SmallVector<std::array<uint32_t, 2>>{{0,0},{0,0},{0,31},{0,0}}, 0.0f);
        ttnn::copy(emb32, in_h_);
        return tok_id;
    }

    // Fast hybrid prefill: on-device merged projections + 16-core AVX-512 exact FP32 GDN recurrence + on-device causal SDPA + fill_cache!
    void run_prefill(const std::vector<float>& x_pre, const std::vector<int>& pos3_flat, int T) {
        using namespace tt::tt_metal;
        uint32_t Tp = ((uint32_t(T) + 31) / 32) * 32;
        ttsl::SmallVector<uint32_t> step4{1, 1, 1, 1};
        auto kc_mlp4 = cfg_.bfp4_mlp_lofi ? kc_lofi_ : kc_h2_;

        // Pad x_pre [T, D] -> [1, 1, Tp, D]
        std::vector<float> xp(size_t(Tp) * D, 0.0f);
        std::memcpy(xp.data(), x_pre.data(), size_t(T) * D * sizeof(float));
        ttnn::Tensor h = ttnn::Tensor::from_vector<float>(
            xp, TensorSpec(ttnn::Shape({1, 1, Tp, D}), TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), dram_inter_)), dev_);

        // Build mRoPE cos/sin [1, 1, Tp, 64]
        std::vector<float> cos_pre(size_t(Tp) * ROPE_DIM, 0.0f), sin_pre(size_t(Tp) * ROPE_DIM, 0.0f);
        for (int t = 0; t < T; ++t) {
            rope_tables_1tok(pos3_flat[0 * T + t], pos3_flat[1 * T + t], pos3_flat[2 * T + t],
                             cos_pre.data() + size_t(t) * ROPE_DIM, sin_pre.data() + size_t(t) * ROPE_DIM);
        }
        auto cos_dev = ttnn::Tensor::from_vector<float>(
            cos_pre, TensorSpec(ttnn::Shape({1, 1, Tp, ROPE_DIM}), TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), dram_inter_)), dev_);
        auto sin_dev = ttnn::Tensor::from_vector<float>(
            sin_pre, TensorSpec(ttnn::Shape({1, 1, Tp, ROPE_DIM}), TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), dram_inter_)), dev_);

        // Causal mask [1, 1, Tp, Tp] (mask out future + padded keys >= T!)
        std::vector<float> mask_h(size_t(Tp) * Tp, -1e4f);
        for (uint32_t q = 0; q < Tp; ++q) {
            uint32_t klim = (q < uint32_t(T)) ? (q + 1) : uint32_t(T);
            for (uint32_t k = 0; k < klim; ++k) mask_h[size_t(q) * Tp + k] = 0.0f;
        }
        auto mask_dev = ttnn::Tensor::from_vector<float>(
            mask_h, TensorSpec(ttnn::Shape({1, 1, Tp, Tp}), TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), dram_inter_)), dev_);

        for (uint32_t i = 0; i < N_LAYERS; ++i) {
            auto& ly = layers_[i];
            auto n = ttnn::rms_norm(h, EPS, ly.in_norm, std::nullopt, std::nullopt, dram_inter_, std::nullopt, kc_norm_);

            ttnn::Tensor dh;
            if (!ly.is_attn) {
                auto all_dev = ttnn::matmul(n, ly.in_all, false, false, dram_inter_, DataType::BFLOAT16, std::nullopt, std::nullopt, kc_h2_);
                tt::tt_metal::distributed::Finish(dev_->mesh_command_queue());
                auto all_host = all_dev.cpu().to_vector<float>(); // [Tp, 12544]
                all_dev.deallocate();

                // 16-thread parallel exact FP32 GDN recurrence across all 32 value heads!
                std::vector<float> out_host(size_t(Tp) * D, 0.0f);
                std::vector<float> S_host(size_t(NV) * KD * VD, 0.0f);
                std::vector<float> hist_host(size_t(NV) * 3 * 384, 0.0f);

                const float* cw_raw = ly.conv_w_raw;          // [4, 8192]
                const float* params = ly.gdn_params_host;     // [32, 136]
                constexpr uint32_t STRIDE = 12544;

                auto worker = [&](int h_beg, int h_end) {
                    for (int vh = h_beg; vh < h_end; ++vh) {
                        int kh = vh >> 1;
                        float* Sh = S_host.data() + size_t(vh) * KD * VD;
                        float conv_buf[3][384] = {};
                        float cw[4][384];
                        for (int tap = 0; tap < 4; ++tap) {
                            const float* src = cw_raw + size_t(tap) * 8192;
                            for (int d = 0; d < 128; ++d) {
                                cw[tap][d]       = src[kh * 128 + d];
                                cw[tap][128 + d] = src[2048 + kh * 128 + d];
                                cw[tap][256 + d] = src[4096 + vh * 128 + d];
                            }
                        }
                        float exp_Alog = params[vh * 136 + 0];
                        float dt_bias  = params[vh * 136 + 1];
                        const float* nw = params + vh * 136 + 2;

                        for (int t = 0; t < T; ++t) {
                            const float* row = all_host.data() + size_t(t) * STRIDE;
                            float cur[384];
                            for (int d = 0; d < 128; ++d) {
                                cur[d]       = row[kh * 128 + d];
                                cur[128 + d] = row[2048 + kh * 128 + d];
                                cur[256 + d] = row[4096 + vh * 128 + d];
                            }
                            float act[384];
                            for (int d = 0; d < 384; ++d) {
                                float acc = conv_buf[0][d] * cw[0][d] + conv_buf[1][d] * cw[1][d]
                                          + conv_buf[2][d] * cw[2][d] + cur[d] * cw[3][d];
                                act[d] = acc / (1.0f + std::exp(-acc));
                            }
                            std::memcpy(conv_buf[0], conv_buf[1], 384 * sizeof(float));
                            std::memcpy(conv_buf[1], conv_buf[2], 384 * sizeof(float));
                            std::memcpy(conv_buf[2], cur,         384 * sizeof(float));

                            float q[128], k[128], v[128];
                            float qsq = 0.0f, ksq = 0.0f;
                            for (int d = 0; d < 128; ++d) {
                                qsq += act[d] * act[d];
                                ksq += act[128 + d] * act[128 + d];
                                v[d] = act[256 + d];
                            }
                            float qinv = (1.0f / std::sqrt(qsq + 1e-6f)) * 0.08838834764831845f;
                            float kinv = 1.0f / std::sqrt(ksq + 1e-6f);
                            for (int d = 0; d < 128; ++d) {
                                q[d] = act[d] * qinv;
                                k[d] = act[128 + d] * kinv;
                            }

                            float b_val = row[12288 + vh];
                            float a_val = row[12320 + vh];
                            float xsp = a_val + dt_bias;
                            float sp = (xsp > 0.0f ? xsp : 0.0f) + std::log1p(std::exp(-std::abs(xsp)));
                            float decay = std::exp(-exp_Alog * sp);
                            float beta  = 1.0f / (1.0f + std::exp(-b_val));

                            // Exact recurrence: S = decay * S; kv = k @ S; delta = beta * (v - kv); S += k^T @ delta; out = q @ S
                            float kv[128] = {};
                            for (int r = 0; r < 128; ++r) {
                                float* Sr = Sh + r * 128;
                                float kr = k[r];
                                for (int c = 0; c < 128; ++c) {
                                    float s_dec = Sr[c] * decay;
                                    Sr[c] = s_dec;
                                    kv[c] += kr * s_dec;
                                }
                            }
                            float delta[128];
                            for (int c = 0; c < 128; ++c) delta[c] = beta * (v[c] - kv[c]);
                            float ovec[128] = {};
                            for (int r = 0; r < 128; ++r) {
                                float* Sr = Sh + r * 128;
                                float kr = k[r];
                                float qr = q[r];
                                for (int c = 0; c < 128; ++c) {
                                    float s_new = Sr[c] + kr * delta[c];
                                    Sr[c] = s_new;
                                    ovec[c] += qr * s_new;
                                }
                            }
                            // Gated RMSNorm
                            float osq = 0.0f;
                            for (int c = 0; c < 128; ++c) osq += ovec[c] * ovec[c];
                            float oinv = 1.0f / std::sqrt(osq / 128.0f + EPS);
                            const float* zrow = row + 8192 + vh * 128;
                            float* dst = out_host.data() + size_t(t) * D + vh * 128;
                            for (int c = 0; c < 128; ++c) {
                                float zv = zrow[c];
                                float sz = zv / (1.0f + std::exp(-zv));
                                dst[c] = ovec[c] * oinv * nw[c] * sz;
                            }
                        }
                        // Save final 3-tap conv_hist for decode
                        std::memcpy(hist_host.data() + size_t(vh) * 3 * 384, conv_buf, 3 * 384 * sizeof(float));
                    }
                };
                // Run across 16 threads (2 heads per thread!)
                std::vector<std::thread> ths;
                ths.reserve(16);
                for (int ti = 0; ti < 16; ++ti) ths.emplace_back(worker, ti * 2, ti * 2 + 2);
                for (auto& th : ths) th.join();

                // Upload persistent S & conv_hist directly into decode tensors!
                write_f32_to_dev(S_host, ly.S);
                write_f32_to_dev(hist_host, ly.conv_hist);

                auto out_dev = ttnn::Tensor::from_vector<float>(
                    out_host, TensorSpec(ttnn::Shape({1, 1, Tp, D}), TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), dram_inter_)), dev_);
                dh = ttnn::matmul(out_dev, ly.out, false, false, dram_inter_, DataType::BFLOAT16, std::nullopt, std::nullopt, kc_h2_);
                out_dev.deallocate();
            } else {
                // Full attention prefill 100% on device!
                auto qkv = ttnn::matmul(n, ly.qkv, false, false, dram_inter_, DataType::BFLOAT16, std::nullopt, std::nullopt, kc_h2_);
                auto q_f = ttnn::slice(qkv, ttsl::SmallVector<uint32_t>{0,0,0,0},    ttsl::SmallVector<uint32_t>{1,1,Tp,4096},  step4, dram_inter_);
                auto g_f = ttnn::slice(qkv, ttsl::SmallVector<uint32_t>{0,0,0,4096}, ttsl::SmallVector<uint32_t>{1,1,Tp,8192},  step4, dram_inter_);
                auto k_f = ttnn::slice(qkv, ttsl::SmallVector<uint32_t>{0,0,0,8192}, ttsl::SmallVector<uint32_t>{1,1,Tp,9216},  step4, dram_inter_);
                auto v_f = ttnn::slice(qkv, ttsl::SmallVector<uint32_t>{0,0,0,9216}, ttsl::SmallVector<uint32_t>{1,1,Tp,10240}, step4, dram_inter_);
                qkv.deallocate();

                auto q_b = ttnn::permute(ttnn::reshape(q_f, ttnn::Shape({1, Tp, NH, HD})),  ttsl::SmallVector<int64_t>{0, 2, 1, 3});
                auto k_b = ttnn::permute(ttnn::reshape(k_f, ttnn::Shape({1, Tp, NKV, HD})), ttsl::SmallVector<int64_t>{0, 2, 1, 3});
                auto v_b = ttnn::permute(ttnn::reshape(v_f, ttnn::Shape({1, Tp, NKV, HD})), ttsl::SmallVector<int64_t>{0, 2, 1, 3});
                q_f.deallocate(); k_f.deallocate(); v_f.deallocate();

                auto qn = ttnn::rms_norm(q_b, EPS, ly.q_norm, std::nullopt, std::nullopt, dram_inter_, std::nullopt, kc_norm_);
                auto kn = ttnn::rms_norm(k_b, EPS, ly.k_norm, std::nullopt, std::nullopt, dram_inter_, std::nullopt, kc_norm_);
                q_b.deallocate(); k_b.deallocate();

                auto q_rot = apply_partial_rope(qn, cos_dev, sin_dev, dram_inter_);
                auto k_rot = apply_partial_rope(kn, cos_dev, sin_dev, dram_inter_);
                qn.deallocate(); kn.deallocate();

                // Populate persistent KV cache directly on device!
                ttnn::fill_cache(ly.K_cache, k_rot, 0, 0);
                ttnn::fill_cache(ly.V_cache, v_b, 0, 0);

                auto sdpa_o = ttnn::transformer::scaled_dot_product_attention(
                    q_rot, k_rot, v_b, mask_dev, false, 1.0f / 16.0f, std::nullopt, dram_inter_, std::nullopt, kc_sdpa_);
                q_rot.deallocate(); k_rot.deallocate(); v_b.deallocate();

                auto o_perm = ttnn::permute(sdpa_o, ttsl::SmallVector<int64_t>{0, 2, 1, 3});
                sdpa_o.deallocate();
                auto o_flat = ttnn::reshape(o_perm, ttnn::Shape({1, 1, Tp, D}));
                auto gated = ttnn::multiply(o_flat, ttnn::sigmoid(g_f, static_cast<int32_t>(ttnn::operations::unary::VecMode::RC), ttnn::operations::unary::SigmoidMode::ACCURATE, dram_inter_), std::nullopt, dram_inter_);
                o_perm.deallocate(); g_f.deallocate();
                dh = ttnn::matmul(gated, ly.o, false, false, dram_inter_, DataType::BFLOAT16, std::nullopt, std::nullopt, kc_h2_);
                gated.deallocate();
            }
            n.deallocate();
            auto h_mid = ttnn::add(h, dh, std::nullopt, dram_inter_);
            h.deallocate(); dh.deallocate();
            h = h_mid;

            // Skip last layer's MLP during prefill (feeds no state!)
            if (i + 1 < N_LAYERS) {
                auto n2 = ttnn::rms_norm(h, EPS, ly.post_norm, std::nullopt, std::nullopt, dram_inter_, std::nullopt, kc_norm_);
                ttnn::Tensor gu, mlp;
                if (ly.is_bfp4_mlp) {
                    auto w_gu_int = mlp4_src_->load_device("l" + std::to_string(i) + ".mlp.gu", dev_, MemKind::DRAM_INTERLEAVED);
                    gu = ttnn::matmul(n2, w_gu_int, false, false, dram_inter_, DataType::BFLOAT16, std::nullopt, std::nullopt, kc_mlp4);
                    w_gu_int.deallocate();
                } else {
                    gu = ttnn::matmul(n2, ly.mlp_gu, false, false, dram_inter_, DataType::BFLOAT16, std::nullopt, std::nullopt, kc_h2_);
                }
                n2.deallocate();
                auto gate = ttnn::slice(gu, ttsl::SmallVector<uint32_t>{0,0,0,0}, ttsl::SmallVector<uint32_t>{1,1,Tp,M},   step4, dram_inter_);
                auto up   = ttnn::slice(gu, ttsl::SmallVector<uint32_t>{0,0,0,M}, ttsl::SmallVector<uint32_t>{1,1,Tp,2*M}, step4, dram_inter_);
                gu.deallocate();
                auto sg = ttnn::silu(gate, dram_inter_);
                gate.deallocate();
                auto act = ttnn::multiply(sg, up, std::nullopt, dram_inter_);
                sg.deallocate(); up.deallocate();
                if (ly.is_bfp4_mlp) {
                    auto w_dn_int = mlp4_src_->load_device("l" + std::to_string(i) + ".mlp.down", dev_, MemKind::DRAM_INTERLEAVED);
                    mlp = ttnn::matmul(act, w_dn_int, false, false, dram_inter_, DataType::BFLOAT16, std::nullopt, std::nullopt, kc_mlp4);
                    w_dn_int.deallocate();
                } else {
                    mlp = ttnn::matmul(act, ly.mlp_down, false, false, dram_inter_, DataType::BFLOAT16, std::nullopt, std::nullopt, kc_h2_);
                }
                act.deallocate();
                auto h_next = ttnn::add(h, mlp, std::nullopt, dram_inter_);
                h.deallocate(); mlp.deallocate();
                h = h_next;
            }
        }
        h.deallocate();
        cos_dev.deallocate();
        sin_dev.deallocate();
        mask_dev.deallocate();
        tt::tt_metal::distributed::Finish(dev_->mesh_command_queue());
    }

    std::pair<std::string, PupMetrics> upsample_internal(
        const std::string& prompt,
        const std::vector<std::vector<float>>& vis_embeds,
        const std::vector<std::pair<int, int>>& vis_grids,
        int max_new_tokens) {
        auto t_all0 = std::chrono::steady_clock::now();
        bool has_refs = !vis_embeds.empty();
        const std::string& sys_txt = has_refs ? sys_i2i_ : sys_t2i_;
        std::string user_txt;
        for (size_t i = 0; i < vis_grids.size(); ++i) {
            user_txt += "<|vision_start|>";
            int n_vis = vis_grids[i].first * vis_grids[i].second;
            for (int k = 0; k < n_vis; ++k) user_txt += "<|image_pad|>";
            user_txt += "<|vision_end|>";
        }
        user_txt += prompt;

        std::string full_text =
            "<|im_start|>system\n" + sys_txt + "<|im_end|>\n"
            "<|im_start|>user\n" + user_txt + "<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n";

        auto ids = tok_.encode(full_text);
        int n_tok = static_cast<int>(ids.size());
        if (n_tok + max_new_tokens > int(cfg_.tcap)) {
            max_new_tokens = std::max(16, int(cfg_.tcap) - n_tok);
        }

        // Build input embeddings [n_tok, D] and 3D mRoPE positions [3, n_tok]
        std::vector<float> x_all(size_t(n_tok) * D);
        for (int i = 0; i < n_tok; ++i) lookup_embed_f32(ids[i], x_all.data() + size_t(i) * D);

        std::vector<int> pos3(3 * n_tok, 0);
        int img_idx = 0, pos_cursor = 0, idx = 0;
        while (idx < n_tok) {
            if (ids[idx] == IMG_PAD_ID && img_idx < int(vis_embeds.size())) {
                int mh = vis_grids[img_idx].first, mw = vis_grids[img_idx].second;
                int n_vis = mh * mw;
                std::memcpy(x_all.data() + size_t(idx) * D, vis_embeds[img_idx].data(), size_t(n_vis) * D * sizeof(float));
                for (int r = 0; r < mh; ++r) {
                    for (int c = 0; c < mw; ++c) {
                        int p = idx + r * mw + c;
                        pos3[0 * n_tok + p] = pos_cursor;
                        pos3[1 * n_tok + p] = pos_cursor + r;
                        pos3[2 * n_tok + p] = pos_cursor + c;
                    }
                }
                pos_cursor += std::max(mh, mw);
                idx += n_vis;
                img_idx++;
            } else {
                pos3[0 * n_tok + idx] = pos_cursor;
                pos3[1 * n_tok + idx] = pos_cursor;
                pos3[2 * n_tok + idx] = pos_cursor;
                pos_cursor++;
                idx++;
            }
        }

        // Prefill tokens 0 .. n_tok - 2
        int T_pre = n_tok - 1;
        std::vector<float> x_pre(x_all.begin(), x_all.begin() + size_t(T_pre) * D);
        std::vector<int> pos3_pre(3 * T_pre);
        for (int a = 0; a < 3; ++a)
            std::memcpy(pos3_pre.data() + a * T_pre, pos3.data() + a * n_tok, size_t(T_pre) * sizeof(int));

        release_trace();
        auto t_pre0 = std::chrono::steady_clock::now();
        run_prefill(x_pre, pos3_pre, T_pre);
        double prefill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pre0).count();

        // Prepare first decode token (token n_tok - 1)
        std::vector<float> h32(32 * D, 0.0f);
        std::memcpy(h32.data(), x_all.data() + size_t(n_tok - 1) * D, D * sizeof(float));
        write_f32_to_dev(h32, in_h_);

        int cur_pos = n_tok - 1;
        int cur_p0 = pos3[0 * n_tok + (n_tok - 1)];
        int cur_p1 = pos3[1 * n_tok + (n_tok - 1)];
        int cur_p2 = pos3[2 * n_tok + (n_tok - 1)];
        int next_mrope = pos_cursor;

        // Ensure persistent decode trace is compiled and captured ONCE!
        if (!decode_tid_.has_value()) {
            // Step 0 runs eager to warm all programs, then capture trace ahead of step 1!
            // Note: we write step 0 inputs, run eager, read token 0, then capture trace on a dummy state?
            // WAIT: trace capture does NOT execute on silicon (records commands only!), so state is untouched by capture!
        }

        if (!gdn_out_buf_) gdn_out_buf_ = make_zeros_dev({1, 1, 32, D}, tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, l1_inter_);
        auto t_dec0 = std::chrono::steady_clock::now();
        std::vector<int> gen_ids;
        std::vector<double> step_ms;
        std::string stopped = "max_new";

        std::vector<float> cos64(ROPE_DIM), sin64(ROPE_DIM);

        for (int step = 0; step < max_new_tokens; ++step) {
            auto ts0 = std::chrono::steady_clock::now();
            rope_tables_1tok(cur_p0, cur_p1, cur_p2, cos64.data(), sin64.data());
            write_f32_to_dev(cos64, in_cos_);
            write_f32_to_dev(sin64, in_sin_);
            write_i32_to_dev(cur_pos, in_cur_pos_);

            ttnn::Tensor id_t;
            if (!decode_tid_.has_value()) {
                if (!decode_warmed_) {
                    // First call ever: run step 0 eager to populate kernel cache, then capture trace for steps >= 1!
                    id_t = decode_step_graph();
                    tt::tt_metal::distributed::Finish(dev_->mesh_command_queue());
                    decode_warmed_ = true;
                    auto tid = ttnn::operations::trace::begin_trace_capture(dev_, ttnn::QueueId(0));
                    try {
                        trace_out_id_ = decode_step_graph();
                    } catch (...) {
                        ttnn::operations::trace::end_trace_capture(dev_, tid, ttnn::QueueId(0));
                        ttnn::operations::trace::release_trace(dev_, tid);
                        throw;
                    }
                    ttnn::operations::trace::end_trace_capture(dev_, tid, ttnn::QueueId(0));
                    decode_tid_ = tid;
                } else {
                    // Kernel cache already warm: capture trace immediately (~50ms) and execute step 0 via trace!
                    auto tid = ttnn::operations::trace::begin_trace_capture(dev_, ttnn::QueueId(0));
                    try {
                        trace_out_id_ = decode_step_graph();
                    } catch (...) {
                        ttnn::operations::trace::end_trace_capture(dev_, tid, ttnn::QueueId(0));
                        ttnn::operations::trace::release_trace(dev_, tid);
                        throw;
                    }
                    ttnn::operations::trace::end_trace_capture(dev_, tid, ttnn::QueueId(0));
                    decode_tid_ = tid;
                    ttnn::operations::trace::execute_trace(dev_, *decode_tid_, ttnn::QueueId(0), false);
                    id_t = *trace_out_id_;
                }
            } else {
                ttnn::operations::trace::execute_trace(dev_, *decode_tid_, ttnn::QueueId(0), false);
                id_t = *trace_out_id_;
            }

            // Read 4-byte token ID back (argmax returns uint32_t!)
            auto id_vec = id_t.cpu().to_vector<uint32_t>();
            int tok = static_cast<int>(id_vec[0]);
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            if (step > 0) step_ms.push_back(ms);

            if (tok == EOS_1 || tok == EOS_2) {
                stopped = "eos";
                break;
            }
            gen_ids.push_back(tok);

            cur_pos++;
            cur_p0 = cur_p1 = cur_p2 = next_mrope++;
            if (cur_pos >= int(cfg_.tcap)) {
                stopped = "tcap";
                break;
            }
        }
        double decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
        double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all0).count();

        std::string caption = tok_.decode(gen_ids, true);
        // Trim leading/trailing whitespace
        size_t s0 = caption.find_first_not_of(" \t\r\n");
        size_t s1 = caption.find_last_not_of(" \t\r\n");
        if (s0 != std::string::npos) caption = caption.substr(s0, s1 - s0 + 1);

        PupMetrics m;
        m.prefill_s = prefill_s;
        m.decode_s = decode_s;
        m.total_s = total_s;
        if (!step_ms.empty()) {
            std::sort(step_ms.begin(), step_ms.end());
            m.median_ms_tok = step_ms[step_ms.size() / 2];
        }
        m.in_tokens = n_tok;
        m.out_tokens = static_cast<int>(gen_ids.size());
        m.stopped = stopped;
        m.token_ids = std::move(gen_ids);
        return {caption, m};
    }

    // --- 27L ViT implementation ---
    void load_vit(const std::string& path) {
        vit_r_ = std::make_unique<Ttf3Reader>(path);
        vit_patch_w_ = vit_r_->host_span<float>("patch_w").first;
        vit_patch_b_ = vit_r_->host_span<float>("patch_b").first;
        vit_pos_emb_ = vit_r_->host_span<float>("pos_embed").first;
        vit_blocks_.resize(27);
        for (int i = 0; i < 27; ++i) {
            std::string p = "b" + std::to_string(i) + ".";
            auto& b = vit_blocks_[i];
            b.n1_w = vit_r_->load_device(p + "n1_w", dev_);
            b.n1_b = vit_r_->load_device(p + "n1_b", dev_);
            b.n2_w = vit_r_->load_device(p + "n2_w", dev_);
            b.n2_b = vit_r_->load_device(p + "n2_b", dev_);
            b.qkv_w = vit_r_->load_device(p + "qkv_w", dev_);
            b.qkv_b = vit_r_->load_device(p + "qkv_b", dev_);
            b.proj_w = vit_r_->load_device(p + "proj_w", dev_);
            b.proj_b = vit_r_->load_device(p + "proj_b", dev_);
            b.fc1_w = vit_r_->load_device(p + "fc1_w", dev_);
            b.fc1_b = vit_r_->load_device(p + "fc1_b", dev_);
            b.fc2_w = vit_r_->load_device(p + "fc2_w", dev_);
            b.fc2_b = vit_r_->load_device(p + "fc2_b", dev_);
        }
        vit_m_nw_ = vit_r_->load_device("m_n_w", dev_);
        vit_m_nb_ = vit_r_->load_device("m_n_b", dev_);
        vit_m_fc1_w_ = vit_r_->load_device("m_fc1_w", dev_);
        vit_m_fc1_b_ = vit_r_->load_device("m_fc1_b", dev_);
        vit_m_fc2_w_ = vit_r_->load_device("m_fc2_w", dev_);
        vit_m_fc2_b_ = vit_r_->load_device("m_fc2_b", dev_);
    }

    std::tuple<std::vector<float>, int, int> encode_vit_image(const uint8_t* rgb, int w, int h, int max_area) const {
        using namespace tt::tt_metal;
        // Fit dims to multiple of 32 (patch 16 * merge 2)
        double area = std::max(1.0, double(w) * double(h));
        double scale = std::sqrt(std::min(area, double(max_area)) / area);
        int rw = std::max(32, int(std::round(w * scale / 32.0)) * 32);
        int rh = std::max(32, int(std::round(h * scale / 32.0)) * 32);

        // Bilinear resize RGB -> float [-1, 1] ((px/255 - 0.5) / 0.5)
        std::vector<float> img(size_t(3) * rh * rw);
        for (int y = 0; y < rh; ++y) {
            float fy = (y + 0.5f) * float(h) / float(rh) - 0.5f;
            int y0 = std::clamp(int(std::floor(fy)), 0, h - 1);
            int y1 = std::min(y0 + 1, h - 1);
            float wy = fy - std::floor(fy);
            for (int x = 0; x < rw; ++x) {
                float fx = (x + 0.5f) * float(w) / float(rw) - 0.5f;
                int x0 = std::clamp(int(std::floor(fx)), 0, w - 1);
                int x1 = std::min(x0 + 1, w - 1);
                float wx = fx - std::floor(fx);
                for (int c = 0; c < 3; ++c) {
                    float v00 = rgb[(y0 * w + x0) * 3 + c];
                    float v01 = rgb[(y0 * w + x1) * 3 + c];
                    float v10 = rgb[(y1 * w + x0) * 3 + c];
                    float v11 = rgb[(y1 * w + x1) * 3 + c];
                    float v = (v00 * (1 - wx) + v01 * wx) * (1 - wy) + (v10 * (1 - wx) + v11 * wx) * wy;
                    img[(c * rh + y) * rw + x] = (v / 255.0f - 0.5f) / 0.5f;
                }
            }
        }
        int gh = rh / 16, gw = rw / 16;
        int mh = gh / 2, mw = gw / 2;
        int S = gh * gw;
        constexpr int VD_H = 1152;
        constexpr int NHEAD = 16;
        constexpr int VHD = 72; // 1152 / 16 (pad to 96 for tile SDPA? Wait: check bench_card0_vae_and_vit.py!)

        // Build patch tokens [S, 1536] -> matmul patch_w [1152, 1536] + patch_b + bilinear pos_embed
        std::vector<float> x_host(size_t(S) * VD_H, 0.0f);
        for (int mr = 0; mr < mh; ++mr) {
            for (int mc = 0; mc < mw; ++mc) {
                for (int ir = 0; ir < 2; ++ir) {
                    for (int ic = 0; ic < 2; ++ic) {
                        int tok = ((mr * mw + mc) * 2 + ir) * 2 + ic;
                        int py0 = (mr * 2 + ir) * 16;
                        int px0 = (mc * 2 + ic) * 16;
                        float patch[1536];
                        int idx = 0;
                        for (int c = 0; c < 3; ++c)
                            for (int tf = 0; tf < 2; ++tf)
                                for (int dy = 0; dy < 16; ++dy)
                                    for (int dx = 0; dx < 16; ++dx)
                                        patch[idx++] = img[(c * rh + py0 + dy) * rw + (px0 + dx)];

                        // Bilinear pos_embed from 48x48 base grid
                        float gy = ((mr * 2 + ir) + 0.5f) * 48.0f / float(gh) - 0.5f;
                        float gx = ((mc * 2 + ic) + 0.5f) * 48.0f / float(gw) - 0.5f;
                        int gy0 = std::clamp(int(std::floor(gy)), 0, 47), gy1 = std::min(gy0 + 1, 47);
                        int gx0 = std::clamp(int(std::floor(gx)), 0, 47), gx1 = std::min(gx0 + 1, 47);
                        float wy = gy - std::floor(gy), wx = gx - std::floor(gx);
                        const float* p00 = vit_pos_emb_ + (gy0 * 48 + gx0) * VD_H;
                        const float* p01 = vit_pos_emb_ + (gy0 * 48 + gx1) * VD_H;
                        const float* p10 = vit_pos_emb_ + (gy1 * 48 + gx0) * VD_H;
                        const float* p11 = vit_pos_emb_ + (gy1 * 48 + gx1) * VD_H;

                        float* out_t = x_host.data() + size_t(tok) * VD_H;
                        for (int d = 0; d < VD_H; ++d) {
                            const float* wrow = vit_patch_w_ + size_t(d) * 1536;
                            float sum = vit_patch_b_[d];
                            for (int k = 0; k < 1536; ++k) sum += patch[k] * wrow[k];
                            float pe = (p00[d] * (1 - wx) + p01[d] * wx) * (1 - wy) + (p10[d] * (1 - wx) + p11[d] * wx) * wy;
                            out_t[d] = sum + pe;
                        }
                    }
                }
            }
        }

        // Run 27 ViT blocks on device!
        uint32_t Sp = ((uint32_t(S) + 31) / 32) * 32;
        if (Sp > uint32_t(S)) x_host.resize(size_t(Sp) * VD_H, 0.0f);
        auto x = ttnn::Tensor::from_vector<float>(
            x_host, TensorSpec(ttnn::Shape({1, 1, Sp, VD_H}), TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), dram_inter_)), dev_);

        // 2D Vision RoPE [1, 1, Sp, 72] -> padded to 96? Standard Qwen3.5 ViT head_dim = 72!
        // Compute ViT 2D RoPE cos/sin [Sp, 72]
        std::vector<float> vcos(size_t(Sp) * 72, 1.0f), vsin(size_t(Sp) * 72, 0.0f);
        float inv18[18];
        for (int i = 0; i < 18; ++i) inv18[i] = 1.0f / std::pow(10000.0f, float(2 * i) / 36.0f);
        for (int mr = 0; mr < mh; ++mr) {
            for (int mc = 0; mc < mw; ++mc) {
                for (int ir = 0; ir < 2; ++ir) {
                    for (int ic = 0; ic < 2; ++ic) {
                        int tok = ((mr * mw + mc) * 2 + ir) * 2 + ic;
                        int r = mr * 2 + ir, c = mc * 2 + ic;
                        for (int i = 0; i < 18; ++i) {
                            float ar = float(r) * inv18[i], ac = float(c) * inv18[i];
                            vcos[tok * 72 + i]      = vcos[tok * 72 + 36 + i] = std::cos(ar);
                            vsin[tok * 72 + i]      = vsin[tok * 72 + 36 + i] = std::sin(ar);
                            vcos[tok * 72 + 18 + i] = vcos[tok * 72 + 54 + i] = std::cos(ac);
                            vsin[tok * 72 + 18 + i] = vsin[tok * 72 + 54 + i] = std::sin(ac);
                        }
                    }
                }
            }
        }
        // Pad 72 -> 96 for tile-aligned SDPA on device!
        std::vector<float> vcos96(size_t(Sp) * 96, 1.0f), vsin96(size_t(Sp) * 96, 0.0f);
        for (uint32_t t = 0; t < Sp; ++t) {
            std::memcpy(vcos96.data() + t * 96, vcos.data() + t * 72, 72 * sizeof(float));
            std::memcpy(vsin96.data() + t * 96, vsin.data() + t * 72, 72 * sizeof(float));
        }
        auto cos_d = ttnn::Tensor::from_vector<float>(vcos96, TensorSpec(ttnn::Shape({1, 1, Sp, 96}), TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), dram_inter_)), dev_);
        auto sin_d = ttnn::Tensor::from_vector<float>(vsin96, TensorSpec(ttnn::Shape({1, 1, Sp, 96}), TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), dram_inter_)), dev_);
        ttsl::SmallVector<uint32_t> step4{1, 1, 1, 1};

        for (int i = 0; i < 27; ++i) {
            const auto& b = vit_blocks_[i];
            auto n1 = ttnn::layer_norm(x, 1e-6f, b.n1_w, b.n1_b, std::nullopt, dram_inter_, std::nullopt, kc_norm_);
            auto qkv = ttnn::add(ttnn::matmul(n1, b.qkv_w, false, false, dram_inter_, DataType::BFLOAT16, std::nullopt, std::nullopt, kc_h2_), b.qkv_b, std::nullopt, dram_inter_);
            n1.deallocate();
            // qkv [1, 1, Sp, 3456] -> RM reshape [1, Sp, 3, 16, 72] -> pad 72->96 -> SDPA!
            auto qkv_rm = ttnn::to_layout(qkv, Layout::ROW_MAJOR);
            qkv.deallocate();
            auto q_rm = ttnn::pad(ttnn::permute(ttnn::reshape(ttnn::slice(qkv_rm, ttsl::SmallVector<uint32_t>{0,0,0,0},    ttsl::SmallVector<uint32_t>{1,1,Sp,1152}, step4), ttnn::Shape({1, Sp, 16, 72})), ttsl::SmallVector<int64_t>{0,2,1,3}), ttsl::SmallVector<std::array<uint32_t, 2>>{{0,0},{0,0},{0,0},{0,24}}, 0.0f);
            auto k_rm = ttnn::pad(ttnn::permute(ttnn::reshape(ttnn::slice(qkv_rm, ttsl::SmallVector<uint32_t>{0,0,0,1152}, ttsl::SmallVector<uint32_t>{1,1,Sp,2304}, step4), ttnn::Shape({1, Sp, 16, 72})), ttsl::SmallVector<int64_t>{0,2,1,3}), ttsl::SmallVector<std::array<uint32_t, 2>>{{0,0},{0,0},{0,0},{0,24}}, 0.0f);
            auto v_rm = ttnn::pad(ttnn::permute(ttnn::reshape(ttnn::slice(qkv_rm, ttsl::SmallVector<uint32_t>{0,0,0,2304}, ttsl::SmallVector<uint32_t>{1,1,Sp,3456}, step4), ttnn::Shape({1, Sp, 16, 72})), ttsl::SmallVector<int64_t>{0,2,1,3}), ttsl::SmallVector<std::array<uint32_t, 2>>{{0,0},{0,0},{0,0},{0,24}}, 0.0f);
            qkv_rm.deallocate();
            auto apply_vrope = [&](const ttnn::Tensor& trm) {
                auto x1 = ttnn::slice(trm, ttsl::SmallVector<uint32_t>{0,0,0,0},  ttsl::SmallVector<uint32_t>{1,16,Sp,36}, step4);
                auto x2 = ttnn::slice(trm, ttsl::SmallVector<uint32_t>{0,0,0,36}, ttsl::SmallVector<uint32_t>{1,16,Sp,72}, step4);
                auto pad24 = ttnn::slice(trm, ttsl::SmallVector<uint32_t>{0,0,0,72}, ttsl::SmallVector<uint32_t>{1,16,Sp,96}, step4);
                auto tt_x = ttnn::to_layout(trm, Layout::TILE);
                auto rot_rm = ttnn::concat(std::vector<ttnn::Tensor>{ttnn::neg(x2), x1, pad24}, -1);
                auto tt_rot = ttnn::to_layout(rot_rm, Layout::TILE);
                return ttnn::add(ttnn::multiply(tt_x, cos_d), ttnn::multiply(tt_rot, sin_d));
            };
            auto qt = apply_vrope(q_rm);
            auto kt = apply_vrope(k_rm);
            auto vt = ttnn::to_layout(v_rm, Layout::TILE);
            q_rm.deallocate(); k_rm.deallocate(); v_rm.deallocate();

            auto ao = ttnn::transformer::scaled_dot_product_attention(qt, kt, vt, std::nullopt, false, 1.0f / std::sqrt(72.0f), std::nullopt, dram_inter_, std::nullopt, kc_sdpa_);
            qt.deallocate(); kt.deallocate(); vt.deallocate();
            auto ao_rm = ttnn::to_layout(ao, Layout::ROW_MAJOR);
            ao.deallocate();
            auto ao_72 = ttnn::slice(ao_rm, ttsl::SmallVector<uint32_t>{0,0,0,0}, ttsl::SmallVector<uint32_t>{1,16,Sp,72}, step4);
            ao_rm.deallocate();
            auto ao_flat = ttnn::to_layout(ttnn::reshape(ttnn::permute(ao_72, ttsl::SmallVector<int64_t>{0,2,1,3}), ttnn::Shape({1, 1, Sp, 1152})), Layout::TILE);
            ao_72.deallocate();
            auto proj = ttnn::add(ttnn::matmul(ao_flat, b.proj_w, false, false, dram_inter_, DataType::BFLOAT16, std::nullopt, std::nullopt, kc_h2_), b.proj_b, std::nullopt, dram_inter_);
            ao_flat.deallocate();
            auto x1 = ttnn::add(x, proj, std::nullopt, dram_inter_);
            x.deallocate(); proj.deallocate();
            x = x1;

            auto n2 = ttnn::layer_norm(x, 1e-6f, b.n2_w, b.n2_b, std::nullopt, dram_inter_, std::nullopt, kc_norm_);
            auto h1 = ttnn::add(ttnn::matmul(n2, b.fc1_w, false, false, dram_inter_, DataType::BFLOAT16, std::nullopt, std::nullopt, kc_h2_), b.fc1_b, std::nullopt, dram_inter_);
            n2.deallocate();
            auto g1 = ttnn::gelu(h1, true, dram_inter_); // tanh approx matching gelu_pytorch_tanh
            h1.deallocate();
            auto h2 = ttnn::add(ttnn::matmul(g1, b.fc2_w, false, false, dram_inter_, DataType::BFLOAT16, std::nullopt, std::nullopt, kc_h2_), b.fc2_b, std::nullopt, dram_inter_);
            g1.deallocate();
            auto x2 = ttnn::add(x, h2, std::nullopt, dram_inter_);
            x.deallocate(); h2.deallocate();
            x = x2;
        }
        cos_d.deallocate(); sin_d.deallocate();

        // Merger: norm -> reshape [1, 1, mh*mw, 4608] -> fc1 -> gelu -> fc2 -> [mh*mw, 4096]
        auto mn = ttnn::layer_norm(x, 1e-6f, vit_m_nw_, vit_m_nb_, std::nullopt, dram_inter_, std::nullopt, kc_norm_);
        x.deallocate();
        auto mn_rm = ttnn::to_layout(mn, Layout::ROW_MAJOR);
        mn.deallocate();
        auto mn_s = ttnn::slice(mn_rm, ttsl::SmallVector<uint32_t>{0,0,0,0}, ttsl::SmallVector<uint32_t>{1,1,uint32_t(S),1152}, step4);
        mn_rm.deallocate();
        auto m_in = ttnn::to_layout(ttnn::reshape(mn_s, ttnn::Shape({1, 1, uint32_t(mh * mw), 4608})), Layout::TILE);
        mn_s.deallocate();
        auto mf1 = ttnn::add(ttnn::matmul(m_in, vit_m_fc1_w_, false, false, dram_inter_, DataType::BFLOAT16, std::nullopt, std::nullopt, kc_h2_), vit_m_fc1_b_, std::nullopt, dram_inter_);
        m_in.deallocate();
        auto mg1 = ttnn::gelu(mf1, false, dram_inter_);
        mf1.deallocate();
        auto mf2 = ttnn::add(ttnn::matmul(mg1, vit_m_fc2_w_, false, false, dram_inter_, DataType::BFLOAT16, std::nullopt, std::nullopt, kc_h2_), vit_m_fc2_b_, std::nullopt, dram_inter_);
        mg1.deallocate();
        tt::tt_metal::distributed::Finish(dev_->mesh_command_queue());
        auto out_vec = mf2.cpu().to_vector<float>();
        mf2.deallocate();
        out_vec.resize(size_t(mh * mw) * D);
        return {std::move(out_vec), mh, mw};
    }

    tt::tt_metal::distributed::MeshDevice* dev_;
    PupConfig cfg_;
    tt::tt_metal::CoreCoord grid_;
    tt::tt_metal::MemoryConfig l1_inter_, dram_inter_;
    ttnn::DeviceComputeKernelConfig kc_h2_, kc_lofi_, kc_sdpa_, kc_norm_;
    ttnn::operations::matmul::MatmulMultiCoreReuseMultiCast1DProgramConfig cfg1d_in_all_, cfg1d_qkv_, cfg1d_4096_, cfg1d_mlp_gu_, cfg1d_mlp_dn_, cfg1d_lm_ch_;
    tt::tt_metal::MemoryConfig in0_sh_4096_, in0_sh_12288_, out_sh_24576_, out_sh_4096_;
    ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig dcfg_gu_, dcfg_dn_;
    tt::tt_metal::CoreRangeSet gdn_cores_;
    std::vector<tt::tt_metal::CoreCoord> gdn_core_list_;

    BpeTokenizer tok_;
    std::string sys_t2i_, sys_i2i_;
    std::unique_ptr<Ttf3Reader> base_r_, mlp8_r_, mlp4_r_, vit_r_;
    Ttf3Reader* mlp8_src_ = nullptr;
    Ttf3Reader* mlp4_src_ = nullptr;
    const uint16_t* emb_host_bf16_ = nullptr;
    ttnn::Tensor emb_table_, final_norm_, lm_head_[4];
    std::vector<Layer> layers_;
    ttnn::Tensor in_h_, in_cos_, in_sin_, in_cur_pos_;
    std::optional<ttnn::Tensor> gdn_out_buf_;
    std::optional<tt::tt_metal::distributed::MeshTraceId> decode_tid_;
    std::optional<ttnn::Tensor> trace_out_id_;
    bool decode_warmed_ = false;

    // ViT
    const float* vit_patch_w_ = nullptr;
    const float* vit_patch_b_ = nullptr;
    const float* vit_pos_emb_ = nullptr;
    std::vector<VitBlock> vit_blocks_;
    ttnn::Tensor vit_m_nw_, vit_m_nb_, vit_m_fc1_w_, vit_m_fc1_b_, vit_m_fc2_w_, vit_m_fc2_b_;
};

} // namespace ttflux3
