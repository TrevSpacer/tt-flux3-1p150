// Copyright 2026 TrevSpacer
// SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
// No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <ttnn/operations/normalization/groupnorm/groupnorm_grid_utils.hpp>
#include <ttnn/operations/normalization/groupnorm/groupnorm_input_mask.hpp>

#include "safetensors_reader.hpp"
#include "ttflux3_io.hpp"

using namespace tt::tt_metal;
using namespace ttflux3;

static constexpr uint32_t TILE = 32;
static constexpr uint32_t GRID_X = 11; // Blackhole P150 compute grid x

// Load all shards from a HF safetensors.index.json
static void load_indexed_safetensors(SafeTensorsReader& st, const std::string& dir, const std::string& index_name) {
    std::ifstream f(dir + "/" + index_name);
    if (!f) throw std::runtime_error("Cannot open index: " + dir + "/" + index_name);
    auto j = nlohmann::json::parse(f);
    std::vector<std::string> shards;
    for (auto& [k, v] : j.at("weight_map").items()) {
        std::string s = v.get<std::string>();
        if (std::find(shards.begin(), shards.end(), s) == shards.end()) shards.push_back(s);
    }
    std::sort(shards.begin(), shards.end());
    for (const auto& s : shards) {
        st.add_file(dir + "/" + s);
    }
}

// Replicate a 1D vector [D] across 32 rows -> [1, 1, 32, D] (for fused bh_qkv_nrs_v2 mul_tiles!)
static std::vector<float> replicate_32rows(const std::vector<float>& v) {
    const size_t D = v.size();
    std::vector<float> out(TILE * D);
    for (size_t r = 0; r < TILE; ++r) {
        std::memcpy(out.data() + r * D, v.data(), D * sizeof(float));
    }
    return out;
}

// Prepare [2*N, K] (gate[0..N-1], up[N..2N-1]) -> [K, 2*N] with interleaved 32-col [gate_t | up_t] tile pairs
// Exact match to F3ModeBlock roll(N, dim=0) + ColParallelLinear transpose + prepare_for_fused_swiglu(ndev=1, gate_is_first=False).
static std::vector<float> pack_flux3_swiglu_weight(const SafeTensorsReader& st, const std::string& name, uint32_t& out_K, uint32_t& out_2N) {
    const auto& info = st.info(name);
    if (info.shape.size() != 2) throw std::runtime_error("Expected 2D swiglu weight: " + name);
    uint32_t two_N = static_cast<uint32_t>(info.shape[0]);
    uint32_t K = static_cast<uint32_t>(info.shape[1]);
    uint32_t N = two_N / 2;
    if (N % TILE != 0 || K % TILE != 0) throw std::runtime_error("Unaligned swiglu weight: " + name);
    uint32_t n_tiles = N / TILE;
    auto raw = st.read_f32(name); // [2N, K]
    std::vector<float> out(size_t(K) * two_N);
    for (uint32_t t = 0; t < n_tiles; ++t) {
        uint32_t col_gate = t * (2 * TILE);
        uint32_t col_up   = col_gate + TILE;
        for (uint32_t j = 0; j < TILE; ++j) {
            const float* src_gate = raw.data() + size_t(t * TILE + j) * K;
            const float* src_up   = raw.data() + size_t(N + t * TILE + j) * K;
            for (uint32_t k = 0; k < K; ++k) {
                out[size_t(k) * two_N + col_gate + j] = src_gate[k];
                out[size_t(k) * two_N + col_up + j]   = src_up[k];
            }
        }
    }
    out_K = K;
    out_2N = two_N;
    return out;
}

// Horizontally concatenate [N, K1] and [N, K2] along K, then transpose -> [K1+K2, N]
static std::vector<float> concat_in_dim_and_T(
    const SafeTensorsReader& st, const std::string& n1, const std::string& n2, uint32_t& out_K, uint32_t& out_N) {
    const auto& i1 = st.info(n1);
    const auto& i2 = st.info(n2);
    uint32_t N = static_cast<uint32_t>(i1.shape[0]);
    uint32_t K1 = static_cast<uint32_t>(i1.shape[1]);
    uint32_t K2 = static_cast<uint32_t>(i2.shape[1]);
    if (i2.shape[0] != N) throw std::runtime_error("N mismatch in concat_in_dim_and_T");
    auto w1 = st.read_f32(n1);
    auto w2 = st.read_f32(n2);
    uint32_t K = K1 + K2;
    std::vector<float> out(size_t(K) * N);
    for (uint32_t n = 0; n < N; ++n) {
        const float* p1 = w1.data() + size_t(n) * K1;
        const float* p2 = w2.data() + size_t(n) * K2;
        for (uint32_t k = 0; k < K1; ++k) out[size_t(k) * N + n] = p1[k];
        for (uint32_t k = 0; k < K2; ++k) out[size_t(K1 + k) * N + n] = p2[k];
    }
    out_K = K;
    out_N = N;
    return out;
}

// Exact CPU mirror of ttnn::operations::experimental::conv3d::prepare_conv3d_weights (groups=1, kD=1)
// Input: [C_out, C_in, kH, kW] -> Output: [num_C_in_blocks * kH * kW * C_in_block, C_out]
static std::vector<float> prepare_conv3d_weight_cpu(
    const std::vector<float>& w_oihw,
    uint32_t C_out, uint32_t C_in, uint32_t kH, uint32_t kW,
    uint32_t C_in_block, uint32_t& out_rows) {
    uint32_t C_in_aligned = ((C_in + TILE - 1) / TILE) * TILE;
    if (C_in_aligned % C_in_block != 0) {
        throw std::runtime_error("C_in_aligned not divisible by C_in_block");
    }
    uint32_t num_blks = C_in_aligned / C_in_block;
    out_rows = num_blks * kH * kW * C_in_block;
    std::vector<float> out(size_t(out_rows) * C_out, 0.0f);
    for (uint32_t b = 0; b < num_blks; ++b) {
        for (uint32_t kh = 0; kh < kH; ++kh) {
            for (uint32_t kw = 0; kw < kW; ++kw) {
                for (uint32_t ci_loc = 0; ci_loc < C_in_block; ++ci_loc) {
                    uint32_t ci = b * C_in_block + ci_loc;
                    uint32_t row = (((b * kH + kh) * kW + kw) * C_in_block + ci_loc);
                    if (ci < C_in) {
                        for (uint32_t co = 0; co < C_out; ++co) {
                            size_t src_idx = (((size_t(co) * C_in + ci) * kH + kh) * kW + kw);
                            out[size_t(row) * C_out + co] = w_oihw[src_idx];
                        }
                    }
                }
            }
        }
    }
    return out;
}

// Exact mirror of ttnn.create_group_norm_weight_bias_rm(w, num_channels, nvc)
static std::vector<float> prepare_gn_param_rm(const std::vector<float>& w, uint32_t C, uint32_t nvc, uint32_t& out_h) {
    uint32_t vpc = C / nvc;
    uint32_t vpc_pad = ((vpc + TILE - 1) / TILE) * TILE;
    uint32_t total = nvc * vpc_pad;
    std::vector<float> out(total, 0.0f);
    for (uint32_t g = 0; g < nvc; ++g) {
        std::memcpy(out.data() + size_t(g) * vpc_pad, w.data() + size_t(g) * vpc, vpc * sizeof(float));
    }
    out_h = total / TILE;
    return out;
}

static void add_gn_layer(Ttf3Writer& writer, const SafeTensorsReader& st,
                         const std::string& st_prefix, const std::string& out_prefix, uint32_t C) {
    uint32_t nvc = ttnn::operations::normalization::compute_num_virtual_cols(GRID_X, 32, C);
    uint32_t gh = 0;
    auto gw = prepare_gn_param_rm(st.read_f32(st_prefix + ".weight"), C, nvc, gh);
    auto gb = prepare_gn_param_rm(st.read_f32(st_prefix + ".bias"),   C, nvc, gh);
    writer.add_f32_packed(out_prefix + ".w", gw, {1, 1, gh, TILE}, DataType::BFLOAT16, Layout::ROW_MAJOR, MemKind::DRAM_INTERLEAVED);
    writer.add_f32_packed(out_prefix + ".b", gb, {1, 1, gh, TILE}, DataType::BFLOAT16, Layout::ROW_MAJOR, MemKind::DRAM_INTERLEAVED);
}

static void add_gn_masks(Ttf3Writer& writer) {
    for (uint32_t C : {128u, 256u, 512u}) {
        uint32_t nvc = ttnn::operations::normalization::compute_num_virtual_cols(GRID_X, 32, C);
        auto mask_t = ttnn::operations::normalization::create_group_norm_input_mask(C, 32, nvc, DataType::BFLOAT16);
        writer.add_host_tensor("gn_mask_" + std::to_string(C), mask_t, MemKind::DRAM_INTERLEAVED);
    }
}

struct ConvBlk { uint32_t cin_b, cout_b, h_b, w_b; };

static void add_conv3d_layer(Ttf3Writer& writer, nlohmann::json& conv_meta,
                             const SafeTensorsReader& st,
                             const std::string& st_prefix, const std::string& out_prefix,
                             const ConvBlk& blk) {
    const auto& wi = st.info(st_prefix + ".weight");
    uint32_t C_out = static_cast<uint32_t>(wi.shape[0]);
    uint32_t C_in  = static_cast<uint32_t>(wi.shape[1]);
    uint32_t kH    = static_cast<uint32_t>(wi.shape[2]);
    uint32_t kW    = static_cast<uint32_t>(wi.shape[3]);
    uint32_t rows = 0;
    auto wp = prepare_conv3d_weight_cpu(st.read_f32(st_prefix + ".weight"), C_out, C_in, kH, kW, blk.cin_b, rows);
    auto bp = st.read_f32(st_prefix + ".bias");
    writer.add_f32_packed(out_prefix + ".w", wp, {rows, C_out}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);
    writer.add_f32_packed(out_prefix + ".b", bp, {1, C_out},    DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);
    conv_meta[out_prefix] = {
        {"c_in", C_in}, {"c_out", C_out}, {"kh", kH}, {"kw", kW},
        {"cin_b", blk.cin_b}, {"cout_b", blk.cout_b}, {"h_b", blk.h_b}, {"w_b", blk.w_b}
    };
}

static void add_linear_1x1(Ttf3Writer& writer, const SafeTensorsReader& st,
                           const std::string& st_prefix, const std::string& out_prefix) {
    const auto& wi = st.info(st_prefix + ".weight");
    uint32_t C_out = static_cast<uint32_t>(wi.shape[0]);
    uint32_t C_in  = static_cast<uint32_t>(wi.shape[1]);
    auto raw = st.read_f32(st_prefix + ".weight"); // [C_out, C_in, (1, 1)]
    std::vector<float> wt(size_t(C_in) * C_out);
    for (uint32_t o = 0; o < C_out; ++o)
        for (uint32_t i = 0; i < C_in; ++i)
            wt[size_t(i) * C_out + o] = raw[size_t(o) * C_in + i];
    auto b = st.read_f32(st_prefix + ".bias");
    writer.add_f32_packed(out_prefix + ".w", wt, {1, 1, C_in, C_out}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);
    writer.add_f32_packed(out_prefix + ".b", b,  {1, 1, 1, C_out},    DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);
}

static void pack_transformer(const std::string& model_dir, const std::string& out_dir) {
    auto t0 = std::chrono::steady_clock::now();
    std::printf("[1/5] Packing flux3_transformer.ttflux3...\n");
    SafeTensorsReader st;
    load_indexed_safetensors(st, model_dir + "/transformer", "diffusion_pytorch_model.safetensors.index.json");

    Ttf3Writer w(out_dir + "/flux3_transformer.ttflux3", {
        {"model", "flux3_image_klein_transformer"},
        {"dim", 3072}, {"heads", 24}, {"head_dim", 128},
        {"num_mode_layers", 5}, {"num_joint_layers", 28},
        {"in_channels", 128}, {"joint_attention_dim", 20480}
    });

    uint32_t K = 0, N = 0;
    auto put_lin = [&](const std::string& st_name, const std::string& out_name, DataType dt) {
        auto wt = st.read_linear_T(st_name, K, N, TILE);
        w.add_f32_packed(out_name, wt, {1, 1, K, N}, dt, Layout::TILE, MemKind::DRAM_INTERLEAVED);
    };

    // Top-level BF16 embeddings / proj_out
    put_lin("timestep_embedder.linear_1.weight",        "time_emb.l1_w", DataType::BFLOAT16);
    put_lin("timestep_embedder.linear_2.weight",        "time_emb.l2_w", DataType::BFLOAT16);
    put_lin("target_timestep_embedder.linear_1.weight", "guid_emb.l1_w", DataType::BFLOAT16);
    put_lin("target_timestep_embedder.linear_2.weight", "guid_emb.l2_w", DataType::BFLOAT16);
    put_lin("x_embedders.image.weight",                 "x_embedder_img.w", DataType::BFLOAT16);
    put_lin("x_embedders.image_cond.weight",            "x_embedder_ref.w", DataType::BFLOAT16);
    put_lin("context_embedder.weight",                  "context_embedder.w", DataType::BFLOAT16);
    put_lin("proj_out.weight",                          "proj_out.w", DataType::BFLOAT16);

    // Merged time_mod_img (8 chunks, scale +1 on {1, 4, 6})
    {
        auto wt = st.read_linear_concat_T({
            "early_stream_modulations.image.linear.weight",
            "single_stream_modulations.image.linear.weight",
            "norm_out.linear.weight",
        }, K, N, TILE);
        w.add_f32_packed("time_mod_img.w", wt, {1, 1, K, N}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);
        std::vector<float> b(8 * 3072, 0.0f);
        for (int idx : {1, 4, 6}) std::fill(b.begin() + idx * 3072, b.begin() + (idx + 1) * 3072, 1.0f);
        w.add_f32_packed("time_mod_img.b", b, {1, 1, 1, 8 * 3072}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);
    }
    // Merged time_mod_zero (12 chunks, scale +1 on {1, 4, 7, 10})
    {
        auto wt = st.read_linear_concat_T({
            "early_stream_modulations.txt.linear.weight",
            "early_stream_modulations.image_cond.linear.weight",
            "single_stream_modulations.txt.linear.weight",
            "single_stream_modulations.image_cond.linear.weight",
        }, K, N, TILE);
        w.add_f32_packed("time_mod_zero.w", wt, {1, 1, K, N}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);
        std::vector<float> b(12 * 3072, 0.0f);
        for (int idx : {1, 4, 7, 10}) std::fill(b.begin() + idx * 3072, b.begin() + (idx + 1) * 3072, 1.0f);
        w.add_f32_packed("time_mod_zero.b", b, {1, 1, 1, 12 * 3072}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);
    }

    auto pack_blocks = [&](const std::string& st_grp, const std::string& out_grp, int count) {
        for (int i = 0; i < count; ++i) {
            std::string sp = st_grp + "." + std::to_string(i) + ".";
            std::string op = out_grp + "." + std::to_string(i) + ".";

            auto qkv = st.read_linear_concat_T({
                sp + "attn.to_q.weight", sp + "attn.to_k.weight", sp + "attn.to_v.weight"
            }, K, N, TILE);
            w.add_f32_packed(op + "to_qkv.w", qkv, {1, 1, K, N}, DataType::BFLOAT8_B, Layout::TILE, MemKind::DRAM_INTERLEAVED);

            // Pack norm_q and norm_k as 32-row replicated [1, 1, 32, 128] for bh_qkv_nrs_v2 AND [1, 1, 1, 128] for fallback rms_norm
            auto nq = st.read_f32(sp + "attn.norm_q.weight");
            auto nk = st.read_f32(sp + "attn.norm_k.weight");
            w.add_f32_packed(op + "norm_q.w32", replicate_32rows(nq), {1, 1, TILE, 128}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);
            w.add_f32_packed(op + "norm_k.w32", replicate_32rows(nk), {1, 1, TILE, 128}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);
            w.add_f32_packed(op + "norm_q.w1",  nq, {1, 1, 1, 128}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);
            w.add_f32_packed(op + "norm_k.w1",  nk, {1, 1, 1, 128}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);

            auto mlp = pack_flux3_swiglu_weight(st, sp + "ff.linear_in.weight", K, N);
            w.add_f32_packed(op + "proj_mlp.w", mlp, {1, 1, K, N}, DataType::BFLOAT8_B, Layout::TILE, MemKind::DRAM_INTERLEAVED);

            auto pout = concat_in_dim_and_T(st, sp + "attn.to_out.0.weight", sp + "ff.linear_out.weight", K, N);
            w.add_f32_packed(op + "proj_out.w", pout, {1, 1, K, N}, DataType::BFLOAT8_B, Layout::TILE, MemKind::DRAM_INTERLEAVED);
        }
    };

    pack_blocks("txt_mode_blocks",          "txt",   5);
    pack_blocks("mode_blocks.image",        "img",   5);
    pack_blocks("mode_blocks.image_cond",   "ref",   5);
    pack_blocks("single_transformer_blocks","joint", 28);
    w.finalize();
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("  flux3_transformer.ttflux3 done in %.2f s\n", dt);
}

static void pack_textenc(const std::string& model_dir, const std::string& out_dir) {
    auto t0 = std::chrono::steady_clock::now();
    std::printf("[2/5] Packing flux3_textenc.ttflux3 (ALL_BFP8 + BF16 L4..7 down_proj, PSNR-gate locked)...\n");
    SafeTensorsReader st;
    load_indexed_safetensors(st, model_dir + "/text_encoder", "model.safetensors.index.json");

    Ttf3Writer w(out_dir + "/flux3_textenc.ttflux3", {
        {"model", "qwen3_vl_4b_textenc_32l"},
        {"d", 2560}, {"m", 9728}, {"nh", 32}, {"nkv", 8}, {"hd", 128},
        {"n_layers", 32}, {"mlp_dtype", "BFLOAT8_B"}, {"bf16_down_range", {4, 7}}
    });

    // Host-only BF16 embed_tokens [151936, 2560]
    {
        const auto& emb = st.info("model.language_model.embed_tokens.weight");
        w.add_raw_bytes("embed_tokens", emb.data, emb.nbytes,
                        {static_cast<uint32_t>(emb.shape[0]), static_cast<uint32_t>(emb.shape[1])},
                        DataType::BFLOAT16, Layout::ROW_MAJOR, MemKind::HOST_ONLY);
    }

    uint32_t K = 0, N = 0;
    for (int i = 0; i < 32; ++i) {
        std::string lp = "model.language_model.layers." + std::to_string(i) + ".";
        std::string op = "l" + std::to_string(i) + ".";

        w.add_f32_packed(op + "in_norm",   st.read_f32(lp + "input_layernorm.weight"),          {1, 1, 1, 2560}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);
        w.add_f32_packed(op + "post_norm", st.read_f32(lp + "post_attention_layernorm.weight"), {1, 1, 1, 2560}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);
        w.add_f32_packed(op + "q_norm",    st.read_f32(lp + "self_attn.q_norm.weight"),         {1, 1, 1, 128},  DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);
        w.add_f32_packed(op + "k_norm",    st.read_f32(lp + "self_attn.k_norm.weight"),         {1, 1, 1, 128},  DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);

        auto qkv = st.read_linear_concat_T({
            lp + "self_attn.q_proj.weight", lp + "self_attn.k_proj.weight", lp + "self_attn.v_proj.weight"
        }, K, N, TILE);
        w.add_f32_packed(op + "w_qkv", qkv, {1, 1, K, N}, DataType::BFLOAT8_B, Layout::TILE, MemKind::DRAM_INTERLEAVED);

        auto wo = st.read_linear_T(lp + "self_attn.o_proj.weight", K, N, TILE);
        w.add_f32_packed(op + "w_o", wo, {1, 1, K, N}, DataType::BFLOAT8_B, Layout::TILE, MemKind::DRAM_INTERLEAVED);

        auto gu = st.read_linear_concat_T({lp + "mlp.gate_proj.weight", lp + "mlp.up_proj.weight"}, K, N, TILE);
        w.add_f32_packed(op + "w_gu", gu, {1, 1, K, N}, DataType::BFLOAT8_B, Layout::TILE, MemKind::DRAM_INTERLEAVED);

        auto wd = st.read_linear_T(lp + "mlp.down_proj.weight", K, N, TILE);
        DataType wd_dt = (i >= 4 && i <= 7) ? DataType::BFLOAT16 : DataType::BFLOAT8_B;
        w.add_f32_packed(op + "w_down", wd, {1, 1, K, N}, wd_dt, Layout::TILE, MemKind::DRAM_INTERLEAVED);
    }
    w.finalize();
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("  flux3_textenc.ttflux3 (ALL_BFP8 + BF16 L4..7 down_proj) done in %.2f s\n", dt);
}

static void pack_vae_dec(const SafeTensorsReader& st, const std::string& out_dir) {
    auto t0 = std::chrono::steady_clock::now();
    std::printf("[3/5] Packing flux3_vae_dec.ttflux3...\n");
    nlohmann::json conv_meta = nlohmann::json::object();

    // Build all conv metadata alongside tensors; pass meta at the end? Ttf3Writer writes meta in finalize(), so keep a pointer or pack via meta_?
    // Wait: Ttf3Writer copies meta_ in constructor! Let's pre-populate conv_meta deterministically!
    const ConvBlk blk_conv_in     {32,  32,  8, 16};
    const ConvBlk blk_up0_512_512 {256, 128, 4, 16};
    const ConvBlk blk_up1_512_512 {256, 128, 8, 16};
    const ConvBlk blk_up1up       {256, 128, 8, 16};
    const ConvBlk blk_up2_512_256 {256, 128, 8, 16};
    const ConvBlk blk_up2_256_256 {256, 128, 4, 32};
    const ConvBlk blk_up2up       {256, 128, 4, 32};
    const ConvBlk blk_up3_256_128 {256, 128, 4, 32};
    const ConvBlk blk_up3_128_128 {128, 128, 4, 64};
    const ConvBlk blk_conv_out    {128, 32, 32, 32};

    Ttf3Writer w(out_dir + "/flux3_vae_dec.ttflux3", {
        {"model", "flux2_vae_decoder_conv3d"},
        {"grid_x", GRID_X}, {"bn_eps", 1e-4}, {"norm_eps", 1e-6}
    });

    // BN stats (mean and precomputed std = sqrt(var + 1e-4))
    auto bn_mean = st.read_f32("bn.running_mean");
    auto bn_var  = st.read_f32("bn.running_var");
    std::vector<float> bn_std(bn_var.size());
    for (size_t i = 0; i < bn_var.size(); ++i) bn_std[i] = std::sqrt(bn_var[i] + 1e-4f);
    w.add_f32_packed("bn_mean", bn_mean, {1, 1, 128}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);
    w.add_f32_packed("bn_std",  bn_std,  {1, 1, 128}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);

    add_gn_masks(w);
    add_linear_1x1(w, st, "post_quant_conv", "post_quant_conv");
    add_conv3d_layer(w, conv_meta, st, "decoder.conv_in", "conv_in", blk_conv_in);

    // Mid block: res0, attn0, res1 (512 ch)
    for (int r = 0; r < 2; ++r) {
        std::string sp = "decoder.mid_block.resnets." + std::to_string(r);
        std::string op = "mid.res" + std::to_string(r);
        add_gn_layer(w, st, sp + ".norm1", op + ".norm1", 512);
        add_conv3d_layer(w, conv_meta, st, sp + ".conv1", op + ".conv1", blk_up0_512_512);
        add_gn_layer(w, st, sp + ".norm2", op + ".norm2", 512);
        add_conv3d_layer(w, conv_meta, st, sp + ".conv2", op + ".conv2", blk_up0_512_512);
    }
    // Mid attention
    {
        std::string sp = "decoder.mid_block.attentions.0";
        add_gn_layer(w, st, sp + ".group_norm", "mid.attn.norm", 512);
        uint32_t K = 0, N = 0;
        auto qkv_w = st.read_linear_concat_T({sp + ".to_q.weight", sp + ".to_k.weight", sp + ".to_v.weight"}, K, N, TILE);
        auto qb = st.read_f32(sp + ".to_q.bias");
        auto kb = st.read_f32(sp + ".to_k.bias");
        auto vb = st.read_f32(sp + ".to_v.bias");
        std::vector<float> qkv_b;
        qkv_b.insert(qkv_b.end(), qb.begin(), qb.end());
        qkv_b.insert(qkv_b.end(), kb.begin(), kb.end());
        qkv_b.insert(qkv_b.end(), vb.begin(), vb.end());
        w.add_f32_packed("mid.attn.qkv_w", qkv_w, {1, 1, K, N}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);
        w.add_f32_packed("mid.attn.qkv_b", qkv_b, {1, 1, 1, N}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);
        add_linear_1x1(w, st, sp + ".to_out.0", "mid.attn.out");
    }

    // 4 up blocks (3 resnets each, upsampler on 0,1,2)
    struct UpSpec { uint32_t cin, cout; ConvBlk c1_0, c2_0, c_rest, up; bool has_up; };
    std::array<UpSpec, 4> ups = {{
        {512, 512, blk_up0_512_512, blk_up0_512_512, blk_up0_512_512, blk_up1_512_512, true},
        {512, 512, blk_up1_512_512, blk_up1_512_512, blk_up1_512_512, blk_up1up,       true},
        {512, 256, blk_up2_512_256, blk_up2_256_256, blk_up2_256_256, blk_up2up,       true},
        {256, 128, blk_up3_256_128, blk_up3_128_128, blk_up3_128_128, blk_up3_128_128, false},
    }};
    for (int u = 0; u < 4; ++u) {
        const auto& s = ups[u];
        for (int r = 0; r < 3; ++r) {
            std::string sp = "decoder.up_blocks." + std::to_string(u) + ".resnets." + std::to_string(r);
            std::string op = "up" + std::to_string(u) + ".res" + std::to_string(r);
            uint32_t ci = (r == 0) ? s.cin : s.cout;
            add_gn_layer(w, st, sp + ".norm1", op + ".norm1", ci);
            add_conv3d_layer(w, conv_meta, st, sp + ".conv1", op + ".conv1", (r == 0) ? s.c1_0 : s.c_rest);
            add_gn_layer(w, st, sp + ".norm2", op + ".norm2", s.cout);
            add_conv3d_layer(w, conv_meta, st, sp + ".conv2", op + ".conv2", (r == 0) ? s.c2_0 : s.c_rest);
            if (ci != s.cout) {
                add_linear_1x1(w, st, sp + ".conv_shortcut", op + ".shortcut");
            }
        }
        if (s.has_up) {
            std::string sp = "decoder.up_blocks." + std::to_string(u) + ".upsamplers.0.conv";
            std::string op = "up" + std::to_string(u) + ".up";
            add_conv3d_layer(w, conv_meta, st, sp, op, s.up);
        }
    }

    add_gn_layer(w, st, "decoder.conv_norm_out", "conv_norm_out", 128);
    add_conv3d_layer(w, conv_meta, st, "decoder.conv_out", "conv_out", blk_conv_out);

    // Store conv_meta JSON string as HOST_ONLY byte tensor so reader gets exact Conv3dConfig!
    std::string cm_str = conv_meta.dump();
    w.add_raw_bytes("conv_meta_json", cm_str.data(), cm_str.size(), {static_cast<uint32_t>(cm_str.size())},
                    DataType::UINT8, Layout::ROW_MAJOR, MemKind::HOST_ONLY);

    w.finalize();
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("  flux3_vae_dec.ttflux3 done in %.2f s\n", dt);
}

static void pack_vae_enc(const SafeTensorsReader& st, const std::string& out_dir) {
    auto t0 = std::chrono::steady_clock::now();
    std::printf("[4/5] Packing flux3_vae_enc.ttflux3...\n");
    nlohmann::json conv_meta = nlohmann::json::object();

    const ConvBlk blk_conv_in  {32,  64, 8, 16};
    const ConvBlk blk_d0_128   {128, 32, 8, 16};
    const ConvBlk blk_d1_c1    {128, 64, 8, 16};
    const ConvBlk blk_d1_256   {256, 32, 8, 16};
    const ConvBlk blk_d2_c1    {128, 64, 8,  8};
    const ConvBlk blk_d2_512   {512, 32, 8, 16};
    const ConvBlk blk_conv_out {128, 64, 4,  8};
    const ConvBlk blk_ds_128   {128, 128, 8, 8};

    Ttf3Writer w(out_dir + "/flux3_vae_enc.ttflux3", {
        {"model", "flux2_vae_encoder_conv3d"},
        {"grid_x", GRID_X}, {"bn_eps", 1e-4}, {"norm_eps", 1e-6}
    });

    auto bn_mean = st.read_f32("bn.running_mean");
    auto bn_var  = st.read_f32("bn.running_var");
    std::vector<float> bn_std(bn_var.size());
    for (size_t i = 0; i < bn_var.size(); ++i) bn_std[i] = std::sqrt(bn_var[i] + 1e-4f);
    w.add_f32_packed("bn_mean", bn_mean, {1, 1, 128}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);
    w.add_f32_packed("bn_std",  bn_std,  {1, 1, 128}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);

    add_gn_masks(w);

    // conv_in: [128, 3, 3, 3] -> prepare_conv3d_weight_cpu zero-pads C_in=3 -> 32 automatically!
    add_conv3d_layer(w, conv_meta, st, "encoder.conv_in", "conv_in", blk_conv_in);

    struct DownSpec { uint32_t cin, cout; ConvBlk c1_0, c_rest; bool has_ds; };
    std::array<DownSpec, 4> downs = {{
        {128, 128, blk_d0_128, blk_d0_128, true},
        {128, 256, blk_d1_c1,  blk_d1_256, true},
        {256, 512, blk_d2_c1,  blk_d2_512, true},
        {512, 512, blk_d2_512, blk_d2_512, false},
    }};
    for (int d = 0; d < 4; ++d) {
        const auto& s = downs[d];
        for (int r = 0; r < 2; ++r) {
            std::string sp = "encoder.down_blocks." + std::to_string(d) + ".resnets." + std::to_string(r);
            std::string op = "down" + std::to_string(d) + ".res" + std::to_string(r);
            uint32_t ci = (r == 0) ? s.cin : s.cout;
            add_gn_layer(w, st, sp + ".norm1", op + ".norm1", ci);
            add_conv3d_layer(w, conv_meta, st, sp + ".conv1", op + ".conv1", (r == 0) ? s.c1_0 : s.c_rest);
            add_gn_layer(w, st, sp + ".norm2", op + ".norm2", s.cout);
            add_conv3d_layer(w, conv_meta, st, sp + ".conv2", op + ".conv2", s.c_rest);
            if (ci != s.cout) {
                add_linear_1x1(w, st, sp + ".conv_shortcut", op + ".shortcut");
            }
        }
        if (s.has_ds) {
            std::string sp = "encoder.down_blocks." + std::to_string(d) + ".downsamplers.0.conv";
            std::string op = "down" + std::to_string(d) + ".down";
            add_conv3d_layer(w, conv_meta, st, sp, op, blk_ds_128);
        }
    }

    // Mid block
    for (int r = 0; r < 2; ++r) {
        std::string sp = "encoder.mid_block.resnets." + std::to_string(r);
        std::string op = "mid.res" + std::to_string(r);
        add_gn_layer(w, st, sp + ".norm1", op + ".norm1", 512);
        add_conv3d_layer(w, conv_meta, st, sp + ".conv1", op + ".conv1", blk_d2_512);
        add_gn_layer(w, st, sp + ".norm2", op + ".norm2", 512);
        add_conv3d_layer(w, conv_meta, st, sp + ".conv2", op + ".conv2", blk_d2_512);
    }
    {
        std::string sp = "encoder.mid_block.attentions.0";
        add_gn_layer(w, st, sp + ".group_norm", "mid.attn.norm", 512);
        uint32_t K = 0, N = 0;
        auto qkv_w = st.read_linear_concat_T({sp + ".to_q.weight", sp + ".to_k.weight", sp + ".to_v.weight"}, K, N, TILE);
        auto qb = st.read_f32(sp + ".to_q.bias");
        auto kb = st.read_f32(sp + ".to_k.bias");
        auto vb = st.read_f32(sp + ".to_v.bias");
        std::vector<float> qkv_b;
        qkv_b.insert(qkv_b.end(), qb.begin(), qb.end());
        qkv_b.insert(qkv_b.end(), kb.begin(), kb.end());
        qkv_b.insert(qkv_b.end(), vb.begin(), vb.end());
        w.add_f32_packed("mid.attn.qkv_w", qkv_w, {1, 1, K, N}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);
        w.add_f32_packed("mid.attn.qkv_b", qkv_b, {1, 1, 1, N}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);
        add_linear_1x1(w, st, sp + ".to_out.0", "mid.attn.out");
    }

    add_gn_layer(w, st, "encoder.conv_norm_out", "conv_norm_out", 512);
    add_conv3d_layer(w, conv_meta, st, "encoder.conv_out", "conv_out", blk_conv_out);
    add_linear_1x1(w, st, "quant_conv", "quant_conv");

    std::string cm_str = conv_meta.dump();
    w.add_raw_bytes("conv_meta_json", cm_str.data(), cm_str.size(), {static_cast<uint32_t>(cm_str.size())},
                    DataType::UINT8, Layout::ROW_MAJOR, MemKind::HOST_ONLY);

    w.finalize();
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("  flux3_vae_enc.ttflux3 done in %.2f s\n", dt);
}

// Merge already-packed pup_lm_base + locked BFP4_MLP_L4_27 / BFP8_MLP_edge into single unified pup_lm.ttflux3!
static void merge_pup_lm_unified(const std::string& out_dir) {
    auto t0 = std::chrono::steady_clock::now();
    std::printf("[5/5] Merging unified production pup_lm.ttflux3 (BFP4 MLP L4..27 + BFP8 edge/base)...\n");
    Ttf3Reader base(out_dir + "/pup_lm_base.ttflux3");
    Ttf3Reader mlp8(out_dir + "/pup_mlp_bfp8.ttflux3");
    Ttf3Reader mlp4(out_dir + "/pup_mlp_bfp4.ttflux3");

    Ttf3Writer w(out_dir + "/pup_lm.ttflux3", {
        {"model", "qwen3_5_9b_pup_unified"},
        {"bfp4_mlp_lo", 4}, {"bfp4_mlp_hi", 27}
    });

    auto copy_from = [&](const Ttf3Reader& r, const std::string& name) {
        const auto& e = r.entry(name);
        auto [ptr, nbytes] = r.host_span<uint8_t>(name);
        w.add_raw_bytes(e.name, ptr, nbytes, e.shape, e.dtype, e.layout, e.mem);
    };

    for (const auto& name : base.names()) {
        copy_from(base, name);
    }
    for (int i = 0; i < 32; ++i) {
        std::string p = "l" + std::to_string(i) + ".";
        const Ttf3Reader& src = (i >= 4 && i <= 27) ? mlp4 : mlp8;
        copy_from(src, p + "mlp.gu");
        copy_from(src, p + "mlp.down");
    }
    w.finalize();
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("  pup_lm.ttflux3 done in %.2f s\n", dt);
}

int main(int argc, char** argv) {
    std::string mode = (argc > 1) ? std::string(argv[1]) : "";
    auto t_all = std::chrono::steady_clock::now();
    const char* env_model = std::getenv("FLUX3_MODEL_DIR");
    const char* env_out   = std::getenv("FLUX3_WEIGHTS_DIR");
    const std::string model_dir = (env_model && *env_model) ? env_model : "./models/flux-3-image-klein";
    const std::string out_dir   = (env_out && *env_out) ? env_out : "./weights";

    if (mode == "--only-transformer") {
        pack_transformer(model_dir, out_dir);
    } else if (mode == "--only-textenc") {
        pack_textenc(model_dir, out_dir);
    } else if (mode == "--only-pup") {
        merge_pup_lm_unified(out_dir);
    } else {
        pack_transformer(model_dir, out_dir);
        pack_textenc(model_dir, out_dir);
        SafeTensorsReader vae_st;
        vae_st.add_file(model_dir + "/vae/diffusion_pytorch_model.safetensors");
        pack_vae_dec(vae_st, out_dir);
        pack_vae_enc(vae_st, out_dir);
        merge_pup_lm_unified(out_dir);
    }

    double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
    std::printf("ALL 5 PACKS COMPLETE in %.2f s!\n", total);
    return 0;
}
