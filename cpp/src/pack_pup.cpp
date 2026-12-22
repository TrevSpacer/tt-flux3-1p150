// Copyright 2026 TrevSpacer
// SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
// No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "safetensors_reader.hpp"
#include "ttflux3_io.hpp"

using namespace tt::tt_metal;
using namespace ttflux3;

static std::vector<float> make_row_tile32_1d(const std::vector<float>& v, float add_bias = 0.0f) {
    // [1, 1, 32, D] with row 0 = v + add_bias (Wait: rms_norm expects [1, 1, 1, D] or [1, D]!)
    // Actually ttnn::rms_norm weight is [1, 1, 1, D] or [D] TILE_LAYOUT! Let's pack [1, 1, 1, D] TILE!
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = v[i] + add_bias;
    return out;
}

static std::vector<float> pad_1d(const std::vector<float>& v, uint32_t align) {
    uint32_t n = static_cast<uint32_t>(v.size());
    uint32_t np = ((n + align - 1) / align) * align;
    std::vector<float> out(np, 0.0f);
    std::memcpy(out.data(), v.data(), n * sizeof(float));
    return out;
}

int main() {
    auto t0 = std::chrono::steady_clock::now();
    const char* env_pup = std::getenv("FLUX3_PUP_DIR");
    const char* env_out = std::getenv("FLUX3_WEIGHTS_DIR");
    const std::string pup_dir = (env_pup && *env_pup) ? env_pup : "./models/flux-3-image-klein-pup";
    const std::string st_path = pup_dir + "/model.safetensors";
    const std::string out_dir = (env_out && *env_out) ? env_out : "./weights";
    std::printf("Opening %s...\n", st_path.c_str());
    SafeTensorsReader st;
    st.add_file(st_path);

    // 1. Pack pup_lm_base.ttflux3 (everything except MLP weights!)
    {
        std::printf("Packing pup_lm_base.ttflux3...\n");
        Ttf3Writer w(out_dir + "/pup_lm_base.ttflux3", {{"model", "qwen3_5_9b_pup_base"}});

        // embed_tokens: raw BF16 [248320, 4096] ROW_MAJOR (used BOTH as host span AND device embedding table!)
        {
            const auto& emb = st.info("model.language_model.embed_tokens.weight");
            w.add_raw_bytes("embed_tokens", emb.data, emb.nbytes,
                            {static_cast<uint32_t>(emb.shape[0]), static_cast<uint32_t>(emb.shape[1])},
                            DataType::BFLOAT16, Layout::ROW_MAJOR, MemKind::DRAM_INTERLEAVED);
        }

        // Final norm: 1 + w
        {
            auto nw = make_row_tile32_1d(st.read_f32("model.language_model.norm.weight"), 1.0f);
            w.add_f32_packed("norm", nw, {1, 1, 1, 4096}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);
        }

        // lm_head: split into 4 chunks of [4096, 62080] BFP8 TILE DRAM (exact 4 * 62080 = 248320!)
        {
            const auto& lm = st.info("lm_head.weight"); // [248320, 4096]
            auto lm_raw = st.read_f32("lm_head.weight");
            constexpr uint32_t K = 4096;
            constexpr uint32_t N_CH = 62080;
            for (uint32_t c = 0; c < 4; ++c) {
                std::vector<float> chunk_T(size_t(K) * N_CH);
                uint32_t row0 = c * N_CH;
                for (uint32_t n = 0; n < N_CH; ++n) {
                    const float* src = lm_raw.data() + size_t(row0 + n) * K;
                    for (uint32_t k = 0; k < K; ++k) {
                        chunk_T[size_t(k) * N_CH + n] = src[k];
                    }
                }
                w.add_f32_packed("lm_head_" + std::to_string(c), chunk_T, {1, 1, K, N_CH},
                                 DataType::BFLOAT8_B, Layout::TILE, MemKind::DRAM_INTERLEAVED);
            }
            std::printf("  packed lm_head (4x62080 BFP8)\n");
        }

        // 32 layers
        for (int i = 0; i < 32; ++i) {
            std::string lp = "model.language_model.layers." + std::to_string(i) + ".";
            std::string op = "l" + std::to_string(i) + ".";
            bool is_attn = (i % 4 == 3);

            auto in_nw = make_row_tile32_1d(st.read_f32(lp + "input_layernorm.weight"), 1.0f);
            auto post_nw = make_row_tile32_1d(st.read_f32(lp + "post_attention_layernorm.weight"), 1.0f);
            w.add_f32_packed(op + "in_norm", in_nw, {1, 1, 1, 4096}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);
            w.add_f32_packed(op + "post_norm", post_nw, {1, 1, 1, 4096}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);

            if (!is_attn) {
                std::string gp = lp + "linear_attn.";
                uint32_t K, N;
                // Merge qkv (8192) + z (4096) + b (32) + a (32) = 12352 -> pad to 12544 (multiple of 256)
                auto w_all = st.read_linear_concat_T({
                    gp + "in_proj_qkv.weight",
                    gp + "in_proj_z.weight",
                    gp + "in_proj_b.weight",
                    gp + "in_proj_a.weight",
                }, K, N, 256);
                w.add_f32_packed(op + "in_all", w_all, {1, 1, K, N}, DataType::BFLOAT8_B, Layout::TILE, MemKind::DRAM_INTERLEAVED);

                auto w_out = st.read_linear_T(gp + "out_proj.weight", K, N, 32);
                w.add_f32_packed(op + "out", w_out, {1, 1, K, N}, DataType::BFLOAT8_B, Layout::TILE, MemKind::DRAM_INTERLEAVED);

                // Pack conv_w [32, 4 * 384] FP32 RM (per value head h, kh = h >> 1) for bh_pup_gdn_step
                // Raw conv1d.weight is [8192, 1, 4] (q:0..2047, k:2048..4095, v:4096..8191)
                auto cw_raw = st.read_f32(gp + "conv1d.weight");
                std::vector<float> cw_h(32 * 4 * 384, 0.0f);
                for (int h = 0; h < 32; ++h) {
                    int kh = h >> 1;
                    for (int tap = 0; tap < 4; ++tap) {
                        float* dst = cw_h.data() + (h * 4 + tap) * 384;
                        for (int d = 0; d < 128; ++d) {
                            dst[d]       = cw_raw[(kh * 128 + d) * 4 + tap];
                            dst[128 + d] = cw_raw[(2048 + kh * 128 + d) * 4 + tap];
                            dst[256 + d] = cw_raw[(4096 + h * 128 + d) * 4 + tap];
                        }
                    }
                }
                w.add_f32_packed(op + "conv_w", cw_h, {32, 4 * 384}, DataType::FLOAT32, Layout::ROW_MAJOR, MemKind::DRAM_INTERLEAVED);
                // Also store raw [4, 8192] FP32 host-only for fast prefill!
                std::vector<float> cw_pre(4 * 8192);
                for (int c = 0; c < 8192; ++c)
                    for (int tap = 0; tap < 4; ++tap)
                        cw_pre[tap * 8192 + c] = cw_raw[c * 4 + tap];
                w.add_raw_bytes(op + "conv_w_raw", cw_pre.data(), cw_pre.size() * 4, {4, 8192}, DataType::FLOAT32, Layout::ROW_MAJOR, MemKind::HOST_ONLY);

                // Pack gdn_params [32, 136] FP32 RM: [exp(A_log[h]), dt_bias[h], norm_w[0..127], pad[6]]
                auto alog = st.read_f32(gp + "A_log");
                auto dtb  = st.read_f32(gp + "dt_bias");
                auto gnw  = st.read_f32(gp + "norm.weight"); // NOT zero-centered!
                std::vector<float> params(32 * 136, 0.0f);
                for (int h = 0; h < 32; ++h) {
                    params[h * 136 + 0] = std::exp(alog[h]);
                    params[h * 136 + 1] = dtb[h];
                    for (int d = 0; d < 128; ++d) params[h * 136 + 2 + d] = gnw[d];
                }
                w.add_f32_packed(op + "gdn_params", params, {32, 136}, DataType::FLOAT32, Layout::ROW_MAJOR, MemKind::DRAM_INTERLEAVED);
            } else {
                std::string ap = lp + "self_attn.";
                // De-interleave q_proj [16*512, 4096] into [q (4096) | gate (4096)], concat with k (1024) + v (1024) -> [4096, 10240]!
                auto qg_raw = st.read_f32(ap + "q_proj.weight"); // [8192, 4096]
                auto k_raw  = st.read_f32(ap + "k_proj.weight"); // [1024, 4096]
                auto v_raw  = st.read_f32(ap + "v_proj.weight"); // [1024, 4096]
                constexpr uint32_t K = 4096, N = 10240;
                std::vector<float> qkv_T(size_t(K) * N, 0.0f);
                for (uint32_t h = 0; h < 16; ++h) {
                    for (uint32_t d = 0; d < 256; ++d) {
                        const float* qsrc = qg_raw.data() + size_t(h * 512 + d) * K;
                        const float* gsrc = qg_raw.data() + size_t(h * 512 + 256 + d) * K;
                        uint32_t qcol = h * 256 + d;
                        uint32_t gcol = 4096 + h * 256 + d;
                        for (uint32_t k = 0; k < K; ++k) {
                            qkv_T[size_t(k) * N + qcol] = qsrc[k];
                            qkv_T[size_t(k) * N + gcol] = gsrc[k];
                        }
                    }
                }
                for (uint32_t n = 0; n < 1024; ++n) {
                    const float* ksrc = k_raw.data() + size_t(n) * K;
                    const float* vsrc = v_raw.data() + size_t(n) * K;
                    for (uint32_t k = 0; k < K; ++k) {
                        qkv_T[size_t(k) * N + 8192 + n] = ksrc[k];
                        qkv_T[size_t(k) * N + 9216 + n] = vsrc[k];
                    }
                }
                w.add_f32_packed(op + "qkv", qkv_T, {1, 1, K, N}, DataType::BFLOAT8_B, Layout::TILE, MemKind::DRAM_INTERLEAVED);

                uint32_t oK, oN;
                auto w_o = st.read_linear_T(ap + "o_proj.weight", oK, oN, 32);
                w.add_f32_packed(op + "o", w_o, {1, 1, oK, oN}, DataType::BFLOAT8_B, Layout::TILE, MemKind::DRAM_INTERLEAVED);

                auto qn = make_row_tile32_1d(st.read_f32(ap + "q_norm.weight"), 1.0f);
                auto kn = make_row_tile32_1d(st.read_f32(ap + "k_norm.weight"), 1.0f);
                w.add_f32_packed(op + "q_norm", qn, {1, 1, 1, 256}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);
                w.add_f32_packed(op + "k_norm", kn, {1, 1, 1, 256}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);
                w.add_f32_packed(op + "q_norm_f32", qn, {1, 1, 1, 256}, DataType::FLOAT32, Layout::TILE, MemKind::DRAM_INTERLEAVED);
                w.add_f32_packed(op + "k_norm_f32", kn, {1, 1, 1, 256}, DataType::FLOAT32, Layout::TILE, MemKind::DRAM_INTERLEAVED);
            }
            if ((i + 1) % 8 == 0) std::printf("  packed base layers 0..%d\n", i);
        }
        w.finalize();
    }

    // 2. Pack BOTH MLP overlays (pup_mlp_bfp8.ttflux3 interleaved AND pup_mlp_bfp4.ttflux3 DRAM_WIDTH_SHARDED_8!)
    {
        std::printf("Packing pup_mlp_bfp8.ttflux3 and pup_mlp_bfp4.ttflux3...\n");
        Ttf3Writer w8(out_dir + "/pup_mlp_bfp8.ttflux3", {{"model", "qwen3_5_9b_pup_mlp_bfp8"}});
        Ttf3Writer w4(out_dir + "/pup_mlp_bfp4.ttflux3", {{"model", "qwen3_5_9b_pup_mlp_bfp4_wsh8"}});
        for (int i = 0; i < 32; ++i) {
            std::string lp = "model.language_model.layers." + std::to_string(i) + ".mlp.";
            std::string op = "l" + std::to_string(i) + ".mlp.";
            uint32_t K, N;
            auto gu = st.read_linear_concat_T({lp + "gate_proj.weight", lp + "up_proj.weight"}, K, N, 256);
            w8.add_f32_packed(op + "gu", gu, {1, 1, K, N}, DataType::BFLOAT8_B, Layout::TILE, MemKind::DRAM_INTERLEAVED);
            w4.add_f32_packed(op + "gu", gu, {1, 1, K, N}, DataType::BFLOAT4_B, Layout::TILE, MemKind::DRAM_WIDTH_SHARDED_8);

            auto dn = st.read_linear_T(lp + "down_proj.weight", K, N, 256);
            w8.add_f32_packed(op + "down", dn, {1, 1, K, N}, DataType::BFLOAT8_B, Layout::TILE, MemKind::DRAM_INTERLEAVED);
            w4.add_f32_packed(op + "down", dn, {1, 1, K, N}, DataType::BFLOAT4_B, Layout::TILE, MemKind::DRAM_WIDTH_SHARDED_8);
            if ((i + 1) % 8 == 0) std::printf("  packed MLP layers 0..%d\n", i);
        }
        w8.finalize();
        w4.finalize();
    }

    // 3. Pack pup_vit.ttflux3 (27L ViT, BFP8 weights + BF16 norms/biases + HOST_ONLY patch_embed & pos_embed!)
    {
        std::printf("Packing pup_vit.ttflux3...\n");
        Ttf3Writer wv(out_dir + "/pup_vit.ttflux3", {{"model", "qwen3_5_pup_vit_27l"}});
        // Host-only patch_embed & pos_embed
        auto pw = st.read_f32("model.visual.patch_embed.proj.weight"); // [1152, 3*2*16*16 = 1536]
        auto pb = st.read_f32("model.visual.patch_embed.proj.bias");   // [1152]
        auto pe = st.read_f32("model.visual.pos_embed.weight");        // [2304, 1152]
        wv.add_raw_bytes("patch_w", pw.data(), pw.size() * 4, {1152, 1536}, DataType::FLOAT32, Layout::ROW_MAJOR, MemKind::HOST_ONLY);
        wv.add_raw_bytes("patch_b", pb.data(), pb.size() * 4, {1152}, DataType::FLOAT32, Layout::ROW_MAJOR, MemKind::HOST_ONLY);
        wv.add_raw_bytes("pos_embed", pe.data(), pe.size() * 4, {2304, 1152}, DataType::FLOAT32, Layout::ROW_MAJOR, MemKind::HOST_ONLY);

        for (int i = 0; i < 27; ++i) {
            std::string vp = "model.visual.blocks." + std::to_string(i) + ".";
            std::string op = "b" + std::to_string(i) + ".";
            uint32_t K, N;
            wv.add_f32_packed(op + "n1_w", st.read_f32(vp + "norm1.weight"), {1, 1, 1, 1152}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);
            wv.add_f32_packed(op + "n1_b", st.read_f32(vp + "norm1.bias"),   {1, 1, 1, 1152}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);
            wv.add_f32_packed(op + "n2_w", st.read_f32(vp + "norm2.weight"), {1, 1, 1, 1152}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);
            wv.add_f32_packed(op + "n2_b", st.read_f32(vp + "norm2.bias"),   {1, 1, 1, 1152}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);

            auto qkv_w = st.read_linear_T(vp + "attn.qkv.weight", K, N, 32);
            wv.add_f32_packed(op + "qkv_w", qkv_w, {1, 1, K, N}, DataType::BFLOAT8_B, Layout::TILE, MemKind::DRAM_INTERLEAVED);
            wv.add_f32_packed(op + "qkv_b", pad_1d(st.read_f32(vp + "attn.qkv.bias"), 32), {1, 1, 1, N}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);

            auto prj_w = st.read_linear_T(vp + "attn.proj.weight", K, N, 32);
            wv.add_f32_packed(op + "proj_w", prj_w, {1, 1, K, N}, DataType::BFLOAT8_B, Layout::TILE, MemKind::DRAM_INTERLEAVED);
            wv.add_f32_packed(op + "proj_b", pad_1d(st.read_f32(vp + "attn.proj.bias"), 32), {1, 1, 1, N}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);

            // fc1 [1152 -> 4304 -> pad 4320], fc2 [4304 -> pad 4320 -> 1152]
            auto fc1_w = st.read_linear_T(vp + "mlp.linear_fc1.weight", K, N, 32);
            wv.add_f32_packed(op + "fc1_w", fc1_w, {1, 1, K, N}, DataType::BFLOAT8_B, Layout::TILE, MemKind::DRAM_INTERLEAVED);
            wv.add_f32_packed(op + "fc1_b", pad_1d(st.read_f32(vp + "mlp.linear_fc1.bias"), 32), {1, 1, 1, N}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);

            auto fc2_w = st.read_linear_T(vp + "mlp.linear_fc2.weight", K, N, 32);
            wv.add_f32_packed(op + "fc2_w", fc2_w, {1, 1, K, N}, DataType::BFLOAT8_B, Layout::TILE, MemKind::DRAM_INTERLEAVED);
            wv.add_f32_packed(op + "fc2_b", pad_1d(st.read_f32(vp + "mlp.linear_fc2.bias"), 32), {1, 1, 1, N}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);
        }
        // Merger
        {
            uint32_t K, N;
            wv.add_f32_packed("m_n_w", st.read_f32("model.visual.merger.norm.weight"), {1, 1, 1, 1152}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);
            wv.add_f32_packed("m_n_b", st.read_f32("model.visual.merger.norm.bias"),   {1, 1, 1, 1152}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);
            auto m1 = st.read_linear_T("model.visual.merger.linear_fc1.weight", K, N, 32);
            wv.add_f32_packed("m_fc1_w", m1, {1, 1, K, N}, DataType::BFLOAT8_B, Layout::TILE, MemKind::DRAM_INTERLEAVED);
            wv.add_f32_packed("m_fc1_b", st.read_f32("model.visual.merger.linear_fc1.bias"), {1, 1, 1, N}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);
            auto m2 = st.read_linear_T("model.visual.merger.linear_fc2.weight", K, N, 32);
            wv.add_f32_packed("m_fc2_w", m2, {1, 1, K, N}, DataType::BFLOAT8_B, Layout::TILE, MemKind::DRAM_INTERLEAVED);
            wv.add_f32_packed("m_fc2_b", st.read_f32("model.visual.merger.linear_fc2.bias"), {1, 1, 1, N}, DataType::BFLOAT16, Layout::TILE, MemKind::DRAM_INTERLEAVED);
        }
        wv.finalize();
    }

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("DONE packing PUP in %.2f s!\n", elapsed);
    return 0;
}
