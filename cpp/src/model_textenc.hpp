// Copyright 2026 TrevSpacer
// SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
// No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>

#include <ttnn/operations/core/compute_kernel/compute_kernel_config.hpp>
#include <ttnn/operations/data_movement/concat/concat.hpp>
#include <ttnn/operations/data_movement/permute/permute.hpp>
#include <ttnn/operations/data_movement/reshape_view/reshape.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/normalization/rmsnorm/rmsnorm.hpp>
#include <ttnn/operations/transformer/sdpa/sdpa.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "bpe_tokenizer.hpp"
#include "ttflux3_io.hpp"

namespace ttflux3 {

// Pure C++20 On-Card Qwen3-VL-4B Text Encoder (layers 0..31 only, BFP4 MLP L8..31 + BFP8/BF16, host mmap embed_tokens)
// Produces [1, L, 20480] BF16 prompt_embeds directly on P150 DRAM!
class ModelTextEnc {
public:
    static constexpr uint32_t D = 2560;
    static constexpr uint32_t M = 9728;
    static constexpr uint32_t NH = 32;
    static constexpr uint32_t NKV = 8;
    static constexpr uint32_t HD = 128;
    static constexpr float EPS = 1e-6f;
    static constexpr double ROPE_THETA = 5000000.0;
    static constexpr uint32_t N_LAYERS = 32;
    static constexpr uint32_t PAD_MULTIPLE = 256;
    static constexpr uint32_t MAX_SEQ = 8192;
    static constexpr uint32_t N_TAPS = 8;

    struct Layer {
        ttnn::Tensor in_norm, post_norm, q_norm, k_norm;
        ttnn::Tensor w_qkv, w_o, w_gu, w_down;
    };

    ModelTextEnc(ttnn::MeshDevice* dev) : dev_(dev) {}
    void set_pad_multiple(uint32_t pm) { pad_multiple_ = pm; }

    ~ModelTextEnc() { release(); }

    void release() {
        for (auto& ly : layers_) {
            for (auto* t : {&ly.in_norm, &ly.post_norm, &ly.q_norm, &ly.k_norm,
                            &ly.w_qkv, &ly.w_o, &ly.w_gu, &ly.w_down}) {
                if (t->is_allocated()) t->deallocate();
            }
        }
        layers_.clear();
    }

    void load(const std::string& weights_path, const std::string& tok_path,
              const std::string& bfp8_overlay_path = "") {
        tok_.load(tok_path);
        pad_id_ = tok_.token_id("<|endoftext|>");
        if (pad_id_ < 0) throw std::runtime_error("TextEnc tokenizer missing <|endoftext|>");

        reader_ = std::make_unique<Ttf3Reader>(weights_path);
        std::unique_ptr<Ttf3Reader> overlay;
        if (!bfp8_overlay_path.empty()) {
            overlay = std::make_unique<Ttf3Reader>(bfp8_overlay_path);
        }

        auto [ptr, cnt] = reader_->host_span<uint16_t>("embed_tokens");
        embed_bf16_ = ptr;
        vocab_size_ = cnt / D;

        kc_mm_ = ttnn::init_device_compute_kernel_config(
            dev_->arch(), std::nullopt, tt::tt_metal::MathFidelity::HiFi3,
            false /*approx*/, true /*fp32_acc*/, true /*packer_l1*/);
        kc_sdpa_ = ttnn::init_device_compute_kernel_config(
            dev_->arch(), std::nullopt, tt::tt_metal::MathFidelity::HiFi2,
            false /*approx*/, true /*fp32_acc*/, false /*packer_l1*/);

        layers_.resize(N_LAYERS);
        for (uint32_t i = 0; i < N_LAYERS; ++i) {
            std::string p = "l" + std::to_string(i) + ".";
            auto& ly = layers_[i];
            ly.in_norm   = reader_->load_device(p + "in_norm", dev_);
            ly.post_norm = reader_->load_device(p + "post_norm", dev_);
            ly.q_norm    = reader_->load_device(p + "q_norm", dev_);
            ly.k_norm    = reader_->load_device(p + "k_norm", dev_);
            ly.w_qkv     = reader_->load_device(p + "w_qkv", dev_);
            ly.w_o       = reader_->load_device(p + "w_o", dev_);
            if (overlay && i >= 8) {
                ly.w_gu   = overlay->load_device(p + "w_gu", dev_);
                ly.w_down = overlay->load_device(p + "w_down", dev_);
            } else {
                ly.w_gu   = reader_->load_device(p + "w_gu", dev_);
                ly.w_down = reader_->load_device(p + "w_down", dev_);
            }
        }
        tt::tt_metal::distributed::Synchronize(dev_, std::nullopt);
    }

    struct Tokenized {
        std::vector<int32_t> ids;
        std::vector<int32_t> pos;
        uint32_t real_len = 0;
        uint32_t seq_len = 0;
    };

    Tokenized tokenize(const std::string& prompt) const {
        std::string text = "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n";
        auto raw = tok_.encode(text);
        if (raw.size() > MAX_SEQ) raw.resize(MAX_SEQ);
        uint32_t real_len = static_cast<uint32_t>(raw.size());
        uint32_t pm = pad_multiple_;
        uint32_t pad_len = std::min<uint32_t>(((real_len + pm - 1) / pm) * pm, MAX_SEQ);
        if (pad_len == 0) pad_len = pm;
        Tokenized out;
        out.real_len = real_len;
        out.seq_len = pad_len;
        out.ids.resize(pad_len, pad_id_);
        out.pos.resize(pad_len, 1);
        for (uint32_t i = 0; i < real_len; ++i) {
            out.ids[i] = raw[i];
            out.pos[i] = static_cast<int32_t>(i);
        }
        return out;
    }

    // Returns (pe_dev [1, L, 20480] BF16 TILE on device, L, real_len)
    std::tuple<ttnn::Tensor, uint32_t, uint32_t> encode_to_device(const std::string& prompt) const {
        namespace ttm = tt::tt_metal;
        using DT = ttm::DataType;
        auto tk = tokenize(prompt);
        const uint32_t L = tk.seq_len; // always multiple of 256 -> multiple of 32!
        const uint32_t real_len = tk.real_len;

        // 1. Gather host embed_tokens [1, 1, L, D] BF16
        std::vector<bfloat16> x_host(size_t(L) * D);
        for (uint32_t i = 0; i < L; ++i) {
            int32_t tid = tk.ids[i];
            if (tid < 0 || size_t(tid) >= vocab_size_) throw std::runtime_error("Token ID out of vocab range");
            std::memcpy(x_host.data() + size_t(i) * D, embed_bf16_ + size_t(tid) * D, D * sizeof(uint16_t));
        }

        // 2. Build half-rotated RoPE cos/sin [1, 1, L, HD] BF16
        double inv_freq[HD / 2];
        for (uint32_t k = 0; k < HD / 2; ++k) {
            inv_freq[k] = 1.0 / std::pow(ROPE_THETA, double(2 * k) / double(HD));
        }
        std::vector<bfloat16> cos_h(size_t(L) * HD), sin_h(size_t(L) * HD);
        for (uint32_t i = 0; i < L; ++i) {
            double p = double(tk.pos[i]);
            for (uint32_t k = 0; k < HD / 2; ++k) {
                double th = p * inv_freq[k];
                bfloat16 c(float(std::cos(th))), s(float(std::sin(th)));
                cos_h[size_t(i) * HD + k] = cos_h[size_t(i) * HD + HD / 2 + k] = c;
                sin_h[size_t(i) * HD + k] = sin_h[size_t(i) * HD + HD / 2 + k] = s;
            }
        }

        // 3. Build causal + pad additive mask [1, 1, L, L] BF16
        std::vector<bfloat16> mask_h(size_t(L) * L, bfloat16(-1e4f));
        for (uint32_t q = 0; q < L; ++q) {
            uint32_t k_end = (q < real_len) ? (q + 1) : real_len;
            for (uint32_t k = 0; k < k_end; ++k) {
                mask_h[size_t(q) * L + k] = bfloat16(0.0f);
            }
        }

        const ttm::MemoryConfig dram_mem(ttm::TensorMemoryLayout::INTERLEAVED, ttm::BufferType::DRAM);
        auto mk_spec = [&](const std::vector<uint32_t>& shp) {
            return ttm::TensorSpec(ttnn::Shape(shp), ttm::TensorLayout(DT::BFLOAT16, ttm::PageConfig(ttm::Layout::TILE), dram_mem));
        };

        ttnn::Tensor h    = ttnn::Tensor::from_vector(x_host, mk_spec({1, 1, L, D}), dev_);
        ttnn::Tensor cos  = ttnn::Tensor::from_vector(cos_h,  mk_spec({1, 1, L, HD}), dev_);
        ttnn::Tensor sin  = ttnn::Tensor::from_vector(sin_h,  mk_spec({1, 1, L, HD}), dev_);
        ttnn::Tensor mask = ttnn::Tensor::from_vector(mask_h, mk_spec({1, 1, L, L}), dev_);

        const float scale = 1.0f / std::sqrt(float(HD));
        const ttsl::SmallVector<int64_t> perm_bhld{0, 2, 1, 3};
        const ttsl::SmallVector<uint32_t> step1{1, 1, 1, 1};

        auto apply_rope = [&](const ttnn::Tensor& x, uint32_t nheads) {
            auto x1 = ttnn::slice(x, ttsl::SmallVector<uint32_t>{0, 0, 0, 0},      ttsl::SmallVector<uint32_t>{1, nheads, L, HD / 2}, step1);
            auto x2 = ttnn::slice(x, ttsl::SmallVector<uint32_t>{0, 0, 0, HD / 2}, ttsl::SmallVector<uint32_t>{1, nheads, L, HD},     step1);
            auto nx2 = ttnn::neg(x2);
            x2.deallocate();
            auto rot = ttnn::concat(std::vector<ttnn::Tensor>{nx2, x1}, -1);
            nx2.deallocate(); x1.deallocate();
            auto xc = ttnn::multiply(x, cos);
            auto rs = ttnn::multiply(rot, sin);
            rot.deallocate();
            auto out = ttnn::add(xc, rs);
            xc.deallocate(); rs.deallocate();
            return out;
        };

        std::vector<ttnn::Tensor> taps;
        taps.reserve(N_TAPS);
        bool prev_is_tap = false;

        for (uint32_t i = 0; i < N_LAYERS; ++i) {
            const auto& ly = layers_[i];
            auto n = ttnn::rms_norm(h, EPS, ly.in_norm, std::nullopt, std::nullopt, dram_mem, std::nullopt, kc_mm_);
            auto qkv = ttnn::matmul(n, ly.w_qkv, false, false, dram_mem, DT::BFLOAT16, std::nullopt, std::nullopt, kc_mm_);
            n.deallocate();

            auto qf = ttnn::slice(qkv, ttsl::SmallVector<uint32_t>{0, 0, 0, 0},              ttsl::SmallVector<uint32_t>{1, 1, L, NH * HD},            step1);
            auto kf = ttnn::slice(qkv, ttsl::SmallVector<uint32_t>{0, 0, 0, NH * HD},        ttsl::SmallVector<uint32_t>{1, 1, L, (NH + NKV) * HD},    step1);
            auto vf = ttnn::slice(qkv, ttsl::SmallVector<uint32_t>{0, 0, 0, (NH + NKV) * HD},ttsl::SmallVector<uint32_t>{1, 1, L, (NH + 2*NKV) * HD},  step1);
            qkv.deallocate();

            auto q = ttnn::permute(ttnn::reshape(qf, ttnn::Shape({1, L, NH, HD})), perm_bhld);
            qf.deallocate();
            auto k = ttnn::permute(ttnn::reshape(kf, ttnn::Shape({1, L, NKV, HD})), perm_bhld);
            kf.deallocate();
            auto v = ttnn::permute(ttnn::reshape(vf, ttnn::Shape({1, L, NKV, HD})), perm_bhld);
            vf.deallocate();

            auto qn = ttnn::rms_norm(q, EPS, ly.q_norm, std::nullopt, std::nullopt, dram_mem, std::nullopt, kc_mm_);
            q.deallocate();
            q = apply_rope(qn, NH);
            qn.deallocate();

            auto kn = ttnn::rms_norm(k, EPS, ly.k_norm, std::nullopt, std::nullopt, dram_mem, std::nullopt, kc_mm_);
            k.deallocate();
            k = apply_rope(kn, NKV);
            kn.deallocate();

            auto ao = ttnn::transformer::scaled_dot_product_attention(
                q, k, v, mask, false, scale, std::nullopt, dram_mem, std::nullopt, kc_sdpa_);
            q.deallocate(); k.deallocate(); v.deallocate();

            auto ap = ttnn::permute(ao, perm_bhld);
            ao.deallocate();
            auto af = ttnn::reshape(ap, ttnn::Shape({1, 1, L, NH * HD}));
            auto op = ttnn::matmul(af, ly.w_o, false, false, dram_mem, DT::BFLOAT16, std::nullopt, std::nullopt, kc_mm_);
            ap.deallocate();

            auto h_mid = ttnn::add(h, op);
            op.deallocate();
            if (!prev_is_tap) h.deallocate();
            h = std::move(h_mid);

            auto n2 = ttnn::rms_norm(h, EPS, ly.post_norm, std::nullopt, std::nullopt, dram_mem, std::nullopt, kc_mm_);
            auto gu = ttnn::matmul(n2, ly.w_gu, false, false, dram_mem, DT::BFLOAT16, std::nullopt, std::nullopt, kc_mm_);
            n2.deallocate();

            auto gate = ttnn::slice(gu, ttsl::SmallVector<uint32_t>{0, 0, 0, 0}, ttsl::SmallVector<uint32_t>{1, 1, L, M},     step1);
            auto up   = ttnn::slice(gu, ttsl::SmallVector<uint32_t>{0, 0, 0, M}, ttsl::SmallVector<uint32_t>{1, 1, L, 2 * M}, step1);
            gu.deallocate();

            auto sg = ttnn::silu(gate);
            gate.deallocate();
            auto gated = ttnn::multiply(sg, up);
            sg.deallocate(); up.deallocate();

            auto mlp = ttnn::matmul(gated, ly.w_down, false, false, dram_mem, DT::BFLOAT16, std::nullopt, std::nullopt, kc_mm_);
            gated.deallocate();

            auto h_next = ttnn::add(h, mlp);
            mlp.deallocate();
            h.deallocate();
            h = std::move(h_next);

            bool is_tap = ((i + 1) % 4 == 0); // layers 3, 7, 11, 15, 19, 23, 27, 31
            if (is_tap) {
                taps.push_back(h);
            }
            prev_is_tap = is_tap;
        }

        auto stacked = ttnn::concat(taps, -1);
        for (auto& t : taps) t.deallocate();
        cos.deallocate(); sin.deallocate(); mask.deallocate();

        // reshape returns view sharing stacked's buffer (do NOT deallocate stacked!)
        auto out = ttnn::reshape(stacked, ttnn::Shape({1, L, N_TAPS * D}));
        return {out, L, real_len};
    }

private:
    ttnn::MeshDevice* dev_;
    BpeTokenizer tok_;
    int32_t pad_id_ = -1;
    std::unique_ptr<Ttf3Reader> reader_;
    const uint16_t* embed_bf16_ = nullptr;
    size_t vocab_size_ = 0;
    uint32_t pad_multiple_ = PAD_MULTIPLE;
    ttnn::DeviceComputeKernelConfig kc_mm_, kc_sdpa_;
    std::vector<Layer> layers_;
};

} // namespace ttflux3
