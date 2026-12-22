// Copyright 2026 TrevSpacer
// SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
// No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>
#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>

#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/compute_kernel/compute_kernel_config.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/data_movement/pad/pad.hpp>
#include <ttnn/operations/data_movement/permute/permute.hpp>
#include <ttnn/operations/data_movement/reshape_view/reshape.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/data_movement/squeeze/squeeze.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/experimental/conv3d/conv3d.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/normalization/groupnorm/groupnorm.hpp>
#include <ttnn/operations/normalization/groupnorm/groupnorm_grid_utils.hpp>
#include <ttnn/operations/pool/upsample/upsample.hpp>
#include <ttnn/operations/transformer/sdpa/sdpa.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "image_io.hpp"
#include "ttflux3_io.hpp"

namespace ttflux3 {

namespace vae_detail {

static constexpr uint32_t TILE = 32;
static constexpr uint32_t GN_GROUPS = 32;
static constexpr float GN_EPS = 1e-6f;
static constexpr uint32_t GN_MAX_GRID_Y = 10;

inline tt::tt_metal::MemoryConfig dram_mem() {
    return tt::tt_metal::MemoryConfig(tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::DRAM);
}

// Safe tile reshape avoiding ttnn 0.81.1 tiled_reshape DRAM leak when width % 32 != 0
inline std::pair<ttnn::Tensor, bool> safe_tile_reshape(
    const ttnn::Tensor& x, const std::vector<uint32_t>& target_shape, uint32_t width_dim) {
    ttsl::SmallVector<uint32_t> sv(target_shape.begin(), target_shape.end());
    if (width_dim % TILE == 0) {
        return {ttnn::reshape(x, ttnn::Shape(sv)), false};
    }
    ttnn::Tensor x_rm = (x.layout() != tt::tt_metal::Layout::ROW_MAJOR)
                            ? ttnn::to_layout(x, tt::tt_metal::Layout::ROW_MAJOR)
                            : x;
    bool rm_owned = (x.layout() != tt::tt_metal::Layout::ROW_MAJOR);
    auto x_view = ttnn::reshape(x_rm, ttnn::Shape(sv));
    auto x_tile = ttnn::to_layout(x_view, tt::tt_metal::Layout::TILE);
    if (rm_owned && x_rm.is_allocated()) x_rm.deallocate();
    return {x_tile, true};
}

struct GnLayer {
    ttnn::Tensor w, b;
    uint32_t channels = 0;
    uint32_t nvc = 1;
    bool silu = false;
};

struct Conv3dLayer {
    ttnn::Tensor w, b;
    ttnn::experimental::prim::Conv3dConfig cfg;
    uint32_t c_out = 0;
};

struct Lin1x1Layer {
    ttnn::Tensor w, b;
    bool valid = false;
};

struct ResnetBlock {
    GnLayer norm1, norm2;
    Conv3dLayer conv1, conv2;
    Lin1x1Layer shortcut;
};

struct MidAttn {
    GnLayer norm;
    ttnn::Tensor qkv_w, qkv_b, out_w, out_b;
};

inline ttnn::Tensor run_gn(
    const ttnn::Tensor& x,
    const GnLayer& gn,
    const std::unordered_map<uint32_t, ttnn::Tensor>& masks,
    const ttnn::DeviceComputeKernelConfig& kc_gn) {
    const auto& shp = x.logical_shape();
    uint32_t b = shp[0], h = shp[1], w = shp[2], c = shp[3];
    uint32_t ht = (h * w + TILE - 1) / TILE;
    uint32_t nvc = std::max<uint32_t>(1, gn.nvc);

    ttnn::CoreGrid chosen(1, 1);
    uint32_t best_cores = 0;
    for (uint32_t gx : {8u, 4u, 2u, 1u}) {
        if (gx < nvc || gx % nvc != 0) continue;
        uint32_t vr_base = gx / nvc;
        for (uint32_t gy = GN_MAX_GRID_Y; gy >= 1; --gy) {
            uint32_t vr = vr_base * gy;
            if (vr <= ht && ht % vr == 0 && gx * gy > best_cores) {
                best_cores = gx * gy;
                chosen = ttnn::CoreGrid(gx, gy);
            }
        }
    }

    auto [x4, x4_owned] = safe_tile_reshape(x, {b, 1, h * w, c}, w);
    auto y_raw = ttnn::group_norm(
        x4, GN_GROUPS, GN_EPS, masks.at(c), gn.w, gn.b,
        dram_mem(), std::nullopt, chosen, false /*inplace*/,
        tt::tt_metal::Layout::TILE, -1 /*num_out_blocks*/, kc_gn, std::nullopt, true /*use_welford*/);
    if (x4_owned && x4.is_allocated()) x4.deallocate();

    if (gn.silu) {
        ttnn::silu(y_raw, dram_mem(), y_raw);
    }
    auto [y, y_owned] = safe_tile_reshape(y_raw, {b, h, w, c}, w);
    if (y_owned && y_raw.is_allocated()) y_raw.deallocate();
    return y;
}

inline ttnn::Tensor run_conv3d(
    ttnn::MeshDevice* dev,
    const ttnn::Tensor& x,
    const Conv3dLayer& cv,
    uint32_t stride,
    uint32_t pad,
    const ttnn::DeviceComputeKernelConfig& kc,
    bool out_tile = true) {
    const auto& shp = x.logical_shape();
    uint32_t n = shp[0], h = shp[1], w = shp[2], c = shp[3];
    bool rm_owned = (x.layout() != tt::tt_metal::Layout::ROW_MAJOR);
    ttnn::Tensor x_rm = rm_owned ? ttnn::to_layout(x, tt::tt_metal::Layout::ROW_MAJOR) : x;

    ttnn::Tensor x_pad = x_rm;
    bool pad_owned = false;
    uint32_t hp = h, wp = w;
    if (stride == 2) {
        // Asymmetric (0, 1, 0, 1) zero pad for stride-2 Conv3dDownsampler
        x_pad = ttnn::pad(x_rm, ttsl::SmallVector<std::array<uint32_t, 2>>{{0, 0}, {0, 1}, {0, 1}, {0, 0}}, 0.0f);
        pad_owned = true;
        hp = h + 1;
        wp = w + 1;
        if (rm_owned && x_rm.is_allocated()) { x_rm.deallocate(); rm_owned = false; }
    }

    auto x_5d = ttnn::reshape(x_pad, ttnn::Shape({n, 1, hp, wp, c}));
    auto y = ttnn::experimental::conv3d(
        x_5d, cv.w, dev, cv.b, cv.cfg, tt::tt_metal::DataType::BFLOAT16,
        cv.c_out, {1, 3, 3}, {1, stride, stride}, {0, pad, pad}, {1, 1, 1},
        "zeros", 1, dram_mem(), kc);
    if (pad_owned && x_pad.is_allocated()) x_pad.deallocate();
    if (rm_owned && x_rm.is_allocated()) x_rm.deallocate();

    const auto& ys = y.logical_shape();
    uint32_t h2 = ys[2], w2 = ys[3], c2 = ys[4];
    ttnn::Tensor y4 = (c2 % TILE == 0)
                          ? ttnn::reshape(y, ttnn::Shape({n, h2, w2, c2}))
                          : ttnn::squeeze(y, 1);
    if (!out_tile) {
        return y4;
    }
    auto yt = ttnn::to_layout(y4, tt::tt_metal::Layout::TILE);
    y.deallocate();
    return yt;
}

inline ttnn::Tensor run_lin1x1(
    const ttnn::Tensor& x, const Lin1x1Layer& lin, const ttnn::DeviceComputeKernelConfig& kc) {
    auto y = ttnn::matmul(x, lin.w, false, false, dram_mem(), tt::tt_metal::DataType::BFLOAT16,
                          std::nullopt, std::nullopt, kc);
    auto yb = ttnn::add(y, lin.b);
    y.deallocate();
    return yb;
}

inline ttnn::Tensor run_resnet(
    ttnn::MeshDevice* dev,
    const ttnn::Tensor& x,
    const ResnetBlock& rb,
    const std::unordered_map<uint32_t, ttnn::Tensor>& masks,
    const ttnn::DeviceComputeKernelConfig& kc_gn,
    const ttnn::DeviceComputeKernelConfig& kc_conv) {
    auto h1 = run_gn(x, rb.norm1, masks, kc_gn);
    auto h2 = run_conv3d(dev, h1, rb.conv1, 1, 1, kc_conv, true);
    h1.deallocate();
    auto h3 = run_gn(h2, rb.norm2, masks, kc_gn);
    h2.deallocate();
    auto h4 = run_conv3d(dev, h3, rb.conv2, 1, 1, kc_conv, true);
    h3.deallocate();
    if (rb.shortcut.valid) {
        auto sc = run_lin1x1(x, rb.shortcut, kc_conv);
        auto out = ttnn::add(sc, h4);
        sc.deallocate();
        h4.deallocate();
        return out;
    }
    auto out = ttnn::add(x, h4);
    h4.deallocate();
    return out;
}

inline ttnn::Tensor run_mid_attn(
    ttnn::MeshDevice* dev,
    const ttnn::Tensor& x,
    const MidAttn& ma,
    const std::unordered_map<uint32_t, ttnn::Tensor>& masks,
    const ttnn::DeviceComputeKernelConfig& kc_gn,
    const ttnn::DeviceComputeKernelConfig& kc_mm,
    const ttnn::DeviceComputeKernelConfig& kc_sdpa) {
    auto xn = run_gn(x, ma.norm, masks, kc_gn);
    auto qkv_raw = ttnn::matmul(xn, ma.qkv_w, false, false, dram_mem(), tt::tt_metal::DataType::BFLOAT16,
                                std::nullopt, std::nullopt, kc_mm);
    xn.deallocate();
    auto qkv = ttnn::add(qkv_raw, ma.qkv_b);
    qkv_raw.deallocate();

    const auto& shp = qkv.logical_shape();
    uint32_t n = shp[0], h = shp[1], w = shp[2], c = shp[3] / 3;
    const ttsl::SmallVector<uint32_t> st1{1, 1, 1, 1};
    auto q = ttnn::slice(qkv, ttsl::SmallVector<uint32_t>{0, 0, 0, 0},     ttsl::SmallVector<uint32_t>{n, h, w, c},     st1);
    auto k = ttnn::slice(qkv, ttsl::SmallVector<uint32_t>{0, 0, 0, c},     ttsl::SmallVector<uint32_t>{n, h, w, 2 * c}, st1);
    auto v = ttnn::slice(qkv, ttsl::SmallVector<uint32_t>{0, 0, 0, 2 * c}, ttsl::SmallVector<uint32_t>{n, h, w, 3 * c}, st1);
    qkv.deallocate();

    auto [q4, q_own] = safe_tile_reshape(q, {n, 1, h * w, c}, w);
    auto [k4, k_own] = safe_tile_reshape(k, {n, 1, h * w, c}, w);
    auto [v4, v_own] = safe_tile_reshape(v, {n, 1, h * w, c}, w);
    if (q_own) q.deallocate();
    if (k_own) k.deallocate();
    if (v_own) v.deallocate();

    auto grid = dev->compute_with_storage_grid_size();
    ttnn::operations::transformer::SDPAProgramConfig sdpa_pc{
        .compute_with_storage_grid_size = grid,
        .q_chunk_size = 128,
        .k_chunk_size = 128,
    };
    auto ao = ttnn::transformer::scaled_dot_product_attention(
        q4, k4, v4, std::nullopt, false, std::nullopt, std::nullopt, dram_mem(), sdpa_pc, kc_sdpa);
    q4.deallocate(); k4.deallocate(); v4.deallocate();

    auto pr_raw = ttnn::matmul(ao, ma.out_w, false, false, dram_mem(), tt::tt_metal::DataType::BFLOAT16,
                               std::nullopt, std::nullopt, kc_mm);
    ao.deallocate();
    auto pr = ttnn::add(pr_raw, ma.out_b);
    pr_raw.deallocate();

    auto [pr4, p_own] = safe_tile_reshape(pr, {n, h, w, c}, w);
    if (p_own) pr.deallocate();

    auto out = ttnn::add(pr4, x);
    pr4.deallocate();
    return out;
}

inline GnLayer load_gn(const Ttf3Reader& r, ttnn::MeshDevice* dev, const std::string& p, uint32_t C, bool silu) {
    GnLayer g;
    g.w = r.load_device(p + ".w", dev);
    g.b = r.load_device(p + ".b", dev);
    g.channels = C;
    g.nvc = ttnn::operations::normalization::compute_num_virtual_cols(dev->compute_with_storage_grid_size().x, GN_GROUPS, C);
    g.silu = silu;
    return g;
}

inline Conv3dLayer load_conv3d(
    const Ttf3Reader& r, const nlohmann::json& cm, ttnn::MeshDevice* dev, const std::string& p) {
    const auto& m = cm.at(p);
    auto grid = dev->compute_with_storage_grid_size();
    Conv3dLayer c;
    c.w = r.load_device(p + ".w", dev);
    c.b = r.load_device(p + ".b", dev);
    c.c_out = m.at("c_out").get<uint32_t>();
    c.cfg = ttnn::experimental::prim::Conv3dConfig(
        tt::tt_metal::DataType::BFLOAT16,
        tt::tt_metal::Layout::ROW_MAJOR,
        1 /*T_out_block*/,
        m.at("w_b").get<uint32_t>(),
        m.at("h_b").get<uint32_t>(),
        m.at("cout_b").get<uint32_t>(),
        m.at("cin_b").get<uint32_t>(),
        {1, 1, 1},
        32,
        grid,
        false);
    return c;
}

inline Lin1x1Layer load_lin(const Ttf3Reader& r, ttnn::MeshDevice* dev, const std::string& p) {
    return {r.load_device(p + ".w", dev), r.load_device(p + ".b", dev), true};
}

} // namespace vae_detail

// =========================================================================
// Pure C++20 518ms / 56.0 dB Conv3d + Welford HiFi4/FP32 Flux2VaeDecoder
// =========================================================================
class ModelVaeDecoder {
public:
    explicit ModelVaeDecoder(ttnn::MeshDevice* dev) : dev_(dev) {}

    void load(const std::string& weights_path) {
        reader_ = std::make_unique<Ttf3Reader>(weights_path);
        auto [cm_ptr, cm_sz] = reader_->host_span<uint8_t>("conv_meta_json");
        auto cm = nlohmann::json::parse(std::string(reinterpret_cast<const char*>(cm_ptr), cm_sz));

        kc_conv_ = ttnn::init_device_compute_kernel_config(
            dev_->arch(), std::nullopt, tt::tt_metal::MathFidelity::HiFi2, false, true, true);
        kc_conv_out_ = ttnn::init_device_compute_kernel_config(
            dev_->arch(), std::nullopt, tt::tt_metal::MathFidelity::HiFi4, false, true, true);
        kc_gn_ = ttnn::init_device_compute_kernel_config(
            dev_->arch(), std::nullopt, tt::tt_metal::MathFidelity::HiFi4, false, true, false);
        kc_sdpa_ = ttnn::init_device_compute_kernel_config(
            dev_->arch(), std::nullopt, tt::tt_metal::MathFidelity::HiFi2, false, true, false);

        bn_mean_ = reader_->load_device("bn_mean", dev_);
        bn_std_  = reader_->load_device("bn_std", dev_);
        for (uint32_t C : {128u, 256u, 512u}) {
            masks_[C] = reader_->load_device("gn_mask_" + std::to_string(C), dev_);
        }
        post_quant_ = vae_detail::load_lin(*reader_, dev_, "post_quant_conv");
        conv_in_ = vae_detail::load_conv3d(*reader_, cm, dev_, "conv_in");

        for (int r = 0; r < 2; ++r) {
            std::string p = "mid.res" + std::to_string(r);
            mid_res_[r].norm1 = vae_detail::load_gn(*reader_, dev_, p + ".norm1", 512, true);
            mid_res_[r].conv1 = vae_detail::load_conv3d(*reader_, cm, dev_, p + ".conv1");
            mid_res_[r].norm2 = vae_detail::load_gn(*reader_, dev_, p + ".norm2", 512, true);
            mid_res_[r].conv2 = vae_detail::load_conv3d(*reader_, cm, dev_, p + ".conv2");
        }
        mid_attn_.norm  = vae_detail::load_gn(*reader_, dev_, "mid.attn.norm", 512, false);
        mid_attn_.qkv_w = reader_->load_device("mid.attn.qkv_w", dev_);
        mid_attn_.qkv_b = reader_->load_device("mid.attn.qkv_b", dev_);
        mid_attn_.out_w = reader_->load_device("mid.attn.out.w", dev_);
        mid_attn_.out_b = reader_->load_device("mid.attn.out.b", dev_);

        const std::array<std::pair<uint32_t, uint32_t>, 4> chs = {{{512, 512}, {512, 512}, {512, 256}, {256, 128}}};
        for (int u = 0; u < 4; ++u) {
            auto [ci0, co] = chs[u];
            for (int r = 0; r < 3; ++r) {
                std::string p = "up" + std::to_string(u) + ".res" + std::to_string(r);
                uint32_t ci = (r == 0) ? ci0 : co;
                auto& rb = up_blocks_[u].res[r];
                rb.norm1 = vae_detail::load_gn(*reader_, dev_, p + ".norm1", ci, true);
                rb.conv1 = vae_detail::load_conv3d(*reader_, cm, dev_, p + ".conv1");
                rb.norm2 = vae_detail::load_gn(*reader_, dev_, p + ".norm2", co, true);
                rb.conv2 = vae_detail::load_conv3d(*reader_, cm, dev_, p + ".conv2");
                if (ci != co) rb.shortcut = vae_detail::load_lin(*reader_, dev_, p + ".shortcut");
            }
            if (u < 3) {
                up_blocks_[u].has_up = true;
                up_blocks_[u].up = vae_detail::load_conv3d(*reader_, cm, dev_, "up" + std::to_string(u) + ".up");
            }
        }
        conv_norm_out_ = vae_detail::load_gn(*reader_, dev_, "conv_norm_out", 128, true);
        conv_out_ = vae_detail::load_conv3d(*reader_, cm, dev_, "conv_out");
        tt::tt_metal::distributed::Synchronize(dev_, std::nullopt);
    }

    // On-device BN denorm + unpatchify: [1, (H/16)*(W/16), 128] -> [1, H/8, W/8, 32] TILE BF16
    ttnn::Tensor preprocess_and_unpatchify(const ttnn::Tensor& lat_tokens, uint32_t lat_h, uint32_t lat_w) const {
        auto zs = ttnn::multiply(lat_tokens, bn_std_);
        auto zn = ttnn::add(zs, bn_mean_);
        zs.deallocate();
        auto z_rm = ttnn::to_layout(zn, tt::tt_metal::Layout::ROW_MAJOR);
        zn.deallocate();
        auto z6 = ttnn::reshape(z_rm, ttnn::Shape({1, lat_h / 2, lat_w / 2, 32, 2, 2}));
        auto zp = ttnn::permute(z6, ttsl::SmallVector<int64_t>{0, 1, 4, 2, 5, 3});
        z_rm.deallocate();
        auto z4 = ttnn::reshape(zp, ttnn::Shape({1, lat_h, lat_w, 32}));
        auto z_tile = ttnn::to_layout(z4, tt::tt_metal::Layout::TILE);
        zp.deallocate();
        return z_tile;
    }

    // Decode latent [1, H/8, W/8, 32] TILE BF16 -> ImageRGB (H x W x 3 uint8) via on-device uint8 postprocess!
    ImageRGB decode_latent_to_rgb(const ttnn::Tensor& z_in, uint32_t out_h, uint32_t out_w) const {
        const bool dbg = (std::getenv("FLUX3_VAE_TIMING") != nullptr);
        auto sync_ms = [&](auto& tp) {
            tt::tt_metal::distributed::Synchronize(dev_, std::nullopt);
            auto now = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(now - tp).count();
            tp = now;
            return ms;
        };
        auto tp = std::chrono::steady_clock::now();
        auto x = vae_detail::run_lin1x1(z_in, post_quant_, kc_conv_);
        { auto nxt = vae_detail::run_conv3d(dev_, x, conv_in_, 1, 1, kc_conv_, true); x.deallocate(); x = std::move(nxt); }
        { auto nxt = vae_detail::run_resnet(dev_, x, mid_res_[0], masks_, kc_gn_, kc_conv_); x.deallocate(); x = std::move(nxt); }
        { auto nxt = vae_detail::run_mid_attn(dev_, x, mid_attn_, masks_, kc_gn_, kc_conv_, kc_sdpa_); x.deallocate(); x = std::move(nxt); }
        { auto nxt = vae_detail::run_resnet(dev_, x, mid_res_[1], masks_, kc_gn_, kc_conv_); x.deallocate(); x = std::move(nxt); }

        double t_mid = dbg ? sync_ms(tp) : 0.0;
        double t_up[4] = {};
        for (int u = 0; u < 4; ++u) {
            for (int r = 0; r < 3; ++r) {
                auto nxt = vae_detail::run_resnet(dev_, x, up_blocks_[u].res[r], masks_, kc_gn_, kc_conv_);
                x.deallocate();
                x = std::move(nxt);
            }
            if (up_blocks_[u].has_up) {
                // Convert to ROW_MAJOR before upsample -> conv3d (skips extra RM->TILE->RM!)
                auto x_rm = (x.layout() != tt::tt_metal::Layout::ROW_MAJOR)
                                ? ttnn::to_layout(x, tt::tt_metal::Layout::ROW_MAJOR)
                                : x;
                if (x.layout() != tt::tt_metal::Layout::ROW_MAJOR) x.deallocate();
                auto x_up = ttnn::upsample(x_rm, 2, "nearest", vae_detail::dram_mem());
                x_rm.deallocate();
                auto nxt = vae_detail::run_conv3d(dev_, x_up, up_blocks_[u].up, 1, 1, kc_conv_, true);
                x_up.deallocate();
                x = std::move(nxt);
            }
            if (dbg) t_up[u] = sync_ms(tp);
        }

        if (dbg) { std::printf("  [VAE_STAGE] mid=%.1fms up0=%.1f up1=%.1f up2=%.1f up3=%.1f", t_mid, t_up[0], t_up[1], t_up[2], t_up[3]); }
        { auto nxt = vae_detail::run_gn(x, conv_norm_out_, masks_, kc_gn_); x.deallocate(); x = std::move(nxt); }
        // conv_out runs HiFi4 + FP32 acc -> 56.0 dB! Keep ROW_MAJOR BF16 (13.7 MB vs 147 MB tiled!)
        auto out_rm = vae_detail::run_conv3d(dev_, x, conv_out_, 1, 1, kc_conv_out_, false);
        x.deallocate();

        double t_cout = dbg ? sync_ms(tp) : 0.0;
        // Coalesce 2.3M tiny 6-byte [H, W, 3] pages into out_h contiguous rows [1, 1, H, W*3] (~8x faster DMA!)
        auto out_flat = ttnn::reshape(out_rm, ttnn::Shape({1, 1, out_h, out_w * 3}));
        auto bf16_vec = out_flat.cpu().to_vector<bfloat16>();
        out_flat.deallocate();
        out_rm.deallocate();
        tt::tt_metal::distributed::Synchronize(dev_, std::nullopt);
        double t_d2h = dbg ? sync_ms(tp) : 0.0;
        if (dbg) { std::printf(" cout=%.1f d2h=%.1f ms\n", t_cout, t_d2h); std::fflush(stdout); }

        // Exact mirror of f3h.postprocess: clamp(bf16 * 0.5 + 0.5, 0, 1) * 255 -> round-half-even -> uint8
        const size_t n_px = size_t(out_h) * out_w;
        ImageRGB img{int(out_w), int(out_h), std::vector<uint8_t>(n_px * 3)};
        const uint32_t stride_c = static_cast<uint32_t>(bf16_vec.size() / n_px);
        auto conv_u8 = [](bfloat16 v) -> uint8_t {
            float f = static_cast<float>(v) * 0.5f + 0.5f;
            if (f <= 0.0f) return 0;
            if (f >= 1.0f) return 255;
            return static_cast<uint8_t>(std::nearbyintf(f * 255.0f));
        };
        if (stride_c == 3) {
            const size_t n_el = n_px * 3;
            for (size_t i = 0; i < n_el; ++i) img.rgb[i] = conv_u8(bf16_vec[i]);
        } else {
            for (size_t px = 0; px < n_px; ++px) {
                img.rgb[px * 3 + 0] = conv_u8(bf16_vec[px * stride_c + 0]);
                img.rgb[px * 3 + 1] = conv_u8(bf16_vec[px * stride_c + 1]);
                img.rgb[px * 3 + 2] = conv_u8(bf16_vec[px * stride_c + 2]);
            }
        }
        return img;
    }

    ImageRGB decode_tokens_to_rgb(const ttnn::Tensor& lat_tokens, uint32_t out_h, uint32_t out_w) const {
        auto z = preprocess_and_unpatchify(lat_tokens, out_h / 8, out_w / 8);
        auto img = decode_latent_to_rgb(z, out_h, out_w);
        z.deallocate();
        return img;
    }

private:
    struct UpBlock {
        std::array<vae_detail::ResnetBlock, 3> res;
        bool has_up = false;
        vae_detail::Conv3dLayer up;
    };

    ttnn::MeshDevice* dev_;
    std::unique_ptr<Ttf3Reader> reader_;
    ttnn::DeviceComputeKernelConfig kc_conv_, kc_conv_out_, kc_gn_, kc_sdpa_;
    ttnn::Tensor bn_mean_, bn_std_;
    std::unordered_map<uint32_t, ttnn::Tensor> masks_;
    vae_detail::Lin1x1Layer post_quant_;
    vae_detail::Conv3dLayer conv_in_, conv_out_;
    std::array<vae_detail::ResnetBlock, 2> mid_res_;
    vae_detail::MidAttn mid_attn_;
    std::array<UpBlock, 4> up_blocks_;
    vae_detail::GnLayer conv_norm_out_;
};

// =========================================================================
// Pure C++20 Zero-L1_SMALL 100%-Conv3d Flux2VaeEncoder (~67 MiB DRAM)
// =========================================================================
class ModelVaeEncoder {
public:
    explicit ModelVaeEncoder(ttnn::MeshDevice* dev) : dev_(dev) {}

    void load(const std::string& weights_path) {
        reader_ = std::make_unique<Ttf3Reader>(weights_path);
        auto [cm_ptr, cm_sz] = reader_->host_span<uint8_t>("conv_meta_json");
        auto cm = nlohmann::json::parse(std::string(reinterpret_cast<const char*>(cm_ptr), cm_sz));

        kc_h2_ = ttnn::init_device_compute_kernel_config(
            dev_->arch(), std::nullopt, tt::tt_metal::MathFidelity::HiFi2, false, true, true);
        kc_h4_ = ttnn::init_device_compute_kernel_config(
            dev_->arch(), std::nullopt, tt::tt_metal::MathFidelity::HiFi4, false, true, true);
        kc_gn_ = ttnn::init_device_compute_kernel_config(
            dev_->arch(), std::nullopt, tt::tt_metal::MathFidelity::HiFi4, false, true, false);
        kc_sdpa_ = ttnn::init_device_compute_kernel_config(
            dev_->arch(), std::nullopt, tt::tt_metal::MathFidelity::HiFi2, false, true, false);

        bn_mean_ = reader_->load_device("bn_mean", dev_);
        bn_std_  = reader_->load_device("bn_std", dev_);
        for (uint32_t C : {128u, 256u, 512u}) {
            masks_[C] = reader_->load_device("gn_mask_" + std::to_string(C), dev_);
        }
        conv_in_ = vae_detail::load_conv3d(*reader_, cm, dev_, "conv_in");

        const std::array<std::pair<uint32_t, uint32_t>, 4> chs = {{{128, 128}, {128, 256}, {256, 512}, {512, 512}}};
        for (int d = 0; d < 4; ++d) {
            auto [ci0, co] = chs[d];
            for (int r = 0; r < 2; ++r) {
                std::string p = "down" + std::to_string(d) + ".res" + std::to_string(r);
                uint32_t ci = (r == 0) ? ci0 : co;
                auto& rb = down_blocks_[d].res[r];
                rb.norm1 = vae_detail::load_gn(*reader_, dev_, p + ".norm1", ci, true);
                rb.conv1 = vae_detail::load_conv3d(*reader_, cm, dev_, p + ".conv1");
                rb.norm2 = vae_detail::load_gn(*reader_, dev_, p + ".norm2", co, true);
                rb.conv2 = vae_detail::load_conv3d(*reader_, cm, dev_, p + ".conv2");
                if (ci != co) rb.shortcut = vae_detail::load_lin(*reader_, dev_, p + ".shortcut");
            }
            if (d < 3) {
                down_blocks_[d].has_ds = true;
                down_blocks_[d].down = vae_detail::load_conv3d(*reader_, cm, dev_, "down" + std::to_string(d) + ".down");
            }
        }
        for (int r = 0; r < 2; ++r) {
            std::string p = "mid.res" + std::to_string(r);
            mid_res_[r].norm1 = vae_detail::load_gn(*reader_, dev_, p + ".norm1", 512, true);
            mid_res_[r].conv1 = vae_detail::load_conv3d(*reader_, cm, dev_, p + ".conv1");
            mid_res_[r].norm2 = vae_detail::load_gn(*reader_, dev_, p + ".norm2", 512, true);
            mid_res_[r].conv2 = vae_detail::load_conv3d(*reader_, cm, dev_, p + ".conv2");
        }
        mid_attn_.norm  = vae_detail::load_gn(*reader_, dev_, "mid.attn.norm", 512, false);
        mid_attn_.qkv_w = reader_->load_device("mid.attn.qkv_w", dev_);
        mid_attn_.qkv_b = reader_->load_device("mid.attn.qkv_b", dev_);
        mid_attn_.out_w = reader_->load_device("mid.attn.out.w", dev_);
        mid_attn_.out_b = reader_->load_device("mid.attn.out.b", dev_);
        conv_norm_out_  = vae_detail::load_gn(*reader_, dev_, "conv_norm_out", 512, true);
        conv_out_       = vae_detail::load_conv3d(*reader_, cm, dev_, "conv_out");
        quant_conv_     = vae_detail::load_lin(*reader_, dev_, "quant_conv");
        tt::tt_metal::distributed::Synchronize(dev_, std::nullopt);
    }

    // Encode fitted ImageRGB (w, h multiples of 16) -> [1, (h/16)*(w/16), 128] normalized BF16 TILE tokens on device!
    ttnn::Tensor encode_image_to_tokens(const ImageRGB& img) const {
        namespace ttm = tt::tt_metal;
        const uint32_t H = static_cast<uint32_t>(img.h);
        const uint32_t W = static_cast<uint32_t>(img.w);
        // Pad RGB 3 -> 32 channels in [-1, 1] BF16 ROW_MAJOR
        std::vector<bfloat16> in_buf(size_t(H) * W * 32, bfloat16(0.0f));
        for (size_t px = 0; px < size_t(H) * W; ++px) {
            in_buf[px * 32 + 0] = bfloat16(float(img.rgb[px * 3 + 0]) / 127.5f - 1.0f);
            in_buf[px * 32 + 1] = bfloat16(float(img.rgb[px * 3 + 1]) / 127.5f - 1.0f);
            in_buf[px * 32 + 2] = bfloat16(float(img.rgb[px * 3 + 2]) / 127.5f - 1.0f);
        }
        ttm::TensorSpec in_spec(ttnn::Shape({1, H, W, 32}),
            ttm::TensorLayout(ttm::DataType::BFLOAT16, ttm::PageConfig(ttm::Layout::ROW_MAJOR), vae_detail::dram_mem()));
        auto x_in = ttnn::Tensor::from_vector(in_buf, in_spec, dev_);

        auto x = vae_detail::run_conv3d(dev_, x_in, conv_in_, 1, 1, kc_h4_, true);
        x_in.deallocate();

        for (int d = 0; d < 4; ++d) {
            for (int r = 0; r < 2; ++r) {
                auto nxt = vae_detail::run_resnet(dev_, x, down_blocks_[d].res[r], masks_, kc_gn_, kc_h2_);
                x.deallocate();
                x = std::move(nxt);
            }
            if (down_blocks_[d].has_ds) {
                auto nxt = vae_detail::run_conv3d(dev_, x, down_blocks_[d].down, 2, 0, kc_h2_, true);
                x.deallocate();
                x = std::move(nxt);
            }
        }
        { auto nxt = vae_detail::run_resnet(dev_, x, mid_res_[0], masks_, kc_gn_, kc_h2_); x.deallocate(); x = std::move(nxt); }
        { auto nxt = vae_detail::run_mid_attn(dev_, x, mid_attn_, masks_, kc_gn_, kc_h2_, kc_sdpa_); x.deallocate(); x = std::move(nxt); }
        { auto nxt = vae_detail::run_resnet(dev_, x, mid_res_[1], masks_, kc_gn_, kc_h2_); x.deallocate(); x = std::move(nxt); }
        { auto nxt = vae_detail::run_gn(x, conv_norm_out_, masks_, kc_gn_); x.deallocate(); x = std::move(nxt); }
        { auto nxt = vae_detail::run_conv3d(dev_, x, conv_out_, 1, 1, kc_h4_, true); x.deallocate(); x = std::move(nxt); }

        auto moments = vae_detail::run_lin1x1(x, quant_conv_, kc_h2_);
        x.deallocate();

        uint32_t h8 = moments.logical_shape()[1], w8 = moments.logical_shape()[2];
        auto mean = ttnn::slice(moments, ttsl::SmallVector<uint32_t>{0, 0, 0, 0},
                                ttsl::SmallVector<uint32_t>{1, h8, w8, 32}, ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
        moments.deallocate();

        // Patchify: (1, h8, w8, 32) -> (1, h8/2, 2, w8/2, 2, 32) -> permute(0,1,3,5,2,4) -> (1, n_tok, 128)
        auto mean_rm = ttnn::to_layout(mean, ttm::Layout::ROW_MAJOR);
        mean.deallocate();
        auto p6 = ttnn::reshape(mean_rm, ttnn::Shape({1, h8 / 2, 2, w8 / 2, 2, 32}));
        auto pp = ttnn::permute(p6, ttsl::SmallVector<int64_t>{0, 1, 3, 5, 2, 4});
        mean_rm.deallocate();
        auto toks_rm = ttnn::reshape(pp, ttnn::Shape({1, (h8 / 2) * (w8 / 2), 128}));
        auto toks = ttnn::to_layout(toks_rm, ttm::Layout::TILE);
        pp.deallocate();

        auto sub = ttnn::subtract(toks, bn_mean_);
        toks.deallocate();
        auto normed = ttnn::divide(sub, bn_std_);
        sub.deallocate();
        return normed;
    }

private:
    struct DownBlock {
        std::array<vae_detail::ResnetBlock, 2> res;
        bool has_ds = false;
        vae_detail::Conv3dLayer down;
    };

    ttnn::MeshDevice* dev_;
    std::unique_ptr<Ttf3Reader> reader_;
    ttnn::DeviceComputeKernelConfig kc_h2_, kc_h4_, kc_gn_, kc_sdpa_;
    ttnn::Tensor bn_mean_, bn_std_;
    std::unordered_map<uint32_t, ttnn::Tensor> masks_;
    vae_detail::Conv3dLayer conv_in_, conv_out_;
    std::array<DownBlock, 4> down_blocks_;
    std::array<vae_detail::ResnetBlock, 2> mid_res_;
    vae_detail::MidAttn mid_attn_;
    vae_detail::GnLayer conv_norm_out_;
    vae_detail::Lin1x1Layer quant_conv_;
};

} // namespace ttflux3
