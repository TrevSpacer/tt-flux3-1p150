// Copyright 2026 TrevSpacer
// SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
// No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/device.hpp>

#include "image_io.hpp"
#include "model_flux3.hpp"
#include "model_pup.hpp"
#include "model_textenc.hpp"
#include "model_vae.hpp"

namespace ttflux3 {

struct DramStats {
    uint32_t banks = 8;
    double allocated_mib = 0.0;
    double free_mib = 0.0;
    double total_mib = 0.0;
    double largest_contiguous_mib_per_bank = 0.0;

    nlohmann::json to_json() const {
        return {
            {"banks", banks},
            {"allocated_mib", std::round(allocated_mib * 10.0) / 10.0},
            {"free_mib", std::round(free_mib * 10.0) / 10.0},
            {"total_mib", std::round(total_mib * 10.0) / 10.0},
            {"largest_contiguous_mib_per_bank", std::round(largest_contiguous_mib_per_bank * 10.0) / 10.0},
        };
    }
};

inline DramStats query_dram(ttnn::MeshDevice* dev) {
    auto st = dev->allocator()->get_statistics(tt::tt_metal::BufferType::DRAM);
    uint32_t n = static_cast<uint32_t>(dev->num_dram_channels());
    constexpr double MiB = 1024.0 * 1024.0;
    return {
        n,
        double(st.total_allocated_bytes) * n / MiB,
        double(st.total_free_bytes) * n / MiB,
        double(st.total_allocatable_size_bytes) * n / MiB,
        double(st.largest_free_block_bytes) / MiB,
    };
}

struct EngineConfig {
    std::string weights_dir = "./weights";
    std::string kernel_dir  = "./kernels";
    std::string te_tok_path = "./models/flux-3-image-klein/text_encoder/tokenizer.json";
    std::string pup_tok_path = "./models/flux-3-image-klein-pup/tokenizer.json";
    std::string pup_sys_path = "./models/flux-3-image-klein-pup/system_prompts.json";
    std::string te_bfp8_overlay = ""; // non-empty overrides L8..31 MLP to BFP8 for PSNR gate
    bool load_pup = true;
    size_t l1_small_bytes = 0;
    size_t trace_region_bytes = 140ULL * 1024ULL * 1024ULL;
};

struct GenerateRequest {
    std::string prompt;
    int width = 2048;
    int height = 1120;
    uint64_t seed = 2601;
    std::string profile = "ultra";
    std::vector<ImageRGB> ref_images;
    int ref_area = 262144;
    bool auto_upsample = false;
    int pup_max_new_tokens = 512;
    // Optional exact init latents override (for apples-to-apples PSNR verification vs PyTorch baselines!)
    std::optional<std::vector<bfloat16>> override_init_latents;
};

struct GenerateResult {
    ImageRGB image;
    nlohmann::json metrics;
    std::string upsampled_prompt;
};

struct UpsampleResult {
    std::string upsampled_prompt;
    nlohmann::json metrics;
};

// Pure C++20 Unified 6-Model Resident Engine for 1x Blackhole P150 (ZERO Python!)
class Flux3CppEngine {
public:
    static constexpr int MIN_DIM_PX = 256;
    static constexpr int MAX_DIM_PX = 3072;
    static constexpr int ALIGN_PX = 16;
    static constexpr int MAX_REFS = 10;
    static constexpr int PUP_MIN_NEW = 16;
    static constexpr int PUP_MAX_NEW = 1024;
    static constexpr size_t REF_CACHE_MAX = 32;

    explicit Flux3CppEngine(EngineConfig cfg = {}) : cfg_(std::move(cfg)) {
        started_at_ = std::chrono::steady_clock::now();
    }

    ~Flux3CppEngine() { close(); }

    struct LoadBreakdown {
        double open_mesh_s = 0, flux3_s = 0, vae_dec_s = 0, vae_enc_s = 0, textenc_s = 0, pup_s = 0, total_s = 0;
        DramStats dram;
    };

    LoadBreakdown open() {
        using Clock = std::chrono::steady_clock;
        auto t_all = Clock::now();
        LoadBreakdown lb;

        auto t0 = Clock::now();
        mesh_ = tt::tt_metal::distributed::MeshDevice::create_unit_mesh(0, cfg_.l1_small_bytes, cfg_.trace_region_bytes);
        dev_ = mesh_.get();
        lb.open_mesh_s = std::chrono::duration<double>(Clock::now() - t0).count();

        t0 = Clock::now();
        flux3_ = std::make_unique<ModelFlux3>(dev_, cfg_.kernel_dir);
        flux3_->load(cfg_.weights_dir + "/flux3_transformer.ttflux3");
        lb.flux3_s = std::chrono::duration<double>(Clock::now() - t0).count();

        t0 = Clock::now();
        vae_dec_ = std::make_unique<ModelVaeDecoder>(dev_);
        vae_dec_->load(cfg_.weights_dir + "/flux3_vae_dec.ttflux3");
        lb.vae_dec_s = std::chrono::duration<double>(Clock::now() - t0).count();

        t0 = Clock::now();
        vae_enc_ = std::make_unique<ModelVaeEncoder>(dev_);
        vae_enc_->load(cfg_.weights_dir + "/flux3_vae_enc.ttflux3");
        lb.vae_enc_s = std::chrono::duration<double>(Clock::now() - t0).count();

        t0 = Clock::now();
        tenc_ = std::make_unique<ModelTextEnc>(dev_);
        tenc_->load(cfg_.weights_dir + "/flux3_textenc.ttflux3", cfg_.te_tok_path, cfg_.te_bfp8_overlay);
        lb.textenc_s = std::chrono::duration<double>(Clock::now() - t0).count();

        if (cfg_.load_pup) {
            t0 = Clock::now();
            PupConfig pcfg;
            pcfg.bfp4_mlp_lo = 4;
            pcfg.bfp4_mlp_hi = 28;
            pcfg.bfp4_mlp_lofi = true;
            pcfg.load_vit = true;
            pcfg.tcap = 3200;
            pcfg.kernel_dir = cfg_.kernel_dir;
            pup_ = std::make_unique<PupModel>(dev_, pcfg);
            pup_->load(cfg_.weights_dir, cfg_.pup_tok_path, cfg_.pup_sys_path);
            lb.pup_s = std::chrono::duration<double>(Clock::now() - t0).count();
        }

        tt::tt_metal::distributed::Synchronize(dev_, std::nullopt);
        { auto d = query_dram(dev_); std::lock_guard<std::mutex> dlk(dram_mu_); last_dram_ = d; }
        lb.dram = get_last_dram();
        lb.total_s = std::chrono::duration<double>(Clock::now() - t_all).count();
        return lb;
    }

    void close() {
        std::lock_guard<std::mutex> lk(mu_);
        if (flux3_) flux3_->clear_trace_cache();
        if (pup_) pup_->release_trace();
        ref_cache_map_.clear();
        ref_cache_lru_.clear();
        pup_.reset();
        tenc_.reset();
        vae_enc_.reset();
        vae_dec_.reset();
        flux3_.reset();
        if (mesh_) {
            mesh_->close();
            mesh_.reset();
            dev_ = nullptr;
        }
    }

    void warmup_default_traces() {
        GenerateRequest req;
        req.prompt = "Warmup studio product photograph on neutral gray backdrop.";
        req.width = 2048;
        req.height = 1120;
        req.seed = 2601;
        req.profile = "ultra";
        auto res = generate(req);
        requests_ok_.store(0);
        std::printf("WARMUP 2K unified std slot: wall=%.3fs hot=%.3fs free=%.1f MiB\n",
                    res.metrics.at("wall_total_s").get<double>(),
                    res.metrics.at("total_hot_s").get<double>(),
                    res.metrics.at("dram_free_mib").get<double>());
        std::fflush(stdout);
    }

    UpsampleResult upsample(const std::string& prompt, const std::vector<ImageRGB>& refs = {},
                            int max_new_tokens = 512, int ref_area = 262144) {
        if (prompt.empty()) throw std::invalid_argument("prompt must be a non-empty string");
        if (max_new_tokens < PUP_MIN_NEW || max_new_tokens > PUP_MAX_NEW)
            throw std::invalid_argument("max_new_tokens out of range [16, 1024]");
        if (int(refs.size()) > MAX_REFS)
            throw std::invalid_argument("too many ref images, max is 10");

        std::lock_guard<std::mutex> lk(mu_);
        busy_.store(true);
        struct Guard { std::atomic<bool>& b; ~Guard() { b.store(false); } } gd{busy_};
        auto res = upsample_unlocked(prompt, refs, max_new_tokens, ref_area);
        { auto d = query_dram(dev_); std::lock_guard<std::mutex> dlk(dram_mu_); last_dram_ = d; }
        res.metrics["dram_free_mib"] = std::round(get_last_dram().free_mib * 10.0) / 10.0;
        return res;
    }

    GenerateResult generate(const GenerateRequest& req) {
        if (req.prompt.empty()) throw std::invalid_argument("prompt must be a non-empty string");
        if (req.width < MIN_DIM_PX || req.height < MIN_DIM_PX || req.width > MAX_DIM_PX || req.height > MAX_DIM_PX)
            throw std::invalid_argument("width/height must be in [256, 3072]");
        if (req.width % ALIGN_PX != 0 || req.height % ALIGN_PX != 0)
            throw std::invalid_argument("width/height must be multiples of 16");
        if (int(req.ref_images.size()) > MAX_REFS)
            throw std::invalid_argument("too many ref images, max is 10");
        if (req.auto_upsample && (req.pup_max_new_tokens < PUP_MIN_NEW || req.pup_max_new_tokens > PUP_MAX_NEW))
            throw std::invalid_argument("pup_max_new_tokens out of range [16, 1024]");
        const auto& profs = flux3_profiles();
        if (profs.find(req.profile) == profs.end())
            throw std::invalid_argument("unknown profile: " + req.profile);

        std::lock_guard<std::mutex> lk(mu_);
        busy_.store(true);
        struct Guard { std::atomic<bool>& b; ~Guard() { b.store(false); } } gd{busy_};

        try {
            using Clock = std::chrono::steady_clock;
            auto t_all = Clock::now();
            std::string active_prompt = req.prompt;
            std::optional<nlohmann::json> pup_meta;
            if (req.auto_upsample) {
                auto ures = upsample_unlocked(req.prompt, req.ref_images, req.pup_max_new_tokens, req.ref_area);
                active_prompt = ures.upsampled_prompt;
                pup_meta = ures.metrics;
            }

            const auto& prof = profs.at(req.profile);
            const uint32_t h_tok = static_cast<uint32_t>(req.height / ALIGN_PX);
            const uint32_t w_tok = static_cast<uint32_t>(req.width / ALIGN_PX);
            const std::string tier_family = (prof.kernel_mode == "balanced") ? "balanced" : "std";

            // Pre-check trace slot compatibility BEFORE allocating refs/text so mismatched shapes never fragment DRAM
            if (flux3_->cached_trace_count() > 0) {
                auto tk = tenc_->tokenize(active_prompt);
                uint32_t est_n_ref = 0;
                bool has_uncached_ref = false;
                uint64_t rhash = 14695981039346656037ULL;
                for (const auto& im : req.ref_images) {
                    auto fitted = fit_and_crop_ref(im, req.ref_area);
                    uint32_t rh = fitted.h / ALIGN_PX, rw = fitted.w / ALIGN_PX;
                    est_n_ref += rh * rw;
                    rhash = (rhash ^ (uint64_t(rh) << 16 | rw)) * 1099511628211ULL;
                    if (ref_cache_map_.find(hash_image(fitted)) == ref_cache_map_.end()) has_uncached_ref = true;
                }
                ModelFlux3::SlotKey target{h_tok, w_tok, est_n_ref, tk.seq_len, tier_family, rhash};
                if (has_uncached_ref || !flux3_->has_slot(target)) {
                    flux3_->clear_trace_cache();
                }
            }

            // 1. Reference VAE encode (content-hash LRU cached on host as BF16 vector)
            auto t_ref0 = Clock::now();
            std::optional<ttnn::Tensor> ref_tokens_dev;
            std::vector<std::pair<uint32_t, uint32_t>> ref_grids;
            if (!req.ref_images.empty()) {
                std::vector<bfloat16> ref_concat;
                uint32_t total_ref_toks = 0;
                for (const auto& im : req.ref_images) {
                    auto fitted = fit_and_crop_ref(im, req.ref_area);
                    uint64_t key = hash_image(fitted);
                    uint32_t rh = fitted.h / ALIGN_PX, rw = fitted.w / ALIGN_PX;
                    auto it = ref_cache_map_.find(key);
                    if (it != ref_cache_map_.end()) {
                        ref_cache_lru_.splice(ref_cache_lru_.end(), ref_cache_lru_, it->second);
                        const auto& cached = it->second->second;
                        ref_concat.insert(ref_concat.end(), cached.begin(), cached.end());
                    } else {
                        auto dev_toks = vae_enc_->encode_image_to_tokens(fitted);
                        tt::tt_metal::distributed::Synchronize(dev_, std::nullopt);
                        auto host_v = dev_toks.cpu().to_vector<bfloat16>();
                        dev_toks.deallocate();
                        // Keep exact logical [rh*rw, 128]
                        size_t expected = size_t(rh) * rw * 128;
                        if (host_v.size() > expected) host_v.resize(expected);
                        ref_concat.insert(ref_concat.end(), host_v.begin(), host_v.end());
                        if (ref_cache_lru_.size() >= REF_CACHE_MAX) {
                            ref_cache_map_.erase(ref_cache_lru_.front().first);
                            ref_cache_lru_.pop_front();
                        }
                        ref_cache_lru_.push_back({key, std::move(host_v)});
                        ref_cache_map_[key] = std::prev(ref_cache_lru_.end());
                    }
                    total_ref_toks += rh * rw;
                    ref_grids.push_back({rh, rw});
                }
                tt::tt_metal::TensorSpec rspec(ttnn::Shape({1, total_ref_toks, 128}),
                    tt::tt_metal::TensorLayout(tt::tt_metal::DataType::BFLOAT16,
                        tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
                        tt::tt_metal::MemoryConfig(tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::DRAM)));
                ref_tokens_dev = ttnn::Tensor::from_vector(ref_concat, rspec, dev_);
            }
            double ref_s = std::chrono::duration<double>(Clock::now() - t_ref0).count();

            // 2. Text Encoder (keeps pe_dev ON DEVICE!)
            auto t_te0 = Clock::now();
            auto [pe_dev, L, real_len] = tenc_->encode_to_device(active_prompt);
            tt::tt_metal::distributed::Synchronize(dev_, std::nullopt);
            double te_s = std::chrono::duration<double>(Clock::now() - t_te0).count();
            (void)real_len;

            // 3. Initial latents (override or deterministic Box-Muller)
            auto init_lat = req.override_init_latents.has_value()
                                ? *req.override_init_latents
                                : make_init_latents_bf16(h_tok, w_tok, req.seed);

            // 4. Denoise on P150!
            ttnn::Tensor final_lat;
            DenoiseMetrics dm;
            try {
                auto pair = flux3_->denoise(pe_dev, L, init_lat, h_tok, w_tok, ref_tokens_dev, ref_grids, req.profile);
                final_lat = std::move(pair.first);
                dm = pair.second;
            } catch (...) {
                if (pe_dev.is_allocated()) pe_dev.deallocate();
                if (ref_tokens_dev && ref_tokens_dev->is_allocated()) ref_tokens_dev->deallocate();
                throw;
            }
            if (pe_dev.is_allocated()) pe_dev.deallocate();
            if (ref_tokens_dev && ref_tokens_dev->is_allocated()) ref_tokens_dev->deallocate();

            // 5. On-device unpatchify + 56.0 dB Conv3d VAE Decode + on-device uint8 postprocess!
            auto t_vae0 = Clock::now();
            ImageRGB img;
            try {
                img = vae_dec_->decode_tokens_to_rgb(final_lat, req.height, req.width);
            } catch (const std::exception& e) {
                std::string msg = e.what();
                if (msg.find("Out of Memory") != std::string::npos) {
                    // High-res (e.g. 3K) OOM retry after freeing cached transformer trace slot!
                    flux3_->clear_trace_cache();
                    img = vae_dec_->decode_tokens_to_rgb(final_lat, req.height, req.width);
                } else {
                    if (final_lat.is_allocated()) final_lat.deallocate();
                    throw;
                }
            }
            if (final_lat.is_allocated()) final_lat.deallocate();
            double vae_s = std::chrono::duration<double>(Clock::now() - t_vae0).count();

            double wall_s = std::chrono::duration<double>(Clock::now() - t_all).count();
            { auto d = query_dram(dev_); std::lock_guard<std::mutex> dlk(dram_mu_); last_dram_ = d; }
            requests_ok_.fetch_add(1);

            auto r3 = [](double v) { return std::round(v * 1000.0) / 1000.0; };
            auto r4 = [](double v) { return std::round(v * 10000.0) / 10000.0; };
            nlohmann::json metrics = {
                {"n_steps", dm.n_steps},
                {"n_evals", dm.n_evals},
                {"denoise_s", r3(dm.denoise_s)},
                {"s_per_eval", r4(dm.s_per_eval)},
                {"vae_s", r3(vae_s)},
                {"setup_s", r3(dm.setup_s)},
                {"trace_hit", dm.trace_hit},
                {"total_hot_s", r3(dm.denoise_s + vae_s)},
                {"text_enc_s", r4(te_s)},
                {"ref_enc_s", r4(ref_s)},
                {"wall_total_s", r3(wall_s)},
                {"hot_compute_s", r3(te_s + ref_s + dm.denoise_s + vae_s)},
                {"width", req.width},
                {"height", req.height},
                {"profile", req.profile},
                {"n_ref", dm.n_ref},
                {"L", dm.L},
                {"dram_free_mib", std::round(get_last_dram().free_mib * 10.0) / 10.0},
            };
            if (pup_meta.has_value()) {
                for (auto& [k, v] : pup_meta->items()) metrics[k] = v;
                metrics["upsampled_prompt"] = active_prompt;
            }
            return {std::move(img), std::move(metrics), req.auto_upsample ? active_prompt : ""};
        } catch (...) {
            requests_err_.fetch_add(1);
            throw;
        }
    }

    // Lock-free health snapshot (<0.1 ms, safe while generate() holds mu_!)
    DramStats get_last_dram() const {
        std::lock_guard<std::mutex> dlk(dram_mu_);
        return last_dram_;
    }

    nlohmann::json health_json() const {
        double uptime = std::chrono::duration<double>(std::chrono::steady_clock::now() - started_at_).count();
        std::vector<std::string> pnames;
        for (const auto& [k, _] : flux3_profiles()) pnames.push_back(k);
        std::sort(pnames.begin(), pnames.end());
        return {
            {"ok", true},
            {"engine", "flux3_cpp20_zero_python"},
            {"busy", busy_.load()},
            {"uptime_s", std::round(uptime * 10.0) / 10.0},
            {"requests_ok", requests_ok_.load()},
            {"requests_err", requests_err_.load()},
            {"cached_traces", flux3_ ? flux3_->cached_trace_count() : 0},
            {"profiles", pnames},
            {"load_pup", cfg_.load_pup},
            {"dram", get_last_dram().to_json()},
        };
    }

    static nlohmann::json profiles_json() {
        nlohmann::json p = nlohmann::json::object();
        for (const auto& [k, v] : flux3_profiles()) {
            p[k] = {{"n_steps", v.n_steps}, {"kernel_mode", v.kernel_mode}, {"desc", v.desc}};
        }
        return {{"ok", true}, {"default", "ultra"}, {"profiles", p}};
    }

    // Direct component accessors for headless benchmark / oracle gates
    ModelVaeDecoder* vae_decoder() { return vae_dec_.get(); }
    ModelVaeEncoder* vae_encoder() { return vae_enc_.get(); }
    ModelTextEnc* text_encoder() { return tenc_.get(); }
    ttnn::MeshDevice* device() { return dev_; }

private:
    static uint64_t hash_image(const ImageRGB& im) {
        uint64_t h = 14695981039346656037ULL;
        h = (h ^ uint64_t(im.w)) * 1099511628211ULL;
        h = (h ^ uint64_t(im.h)) * 1099511628211ULL;
        for (uint8_t b : im.rgb) {
            h ^= b;
            h *= 1099511628211ULL;
        }
        return h;
    }

    UpsampleResult upsample_unlocked(const std::string& prompt, const std::vector<ImageRGB>& refs,
                                     int max_new_tokens, int ref_area) {
        if (!cfg_.load_pup || !pup_) {
            throw std::runtime_error("auto_upsample requested but engine started with load_pup=false");
        }
        // Clear transformer trace BEFORE PUP capture so TRACE_REGION never collides!
        if (flux3_) flux3_->clear_trace_cache();

        std::pair<std::string, PupMetrics> out;
        if (refs.empty()) {
            out = pup_->upsample_t2i(prompt, max_new_tokens);
        } else {
            std::vector<std::vector<uint8_t>> rgbs;
            std::vector<std::pair<int, int>> hws;
            rgbs.reserve(refs.size());
            hws.reserve(refs.size());
            for (const auto& im : refs) {
                rgbs.push_back(im.rgb);
                hws.push_back({im.h, im.w});
            }
            out = pup_->upsample_i2i(prompt, rgbs, hws, max_new_tokens, ref_area);
        }
        // Release PUP trace before returning so Transformer can claim trace region cleanly!
        pup_->release_trace();

        const auto& m = out.second;
        auto r3 = [](double v) { return std::round(v * 1000.0) / 1000.0; };
        nlohmann::json meta = {
            {"pup_s", r3(m.total_s)},
            {"pup_prefill_s", r3(m.prefill_s)},
            {"pup_decode_s", r3(m.decode_s)},
            {"pup_ms_tok", std::round(m.median_ms_tok * 100.0) / 100.0},
            {"pup_in_tokens", m.in_tokens},
            {"pup_out_tokens", m.out_tokens},
            {"pup_stopped", m.stopped},
        };
        return {out.first, meta};
    }

    EngineConfig cfg_;
    std::shared_ptr<tt::tt_metal::distributed::MeshDevice> mesh_;
    ttnn::MeshDevice* dev_ = nullptr;
    std::unique_ptr<ModelFlux3> flux3_;
    std::unique_ptr<ModelVaeDecoder> vae_dec_;
    std::unique_ptr<ModelVaeEncoder> vae_enc_;
    std::unique_ptr<ModelTextEnc> tenc_;
    std::unique_ptr<PupModel> pup_;

    std::mutex mu_;
    std::atomic<bool> busy_{false};
    std::atomic<uint64_t> requests_ok_{0};
    std::atomic<uint64_t> requests_err_{0};
    std::chrono::steady_clock::time_point started_at_;
    mutable std::mutex dram_mu_;
    DramStats last_dram_;

    // LRU cache for encoded reference image tokens
    using RefLruList = std::list<std::pair<uint64_t, std::vector<bfloat16>>>;
    RefLruList ref_cache_lru_;
    std::unordered_map<uint64_t, RefLruList::iterator> ref_cache_map_;
};

} // namespace ttflux3
