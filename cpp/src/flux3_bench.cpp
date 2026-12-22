// Copyright 2026 TrevSpacer
// SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
// No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "flux3_engine.hpp"

using namespace ttflux3;

static std::vector<bfloat16> load_raw_bf16(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open raw bf16 file: " + path);
    size_t sz = static_cast<size_t>(f.tellg());
    f.seekg(0);
    std::vector<bfloat16> out(sz / 2);
    f.read(reinterpret_cast<char*>(out.data()), sz);
    return out;
}

int main(int argc, char** argv) {
    std::string mode = "bench";
    std::string te_overlay = "";
    std::string out_dir = "./out";
    bool no_pup = false;
    uint32_t pad_mult = 256;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--te-bfp8") te_overlay = "./weights/flux3_textenc_mlp_bfp8.ttflux3";
        else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--no-pup") no_pup = true;
        else if (a == "--pad-mult" && i + 1 < argc) pad_mult = std::stoul(argv[++i]);
    }

    EngineConfig cfg;
    cfg.load_pup = !no_pup;
    cfg.te_bfp8_overlay = te_overlay;

    Flux3CppEngine eng(cfg);
    auto lb = eng.open();
    eng.text_encoder()->set_pad_multiple(pad_mult);
    std::printf("=== COLD LOAD BREAKDOWN (ZERO PYTHON) ===\n");
    std::printf("  open_mesh : %.2f s\n", lb.open_mesh_s);
    std::printf("  flux3_xfmr: %.2f s\n", lb.flux3_s);
    std::printf("  vae_dec   : %.2f s\n", lb.vae_dec_s);
    std::printf("  vae_enc   : %.2f s\n", lb.vae_enc_s);
    std::printf("  textenc   : %.2f s (%s)\n", lb.textenc_s, te_overlay.empty() ? "ALL_BFP8+BF16_L4_7" : "ALL_BFP8");
    std::printf("  pup_9b+vit: %.2f s\n", lb.pup_s);
    std::printf("  TOTAL     : %.2f s | DRAM alloc=%.1f MiB FREE=%.1f MiB / %.1f MiB\n\n",
                lb.total_s, lb.dram.allocated_mib, lb.dram.free_mib, lb.dram.total_mib);
    std::fflush(stdout);

    if (mode == "bench") {
        const std::string p1 =
            "Cinematic architectural photograph of a sunlit brutalist concrete library atrium "
            "with warm oak bookshelves, brass reading lamps, and soft afternoon sunbeams.";

        // 1. 2K ultra (cold trace capture -> hot replay)
        for (int run = 0; run < 2; ++run) {
            GenerateRequest r;
            r.prompt = p1; r.width = 2048; r.height = 1120; r.seed = 2601 + run; r.profile = "ultra";
            auto res = eng.generate(r);
            auto t_png0 = std::chrono::steady_clock::now();
            std::string ppath = out_dir + "/bench_2k_ultra_" + (run == 0 ? "cold" : "hot") + ".png";
            save_png_file(res.image, ppath, 1);
            double png_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_png0).count();
            std::printf("2K ultra %-4s : wall=%.3fs hot=%.3fs den=%.3fs (%.4fs/ev) vae=%.3fs te=%.4fs setup=%.3fs png=%.3fs hit=%d free=%.1fMiB\n",
                        run == 0 ? "COLD" : "HOT",
                        res.metrics["wall_total_s"].get<double>(),
                        res.metrics["total_hot_s"].get<double>(),
                        res.metrics["denoise_s"].get<double>(),
                        res.metrics["s_per_eval"].get<double>(),
                        res.metrics["vae_s"].get<double>(),
                        res.metrics["text_enc_s"].get<double>(),
                        res.metrics["setup_s"].get<double>(),
                        png_s,
                        int(res.metrics["trace_hit"].get<bool>()),
                        res.metrics["dram_free_mib"].get<double>());
            std::fflush(stdout);
        }

        // 2. Same trace slot: ultra_exact, fast16, quality, direct10!
        for (const std::string& prof : {"ultra_exact", "fast16", "quality", "direct10"}) {
            GenerateRequest r;
            r.prompt = p1; r.width = 2048; r.height = 1120; r.seed = 2601; r.profile = prof;
            auto res = eng.generate(r);
            std::printf("2K %-11s: wall=%.3fs hot=%.3fs den=%.3fs (%.4fs/ev) vae=%.3fs te=%.4fs setup=%.3fs hit=%d free=%.1fMiB\n",
                        prof.c_str(),
                        res.metrics["wall_total_s"].get<double>(),
                        res.metrics["total_hot_s"].get<double>(),
                        res.metrics["denoise_s"].get<double>(),
                        res.metrics["s_per_eval"].get<double>(),
                        res.metrics["vae_s"].get<double>(),
                        res.metrics["text_enc_s"].get<double>(),
                        res.metrics["setup_s"].get<double>(),
                        int(res.metrics["trace_hit"].get<bool>()),
                        res.metrics["dram_free_mib"].get<double>());
            std::fflush(stdout);
        }

        // 3. 1-ref I2I test using the generated 2K image as reference!
        {
            auto ref_im = load_image_file(out_dir + "/bench_2k_ultra_hot.png");
            GenerateRequest r;
            r.prompt = "Keep the exact architectural library atrium, transform into dramatic rainy night with warm glowing golden lamps.";
            r.width = 2048; r.height = 1120; r.seed = 2701; r.profile = "ultra";
            r.ref_images.push_back(ref_im);
            auto res = eng.generate(r);
            save_png_file(res.image, out_dir + "/bench_2k_i2i_1ref.png", 1);
            std::printf("2K I2I 1-ref  : wall=%.3fs hot=%.3fs den=%.3fs vae=%.3fs ref=%.4fs te=%.4fs n_ref=%u free=%.1fMiB\n",
                        res.metrics["wall_total_s"].get<double>(),
                        res.metrics["total_hot_s"].get<double>(),
                        res.metrics["denoise_s"].get<double>(),
                        res.metrics["vae_s"].get<double>(),
                        res.metrics["ref_enc_s"].get<double>(),
                        res.metrics["text_enc_s"].get<double>(),
                        res.metrics["n_ref"].get<uint32_t>(),
                        res.metrics["dram_free_mib"].get<double>());
            std::fflush(stdout);
        }

        // 4. PUP auto_upsample T2I + I2I (27L ViT + 9B GDN/BFP4 LM!)
        if (!no_pup) {
            auto u_t2i = eng.upsample("TARGET CANVAS: 16:9\nMilky Way galactic core over a dark desert canyon, razor sharp pinpoint stars", {}, 160);
            std::printf("PUP T2I       : total=%.3fs prefill=%.3fs decode=%.3fs (%.2f ms/tok) out=%d | %.140s...\n",
                        u_t2i.metrics["pup_s"].get<double>(), u_t2i.metrics["pup_prefill_s"].get<double>(),
                        u_t2i.metrics["pup_decode_s"].get<double>(), u_t2i.metrics["pup_ms_tok"].get<double>(),
                        u_t2i.metrics["pup_out_tokens"].get<int>(), u_t2i.upsampled_prompt.c_str());

            auto ref_im = load_image_file(out_dir + "/bench_2k_ultra_hot.png");
            auto u_i2i = eng.upsample("Make it a dramatic rainy night with warm glowing lamps.", {ref_im}, 160);
            std::printf("PUP I2I (ViT) : total=%.3fs prefill=%.3fs decode=%.3fs (%.2f ms/tok) out=%d | %.140s...\n",
                        u_i2i.metrics["pup_s"].get<double>(), u_i2i.metrics["pup_prefill_s"].get<double>(),
                        u_i2i.metrics["pup_decode_s"].get<double>(), u_i2i.metrics["pup_ms_tok"].get<double>(),
                        u_i2i.metrics["pup_out_tokens"].get<int>(), u_i2i.upsampled_prompt.c_str());
            std::fflush(stdout);
        }
    } else if (mode == "psnr_gate") {
        // Expects showcase metadata JSON at out_dir/showcase_gate_inputs.json (prompt, lat_bin, ref_png, name)
        std::ifstream f(out_dir + "/showcase_gate_inputs.json");
        if (!f) throw std::runtime_error("Missing " + out_dir + "/showcase_gate_inputs.json");
        auto cases = nlohmann::json::parse(f);
        std::string tag = te_overlay.empty() ? "cpp_te_bfp4" : "cpp_te_bfp8";

        for (const auto& c : cases) {
            std::string name = c.at("name").get<std::string>();
            std::string prompt = c.at("prompt").get<std::string>();
            std::string lat_bin = c.at("lat_bin").get<std::string>();
            std::string ref_png = c.at("ref_png").get<std::string>();
            int W = c.at("width").get<int>(), H = c.at("height").get<int>();
            auto ref_img = load_image_file(ref_png);
            auto init_lat = load_raw_bf16(lat_bin);

            for (const std::string& prof : {"ultra", "ultra_exact"}) {
                GenerateRequest r;
                r.prompt = prompt; r.width = W; r.height = H; r.profile = prof;
                r.override_init_latents = init_lat;
                auto res = eng.generate(r);
                std::string opath = out_dir + "/" + name + "_" + tag + "_" + prof + ".png";
                save_png_file(res.image, opath, 1);
                auto q = compare_images(ref_img, res.image);
                std::printf("GATE %-20s %-11s %-11s | PSNR=%5.2f dB SSIM7=%.4f SSIM8=%.4f Edge=%.1f%% Lap=%.1f%% | hot=%.3fs (den=%.3fs vae=%.3fs te=%.4fs)\n",
                            name.c_str(), tag.c_str(), prof.c_str(),
                            q.psnr_db, q.ssim_7x7, q.ssim_8x8, q.edge_ratio * 100.0, q.lap_ratio * 100.0,
                            res.metrics["total_hot_s"].get<double>(),
                            res.metrics["denoise_s"].get<double>(),
                            res.metrics["vae_s"].get<double>(),
                            res.metrics["text_enc_s"].get<double>());
                std::fflush(stdout);
            }
        }
    }

    eng.close();
    return 0;
}
