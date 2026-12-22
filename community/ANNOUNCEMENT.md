# Ready-to-Post Community Announcements (TrevSpacer)

---

## 1. GitHub Discussions (`https://github.com/tenstorrent/tt-metal/discussions` — Show and tell)

**Title:** FLUX 3 Image Klein Ultra-v2 running on 1× Blackhole P150 (all 6 models resident, ~3.8s 1K / ~9.3s 2K + ComfyUI nodes)

**Body:**

Hi everyone — I built and open-sourced a single-card **Blackhole P150 (`MeshShape(1, 1)`)** runtime for **FLUX 3 Image Klein** so anyone with a single P150 can run T2I, multi-reference I2I (up to 10 refs), and on-card 9B PUP prompt upsampling with zero CPU transformer compute and zero edits to `tt_dit`.

**Repo (Source-Available — Apache-2.0 base, No Anthropic / Claude):** https://github.com/TrevSpacer/tt-flux3-1p150  
**Release:** https://github.com/TrevSpacer/tt-flux3-1p150/releases/tag/v1.0.0  
**Hugging Face (`tt-model-catalog`):** https://huggingface.co/TrevSpacer/flux-3-image-klein_p150x1  
**Author:** TrevSpacer

### Highlights (silicon-verified on 1× Blackhole P150, `ttnn 0.81.1`)
- **All 6 models simultaneously resident on Card 0** (`19,830 MiB` allocated, **`~12.4 GiB` DRAM free**, `15–18 s` cold load):
  1. FLUX 3 5.6B Transformer (BFP8 + 4 custom JIT-compiled Full-FP32 Blackhole C++ `generic_op` kernels + `11×10` 110-core grid recovery + swept `MinimalMatmulConfig` + persistent LRU trace cache `setup_s = 0.001 s`)
  2. FLUX 3 VAE Decoder (`Conv3d` + Welford `HiFi4/FP32` GroupNorm + on-device `uint8` D2H: **`518 ms`** device at 2K, **`56.00 dB` PSNR**)
  3. FLUX 3 Reference VAE Encoder (`129 ms` fresh / `25 ms` cached, `0.9990` PCC, stride-2 `slice_params` fix)
  4. Qwen3-VL-4B Text Encoder (32 layers on-card, **`50–58 ms`**, `0.999990` PCC)
  5. Qwen3.5 27L PUP Vision Encoder (`89 ms`)
  6. Qwen3.5 9B PUP Prompt Upsampler (`54 ms/tok`, FP32 GDN/KV, `0` token mismatch)
- **Wall-clock latency:**
  - `1024×1024` (16-step `ultra`): **`3.81–4.01 s`**
  - `2048×1120` (16-step `ultra`): **`9.29–9.48 s`** (10-step `direct10`: **`~5.4 s`**)
  - `2048×1120` + 3 custom reference images (`12K+` tokens): **`14.54 s`**
  - Verified up to **`3072×2048`** (`6.29 MP`) on 1× P150
- Includes an HTTP server (`--no-pup` supported if you only want T2I/I2I) and drop-in **ComfyUI custom nodes + 3 workflows**.

Feedback, benchmarks on other Blackhole setups, and questions welcome! If folks on the `tt_dit` team want any of the standalone fixes (`11×10` core grid at `TP=1`, Blackhole `MinimalMatmulConfig` entries, or the stride-2 VAE encoder `slice_params` fix) as focused upstream PRs to `tt-metal`, happy to open them.

---

## 2. Tenstorrent Discord (`https://discord.gg/tenstorrent` — Community Showcase)

Just published **tt-flux3-1p150** (Source-Available — Apache-2.0 base, No Anthropic / Claude) — full 6-model **FLUX 3 Image Klein** running on **1× Blackhole P150** with ~12.4 GiB DRAM still free:
- **1024×1024 (16-step `ultra`):** `3.8–4.0 s`
- **2048×1120 (16-step `ultra`):** `9.3 s` (`~5.4 s` in 10-step `direct10`)
- **2048×1120 + 3 custom refs:** `14.5 s` · verified up to **3072×2048**
- Includes 4 custom Full-FP32 Blackhole C++ `generic_op` kernels, 518 ms / 56 dB VAE, on-card Qwen3-VL-4B text encoder, optional on-card 9B PUP upsampler, HTTP API, and ComfyUI nodes + workflows.

GitHub (by TrevSpacer): https://github.com/TrevSpacer/tt-flux3-1p150
Hugging Face (`tt-model-catalog`): https://huggingface.co/TrevSpacer/flux-3-image-klein_p150x1
`tt-metal` Show & Tell: https://github.com/tenstorrent/tt-metal/discussions/70654
