# tt-flux3-1p150 — FLUX 3 Image Klein Ultra-v2 on 1× Tenstorrent Blackhole P150

**Created by [TrevSpacer](https://github.com/TrevSpacer)** · Licensed under [TrevSpacer Source-Available License 1.0 (Apache-2.0 base, No Anthropic / Claude)](LICENSE) · Target Hardware: **1× Tenstorrent Blackhole P150 (`MeshShape(1, 1)`)**

**Live Links:** [GitHub Release `v2.0.0`](https://github.com/TrevSpacer/tt-flux3-1p150/releases/tag/v2.0.0) · [Zero-Python C++20 Port (`cpp/`)](cpp/README.md) · [Hugging Face (`tt-model-catalog`)](https://huggingface.co/TrevSpacer/flux-3-image-klein_p150x1) · [`tt-metal` Show & Tell (#70654)](https://github.com/tenstorrent/tt-metal/discussions/70654) · [`tt-awesome` PR (#335)](https://github.com/tenstorrent/tt-awesome/pull/335) · [Upstream `tt-metal` Fix (#70656)](https://github.com/tenstorrent/tt-metal/pull/70656) · [Full Publication Record](docs/PUBLICATIONS.md)

> **New (2026-12-21) — Pure C++20 Zero-Python Runtime ([`cpp/`](cpp/README.md)):** Full 6-model C++20 / TT-Metalium port (`flux3d`, zero `libpython` linkage) with flat `mmap` `.ttflux3` pre-tilized weights, 6 custom Blackhole RISC-V kernels (including 32-core FP32 `bh_pup_gdn` and fused `bh_qkv_nrs_v2`), zero-`L1_SMALL` 100%-Conv3d VAE with `7.0 ms` coalesced D2H, and quality-gated `BFP4` middle MLPs on 9B PUP:
> - **`5.94 s`** 6-model cold load (vs. `~140 s` Python) · **`14.1 GiB` FREE DRAM** (`+1.5 GiB`)
> - **`9.16 s`** 2K `ultra` (`39.04 dB` Deep Stars) · **`9.995 s`** 2K `ultra_exact` · **`8.49 s`** `fast16` · **`5.51 s`** `direct10` · **`2.46 s`** 1K `direct10`
> - **`38.0 tok/s` (`26.3 ms/tok`)** on-card 9B PUP (`6.2–6.5 s` T2I/I2I, **`2.05×` faster** than Python) · **`15.36 s`** end-to-end `auto_upsample` + 2K `ultra`
> - Drop-in `:8199` HTTP/1.1 API (`GET /health` in `0.6 ms` during generation) — works unchanged with all ComfyUI nodes & workflows.

Run **all 6 FLUX 3 Image Klein models simultaneously resident on a single Blackhole P150 card** (Python Ultra-v2: `~19.8 GiB` allocated / `~12.4 GiB` free; **C++20 `flux3d`: `~18.3 GiB` allocated / `~14.1 GiB` free**, zero CPU transformer compute at runtime, zero edits to upstream `tt_dit` or the `ttnn` wheel):

- **`3.8–4.0 s`** at `1024×1024` (1K, 16-step `ultra`)
- **`9.3 s`** at `2048×1120` (2K, 16-step `ultra`, `setup_s = 0.001 s` on trace hit)
- **`5.4 s`** at `2048×1120` (2K, 10-step `direct10`)
- **`14.5 s`** at `2048×1120` with **3 custom reference images** (`12K+` tokens)
- Verified clean up to **`3072×2048`** (`6.29 MP`, `24,576` tokens) on **1× P150**
- Includes **HTTP API server** (`POST /generate`, `POST /upsample`, `GET /health`, `GET /profiles`) and drop-in **ComfyUI custom nodes + 3 workflows**

![Ultra-v2 BF16 vs C++ Kernel Comparison](assets/compare_ultra_v2.png)

---

## All 6 Models Co-Resident on 1× Blackhole P150

**Cold load:** `15–18 s` · **DRAM footprint:** `19,830 MiB` allocated, **`12,551–12,697 MiB` (~12.4 GiB) FREE** after 2K generation and live 9B PUP upsampling.

| # | Model Component on Card 0 | Precision & Key Optimizations | DRAM | Warm Latency | Fidelity |
|---:|---|---|---:|---:|---|
| 1 | **FLUX 3 5.6B Transformer** | BFP8 weights, `11×10` (110-core) 8-tile DST `minimal_matmul`, **4 JIT-compiled Full-FP32 Blackhole C++ `generic_op` kernels**, persistent LRU trace cache (`setup_s = 0.001 s`), hoisted embedders | `5,893 MiB` | **`488 ms/eval`** (`fast16`) / **`550 ms/eval`** (`ultra`) at 2K | `ultra`: `99.7% / 99.6%` Edge/Lap, `37.94 dB / 0.9886` Stars, `47.55 dB / 0.9930` oracle |
| 2 | **FLUX 3 VAE Decoder** | `use_conv3d=True` + swept `11×10` blockings + Welford `HiFi4/FP32` GroupNorm + `HiFi4` `conv_out` + on-device `2.7 ms` unpatchify & `uint8` D2H | resident | **`0.518 s`** device / `0.64 s` w/ D2H (2K) · `0.32 s` (1K) | **`56.00 dB` PSNR / `0.9974` SSIM** |
| 3 | **FLUX 3 Ref VAE Encoder** | BF16 (`Flux2VaeEncoder`) + Welford `HiFi4/FP32` GroupNorm + stride-2 slice fix + MD5 LRU cache | `~111 MiB` | **`129 ms`** fresh / **`25 ms`** cached | **`0.9990` PCC**, `0.9999` scale |
| 4 | **Qwen3-VL-4B Text Encoder** | 32 layers (`0..31`), BFP8 + BF16 `layers[4..7].down_proj` + `fp32_dest_acc_en` RMSNorm (stays on device) | `3,373 MiB` | **`50–58 ms`** (2K) | **`0.999990` PCC** |
| 5 | **Qwen3.5 27L PUP Vision Enc** | BFP8 (`OnCardPupViT`) wired into `auto_upsample` I2I | `485 MiB` | **`89 ms`** (1,024 patches) | Live-verified 1-Ref I2I |
| 6 | **Qwen3.5 9B PUP LM + Embed** | BFP8 + 2 GiB on-card embed table, FP32 GDN/KV (`auto_upsample` T2I & I2I) | `~9.1 GiB` | **`54 ms/tok`** (`0` token mismatch) | Live-verified T2I & I2I |

> **Don't need prompt upsampling?** Launch with `--no-pup` to skip downloading and loading the 9B PUP model (components 5 & 6) and run T2I + Multi-Ref I2I with only `black-forest-labs/flux-3-image-klein`.

---

## Silicon-Verified Wall-Clock Timings (1× Blackhole P150)

| Workload (`2048×1120` 2K unless noted) | Baseline BF16 16s | `ultra` (Default, 16s) | `ultra_exact` (16s) | `fast16` (16s) | `direct10` (10s) |
|---|---:|---:|---:|---:|---:|
| **Anime (dense crowd)** | `22.72 s` | **`9.31 s`** (`0.905` SSIM) | `10.28 s` (`0.914` SSIM) | `8.55 s` | `~5.4 s` |
| **Hollywood War** | `23.26 s` | **`9.29 s`** (`100.5%` / `101.4%`) | `10.24 s` | `8.46 s` | `~5.4 s` |
| **Sci-Fi Battle Zone** | `23.44 s` | **`9.42 s`** (`0.948` SSIM) | `10.27 s` | `8.49 s` | `~5.4 s` |
| **Deep Space Stars** | `23.47 s` | **`9.48 s`** (`37.94 dB / 0.9886`) | `10.26 s` (`38.25 dB`) | `8.47 s` | `~5.4 s` |
| **1024×1024 (1K asset)** | — | **`3.81–4.01 s`** (`setup=0.001 s`) | — | `3.86 s` | `~2.4 s` |
| **2K + 3 Custom Refs (12K+ tok)** | — | **`14.54 s`** (`31.64 dB / 0.9706`) | `15.16 s` (`31.78 dB`) | `13.75 s` | — |
| **Live On-Card 9B PUP `auto_upsample`** | — | **C++20:** `6.0–6.5 s` PUP (`38 tok/s`) + `9.2 s` 2K (`15.36 s` total) · **Py:** `16.51 s` + `9.79 s` | **1-Ref I2I (C++20):** `6.24 s` PUP (`38 tok/s`) · **Py:** `25.5 s` | — | — |

### Multi-Reference I2I & On-Card PUP Showcase

| 3 Custom Reference Images → 2K Output (`14.54 s`) | Live On-Card 9B PUP `auto_upsample` → 2K Output |
|---|---|
| ![3-Ref Multi-Reference Showcase](assets/multiref_3refs_showcase.jpg) | ![On-Card PUP Auto-Upsample 2K](assets/pup_auto_t2i_2k.jpg) |

---

## Key Technical Innovations

1. **4 JIT-Compiled Full-FP32 Blackhole C++ `ttnn.generic_op` Kernels** ([`tt_flux3/flux3_bh_kernels.py`](tt_flux3/flux3_bh_kernels.py)):
   - `v_split_bfp8`: fused `[1, 1, S, D]` BF16 → `[1, nh, S, D/nh]` BFP8 head-split + hardware BFP8 pack (`2.34×` faster).
   - `layernorm_seg3`: 1-pass L1-resident Full-FP32 LayerNorm + 3-segment affine (`0.9999983` PCC).
   - `addcmul_seg3`: row-major coalesced residual gate with L1-cached 3-segment gate (`0.9999984` PCC).
   - `addcmul_layernorm_seg3`: fused block-`i` addcmul + block-`(i+1)` Full-FP32 LayerNorm keeping `x_new` in L1 (`0.9999986` PCC, eliminates `26.8 GB/img` DRAM bounce and `496` kernel launches).
2. **Full `11×10` (110-core) Blackhole Grid Recovery + Swept `MinimalMatmulConfig`**: Recovers row 10 that `tt_dit` reserved for multi-chip CCL (`TP=1` needs no CCL row) and registers swept `11×10` blockings without modifying upstream `tt_dit`.
3. **518 ms / 56.0 dB Conv3d + Welford GroupNorm VAE Decoder** & **129 ms On-Card Reference VAE Encoder** (including stride-2 downsampler `slice_params` fix for square and arbitrary aspect ratios).
4. **32-Layer On-Card Qwen3-VL-4B Text Encoder** (`50–58 ms`, `0.999990` PCC) keeping outlier `layers[4..7].down_proj` in BF16 and RMSNorm in FP32 accumulation.
5. **Exact FLUX 3 RoPE & Schedule Parity**: `FLUX3_IMAGE_ROPE_SCALE = 0.5`, axis-3 reference IDs (`l = -(1 + idx)`), and constant `FLUX3_SHIFT = 6.93`.

See [`docs/ENGINEERING_NOTES.md`](docs/ENGINEERING_NOTES.md) for the full engineering record and measured rejected alternatives, [`docs/PROMPT_AND_MULTIREFERENCE_TEMPLATE.md`](docs/PROMPT_AND_MULTIREFERENCE_TEMPLATE.md) for FLUX 3 prompting & multi-reference templates, and [`docs/PUBLICATIONS.md`](docs/PUBLICATIONS.md) for all GitHub, Hugging Face, and upstream Tenstorrent links.

---

## Quickstart (1× Blackhole P150)

### 1. Prerequisites
- **Hardware:** 1× Tenstorrent Blackhole P150 (`31.78 GiB` usable DRAM, `tt-kmd` & firmware installed).
- **Verified Software Stack:**
  - Python **3.10**
  - `ttnn==0.81.1` wheel + [`tenstorrent/tt-metal`](https://github.com/tenstorrent/tt-metal) checked out at **`v0.81.1`** (verified commit `d80d9482a418cf04ddcbeecf6adb67010d3091e6`)
  - CPU PyTorch `torch==2.7.0`, `diffusers==0.41.0`, `transformers==5.19.0`, `safetensors`, `tokenizers`, `numpy<2`, `pillow`, `accelerate`, `sentencepiece`

### 2. Clone & Install

```bash
git clone https://github.com/TrevSpacer/tt-flux3-1p150.git
cd tt-flux3-1p150

# Point TT_METAL_HOME at your tenstorrent/tt-metal v0.81.1 checkout
export TT_METAL_HOME=/path/to/tt-metal
export PYTHONPATH="$TT_METAL_HOME"

# Inside your Python 3.10 ttnn 0.81.1 virtual environment:
pip install -e .
```

### 3. Download Upstream Weights from Hugging Face

This repository contains **code only** — no model weights are redistributed. Accept the Black Forest Labs model license on Hugging Face first, authenticate (`hf auth login`), then download:

```bash
# Required: FLUX 3 Image Klein (transformer + VAE + Qwen3-VL-4B text encoder)
hf download black-forest-labs/flux-3-image-klein \
  --local-dir ~/.cache/tt-flux3-1p150/models/flux-3-image-klein

# Optional (for on-card 9B PUP auto_upsample / POST /upsample):
hf download black-forest-labs/flux-3-image-klein-pup \
  --local-dir ~/.cache/tt-flux3-1p150/models/flux-3-image-klein-pup
```

### 4. Launch the Server

```bash
# Full 6-model server (T2I + Multi-Ref I2I + on-card 9B PUP upsampler)
# On first launch, builds the one-time BFP8 PUP tensor cache automatically.
TT_VISIBLE_DEVICES=0 TT_METAL_INSPECTOR=0 \
  tt-flux3-server --host 127.0.0.1 --port 8199 --warmup

# Or lean mode without PUP (only requires flux-3-image-klein):
TT_VISIBLE_DEVICES=0 TT_METAL_INSPECTOR=0 \
  tt-flux3-server --host 127.0.0.1 --port 8199 --no-pup --warmup
```

All paths can also be overridden via `--model-dir`, `--pup-dir`, `--pup-cache`, or environment variables `FLUX3_MODEL_DIR`, `FLUX3_PUP_DIR`, `FLUX3_PUP_CACHE`, `FLUX3_KERNEL_DIR`.

### 5. Generate Your First 2K Image via `curl`

```bash
# Health check
curl -s http://127.0.0.1:8199/health | python3 -m json.tool

# Generate 2048x1120 image
curl -s -X POST http://127.0.0.1:8199/generate \
  -H 'Content-Type: application/json' \
  -d '{
    "prompt": "Architectural photograph of a sunlit brutalist concrete library atrium with warm oak bookshelves and brass reading lamps, 35mm lens, crisp natural light.",
    "width": 2048,
    "height": 1120,
    "seed": 2601,
    "profile": "ultra",
    "auto_upsample": false
  }' | python3 -c "import sys, json, base64; r=json.load(sys.stdin); print(r['metrics']); open('out.png','wb').write(base64.b64decode(r['png_b64']))"
```

---

## ComfyUI Integration

Zero-dependency custom nodes (`urllib` + ComfyUI's built-in PyTorch/PIL) and 3 ready-to-import workflows live in [`comfyui/`](comfyui/):

- [`comfyui/tt_flux3_ultra/`](comfyui/tt_flux3_ultra/) — Copy or symlink into `ComfyUI/custom_nodes/tt_flux3_ultra`
- [`comfyui/workflows/`](comfyui/workflows/) — Simple T2I, Smart Prompt Builder (PUP), and Multi-Ref I2I workflows
- [`comfyui/COMFYUI_QUICKSTART.md`](comfyui/COMFYUI_QUICKSTART.md) — Setup guide

---

## HTTP API Reference

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | `GET` | Server readiness, uptime, cached trace slots, DRAM usage |
| `/profiles` | `GET` | Available inference profiles (`ultra`, `ultra_exact`, `balanced`, `fast16`, `quality`, `direct10`) |
| `/generate` | `POST` | Text-to-image, Multi-Ref I2I (`ref_images_b64` or `ref_paths`, up to 10 refs), optional `auto_upsample: true` |
| `/upsample` | `POST` | Standalone on-card 9B PUP prompt expansion (T2I or I2I with refs) |

---

## Attribution & Citation

Built and verified on silicon by **[TrevSpacer](https://github.com/TrevSpacer)**.

If you use this runtime, custom Blackhole C++ kernels, or ComfyUI nodes in your work, please credit **TrevSpacer** or use GitHub's **"Cite this repository"** button ([`CITATION.cff`](CITATION.cff)).

### Licenses
- **This repository's code, kernels, server, docs, workflows, and ComfyUI nodes:** [TrevSpacer Source-Available License, Version 1.0](LICENSE) (`LicenseRef-TrevSpacer-NoAnthropic-1.0`, `Copyright 2026 TrevSpacer`) — Apache-2.0-style permissions for compliant users; **zero license or permission of any kind for Anthropic, PBC, its affiliates, or Claude** (including Claude Code and third-party-hosted Claude endpoints), and feeding/submitting any part of this repository to Anthropic or Claude automatically terminates license rights (Section 10).
- **Model weights:** Subject to Black Forest Labs' upstream licenses on Hugging Face (`black-forest-labs/flux-3-image-klein`, `black-forest-labs/flux-3-image-klein-pup`). See [`NOTICE`](NOTICE).
