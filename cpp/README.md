# FLUX 3 Image Klein — Zero-Python C++20 Port (1× Tenstorrent Blackhole P150)

Pure C++20 / TT-Metalium (`v0.81.1`) port of all 6 co-resident FLUX 3 Image Klein models on a single Blackhole P150 card (`MeshShape(1, 1)`), with **zero `libpython` linkage** (`ldd build/flux3d build/flux3_bench | grep -i python` is empty).

Drop-in HTTP/1.1 API replacement for [`flux3_p150_server.py`](../tt_flux3/flux3_p150_server.py): `GET /health`, `GET /profiles`, `POST /generate`, and `POST /upsample` work unchanged with `comfyui/tt_flux3_ultra/` and external clients.

## Architecture & What Changed vs. Python Ultra-v2

1. **Flat 4096B-Aligned Pre-Tilized Binary Format (`.ttflux3`, [`src/ttflux3_io.hpp`](src/ttflux3_io.hpp)):**
   - Packs all 6 models offline via [`src/pack_flux3_all.cpp`](src/pack_flux3_all.cpp) and [`src/pack_pup.cpp`](src/pack_pup.cpp) directly from safetensors: pre-merged QKV/SwiGLU/out weights, CPU-pre-prepared `Conv3d` weights, GroupNorm masks/RM weights, `BFP8`/`BFP4` tile-packed blobs, and `HOST_ONLY` embedding tables.
   - Runtime maps each `.ttflux3` file with zero-copy `mmap` (`MAP_POPULATE`) straight into `tt::tt_metal::HostBuffer` → device DRAM DMA.
   - **Cold load for all 6 models simultaneously:** **`5.94–6.59 s`** warm cache / **`17.08 s`** cold disk (vs. ~140 s Python safetensors load), leaving **`14,126 MiB` (`13.8 GiB`) FREE DRAM** (`+1.5 GiB` more headroom than Python).

2. **6 Custom Blackhole RISC-V Device Kernels ([`kernels/`](kernels/)):**
   - FLUX 3 Transformer (5 fused kernels, [`src/bh_kernels.hpp`](src/bh_kernels.hpp)): `bh_v` (BFP8 head-split), `bh_ln` (FP32 AdaLN), `bh_acm` (FP32 gated residual), `bh_acmln_v2` (fused residual + next-block FP32 LayerNorm, `0.671 ms`), and `bh_qkv_nrs_v2` (fused QKV head-split + QK-RMSNorm + RoPE + BFP8 pack, `0.818 ms`).
   - 9B Prompt Upsampler LM (1 fused kernel, [`src/model_pup.hpp`](src/model_pup.hpp)): `bh_pup_gdn` (32-core FP32 fused conv1d + gated delta-net state update + RMSNorm, `126.3 µs/layer`).

3. **Zero-`L1_SMALL` 100%-Conv3d VAE + Coalesced D2H ([`src/model_vae.hpp`](src/model_vae.hpp)):**
   - Both `ModelVaeDecoder` and `ModelVaeEncoder` run 100% `ttnn::experimental::conv3d` + Welford `HiFi4/FP32` GroupNorm, enabling `l1_small_bytes = 0` (`+135 KiB` L1/core unlocked across 110 cores → `256×1024` SDPA in `4.767 ms`).
   - Reshapes `conv_out` `[1, H, W, 3]` → `[1, 1, H, W*3]` before DMA, collapsing 2.3M tiny 6-byte pages into `H` contiguous rows: D2H drops `76.5 ms → 7.0 ms` (`545.8 ms` cold / `657 ms` steady-state 2K VAE decode, `52.42 dB` vs. FP32 CPU oracle — `+0.28 dB` cleaner than Python; Ref Encoder `0.999936` PCC).

4. **Quality-Gated Mixed Precision (`BFP4` ONLY Where Top Quality Holds):**
   - **9B PUP LM (`pup_lm.ttflux3`, `8.2 GiB`):** `BFP4_MLP` on middle layers `L4..27` (`DRAM_WIDTH_SHARDED_8`, `LoFi`) + `BFP8` edges/attention/`lm_head` + `FP32` GDN state & KV cache → **`26.3 ms/tok` (`38.0 tok/s`, `2.05×` faster than Python's `54 ms/tok`)**, `-1.68 GiB` DRAM, crisp T2I & ViT-conditioned I2I captions.
   - **Qwen3-VL-4B Text Encoder (`flux3_textenc.ttflux3`, `4.1 GiB`):** `BFP4` MLP was **rejected** by the 4-scene 2K PSNR gate (`28.00 dB` vs. `32.61 dB` at `L=256`); locked at **`ALL_BFP8` + `BF16` L4..7 `down_proj` + `HiFi3`**.
   - **FLUX 3 Transformer (`flux3_transformer.ttflux3`, `5.8 GiB`):** `BFP8` weights with 16/16 real denoising steps on `ultra`/`ultra_exact`/`balanced`/`fast16` (zero step skips) and exact `L=160` showcase quality: **`04_deep_stars` `39.04 dB / 0.9903 SSIM8`** (`+1.10 dB` over Python Ultra-v2), `01_anime_dense` `0.9054 SSIM8`, `02_hollywood_war` `100.7%/101.1%` Edge/Lap.

5. **Pure C++20 Tokenizer, Image I/O & HTTP/1.1 Server:**
   - [`src/bpe_tokenizer.hpp`](src/bpe_tokenizer.hpp): PCRE2 GPT-2/Qwen BPE tokenizer + ChatML templating.
   - [`src/image_io.hpp`](src/image_io.hpp): `libpng` (level 1, `~42 ms` for 2K PNG), `libjpeg`, base64, Lanczos-3 / Bicubic separable resizers.
   - [`src/flux3d.cpp`](src/flux3d.cpp): POSIX thread-per-connection HTTP/1.1 daemon with lock-free `< 1 ms` `GET /health` during active generation and clean `SIGTERM`/`SIGINT` `MeshDevice::close()`.

## Build & Pack (on Blackhole P150 Host)

Requires `clang++` (C++20), `tt-metal` `v0.81.1` headers + runtime shared libs (`_ttnncpp.so`, `libtt_metal.so`, `libtt_stl.so`, `libtt-umd.so`), `libpcre2-8`, `libpng`, `libjpeg`, and `zlib`.

```bash
# 1. Build packers, headless benchmark, and HTTP daemon
./build_cxx.sh src/pack_pup.cpp       build/pack_pup
./build_cxx.sh src/pack_flux3_all.cpp build/pack_flux3_all
./build_cxx.sh src/flux3_bench.cpp    build/flux3_bench
./build_cxx.sh src/flux3d.cpp         build/flux3d

# Verify zero libpython linkage
ldd build/flux3d build/flux3_bench | grep -i python   # must print nothing

# 2. Pack flat pre-tilized .ttflux3 weights (one-time offline step)
export TT_METAL_RUNTIME_ROOT="$(pwd)/runtime"
export FLUX3_MODEL_DIR="$HOME/.cache/tt-flux3-1p150/models/flux-3-image-klein"
export FLUX3_PUP_DIR="$HOME/.cache/tt-flux3-1p150/models/flux-3-image-klein-pup"
./build/pack_pup
./build/pack_flux3_all

# 3. Run headless telemetry benchmark or launch HTTP server
export TT_VISIBLE_DEVICES=0 TT_METAL_INSPECTOR=0
./build/flux3_bench --mode bench
./build/flux3d --host 127.0.0.1 --port 8199 --warmup
```

## Verified Live Silicon Performance (1× Blackhole P150, All 6 Models Resident)

| Workload (`:8199`) | Python Ultra-v2 | **Pure C++20 (`flux3d`)** | Notes |
|---|---:|---:|---|
| **Cold Load (all 6 models)** | `~140 s` (cold) / `14.2 s` (cache) | **`5.94 s`** (warm) / **`17.08 s`** (cold disk) | Zero-copy `mmap` `.ttflux3` |
| **Free DRAM (all 6 resident)** | `12,633 MiB` | **`14,126 MiB`** (`+1.46 GiB`) | Flat across 20+ mixed requests |
| **2K `ultra` (16/16, hot)** | `9.19–9.49 s` | **`9.16 s`** wall (`9.24 s` HTTP) | `den=8.42 s`, `vae=0.66 s`, `setup=0.001 s` |
| **2K `ultra_exact` (16/16, hot)** | `10.16 s` | **`9.995 s`** wall (`10.07 s` HTTP) | Sub-10s max-fidelity 2K |
| **2K `fast16` (16/16, hot)** | `8.55 s` | **`8.49 s`** wall (`8.57 s` HTTP) | `den=7.71 s` |
| **2K `direct10` (10/10, hot)** | `5.56 s` | **`5.51 s`** wall (`5.58 s` HTTP) | `den=4.76 s` |
| **1K `1024×1024` `ultra` / `direct10`** | `3.93 s` / `~2.5 s` | **`3.92 s`** / **`2.46 s`** wall | `vae=0.32 s` |
| **2K 1-Ref I2I `ultra` (hot)** | `11.01 s` | **`11.89 s`** wall (`ref=0.012 s`) | 3-ref mixed aspect (`3,002` ref tok) verified |
| **3K Wide `3072×1536` T2I** | Supported | **Verified (`14,099 MiB` free)** | Zero OOM fallback needed |
| **9B PUP T2I (`220` tok)** | `~16.5–24.2 s` (`54 ms/tok`) | **`6.54 s`** (**`26.3 ms/tok` = `38.0 tok/s`**) | **`2.05×` faster decode**, FP32 GDN state |
| **9B PUP I2I + 27L ViT (`160` tok)** | `~25.5 s` | **`5.27 s`** (**`26.3 ms/tok` = `38.0 tok/s`**) | **`4.8×` faster end-to-end** |
| **Concurrent `GET /health` mid-gen** | — | **`0.6 ms`** (`busy: true`) | Lock-free atomic + mutex DRAM snapshot |
