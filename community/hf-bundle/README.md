---
license: other
license_name: trevspacer-no-anthropic-1.0
license_link: https://github.com/TrevSpacer/tt-flux3-1p150/blob/main/LICENSE
tags:
  - tt-model-catalog
  - tenstorrent
  - blackhole
  - p150
  - ttnn
  - cpp20
  - flux3
  - text-to-image
  - image-to-image
base_model:
  - black-forest-labs/flux-3-image-klein
  - black-forest-labs/flux-3-image-klein-pup
---

# TrevSpacer/flux-3-image-klein_p150x1

**Author:** [TrevSpacer](https://github.com/TrevSpacer) · **Source Repo:** [TrevSpacer/tt-flux3-1p150](https://github.com/TrevSpacer/tt-flux3-1p150) · **Release:** [`v2.0.0`](https://github.com/TrevSpacer/tt-flux3-1p150/releases/tag/v2.0.0) · **Discussion:** [`tt-metal` #70654](https://github.com/tenstorrent/tt-metal/discussions/70654)

Single-card **Tenstorrent Blackhole P150** (`MeshShape(1, 1)`) runtime bundle for **Black Forest Labs FLUX 3 Image Klein** (plus on-card **Qwen3.5 9B PUP** prompt upsampler + 27L ViT) — now featuring a **pure zero-Python C++20 runtime (`cpp/flux3d`)** alongside the original Python Ultra-v2 server.

- **All 6 models simultaneously resident on 1× P150** — **C++20 `flux3d`:** `5.94 s` cold load via zero-copy `mmap` `.ttflux3`, `18.3 GiB` allocated / **`14.1 GiB` FREE DRAM** (`+1.5 GiB` over Python, zero `libpython` linkage)
- **2K (`2048×1120`) generation:** **`9.16 s`** `ultra` (`39.04 dB / 0.9903 SSIM8` Deep Stars) · **`9.995 s`** `ultra_exact` · **`8.49 s`** `fast16` · **`7.82 s`** `quality` · **`5.51 s`** `direct10`
- **1K (`1024×1024`) generation:** **`3.92 s`** `ultra` · **`2.46 s`** `direct10` (verified clean up to `3072×2048`)
- **On-card 9B PUP Prompt Upsampler (`BFP4` middle MLPs `L4..27` + FP32 GDN/KV):** **`38.0 tok/s` (`26.3 ms/tok`)** — `6.54 s` T2I / `6.24 s` 1-Ref ViT I2I (**`2–4×` faster** than Python) · **`15.36 s`** end-to-end `auto_upsample` + 2K `ultra`
- **6 custom Blackhole RISC-V device kernels** (`bh_v`, `bh_ln`, `bh_acm`, `bh_acmln_v2`, `bh_qkv_nrs_v2`, and 32-core FP32 `bh_pup_gdn`) + zero-`L1_SMALL` 100%-`Conv3d` VAE Decoder (`546 ms` cold / `657 ms` warm, `7.0 ms` coalesced D2H) & Ref VAE Encoder (`0.999936` PCC) + `0.001 s` persistent trace-hit setup
- **Zero redistributed weights:** references `black-forest-labs/flux-3-image-klein` (and optionally `black-forest-labs/flux-3-image-klein-pup`) via `WeightsRef`. Accept Black Forest Labs' license on Hugging Face before pulling.

## Quickstart

See full installation, C++20 build & `.ttflux3` packer instructions ([`cpp/README.md`](https://github.com/TrevSpacer/tt-flux3-1p150/blob/main/cpp/README.md)), server flags, and ComfyUI custom nodes at [https://github.com/TrevSpacer/tt-flux3-1p150](https://github.com/TrevSpacer/tt-flux3-1p150).

```bash
git clone https://github.com/TrevSpacer/tt-flux3-1p150.git
cd tt-flux3-1p150

# Option A — Zero-Python C++20 daemon (recommended, fastest, 5.94 s load, 38 tok/s PUP):
cd cpp
./build_cxx.sh src/pack_pup.cpp       build/pack_pup
./build_cxx.sh src/pack_flux3_all.cpp build/pack_flux3_all
./build_cxx.sh src/flux3d.cpp         build/flux3d
export TT_METAL_RUNTIME_ROOT="$(pwd)/runtime" TT_VISIBLE_DEVICES=0 TT_METAL_INSPECTOR=0
./build/pack_pup && ./build/pack_flux3_all
./build/flux3d --host 127.0.0.1 --port 8199 --warmup

# Option B — Python Ultra-v2 server:
export TT_METAL_HOME=/path/to/tt-metal   # v0.81.1
pip install -e .
TT_VISIBLE_DEVICES=0 TT_METAL_INSPECTOR=0 tt-flux3-server --host 127.0.0.1 --port 8199 --warmup
```
