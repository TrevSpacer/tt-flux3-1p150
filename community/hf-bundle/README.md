---
license: apache-2.0
tags:
  - tt-model-catalog
  - tenstorrent
  - blackhole
  - p150
  - ttnn
  - flux3
  - text-to-image
  - image-to-image
base_model:
  - black-forest-labs/flux-3-image-klein
  - black-forest-labs/flux-3-image-klein-pup
---

# TrevSpacer/flux-3-image-klein_p150x1

**Author:** [TrevSpacer](https://github.com/TrevSpacer) · **Source Repo:** [TrevSpacer/tt-flux3-1p150](https://github.com/TrevSpacer/tt-flux3-1p150) · **Release:** [`v1.0.0`](https://github.com/TrevSpacer/tt-flux3-1p150/releases/tag/v1.0.0) · **Discussion:** [`tt-metal` #70654](https://github.com/tenstorrent/tt-metal/discussions/70654)

Single-card **Tenstorrent Blackhole P150** (`MeshShape(1, 1)`) runtime bundle for **Black Forest Labs FLUX 3 Image Klein** (plus optional on-card **Qwen3.5 9B PUP** prompt upsampler).

- **All 6 models simultaneously resident on 1× P150** (`~19.8 GiB` allocated, `~12.4 GiB` DRAM free)
- **`3.8–4.0 s`** at `1024×1024` (1K) · **`9.3 s`** at `2048×1120` (2K `ultra`, 16 steps) · **`5.4 s`** (`direct10`, 10 steps)
- **Multi-reference I2I** (up to 10 reference images; 2K + 3 custom refs in `14.5 s`)
- **4 custom Full-FP32 Blackhole C++ `ttnn.generic_op` kernels** + `56.0 dB` Conv3d/Welford VAE + `0.001 s` trace-hit setup
- **Zero redistributed weights:** references `black-forest-labs/flux-3-image-klein` (and optionally `black-forest-labs/flux-3-image-klein-pup`) via `WeightsRef`. Accept Black Forest Labs' license on Hugging Face before pulling.

## Quickstart

See full installation, server flags, and ComfyUI custom nodes at [https://github.com/TrevSpacer/tt-flux3-1p150](https://github.com/TrevSpacer/tt-flux3-1p150).

```bash
git clone https://github.com/TrevSpacer/tt-flux3-1p150.git
cd tt-flux3-1p150
export TT_METAL_HOME=/path/to/tt-metal   # v0.81.1
pip install -e .
TT_VISIBLE_DEVICES=0 TT_METAL_INSPECTOR=0 tt-flux3-server --host 127.0.0.1 --port 8199 --warmup
```
