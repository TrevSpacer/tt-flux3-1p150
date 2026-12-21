# Engineering Notes — Single Blackhole P150 FLUX 3 Optimization Record

**Author:** [TrevSpacer](https://github.com/TrevSpacer) · **Hardware:** 1× Tenstorrent Blackhole P150 (`11×10 = 110` cores, `31.78 GiB` usable DRAM) · **Stack:** `ttnn 0.81.1` (`tenstorrent/tt-metal` `d80d9482a418cf04ddcbeecf6adb67010d3091e6`)

---

## 1. Silicon-Verified Speedups Kept

1. **Full `11×10` core grid (`110` cores vs `11×9 = 99`):** `tt_dit`'s `Attention.get_core_grid` hardcoded `full_grid.y - 1` to reserve a multi-chip CCL row that is unused at `TP=1`. Recovering row 10 sped up every transformer matmul.
2. **Swept Blackhole `11×10` `MinimalMatmulConfig` blockings** registered into `tt_dit.utils.matmul.grid_11_10_configs` at runtime (zero edits to `tt_dit` source):
   - `to_qkv` `(M, 3072, 9216)`: `(8, 8, 12, (2, 2))` (`2.526 ms` on `11×9` → **`1.865 ms`** with BFP8 input, `-26%`).
   - `proj_mlp` `(M, 3072, 18432, fuse_swiglu=True)`: `(8, 16, 8, (2, 2))` (`4.148 ms` → **`3.898 ms`**).
   - `proj_out` `(M, 12288, 3072, concat-free)`: `(8, 8, 12, (2, 2))` (`2.168 ms` → **`1.946 ms`**).
3. **4 Custom Full-FP32 Blackhole C++ `generic_op` Kernels** (`tt_flux3/flux3_bh_kernels.py`):
   - `v_split_bfp8`: `0.472 ms → 0.202 ms` (`2.34×`).
   - `layernorm_seg3`: `0.676 ms → 0.462 ms` (`0.9999983` PCC).
   - `addcmul_seg3`: `0.531 ms → 0.431 ms` (`0.9999984` PCC).
   - `addcmul_layernorm_seg3`: `0.910 ms → 0.699 ms` BFP8 / `0.745 ms` BF16 (`0.9999986` PCC, eliminates `26.8 GB/img` DRAM traffic & `496` kernels).
4. **`BFP8` mid-block activations + `pin_output_bf16=True`:** Cuts activation DRAM traffic in half while keeping `to_qkv` outputs in `BF16` so `dit_fused_distributed_rmsnorm` (`qk_norm`) stays valid.
5. **`L1_SMALL` sweet spot = `131,072 B` (128 KiB):** `64 KiB` OOMs when VAE Decode and Ref VAE Encode co-reside; `256 KiB` collides with static CBs; `128 KiB` fits both with `23 KiB` margin.
6. **Persistent LRU Trace Cache (`PersistentTraceCache`):** Reduces trace setup from `~0.5 s` to **`0.001 s`** on shape/profile hits across `ultra`, `ultra_exact`, `fast16`, `quality`, and `direct10`.

---

## 2. Measured & Rejected Alternatives

- **Merged `QKV+MLP` (`3072 → 27648`) raw matmul:** Measured `5.084 ms` *before* SwiGLU + `340 MB` DRAM write, losing to separate `to_qkv (1.865 ms)` + `fuse_swiglu proj_mlp (3.898 ms)` = `5.763 ms` total.
- **`dit_minimal_matmul_addcmul_fused` on `[x_a, mlp]`:** Only accepts a single `ttnn.Tensor`, not a concat-free list `[x_a, mlp]`; materializing a `228 MB` concat costs more than the `0.577 ms` `addcmul`.
- **Taylor-8 step skipping (`turbo`):** Skipping step 9 (`σ = 0.71 → 0.61`) softened faint stars (`81%` Laplacian) and occasionally warped crowded faces. Replaced by zero-skip `ultra` (16s), `fast16` (16s), and `direct10` (10s).
- **`VAE_LOFI` (`BFP8 + LoFi` VAE decode):** Saved only `20 ms` while collapsing quality `52.2 dB → 35.6 dB`. Kept `BF16 HiFi2` + Welford `HiFi4/FP32` GroupNorm (`56.00 dB` PSNR).
- **BF16 GDN/KV on 9B PUP:** Dropped greedy token match from `65/65` → `4/65`; kept GDN/KV in FP32 (`0` mismatch).

---

## 3. Critical Bugs Caught & Fixed

1. **FLUX 3 RoPE Scale & Sigma Schedule (`flux3_p150_server.py`):** Standalone prompts initially tiled/scrambled because `make_img_ids` missed `FLUX3_IMAGE_ROPE_SCALE = 0.5`, `make_ref_ids` used FLUX 2 axis 0 instead of FLUX 3 axis 3 (`l = -(1 + idx)`), and `flux3_sigmas` used FLUX 2 dynamic `mu` instead of constant `FLUX3_SHIFT = 6.93`. Verified to `0.00e+00` error vs CPU oracles (`1.19e-07` on sigmas).
2. **Qwen3-VL-4B Text Encoder Layer 4–7 Outlier (`tt_flux3_textenc.py`):** Keeping `layers[4..7].down_proj` in BF16 (`+100 MiB`) + `fp32_dest_acc_en=True` on RMSNorm snapped PCC from `0.884` scale drift → **`0.999990` PCC**.
3. **Square Reference VAE Encode Crash (`tt_flux3_vae_enc.py`):** Stride-2 `downsampler` convs inherited `tt_dit` decoder `slice_params` (`num_slices=4` on 2-tile-wide `64px` output). Clearing `slice_params`/`slice_default` fixed initial square refs, and v1.1 replaced all encoder `Conv2d` ops with `Conv3d` (see #4 below).
4. **Zero-`L1_SMALL` 100%-`Conv3d` Reference VAE Encoder (`tt_flux3_vae_enc.py`):** Under `ttnn 0.81.1`, `ttnn.conv2d` permanently pins a sliding-window config buffer in `L1_SMALL` (`131,072 B`) per unique `(H, W)` reference shape, causing HTTP 500 `L1_SMALL` OOM after ~25 distinct aspect ratios or on `16:9` widescreen refs at `768²`. Replacing all 23 encoder convolutions with `ttnn.experimental.conv3d` — zero-padding `conv_in` `3 → 32` channels (mathematically exact) and implementing `Conv3dDownsampler` with asymmetric `(0, 1, 0, 1)` `ttnn.pad` + native `stride=(1, 2, 2)` `conv3d` + swept `11×10` blockings — drops `L1_SMALL` usage to **`0 B`** across unlimited aspect ratios, cuts `512×512` warm encode time **`2.1×`** (`129 ms → 61.6 ms`), cuts encoder DRAM footprint **`91 MiB`** (`160 MiB → 68.8 MiB`), preserves **`PCC = 0.99987`**, and unlocks `768²` (`589,824`) even on `4× 16:9` widescreen references.
5. **Upstream `ttnn 0.81.1` `tiled_reshape` DRAM Leak & 3K VAE Recovery (`flux3_p150_fast.py`, `tt_flux3_textenc.py`, `flux3_p150_server.py`):** Calling `ttnn.Tensor.reshape([1, 1, H*W, C])` on a `TILE_LAYOUT` tensor whose width `W` is not a multiple of `32` triggers C++ `tiled_reshape` and permanently leaks `+32..64 MiB` DRAM per unseen `(H, W)` shape (`+1,935 MiB` observed over `1,266` production requests). Routing only `W % 32 != 0` reshapes through a zero-copy `ROW_MAJOR` metadata view (`_safe_tile_reshape`) inside both `GroupNorm` and `VaeAttention` eliminates the leak completely (`0 ms` overhead on `W % 32 == 0` 2K/1K decoder stages). Combined with explicit intermediate `ttnn.deallocate` in `tt_flux3_textenc.py` (preserving shared-buffer `reshape` return `out`) and `ondev_postprocess_uint8`, pre-clearing stale traces before uncached ref/shape changes, and automatic single-retry `trace_cache.clear()` on high-res VAE OOM, server DRAM holds flat at **`~12.54 GiB` free / `1,533 MiB` contiguous per bank** across arbitrary mixed-aspect multi-ref workloads.

---

## 4. Zero-Python C++20 Port, New Blackhole Kernels, Quality-Gated `BFP4`, & Hardware Traps (2026-12-21)

Full sources live in [`cpp/`](../cpp/README.md) (`flux3d`, `flux3_bench`, `pack_flux3_all`, `pack_pup`, 18 Blackhole RISC-V kernels, zero `libpython` linkage).

### New Silicon-Verified Wins Kept
1. **Flat 4096B-Aligned Pre-Tilized `.ttflux3` Format (`cpp/src/ttflux3_io.hpp`, `pack_flux3_all.cpp`, `pack_pup.cpp`):** Packs all 6 models offline with pre-merged QKV/SwiGLU/out projections, CPU-prepared `Conv3d` weights (`groups=1` reshape/permute, no device open), GroupNorm masks/RM weights, `BFP8`/`BFP4` tile payloads, and `HOST_ONLY` embedding tables. Runtime `mmap(MAP_POPULATE)` → `HostBuffer` DMA loads all 6 models (`18.3 GiB`) in **`5.94 s`** warm / **`17.08 s`** cold disk (`24×` faster than Python) and frees **`14,094–14,155 MiB` DRAM** (`+1.5 GiB` over Python).
2. **Coalesced `conv_out` D2H (`76.5 ms → 7.0 ms`, `10.9×` faster, `cpp/src/model_vae.hpp`):** Direct `.cpu().to_vector<bfloat16>()` on `[1, H, W, 3]` `ROW_MAJOR` transfers `H×W` (~2.3M) tiny 6-byte pages (`76.5 ms`). Reshaping on-device to `[1, 1, H, W * 3]` collapses it to `H` contiguous rows → **`7.0 ms` DMA + `0.5 ms` C++ SIMD BF16→`uint8`**, bit-exact, hang-proof at any width (`545.8 ms` cold / `657 ms` steady-state 2K VAE decode; `52.42 dB` vs. FP32 CPU oracle, `+0.28 dB` cleaner than Python; `ModelVaeEncoder` `0.999936` PCC).
3. **`l1_small_bytes = 0` + Transient L1 Scratch Unlocks `256×1024` SDPA (`4.767 ms`):** With 100%-`Conv3d` VAE Decoder and Encoder (`0` legacy `conv2d`), opening `MeshDevice` with `l1_small_bytes = 0` plus allocating PUP's `gdn_out_buf_` transiently in `std::optional<ttnn::Tensor>` reclaims `~135 KiB` L1/core across all 110 cores, eliminating the `1437696 vs 1499264` static CB collision.
4. **Two Additional Fused Blackhole RISC-V Kernels (`cpp/kernels/`):**
   - `bh_qkv_nrs_v2` (`0.818 ms`): fused QKV head-split + QK-RMSNorm (pack-time 32-row replicated `norm_q/k`) + RoPE + hardware BFP8 pack.
   - `bh_pup_gdn` (`126.3 µs/layer`): 32-core (1 head/core) FP32 fused `conv1d` + gated delta-net state update + RMSNorm in L1 (`3.03 ms/tok` across 24 GDN layers).
5. **Quality-Gated `BFP4` on 9B PUP Middle MLPs (`L4..27`, `DRAM_WIDTH_SHARDED_8`, `LoFi`):** Cuts `-1.68 GiB` DRAM and drives **`26.3 ms/tok` (`38.0 tok/s`, `2.05×` faster than Python's `54 ms/tok`)**, dropping 9B PUP T2I to `6.54 s`, 1-Ref ViT I2I to `6.24 s`, and end-to-end `auto_upsample` + 2K `ultra` to **`15.36 s`**, with crisp captions and FP32 GDN/KV state intact.

### Measured & Rejected in C++20 Port
- **Qwen3-VL-4B Text Encoder `BFP4` MLPs (`L8..31`):** Degraded 2K `04_deep_stars` by `-4.6 dB` (`28.00` vs. `32.61 dB` at `L=256`). Rejected; `flux3_textenc.ttflux3` is locked at **`ALL_BFP8` + `BF16` `L4..7` `down_proj` + `HiFi3`**, yielding **`39.04 dB / 0.9903 SSIM8`** on `04_deep_stars` (`+1.10 dB` over Python Ultra-v2).
- **On-device `to_layout(ROW_MAJOR)` on `C=3` `UINT8`:** Hangs Blackhole `ttnn 0.81.1` hardware (`tt-smi -r 0` required) due to 3-byte unaligned row stride. Replaced permanently by coalesced `[1, 1, H, W*3]` BF16 RM D2H.
- **Raising static 2 MiB `vm.nr_hugepages` to `2048` on 64 GiB host:** TT-UMD uses `1 × 1 GiB` hugepage per P150 (`/dev/hugepages`, `pagesize=1024M`); static 2 MiB hugepages remain `0/512` used and `.ttflux3` `mmap` uses Linux page cache + THP (`FileHugePages`), so reserving 4 GiB of 2 MiB hugepages yields `0 ms` gain while evicting weight page cache.

### `ttnn 0.81.1` C++20 Traps Caught & Fixed
- **Default-constructed `ttnn::Tensor::is_allocated()` segfaults (`0x48`):** Wrap optional device tensors in `std::optional<ttnn::Tensor>`.
- **`SdpaDecodeDeviceOperation` KV length alignment:** `tcap` must be an exact multiple of `k_chunk_size` (`3200 = 25 × 128`, not `3168`).
- **Rank-4 weight broadcast in `ttnn::matmul`:** Reshape packed Transformer linear weights & mod biases to 2D at load time so `matmul(rank3, weight)` stays rank 3.
- **Offline CPU tile packer runtime root:** Set `TT_METAL_RUNTIME_ROOT` even for CPU-only `.ttflux3` packing (`MetalContext` tile-size lookup).
