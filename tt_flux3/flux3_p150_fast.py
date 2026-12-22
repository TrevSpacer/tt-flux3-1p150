#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""flux3_p150_fast.py -- Ultra-v2 Silicon-verified Blackhole P150 (11x10) fast transformer, VAE & PUP runtime for FLUX 3 Image Klein.

Zero edits to tt_dit or the ttnn wheel. Provides:
  - D3 Custom Blackhole C++ ttnn.generic_op kernels (flux3_bh_kernels.py):
      * v_split_bfp8:   Fused V head-split + BFP8 pack (0.472 -> 0.202 ms, 2.34x)
      * layernorm_seg3: 1-pass Full-FP32 L1 LayerNorm + 3-segment affine -> BFP8/BF16 (0.676 -> 0.462 ms, 0.9999983 PCC, deletes tok_mods!)
      * addcmul_seg3:   Row-major coalesced L1-gate-cached addcmul (0.531 -> 0.431 ms, 0.9999984 PCC)
  - D2 Persistent LRU Trace Cache + Zero Host Roundtrips:
      * Keeps pinned device trace slots across requests (setup_s 1.11 s -> ~0.03 s bit-exact!)
      * Keeps pe_dev on card (zero prompt_embeds D2H->H2D roundtrip)
      * On-device vae.preprocess_and_unpatchify (2.72 ms, zero latent D2H->H2D roundtrip)
      * Pre-allocated cached step schedule host tensors
  - D1 Per-Step Mixed Precision (ultra: [0..3, 10..15] T1 + [4..9] fast -> 9.45 s hot, 99.7%/99.6% Edge/Lap, 4x BF16 twin!)
  - Sub-0.52s / 56.0 dB 2K VAE Decoder + exact on-device uint8 postprocess + SDPA deadlock guard + PUP ViT/prefill builder
"""
from __future__ import annotations

from collections import OrderedDict
import gc
import math
import time
import numpy as np
import torch
from PIL import Image
import ttnn
from models.tt_dit.models.vae.vae_flux2 import Flux2VaeDecoder
from models.tt_dit.parallel.config import Flux2VaeParallelConfig, ParallelFactor
from models.tt_dit.utils import tensor as dit_tensor
import flux3_bh_kernels as bhk

# --- Blackhole P150 11x10 hardware constants (Rule 2a named constants) ---
TILE_SIZE = 32
DEFAULT_GRID_X = 11
DEFAULT_GRID_Y = 10
GN_MAX_PRISTINE_GRID_X = 8
GN_MAX_GRID_Y = 10
UINT8_SCALE = 255.0
DENORM_HALF = 0.5
CLAMP_MIN = 0.0
CLAMP_MAX = 1.0
M_SMALL_THRESHOLD = 1024
M_1K_THRESHOLD = 6144
M_3REF_THRESHOLD = 11000
TXT_SDPA_THRESHOLD = 1024
PATCH_STRIDE = 16
LATENT_DOWNSAMPLE = 8
LATENT_PACK_FACTOR = 2
LATENT_CHANNELS = 32
LATENT_PACKED_CHANNELS = 128
FLUX3_HIDDEN_DIM = 3072
NO_MID_RANGE = (999, -1)
MOD_SLICE_IMG_MODE = (0, 3)
MOD_SLICE_TXT_MODE = (0, 3)
MOD_SLICE_REF_MODE = (3, 6)
MOD_SLICE_JOINT_IMG = (3, 6)
MOD_SLICE_JOINT_TXT = (6, 9)
MOD_SLICE_JOINT_REF = (9, 12)
GN_GRID_X_CANDIDATES = (GN_MAX_PRISTINE_GRID_X, 4, 2, 1)
VAE_UP3_IDX = 3
BF16_QKV_MAX_N_BLOCK = 16
BF16_QKV_FALLBACK_N_SUB = (8, 1, 8)
VIT_PATCH_SIZE = 16
VIT_MERGE_SIZE = 2
VIT_FACTOR = VIT_PATCH_SIZE * VIT_MERGE_SIZE
VIT_BASE_GRID = 48
VIT_NORM_MEAN = 0.5
VIT_NORM_STD = 0.5
VIT_IMG_PAD_TOKEN = "<|image_pad|>"
VIT_IMG_PAD_ID = 248056
PUP_MIN_SIDE = 64
PUP_MAX_REF_AREA = 262144
PUP_RGB_SCALE = 255.0
PUP_TEMPORAL_FRAMES = 2
RGB_CHANNELS = 3
MROPE_AXES = 3
TRACE_DUMMY_T = 1.0
TRACE_DUMMY_TGT = 0.9
TRACE_DUMMY_DT = -0.1
# Strictly 1 active trace slot on device prevents ttnn trace-scratch from overwriting another slot's pinned buffers!
# One unified "std" slot holds both ("ultra_exact", "fast") traces, so ultra/ultra_exact/fast16/quality/direct10
# all share that single slot with setup_s=0.001 s and zero cross-slot aliasing.
MAX_CACHED_TRACE_SLOTS = 1
STD_SLOT_TIERS = ("ultra_exact", "fast")
BALANCED_SLOT_TIERS = ("balanced",)
NDIM_4D = 4
UNPATCHIFY_PERMUTE = (0, 1, 4, 2, 5, 3)
NCHW_TO_NHWC = (0, 2, 3, 1)
NHWC_TO_NCHW = (0, 3, 1, 2)
VIT_PATCH_PERMUTE = (2, 5, 3, 6, 0, 1, 4, 7)
VIT_POS_PERMUTE = (1, 3, 2, 4, 0)

# Swept Blackhole 11x10 MinimalMatmulConfig tuples: (M_blk, K_blk, N_blk, sub_h, sub_w)
MM_CFG_BF16_ACC = {
    "2k": {
        "qkv": (8, 8, 16, 2, 4),
        "mlp": (8, 8, 8, 1, 8),
        "out": (8, 8, 12, 4, 2),
    },
    "3ref": {
        "qkv": (8, 8, 8, 1, 8),
        "mlp": (8, 16, 8, 2, 4),
        "out": (8, 8, 12, 4, 2),
    },
    "1k": {
        "qkv": (8, 8, 16, 2, 4),
        "mlp": (8, 16, 8, 2, 4),
        "out": (8, 8, 12, 4, 2),
    },
    "small": {
        "qkv": (4, 8, 8, 2, 4),
        "mlp": (4, 8, 8, 2, 4),
        "out": (4, 8, 8, 2, 4),
    },
}

MM_CFG_FP32_ACC = {
    "2k": {
        "qkv": (8, 8, 12, 1, 4),
        "mlp": (8, 16, 8, 1, 4),
        "out": (8, 8, 12, 2, 2),
    },
    "3ref": {
        "qkv": (8, 8, 12, 1, 4),
        "mlp": (8, 16, 8, 1, 4),
        "out": (8, 8, 12, 2, 2),
    },
    "1k": {
        "qkv": (8, 8, 12, 1, 4),
        "mlp": (8, 16, 8, 1, 4),
        "out": (8, 8, 12, 2, 2),
    },
    "small": {
        "qkv": (4, 8, 8, 2, 2),
        "mlp": (4, 8, 8, 2, 2),
        "out": (4, 8, 8, 2, 2),
    },
}

# Swept SDPA chunk sizes (q_chunk, k_chunk) on Blackhole 11x10
SDPA_CHUNK_2K_Q16 = (256, 512)
SDPA_CHUNK_2K_Q8 = (256, 768)
SDPA_Q_CHUNK_LARGE = 256
SDPA_CHUNK_TXT = (64, 128)
SDPA_CHUNK_SMALL = (128, 256)

# Swept Conv3dConfig tuples (C_in_blk, C_out_blk, H_blk, W_blk) for 2K Flux2VaeDecoder (518 ms, 56.0 dB!)
VAE_CONV3D_BLOCKINGS = {
    "up0_512_512":   (256, 128, 4, 16),
    "up1_512_512":   (256, 128, 8, 16),
    "up1up_512_512": (256, 128, 8, 16),
    "up2_512_256":   (256, 128, 8, 16),
    "up2_256_256":   (256, 128, 4, 32),
    "up2up_256_256": (256, 128, 4, 32),
    "up3_256_128":   (256, 128, 4, 32),
    "up3_128_128":   (128, 128, 4, 64),
    "conv_out":      (128, 32, 32, 32),
}

# Locked Silicon-Verified Precision Frontier Tiers (with 3 Full-FP32 Blackhole C++ generic_op kernels)
TIER_SPECS = {
    # T1 + 3 C++ kernels: Single-trace pristine BF16 pixel-twin (10.12 s 2K 16/16, 38.25 dB Stars / 0.9890, 48.35 dB k0, 0.914 Anime)
    "ultra_exact": dict(
        edge_mm=("HiFi2", True, False),
        mid_mm=("LoFi", False, False),
        edge_sdpa=("HiFi2", False, False, False, False),
        mid_sdpa=("HiFi2", False, False, False, True),
        mid_range=(4, 24),
        img_mid_range=None,
        edge_xc_bfp8=False,
    ),
    # P2_j02 + 3 C++ kernels: Single-trace sub-10s HiFi2-SDPA everywhere (9.83 s 2K 16/16, 48.60 dB k0, 99.5%/98.5% Edge/Lap)
    "balanced": dict(
        edge_mm=("HiFi2", True, False),
        mid_mm=("LoFi", False, False),
        edge_sdpa=("HiFi2", False, False, False, False),
        mid_sdpa=("HiFi2", False, False, False, True),
        mid_range=(3, 25),
        img_mid_range=(1, 4),
        edge_xc_bfp8=False,
    ),
    # T5 + 3 C++ kernels: Max-speed 16/16 pristine faces (8.46 s 2K 16/16, 33.91 dB Stars / 0.9768, 46.29 dB k0)
    "fast": dict(
        edge_mm=("HiFi2", False, False),
        mid_mm=("LoFi", False, False),
        edge_sdpa=("HiFi2", False, False, False, False),
        mid_sdpa=("LoFi", False, True, True, True),
        mid_range=(1, 27),
        img_mid_range=(1, 4),
        edge_xc_bfp8=True,
    ),
}
# Backward-compatible alias for single-tier ultra
TIER_SPECS["ultra"] = TIER_SPECS["ultra_exact"]

# Per-step mixed-precision schedules (16-step step-map -> tier name)
# ultra_v2 (CPP_S3_u4_f6_u6): steps [0..3, 10..15] = ultra_exact, steps [4..9] = fast
# Verified 9.45 s hot 2K, 99.7%/99.6% Edge/Lap, 37.94 dB / 0.9886 Stars, 0.905 Anime, 0.948 Sci-Fi, 4x zoom BF16 twin!
ULTRA_V2_NUM_STEPS = 16
ULTRA_V2_HI_STEPS = frozenset((0, 1, 2, 3, 10, 11, 12, 13, 14, 15))


def build_step_tier_map(schedule_mode: str, n_steps: int) -> list[str]:
    """Return per-step tier key list of length n_steps."""
    if schedule_mode == "ultra_v2" and n_steps == ULTRA_V2_NUM_STEPS:
        return ["ultra_exact" if k in ULTRA_V2_HI_STEPS else "fast" for k in range(n_steps)]
    tier_key = "ultra_exact" if schedule_mode == "ultra_v2" else schedule_mode
    return [tier_key] * n_steps


def _shape_bucket(seq_len: int) -> str:
    if seq_len <= M_SMALL_THRESHOLD:
        return "small"
    if seq_len <= M_1K_THRESHOLD:
        return "1k"
    if seq_len >= M_3REF_THRESHOLD:
        return "3ref"
    return "2k"


def _make_mm_cfg(seq_len: int, op: str, fp32_acc: bool, grid, in_bfp8: bool = True) -> ttnn.MinimalMatmulConfig:
    table = MM_CFG_FP32_ACC if fp32_acc else MM_CFG_BF16_ACC
    m_b, k_b, n_b, sh, sw = table[_shape_bucket(seq_len)][op]
    if op == "qkv" and not fp32_acc and not in_bfp8 and n_b >= BF16_QKV_MAX_N_BLOCK:
        n_b, sh, sw = BF16_QKV_FALLBACK_N_SUB
    return ttnn.MinimalMatmulConfig(
        M_block_size=m_b,
        K_block_size=k_b,
        N_block_size=n_b,
        subblock_h=sh,
        subblock_w=sw,
        compute_with_storage_grid_size=grid,
    )


def _pick_sdpa_cfg(seq_len: int, q_bfp8: bool, exp_approx: bool, grid) -> ttnn.SDPAProgramConfig:
    if seq_len <= TXT_SDPA_THRESHOLD:
        qc, kc = SDPA_CHUNK_TXT
    else:
        qc, kc = SDPA_CHUNK_2K_Q8 if q_bfp8 else SDPA_CHUNK_2K_Q16
    return ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=(grid.x, grid.y),
        q_chunk_size=qc,
        k_chunk_size=kc,
        exp_approx_mode=exp_approx,
    )


def _fast_block_core(
    blk,
    x,
    seq_len: int,
    n_img: int,
    n_ref: int,
    rope,
    seg_tables,
    mods_fallback,
    is_joint: bool,
    last: bool,
    kbank: bhk.BlackholeKernelBank | None,
    pre_xc=None,
    next_norm_dt=None,
):
    """Unified zero-copy fast path using 4 custom Blackhole C++ generic_op kernels when eligible."""
    cfg = blk._fast_cfg
    mesh = blk._mesh_device
    grid = mesh.compute_with_storage_grid_size()
    x_c_bfp8 = cfg["x_c_bfp8"]
    q_bfp8 = cfg["q_bfp8"]
    kc_mm = cfg["kc_mm"]
    kc_sdpa = cfg["kc_sdpa"]
    fp32_mm = cfg["fp32_mm"]
    exp_approx = cfg["exp_approx"]
    norm_out_dt = ttnn.bfloat8_b if x_c_bfp8 else ttnn.bfloat16

    use_bh_seg = (
        (kbank is not None)
        and (seg_tables is not None)
        and (seq_len >= bhk.MIN_CUSTOM_SEQ_LEN)
        and (n_img % bhk.TILE_SIZE == 0)
        and (n_ref % bhk.TILE_SIZE == 0)
    )

    # 1. LayerNorm: reuse pre_xc from previous block's fused addcmul_layernorm_seg3 when present!
    if pre_xc is not None:
        x_c = pre_xc
        b_tbl, w_tbl, g_tbl = seg_tables
    elif use_bh_seg:
        b_tbl, w_tbl, g_tbl = seg_tables
        x_c = kbank.layernorm_seg3(x, w_tbl, b_tbl, n_img, n_ref, norm_out_dt)
    else:
        shift, scale1, _gate = mods_fallback
        dyn_w = ttnn.unsqueeze(scale1, 0) if is_joint else scale1
        dyn_b = ttnn.unsqueeze(shift, 0) if is_joint else shift
        x_c = ttnn.squeeze(
            blk.norm(ttnn.unsqueeze(x, 0), dynamic_weight=dyn_w, dynamic_bias=dyn_b, dtype=norm_out_dt),
            0,
        )

    # 2. to_qkv with swept 11x10 blocking
    attn = blk.attn
    mc_qkv = _make_mm_cfg(seq_len, "qkv", fp32_mm, grid, in_bfp8=x_c_bfp8)
    qf, kf, vf = ttnn.experimental.minimal_matmul_split(
        x_c,
        attn.to_qkv.weight.data,
        chunks=3,
        dim=-1,
        bias_tensor=attn.to_qkv.bias.data if attn.to_qkv.bias is not None else None,
        config=mc_qkv,
        compute_kernel_config=kc_mm,
        dtype=ttnn.bfloat16,
    )

    # 3. Fused Q/K RMSNorm + RoPE + head-split; K directly emits BFP8
    cos, sin = rope
    tm = attn.trans_mat
    nh = attn.n_local_heads
    q_dt = ttnn.bfloat8_b if q_bfp8 else ttnn.bfloat16
    q = attn.norm_q(ttnn.unsqueeze(qf, 0), num_heads_per_device=nh, rope_cos=cos, rope_sin=sin, trans_mat=tm, per_head_norm=True, dtype=q_dt)
    k = attn.norm_k(ttnn.unsqueeze(kf, 0), num_heads_per_device=nh, rope_cos=cos, rope_sin=sin, trans_mat=tm, per_head_norm=True, dtype=ttnn.bfloat8_b)
    ttnn.deallocate(qf)
    ttnn.deallocate(kf)

    # 4. Fused V head-split + BF16->BFP8 pack via custom Blackhole C++ kernel (0.472 -> 0.202 ms!)
    if kbank is not None and seq_len >= bhk.MIN_CUSTOM_SEQ_LEN:
        v = kbank.v_split_bfp8(vf, nh)
        ttnn.deallocate(vf)
    else:
        v_tmp, _, _ = ttnn.experimental.nlp_create_qkv_heads(
            ttnn.unsqueeze(vf, 0), num_heads=nh, num_kv_heads=0, transpose_k_heads=False
        )
        ttnn.deallocate(vf)
        v = ttnn.typecast(v_tmp, ttnn.bfloat8_b)
        ttnn.deallocate(v_tmp)

    # 5. Plain SDPA with output_concat_heads=True + partial-q-chunk LoFi deadlock guard
    # Blackhole ttnn 0.81.1 LoFi SDPA deadlocks on any non-256-aligned seq_len (e.g. S=4256, 9024, 9376).
    partial_q_chunk = (seq_len % SDPA_Q_CHUNK_LARGE != 0)
    use_safe_sdpa = (seq_len < M_1K_THRESHOLD) or partial_q_chunk
    eff_kc_sdpa = cfg["kc_sdpa_safe"] if use_safe_sdpa else kc_sdpa
    eff_exp_approx = False if use_safe_sdpa else exp_approx
    sdpa_pc = _pick_sdpa_cfg(seq_len, q_bfp8, eff_exp_approx, grid)
    x_a_4d = ttnn.transformer.scaled_dot_product_attention(
        q, k, v,
        is_causal=False,
        program_config=sdpa_pc,
        compute_kernel_config=eff_kc_sdpa,
        output_concat_heads=True,
    )
    ttnn.deallocate(q)
    ttnn.deallocate(k)
    ttnn.deallocate(v)
    x_a = ttnn.squeeze(x_a_4d, 0)

    # Last joint block slices to image tokens only before MLP + proj_out + addcmul
    mlp_seq = seq_len
    if last:
        x_c_s = x_c[:, :n_img, :]
        x_a_s = x_a[:, :n_img, :]
        x_s = x[:, :n_img, :]
        ttnn.deallocate(x_c)
        ttnn.deallocate(x_a)
        x_c, x_a, x = x_c_s, x_a_s, x_s
        mlp_seq = n_img

    # 6. proj_mlp with fused SwiGLU
    mlp_out_dt = ttnn.bfloat8_b if q_bfp8 else ttnn.bfloat16
    mc_mlp = _make_mm_cfg(mlp_seq, "mlp", fp32_mm, grid)
    mlp = ttnn.experimental.minimal_matmul(
        x_c,
        blk.proj_mlp.weight.data,
        bias_tensor=blk.proj_mlp.bias.data if blk.proj_mlp.bias is not None else None,
        config=mc_mlp,
        compute_kernel_config=kc_mm,
        dtype=mlp_out_dt,
        fuse_swiglu=True,
    )
    ttnn.deallocate(x_c)

    # 7. Concat-free proj_out([x_a, mlp]) + custom coalesced addcmul_seg3 (0.531 -> 0.431 ms!)
    mc_out = _make_mm_cfg(mlp_seq, "out", fp32_mm, grid)
    p = ttnn.experimental.minimal_matmul(
        [x_a, mlp],
        blk.proj_out.weight.data,
        bias_tensor=blk.proj_out.bias.data if blk.proj_out.bias is not None else None,
        config=mc_out,
        compute_kernel_config=kc_mm,
        dtype=ttnn.bfloat16,
    )
    ttnn.deallocate(x_a)
    ttnn.deallocate(mlp)

    next_xc = None
    if use_bh_seg and (next_norm_dt is not None) and (not last):
        out, next_xc = kbank.addcmul_layernorm_seg3(x, p, g_tbl, w_tbl, b_tbl, n_img, n_ref, next_norm_dt)
    elif use_bh_seg:
        out = kbank.addcmul_seg3(x, p, g_tbl, n_img, 0 if last else n_ref)
    else:
        gate = mods_fallback[2]
        if last:
            gate = gate[:, :n_img, :]
        out = ttnn.addcmul(x, p, gate)
    ttnn.deallocate(p)
    return out, next_xc


def install_fast_transformer(
    model,
    arch,
    tier_spec: dict,
    kbank: bhk.BlackholeKernelBank | None = None,
    v_l1_split: bool = False,
):
    """Install fast zero-copy block runners + custom Blackhole C++ kernels + hoisted forward onto TtFlux3."""
    del v_l1_split

    def make_kc(fid_name, fp32_acc, approx, packer_l1=True):
        kw = dict(
            math_fidelity=getattr(ttnn.MathFidelity, fid_name),
            math_approx_mode=approx,
            fp32_dest_acc_en=fp32_acc,
        )
        if packer_l1 is not None:
            kw["packer_l1_acc"] = packer_l1
        return ttnn.init_device_compute_kernel_config(arch, **kw)

    e_fid, e_fp32, e_ap = tier_spec["edge_mm"]
    m_fid, m_fp32, m_ap = tier_spec["mid_mm"]
    es_fid, es_fp32, es_ap, es_xa, es_q8 = tier_spec["edge_sdpa"]
    ms_fid, ms_fp32, ms_ap, ms_xa, ms_q8 = tier_spec["mid_sdpa"]

    kc_mm_edge = make_kc(e_fid, e_fp32, e_ap, True)
    kc_mm_mid = make_kc(m_fid, m_fp32, m_ap, True)
    kc_sd_edge = make_kc(es_fid, es_fp32, es_ap, None)
    kc_sd_mid = make_kc(ms_fid, ms_fp32, ms_ap, None)
    kc_sd_safe = make_kc("HiFi2", False, False, None)

    edge_cfg = dict(
        kc_mm=kc_mm_edge, kc_sdpa=kc_sd_edge, kc_sdpa_safe=kc_sd_safe, fp32_mm=e_fp32,
        exp_approx=es_xa, q_bfp8=es_q8, x_c_bfp8=bool(tier_spec.get("edge_xc_bfp8", False)),
    )
    mid_cfg = dict(
        kc_mm=kc_mm_mid, kc_sdpa=kc_sd_mid, kc_sdpa_safe=kc_sd_safe, fp32_mm=m_fp32,
        exp_approx=ms_xa, q_bfp8=ms_q8, x_c_bfp8=True,
    )

    def bind_mode(blk, cfg):
        blk._fast_cfg = cfg
        def fast_mode_run(x, n, rope, mods, seg1_tbl=None, pre_xc=None, next_norm_dt=None):
            return _fast_block_core(
                blk, x, n, n, 0, rope, seg1_tbl, mods, is_joint=False, last=False, kbank=kbank,
                pre_xc=pre_xc, next_norm_dt=next_norm_dt,
            )
        blk.run = fast_mode_run

    def bind_joint(blk, cfg):
        blk._fast_cfg = cfg
        def fast_joint_run(x, seq_len, n_img, n_ref, rope, seg3_tbl, tok_fallback, last=False, pre_xc=None, next_norm_dt=None):
            return _fast_block_core(
                blk, x, seq_len, n_img, n_ref, rope, seg3_tbl, tok_fallback, is_joint=True, last=last, kbank=kbank,
                pre_xc=pre_xc, next_norm_dt=next_norm_dt,
            )
        blk.run = fast_joint_run

    for blk in model.txt_blocks:
        bind_mode(blk, edge_cfg)
    for blk in model.ref_blocks:
        bind_mode(blk, edge_cfg)
    img_lo, img_hi = tier_spec.get("img_mid_range") or NO_MID_RANGE
    for i, blk in enumerate(model.img_blocks):
        bind_mode(blk, mid_cfg if img_lo <= i < img_hi else edge_cfg)
    j_lo, j_hi = tier_spec["mid_range"]
    for i, blk in enumerate(model.joint_blocks):
        bind_joint(blk, mid_cfg if j_lo <= i < j_hi else edge_cfg)

    def forward_hoisted(img, ref_emb, prompt_emb, t_fed, target_fed, zero, ropes, onehot, plan):
        n_img, n_ref_v, L, S = plan["img"], plan["ref"], plan["txt"], plan["S"]
        n_ref = int(n_ref_v or 0)
        mi, mz = model.temb(t_fed, target_fed, zero)
        x = model.x_embedder_img(img)
        im_s, im_e = MOD_SLICE_IMG_MODE
        tm_s, tm_e = MOD_SLICE_TXT_MODE
        rm_s, rm_e = MOD_SLICE_REF_MODE
        ji_s, ji_e = MOD_SLICE_JOINT_IMG
        jt_s, jt_e = MOD_SLICE_JOINT_TXT
        jr_s, jr_e = MOD_SLICE_JOINT_REF

        use_bh_img = (kbank is not None) and (n_img >= bhk.MIN_CUSTOM_SEQ_LEN) and (n_img % bhk.TILE_SIZE == 0)
        img_seg1 = kbank.build_seg1_tables(tuple(mi[im_s:im_e])) if use_bh_img else None
        img_last = len(model.img_blocks) - 1
        pre_xc = None
        for i, blk in enumerate(model.img_blocks):
            nxt_dt = (
                (ttnn.bfloat8_b if model.img_blocks[i + 1]._fast_cfg["x_c_bfp8"] else ttnn.bfloat16)
                if (use_bh_img and i < img_last)
                else None
            )
            x, pre_xc = blk.run(x, n_img, ropes["img"], tuple(mi[im_s:im_e]), seg1_tbl=img_seg1, pre_xc=pre_xc, next_norm_dt=nxt_dt)
        if img_seg1 is not None:
            for t_ in img_seg1:
                ttnn.deallocate(t_)

        t = prompt_emb
        for blk in model.txt_blocks:
            t, _ = blk.run(t, L, ropes["txt"], tuple(mz[tm_s:tm_e]), seg1_tbl=None)

        parts = [x]
        if ref_emb is not None:
            use_bh_ref = (kbank is not None) and (n_ref >= bhk.MIN_CUSTOM_SEQ_LEN) and (n_ref % bhk.TILE_SIZE == 0)
            ref_seg1 = kbank.build_seg1_tables(tuple(mz[rm_s:rm_e])) if use_bh_ref else None
            ref_last = len(model.ref_blocks) - 1
            r = ref_emb
            r_pre_xc = None
            for i, blk in enumerate(model.ref_blocks):
                nxt_dt = (
                    (ttnn.bfloat8_b if model.ref_blocks[i + 1]._fast_cfg["x_c_bfp8"] else ttnn.bfloat16)
                    if (use_bh_ref and i < ref_last)
                    else None
                )
                r, r_pre_xc = blk.run(r, n_ref, ropes["ref"], tuple(mz[rm_s:rm_e]), seg1_tbl=ref_seg1, pre_xc=r_pre_xc, next_norm_dt=nxt_dt)
            if ref_seg1 is not None:
                for t_ in ref_seg1:
                    ttnn.deallocate(t_)
            parts.append(r)
        parts.append(t)
        seq = ttnn.concat(parts, dim=1)

        use_bh_joint = (
            (kbank is not None)
            and (S >= bhk.MIN_CUSTOM_SEQ_LEN)
            and (n_img % bhk.TILE_SIZE == 0)
            and (n_ref % bhk.TILE_SIZE == 0)
        )
        if use_bh_joint:
            seg3_tbl = kbank.build_seg3_tables(mi[ji_s:ji_e], mz[jr_s:jr_e] if ref_emb is not None else None, mz[jt_s:jt_e])
            tok = None
        else:
            seg3_tbl = None
            _, tok = model.tok_mods(mi[ji_s:ji_e], mz[jr_s:jr_e] if ref_emb is not None else None, mz[jt_s:jt_e], onehot)

        last = len(model.joint_blocks) - 1
        j_pre_xc = None
        for i, blk in enumerate(model.joint_blocks):
            nxt_dt = (
                (ttnn.bfloat8_b if model.joint_blocks[i + 1]._fast_cfg["x_c_bfp8"] else ttnn.bfloat16)
                if (use_bh_joint and i < last)
                else None
            )
            seq, j_pre_xc = blk.run(
                seq, S, n_img, n_ref, ropes["joint"], seg3_tbl, tok, last=(i == last),
                pre_xc=j_pre_xc, next_norm_dt=nxt_dt,
            )
        if seg3_tbl is not None:
            for t_ in seg3_tbl:
                ttnn.deallocate(t_)

        out = ttnn.squeeze(model.norm_out(ttnn.unsqueeze(seq, 0), dynamic_weight=mi[6], dynamic_bias=mi[7]), 0)
        return model.proj_out(out, gather_output=True)

    model.forward_hoisted = forward_hoisted


class PersistentTraceCache:
    """LRU cache of pinned transformer trace slots (1 or 2 traces per slot) -> setup_s 1.11s -> ~0.03s!"""

    def __init__(self, mesh, max_slots: int = MAX_CACHED_TRACE_SLOTS):
        self.mesh = mesh
        self.max_slots = max_slots
        self._slots: OrderedDict[tuple, dict] = OrderedDict()
        self._host_sig_cache: dict[tuple, tuple[list, list, list]] = {}

    def get_host_schedule(self, sig: list[float]):
        import h3_cardpics_r1 as r1
        key = tuple(sig)
        cached = self._host_sig_cache.get(key)
        if cached is not None:
            return cached
        n_steps = len(sig) - 1
        h_tfed = [dit_tensor.from_torch(torch.tensor([[r1.fed_timestep(sig[k])]], dtype=torch.float32), dtype=ttnn.float32, on_host=True) for k in range(n_steps)]
        h_tgt = [dit_tensor.from_torch(torch.tensor([[r1.fed_timestep(sig[k + 1])]], dtype=torch.float32), dtype=ttnn.float32, on_host=True) for k in range(n_steps)]
        h_dt = [dit_tensor.from_torch(torch.tensor([[sig[k + 1] - sig[k]]], dtype=torch.float32), dtype=ttnn.float32, on_host=True) for k in range(n_steps)]
        cached = (h_tfed, h_tgt, h_dt)
        self._host_sig_cache[key] = cached
        return cached

    def _free_slot(self, slot: dict):
        for tid in slot["tids"].values():
            try:
                ttnn.release_trace(self.mesh, tid)
            except Exception:
                pass
        for t in slot["owned_tensors"]:
            if t is not None:
                try:
                    ttnn.deallocate(t)
                except Exception:
                    pass
        ttnn.synchronize_device(self.mesh)

    def clear(self):
        """Release all cached transformer traces (called before PUP trace capture so TRACE_REGION never collides)."""
        while self._slots:
            _, slot = self._slots.popitem(last=False)
            self._free_slot(slot)

    def get_or_build(self, key: tuple, builder_fn) -> tuple[dict, bool]:
        slot = self._slots.get(key)
        if slot is not None:
            self._slots.move_to_end(key)
            return slot, True
        while len(self._slots) >= self.max_slots:
            _, old = self._slots.popitem(last=False)
            self._free_slot(old)
        slot = builder_fn()
        self._slots[key] = slot
        return slot, False


def _prepare_prompt_emb_on_device(mesh, model, prep: dict) -> ttnn.Tensor:
    """Run model.context_embedder directly on on-device pe_dev (zero D2H->H2D roundtrip!) or fallback to CPU tensor."""
    pe_dev = prep.get("prompt_embeds_dev")
    if pe_dev is not None:
        pe_in = ttnn.squeeze(pe_dev, 0) if len(pe_dev.shape) == NDIM_4D else pe_dev
        emb = model.context_embedder(pe_in)
        return emb
    dev_prompt = dit_tensor.from_torch(prep["prompt_embeds"], device=mesh)
    emb = model.context_embedder(dev_prompt)
    ttnn.deallocate(dev_prompt)
    return emb


def run_fast_denoise_and_decode(
    mesh,
    model,
    vae,
    prep: dict,
    h_img: int,
    w_img: int,
    kernel_mode: str,
    warmed_shapes: set,
    kbank: bhk.BlackholeKernelBank | None = None,
    trace_cache: PersistentTraceCache | None = None,
):
    """Zero-skip persistent-traced Euler denoise + 3 Blackhole C++ kernels + on-device 2.7ms unpatchify + 518ms/56dB VAE."""
    import cardpics_f3shape as sh

    sig = [float(s) for s in prep["sigmas"]]
    n_steps = len(sig) - 1
    h_tok, w_tok = h_img // PATCH_STRIDE, w_img // PATCH_STRIDE
    n_img = h_tok * w_tok
    has_ref = "image_cond_hidden_states" in prep and prep["image_cond_hidden_states"] is not None
    n_ref = int(prep["image_cond_hidden_states"].shape[1]) if has_ref else 0
    L = int(prep["L"]) if "L" in prep else int(prep["prompt_embeds"].shape[1])
    plan = sh.stream_plan(n_img, n_ref, L)
    step_tier_map = build_step_tier_map(kernel_mode, n_steps)
    tier_family = "balanced" if kernel_mode == "balanced" else "std"
    slot_tiers = BALANCED_SLOT_TIERS if tier_family == "balanced" else STD_SLOT_TIERS
    slot_key = (h_tok, w_tok, n_ref, L, tier_family)

    t_setup0 = time.perf_counter()
    # On a trace-cache miss, release the previous slot BEFORE allocating any new buffers/traces
    if trace_cache is not None and slot_key not in trace_cache._slots:
        trace_cache.clear()

    new_prompt_emb = _prepare_prompt_emb_on_device(mesh, model, prep)
    pe_dev = prep.pop("prompt_embeds_dev", None)
    if pe_dev is not None:
        ttnn.deallocate(pe_dev)
    new_ref_emb = None
    if has_ref:
        dev_ref = dit_tensor.from_torch(prep["image_cond_hidden_states"], device=mesh)
        new_ref_emb = model.x_embedder_ref(dev_ref)
        ttnn.deallocate(dev_ref)

    arch = mesh.arch()

    def _build_slot():
        segs = ("img", "ref", "txt") if has_ref else ("img", "txt")
        ropes = {}
        owned = []
        tids = {}
        try:
            for seg in segs:
                c, s = prep[f"rope_{seg}_cos"], prep[f"rope_{seg}_sin"]
                rc = dit_tensor.from_torch(c.unsqueeze(0).unsqueeze(0), device=mesh, dtype=ttnn.float32)
                rs = dit_tensor.from_torch(s.unsqueeze(0).unsqueeze(0), device=mesh, dtype=ttnn.float32)
                ropes[seg] = (rc, rs)
                owned.extend([rc, rs])
            rj_c = ttnn.concat([ropes[seg][0] for seg in segs], dim=2)
            rj_s = ttnn.concat([ropes[seg][1] for seg in segs], dim=2)
            ropes["joint"] = (rj_c, rj_s)
            owned.extend([rj_c, rj_s])

            onehot = dit_tensor.from_torch(
                torch.tensor(sh.onehot_rows(n_img, n_ref, L), dtype=torch.bfloat16).unsqueeze(0),
                device=mesh,
            )
            dev_prompt_emb = ttnn.clone(new_prompt_emb)
            dev_ref_emb = ttnn.clone(new_ref_emb) if new_ref_emb is not None else None
            dev_zero = dit_tensor.from_torch(torch.tensor([[0.0]], dtype=torch.float32), dtype=ttnn.float32, device=mesh)
            dev_lat = dit_tensor.from_torch(prep["latents"], device=mesh)
            dev_tfed = dit_tensor.from_torch(torch.tensor([[TRACE_DUMMY_T]], dtype=torch.float32), dtype=ttnn.float32, device=mesh)
            dev_tgt = dit_tensor.from_torch(torch.tensor([[TRACE_DUMMY_TGT]], dtype=torch.float32), dtype=ttnn.float32, device=mesh)
            dev_dt = dit_tensor.from_torch(torch.tensor([[TRACE_DUMMY_DT]], dtype=torch.float32), dtype=ttnn.float32, device=mesh)
            owned.extend([onehot, dev_prompt_emb, dev_ref_emb, dev_zero, dev_lat, dev_tfed, dev_tgt, dev_dt])

            def step_fn():
                noise = model.forward_hoisted(dev_lat, dev_ref_emb, dev_prompt_emb, dev_tfed, dev_tgt, dev_zero, ropes, onehot, plan)
                upd = ttnn.typecast(ttnn.add(ttnn.typecast(dev_lat, ttnn.float32), ttnn.multiply(noise, dev_dt)), ttnn.bfloat16)
                ttnn.copy(upd, dev_lat)
                ttnn.deallocate(noise)
                ttnn.deallocate(upd)
                return dev_lat

            # Warm up ALL tiers before capturing ANY trace so zero JIT allocations occur while a trace is active
            for tkey in slot_tiers:
                w_key = (h_tok, w_tok, n_ref, L, tkey)
                if w_key not in warmed_shapes:
                    install_fast_transformer(model, arch, TIER_SPECS[tkey], kbank=kbank)
                    _ = step_fn()
                    ttnn.synchronize_device(mesh)
                    warmed_shapes.add(w_key)

            for tkey in slot_tiers:
                install_fast_transformer(model, arch, TIER_SPECS[tkey], kbank=kbank)
                tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                try:
                    step_fn()
                finally:
                    ttnn.end_trace_capture(mesh, tid, cq_id=0)
                ttnn.synchronize_device(mesh)
                tids[tkey] = tid

            return dict(
                tids=tids,
                dev_prompt_emb=dev_prompt_emb,
                dev_ref_emb=dev_ref_emb,
                dev_lat=dev_lat,
                dev_tfed=dev_tfed,
                dev_tgt=dev_tgt,
                dev_dt=dev_dt,
                owned_tensors=owned,
            )
        except Exception:
            for tid in tids.values():
                try:
                    ttnn.release_trace(mesh, tid)
                except Exception:
                    pass
            for t_ in owned:
                if t_ is not None and t_.is_allocated():
                    ttnn.deallocate(t_)
            ttnn.synchronize_device(mesh)
            raise

    owns_slot_temp = trace_cache is None
    try:
        if trace_cache is not None:
            slot, trace_hit = trace_cache.get_or_build(slot_key, _build_slot)
            h_tfed, h_tgt, h_dt = trace_cache.get_host_schedule(sig)
        else:
            slot = _build_slot()
            trace_hit = False
            import h3_cardpics_r1 as r1
            h_tfed = [dit_tensor.from_torch(torch.tensor([[r1.fed_timestep(sig[k])]], dtype=torch.float32), dtype=ttnn.float32, on_host=True) for k in range(n_steps)]
            h_tgt = [dit_tensor.from_torch(torch.tensor([[r1.fed_timestep(sig[k + 1])]], dtype=torch.float32), dtype=ttnn.float32, on_host=True) for k in range(n_steps)]
            h_dt = [dit_tensor.from_torch(torch.tensor([[sig[k + 1] - sig[k]]], dtype=torch.float32), dtype=ttnn.float32, on_host=True) for k in range(n_steps)]

        if trace_hit:
            ttnn.copy(new_prompt_emb, slot["dev_prompt_emb"])
            if new_ref_emb is not None:
                ttnn.copy(new_ref_emb, slot["dev_ref_emb"])
    finally:
        if new_prompt_emb is not None and new_prompt_emb.is_allocated():
            ttnn.deallocate(new_prompt_emb)
        if new_ref_emb is not None and new_ref_emb.is_allocated():
            ttnn.deallocate(new_ref_emb)

    h_init = dit_tensor.from_torch(prep["latents"], on_host=True)
    ttnn.copy_host_to_device_tensor(h_init, slot["dev_lat"])
    ttnn.synchronize_device(mesh)
    setup_s = time.perf_counter() - t_setup0

    z_dev = out_nhwc = u8_dev = None
    try:
        t_den0 = time.perf_counter()
        tids = slot["tids"]
        dev_tfed, dev_tgt, dev_dt = slot["dev_tfed"], slot["dev_tgt"], slot["dev_dt"]
        for k in range(n_steps):
            ttnn.copy_host_to_device_tensor(h_tfed[k], dev_tfed)
            ttnn.copy_host_to_device_tensor(h_tgt[k], dev_tgt)
            ttnn.copy_host_to_device_tensor(h_dt[k], dev_dt)
            ttnn.execute_trace(mesh, tids[step_tier_map[k]], cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        den_s = time.perf_counter() - t_den0

        # 100% On-device BN denorm + unpatchify (2.72 ms!) -> 518ms/56dB Eager Conv3d VAE -> on-device uint8 D2H!
        t_vae0 = time.perf_counter()
        z_dev = vae.preprocess_and_unpatchify(slot["dev_lat"], height=h_img // LATENT_DOWNSAMPLE, width=w_img // LATENT_DOWNSAMPLE)
        try:
            out_nhwc = vae.forward(z_dev, traced=False)
        except RuntimeError as exc:
            if "Out of Memory" not in str(exc) or trace_cache is None:
                raise
            # High-res (e.g. 3K) VAE decode hit fragmented banks while transformer trace slot was pinned:
            # release cached trace slot to reclaim contiguous DRAM and retry VAE decode once.
            trace_cache.clear()
            gc.collect()
            out_nhwc = vae.forward(z_dev, traced=False)
        ttnn.deallocate(z_dev)
        z_dev = None
        u8_dev = ondev_postprocess_uint8(out_nhwc)
        ttnn.deallocate(out_nhwc)
        out_nhwc = None
        u8_np = ttnn.to_torch(u8_dev).squeeze(0).numpy()[:h_img, :w_img, :RGB_CHANNELS]
        ttnn.deallocate(u8_dev)
        u8_dev = None
        ttnn.synchronize_device(mesh)
        vae_s = time.perf_counter() - t_vae0
    finally:
        for t_ in (z_dev, out_nhwc, u8_dev):
            if t_ is not None and t_.is_allocated():
                ttnn.deallocate(t_)
        if owns_slot_temp:
            for tid in slot["tids"].values():
                ttnn.release_trace(mesh, tid)
            for t_ in slot["owned_tensors"]:
                if t_ is not None and t_.is_allocated():
                    ttnn.deallocate(t_)
            ttnn.synchronize_device(mesh)

    pil_img = Image.fromarray(np.ascontiguousarray(u8_np, dtype=np.uint8), mode="RGB")
    metrics = dict(
        n_steps=n_steps,
        n_evals=n_steps,
        denoise_s=round(den_s, 3),
        s_per_eval=round(den_s / max(1, n_steps), 4),
        vae_s=round(vae_s, 3),
        setup_s=round(setup_s, 3),
        trace_hit=trace_hit,
        total_hot_s=round(den_s + vae_s, 3),
        n_ref=n_ref,
        L=L,
    )
    return metrics, pil_img


def build_fast_vae_decoder(mesh, vae_state_dict: dict, conv3d_blockings: dict | None = None) -> Flux2VaeDecoder:
    """Build the 518ms / 56.0 dB 2K Flux2VaeDecoder (Conv3d + swept 11x10 blockings + pristine Welford GroupNorm)."""
    import h3_cardpics_r1 as r1
    grid = mesh.compute_with_storage_grid_size()
    blks = conv3d_blockings or VAE_CONV3D_BLOCKINGS
    pc = Flux2VaeParallelConfig(
        tp_parallel=None,
        h_parallel=ParallelFactor(factor=1, mesh_axis=0),
        w_parallel=ParallelFactor(factor=1, mesh_axis=1),
    )
    vae = Flux2VaeDecoder(device=mesh, parallel_config=pc, ccl_manager=None, use_conv3d=True)

    def set_c3d(mod, key):
        ci, co, hb, wb = blks[key]
        mod.inner.conv_config = ttnn.Conv3dConfig(
            weights_dtype=ttnn.bfloat16,
            T_out_block=1,
            H_out_block=hb,
            W_out_block=wb,
            C_out_block=co,
            C_in_block=ci,
            compute_with_storage_grid_size=(grid.x, grid.y),
        )

    for rb in vae.mid_block.resnets:
        set_c3d(rb.conv1, "up0_512_512")
        set_c3d(rb.conv2, "up0_512_512")
    for rb in vae.up_blocks[0].resnets:
        set_c3d(rb.conv1, "up0_512_512")
        set_c3d(rb.conv2, "up0_512_512")
    set_c3d(vae.up_blocks[0].upsampler.conv, "up1_512_512")
    for rb in vae.up_blocks[1].resnets:
        set_c3d(rb.conv1, "up1_512_512")
        set_c3d(rb.conv2, "up1_512_512")
    set_c3d(vae.up_blocks[1].upsampler.conv, "up1up_512_512")
    set_c3d(vae.up_blocks[2].resnets[0].conv1, "up2_512_256")
    set_c3d(vae.up_blocks[2].resnets[0].conv2, "up2_256_256")
    for rb in vae.up_blocks[2].resnets[1:]:
        set_c3d(rb.conv1, "up2_256_256")
        set_c3d(rb.conv2, "up2_256_256")
    set_c3d(vae.up_blocks[2].upsampler.conv, "up2up_256_256")
    set_c3d(vae.up_blocks[VAE_UP3_IDX].resnets[0].conv1, "up3_256_128")
    set_c3d(vae.up_blocks[VAE_UP3_IDX].resnets[0].conv2, "up3_128_128")
    for rb in vae.up_blocks[VAE_UP3_IDX].resnets[1:]:
        set_c3d(rb.conv1, "up3_128_128")
        set_c3d(rb.conv2, "up3_128_128")
    set_c3d(vae.conv_out, "conv_out")

    vae.load_torch_state_dict(dict(vae_state_dict), strict=True)

    kc_conv = ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    kc_conv_out = ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    for m in r1.iter_modules(vae):
        for attr in ("compute_kernel_config", "_compute_kernel_config", "compute_config"):
            if hasattr(m, attr):
                setattr(m, attr, kc_conv)
    vae.conv_out.inner.compute_kernel_config = kc_conv_out

    patch_gn_welford_pristine(vae, mesh.arch())
    return vae


def _safe_tile_reshape(x: ttnn.Tensor, target_shape: list[int], width_dim: int) -> tuple[ttnn.Tensor, bool]:
    """Reshape tiled 4D tensor without triggering ttnn 0.81.1 tiled_reshape DRAM leak when width % 32 != 0.

    Returns (reshaped_tile_tensor, allocated_new) so callers can explicitly deallocate when allocated_new is True.
    """
    if width_dim % TILE_SIZE == 0:
        return x.reshape(target_shape), False
    x_rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT) if x.layout != ttnn.ROW_MAJOR_LAYOUT else x
    x_view = x_rm.reshape(target_shape)
    x_tile = ttnn.to_layout(x_view, ttnn.TILE_LAYOUT)
    if x_rm is not x and x_rm.is_allocated():
        ttnn.deallocate(x_rm)
    return x_tile, True


def patch_gn_welford_pristine(vae_mod, arch):
    """Patch GroupNorm (Welford HiFi4/FP32 + in-place SiLU) and VaeAttention with leak-free non-32-W reshape."""
    import h3_cardpics_r1 as r1
    kc_gn = ttnn.init_device_compute_kernel_config(
        arch,
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
    )
    for m in r1.iter_modules(vae_mod):
        if hasattr(m, "core_grid") and hasattr(m, "num_virtual_cols") and hasattr(m, "forward"):
            def make_welf_fwd(mod):
                def welf_fwd(x, num_out_blocks=-1, compute_kernel_config=None):
                    del compute_kernel_config
                    b, h, w, c = (int(d) for d in x.shape)
                    ht = (h * w + TILE_SIZE - 1) // TILE_SIZE
                    nvc = max(1, int(mod.num_virtual_cols))
                    chosen = ttnn.CoreGrid(x=1, y=1)
                    best_cores = 0
                    for gx in GN_GRID_X_CANDIDATES:
                        if gx < nvc or gx % nvc != 0:
                            continue
                        vr_base = gx // nvc
                        for gy in range(GN_MAX_GRID_Y, 0, -1):
                            vr = vr_base * gy
                            if vr <= ht and ht % vr == 0 and gx * gy > best_cores:
                                best_cores = gx * gy
                                chosen = ttnn.CoreGrid(x=gx, y=gy)
                    x4, x4_owned = _safe_tile_reshape(x, [b, 1, w * h, c], width_dim=w)
                    y_raw = ttnn.group_norm(
                        x4,
                        weight=mod.weight.data,
                        bias=mod.bias.data,
                        input_mask=mod.mask.data,
                        num_groups=mod.num_padded_groups,
                        epsilon=mod.eps,
                        core_grid=chosen,
                        inplace=False,
                        num_out_blocks=num_out_blocks,
                        output_layout=ttnn.TILE_LAYOUT,
                        use_welford=True,
                        compute_kernel_config=kc_gn,
                    )
                    if x4_owned and x4.is_allocated():
                        ttnn.deallocate(x4)
                    if mod.activation_fn == "silu":
                        ttnn.silu(y_raw, output_tensor=y_raw)
                    y, y_owned = _safe_tile_reshape(y_raw, [b, h, w, c], width_dim=w)
                    if y_owned and y_raw.is_allocated():
                        ttnn.deallocate(y_raw)
                    return y
                return welf_fwd
            m.forward = make_welf_fwd(m)
        elif hasattr(m, "to_qkv") and hasattr(m, "to_out") and hasattr(m, "_sdpa_program_config") and getattr(m, "_ccl_manager", None) is None:
            # Patch single-card VaeAttention so non-32-aligned W (e.g. ref images at H/8 x W/8) avoids tiled_reshape leak
            def make_attn_fwd(mod):
                def attn_fwd(x):
                    identity = x
                    xn = mod.norm.forward(x)
                    q, k, v = mod.to_qkv.forward(xn, compute_kernel_config=mod._mm_compute_kernel_config)
                    ttnn.deallocate(xn)
                    n, h, w, c = (int(d) for d in q.shape)
                    q4, q_own = _safe_tile_reshape(q, [n, 1, h * w, c], width_dim=w)
                    k4, k_own = _safe_tile_reshape(k, [n, 1, h * w, c], width_dim=w)
                    v4, v_own = _safe_tile_reshape(v, [n, 1, h * w, c], width_dim=w)
                    if q_own:
                        ttnn.deallocate(q)
                    if k_own:
                        ttnn.deallocate(k)
                    if v_own:
                        ttnn.deallocate(v)
                    sdpa_out = ttnn.transformer.scaled_dot_product_attention(
                        q4,
                        k4,
                        v4,
                        is_causal=False,
                        program_config=mod._sdpa_program_config,
                        compute_kernel_config=mod._sdpa_compute_kernel_config,
                    )
                    ttnn.deallocate(q4)
                    ttnn.deallocate(k4)
                    ttnn.deallocate(v4)
                    proj = mod.to_out.forward(sdpa_out, compute_kernel_config=mod._mm_compute_kernel_config)
                    ttnn.deallocate(sdpa_out)
                    proj4, p_own = _safe_tile_reshape(proj, [n, h, w, c], width_dim=w)
                    if p_own:
                        ttnn.deallocate(proj)
                    res = ttnn.add(proj4, identity)
                    ttnn.deallocate(proj4)
                    return res
                return attn_fwd
            m.forward = make_attn_fwd(m)


def ondev_postprocess_uint8(out_nhwc: ttnn.Tensor) -> ttnn.Tensor:
    """Exact on-device mirror of f3h.postprocess (96.5 dB match, zero CPU float math, leak-free)."""
    x = ttnn.multiply(out_nhwc, DENORM_HALF)
    x = ttnn.add(x, DENORM_HALF, output_tensor=x)
    x_clamped = ttnn.clamp(x, min=CLAMP_MIN, max=CLAMP_MAX)
    ttnn.deallocate(x)
    x_f32 = ttnn.typecast(x_clamped, ttnn.float32)
    ttnn.deallocate(x_clamped)
    x_f32 = ttnn.multiply(x_f32, UINT8_SCALE, output_tensor=x_f32)
    x_rounded = ttnn.round(x_f32)
    ttnn.deallocate(x_f32)
    u8 = ttnn.typecast(x_rounded, ttnn.uint8)
    ttnn.deallocate(x_rounded)
    return u8


def _vit_fit_dims(w: int, h: int, max_area: int = PUP_MAX_REF_AREA) -> tuple[int, int]:
    area = max(1, w * h)
    scale = math.sqrt(min(area, max_area) / float(area))
    rw = max(PUP_MIN_SIDE, int(round(w * scale / VIT_FACTOR)) * VIT_FACTOR)
    rh = max(PUP_MIN_SIDE, int(round(h * scale / VIT_FACTOR)) * VIT_FACTOR)
    return rw, rh


def _encode_vit_image(im: Image.Image, pvit, max_area: int = PUP_MAX_REF_AREA) -> tuple[np.ndarray, int, int]:
    im = im.convert("RGB")
    rw, rh = _vit_fit_dims(im.size[0], im.size[1], max_area=max_area)
    im_r = im.resize((rw, rh), Image.Resampling.BICUBIC)
    arr = (np.asarray(im_r, dtype=np.float32) / PUP_RGB_SCALE - VIT_NORM_MEAN) / VIT_NORM_STD
    chw = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(1).repeat(1, PUP_TEMPORAL_FRAMES, 1, 1)
    gh, gw = rh // VIT_PATCH_SIZE, rw // VIT_PATCH_SIZE
    mh, mw = gh // VIT_MERGE_SIZE, gw // VIT_MERGE_SIZE
    patches = (
        chw.reshape(RGB_CHANNELS, PUP_TEMPORAL_FRAMES, mh, VIT_MERGE_SIZE, VIT_PATCH_SIZE, mw, VIT_MERGE_SIZE, VIT_PATCH_SIZE)
        .permute(*VIT_PATCH_PERMUTE)
        .reshape(gh * gw, -1)
    )
    toks = patches @ pvit.patch_w.T + pvit.patch_b
    pe_grid = pvit.pos_embed.reshape(1, VIT_BASE_GRID, VIT_BASE_GRID, pvit.D).permute(*NHWC_TO_NCHW)
    pe_interp = torch.nn.functional.interpolate(pe_grid, size=(gh, gw), mode="bilinear", align_corners=False)
    pe_ord = (
        pe_interp.squeeze(0)
        .reshape(pvit.D, mh, VIT_MERGE_SIZE, mw, VIT_MERGE_SIZE)
        .permute(*VIT_POS_PERMUTE)
        .reshape(gh * gw, pvit.D)
    )
    x_in = (toks + pe_ord).unsqueeze(0).unsqueeze(0).to(torch.bfloat16)
    out_dev = pvit.forward_patches(x_in)
    ttnn.synchronize_device(pvit.dev)
    vis_np = ttnn.to_torch(out_dev).reshape(mh * mw, -1).float().numpy()
    ttnn.deallocate(out_dev)
    return vis_np, mh, mw


def build_pup_prefill_inputs(prompt: str, ref_images: list, pup_tok, sys_prompts: dict,
                             embed_row_fn, pvit, ref_area: int = PUP_MAX_REF_AREA):
    has_refs = bool(ref_images)
    sys_txt = sys_prompts["i2i" if has_refs else "t2i"].strip()
    vis_embeds = []
    vis_grids = []
    user_parts = []
    for im in (ref_images or []):
        v_emb, mh, mw = _encode_vit_image(im, pvit, max_area=ref_area)
        vis_embeds.append(v_emb)
        vis_grids.append((mh, mw))
        user_parts.append(f"<|vision_start|>{VIT_IMG_PAD_TOKEN * (mh * mw)}<|vision_end|>")
    user_parts.append(prompt.strip())
    user_txt = "".join(user_parts)
    full_text = (
        f"<|im_start|>system\n{sys_txt}<|im_end|>\n"
        f"<|im_start|>user\n{user_txt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    ids = pup_tok.encode(full_text, add_special_tokens=False).ids
    n_tok = len(ids)
    x_all = np.stack([embed_row_fn(int(t)) for t in ids], axis=0).astype(np.float32)
    pos3 = np.zeros((MROPE_AXES, n_tok), dtype=np.int64)
    img_idx = 0
    pos_cursor = 0
    i = 0
    while i < n_tok:
        if ids[i] == VIT_IMG_PAD_ID and img_idx < len(vis_embeds):
            mh, mw = vis_grids[img_idx]
            n_vis = mh * mw
            x_all[i:i + n_vis] = vis_embeds[img_idx]
            for r in range(mh):
                for c in range(mw):
                    idx = i + r * mw + c
                    pos3[0, idx] = pos_cursor
                    pos3[1, idx] = pos_cursor + r
                    pos3[2, idx] = pos_cursor + c
            pos_cursor += max(mh, mw)
            i += n_vis
            img_idx += 1
        else:
            pos3[0, i] = pos_cursor
            pos3[1, i] = pos_cursor
            pos3[2, i] = pos_cursor
            pos_cursor += 1
            i += 1
    first = dict(
        x=x_all[-1].copy(),
        pos=tuple(int(pos3[a, -1]) for a in range(MROPE_AXES)),
        next_pos=int(np.max(pos3)) + 1,
        row0=n_tok - 1,
    )
    return x_all[:-1].copy(), pos3[:, :-1].copy(), first, n_tok
