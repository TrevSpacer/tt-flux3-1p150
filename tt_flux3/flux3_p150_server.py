#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""flux3_p150_server.py -- Unified Single-P150 Full-Resident FLUX 3 Image Klein Engine & HTTP Server (Ultra-v2).

Loads ALL 6 FLUX 3 models simultaneously onto ONE Blackhole P150 card (~19.4 GiB / 31.78 GiB, ~12 GiB free):
  1. FLUX 3 5.6B Transformer (BFP8 weights, 3 custom Full-FP32 Blackhole C++ generic_op kernels, persistent LRU trace cache, zero host roundtrips)
  2. FLUX 3 VAE Decoder (on-device 2.7ms unpatchify + Conv3d 11x10 + Welford HiFi4/FP32 GroupNorm + HiFi4 conv_out + uint8 D2H -> 518 ms at 2K, 56.0 dB!)
  3. FLUX 3 Reference VAE Encoder (BF16 + Welford HiFi4/FP32 GroupNorm -> ~129 ms, 0.9990 PCC, content-hash LRU cache)
  4. Qwen3-VL-4B Text Encoder (32 layers only, BFP8 + BF16 layers 4..7 down_proj + fp32 rms_norm acc -> ~64 ms, stays on device!)
  5. Qwen3.5 27-layer PUP Vision Encoder (BFP8 -> ~89 ms)
  6. Qwen3.5 9B Prompt Upsampler LM (BFP8 + 2 GB on-card embed table, FP32 GDN/KV, auto_upsample T2I & 1..10 I2I)

Zero CPU model processes at runtime.
"""
import argparse
import base64
import gc
import hashlib
import io
import json
import os
import signal
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file
from tokenizers import Tokenizer

try:
    from tt_flux3 import config as f3cfg
except ImportError:
    import config as f3cfg
f3cfg.bootstrap_sys_path()

import ttnn
import cardpics_host as chost
import cardpics_f3host as f3h
import cardpics_f3shape as sh
import h3_cardpics_r1 as r1
from models.tt_dit.parallel.config import Flux2VaeParallelConfig, ParallelFactor
from models.tt_dit.utils import tensor as dit_tensor

import tt_flux3_textenc as te_mod
import tt_flux3_vae_enc as venc_mod
import bench_card0_vae_and_vit as vit_mod
import bench_card0_sub10s as s10
import flux3_bh_kernels as bhk
import flux3_p150_fast as f3fast
import pup_decode_ref as pup_ref
import pup_free as pup_free
import pup_real_ref as pup_rr
import pup_card_real as pup_real
import hw2_cores as hc
import hw2_prefill as hw_prefill
import hw2_pipe as hw_pipe

MODEL_DIR = f3cfg.DEFAULT_MODEL_DIR
PUP_DIR = f3cfg.DEFAULT_PUP_DIR
PUP_CACHE = f3cfg.DEFAULT_PUP_CACHE

L1_SMALL_BYTES = 131072
TRACE_REGION_BYTES = 110_000_000

FLUX3_SHIFT = 6.93
FLUX3_IMAGE_ROPE_SCALE = 0.5
ALIGN_PX = 16
LATENT_DOWNSAMPLE = 8
LATENT_PACKED_CHANNELS = 128
ROPE_DIMS = 4
ROPE_H_AXIS = 1
ROPE_W_AXIS = 2
ROPE_L_AXIS = 3
PROMPT_EMBED_DIM = 20480
BN_EPS = 1e-4
REF_CACHE_MAX = 32
REF_RGB_HALF = 127.5
REF_DEFAULT_AREA = 262144
DEFAULT_WIDTH = 2048
DEFAULT_HEIGHT = 1120
DEFAULT_SEED = 2601
DEFAULT_PORT = 8199
PUP_PREFILL_CHUNK = 128
PUP_DEFAULT_MAX_NEW = 512
PUP_TCAP_MAX = 3168
WARMUP_LAT_H = 140
WARMUP_LAT_W = 256
WARMUP_LAT_C = 32
WARMUP_LAT_SCALE = 0.5
HTTP_OK = 200
HTTP_BAD_REQUEST = 400
HTTP_NOT_FOUND = 404
HTTP_INTERNAL_ERROR = 500
MIN_DIM_PX = 256
MAX_DIM_PX = 3072
MAX_REFS = 10
PUP_MIN_NEW = 16
PUP_MAX_NEW = 1024
MAX_BODY_BYTES = 128 * 1024 * 1024
ROUND_S_DIGITS = 3
ROUND_ENC_DIGITS = 4
WARMUP_PROMPT = "Warmup studio product photograph on neutral gray backdrop."


def flux3_sigmas(n_steps: int, n_img: int = 0):
    """Exact Flux3 FlowMatchEulerDiscreteScheduler(shift=6.93) sigma schedule."""
    del n_img
    t = np.linspace(1.0, 1.0 / n_steps, n_steps, dtype=np.float64)
    sig = (FLUX3_SHIFT * t) / (1.0 + (FLUX3_SHIFT - 1.0) * t)
    return [float(np.float32(x)) for x in sig] + [0.0]


PROFILES = {
    # DEFAULT Ultra-v2 (CPP_S3_u4_f6_u6): 16/16 real steps, per-step mixed precision + 4 Full-FP32 Blackhole C++ kernels
    # ~9.2-9.4 s hot 2K, 99.7%/99.6% Edge/Lap, 37.94 dB / 0.9886 Stars, 4x BF16 twin!
    "ultra":       dict(n_steps=16, kernel_mode="ultra_v2",    desc="Default 16-step BF16 pixel-twin (~9.2-9.4 s 2K)"),
    # Single-trace exact T1 + 4 Full-FP32 Blackhole C++ kernels (~10.0-10.2 s hot 2K, 38.25 dB Stars, 48.35 dB k0)
    "ultra_exact": dict(n_steps=16, kernel_mode="ultra_exact", desc="Single-trace 16-step max fidelity (~10.1 s 2K)"),
    # Single-trace HiFi2-SDPA everywhere + 4 C++ kernels (~9.7 s hot 2K)
    "balanced":    dict(n_steps=16, kernel_mode="balanced",    desc="Single-trace 16-step HiFi2-SDPA (~9.7 s 2K)"),
    # Max-speed 16/16 + 4 C++ kernels (~8.2-8.4 s hot 2K, crisp 1:1 faces)
    "fast16":      dict(n_steps=16, kernel_mode="fast",        desc="Max-speed full 16-step (~8.2-8.4 s 2K)"),
    # 12/12 real steps on ultra_exact + 4 C++ kernels (~7.5 s hot 2K, single trace slot)
    "quality":     dict(n_steps=12, kernel_mode="ultra_exact", desc="Fast editorial 12-step (~7.5 s 2K)"),
    # 10/10 real steps on fast + 4 C++ kernels (~5.2-5.4 s hot 2K, single trace slot)
    "direct10":    dict(n_steps=10, kernel_mode="fast",        desc="Ultra-fast interactive 10-step (~5.2-5.4 s 2K)"),
}


def make_img_ids(h_tok: int, w_tok: int, l_coord: float = 0.0):
    ids = torch.zeros(h_tok, w_tok, ROPE_DIMS, dtype=torch.float32)
    ids[:, :, ROPE_H_AXIS] = torch.arange(h_tok, dtype=torch.float32)[:, None] * FLUX3_IMAGE_ROPE_SCALE
    ids[:, :, ROPE_W_AXIS] = torch.arange(w_tok, dtype=torch.float32)[None, :] * FLUX3_IMAGE_ROPE_SCALE
    if l_coord != 0.0:
        ids[:, :, ROPE_L_AXIS] = float(l_coord)
    return ids.reshape(-1, ROPE_DIMS)


def make_txt_ids(L: int):
    ids = torch.zeros(L, ROPE_DIMS, dtype=torch.float32)
    ids[:, ROPE_L_AXIS] = torch.arange(L, dtype=torch.float32)
    return ids


def make_ref_ids(ref_grids):
    parts = [make_img_ids(rh, rw, l_coord=-(1 + idx)) for idx, (rh, rw) in enumerate(ref_grids)]
    return torch.cat(parts, dim=0)


def make_init_latents(h_tok: int, w_tok: int, seed: int):
    g = torch.Generator("cpu").manual_seed(int(seed))
    lat = torch.randn((1, LATENT_PACKED_CHANNELS, h_tok, w_tok), generator=g, dtype=torch.float32).to(torch.bfloat16)
    return lat.flatten(2).transpose(1, 2).contiguous()


class Flux3Max1P150Engine:
    """All 6 FLUX 3 models simultaneously resident on ONE Blackhole P150 card."""

    def __init__(
        self,
        load_pup: bool = True,
        log=print,
        model_dir: str = MODEL_DIR,
        pup_dir: str = PUP_DIR,
        pup_cache: str = PUP_CACHE,
    ):
        self.log = log
        self.load_pup = load_pup
        self.model_dir = model_dir
        self.pup_dir = pup_dir
        self.pup_cache = pup_cache
        self.lock = threading.Lock()
        self.eng = None
        self.kbank = None
        self.trace_cache = None
        self.fast_vae = None
        self.venc = None
        self.tenc = None
        self.pvit = None
        self.pup_o = None
        self.pup_c = None
        self.pup_small = None
        self.pup_matrix = None
        self.pup_table = None
        self.pup_embed_row = None
        self.pup_tok = None
        self.pup_sys_prompts = None
        self.bn_mean = None
        self.bn_std = None
        self.ref_cache = {}
        self.warmed_shapes = set()
        self.started_at = time.monotonic()
        self.busy = False
        self.requests_ok = 0
        self.requests_err = 0
        self.last_dram = {}

    def open(self):
        t0 = time.perf_counter()
        chost.L1_SMALL = L1_SMALL_BYTES
        self.eng = f3h.F3Engine(
            self.model_dir,
            trace_region=TRACE_REGION_BYTES,
            precision="sdpa_hifi2acc",
            attn="xa",
            log=self.log,
        )
        self.eng.open()
        mesh = self.eng.mesh
        arch = mesh.arch()

        # 1. Custom Blackhole C++ kernel bank + Persistent LRU trace cache + BFP8 Transformer
        self.kbank = bhk.BlackholeKernelBank(mesh, dim=f3fast.FLUX3_HIDDEN_DIM)
        self.trace_cache = f3fast.PersistentTraceCache(mesh)
        s10.quantize_transformer_bfp8(self.eng.model, act_bfp8=False)
        f3fast.install_fast_transformer(self.eng.model, arch, f3fast.TIER_SPECS["ultra_exact"], kbank=self.kbank)

        # 2. 518ms / 56.0 dB Conv3d + Welford HiFi4/FP32 VAE Decoder
        vae_sd = load_file(os.path.join(self.model_dir, "vae", "diffusion_pytorch_model.safetensors"))
        self.bn_mean = vae_sd["bn.running_mean"].view(1, -1, 1, 1).to(torch.bfloat16)
        self.bn_std = torch.sqrt(vae_sd["bn.running_var"].view(1, -1, 1, 1) + BN_EPS).to(torch.bfloat16)
        self.eng.vae = None
        gc.collect()
        self.fast_vae = f3fast.build_fast_vae_decoder(mesh, vae_sd)
        z_w = dit_tensor.from_torch(
            torch.randn(1, WARMUP_LAT_H, WARMUP_LAT_W, WARMUP_LAT_C, dtype=torch.bfloat16) * WARMUP_LAT_SCALE,
            device=mesh,
            dtype=ttnn.bfloat16,
        )
        o_w = self.fast_vae.forward(z_w, traced=False)
        u_w = f3fast.ondev_postprocess_uint8(o_w)
        ttnn.synchronize_device(mesh)
        ttnn.deallocate(z_w)
        ttnn.deallocate(o_w)
        ttnn.deallocate(u_w)

        # 3. Reference VAE Encoder with pristine Welford GroupNorm (~129 ms, 0.9990 PCC)
        pc = Flux2VaeParallelConfig(
            tp_parallel=None,
            h_parallel=ParallelFactor(factor=1, mesh_axis=0),
            w_parallel=ParallelFactor(factor=1, mesh_axis=1),
        )
        self.venc = venc_mod.Flux2VaeEncoder(device=mesh, parallel_config=pc)
        self.venc.load_torch_state_dict(vae_sd, strict=True)
        f3fast.patch_gn_welford_pristine(self.venc, arch)
        del vae_sd

        # 4. Qwen3-VL-4B Text Encoder (32L BFP8 + BF16 layers 4..7 down_proj)
        self.tenc = te_mod.OnCardQwen3TextEncoder(
            mesh,
            te_dir=os.path.join(self.model_dir, "text_encoder"),
            weight_dtype=ttnn.bfloat8_b,
            fidelity="HiFi3",
        )

        # 5 & 6. Optional On-Card Qwen3.5 27L PUP Vision Encoder + 9B PUP LM
        if self.load_pup:
            pup_ckpt = os.path.join(self.pup_dir, "model.safetensors")
            if not os.path.isfile(pup_ckpt):
                raise FileNotFoundError(
                    f"PUP checkpoint not found at {pup_ckpt}. "
                    f"Download {f3cfg.FLUX3_PUP_HF_REPO} into --pup-dir or start with --no-pup."
                )
            if not os.path.isfile(os.path.join(self.pup_cache, "MANIFEST.json")):
                self.log(f"Building one-time BFP8 PUP tensor cache in {self.pup_cache} ...")
                os.environ.setdefault("TT_VISIBLE_DEVICES", "0")
                pup_rr.cmd_convert(
                    argparse.Namespace(checkpoint=pup_ckpt, out=self.pup_cache, fmt="bfp8")
                )
            self.pvit = vit_mod.OnCardPupViT(mesh, pup_path=pup_ckpt)
            self.pup_o = hc.AdoptedPrefillOps(ttnn, torch, mesh)
            self.pup_o.set_fidelity("HiFi4")
            ck = pup_rr.Checkpoint(pup_ckpt)
            emb_table = pup_free.embed_table(ck)
            self.pup_c = pup_ref.Cfg()
            self.pup_small = ck.fp32
            self.pup_embed_row = lambda tok_id, tbl=emb_table: pup_rr.bf16_bytes_to_f32(tbl[tok_id])
            self.pup_matrix = hc.force_load(self.pup_o, self.pup_c, self.pup_small, self.pup_cache)
            self.pup_table = hw_pipe.upload_table(self.pup_o, emb_table)
            self.pup_tok = Tokenizer.from_file(os.path.join(self.pup_dir, "tokenizer.json"))
            with open(os.path.join(self.pup_dir, "system_prompts.json"), "r", encoding="utf-8") as f:
                self.pup_sys_prompts = json.load(f)

        ttnn.synchronize_device(mesh)
        d = r1.dram_view(ttnn, mesh)
        self.last_dram = d
        self.log(
            f"FLUX3_MAX1P150 ULTRA-V2 READY in {time.perf_counter() - t0:.1f}s | "
            f"DRAM alloc={d['allocated_mib']} MiB, FREE={d['free_mib']} MiB / {d['total_mib']} MiB"
        )
        return d

    def warmup_default_traces(self):
        """Pre-capture the unified 2K std trace slot (ultra_exact + fast) so ultra/ultra_exact/fast16/quality/direct10 all hit setup_s=0.001 s."""
        t0 = time.perf_counter()
        _, m = self.generate(
            WARMUP_PROMPT,
            width=DEFAULT_WIDTH,
            height=DEFAULT_HEIGHT,
            seed=DEFAULT_SEED,
            profile="ultra",
        )
        self.log(
            f"WARMUP 2K unified std slot: wall={m['wall_total_s']}s hot={m['total_hot_s']}s "
            f"L={m['L']} free={m['dram_free_mib']} MiB"
        )
        self.requests_ok = 0
        self.log(f"WARMUP COMPLETE in {time.perf_counter() - t0:.1f}s (2K ultra/ultra_exact/fast16/quality/direct10 traces hot)")

    def _upsample_prompt_unlocked(self, prompt: str, ref_images=None,
                                  max_new_tokens: int = PUP_DEFAULT_MAX_NEW,
                                  ref_area: int = REF_DEFAULT_AREA):
        """100% on-card Qwen3.5 9B PUP prompt expansion. Clears transformer trace cache first so TRACE_REGION stays clean."""
        if not self.load_pup or self.pup_matrix is None:
            raise RuntimeError("auto_upsample requested but server started with load_pup=False")
        if self.trace_cache is not None:
            self.trace_cache.clear()
        t0 = time.perf_counter()
        x_pre, pos3_pre, first, n_in = f3fast.build_pup_prefill_inputs(
            prompt=prompt,
            ref_images=ref_images or [],
            pup_tok=self.pup_tok,
            sys_prompts=self.pup_sys_prompts,
            embed_row_fn=self.pup_embed_row,
            pvit=self.pvit,
            ref_area=ref_area,
        )
        tcap = min(PUP_TCAP_MAX, pup_real.tile_cap(n_in + int(max_new_tokens)))
        if tcap <= n_in:
            raise RuntimeError(f"PUP input length {n_in} exceeds tcap limit {PUP_TCAP_MAX}")
        step = hw_prefill.PrefillStep(
            hw_prefill.prefill_ops(self.pup_o, "split"),
            self.pup_c,
            self.pup_matrix,
            self.pup_small,
            PUP_PREFILL_CHUNK,
        )
        try:
            state, _ = step.run(x_pre, pos3_pre)
        finally:
            step = None
            gc.collect()

        def getter(i, nm):
            return state.get(f"state_{i}_{nm}")

        hw_pipe.fast_ops(self.pup_o)
        try:
            out, info = hw_pipe.pipe_decode(
                self.pup_o,
                self.pup_c,
                self.pup_matrix,
                self.pup_small,
                self.pup_table,
                self.pup_embed_row,
                [first],
                [getter],
                tcap,
                int(max_new_tokens),
                hw_pipe.LAG,
                False,
                lambda _m: None,
            )
        finally:
            hw_pipe.plain_ops(self.pup_o)
            state.clear()
            gc.collect()

        if info.get("error") or out is None:
            raise RuntimeError(f"PUP decode failed: {info.get('error')}")
        tok_ids = [int(x) for x in out["tokens"][0] if int(x) not in pup_free.EOS]
        caption = self.pup_tok.decode(tok_ids, skip_special_tokens=True).strip()
        pup_s = round(time.perf_counter() - t0, ROUND_S_DIGITS)
        return caption, dict(pup_s=pup_s, pup_in_tokens=n_in, pup_out_tokens=len(tok_ids), pup_stopped=str(out["stopped"][0]))

    def upsample_prompt(self, prompt: str, ref_images=None, max_new_tokens: int = PUP_DEFAULT_MAX_NEW,
                        ref_area: int = REF_DEFAULT_AREA):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if not (PUP_MIN_NEW <= int(max_new_tokens) <= PUP_MAX_NEW):
            raise ValueError(f"max_new_tokens must be in [{PUP_MIN_NEW}, {PUP_MAX_NEW}]")
        if ref_images and len(ref_images) > MAX_REFS:
            raise ValueError(f"too many ref images ({len(ref_images)}), max is {MAX_REFS}")
        with self.lock:
            self.busy = True
            try:
                caption, meta = self._upsample_prompt_unlocked(
                    prompt, ref_images=ref_images, max_new_tokens=max_new_tokens, ref_area=ref_area
                )
                self.last_dram = r1.dram_view(ttnn, self.eng.mesh)
                meta["dram_free_mib"] = self.last_dram["free_mib"]
                return caption, meta
            finally:
                self.busy = False

    def _encode_refs(self, ref_images, ref_area: int = REF_DEFAULT_AREA):
        if not ref_images:
            return None, None, 0.0
        t0 = time.perf_counter()
        tok_parts, grids = [], []
        for im in ref_images:
            im = im.convert("RGB")
            fw, fh = sh.fit_ref(*im.size, ref_area)
            s = max(fw / im.size[0], fh / im.size[1])
            rs = im.resize((max(fw, round(im.size[0] * s)), max(fh, round(im.size[1] * s))), Image.Resampling.LANCZOS)
            left, top = (rs.size[0] - fw) // 2, (rs.size[1] - fh) // 2
            im_fit = rs.crop((left, top, left + fw, top + fh))
            key = hashlib.md5(im_fit.tobytes()).hexdigest() + f"_{fw}x{fh}"
            cached = self.ref_cache.get(key)
            if cached is not None:
                toks_t, grid = cached
            else:
                arr = np.asarray(im_fit, dtype=np.float32) / REF_RGB_HALF - 1.0
                img_t = torch.from_numpy(arr).unsqueeze(0).to(torch.bfloat16)
                dev_toks = self.venc.encode_image_to_tokens(img_t)
                ttnn.synchronize_device(self.eng.mesh)
                rh, rw = fh // ALIGN_PX, fw // ALIGN_PX
                toks_t = ttnn.to_torch(dev_toks).reshape(1, rh * rw, LATENT_PACKED_CHANNELS).to(torch.bfloat16).clone()
                ttnn.deallocate(dev_toks)
                grid = (rh, rw)
                if len(self.ref_cache) >= REF_CACHE_MAX:
                    self.ref_cache.pop(next(iter(self.ref_cache)))
                self.ref_cache[key] = (toks_t, grid)
            tok_parts.append(toks_t)
            grids.append(grid)
        ref_toks = torch.cat(tok_parts, dim=1)
        ref_ids = make_ref_ids(grids)
        return ref_toks, ref_ids, time.perf_counter() - t0

    def generate(self, prompt: str, width: int = DEFAULT_WIDTH, height: int = DEFAULT_HEIGHT,
                 seed: int = DEFAULT_SEED, profile: str = "ultra", ref_images=None,
                 ref_area: int = REF_DEFAULT_AREA, auto_upsample: bool = False,
                 pup_max_new_tokens: int = PUP_DEFAULT_MAX_NEW):
        """100% on-card image generation -> (PIL.Image, metrics_dict)."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if width < MIN_DIM_PX or height < MIN_DIM_PX or width > MAX_DIM_PX or height > MAX_DIM_PX:
            raise ValueError(f"width/height must be in [{MIN_DIM_PX}, {MAX_DIM_PX}], got {width}x{height}")
        if width % ALIGN_PX or height % ALIGN_PX:
            raise ValueError(f"width/height must be multiples of {ALIGN_PX}, got {width}x{height}")
        if ref_images and len(ref_images) > MAX_REFS:
            raise ValueError(f"too many ref images ({len(ref_images)}), max is {MAX_REFS}")
        if auto_upsample and not (PUP_MIN_NEW <= int(pup_max_new_tokens) <= PUP_MAX_NEW):
            raise ValueError(f"pup_max_new_tokens must be in [{PUP_MIN_NEW}, {PUP_MAX_NEW}]")
        prof = PROFILES.get(profile)
        if prof is None:
            raise ValueError(f"unknown profile {profile!r}, choose from {sorted(PROFILES)}")

        with self.lock:
            self.busy = True
            try:
                t_all = time.perf_counter()
                active_prompt = prompt
                pup_meta = None
                if auto_upsample:
                    active_prompt, pup_meta = self._upsample_prompt_unlocked(
                        prompt,
                        ref_images=ref_images or [],
                        max_new_tokens=pup_max_new_tokens,
                        ref_area=ref_area,
                    )

                kmode = prof["kernel_mode"]
                h_tok, w_tok = height // ALIGN_PX, width // ALIGN_PX
                tier_family = "balanced" if kmode == "balanced" else "std"

                # Pre-check trace compatibility BEFORE device allocations so mismatched shapes/refs never
                # allocate transient buffers alongside a stale active trace (eliminates DRAM fragmentation).
                if self.trace_cache is not None and self.trace_cache._slots:
                    _, _, est_L, _ = self.tenc.tokenize(active_prompt)
                    est_n_ref = 0
                    has_uncached_ref = False
                    for im in (ref_images or []):
                        im_rgb = im.convert("RGB")
                        fw, fh = sh.fit_ref(*im_rgb.size, ref_area)
                        est_n_ref += (fh // ALIGN_PX) * (fw // ALIGN_PX)
                        s = max(fw / im_rgb.size[0], fh / im_rgb.size[1])
                        rs = im_rgb.resize(
                            (max(fw, round(im_rgb.size[0] * s)), max(fh, round(im_rgb.size[1] * s))),
                            Image.Resampling.LANCZOS,
                        )
                        left, top = (rs.size[0] - fw) // 2, (rs.size[1] - fh) // 2
                        im_fit = rs.crop((left, top, left + fw, top + fh))
                        key = hashlib.md5(im_fit.tobytes()).hexdigest() + f"_{fw}x{fh}"
                        if key not in self.ref_cache:
                            has_uncached_ref = True
                    target_slot = (h_tok, w_tok, est_n_ref, est_L, tier_family)
                    if has_uncached_ref or target_slot not in self.trace_cache._slots:
                        self.trace_cache.clear()

                # 1. On-card Reference VAE Encode first (0 B L1_SMALL Conv3d, cached by content)
                ref_toks, ref_ids, ref_s = self._encode_refs(ref_images or [], ref_area=ref_area)

                # 2. On-card Qwen3-VL-4B Text Encode (keeps pe_dev ON DEVICE — zero D2H->H2D roundtrip!)
                t_te = time.perf_counter()
                pe_dev, L, _real_len = self.tenc.encode_to_device(active_prompt)
                ttnn.synchronize_device(self.eng.mesh)
                te_s = time.perf_counter() - t_te

                # 3. Prepare latents, RoPEs, sigmas
                n_img = h_tok * w_tok
                init_lat = make_init_latents(h_tok, w_tok, seed)
                img_ids = make_img_ids(h_tok, w_tok)
                txt_ids = make_txt_ids(L)
                sig = flux3_sigmas(prof["n_steps"], n_img)
                prep = dict(
                    prompt_embeds_dev=pe_dev,
                    L=L,
                    img_ids=img_ids,
                    txt_ids=txt_ids,
                    latents=init_lat,
                    sigmas=torch.tensor(sig, dtype=torch.float32),
                    bn_mean=self.bn_mean,
                    bn_std=self.bn_std,
                )
                segs = [("img", img_ids), ("txt", txt_ids)]
                if ref_toks is not None:
                    prep["image_cond_hidden_states"] = ref_toks
                    prep["image_cond_ids"] = ref_ids
                    segs.append(("ref", ref_ids))
                for seg, ids in segs:
                    c, s = f3h.rope_f3(ids)
                    prep[f"rope_{seg}_cos"], prep[f"rope_{seg}_sin"] = c, s

                # 4. Persistent-traced denoise + 4 C++ kernels + on-device 2.7ms unpatchify + 518ms/56dB VAE
                try:
                    metrics, pil_img = f3fast.run_fast_denoise_and_decode(
                        self.eng.mesh,
                        self.eng.model,
                        self.fast_vae,
                        prep,
                        h_img=height,
                        w_img=width,
                        kernel_mode=kmode,
                        warmed_shapes=self.warmed_shapes,
                        kbank=self.kbank,
                        trace_cache=self.trace_cache,
                    )
                finally:
                    if pe_dev.is_allocated():
                        ttnn.deallocate(pe_dev)

                metrics["text_enc_s"] = round(te_s, ROUND_ENC_DIGITS)
                metrics["ref_enc_s"] = round(ref_s, ROUND_ENC_DIGITS)
                metrics["wall_total_s"] = round(time.perf_counter() - t_all, ROUND_S_DIGITS)
                metrics["hot_compute_s"] = round(te_s + ref_s + metrics["total_hot_s"], ROUND_S_DIGITS)
                metrics["width"], metrics["height"], metrics["profile"] = width, height, profile
                self.last_dram = r1.dram_view(ttnn, self.eng.mesh)
                metrics["dram_free_mib"] = self.last_dram["free_mib"]
                if pup_meta is not None:
                    metrics.update(pup_meta)
                    metrics["upsampled_prompt"] = active_prompt
                self.requests_ok += 1
                return pil_img, metrics
            except Exception:
                self.requests_err += 1
                raise
            finally:
                self.busy = False

    def close(self):
        if self.trace_cache is not None:
            self.trace_cache.clear()
            self.trace_cache = None
        if self.eng is not None:
            self.eng.close()
            self.eng = None


class _Flux3HTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _decode_refs(req: dict) -> list[Image.Image]:
    refs = []
    raw_paths = req.get("ref_paths") or []
    raw_b64 = req.get("ref_b64") or []
    if len(raw_paths) + len(raw_b64) > MAX_REFS:
        raise ValueError(f"too many ref images ({len(raw_paths) + len(raw_b64)}), max is {MAX_REFS}")
    for p in raw_paths:
        refs.append(Image.open(p).convert("RGB"))
    for b64 in raw_b64:
        try:
            raw = base64.b64decode(b64, validate=True)
            refs.append(Image.open(io.BytesIO(raw)).convert("RGB"))
        except Exception as exc:
            raise ValueError(f"invalid ref_b64 image: {exc}") from exc
    return refs


def serve_http(engine: Flux3Max1P150Engine, host: str, port: int):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict):
            body = json.dumps(payload).encode()
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _read_json_body(self) -> dict:
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError as exc:
                raise ValueError("invalid Content-Length header") from exc
            if n <= 0 or n > MAX_BODY_BYTES:
                raise ValueError(f"request body size {n} out of bounds (1..{MAX_BODY_BYTES})")
            try:
                data = json.loads(self.rfile.read(n).decode("utf-8"))
            except Exception as exc:
                raise ValueError(f"malformed JSON body: {exc}") from exc
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def do_GET(self):
            if self.path == "/health":
                cached_traces = len(engine.trace_cache._slots) if engine.trace_cache is not None else 0
                self._send_json(
                    HTTP_OK,
                    dict(
                        ok=True,
                        busy=engine.busy,
                        uptime_s=round(time.monotonic() - engine.started_at, 1),
                        requests_ok=engine.requests_ok,
                        requests_err=engine.requests_err,
                        cached_traces=cached_traces,
                        profiles=sorted(PROFILES),
                        load_pup=engine.load_pup,
                        dram=engine.last_dram,
                    ),
                )
                return
            if self.path == "/profiles":
                self._send_json(HTTP_OK, dict(ok=True, default="ultra", profiles=PROFILES))
                return
            self._send_json(HTTP_NOT_FOUND, dict(ok=False, error=f"unknown endpoint {self.path!r}"))

        def do_POST(self):
            if self.path not in ("/generate", "/upsample"):
                self._send_json(HTTP_NOT_FOUND, dict(ok=False, error=f"unknown endpoint {self.path!r}"))
                return
            try:
                req = self._read_json_body()
                if "prompt" not in req:
                    raise ValueError("missing required field 'prompt'")
                refs = _decode_refs(req)
                if self.path == "/upsample":
                    caption, meta = engine.upsample_prompt(
                        prompt=req["prompt"],
                        ref_images=refs,
                        max_new_tokens=int(req.get("max_new_tokens", req.get("pup_max_new_tokens", PUP_DEFAULT_MAX_NEW))),
                        ref_area=int(req.get("ref_area", REF_DEFAULT_AREA)),
                    )
                    self._send_json(HTTP_OK, dict(ok=True, upsampled_prompt=caption, metrics=meta))
                    return

                img, metrics = engine.generate(
                    prompt=req["prompt"],
                    width=int(req.get("width", DEFAULT_WIDTH)),
                    height=int(req.get("height", DEFAULT_HEIGHT)),
                    seed=int(req.get("seed", DEFAULT_SEED)),
                    profile=req.get("profile", "ultra"),
                    ref_images=refs,
                    ref_area=int(req.get("ref_area", REF_DEFAULT_AREA)),
                    auto_upsample=bool(req.get("auto_upsample", False)),
                    pup_max_new_tokens=int(req.get("pup_max_new_tokens", PUP_DEFAULT_MAX_NEW)),
                )
                if req.get("out_path"):
                    img.save(req["out_path"])
                resp = dict(ok=True, metrics=metrics)
                if req.get("return_png", True):
                    buf = io.BytesIO()
                    img.save(buf, format="PNG")
                    resp["png_b64"] = base64.b64encode(buf.getvalue()).decode()
                self._send_json(HTTP_OK, resp)
            except (ValueError, KeyError, TypeError, FileNotFoundError) as exc:
                self._send_json(HTTP_BAD_REQUEST, dict(ok=False, error=str(exc)))
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                self._send_json(HTTP_INTERNAL_ERROR, dict(ok=False, error=str(exc)))

    srv = _Flux3HTTPServer((host, port), Handler)

    def _handle_signal(signum, _frame):
        print(f"Received signal {signum}, shutting down FLUX 3 server cleanly...", flush=True)
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)
    print(f"HTTP server listening on http://{host}:{port} (GET /health, /profiles; POST /generate, /upsample)", flush=True)
    srv.serve_forever()
    srv.server_close()


def main():
    ap = argparse.ArgumentParser(
        description="FLUX 3 Image Klein Ultra-v2 HTTP Server for 1x Tenstorrent Blackhole P150"
    )
    ap.add_argument("--host", default=f3cfg.DEFAULT_SERVER_HOST)
    ap.add_argument("--port", type=int, default=f3cfg.DEFAULT_SERVER_PORT)
    ap.add_argument("--model-dir", default=MODEL_DIR, help="Path to black-forest-labs/flux-3-image-klein weights")
    ap.add_argument("--pup-dir", default=PUP_DIR, help="Path to black-forest-labs/flux-3-image-klein-pup weights")
    ap.add_argument("--pup-cache", default=PUP_CACHE, help="Directory for pre-quantized BFP8 PUP tensorbin cache")
    ap.add_argument("--no-pup", action="store_true", help="Disable on-card 9B PUP prompt upsampler (T2I/I2I only)")
    ap.add_argument("--warmup", action="store_true", help="Pre-capture 2K ultra trace at startup")
    ap.add_argument("--selftest-run", action="store_true", help="Load models, run 2K ultra cold+hot smoke test, save PNG, exit")
    ap.add_argument("--out", default=os.path.join(f3cfg.DEFAULT_OUT_DIR, "selftest_2k_ultra_v2.png"), help="Output PNG path for --selftest-run")
    a = ap.parse_args()
    eng = Flux3Max1P150Engine(
        load_pup=not a.no_pup,
        model_dir=a.model_dir,
        pup_dir=a.pup_dir,
        pup_cache=a.pup_cache,
    )
    try:
        eng.open()
        if a.warmup:
            eng.warmup_default_traces()
        if a.selftest_run:
            cap = (
                "Cinematic architectural photograph of a sunlit brutalist concrete library atrium "
                "with warm oak bookshelves, brass reading lamps, and soft afternoon sunbeams."
            )
            im1, m1 = eng.generate(cap, width=DEFAULT_WIDTH, height=DEFAULT_HEIGHT, seed=DEFAULT_SEED, profile="ultra")
            im2, m2 = eng.generate(cap, width=DEFAULT_WIDTH, height=DEFAULT_HEIGHT, seed=DEFAULT_SEED + 1, profile="ultra")
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            im1.save(a.out)
            print("SERVER_SMOKE_COLD:", json.dumps(m1), flush=True)
            print("SERVER_SMOKE_HOT:", json.dumps(m2), flush=True)
            return
        serve_http(eng, a.host, a.port)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
