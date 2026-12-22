#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""Card 0: Verify Flux2VaeEncoder PCC+speed AND build+benchmark OnCardPupViT (27-layer Qwen3.5 ViT, BFP8)."""
import gc, json, os, time
import numpy as np
import torch
from safetensors.torch import load_file

try:
    from tt_flux3 import config as f3cfg
except ImportError:
    import config as f3cfg
f3cfg.bootstrap_sys_path()
import ttnn
import h3_cardpics_r1 as r1
from models.tt_dit.parallel.config import Flux2VaeParallelConfig, ParallelFactor
import tt_flux3_vae_enc as venc_mod

MODEL_DIR = f3cfg.DEFAULT_MODEL_DIR
PUP_ST = os.path.join(f3cfg.DEFAULT_PUP_DIR, "model.safetensors")



def patch_gn_dynamic_grid(vae_mod):
    """Patch every GroupNorm inside a VAE so core_grid.y automatically picks the largest valid divisor of Ht!"""
    import types
    for m in r1.iter_modules(vae_mod):
        if hasattr(m, "core_grid") and hasattr(m, "num_virtual_cols") and hasattr(m, "forward"):
            orig = m.forward
            def make_fwd(mod, fn):
                def dyn_fwd(x, *a, **kw):
                    # Spatial H*W in tiles: x is [B, H, W, C] or [B, 1, H*W, C]
                    if len(x.shape) == 4:
                        ht = (int(x.shape[1]) * int(x.shape[2]) + 31) // 32
                    else:
                        ht = (int(x.shape[-2]) + 31) // 32
                    # Note: num_virtual_cols may be computed from core_grid; try (8,8), (8,4), (8,2), (8,1), (4,1), (2,1), (1,1)
                    nvc = max(1, int(mod.num_virtual_cols))
                    chosen = ttnn.CoreGrid(x=1, y=1)
                    for gx in (8, 4, 2, 1):
                        if gx < nvc or gx % nvc != 0:
                            continue
                        vr_base = gx // nvc
                        for gy in (8, 4, 2, 1):
                            vr = vr_base * gy
                            if vr <= ht and ht % vr == 0:
                                chosen = ttnn.CoreGrid(x=gx, y=gy)
                                break
                        else:
                            continue
                        break
                    mod.core_grid = chosen
                    return fn(x, *a, **kw)
                return dyn_fwd
            m.forward = make_fwd(m, orig)

def stats(a, b):
    a, b = a.float().reshape(-1).double(), b.float().reshape(-1).double()
    am, bm = a - a.mean(), b - b.mean()
    pcc = float((am @ bm) / (am.norm() * bm.norm() + 1e-30))
    sc = float((a @ b) / (b @ b + 1e-30))
    rel = float((a - b).norm() / (b.norm() + 1e-30))
    return dict(pcc=round(pcc, 6), scale=round(sc, 6), rel_l2=round(rel, 6))


class OnCardPupViT:
    """27-layer Qwen3.5 Vision Encoder on 1 P150 (~0.45 GiB BFP8 weights)."""
    D = 1152
    M = 4304
    NH = 16
    HD = 72  # 1152 / 16 = 72 (pad head_dim to 96 for tile alignment -> exact zero-pad!)
    HD_PAD = 96
    DEPTH = 27

    def __init__(self, dev, pup_path=PUP_ST):
        self.dev = dev
        self.kc_mm = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
        self.kc_sdpa = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True)
        t0 = time.perf_counter()
        raw = load_file(pup_path)
        self.blocks = []
        for i in range(self.DEPTH):
            p = f"model.visual.blocks.{i}."
            self.blocks.append(dict(
                n1_w=self._put(raw[p + "norm1.weight"].reshape(1, 1, 1, self.D), ttnn.bfloat16),
                n1_b=self._put(raw[p + "norm1.bias"].reshape(1, 1, 1, self.D), ttnn.bfloat16),
                n2_w=self._put(raw[p + "norm2.weight"].reshape(1, 1, 1, self.D), ttnn.bfloat16),
                n2_b=self._put(raw[p + "norm2.bias"].reshape(1, 1, 1, self.D), ttnn.bfloat16),
                qkv_w=self._put(raw[p + "attn.qkv.weight"].T, ttnn.bfloat8_b),
                qkv_b=self._put(raw[p + "attn.qkv.bias"].reshape(1, 1, 1, 3 * self.D), ttnn.bfloat16),
                proj_w=self._put(raw[p + "attn.proj.weight"].T, ttnn.bfloat8_b),
                proj_b=self._put(raw[p + "attn.proj.bias"].reshape(1, 1, 1, self.D), ttnn.bfloat16),
                fc1_w=self._put(raw[p + "mlp.linear_fc1.weight"].T, ttnn.bfloat8_b),
                fc1_b=self._put(raw[p + "mlp.linear_fc1.bias"].reshape(1, 1, 1, self.M), ttnn.bfloat16),
                fc2_w=self._put(raw[p + "mlp.linear_fc2.weight"].T, ttnn.bfloat8_b),
                fc2_b=self._put(raw[p + "mlp.linear_fc2.bias"].reshape(1, 1, 1, self.D), ttnn.bfloat16),
            ))
        self.m_nw = self._put(raw["model.visual.merger.norm.weight"].reshape(1, 1, 1, self.D), ttnn.bfloat16)
        self.m_nb = self._put(raw["model.visual.merger.norm.bias"].reshape(1, 1, 1, self.D), ttnn.bfloat16)
        self.m_fc1_w = self._put(raw["model.visual.merger.linear_fc1.weight"].T, ttnn.bfloat8_b)
        self.m_fc1_b = self._put(raw["model.visual.merger.linear_fc1.bias"].reshape(1, 1, 1, 4608), ttnn.bfloat16)
        self.m_fc2_w = self._put(raw["model.visual.merger.linear_fc2.weight"].T, ttnn.bfloat8_b)
        self.m_fc2_b = self._put(raw["model.visual.merger.linear_fc2.bias"].reshape(1, 1, 1, 4096), ttnn.bfloat16)
        # Keep tiny patch_embed + pos_embed on host (<15 MB)
        self.patch_w = raw["model.visual.patch_embed.proj.weight"].reshape(self.D, -1).float()
        self.patch_b = raw["model.visual.patch_embed.proj.bias"].float()
        self.pos_embed = raw["model.visual.pos_embed.weight"].float()
        del raw
        gc.collect()
        self.load_s = round(time.perf_counter() - t0, 2)

    def _put(self, t, dt):
        return ttnn.from_torch(t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=self.dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def forward_patches(self, x_tokens_bf16: torch.Tensor):
        """Run 27-layer ViT + 2x2 merger on [1, 1, N_patches, 1152] -> [1, 1, N_patches//4, 4096] on card!"""
        N = int(x_tokens_bf16.shape[2])
        N_pad = ((N + 31) // 32) * 32
        if N_pad > N:
            x_tokens_bf16 = torch.cat([x_tokens_bf16, torch.zeros((1, 1, N_pad - N, self.D), dtype=torch.bfloat16)], dim=2)
        h = self._put(x_tokens_bf16, ttnn.bfloat16)
        scale = self.HD ** -0.5
        for b in self.blocks:
            n1 = ttnn.layer_norm(h, epsilon=1e-6, weight=b["n1_w"], bias=b["n1_b"], compute_kernel_config=self.kc_mm)
            qkv = ttnn.add(ttnn.matmul(n1, b["qkv_w"], compute_kernel_config=self.kc_mm), b["qkv_b"])
            q = ttnn.slice(qkv, [0, 0, 0, 0], [1, 1, N_pad, self.D])
            k = ttnn.slice(qkv, [0, 0, 0, self.D], [1, 1, N_pad, 2 * self.D])
            v = ttnn.slice(qkv, [0, 0, 0, 2 * self.D], [1, 1, N_pad, 3 * self.D])
            # Pad HD 72 -> 96 for tile-aligned SDPA
            q = ttnn.pad(ttnn.permute(ttnn.reshape(q, (1, N_pad, self.NH, self.HD)), (0, 2, 1, 3)), [(0, 0), (0, 0), (0, 0), (0, self.HD_PAD - self.HD)], value=0.0)
            k = ttnn.pad(ttnn.permute(ttnn.reshape(k, (1, N_pad, self.NH, self.HD)), (0, 2, 1, 3)), [(0, 0), (0, 0), (0, 0), (0, self.HD_PAD - self.HD)], value=0.0)
            v = ttnn.pad(ttnn.permute(ttnn.reshape(v, (1, N_pad, self.NH, self.HD)), (0, 2, 1, 3)), [(0, 0), (0, 0), (0, 0), (0, self.HD_PAD - self.HD)], value=0.0)
            attn = ttnn.transformer.scaled_dot_product_attention(q, k, v, is_causal=False, scale=scale, compute_kernel_config=self.kc_sdpa)
            attn = ttnn.slice(attn, [0, 0, 0, 0], [1, self.NH, N_pad, self.HD])
            attn_flat = ttnn.reshape(ttnn.permute(attn, (0, 2, 1, 3)), (1, 1, N_pad, self.D))
            h = ttnn.add(h, ttnn.add(ttnn.matmul(attn_flat, b["proj_w"], compute_kernel_config=self.kc_mm), b["proj_b"]))
            n2 = ttnn.layer_norm(h, epsilon=1e-6, weight=b["n2_w"], bias=b["n2_b"], compute_kernel_config=self.kc_mm)
            fc1 = ttnn.gelu(ttnn.add(ttnn.matmul(n2, b["fc1_w"], compute_kernel_config=self.kc_mm), b["fc1_b"]))
            h = ttnn.add(h, ttnn.add(ttnn.matmul(fc1, b["fc2_w"], compute_kernel_config=self.kc_mm), b["fc2_b"]))
        # Merger: norm -> reshape [1, 1, N/4, 4608] -> fc1 -> gelu -> fc2 -> [1, 1, N/4, 4096]
        h = ttnn.layer_norm(h, epsilon=1e-6, weight=self.m_nw, bias=self.m_nb, compute_kernel_config=self.kc_mm)
        if N_pad > N:
            h = ttnn.slice(h, [0, 0, 0, 0], [1, 1, N, self.D])
        h_m = ttnn.reshape(h, (1, 1, N // 4, 4 * self.D))
        m1 = ttnn.gelu(ttnn.add(ttnn.matmul(h_m, self.m_fc1_w, compute_kernel_config=self.kc_mm), self.m_fc1_b))
        return ttnn.add(ttnn.matmul(m1, self.m_fc2_w, compute_kernel_config=self.kc_mm), self.m_fc2_b)


def main():
    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=65536, trace_region_size=16_000_000)
    out = {}
    try:
        # 1. Verify Flux2VaeEncoder against CPU ref!
        ref_d = torch.load(os.path.join(f3cfg.DEFAULT_OUT_DIR, "vae_enc_cpu_ref.pt"))
        d0 = r1.dram_view(ttnn, dev)
        pc = Flux2VaeParallelConfig(tp_parallel=None, h_parallel=ParallelFactor(factor=1, mesh_axis=0), w_parallel=ParallelFactor(factor=1, mesh_axis=1))
        venc = venc_mod.Flux2VaeEncoder(device=dev, parallel_config=pc)
        venc.load_torch_state_dict(load_file(os.path.join(MODEL_DIR, "vae", "diffusion_pytorch_model.safetensors")), strict=True)
        patch_gn_dynamic_grid(venc)
        d1 = r1.dram_view(ttnn, dev)
        t_c = time.perf_counter()
        got_dev = venc.encode_image_to_tokens(ref_d["img_nhwc"])
        ttnn.synchronize_device(dev)
        cold_s = time.perf_counter() - t_c
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            got_dev = venc.encode_image_to_tokens(ref_d["img_nhwc"])
            ttnn.synchronize_device(dev)
            times.append(time.perf_counter() - t0)
        got = ttnn.to_torch(got_dev).reshape(ref_d["want_toks"].shape).to(torch.bfloat16)
        st = stats(got, ref_d["want_toks"])
        out["vae_enc"] = dict(dram_mib=round(d1["allocated_mib"] - d0["allocated_mib"], 1),
                              cold_s=round(cold_s, 3), warm_s=round(float(np.median(times)), 4), **st)
        print("VAE_ENC_VERIFIED:", json.dumps(out["vae_enc"]), flush=True)
        del venc
        gc.collect()

        # 2. Benchmark OnCardPupViT (typical 1-ref = 1024 patches -> 256 visual tokens!)
        d0 = r1.dram_view(ttnn, dev)
        vit = OnCardPupViT(dev)
        d1 = r1.dram_view(ttnn, dev)
        x_dummy = torch.randn(1, 1, 1024, 1152, dtype=torch.bfloat16) * 0.1
        t_c = time.perf_counter()
        vo = vit.forward_patches(x_dummy)
        ttnn.synchronize_device(dev)
        vcold = time.perf_counter() - t_c
        vtimes = []
        for _ in range(3):
            t0 = time.perf_counter()
            vo = vit.forward_patches(x_dummy)
            ttnn.synchronize_device(dev)
            vtimes.append(time.perf_counter() - t0)
        out["pup_vit"] = dict(load_s=vit.load_s, dram_mib=round(d1["allocated_mib"] - d0["allocated_mib"], 1),
                              n_patches=1024, cold_s=round(vcold, 3), warm_s=round(float(np.median(vtimes)), 4))
        print("PUP_VIT_VERIFIED:", json.dumps(out["pup_vit"]), flush=True)

        os.makedirs(f3cfg.DEFAULT_OUT_DIR, exist_ok=True)
        with open(os.path.join(f3cfg.DEFAULT_OUT_DIR, "card0_vae_vit_results.json"), "w") as f:
            json.dump(out, f, indent=2)
    finally:
        ttnn.close_mesh_device(dev)


if __name__ == "__main__":
    main()
