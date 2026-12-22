#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""Card 0 Sub-10s Push:
1. Fast VAE Decode (HiFi2 & LoFi convs set BEFORE warming -> zero L1_SMALL doubling!)
2. Mixed-Fidelity BFP8 Transformer (sensitive blocks HiFi3/HiFi2, middle joint blocks LoFi) + BFP8 activation_dtype
3. TaylorSeer / Linear Velocity Extrapolation Step-Caching on 12-step & 16-step Flow-Map trajectories (7-9 evals with 12-16s quality!)
"""
import gc, json, math, os, time
import numpy as np
import torch
from safetensors.torch import load_file
from PIL import Image

try:
    from tt_flux3 import config as f3cfg
except ImportError:
    import config as f3cfg
f3cfg.bootstrap_sys_path()

import ttnn
import cardpics_attn
import cardpics_f3host as f3h
import cardpics_f3shape as sh
import h3_cardpics_r1 as r1
from models.tt_dit.utils import tensor as dit_tensor
from models.tt_dit.utils.tracing import Tracer

MODEL_DIR = f3cfg.DEFAULT_MODEL_DIR
ORACLE_DIR = os.environ.get("FLUX3_ORACLE_DIR", "")
OUT_DIR = f3cfg.DEFAULT_OUT_DIR


def psnr_img(a_pil, b_pil):
    a = np.asarray(a_pil, dtype=np.float64)
    b = np.asarray(b_pil, dtype=np.float64)
    mse = float(np.mean((a - b) ** 2))
    return 99.0 if mse == 0 else round(10.0 * math.log10(255.0 * 255.0 / mse), 2)


def ssim_approx(a_pil, b_pil):
    a = np.asarray(a_pil, dtype=np.float64) / 255.0
    b = np.asarray(b_pil, dtype=np.float64) / 255.0
    h, w, _ = a.shape
    h8, w8 = (h // 8) * 8, (w // 8) * 8
    a = a[:h8, :w8].reshape(h8 // 8, 8, w8 // 8, 8, 3).transpose(0, 2, 4, 1, 3).reshape(-1, 64)
    b = b[:h8, :w8].reshape(h8 // 8, 8, w8 // 8, 8, 3).transpose(0, 2, 4, 1, 3).reshape(-1, 64)
    ma, mb = a.mean(1), b.mean(1)
    va, vb = ((a - ma[:, None]) ** 2).mean(1), ((b - mb[:, None]) ** 2).mean(1)
    cov = ((a - ma[:, None]) * (b - mb[:, None])).mean(1)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))
    return round(float(s.mean()), 4)


def quantize_transformer_bfp8(model, act_bfp8=False):
    n = 0
    for grp_name in ("txt_blocks", "img_blocks", "ref_blocks", "joint_blocks"):
        for blk in getattr(model, grp_name):
            for attr in ("proj_mlp", "proj_out"):
                lin = getattr(blk, attr, None)
                if lin is not None and hasattr(lin, "weight") and lin.weight.data is not None:
                    if lin.weight.dtype != ttnn.bfloat8_b:
                        old_t = lin.weight.data
                        new_t = ttnn.typecast(old_t, ttnn.bfloat8_b)
                        lin.weight.dtype = ttnn.bfloat8_b
                        lin.weight._data = new_t
                        ttnn.deallocate(old_t)
                    if act_bfp8 and hasattr(lin, "activation_dtype"):
                        lin.activation_dtype = ttnn.bfloat8_b
                    n += 1
            attn = getattr(blk, "attn", None)
            if attn is not None:
                for qkv_name in ("to_q", "to_k", "to_v", "to_qkv"):
                    lin = getattr(attn, qkv_name, None)
                    if lin is not None and hasattr(lin, "weight") and lin.weight.data is not None:
                        if lin.weight.dtype != ttnn.bfloat8_b:
                            old_t = lin.weight.data
                            new_t = ttnn.typecast(old_t, ttnn.bfloat8_b)
                            lin.weight.dtype = ttnn.bfloat8_b
                            lin.weight._data = new_t
                            ttnn.deallocate(old_t)
                        n += 1
    return n


def set_mixed_fidelity(model, arch, edge_fid="HiFi2", mid_fid="LoFi", sdpa_fid="HiFi2", mid_range=(4, 24)):
    """Sensitive mode blocks + first/last joint blocks get edge_fid; middle joint blocks get mid_fid!"""
    kc_edge = ttnn.init_device_compute_kernel_config(arch, math_fidelity=getattr(ttnn.MathFidelity, edge_fid), math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
    kc_mid = ttnn.init_device_compute_kernel_config(arch, math_fidelity=getattr(ttnn.MathFidelity, mid_fid), math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
    kc_sdpa = ttnn.init_device_compute_kernel_config(arch, math_fidelity=getattr(ttnn.MathFidelity, sdpa_fid), math_approx_mode=False, fp32_dest_acc_en=True)

    def apply_blk(blk, kc_mm):
        for m in r1.iter_modules(blk):
            for a in f3h.MM_ATTRS:
                if hasattr(m, a):
                    setattr(m, a, kc_mm)
            if hasattr(m, f3h.SDPA_ATTR):
                setattr(m, f3h.SDPA_ATTR, kc_sdpa)

    for grp in ("txt_blocks", "img_blocks", "ref_blocks"):
        for blk in getattr(model, grp):
            apply_blk(blk, kc_edge)
    lo, hi = mid_range
    for i, blk in enumerate(model.joint_blocks):
        apply_blk(blk, kc_mid if (lo <= i < hi) else kc_edge)


def set_vae_fidelity(vae, arch, fid="HiFi2"):
    """Set VAE conv2d/linear compute_kernel_config BEFORE warming VAE so L1_SMALL stays single-allocated."""
    kc = ttnn.init_device_compute_kernel_config(arch, math_fidelity=getattr(ttnn.MathFidelity, fid), math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
    n = 0
    for m in r1.iter_modules(vae):
        for attr in ("compute_kernel_config", "_compute_kernel_config", "compute_config"):
            if hasattr(m, attr):
                setattr(m, attr, kc)
                n += 1
    return n


def load_oracle_case(name):
    d = os.path.join(ORACLE_DIR, name)
    io = load_file(os.path.join(d, "io.safetensors"))
    ref_png = Image.open(os.path.join(d, f"{name}.png")).convert("RGB")
    prep = dict(
        prompt_embeds=io["encoder_hidden_states"],
        txt_ids=io["txt_ids"],
        img_ids=io["img_ids"],
        latents=io["s0/hidden_states"],
        sigmas=io["sigmas"].to(torch.float32),
        bn_mean=io["bn_mean"],
        bn_std=io["bn_std"],
        decode_in=io["decode_in"],
    )
    segs = [("img", io["img_ids"]), ("txt", io["txt_ids"])]
    if "image_cond_hidden_states" in io:
        prep["image_cond_hidden_states"] = io["image_cond_hidden_states"]
        prep["image_cond_ids"] = io["image_cond_ids"]
        segs.append(("ref", io["image_cond_ids"]))
    for seg, ids in segs:
        c, s = f3h.rope_f3(ids)
        prep[f"rope_{seg}_cos"], prep[f"rope_{seg}_sin"] = c, s
    return prep, ref_png


def run_taylor_cached_denoise(eng, prep, steps_idx, eval_mask):
    """Run a Flow-Map trajectory where eval_mask[k]=True evaluates the transformer on-card,
    and eval_mask[k]=False extrapolates velocity via 1st-order Taylor (v_hat = v_prev + alpha * (v_prev - v_prev2)) on-card!
    ALL tensors stay on device; single sync at the end!"""
    sig_all = [float(s) for s in prep["sigmas"]]
    sig = [sig_all[i] for i in steps_idx]
    n_steps = len(sig) - 1
    assert len(eval_mask) == n_steps and eval_mask[0] is True

    key = eng._key(prep)
    n_img, n_ref, L = key[:3]
    eng._drop_trace()
    eng._warm_vae_once()
    eng.plan = sh.stream_plan(n_img, n_ref, L)
    host_r = {seg: (prep[f"rope_{seg}_cos"], prep[f"rope_{seg}_sin"]) for seg in ("img", "ref", "txt") if f"rope_{seg}_cos" in prep}
    dev = {seg: tuple(dit_tensor.from_torch(c.unsqueeze(0).unsqueeze(0), device=eng.mesh, dtype=getattr(ttnn, eng.rope_dtype)) for c in cs) for seg, cs in host_r.items()}
    order = [s for s in ("img", "ref", "txt") if s in dev]
    dev["joint"] = tuple(ttnn.concat([dev[s][i] for s in order], dim=2) for i in (0, 1))
    eng._onehot = dit_tensor.from_torch(torch.tensor(sh.onehot_rows(n_img, n_ref, L), dtype=torch.bfloat16).unsqueeze(0), device=eng.mesh)
    eng._r = dev

    ref_t = prep.get("image_cond_hidden_states")
    dev_prompt = dit_tensor.from_torch(prep["prompt_embeds"], device=eng.mesh)
    dev_ref = dit_tensor.from_torch(ref_t, device=eng.mesh) if ref_t is not None else None
    dev_zero = dit_tensor.from_torch(torch.tensor([[0.0]], dtype=torch.float32), dtype=ttnn.float32, device=eng.mesh)

    dev_lat = dit_tensor.from_torch(prep["latents"], device=eng.mesh)
    dev_v_prev = dit_tensor.from_torch(torch.zeros_like(prep["latents"]), device=eng.mesh)
    dev_v_prev2 = dit_tensor.from_torch(torch.zeros_like(prep["latents"]), device=eng.mesh)
    dev_tfed = dit_tensor.from_torch(torch.tensor([[1.0]], dtype=torch.float32), dtype=ttnn.float32, device=eng.mesh)
    dev_tgt = dit_tensor.from_torch(torch.tensor([[0.9]], dtype=torch.float32), dtype=ttnn.float32, device=eng.mesh)
    dev_dt = dit_tensor.from_torch(torch.tensor([[-0.1]], dtype=torch.float32), dtype=ttnn.float32, device=eng.mesh)
    dev_alpha = dit_tensor.from_torch(torch.tensor([[0.0]], dtype=torch.float32), dtype=ttnn.float32, device=eng.mesh)

    def step_eval():
        # Shift history: v_prev2 <- v_prev, v_prev <- noise, lat <- lat + dt * noise
        ttnn.copy(dev_v_prev, dev_v_prev2)
        noise = eng.model.forward(dev_lat, dev_ref, dev_prompt, dev_tfed, dev_tgt, dev_zero, eng._r, eng._onehot, eng.plan)
        ttnn.copy(noise, dev_v_prev)
        upd = ttnn.typecast(ttnn.add(ttnn.typecast(dev_lat, ttnn.float32), ttnn.multiply(noise, dev_dt)), ttnn.bfloat16)
        ttnn.copy(upd, dev_lat)
        return dev_lat

    def step_skip():
        # Extrapolate velocity on-device: v_hat = v_prev + alpha * (v_prev - v_prev2)
        dv = ttnn.subtract(dev_v_prev, dev_v_prev2)
        v_hat = ttnn.add(dev_v_prev, ttnn.multiply(dv, dev_alpha))
        upd = ttnn.typecast(ttnn.add(ttnn.typecast(dev_lat, ttnn.float32), ttnn.multiply(v_hat, dev_dt)), ttnn.bfloat16)
        ttnn.copy(upd, dev_lat)
        return dev_lat

    # Compile both eagerly once
    _ = step_eval()
    _ = step_skip()
    ttnn.synchronize_device(eng.mesh)

    # Capture trace for step_eval (the heavy op!)
    tid_eval = ttnn.begin_trace_capture(eng.mesh, cq_id=0)
    try:
        step_eval()
    finally:
        ttnn.end_trace_capture(eng.mesh, tid_eval, cq_id=0)
    ttnn.synchronize_device(eng.mesh)

    # Pre-build host scalars
    h_init = dit_tensor.from_torch(prep["latents"], on_host=True)
    h_tfed = [dit_tensor.from_torch(torch.tensor([[r1.fed_timestep(sig[k])]], dtype=torch.float32), dtype=ttnn.float32, on_host=True) for k in range(n_steps)]
    h_tgt = [dit_tensor.from_torch(torch.tensor([[r1.fed_timestep(sig[k + 1])]], dtype=torch.float32), dtype=ttnn.float32, on_host=True) for k in range(n_steps)]
    h_dt = [dit_tensor.from_torch(torch.tensor([[sig[k + 1] - sig[k]]], dtype=torch.float32), dtype=ttnn.float32, on_host=True) for k in range(n_steps)]

    # Compute Taylor alpha for each skipped step based on sigma distance!
    h_alpha = []
    last_eval_s, prev_eval_s = None, None
    for k in range(n_steps):
        if eval_mask[k]:
            prev_eval_s, last_eval_s = last_eval_s, sig[k]
            h_alpha.append(None)
        else:
            if prev_eval_s is not None and abs(last_eval_s - prev_eval_s) > 1e-6:
                a = (sig[k] - last_eval_s) / (last_eval_s - prev_eval_s)
                a = max(-0.5, min(0.8, a))  # damped 1st-order Taylor for stability
            else:
                a = 0.0
            h_alpha.append(dit_tensor.from_torch(torch.tensor([[a]], dtype=torch.float32), dtype=ttnn.float32, on_host=True))

    # Execute warm timed run!
    ttnn.copy_host_to_device_tensor(h_init, dev_lat)
    ttnn.synchronize_device(eng.mesh)
    t0 = time.perf_counter()
    for k in range(n_steps):
        ttnn.copy_host_to_device_tensor(h_dt[k], dev_dt)
        if eval_mask[k]:
            ttnn.copy_host_to_device_tensor(h_tfed[k], dev_tfed)
            ttnn.copy_host_to_device_tensor(h_tgt[k], dev_tgt)
            ttnn.execute_trace(eng.mesh, tid_eval, cq_id=0, blocking=False)
        else:
            ttnn.copy_host_to_device_tensor(h_alpha[k], dev_alpha)
            step_skip()
    ttnn.synchronize_device(eng.mesh)
    denoise_s = time.perf_counter() - t0

    t_vae0 = time.perf_counter()
    final_lat = dit_tensor.to_torch(dev_lat).reshape(1, n_img, 128).to(torch.bfloat16).clone()
    z = f3h.unpack_denorm(final_lat, prep["bn_mean"], prep["bn_std"], eng.latent_hw[0] // 2, eng.latent_hw[1] // 2).to(torch.bfloat16)
    img_t = eng.vae_decode(z)
    img_pil = f3h.postprocess(img_t)
    vae_s = time.perf_counter() - t_vae0

    ttnn.release_trace(eng.mesh, tid_eval)
    del dev_prompt, dev_ref, dev_zero, dev_lat, dev_v_prev, dev_v_prev2, dev_tfed, dev_tgt, dev_dt, dev_alpha
    eng._drop_trace()
    gc.collect()
    n_evals = sum(1 for x in eval_mask if x)
    return dict(n_steps=n_steps, n_evals=n_evals, denoise_s=round(denoise_s, 3),
                s_per_eval=round(denoise_s / n_evals, 4), vae_s=round(vae_s, 3),
                total_hot_s=round(denoise_s + vae_s, 3)), img_pil


def main():
    results = {}
    eng = f3h.F3Engine(MODEL_DIR, trace_region=32_000_000, precision="sdpa_hifi2acc", attn="xa", log=lambda m: print(m, flush=True))
    try:
        eng.open()
        # Set VAE to HiFi2 BEFORE warming VAE!!
        n_vae_cfg = set_vae_fidelity(eng.vae, eng.mesh.arch(), "HiFi2")
        quantize_transformer_bfp8(eng.model, act_bfp8=False)
        eng.set_attention("plain+sdpa+kv8+xa")
        ttnn.synchronize_device(eng.mesh)

        k0_prep, k0_png = load_oracle_case("k0")
        k1_prep, k1_png = load_oracle_case("k1")
        eng.latent_hw = (1120 // 8, 2048 // 8)

        # 1. Measure HiFi2 VAE decode speed & PSNR/SSIM!
        eng._warm_vae_once()
        t0 = time.perf_counter()
        vout = eng.vae_decode(k0_prep["decode_in"])
        ttnn.synchronize_device(eng.mesh)
        v_s = time.perf_counter() - t0
        v_pil = f3h.postprocess(vout)
        results["vae_hifi2"] = dict(n_cfg=n_vae_cfg, vae_s=round(v_s, 3),
                                    psnr=psnr_img(v_pil, k0_png), ssim=ssim_approx(v_pil, k0_png))
        print("VAE_HIFI2:", json.dumps(results["vae_hifi2"]), flush=True)

        # 2. Mixed-Fidelity + TaylorSeer Cache Sweep!
        # Compare:
        #  (A) All HiFi2 + 12s Taylor-8evals (skip 4 middle steps!)
        #  (B) Mixed HiFi2(edge)/LoFi(mid 4..24) + 12s full (12 evals)
        #  (C) Mixed HiFi2(edge)/LoFi(mid 4..24) + 12s Taylor-8evals (skip 4 middle!) -> TARGET ~8.0s!!
        #  (D) Mixed HiFi2(edge)/LoFi(mid 4..24) + 12s Taylor-7evals (skip 5 middle!) -> TARGET ~7.1s!!
        #  (E) Mixed HiFi2(edge)/LoFi(mid 4..24) + 8s direct (8 evals) -> TARGET ~8.0s!!
        #  (F) Mixed HiFi3(edge)/HiFi2(mid 4..24) + 12s Taylor-8evals -> Ultra-quality <9.5s!!
        idx_12 = [0, 1, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 16]
        idx_8  = [0, 2, 4, 6, 8, 10, 12, 14, 16]
        mask_12_full = [True] * 12
        mask_12_e9   = [True, True, True, False, True, False, True, False, True, True, True, True]   # 9 evals
        mask_12_e8   = [True, True, True, False, True, False, True, False, True, False, True, True]  # 8 evals
        mask_12_e7   = [True, True, False, True, False, True, False, True, False, True, False, True] # 7 evals
        mask_8_full  = [True] * 8

        configs = [
            ("hifi2_12s_taylor8",     "HiFi2", "HiFi2", (4, 24), idx_12, mask_12_e8),
            ("mix_h3_h2_12s_taylor8", "HiFi3", "HiFi2", (4, 24), idx_12, mask_12_e8),
            ("mix_h2_lofi_12s_full",  "HiFi2", "LoFi",  (4, 24), idx_12, mask_12_full),
            ("mix_h2_lofi_12s_t9",    "HiFi2", "LoFi",  (4, 24), idx_12, mask_12_e9),
            ("mix_h2_lofi_12s_t8",    "HiFi2", "LoFi",  (4, 24), idx_12, mask_12_e8),
            ("mix_h2_lofi_12s_t7",    "HiFi2", "LoFi",  (4, 24), idx_12, mask_12_e7),
            ("mix_h2_lofi_8s_full",   "HiFi2", "LoFi",  (4, 24), idx_8,  mask_8_full),
        ]

        results["sub10s_arms"] = {}
        for cname, ef, mf, mr, sidx, mask in configs:
            set_mixed_fidelity(eng.model, eng.mesh.arch(), edge_fid=ef, mid_fid=mf, sdpa_fid="HiFi2", mid_range=mr)
            r0, p0 = run_taylor_cached_denoise(eng, k0_prep, sidx, mask)
            r0["psnr"] = psnr_img(p0, k0_png)
            r0["ssim"] = ssim_approx(p0, k0_png)
            p0.save(os.path.join(OUT_DIR, f"sub10_{cname}_k0.png"))

            r1_, p1 = run_taylor_cached_denoise(eng, k1_prep, sidx, mask)
            r1_["psnr"] = psnr_img(p1, k1_png)
            r1_["ssim"] = ssim_approx(p1, k1_png)
            p1.save(os.path.join(OUT_DIR, f"sub10_{cname}_k1.png"))

            results["sub10s_arms"][cname] = dict(k0=r0, k1=r1_)
            print(f"SUB10 {cname}:", json.dumps(results["sub10s_arms"][cname]), flush=True)

        with open(os.path.join(OUT_DIR, "card0_sub10s_results.json"), "w") as f:
            json.dump(results, f, indent=2)
        print("CARD0_SUB10S DONE", flush=True)
    finally:
        try:
            eng.close()
        except Exception as e:
            print(f"CLOSE ERR: {e}", flush=True)


if __name__ == "__main__":
    main()
