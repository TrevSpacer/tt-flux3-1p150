#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""cardpics_f3host.py -- the host half of a FLUX 3 Image Klein card picture (plan h3-flux3-port P5): the 16-step Euler loop, the BN de-normalise + unpatchify, the card VAE.

  python3 -I cardpics_f3host.py --selftest          torch-free checks; the torch section runs where torch imports

The CPU prep child (cardpics_f3worker.py, flux3-venv) hands over everything up to the loop; this process runs the loop with the card transformer in place of the CPU one.
`host_loop` is the loop's arithmetic as one pure torch function: F3Engine.denoise and f3_oracle.py hostcheck both call it, so G-HOST (ndiff 0 vs the oracle) gates the
code the card process runs. Imported only by cardpics_serve when the session's model key is flux3-image-klein.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

MODEL_KEY = "flux3-image-klein"
ENGINE_TAG_FMT = "blackhole-host-card{card} flux3-image-klein transformer traced {prec}, card VAE (cardpics_serve f3)"

# Kernel-precision arms (plan h3-f3-speed). The control is the gated path; any other arm changes the arithmetic (class B) and ships only with its own G-STEP rows plus the operator's eye.
CONTROL = "bf16_hifi4"
MM_ATTRS = ("compute_config", "mm_compute_kernel_config", "ff_compute_kernel_config")
SDPA_ATTR = "sdpa_compute_kernel_config"
KERNEL_SPECS = {                # fidelity = a ttnn.MathFidelity name; a spec without packer_l1 passes no packer_l1_acc, as the control's SDPA config (h3_cardpics_r1.Configurator.hifi4)
    "hifi4":      dict(fidelity="HiFi4", approx=False, fp32=True, packer_l1=True),
    "hifi4_sdpa": dict(fidelity="HiFi4", approx=False, fp32=True),
    "hifi3":      dict(fidelity="HiFi3", approx=False, fp32=True, packer_l1=True),
    "hifi2":      dict(fidelity="HiFi2", approx=False, fp32=True, packer_l1=True),
    "hifi2_sdpa": dict(fidelity="HiFi2", approx=False, fp32=True),
    "hifi4_sdpa_bf16": dict(fidelity="HiFi4", approx=False, fp32=False),    # tt_dit's SDPA default accumulate (fp32_dest_acc_en=False) at the control's fidelity
}
PRECISIONS = {      # name -> matmul spec, SDPA spec (None = tt_dit's original config), engine-tag text; the control's tag keeps today's engine string byte-identical
    "bf16_hifi4":    dict(mm="hifi4", sdpa="hifi4_sdpa", tag="HiFi4+fp32acc"),
    "mm_hifi3":      dict(mm="hifi3", sdpa="hifi4_sdpa", tag="mm HiFi3 sdpa HiFi4, fp32acc"),
    "sdpa_hifi2acc": dict(mm="hifi4", sdpa="hifi2_sdpa", tag="mm HiFi4 sdpa HiFi2, fp32acc"),
    "mm_hifi2":      dict(mm="hifi2", sdpa="hifi4_sdpa", tag="mm HiFi2 sdpa HiFi4, fp32acc"),
    "all_hifi2acc":  dict(mm="hifi2", sdpa="hifi2_sdpa", tag="HiFi2+fp32acc"),
    "sdpa_up":       dict(mm="hifi4", sdpa=None, tag="mm HiFi4+fp32acc, sdpa tt_dit default"),
    "upstream":      dict(mm=None, sdpa=None, tag="tt_dit default kernel configs"),
    "mm3_sdpa2acc":  dict(mm="hifi3", sdpa="hifi2_sdpa", tag="mm HiFi3 sdpa HiFi2, fp32acc"),                # ladder 2 (operator A1 2026-11-10): both halves passed alone, R-F3-SPEED-2/3
    "sdpa_hifi4bf16": dict(mm="hifi4", sdpa="hifi4_sdpa_bf16", tag="mm HiFi4+fp32acc, sdpa HiFi4 bf16acc"),  # ladder 2: sdpa_up's bf16 accumulate at HiFi4, R-F3-SPEED-4
}
WORKER_PYTHON = "python3"


ROPE_THETA, ROPE_AXES = 10000, [32, 32, 32, 32]       # flux3 transformer/config.json (= cardpics_f3worker's)


def rope_f3(ids):
    """(cos, sin) float32 [S, 128] for ids [S, 4] or [1, S, 4]. diffusers' Flux3PosEmbed is marked "Copied from Flux2PosEmbed", so the card venv's diffusers 0.41 Flux2PosEmbed with FLUX 3's
    constants computes it; cardpics_f3worker.py check gates the two equal (ndiff 0) on the R0 cases."""
    import torch
    from diffusers.models.transformers.transformer_flux2 import Flux2PosEmbed
    if ids.ndim == 3:
        ids = ids[0]
    c, s = Flux2PosEmbed(theta=ROPE_THETA, axes_dim=ROPE_AXES)(ids)
    return c.to(torch.float32), s.to(torch.float32)


def engine_tag(card: int, precision: str = CONTROL, attn: str = "stock") -> str:
    """attn: a cardpics_attn label; stock keeps today's string byte-identical, any other arm is named after the precision's text."""
    prec = PRECISIONS[precision]["tag"]
    return ENGINE_TAG_FMT.format(card=card, prec=prec if attn == "stock" else f"{prec}, attn {attn}")


def kernel_values(ttnn, arch, name):
    """-> {attr: compute-kernel config} for the groups arm `name` sets (the matmul object shared by all three MM_ATTRS), or None when it sets neither. Configurator.set_kernels takes it."""
    p = PRECISIONS[name]

    def cfg(spec):
        s = KERNEL_SPECS[spec]
        return ttnn.init_device_compute_kernel_config(arch, math_fidelity=getattr(ttnn.MathFidelity, s["fidelity"]), math_approx_mode=s["approx"], fp32_dest_acc_en=s["fp32"],
                                                      **({"packer_l1_acc": s["packer_l1"]} if "packer_l1" in s else {}))
    out = {}
    if p["mm"]:
        mm = cfg(p["mm"])
        out.update((a, mm) for a in MM_ATTRS)
    if p["sdpa"]:
        out[SDPA_ATTR] = cfg(p["sdpa"])
    return out or None


def euler_step(sample, noise, sigma, sigma_next):
    """FlowMatchEulerDiscreteScheduler.step, non-stochastic (diffusers 0.42 = 0.41): sample upcast to float32, dt a float32 0-d tensor, result cast to the model output's dtype.
    Same arithmetic as h3_cardpics_r1.euler_step, restated here so this module imports without the r1 stack (flux3-venv runs hostcheck)."""
    import torch
    dt = torch.tensor(sigma_next, dtype=torch.float32) - torch.tensor(sigma, dtype=torch.float32)
    return (sample.to(torch.float32) + dt * noise).to(noise.dtype)


def unpack_denorm(latents, bn_mean, bn_std, h, w):
    """Flux3UnpackLatentsStep + Flux3DecodeStep up to vae.decode: tokens [1, h*w, 128] -> [1, 128, h, w] -> BN de-normalise -> unpatchify [1, 32, 2h, 2w]."""
    b, n, c = latents.shape
    if n != h * w:
        raise ValueError(f"{n} latent tokens for a {h}x{w} grid")
    x = latents.view(b, h, w, c).permute(0, 3, 1, 2)
    x = x * bn_std + bn_mean
    x = x.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, h * 2, w * 2)
    return x


def host_loop(noise_fn, prep):
    """The denoise loop's host arithmetic. noise_fn(k, latents) -> the velocity for step k (the card, or an oracle replay). prep: latents [1, n, 128] bf16 (init noise),
    sigmas float32 [steps+1], bn_mean / bn_std [1, 128, 1, 1] bf16, h / w the token grid. -> dict(latents=[after each step], final, z) with z what vae.decode receives."""
    import torch
    sig = [float(s) for s in prep["sigmas"]]
    lat, seen = prep["latents"], []
    for k in range(len(sig) - 1):
        lat = euler_step(lat, noise_fn(k, lat), sig[k], sig[k + 1])
        seen.append(lat)
    z = unpack_denorm(lat, prep["bn_mean"], prep["bn_std"], prep["h"], prep["w"]).to(torch.bfloat16)
    return dict(latents=seen, final=lat, z=z)


def postprocess(img):
    """Flux3ImageProcessor.postprocess(img, "pil") for a picture with no reference crop, as diffusers 0.42 computes it: denormalize `(x * 0.5 + 0.5).clamp(0, 1)` in the tensor's own dtype (bf16),
    then float32 numpy, `(x * 255).round()` to uint8. Restated so the card process (whose venv has no diffusers flux3) writes the same PNG; f3_oracle.py hostcheck gates it pixel-equal against
    the diffusers call. Refs are fitted to the 16 grid before the pipeline sees them, so the pipeline returns no reference_crop box (plan P5)."""
    from PIL import Image
    a = (img * 0.5 + 0.5).clamp(0, 1).cpu().permute(0, 2, 3, 1).float().numpy()
    return Image.fromarray((a[0] * 255).round().astype("uint8"))


# ---- the card classes (built on first attribute access: cardpics_host needs the h3 tree, which the flux3-venv hostcheck copy does not carry) ----------------------
_CLASSES = None
_CLASS_NAMES = ("F3Engine", "F3TextWorker", "F3HostPipe", "F3Prepped")


def __getattr__(name):
    if name in _CLASS_NAMES:
        return _classes()[name]
    raise AttributeError(name)


def _classes():
    global _CLASSES
    if _CLASSES is not None:
        return _CLASSES
    import json
    import time
    import cardpics_attn
    import cardpics_f3shape as sh
    import cardpics_host as host
    import cardpics_serve as serve

    class F3Engine(host.Engine):
        """cardpics_host.Engine with the FLUX 3 transformer (tt_flux3) in place of FLUX.2's. Inherits _build_vae / _warm_vae / vae_decode / close / _drop_trace; the ropes and the one-hot
        segment matrix live in self.ropes, so _drop_trace frees them with the trace."""

        def __init__(self, model_dir, trace_region, vae_attn="default", log=print, tp=1, rope_dtype="float32", sdpa_chunks=None, precision=CONTROL, attn="stock"):
            """rope_dtype: fp32 is the gated path, bf16 tables cost b02 step 3 its G-STEP (R-F3-R2-10). sdpa_chunks: a diagnosis knob, None keeps attention_opt's default chunks.
            precision: a PRECISIONS arm, set at open() and switchable between pictures by set_precision.
            attn: a cardpics_attn arm (plan h3-f3-attn), TP=1 only; stock never touches ttnn.transformer, any other is applied at open() and switchable by set_attention."""
            if precision not in PRECISIONS:
                raise ValueError(f"precision must be one of {sorted(PRECISIONS)}, got {precision!r}")
            arm = cardpics_attn.parse(attn)
            if tp > 1 and not arm.is_stock:
                raise ValueError(f"attention arm {attn!r}: TP=1 only (the full grid and the hook are untested on a 1x{tp} mesh)")
            if sdpa_chunks and arm.chunks:
                raise ValueError("sdpa_chunks and an attention arm's chunks are two owners of one knob")
            super().__init__(model_dir, trace_region, vae_attn=vae_attn, gil_probe=False, log=log)
            if tp not in (1, 2):
                raise ValueError(f"tp must be 1 or 2, got {tp}")
            self.tp, self.plan, self._r, self._onehot = tp, None, None, None
            self.rope_dtype, self.sdpa_chunks = rope_dtype, sdpa_chunks
            self.precision, self.conf, self._vae_warm_hw = precision, None, None
            self.attn_arm, self.attn, self._attn_stock = arm, cardpics_attn.label(arm), None

        def open(self):
            import h3_cardpics_r1 as r1
            import tt_flux3
            t0 = time.perf_counter()
            self.ttnn = host.require_081_ttnn()
            if self.tp > 1:
                self.ttnn.set_fabric_config(self.ttnn.FabricConfig.FABRIC_1D)       # as h6_stack does: a 1x2 mesh without it fails every job on fabric_context_
            self.mesh = self.ttnn.open_mesh_device(self.ttnn.MeshShape(1, self.tp), l1_small_size=host.L1_SMALL, trace_region_size=self.trace_region)     # first: close() always has the mesh
            self.timings["open_mesh_s"] = round(time.perf_counter() - t0, 2)
            r1.apply_attention_patch()
            t0 = time.perf_counter()
            self.model = tt_flux3._tt().build(self.mesh, self.model_dir, tp=self.tp)
            r1.install_tp1_addcmul(self.model, self.ttnn, self.mesh, log=lambda m: self.log("NOTE " + m))      # FLUX 3 has no double blocks: nothing to reroute, so no count check
            n_attn = sum(len(getattr(self.model, b)) for b in ("txt_blocks", "img_blocks", "ref_blocks", "joint_blocks"))
            n = r1.install_rope_tile_pad(self.model, self.ttnn)
            if n != 2 * n_attn:
                raise RuntimeError(f"expected norm_q and norm_k of all {n_attn} attentions wrapped for the unaligned-rope fix, got {n}")
            conf = r1.Configurator(self.ttnn, self.mesh, self.model)
            conf.apply("bf16_hifi4")                    # also the fp32 time_proj_factor every arm keeps
            self.conf = conf
            self.timings["retarget_counts"] = conf.counts()
            conf.set_kernels(self._kernels_for(self.precision))
            self.timings["precision"] = self.precision
            if self.sdpa_chunks:
                self.log(f"NOTE sdpa chunks q,k {self.sdpa_chunks} on {conf.sdpa_chunks(*self.sdpa_chunks)} attentions")
            self._open_attention()
            self.timings["load_s"] = round(time.perf_counter() - t0, 2)
            t0 = time.perf_counter()
            self._build_vae()
            self.timings["vae_load_s"] = round(time.perf_counter() - t0, 2)
            self.timings["dram_after_load"] = r1.dram_view(self.ttnn, self.mesh)

        def _open_attention(self):
            """Capture every attention's (grid, config) as built; a non-stock arm is applied, a stock one never touches ttnn.transformer (the live path keeps today's objects)."""
            self._attn_stock = cardpics_attn.capture(self.model)
            if not self.attn_arm.is_stock:
                n = cardpics_attn.apply(self.ttnn, self.mesh, self.attn_arm, self._attn_stock)
                self.log(f"NOTE attention arm {self.attn} on {n} attentions")
            self.timings["attn"] = self.attn

        def _kernels_for(self, name):
            """-> the kernel_values of arm `name`; changes nothing. Refuses an arm whose group no module carries: Retarget.set ignores such an attribute, so the arm would measure the control."""
            p, counts = PRECISIONS[name], self.conf.counts()
            if p["mm"] and not any(counts.get(x) for x in MM_ATTRS):
                raise RuntimeError(f"precision {name}: no module carries a matmul config ({counts})")
            if p["sdpa"] and not counts.get(SDPA_ATTR):
                raise RuntimeError(f"precision {name}: no module carries {SDPA_ATTR} ({counts})")
            return kernel_values(self.ttnn, self.mesh.arch(), name)

        def set_precision(self, name):
            """Switch the open engine to arm `name`. A refusal changes nothing; otherwise the held trace is dropped first, so no trace captured under the old arm survives."""
            if name not in PRECISIONS:
                raise ValueError(f"precision must be one of {sorted(PRECISIONS)}, got {name!r}")
            if self.mesh is None or self.conf is None:
                raise RuntimeError("set_precision before open")
            vals = self._kernels_for(name)
            self._drop_trace()
            self.conf.set_kernels(vals)
            self.precision = name
            self.log(f"PRECISION {name}")

        def set_attention(self, spec):
            """Switch the open engine to attention arm `spec`, set_precision's order: a refusal changes nothing; otherwise the held trace is dropped first, so no trace captured under the
            old arm survives."""
            arm = cardpics_attn.parse(spec)
            if self.mesh is None or self._attn_stock is None:
                raise RuntimeError("set_attention before open")
            if self.tp > 1 and not arm.is_stock:
                raise ValueError(f"attention arm {spec!r}: TP=1 only (the full grid and the hook are untested on a 1x{self.tp} mesh)")
            self._drop_trace()
            cardpics_attn.apply(self.ttnn, self.mesh, arm, self._attn_stock)
            self.attn_arm, self.attn = arm, cardpics_attn.label(arm)
            self.log(f"ATTN {self.attn}")

        def _warm_vae_once(self):
            """_warm_vae, skipped when the last warm ran at this latent size: the VAE's kept allocations at that size already exist (class A: the png_md5 of every picture must not change)."""
            hw = getattr(self, "latent_hw", None)
            if self.vae is None or hw is None:
                return self._warm_vae()
            if hw == self._vae_warm_hw:
                self.counters.d["retrace_vae_s"] = 0.0
                return
            self._warm_vae()
            self._vae_warm_hw = hw
            self.counters.d["retrace_vae_s"] = self.timings.get("vae_warm_s")

        def _retrace(self, key, prep):
            """New (n_img, n_ref, L, ids) shape: drop the old trace and constants, upload the ropes and the one-hot BEFORE the capture (a tensor allocated after it may alias trace intermediates),
            warm the VAE at this picture's size (HostPipe.run set latent_hw), then the tracer."""
            import torch
            from models.tt_dit.utils import tensor
            from models.tt_dit.utils.tracing import Tracer
            self._drop_trace()
            self._warm_vae_once()
            n_img, n_ref, L = key[:3]
            self.plan = sh.stream_plan(n_img, n_ref, L)
            host_r = {seg: (prep[f"rope_{seg}_cos"], prep[f"rope_{seg}_sin"]) for seg in ("img", "ref", "txt") if f"rope_{seg}_cos" in prep}
            dev = {seg: tuple(tensor.from_torch(c.unsqueeze(0).unsqueeze(0), device=self.mesh, dtype=getattr(self.ttnn, self.rope_dtype)) for c in cs) for seg, cs in host_r.items()}
            order = [s for s in ("img", "ref", "txt") if s in dev]
            dev["joint"] = tuple(self.ttnn.concat([dev[s][i] for s in order], dim=2) for i in (0, 1))
            self._onehot = tensor.from_torch(torch.tensor(sh.onehot_rows(n_img, n_ref, L), dtype=torch.bfloat16).unsqueeze(0), device=self.mesh)
            self._r = dev
            self.ropes = tuple(t for s in dev.values() for t in s) + (self._onehot,)
            self.tracer = Tracer(self._step, device=self.mesh)
            self.key = key

        def _step(self, *args):
            if self.plan["ref"] is None:
                img, prompt, t_fed, target_fed, zero = args
                ref = None
            else:
                img, ref, prompt, t_fed, target_fed, zero = args
            return self.model.forward(img, ref, prompt, t_fed, target_fed, zero, self._r, self._onehot, self.plan)

        def _host_args(self, prep, k, lat):
            """The traced step's host inputs for step k: latents [, ref], prompt, t_fed, target_fed, zero (the fed values as the CPU transformer sees them: bf16(t * 1000))."""
            import h3_cardpics_r1 as r1
            import torch
            from models.tt_dit.utils import tensor
            ttnn = self.ttnn

            def scal(v):
                return tensor.from_torch(torch.tensor([[r1.fed_timestep(float(v))]], dtype=torch.float32), dtype=ttnn.float32, on_host=True)
            ref = prep.get("image_cond_hidden_states")
            return ([tensor.from_torch(lat, on_host=True)] + ([tensor.from_torch(ref, on_host=True)] if ref is not None else [])
                    + [tensor.from_torch(prep["prompt_embeds"], on_host=True), scal(prep["t_fed"][k]), scal(prep["target_fed"][k]), scal(0.0)])

        def _key(self, prep):
            ref = prep.get("image_cond_hidden_states")
            ids = [prep["img_ids"], prep["txt_ids"]] + ([prep["image_cond_ids"]] if ref is not None else [])
            return (int(prep["latents"].shape[1]), int(ref.shape[1]) if ref is not None else 0, int(prep["prompt_embeds"].shape[1]), host.content_key(*ids))

        def noise(self, prep, k, lat):
            """One traced transformer evaluation at step k on latents `lat` [1, n_img, 128] bf16 (G-STEP feeds the oracle's step input here). -> bf16 [1, n_img, 128]."""
            import torch
            from models.tt_dit.utils import tensor
            ttnn, c = self.ttnn, self.counters
            key, t_all = self._key(prep), time.perf_counter()
            first = key != self.key
            if first:
                self._retrace(key, prep)
            args = self._host_args(prep, k, lat)
            t0 = time.perf_counter()
            out = self.tracer(*args)
            ttnn.synchronize_device(self.mesh)
            dt_exec = time.perf_counter() - t0
            c.add("exec_s", dt_exec)
            if first:
                c.d["capture_s"] = round(dt_exec, 3)            # the first call of a new key: the trace capture plus its first replay
            t0 = time.perf_counter()
            out = tensor.to_torch(out).reshape(1, key[0], 128).to(torch.bfloat16).clone()
            c.add("readback_s", time.perf_counter() - t0)
            c.peak("noise", float(out.float().abs().max()), bool(torch.isfinite(out).all()))
            c.add("steps", 1)
            dt = time.perf_counter() - t_all
            c.add("transformer_s", dt)
            if first:
                c.d["retraced"], c.d["retrace_s"] = True, round(dt, 3)
            return out

        def taps(self, prep, k, lat, red=False):
            """G-BLOCK: one EAGER forward (no trace) with every block output read back. -> (noise bf16 [1, n_img, 128], {tap name: torch tensor}). The trace and its constants are
            dropped first (a tensor allocated eagerly while a trace is held may alias its intermediates); the next noise() retraces."""
            import torch
            from models.tt_dit.utils import tensor
            self._retrace(self._key(prep), prep)
            self.tracer = None                                  # built, never called: nothing captured to release (tt_dit's Tracer captures on its first call)
            got = {}
            dev = [a.to(self.mesh) for a in self._host_args(prep, k, lat)]
            out = self._step_tap(dev, lambda name, t: got.__setitem__(name, tensor.to_torch(t).to(torch.bfloat16).clone()), red)
            self.ttnn.synchronize_device(self.mesh)
            noise = tensor.to_torch(out).reshape(1, int(prep["latents"].shape[1]), 128).to(torch.bfloat16).clone()
            self._drop_trace()
            return noise, got

        def _step_tap(self, dev, tap, red):
            if self.plan["ref"] is None:
                img, prompt, t_fed, target_fed, zero = dev
                ref = None
            else:
                img, ref, prompt, t_fed, target_fed, zero = dev
            return self.model.forward(img, ref, prompt, t_fed, target_fed, zero, self._r, self._onehot, self.plan, tap=tap, red=red)

        def denoise(self, prep):
            """The 16-step loop: noise() per step, the host Euler step, BN de-normalise, unpatchify (host_loop, the arithmetic G-HOST gates). -> host_loop's dict."""
            return host_loop(lambda k, lat: self.noise(prep, k, lat), dict(prep, h=self.latent_hw[0] // 2, w=self.latent_hw[1] // 2))

    class F3TextWorker(host.TextWorker):
        """Client of cardpics_f3worker.py under flux3-venv: everything up to the loop (prompt embeddings of the caption, ref latents cached by content, init noise, sigmas, ropes)."""

        def __init__(self, model_dir, nt=16, log=print, text_memo=0):
            super().__init__(model_dir, python=WORKER_PYTHON, nt=nt, log=log, script=os.path.join(HERE, "cardpics_f3worker.py"), text_memo=text_memo)

        def prep(self, j, tag):
            self.ready()
            req = dict(op="prep", tag=tag, caption_file=j["caption_file"], refs=j["refs"], ref_area=j["ref_area"], seed=j["seed"], w=j["w"], h=j["h"], steps=j["steps"])
            with self.lock:
                self.proc.stdin.write(json.dumps(req) + "\n")
                self.proc.stdin.flush()
                r = self._read()
            if not r.get("ok"):
                raise RuntimeError(f"f3 worker: {r.get('error')}")
            from safetensors.torch import load_file
            t = load_file(r["path"])
            os.unlink(r["path"])
            return t, r

    class F3Prepped:
        def __init__(self, t, info, wait_s):
            self.t, self.text_s, self.ref_s, self.ref_hit, self.wait_s = t, info["text_s"], info["ref_s"], info["ref_hit"], wait_s
            self.L, self.n_img, self.n_ref = info["L"], info["n_img"], info["n_ref"]

    class F3HostPipe:
        """One FLUX 3 picture: the worker's prep, the engine's 16 steps, the card VAE, the PNG and its sidecar. run() returns HostPipe.run's row keys."""

        def __init__(self, model_dir, engine, worker, log=print, card=0):
            self.d, self.worker, self.log, self.card = engine, worker, log, card

        def prep(self, j):
            t0 = time.perf_counter()
            t, r = self.worker.prep(j, tag=j["id"])
            sh.stream_plan(r["n_img"], r["n_ref"], r["L"])               # S > S_MAX refuses here, on the CPU, before the card sees the shape
            return F3Prepped(t, r, round(time.perf_counter() - t0, 3))

        def run(self, j, prepped):
            c = self.d.counters
            c.reset()
            t_job = time.perf_counter()
            self.d.latent_hw = (j["h"] // 8, j["w"] // 8)                 # before denoise: a retrace warms the VAE at this size before the capture
            res = self.d.denoise(prepped.t)
            img = postprocess(self.d.vae_decode(res["z"]))
            pipe_s = time.perf_counter() - t_job
            os.makedirs(os.path.dirname(os.path.abspath(j["out"])), exist_ok=True)
            t0 = time.perf_counter()
            img.save(j["out"])
            save_s = time.perf_counter() - t0
            job_wall = time.perf_counter() - t_job
            sc = serve.sidecar(j, png_md5=serve.md5_file(j["out"]), wall_s=round(job_wall, 1), prompt_md5=serve.prompt_md5(j), ref_md5s=[serve.md5_file(r) for r in j["refs"]],
                               engine=engine_tag(self.card, self.d.precision, self.d.attn))
            open(j["out"][:-4] + ".json", "wb").write(sc)
            d = dict(c.d)
            card_s = d.get("transformer_s", 0.0) + d.get("vae_s", 0.0)
            return dict(id=j["id"], ok=True, out=j["out"], png_md5=json.loads(sc)["png_md5"], shape_label=f"{len(j['refs'])}ref {j['w']}x{j['h']} L{prepped.L}", retraced=d.get("retraced", False),
                        retrace_s=d.get("retrace_s"), precision=self.d.precision, retrace_vae_s=d.get("retrace_vae_s"), capture_s=d.get("capture_s"), text_s=prepped.text_s, ref_s=prepped.ref_s, ref_hit=prepped.ref_hit, prep_wait_s=prepped.wait_s,
                        transformer_s=round(d.get("transformer_s", 0.0), 3), exec_s=round(d.get("exec_s", 0.0), 3), readback_s=round(d.get("readback_s", 0.0), 3),
                        vae_s=round(d.get("vae_s", 0.0), 3), card_s=round(card_s, 3), host_other_s=round(pipe_s - card_s, 3), noise_absmax=d.get("noise_absmax"),
                        noise_nonfinite=d.get("noise_nonfinite"), z_absmax=d.get("z_absmax"), img_absmax=d.get("img_absmax"), img_nonfinite=d.get("img_nonfinite"),
                        save_s=round(save_s, 3), pipe_s=round(pipe_s, 3), job_wall_s=round(job_wall, 3))

    _CLASSES = dict(F3Engine=F3Engine, F3TextWorker=F3TextWorker, F3HostPipe=F3HostPipe, F3Prepped=F3Prepped)
    return _CLASSES


def selftest():
    fails = []

    def chk(label, got, want):
        ok = got == want
        print(f"  {'PASS' if ok else 'FAIL'}  {label}" + ("" if ok else f" (got {got!r} want {want!r})"))
        if not ok:
            fails.append(label)
    chk("engine tag names card, model and the f3 server", engine_tag(1), "blackhole-host-card1 flux3-image-klein transformer traced HiFi4+fp32acc, card VAE (cardpics_serve f3)")
    chk("the control arm's engine tag is the default one", engine_tag(1, CONTROL), engine_tag(1))
    chk("a stock attention arm keeps the engine tag; another is named", (engine_tag(1, CONTROL, "stock") == engine_tag(1), engine_tag(0, "sdpa_hifi2acc", "xa").endswith("fp32acc, attn xa, card VAE (cardpics_serve f3)")), (True, True))
    chk("every precision arm names known kernel specs or None", all(p[g] is None or p[g] in KERNEL_SPECS for p in PRECISIONS.values() for g in ("mm", "sdpa")), True)
    try:
        import cardpics_host as host
    except ImportError:                     # the flux3-venv hostcheck copy carries no h3 tree
        host = None
    if host is not None:
        C = _classes()
        chk("F3Engine is an Engine overriding open/_retrace/_step/denoise, inheriting the VAE and close", (issubclass(C["F3Engine"], host.Engine),
            all(k in vars(C["F3Engine"]) for k in ("open", "_retrace", "_step", "denoise")), any(k in vars(C["F3Engine"]) for k in ("_build_vae", "_warm_vae", "vae_decode", "close", "_drop_trace"))),
            (True, True, False))
        chk("F3TextWorker is a TextWorker overriding prep", (issubclass(C["F3TextWorker"], host.TextWorker), "prep" in vars(C["F3TextWorker"])), (True, True))
    try:
        import torch
    except ImportError:
        torch = None
    if torch is None:
        print("  SKIP  torch sections (torch not importable here)")
    else:
        g = torch.Generator().manual_seed(0)
        lat = torch.randn(1, 6, 128, generator=g).to(torch.bfloat16)
        prep = dict(latents=lat, sigmas=torch.tensor([1.0, 0.5, 0.0]), bn_mean=torch.zeros(1, 128, 1, 1, dtype=torch.bfloat16), bn_std=torch.ones(1, 128, 1, 1, dtype=torch.bfloat16), h=2, w=3)
        r = host_loop(lambda k, x: x, prep)                               # v = x: x1 = x0 + (-0.5) x0, x2 = x1 + (-0.5) x1
        chk("host_loop: 2 steps recorded, z is [1, 32, 4, 6] bf16", (len(r["latents"]), tuple(r["z"].shape), r["z"].dtype), (2, (1, 32, 4, 6), torch.bfloat16))
        chk("host_loop: v = x halves the latent each step", torch.equal(r["final"], ((lat.float() * 0.5).to(torch.bfloat16).float() * 0.5).to(torch.bfloat16)), True)
        x = torch.arange(128 * 6, dtype=torch.float32).reshape(1, 6, 128)
        z = unpack_denorm(x, torch.zeros(1, 128, 1, 1), torch.ones(1, 128, 1, 1), 2, 3)
        im = postprocess(torch.tensor([[[[-1.0, 1.0]], [[0.0, 0.5]], [[2.0, -3.0]]]], dtype=torch.bfloat16))
        chk("postprocess: [-1, 1] -> [0, 255], clamped, round-half-even of 191.25", __import__("numpy").asarray(im).reshape(-1, 3).tolist(), [[0, 128, 255], [255, 191, 0]])
        chk("unpatchify: channel 0's 2x2 patch of token (0,0) lands at pixels (0..1, 0..1)", [float(z[0, 0, i, j]) for i in (0, 1) for j in (0, 1)], [0.0, 1.0, 2.0, 3.0])
    if fails:
        print(f"cardpics_f3host.py selftest FAIL {len(fails)}")
        return 1
    print("cardpics_f3host.py selftest PASS")
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        sys.exit(selftest())
    print(__doc__)
    sys.exit(2)
