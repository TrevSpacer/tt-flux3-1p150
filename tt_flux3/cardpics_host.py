#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""cardpics_host.py -- the host half of the batch-resident FLUX.2 klein card server (R2-R4), and the card-free checks that pin it to the R0 oracle.

  python3 -I cardpics_host.py --selftest                                  torch-free pure checks (the torch/ttnn sections run when those import; on blackhole-host inside the ttm venv they do)
  <ttm venv> python3 cardpics_host.py hostcheck --oracle R0DIR --case ref0|ref1 --prompt-file P [--ref IMG] --out DIR     CPU only: the whole host wiring against the oracle, card replaced by
                                                                          the oracle's own noise predictions; the PNG it writes must equal the oracle PNG
  (the VAE gate and the server are launched through cardpics_serve.py vaegate / serve; this module holds what they drive)

What runs where. The unchanged diffusers Flux2KleinPipeline.__call__ runs on the CPU as the picture's driver (noise from the seeded generator, ids, timesteps and mu from the scheduler, the host
Euler step, BN de-normalise + unpatchify), so every host step is the CPU path's own code. Two attributes are replaced: `transformer` by CardTransformer (four traced steps on the card) and
`vae.decode` by the card VAE. The text encoder (Qwen3-4B, CPU, ~1 s) and the reference VAE encode (CPU, cached by content) run in `prep`, which cardpics_serve.run_server overlaps with the card
running the previous picture.
"""
import argparse
import json
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(os.path.dirname(HERE), "sweetspot"), os.path.dirname(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import cardpics_serve as serve    # noqa: E402
from cardpics_cache import RefCache, content_key    # noqa: E402,F401  (RefCache: the selftest; content_key: the engine's trace key)
import h3_anchor_gen as ag    # noqa: E402
from h3_cardpics_r0 import gate_ok, pcc64    # noqa: E402
from h3_cardpics_r1 import KLEIN, L1_SMALL, TXT, fed_timestep    # noqa: E402

ENGINE_TAG_FMT = "blackhole-host-card{card} flux2-klein-4b transformer traced HiFi4+fp32acc, card VAE (cardpics_serve r2)"


def engine_tag(card: int) -> str:
    return ENGINE_TAG_FMT.format(card=card)


ENGINE_TAG = engine_tag(0)
VAE_PCC_MIN, VAE_RRMSE_MAX = 0.9978, 0.034      # tt_dit tests/models/flux2/test_vae_flux2.py: assert_quality(pcc=0.9978, relative_rmse=0.034)
ROPE_THETA, ROPE_AXES = 2000, [32, 32, 32, 32]     # transformer/config.json rope_theta, axes_dims_rope


# ---- pure helpers ---------------------------------------------------------------------------------------------------------------------------------------------
def rope_tables(ids):
    """(cos, sin) float32 [S, 128] for ids [S, 4] or [1, S, 4]: diffusers' own Flux2PosEmbed, as the transformer's forward applies it."""
    from diffusers.models.transformers.transformer_flux2 import Flux2PosEmbed
    if ids.ndim == 3:
        ids = ids[0]
    return Flux2PosEmbed(theta=ROPE_THETA, axes_dim=ROPE_AXES)(ids)


class Counters:
    def __init__(self):
        self.reset()

    def reset(self):
        self.d = dict(transformer_s=0.0, exec_s=0.0, readback_s=0.0, vae_s=0.0, steps=0, retraced=False, retrace_s=None)

    def add(self, k, v):
        self.d[k] += v

    def peak(self, name, v, finite=True):
        """Largest magnitude seen for `name` this picture, and how many readings were not finite (a corrupted picture says which stage returned the junk)."""
        self.d[name + "_absmax"] = max(self.d.get(name + "_absmax", 0.0), abs(v) if v == v else 0.0)
        self.d[name + "_nonfinite"] = self.d.get(name + "_nonfinite", 0) + (0 if finite else 1)


# ---- the card: transformer (traced) and VAE ---------------------------------------------------------------------------------------------------------------
class GilProbe:
    """Counts the ticks of a spinning thread during a blocking call vs idle: ratio ~1 means the call released the GIL (a prep thread is not slowed by it), ~0 means it held it."""

    def __init__(self):
        self.n, self._stop = 0, False

    def _spin(self):
        while not self._stop:
            self.n += 1

    def _rate(self, fn):
        self.n, self._stop = 0, False
        th = threading.Thread(target=self._spin, daemon=True)
        t0 = time.perf_counter()
        th.start()
        out = fn()
        dt = time.perf_counter() - t0
        self._stop = True
        th.join()
        return out, self.n / dt, dt

    def measure(self, fn):
        _, base, _ = self._rate(lambda: time.sleep(0.3))
        out, during, dt = self._rate(fn)
        return out, dict(idle_ticks_per_s=round(base), during_ticks_per_s=round(during), ratio=round(during / base, 3) if base else None, call_s=round(dt, 3))


def require_081_ttnn():
    """ttnn must come from the side-by-side 0.81.1 install, never from the shipped 0.7.5 H3 stack: r1's guard accepts the container mount /ttm/ only, this one also the host-direct venv."""
    import ttnn
    path = os.path.abspath(ttnn.__file__)
    if "/ttm/" not in path and "/ttm-2610/" not in path:
        raise SystemExit(f"refusing: ttnn imported from {path}, not the side-by-side 0.81.1 install (ttm-2610)")
    return ttnn


class Engine:
    """Owns the mesh, the traced transformer and the card VAE. All device state lives here so close() can undo it in one place."""

    def __init__(self, model_dir, trace_region, vae_attn="default", gil_probe=False, log=print, transformer=True, rope_dtype=None):
        self.model_dir, self.trace_region, self.vae_attn = model_dir, trace_region, vae_attn
        self.rope_dtype = rope_dtype        # None: tt_dit's default, bf16; float32 changes the output, so it stays a measurement until the operator's eye
        self.gil_probe, self.log, self.with_transformer = gil_probe, log, transformer
        self.ttnn = self.mesh = self.model = self.vae = self.tracer = None
        self.key = None
        self.ropes = ()
        self.timings = {}
        self.counters = Counters()

    # -- lifecycle
    def open(self):
        import h3_cardpics_r1 as r1
        t0 = time.perf_counter()
        self.ttnn = require_081_ttnn()
        self.mesh = self.ttnn.open_mesh_device(self.ttnn.MeshShape(1, 1), l1_small_size=L1_SMALL, trace_region_size=self.trace_region)      # set before anything can fail: close() always has the mesh
        self.timings["open_mesh_s"] = round(time.perf_counter() - t0, 2)
        if self.with_transformer:
            r1.apply_attention_patch()
            t0 = time.perf_counter()
            self.model = r1.build_model(self.ttnn, self.mesh, self.model_dir)
            n = r1.install_tp1_addcmul(self.model, self.ttnn, self.mesh, log=lambda m: self.log("NOTE " + m))
            if n != 2 * KLEIN["num_layers"]:
                raise RuntimeError(f"expected {2 * KLEIN['num_layers']} double-block projections rerouted to the factor-1 fused addcmul, got {n}")
            n = r1.install_rope_tile_pad(self.model, self.ttnn)
            if n != 2 * (KLEIN["num_layers"] + KLEIN["num_single_layers"]):
                raise RuntimeError(f"expected norm_q and norm_k of all {KLEIN['num_layers'] + KLEIN['num_single_layers']} attentions wrapped for the unaligned-rope fix, got {n}")
            r1.Configurator(self.ttnn, self.mesh, self.model).apply("bf16_hifi4")
            self.timings["load_s"] = round(time.perf_counter() - t0, 2)
        t0 = time.perf_counter()
        self._build_vae()
        self.timings["vae_load_s"] = round(time.perf_counter() - t0, 2)
        self.timings["dram_after_load"] = r1.dram_view(self.ttnn, self.mesh)

    def rebuild_vae(self, vae_attn):
        """Swap the card VAE for one built with another attention fidelity (the gate compares both inside one claim). The old module's weights are released first."""
        self.vae_attn = vae_attn
        old, self.vae = self.vae, None
        if old is not None:
            old.deallocate_weights()
        self._build_vae()

    def _build_vae(self):
        from safetensors.torch import load_file
        from models.tt_dit.models.vae.vae_flux2 import Flux2VaeDecoder
        from models.tt_dit.parallel.config import Flux2VaeParallelConfig
        import h3_cardpics_r1 as r1
        cfg = json.load(open(os.path.join(self.model_dir, "vae", "config.json")))
        self.vae = Flux2VaeDecoder(out_channels=cfg["out_channels"], block_out_channels=list(cfg["block_out_channels"]), layers_per_block=cfg["layers_per_block"], z_channels=cfg["latent_channels"],
                                   device=self.mesh, parallel_config=Flux2VaeParallelConfig(), ccl_manager=None, use_conv3d=False)
        inc = self.vae.load_torch_state_dict(load_file(os.path.join(self.model_dir, "vae", "diffusion_pytorch_model.safetensors")))
        miss = [k for k in list(getattr(inc, "missing_keys", [])) if not k.startswith(("encoder", "quant_conv"))]
        if miss:
            raise RuntimeError(f"VAE weights: missing {miss[:5]}")
        if self.vae_attn == "hifi4":
            ttnn, hf4 = self.ttnn, self.ttnn.MathFidelity.HiFi4
            sdpa = ttnn.init_device_compute_kernel_config(self.mesh.arch(), math_fidelity=hf4, math_approx_mode=False, fp32_dest_acc_en=True)
            mm = ttnn.init_device_compute_kernel_config(self.mesh.arch(), math_fidelity=hf4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
            n = 0
            for m in r1.iter_modules(self.vae):
                if hasattr(m, "_sdpa_compute_kernel_config"):
                    m._sdpa_compute_kernel_config, m._mm_compute_kernel_config = sdpa, mm
                    n += 1
            self.timings["vae_attn_retargeted"] = n
            if n == 0:
                raise RuntimeError("vae_attn=hifi4 requested but no VaeAttention module found: the knob is not connected")

    def close(self):
        """Release the trace, free the constants, close the mesh. Each step is attempted; the mesh close is last and always attempted if the mesh exists."""
        err = None
        try:
            self._drop_trace()
        except Exception as e:      # noqa: BLE001
            err = e
        mesh, self.mesh = self.mesh, None
        if mesh is not None:
            self.ttnn.close_mesh_device(mesh)
        if err is not None:
            raise err

    # -- transformer
    def _drop_trace(self):
        if self.tracer is not None:
            self.tracer.release_trace()
            self.tracer = None
        for t in self.ropes:
            try:
                self.ttnn.deallocate(t)
            except Exception:       # noqa: BLE001
                pass
        self.ropes, self.key = (), None

    def _retrace(self, key, img_ids, txt_ids):
        """New (token count, ids) shape: release the old trace and constants, build the new ropes BEFORE the capture (a tensor allocated after it may alias trace intermediates)."""
        from models.tt_dit.utils import tensor
        from models.tt_dit.utils.tracing import Tracer
        ttnn = self.ttnn
        self._drop_trace()
        self._warm_vae()

        def rope(ids):
            return tuple(tensor.from_torch(c.unsqueeze(0).unsqueeze(0), device=self.mesh, **({"dtype": getattr(self.ttnn, self.rope_dtype)} if self.rope_dtype else {})) for c in rope_tables(ids))
        srope, prope = rope(img_ids), rope(txt_ids)
        crope = (ttnn.concat([srope[0], prope[0]], dim=2), ttnn.concat([srope[1], prope[1]], dim=2))
        self.ropes = (*srope, *prope, *crope)
        self._srope, self._prope, self._crope, self._S = srope, prope, crope, key[0]
        self.tracer = Tracer(self._step, device=self.mesh)
        self.key = key

    def _warm_vae(self):
        """Run the card VAE once, eagerly, at this picture's latent size BEFORE the transformer trace is captured. Whatever the first decode allocates and keeps (prepared conv weights, masks) then
        exists before the capture; created after it, it can sit where a later trace replay writes its intermediates (measured: every picture after the first came out as saturated junk)."""
        import torch
        hw = getattr(self, "latent_hw", None)
        if self.vae is None or hw is None:
            return
        saved, t0 = dict(self.counters.d), time.perf_counter()
        self.vae_decode(torch.zeros(1, 32, *hw, dtype=torch.bfloat16))
        self.counters.d = saved                      # the warm-up is part of the retrace, not this picture's decode time or extremes
        self.timings["vae_warm_s"] = round(time.perf_counter() - t0, 3)

    def _step(self, spatial, timestep, prompt):
        ep = self.model.context_embedder(prompt)
        return self.model.forward(spatial=spatial, embedded_prompt=ep, timestep=timestep, guidance=None, spatial_rope=self._srope, prompt_rope=self._prope, combined_rope=self._crope,
                                  spatial_sequence_length=self._S, prompt_sequence_length=TXT, compute_prompt_output=False)

    def denoise(self, hidden, t_over_1000, prompt, txt_ids, img_ids):
        """One transformer evaluation. hidden [1, S, 128] bf16, t_over_1000 the bf16 value the pipeline passes (timestep / 1000), prompt [1, 512, 7680] bf16, ids as the pipeline holds them.
        -> bf16 [1, S, 128] (all S tokens; the pipeline slices off the reference tokens)."""
        import torch
        from models.tt_dit.utils import tensor
        ttnn, c = self.ttnn, self.counters
        S = hidden.shape[1]
        key = (S, content_key(img_ids), content_key(txt_ids))
        t_all = time.perf_counter()
        first = key != self.key
        if first:
            self._retrace(key, img_ids, txt_ids)
        args = (tensor.from_torch(hidden, on_host=True), tensor.from_torch(torch.tensor([[fed_timestep(t_over_1000)]], dtype=torch.float32), dtype=ttnn.float32, on_host=True),
                tensor.from_torch(prompt, on_host=True))
        t0 = time.perf_counter()
        if self.gil_probe and not first and "gil_probe" not in self.timings:
            out, self.timings["gil_probe"] = GilProbe().measure(lambda: self.tracer(*args))
        else:
            out = self.tracer(*args)
        ttnn.synchronize_device(self.mesh)
        c.add("exec_s", time.perf_counter() - t0)
        t0 = time.perf_counter()
        noise = tensor.to_torch(out).reshape(1, S, KLEIN["in_channels"]).to(torch.bfloat16).clone()
        c.add("readback_s", time.perf_counter() - t0)
        c.peak("noise", float(noise.float().abs().max()), bool(torch.isfinite(noise).all()))
        c.add("steps", 1)
        dt = time.perf_counter() - t_all
        c.add("transformer_s", dt)
        if first:
            c.d["retraced"], c.d["retrace_s"] = True, round(dt, 3)       # rope build + prep run (compiles new programs) + capture + first execute
        return noise

    # -- VAE
    def vae_decode(self, z, traced=False):
        """z: torch [1, 32, h, w] bf16 NCHW, already BN-de-normalised and unpatchified (what the pipeline hands vae.decode). -> bf16 [1, 3, 8h, 8w]."""
        import torch
        from models.tt_dit.utils import tensor
        t0 = time.perf_counter()
        x = tensor.from_torch(z.permute(0, 2, 3, 1).contiguous(), device=self.mesh)
        out = self.vae.forward(x, traced=True) if traced else self.vae.forward(x)
        self.ttnn.synchronize_device(self.mesh)
        img = tensor.to_torch(out).permute(0, 3, 1, 2).to(torch.bfloat16).contiguous()
        self.counters.add("vae_s", time.perf_counter() - t0)
        self.counters.peak("z", float(z.float().abs().max()), bool(torch.isfinite(z).all()))
        self.counters.peak("img", float(img.float().abs().max()), bool(torch.isfinite(img).all()))
        return img


class CardTransformer:
    """Stands in for Flux2Transformer2DModel inside Flux2KleinPipeline.__call__: the attributes the pipeline reads (dtype, config.in_channels, cache_context) and the call."""

    def __init__(self, denoiser):
        import types
        import torch
        self.d, self.dtype = denoiser, torch.bfloat16
        self.config = types.SimpleNamespace(in_channels=KLEIN["in_channels"])

    def cache_context(self, name):
        import contextlib
        return contextlib.nullcontext()

    def __call__(self, hidden_states, timestep, guidance, encoder_hidden_states, txt_ids, img_ids, joint_attention_kwargs=None, return_dict=False):
        if guidance is not None or return_dict or hidden_states.shape[0] != 1:
            raise ValueError("the card path is the distilled klein call: batch 1, guidance None, return_dict False")
        return (self.d.denoise(hidden_states, float(timestep.reshape(-1)[0]), encoder_hidden_states, txt_ids, img_ids),)


# ---- the host pipeline -------------------------------------------------------------------------------------------------------------------------------------
TEXT_PYTHON = "python3"      # the CPU path's own venv (R0 meta: torch 2.14.1+cpu, diffusers 0.41.0, transformers 5.19.0)


class TextWorker:
    """Client of cardpics_worker.py: a child process under the CPU path's venv that returns prompt embeddings and cached reference latents. Holds no card, so close() may terminate it."""

    def __init__(self, model_dir, python=TEXT_PYTHON, nt=16, log=print, script=None, text_memo=0):
        import subprocess
        import tempfile
        self.log, self.lock = log, threading.Lock()
        base = "/dev/shm" if os.path.isdir("/dev/shm") else None
        self.dir = tempfile.mkdtemp(prefix="h3cp_", dir=base)
        self.proc = subprocess.Popen([python, script or os.path.join(HERE, "cardpics_worker.py"), "--model", model_dir, "--outdir", self.dir, "--nt", str(nt)] + (["--text-memo", str(text_memo)] if text_memo else []), stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, text=True, bufsize=1, env=dict(os.environ, PYTHONPATH="", PYTHONDONTWRITEBYTECODE="1"))
        self.hello = None

    def ready(self):
        """Block until the worker has loaded its models (it starts loading in __init__, so the caller can open the mesh meanwhile). -> the hello dict."""
        if self.hello is None:
            self.hello = self._read()
            self.log(f"TEXTWORKER pid={self.hello['pid']} load_s={self.hello['load_s']} torch={self.hello['torch']} threads={self.hello['threads']}")
        return self.hello

    def _read(self, timeout=None):
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"the text worker exited (rc={self.proc.poll()}) before answering")
            if line.startswith("@@"):
                return json.loads(line[2:])

    def prep(self, j, tag):
        self.ready()
        req = dict(op="prep", tag=tag, prompt=serve.prompt_text(j), refs=j["refs"], ref_area=j["ref_area"])
        with self.lock:
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
            r = self._read()
        if not r.get("ok"):
            raise RuntimeError(f"text worker: {r.get('error')}")
        from safetensors.torch import load_file
        t = load_file(r["path"])
        os.unlink(r["path"])
        return t, r

    def close(self):
        import shutil
        try:
            if self.proc.poll() is None:
                try:
                    self.proc.stdin.write(json.dumps(dict(op="quit")) + "\n")
                    self.proc.stdin.flush()
                    self.proc.wait(timeout=10)
                except Exception:       # noqa: BLE001
                    self.proc.terminate()       # CPU-only process: no mesh to wedge
                    self.proc.wait(timeout=10)
        finally:
            shutil.rmtree(self.dir, ignore_errors=True)


def randn_like_cpu_path(shape, generator=None, device=None, dtype=None, layout=None):
    """diffusers' randn_tensor as torch 2.14.1 (the CPU path) evaluates it: the normal stream is drawn in float32 and cast to bf16. torch 2.7.0 draws bf16 directly, a different stream
    (measured: max |diff| 6.2 against the oracle's init latents); drawing float32 then casting reproduces the oracle bit for bit under both versions."""
    import torch
    x = torch.randn(shape, generator=generator, device=device, dtype=torch.float32)
    return x.to(dtype) if dtype is not None else x


class Prepped:
    def __init__(self, prompt_embeds, refs, ref_latents, text_s, ref_s, ref_hit, wait_s):
        self.prompt_embeds, self.refs, self.ref_latents, self.text_s, self.ref_s, self.ref_hit, self.wait_s = prompt_embeds, refs, ref_latents, text_s, ref_s, ref_hit, wait_s


class HostPipe:
    """Flux2KleinPipeline on the CPU with the card in place of its transformer (and, when the denoiser has vae_decode, of its VAE decode). Text embeddings and reference latents come from
    the TextWorker; everything between them and the PNG is diffusers' own code."""

    def __init__(self, model_dir, denoiser, worker, log=print, dump_z=None, card=0):
        import torch
        import diffusers.pipelines.flux2.pipeline_flux2_klein as pk
        from diffusers import AutoencoderKLFlux2, Flux2KleinPipeline, FlowMatchEulerDiscreteScheduler
        torch.set_num_threads(int(os.environ.get("NT", "4")))
        self.torch, self.d, self.worker, self.log, self.dump_z, self.cur, self.card = torch, denoiser, worker, log, dump_z, None, card
        t0 = time.perf_counter()
        pk.randn_tensor = randn_like_cpu_path
        vae = AutoencoderKLFlux2.from_pretrained(os.path.join(model_dir, "vae"), torch_dtype=torch.bfloat16).eval()
        self.pipe = Flux2KleinPipeline(scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(os.path.join(model_dir, "scheduler")), vae=vae, text_encoder=None, tokenizer=None,
                                       transformer=CardTransformer(denoiser), is_distilled=True)
        self.pipe.set_progress_bar_config(disable=True)
        if hasattr(denoiser, "vae_decode"):
            self.pipe.vae.decode = self._card_decode
        self.load_s = round(time.perf_counter() - t0, 1)
        log(f"HOSTPIPE built in {self.load_s}s (text encoder + ref encode live in the worker), torch {torch.__version__}, threads {torch.get_num_threads()}")

    def _card_decode(self, z, return_dict=False):
        if self.dump_z:       # opt-in: the VAE input of every picture, so a CPU decode of it can split the pixel error into transformer part and VAE part
            from safetensors.torch import save_file
            os.makedirs(self.dump_z, exist_ok=True)
            save_file({"z": z.detach().contiguous()}, os.path.join(self.dump_z, f"{self.cur}.z.safetensors"))
        return (self.d.vae_decode(z),)

    def prep(self, j):
        """Everything for one picture that does not need the card: the prompt embedding and the reference latents (from the worker), the resized reference images (for the pipeline call)."""
        t0 = time.perf_counter()
        t, r = self.worker.prep(j, tag=j["id"])
        wait_s = time.perf_counter() - t0
        refs = ag.prepare_refs(j["refs"], j["ref_area"]) if j["refs"] else []
        rl = (t["ref_latents"], t["ref_ids"]) if refs else None
        return Prepped(t["prompt_embeds"], refs, rl, r["text_s"], r["ref_s"], r["ref_hit"], round(wait_s, 3))

    def run(self, j, prepped):
        """One picture: the pipeline call on the prepped inputs, PNG + sidecar. -> a report row."""
        torch = self.torch
        self.cur = j["id"]
        c = getattr(self.d, "counters", None)
        if c is not None:
            c.reset()
        t_job = time.perf_counter()
        if hasattr(self.d, "vae_decode"):
            self.d.latent_hw = (j["h"] // 8, j["w"] // 8)           # the engine warms its VAE at this size before it captures a new transformer trace
        self.pipe.prepare_image_latents = lambda images, batch_size, generator, device, dtype: prepped.ref_latents      # the worker encoded them (cached by content) from the same preprocessing
        kw = dict(prompt=None, prompt_embeds=prepped.prompt_embeds, height=j["h"], width=j["w"], guidance_scale=j["cfg"], num_inference_steps=j["steps"],
                  generator=torch.Generator("cpu").manual_seed(j["seed"]))
        if prepped.refs:
            kw["image"] = prepped.refs
        img = self.pipe(**kw).images[0]
        pipe_s = time.perf_counter() - t_job
        os.makedirs(os.path.dirname(os.path.abspath(j["out"])), exist_ok=True)
        t0 = time.perf_counter()
        img.save(j["out"])
        save_s = time.perf_counter() - t0
        job_wall = time.perf_counter() - t_job
        sc = serve.sidecar(j, png_md5=serve.md5_file(j["out"]), wall_s=round(job_wall, 1), prompt_md5=serve.prompt_md5(j), ref_md5s=[serve.md5_file(r) for r in j["refs"]], engine=engine_tag(self.card))
        open(j["out"][:-4] + ".json", "wb").write(sc)
        d = dict(c.d) if c is not None else {}
        card_s = d.get("transformer_s", 0.0) + d.get("vae_s", 0.0)
        return dict(id=j["id"], ok=True, out=j["out"], png_md5=json.loads(sc)["png_md5"], shape_label=f"{len(j['refs'])}ref {j['w']}x{j['h']}", retraced=d.get("retraced", False),
                    retrace_s=d.get("retrace_s"), text_s=prepped.text_s, ref_s=prepped.ref_s, ref_hit=prepped.ref_hit, prep_wait_s=prepped.wait_s, transformer_s=round(d.get("transformer_s", 0.0), 3),
                    exec_s=round(d.get("exec_s", 0.0), 3), readback_s=round(d.get("readback_s", 0.0), 3), vae_s=round(d.get("vae_s", 0.0), 3), card_s=round(card_s, 3),
                    host_other_s=round(pipe_s - card_s, 3), noise_absmax=d.get("noise_absmax"), noise_nonfinite=d.get("noise_nonfinite"), z_absmax=d.get("z_absmax"), img_absmax=d.get("img_absmax"),
                    img_nonfinite=d.get("img_nonfinite"), save_s=round(save_s, 3), pipe_s=round(pipe_s, 3), job_wall_s=round(job_wall, 3))


# ---- hostcheck: the host wiring against the R0 oracle, no card ----------------------------------------------------------------------------------------------
class OracleReplay:
    """Denoiser double: answers each denoise() with the oracle's recorded noise_pred for that step and each vae_decode() with the oracle's decode_out, and records what the pipeline fed them.
    Every host step between the worker's tensors and the PNG is therefore checked bit for bit; only the two card computations are stood in for."""

    def __init__(self, ora):
        self.ora, self.n, self.seen, self.decode_in = ora, 0, [], None

    def vae_decode(self, z):
        self.decode_in = z.clone()
        return self.ora.torch("io.safetensors", "decode_out")

    def denoise(self, hidden, t, prompt, txt_ids, img_ids):
        self.seen.append(dict(hidden=hidden.clone(), t=t, prompt=prompt.clone(), txt_ids=txt_ids.clone(), img_ids=img_ids.clone()))
        out = self.ora.torch("io.safetensors", f"s{self.n}/noise_pred")
        self.n += 1
        return out


def cmd_hostcheck(a):
    import torch
    import h3_cardpics_r1 as r1
    ora = r1.Oracle(a.oracle, a.case)
    io = "io.safetensors"
    os.makedirs(a.out, exist_ok=True)
    rep, st = dict(case=a.case, torch=torch.__version__), dict(ok=True)

    def eq(label, got, want):
        same = bool(torch.equal(got, want.to(got.dtype)))
        r = pcc64(want.to(torch.float32).numpy(), got.to(torch.float32).numpy()) if got.shape == want.shape else dict(pcc=None, rrmse=None)
        rep[label] = dict(bit_equal=same, pcc=r["pcc"], rrmse=r["rrmse"], max_abs=float((got.float() - want.float()).abs().max()) if got.shape == want.shape else None)
        print(f"  {'EQUAL' if same else 'DIFF '} {label}: pcc={r['pcc']} rrmse={r['rrmse']}")
        return same
    den = OracleReplay(ora)
    worker = TextWorker(a.model, python=a.text_python, nt=a.text_nt)
    try:
        worker.ready()
        return _hostcheck_body(a, ora, io, rep, st, eq, den, HostPipe(a.model, den, worker))
    finally:
        worker.close()


def _hostcheck_body(a, ora, io, rep, st, eq, den, hp):
    import numpy as np
    import torch
    from PIL import Image
    j = serve.parse_job(dict(prompt_file=a.prompt_file, seed=ora.meta["seed"], out=os.path.join(a.out, f"{a.case}.png"), w=ora.meta["W"], h=ora.meta["H"], steps=ora.meta["steps"],
                             refs=[a.ref] if a.ref else [], ref_area=ora.meta.get("ref_area")))
    t0 = time.perf_counter()
    pr = hp.prep(j)
    rep["prep"] = dict(text_s=pr.text_s, ref_s=pr.ref_s, ref_hit=pr.ref_hit, wall_s=round(time.perf_counter() - t0, 2))
    eq("prompt_embeds_vs_oracle", pr.prompt_embeds, ora.torch(io, "encoder_hidden_states"))
    if j["refs"]:
        pr2 = hp.prep(j)
        rep["prep_again"] = dict(ref_hit=pr2.ref_hit, ref_s=pr2.ref_s, same_latents=bool(torch.equal(pr.ref_latents[0], pr2.ref_latents[0])))
        st["ok"] = st["ok"] and bool(pr2.ref_hit) and rep["prep_again"]["same_latents"]
        print(f"  second prep of the same ref: hit={pr2.ref_hit} ref_s={pr2.ref_s}")
    row = hp.run(j, pr)
    rep["row"] = row
    for n in range(len(den.seen)):
        eq(f"hidden_states_s{n}_vs_oracle", den.seen[n]["hidden"], ora.torch(io, f"s{n}/hidden_states"))
    ts = [fed_timestep(s["t"]) for s in den.seen]
    rep["fed_timesteps"] = dict(got=ts, want=ora.timesteps(), equal=ts == ora.timesteps())
    st["ok"] = st["ok"] and rep["fed_timesteps"]["equal"]
    s0 = den.seen[0]
    ids_img = ora.torch(io, "img_ids") if ora.has(io, "img_ids") else ora.torch(io, "latent_ids")
    eq("img_ids_vs_oracle", s0["img_ids"], ids_img)
    eq("txt_ids_vs_oracle", s0["txt_ids"], ora.torch(io, "txt_ids"))
    if a.case == "ref1":
        eq("ref_latents_in_s0_vs_oracle", s0["hidden"][:, ora.tokens()["img"]:], ora.torch(io, "ref_latents"))
    for name, ids in (("pos_embed_img", s0["img_ids"]), ("pos_embed_txt", s0["txt_ids"])):
        cs = rope_tables(ids)
        for i in (0, 1):
            eq(f"{name}_{i}_vs_oracle", cs[i], ora.torch("stems_s0.safetensors", f"{name}/{i}"))
    eq("decode_in_vs_oracle", den.decode_in, ora.torch(io, "decode_in"))
    z = ora.torch(io, "decode_in")
    with torch.no_grad():
        host_dec = type(hp.pipe.vae).decode(hp.pipe.vae, z, return_dict=False)[0]
    r = pcc64(ora.torch(io, "decode_out").to(torch.float32).numpy(), host_dec.to(torch.float32).numpy())
    rep["info_host_cpu_vae_vs_oracle_decode"] = dict(torch=torch.__version__, pcc=r["pcc"], rrmse=r["rrmse"], identical=bool(torch.equal(host_dec, ora.torch(io, "decode_out"))))
    print(f"  INFO  this process's CPU VAE decode of decode_in vs the oracle decode_out (torch {torch.__version__}, NOT part of the verdict): pcc={r['pcc']} rrmse={r['rrmse']}")
    ref_png = np.array(Image.open(os.path.join(a.oracle, a.case, f"{a.case}.png")).convert("RGB"))
    got_png = np.array(Image.open(j["out"]).convert("RGB"))
    from cardpics_gate import psnr as _psnr
    rep["pixels"] = dict(equal=bool(np.array_equal(ref_png, got_png)), psnr=_psnr(ref_png, got_png), png_md5=row["png_md5"], oracle_png_md5=serve.md5_file(os.path.join(a.oracle, a.case, f"{a.case}.png")))
    print(f"  {'EQUAL' if rep['pixels']['equal'] else 'DIFF '} pixels vs oracle PNG: psnr={rep['pixels']['psnr']}")
    ok = st["ok"] and all(v["bit_equal"] for k, v in rep.items() if isinstance(v, dict) and "bit_equal" in v) and rep["pixels"]["equal"]
    rep["ok"] = ok
    json.dump(rep, open(os.path.join(a.out, f"hostcheck_{a.case}.json"), "w"), indent=1, default=str)
    print(f"HOSTCHECK {a.case} {'OK' if ok else 'DIFFERS'}")
    return 0 if ok else 1


# ---- the VAE gate (card) -----------------------------------------------------------------------------------------------------------------------------------
def vae_gate(engine, oracle_root, cases, out_dir, log=print):
    """Decode the oracle's decode_in on the card and compare with the oracle's decode_out (the CPU VAE on the same latents): PCC/rrmse in float64 against upstream's bar (0.9978 / 0.034), the
    PNG PSNR/SSIM of the two decodes (the 'VAE floor' the pixel bar needs), a wrong-input control that must go red, eager first/steady s/decode, and traced s/decode."""
    import numpy as np
    import torch
    import h3_cardpics_r1 as r1
    from cardpics_gate import psnr, ssim
    from diffusers.image_processor import VaeImageProcessor
    proc = VaeImageProcessor(vae_scale_factor=16)

    def to_u8(t):
        return np.array(proc.postprocess(t.to(torch.float32), output_type="pil")[0].convert("RGB"))
    os.makedirs(out_dir, exist_ok=True)
    res, oras = {}, {c: r1.Oracle(oracle_root, c) for c in cases}
    outs = {}
    for case, ora in oras.items():
        din, want = ora.torch("io.safetensors", "decode_in"), ora.torch("io.safetensors", "decode_out")
        t0 = time.perf_counter()
        got = engine.vae_decode(din)
        first = time.perf_counter() - t0
        t0 = time.perf_counter()
        got2 = engine.vae_decode(din)
        steady = time.perf_counter() - t0
        outs[case] = got
        r = pcc64(want.to(torch.float32).numpy(), got.to(torch.float32).numpy())
        a_u8, b_u8 = to_u8(want), to_u8(got)
        res[case] = dict(pcc=r["pcc"], rrmse=r["rrmse"], scale=r["scale"], gate_ok=gate_ok(r, VAE_PCC_MIN, VAE_RRMSE_MAX), eager_first_s=round(first, 3), eager_steady_s=round(steady, 3),
                         repeat_bit_identical=bool(torch.equal(got, got2)), psnr_db=psnr(a_u8, b_u8), ssim=ssim(a_u8, b_u8), vae_attn=engine.vae_attn)
        log(f"VAEGATE {case} {json.dumps(res[case])}")
    cs = list(oras)
    if len(cs) >= 2:
        wrong = pcc64(oras[cs[0]].torch("io.safetensors", "decode_out").to(torch.float32).numpy(), outs[cs[1]].to(torch.float32).numpy())
        res["control_wrong_input"] = dict(pcc=wrong["pcc"], rrmse=wrong["rrmse"], red=not gate_ok(wrong, VAE_PCC_MIN, VAE_RRMSE_MAX))
        log(f"VAEGATE control (case {cs[1]}'s decode vs case {cs[0]}'s oracle) {json.dumps(res['control_wrong_input'])}")
    res["control_identity"] = pcc64(*[oras[cs[0]].torch("io.safetensors", "decode_out").to(torch.float32).numpy()] * 2)       # the comparator on a tensor against itself: must read exactly (1, 0)
    ident = res["control_identity"]
    res["ok"] = all(res[c]["gate_ok"] for c in cs) and res.get("control_wrong_input", dict(red=False))["red"] and ident["pcc"] == 1.0 and ident["rrmse"] == 0.0
    json.dump(res, open(os.path.join(out_dir, f"vaegate_{engine.vae_attn}.json"), "w"), indent=1, default=str)
    return res


def vae_traced_timing(engine, oracle_root, case, out_dir, log=print):
    """Traced VAE decode of one oracle latent: first call (prep run + capture), replay seconds, and whether the replay equals the eager decode of the same input bit for bit. Runs after every eager
    number is recorded; a failure is a result (the trace region or an op may not capture), not a stop."""
    import torch
    import h3_cardpics_r1 as r1
    din = r1.Oracle(oracle_root, case).torch("io.safetensors", "decode_in")
    res = dict(vae_attn=engine.vae_attn, case=case)
    try:
        eager = engine.vae_decode(din)
        t0 = time.perf_counter()
        engine.vae_decode(din, traced=True)
        res["traced_first_s"] = round(time.perf_counter() - t0, 3)
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            tr = engine.vae_decode(din, traced=True)
            times.append(round(time.perf_counter() - t0, 3))
        res["traced_replay_s"], res["traced_equals_eager"] = times, bool(torch.equal(tr, eager))
    except Exception as e:      # noqa: BLE001
        res["traced_error"] = f"{type(e).__name__}: {str(e)[:300]}"
    log(f"VAETRACED {json.dumps(res)}")
    json.dump(res, open(os.path.join(out_dir, "vae_traced.json"), "w"), indent=1)
    return res


# ---- selftest ---------------------------------------------------------------------------------------------------------------------------------------------
def selftest():
    fails = []

    def chk(label, got, want):
        ok = got == want
        print(f"  {'PASS' if ok else 'FAIL'}  {label}" + ("" if ok else f" (got {got!r} want {want!r})"))
        if not ok:
            fails.append(label)
    c = RefCache(cap=2)
    calls = []
    v1, h1 = c.get_or_compute("a", lambda: calls.append(1) or "A")
    v2, h2 = c.get_or_compute("a", lambda: calls.append(1) or "A2")
    c.get_or_compute("b", lambda: "B")
    c.get_or_compute("c", lambda: "C")
    chk("RefCache: miss then hit, computed once", (v1, h1, v2, h2, len(calls)), ("A", False, "A", True, 1))
    chk("RefCache: bounded (cap 2 after 3 keys), counts", (len(c.d), c.hits, c.misses), (2, 1, 3))
    chk("fed_timestep is bf16(t*1000): 0.96484375 -> 964.0", fed_timestep(0.96484375), 964.0)
    try:
        import numpy as np
    except ImportError:
        np = None
    if np is not None:
        a, b = np.zeros((2, 3), np.float32), np.zeros((2, 3), np.float32)
        b[0, 0] = 1
        chk("content_key: stable, sees one changed element, sees dtype", (content_key(a) == content_key(a.copy()), content_key(a) != content_key(b), content_key(a) != content_key(a.astype(np.float64))), (True, True, True))
        chk("content_key: the extra string is part of the key", content_key(a, extra="1") != content_key(a, extra="2"), True)
    else:
        print("  SKIP  content_key (numpy not importable here)")
    g = GilProbe()
    _, info = g.measure(lambda: time.sleep(0.3))
    chk("GilProbe: a sleeping call leaves the spinner its rate (ratio > 0.5)", info["ratio"] is not None and info["ratio"] > 0.5, True)
    _, info = g.measure(lambda: sum(i * i for i in range(3_000_000)))
    chk("GilProbe: a pure-Python busy call starves the spinner (ratio < 0.8)", info["ratio"] is not None and info["ratio"] < 0.8, True)
    try:
        import torch
        have_torch = True
    except ImportError:
        have_torch = False
    if have_torch:
        class Den:
            def denoise(self, hidden, t, prompt, txt_ids, img_ids):
                self.seen = (tuple(hidden.shape), t, tuple(prompt.shape))
                return hidden + 1
        d = Den()
        ct = CardTransformer(d)
        h = torch.zeros(1, 6, 128, dtype=torch.bfloat16)
        out = ct(hidden_states=h, timestep=torch.tensor([0.96484375], dtype=torch.bfloat16), guidance=None, encoder_hidden_states=torch.zeros(1, 512, 7680, dtype=torch.bfloat16),
                 txt_ids=torch.zeros(1, 512, 4), img_ids=torch.zeros(1, 6, 4), joint_attention_kwargs=None, return_dict=False)
        chk("CardTransformer: returns a 1-tuple, hands over the unscaled timestep", (len(out), d.seen), (1, ((1, 6, 128), 0.96484375, (1, 512, 7680))))
        chk("CardTransformer: dtype and config the pipeline reads", (ct.dtype, ct.config.in_channels), (torch.bfloat16, 128))
        refused = False
        try:
            ct(hidden_states=h, timestep=torch.tensor([1.0]), guidance=torch.tensor([4.0]), encoder_hidden_states=None, txt_ids=None, img_ids=None, return_dict=False)
        except ValueError:
            refused = True
        chk("CardTransformer: refuses a guidance call (the klein card path has none)", refused, True)
        img = torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4)
        chk("content_key (torch): equal tensors agree, a view of different data differs", (content_key(img) == content_key(img.clone()), content_key(img) != content_key(img + 1)), (True, True))
        g1, g2 = torch.Generator("cpu").manual_seed(7), torch.Generator("cpu").manual_seed(7)
        want = torch.randn((1, 64, 8), generator=g1, dtype=torch.float32).to(torch.bfloat16)
        chk("randn_like_cpu_path: float32 stream cast to the requested dtype", (torch.equal(randn_like_cpu_path((1, 64, 8), generator=g2, device="cpu", dtype=torch.bfloat16), want),
                                                                               randn_like_cpu_path((2, 2), generator=torch.Generator("cpu").manual_seed(1), dtype=torch.bfloat16).dtype), (True, torch.bfloat16))
    else:
        print("  SKIP  torch sections (torch not importable here; they run inside the ttm venv on blackhole-host)")
    if fails:
        print(f"cardpics_host.py selftest FAIL {len(fails)}")
        return 1
    print("cardpics_host.py selftest PASS")
    return 0


def main(argv):
    if argv == ["--selftest"]:
        return selftest()
    p = argparse.ArgumentParser(prog="cardpics_host.py")
    sub = p.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hostcheck")
    h.add_argument("--oracle", required=True)
    h.add_argument("--case", choices=["ref0", "ref1"], required=True)
    h.add_argument("--prompt-file", required=True)
    h.add_argument("--ref")
    h.add_argument("--out", required=True)
    h.add_argument("--model", default=os.environ.get("H3CP_MODEL", "./models/flux-2-klein-4b"))
    h.add_argument("--text-python", default=TEXT_PYTHON)
    h.add_argument("--text-nt", type=int, default=16)
    a = p.parse_args(argv)
    return cmd_hostcheck(a)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
