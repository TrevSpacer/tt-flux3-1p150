#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""h3_cardpics_r1.py -- R1 of the FLUX.2 klein 4B card port: upstream tt_dit's Flux2Transformer (ttnn 0.81.1) on ONE P150, gated against R0's oracle tensors.

  python3 h3_cardpics_r1.py --selftest                         card-free; the torch / ttnn / oracle sections run only where those import
  <blackhole-host-ttnn075:torch, PYTHONPATH = /ttm venv site-packages + /ttm/src-v0.81.1>:
  python3 h3_cardpics_r1.py smoke                              open mesh (1,1), one tiny op, DRAM view, close      (needs a claimed card)
  python3 h3_cardpics_r1.py run --configs C,... --cases ref0,ref1 --out D   per-block diagnostics, traced step gates, timing, 4-step run (needs a claimed card)
  <flux venv, host CPU, nice, under the cpu lock>:
  python3 h3_cardpics_r1.py decode --latents L.npy --case-dir R0/oracle/ref0 --out P.png     VAE decode of the card's final latents (also --control)
  python3 h3_cardpics_r1.py compare --a CPU.png --b CARD.png --jpg SIDE.jpg                  PSNR / SSIM and a side-by-side JPEG
  python3 h3_cardpics_r1.py table OUT_DIR                      markdown table from every result.json under OUT_DIR

Model: black-forest-labs klein 4B shape (5 double / 20 single blocks, 24 heads x 128, width 3072, prompt width 7680) on tt_dit's Flux2Transformer with the guidance embedder removed, mesh (1,1),
no fabric (CCLManager issues no collective at factor 1), real checkpoint weights. The ONE step function is traced (tt_dit.utils.tracing.Tracer); per-block diagnostics wrap the SAME block.forward
methods of the SAME model object for one eager pass, so there is no second implementation of the forward to drift.
Comparator: h3_cardpics_r0.pcc64 (float64: PCC, best-fit scale, post-scale residual, rrmse = RMSE/std(ref), the definition of tt_dit's assert_quality).
"""
import argparse
import glob
import json
import math
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)                      # `python3 -I` drops the script directory; R0 holds the one comparator
from h3_cardpics_r0 import gate_ok, md5_file, pcc64    # noqa: E402

KLEIN = dict(in_channels=128, num_layers=5, num_single_layers=20, attention_head_dim=128, num_attention_heads=24, joint_attention_dim=7680, out_channels=128)
DIM = KLEIN["attention_head_dim"] * KLEIN["num_attention_heads"]       # 3072
TXT = 512
STEP_PCC_MIN, STEP_RRMSE_MAX = 0.996, 0.09     # tt_dit tests/models/flux2/test_transformer_flux2.py: assert_quality(pcc=0.996, relative_rmse=0.09)
BLOCK_PCC_FLAG = 0.998                         # per-block diagnostic, not a gate
L1_SMALL = 65536                               # tests/models/flux2/device_params.py L1_SMALL_SIZE
TRACE_REGION = 31_000_000                      # same file, TRACE_REGION_SIZE (1024^2 + 512 tokens); a larger shape may need more: --trace-region
EULER_STEPS = 4
# the two host-side compile refusals a too-large blocking produces (measured: the first with the heuristic blocking, the second a few candidates later)
L1_OVERFLOW_MESSAGES = ("beyond max L1", "clash with L1 buffers")
FIDELITY_ATTRS = ("compute_config", "mm_compute_kernel_config", "ff_compute_kernel_config", "sdpa_compute_kernel_config")
# the layout of the fused time_mod output, mirrored from transformer_flux2._TIME_MOD_SOURCES (the ttnn selftest section asserts they are equal): (stem, chunks, indices of the `scale` chunks)
TIME_MOD_LAYOUT = (("img", 6, (1, 4)), ("txt", 6, (1, 4)), ("single", 3, (1,)), ("norm_out", 2, (0,)))
CONFIGS = {
    "bf16_hifi2": dict(fidelity="hifi2", tp32=False, about="upstream defaults: bf16 weights, HiFi2 (SDPA fp32-acc off), bf16 time_proj_factor"),
    "bf16_hifi2_tp32": dict(fidelity="hifi2", tp32=True, about="upstream defaults + float32 time_proj_factor (isolates the timestep-phase term)"),
    "bf16_hifi4": dict(fidelity="hifi4", tp32=True, about="best-quality control: HiFi4 + fp32 accumulate everywhere incl. SDPA, no approx, float32 time_proj_factor"),
}


# ---- pure core (numpy only) ---------------------------------------------------------------------------------------------------------------------------------
def bf16_round(x):
    """float32 -> the nearest bfloat16 (ties to even), returned as float32. The transformer rounds its timestep through bf16 twice (see fed_timestep)."""
    import numpy as np
    a = np.array(x, np.float32)
    u = a.reshape(-1).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.astype(np.uint32).view(np.float32).reshape(a.shape)


def fed_timestep(t_fed: float) -> float:
    """The value the CPU transformer's time embedding sees. The pipeline hands it t/1000 in bf16 (meta.timestep_fed_to_transformer); diffusers' transformer then does
    `timestep.to(bf16) * 1000` in bf16, so the value is bf16(t_fed * 1000): 964.0 at step 1, not 965.8. tt_dit takes the already-scaled float32."""
    import numpy as np
    return float(bf16_round(np.float32(t_fed) * np.float32(1000.0)))


def single_to_upstream(x, n_txt: int = TXT):
    """diffusers klein's single stream is [txt | img]; tt_dit's is [spatial | prompt]. Permute an oracle tensor [B, n_txt + S, D] to tt_dit's order."""
    import numpy as np
    return np.concatenate([x[:, n_txt:], x[:, :n_txt]], axis=1)


def expected_mod_chunks(raw: dict) -> dict:
    """The oracle's modulation stems are diffusers' raw linear outputs; tt_dit's fused time_mod folds the consumers' `+1` into each scale chunk. -> {stem: float64 [chunks, DIM]} in tt_dit's form."""
    import numpy as np
    out = {}
    for name, n, scale_idx in TIME_MOD_LAYOUT:
        if name not in raw:
            continue
        v = np.asarray(raw[name], np.float64).reshape(-1)
        if v.size != n * DIM:
            raise ValueError(f"modulation stem {name}: {v.size} values, want {n * DIM}")
        ch = v.reshape(n, DIM).copy()
        for i in scale_idx:
            ch[i] += 1.0
        out[name] = ch
    return out


def block_keys(n_double: int = KLEIN["num_layers"], n_single: int = KLEIN["num_single_layers"]) -> list:
    """Every diagnostic key in execution order."""
    ks = ["time_embed", "mod_img", "mod_txt", "mod_single", "context_embedder", "x_embedder"]
    for i in range(n_double):
        ks += [f"double{i}/img", f"double{i}/txt"]
    ks += [f"single{i}" for i in range(n_single)]
    return ks + ["norm_out", "proj_out"]


def locate(rows: list, flag: float = BLOCK_PCC_FLAG) -> dict:
    """rows = [{key, pcc, ...}] in execution order. Where the error enters: every key under `flag`, the lowest PCC, and the block whose PCC drops most from the previous main-chain entry
    (double*/img then single*; the chain is what carries error forward, the txt stream is reported but not chained)."""
    def val(r):
        return -math.inf if r["pcc"] != r["pcc"] else r["pcc"]
    flagged = [r["key"] for r in rows if not val(r) >= flag]
    out = dict(n=len(rows), flagged=flagged, first_flagged=flagged[0] if flagged else None)
    if rows:
        w = min(rows, key=val)
        out["lowest"] = dict(key=w["key"], pcc=w["pcc"])
    chain = [r for r in rows if r["key"].endswith("/img") or r["key"].startswith("single")]
    drops = [(chain[i]["key"], (1 - val(chain[i])) - (1 - val(chain[i - 1]))) for i in range(1, len(chain))]
    if drops:
        k, d = max(drops, key=lambda kd: kd[1])
        out["largest_drop"] = dict(key=k, delta_1_minus_pcc=d)
    return out


def step_verdict(vs_bf16: dict, vs_fp32=None) -> dict:
    return dict(ok=gate_ok(vs_bf16, STEP_PCC_MIN, STEP_RRMSE_MAX), vs_bf16=vs_bf16, vs_fp32=vs_fp32)


def comparator_controls(a, b) -> dict:
    """Prove the gate can go red, in the same invocation as the real arm. `a` is an oracle noise_pred slice [S,128], `b` another step's slice of the same shape.
    identity must read exactly (1, 1, 0); the other two must FAIL the step gate: an adjacent step's prediction, and the right values in reversed token order."""
    import numpy as np
    ident = pcc64(a, a)
    adj, rev = pcc64(a, b), pcc64(a, np.asarray(a)[::-1])
    return dict(identity=ident, identity_exact=(ident["pcc"], ident["scale"], ident["resid"]) == (1.0, 1.0, 0.0), adjacent_step=adj, adjacent_red=not gate_ok(adj, STEP_PCC_MIN, STEP_RRMSE_MAX),
                token_reversed=rev, reversed_red=not gate_ok(rev, STEP_PCC_MIN, STEP_RRMSE_MAX))


def patch_source(src: str) -> str:
    """Upstream Attention.forward, at sp=1, asserts `sequence_1_length == spatial.shape[1]` with `spatial` unbound on that path (UnboundLocalError). q is [1, H, M, D] and M is
    the length the assert means, on the double path (spatial) and the single path (spatial + prompt) alike."""
    old, new = "sequence_1_length == spatial.shape[1]", "sequence_1_length == q.shape[2]"
    if src.count(old) != 1:
        raise ValueError(f"attention patch: expected exactly one `{old}`, found {src.count(old)} (upstream changed; re-read it)")
    return src.replace(old, new)


def iter_modules(root):
    yield root
    for _, c in root.named_children():
        yield from iter_modules(c)


def shrink_candidates(mb: int, kb: int, nb: int, sbh: int, sbw: int, n_t: int, limit: int = 40) -> list:
    """(M_block, K_block, N_block) tuples from the given blocking downward, ordered by estimated L1 footprint in tiles, largest first:
    double-buffered in0 + in1, plus the output and the two addcmul operands (residual, gate). M is a multiple of sbh, N a multiple of sbw that divides n_t, K in {kb, kb/2, kb/4}."""
    ms = [m for m in range(mb, 0, -1) if m % sbh == 0]
    ns = [n for n in range(nb, 0, -1) if n % sbw == 0 and n_t % n == 0]
    ks = [k for k in (kb, kb // 2, kb // 4) if k >= 1]
    cands = [(m, k, n) for m in ms for k in ks for n in ns]
    cands.sort(key=lambda c: (-(2 * (c[0] * c[1] + c[1] * c[2]) + 3 * c[0] * c[2]), -c[1]))
    return cands[:limit]


def install_tp1_addcmul(model, ttnn=None, mesh=None, log=None) -> int:
    """Upstream's double-block attention hands its gated residual to `to_out(x, addcmul_a=, addcmul_b=, parallel_config=...)`, and Linear refuses that at tensor-parallel factor 1
    ("fused addcmul needs the all-gather-matmul path"). The same Attention class carries the factor-1 form, `_to_out_fused_addcmul(..., parallel_config=None, tp_axis=None)`, which runs
    dit_minimal_matmul_addcmul_fused: residual + (x @ W + b) * gate in one op. Route every to_out / to_add_out call that carries an addcmul through it; calls without one are untouched.
    The heuristic blocking for a 1-device (M, 3072, 3072) overflows L1 once the residual and gate buffers are added (measured: 2086016 B vs 1572864 B), so with `ttnn` given the routed call walks
    shrink_candidates() on that L1 error, per shape, and keeps the first blocking that compiles. Returns how many projections were rerouted (10 for klein: 5 double blocks x spatial and prompt)."""
    chosen = {}
    n = 0
    for attn in iter_modules(model):
        if not hasattr(attn, "_to_out_fused_addcmul"):
            continue
        for name in ("to_out", "to_add_out"):
            lin = getattr(attn, name, None)
            if lin is None or not hasattr(lin, "forward") or type(lin).__name__ == "UnregisteredModule":
                continue

            def routed(x, addcmul_a=None, addcmul_b=None, __orig=lin.forward, __attn=attn, __lin=lin, **kw):
                if addcmul_a is None:
                    return __orig(x, **kw)
                if ttnn is None:
                    return __attn._to_out_fused_addcmul(x, addcmul_a, addcmul_b, __lin, None, None)
                return fused_with_fallback(ttnn, mesh, __attn, __lin, x, addcmul_a, addcmul_b, chosen, log)
            lin.forward = routed
            n += 1
    return n


def install_rope_tile_pad(model, ttnn) -> int:
    """tt_dit's fused per-head RMSNorm + RoPE (`dit_fused_distributed_rmsnorm`) reads its cos/sin tables by the within-batch tile row; when the row count is not a multiple of 32 the last partial tile
    comes back with the wrong rows' rotation (measured R-CARDPICS-PROBE-2: coast S=5782, rows 5760..5781 of q and k carry table rows 0..21; trim 5760 and pad 5792 are exact) and the op refuses
    tables of any other length (TT_FATAL cos_shape[2] == shape[2]). A picture with reference images has S = img + refs, unaligned unless the refs happen to fill whole tiles, and the single blocks'
    S + 512 inherits it. So pad x and both tables with zero rows to the next tile around the op and slice the result back to the caller's rows; zero rows normalise to zero and are cut away.
    Aligned shapes (every picture without references) take the original path unchanged: same objects in, no extra op. Wraps norm_q and norm_k of every attention; returns how many it wrapped."""
    n = 0
    for attn in iter_modules(model):
        for name in ("norm_q", "norm_k"):
            nrm = getattr(attn, name, None)
            if nrm is None or not hasattr(nrm, "forward") or type(nrm).__name__ == "UnregisteredModule" or getattr(nrm, "_rope_tile_pad", False):
                continue

            def padded(x, *a, rope_cos=None, rope_sin=None, __orig=nrm.forward, **kw):
                s = x.shape[-2]
                extra = -s % 32
                if rope_cos is None or extra == 0:
                    return __orig(x, *a, rope_cos=rope_cos, rope_sin=rope_sin, **kw)
                if rope_cos.shape[-2] != s or rope_sin.shape[-2] != s:
                    raise ValueError(f"rope table rows {rope_cos.shape[-2]}/{rope_sin.shape[-2]} differ from the input's {s}")

                def rows(t):
                    return ttnn.pad(t, [(0, 0)] * (len(t.shape) - 2) + [(0, extra), (0, 0)], value=0)
                px, pc, ps = rows(x), rows(rope_cos), rows(rope_sin)
                out = __orig(px, *a, rope_cos=pc, rope_sin=ps, **kw)
                shp = list(out.shape)
                return ttnn.slice(out, [0] * len(shp), [*shp[:-2], s, shp[-1]])           # no deallocate: the slice may alias `out`'s buffer (freeing it by hand segfaulted); references drop on return
            nrm.forward = padded
            nrm._rope_tile_pad = True
            n += 1
    return n


def fused_with_fallback(ttnn, mesh, attn, lin, x, residual, gate, chosen: dict, log=None):
    from models.tt_dit.utils.matmul import get_matmul_config, get_matmul_core_grid
    weight = lin.weight.data
    bias = lin.bias.data if lin.bias is not None else None
    M, K, N = x.padded_shape[-2], x.padded_shape[-1], weight.padded_shape[-1]
    grid = get_matmul_core_grid(mesh)
    base = get_matmul_config(M, K, N, grid, use_heuristic=True, num_k_shards=attn.parallel_config.tensor_parallel.factor)
    key = (M, K, N)
    cands = [chosen[key]] if key in chosen else shrink_candidates(base.M_block_size, base.K_block_size, base.N_block_size, base.subblock_h, base.subblock_w, N // 32)
    err = None
    for (mb, kb, nb) in cands:
        cfg = ttnn.MinimalMatmulConfig(M_block_size=mb, K_block_size=kb, N_block_size=nb, subblock_h=base.subblock_h, subblock_w=base.subblock_w, compute_with_storage_grid_size=grid)
        try:
            out = ttnn.experimental.dit_minimal_matmul_addcmul_fused(x, weight, 1.0, residual, gate, bias_tensor=bias, config=cfg, compute_kernel_config=attn.mm_compute_kernel_config)
        except RuntimeError as e:
            if not any(m in str(e) for m in L1_OVERFLOW_MESSAGES):
                raise
            err = e
            continue
        if key not in chosen:
            chosen[key] = (mb, kb, nb)
            if log:
                log(f"fused addcmul blocking for (M,K,N)={key}: M{mb} K{kb} N{nb} (heuristic was M{base.M_block_size} K{base.K_block_size} N{base.N_block_size})")
        return out
    raise RuntimeError(f"no blocking in the shrink list fits L1 for (M,K,N)={key}: last error {err}")


class Retarget:
    """Swap a named attribute on every module that has it (compute configs), remembering the originals so the default config can be restored exactly."""

    def __init__(self, root, attrs):
        self.sites = [(m, a) for m in iter_modules(root) for a in attrs if hasattr(m, a)]
        self.orig = [getattr(m, a) for m, a in self.sites]

    def counts(self) -> dict:
        c = {}
        for _, a in self.sites:
            c[a] = c.get(a, 0) + 1
        return c

    def set(self, values) -> None:
        """values = {attr: value}; None restores the originals."""
        for (m, a), o in zip(self.sites, self.orig):
            setattr(m, a, o if values is None else values.get(a, o))


def euler_step_check(sigmas: list, step: int) -> tuple:
    return float(sigmas[step]), float(sigmas[step + 1])


def psnr(a, b):
    """uint8 images -> dB, None when identical."""
    import numpy as np
    mse = float(np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2))
    return None if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)


def _box(a, w):
    import numpy as np
    c = np.cumsum(np.cumsum(np.pad(a, ((1, 0), (1, 0))), 0), 1)
    return (c[w:, w:] - c[:-w, w:] - c[w:, :-w] + c[:-w, :-w]) / (w * w)


def ssim(a, b, w: int = 7) -> float:
    """Mean SSIM over uint8 [H, W, C]: uniform 7x7 window, sample covariance, K1 0.01, K2 0.03, range 255, mean over channels and windows (skimage's default recipe)."""
    import numpy as np
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    c1, c2, n = (0.01 * 255) ** 2, (0.03 * 255) ** 2, w * w
    vals = []
    for ch in range(a.shape[2]):
        x, y = a[..., ch], b[..., ch]
        mx, my = _box(x, w), _box(y, w)
        sxx, syy, sxy = (_box(x * x, w) - mx * mx) * n / (n - 1), (_box(y * y, w) - my * my) * n / (n - 1), (_box(x * y, w) - mx * my) * n / (n - 1)
        vals.append(float(np.mean(((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2)))))
    return float(np.mean(vals))


# ---- oracle access and host-side math (torch, imported inside) ------------------------------------------------------------------------------------------------
class Oracle:
    """One R0 case directory (ref0 or ref1): lazy safetensors reads, everything returned as float32 numpy unless asked for the stored torch tensor."""

    def __init__(self, root: str, case: str):
        self.dir = os.path.join(root, case)
        self.case = case
        self.meta = json.load(open(os.path.join(self.dir, "meta.json")))
        self._h = {}

    def _open(self, fname):
        if fname not in self._h:
            from safetensors import safe_open
            self._h[fname] = safe_open(os.path.join(self.dir, fname), framework="pt")
        return self._h[fname]

    def has(self, fname, key) -> bool:
        return os.path.isfile(os.path.join(self.dir, fname)) and key in self._open(fname).keys()

    def torch(self, fname, key):
        return self._open(fname).get_tensor(key)

    def np32(self, fname, key):
        return self.torch(fname, key).to(__import__("torch").float32).numpy()

    def tokens(self) -> dict:
        return self.meta["tokens_measured"]

    def timesteps(self) -> list:
        return [fed_timestep(t[0]) for t in self.meta["timestep_fed_to_transformer"]]

    def ref(self, key: str, step: int, fp32: bool = False):
        """The oracle tensor for a diagnostic key, in the card's layout (float32 / float64 numpy), or None when R0 did not keep it."""
        pre = "fp32_" if fp32 else ""
        if key in ("mod_img", "mod_txt", "mod_single"):
            stem, sname = key[4:], {"img": "double_stream_modulation_img", "txt": "double_stream_modulation_txt", "single": "single_stream_modulation"}[key[4:]]
            if step != 0 or not self.has(f"{pre}stems_s0.safetensors", sname):
                return None
            return expected_mod_chunks({stem: self.np32(f"{pre}stems_s0.safetensors", sname)})[stem]
        if key in ("time_embed", "context_embedder", "x_embedder", "norm_out", "proj_out"):
            sname = "time_guidance_embed" if key == "time_embed" else key
            return self.np32(f"{pre}stems_s0.safetensors", sname) if step == 0 and self.has(f"{pre}stems_s0.safetensors", sname) else None
        fname = f"{pre}blocks_s{step}.safetensors"
        if not self.has(fname, key):
            return None
        x = self.np32(fname, key)
        if key.startswith("single"):
            return x[:, TXT:] if int(key[6:]) == KLEIN["num_single_layers"] - 1 else single_to_upstream(x)
        return x


def euler_step(sample, noise, sigma: float, sigma_next: float):
    """FlowMatchEulerDiscreteScheduler.step (diffusers 0.41), non-stochastic branch, as the pipeline runs it: sample upcast to float32, dt = sigma_next - sigma a float32 0-d tensor, `dt * model_output`
    stays bf16 (a 0-d tensor does not promote a bf16 tensor), the sum is float32, the result is cast back to the model output's dtype. Gated bit-identical against the oracle in the selftest."""
    import torch
    dt = torch.tensor(sigma_next, dtype=torch.float32) - torch.tensor(sigma, dtype=torch.float32)
    return (sample.to(torch.float32) + dt * noise).to(noise.dtype)


def to_np(t):
    """ttnn tensor -> float32 numpy (single-device mesh)."""
    import torch
    from models.tt_dit.utils import tensor
    return tensor.to_torch(t).to(torch.float32).numpy()


# ---- device side (ttnn, imported inside) --------------------------------------------------------------------------------------------------------------------
def require_ttm_ttnn():
    import ttnn
    if "/ttm/" not in os.path.abspath(ttnn.__file__):
        raise SystemExit(f"refusing: ttnn imported from {ttnn.__file__}, not the side-by-side 0.81.1 install (PYTHONPATH must put /ttm/venv/lib/python3.10/site-packages first)")
    return ttnn


def apply_attention_patch() -> None:
    import __future__
    import inspect
    import textwrap
    from models.tt_dit.blocks import attention_opt as ao
    code = compile(patch_source(textwrap.dedent(inspect.getsource(ao.Attention.forward))), "<attention_opt.Attention.forward, sp=1 assert patched>", "exec",
                   flags=__future__.annotations.compiler_flag, dont_inherit=True)
    ns = dict(ao.__dict__)
    exec(code, ns)                                  # noqa: S102  the patched upstream function, compiled from upstream's own source
    ao.Attention.forward = ns["forward"]


def dram_view(ttnn, mesh) -> dict:
    """Whole-device DRAM numbers in MiB (per-bank figure x banks), as tt_dit's own dram_probe reads them. Memory is a report column, never a reason to stop a run."""
    try:
        v = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
        mib, n = 2 ** 20, v.num_banks
        return dict(banks=n, allocated_mib=round(v.total_bytes_allocated_per_bank * n / mib, 1), free_mib=round(v.total_bytes_free_per_bank * n / mib, 1),
                    total_mib=round(v.total_bytes_per_bank * n / mib, 1), largest_contiguous_mib_per_bank=round(v.largest_contiguous_bytes_free_per_bank / mib, 1))
    except Exception as e:                          # noqa: BLE001
        return dict(error=repr(e))


def build_model(ttnn, mesh, model_dir: str):
    from safetensors.torch import load_file
    from models.tt_dit.models.transformers.transformer_flux2 import Flux2Transformer
    from models.tt_dit.parallel.config import DiTGParallelConfigNoCFG, ParallelFactor
    from models.tt_dit.parallel.manager import CCLManager
    ccl = CCLManager(mesh_device=mesh, num_links=1, topology=ttnn.Topology.Linear)
    pc = DiTGParallelConfigNoCFG(tensor_parallel=ParallelFactor(factor=1, mesh_axis=1), sequence_parallel=ParallelFactor(factor=1, mesh_axis=0))
    model = Flux2Transformer(**KLEIN, device=mesh, ccl_manager=ccl, parallel_config=pc, padding_config=None)
    model.time_guidance_embed.guidance_embedder = None          # klein has no guidance embedding; Module.__setattr__ drops the child
    inc = model.load_torch_state_dict(load_file(os.path.join(model_dir, "transformer", "diffusion_pytorch_model.safetensors")), strict=True)
    if list(inc.missing_keys) or list(inc.unexpected_keys):
        raise RuntimeError(f"weights: missing {list(inc.missing_keys)[:5]} unexpected {list(inc.unexpected_keys)[:5]}")
    return model


class Configurator:
    """Switches one loaded model between the CONFIGS: compute-kernel configs (no weight reload) and the time_proj_factor dtype."""

    def __init__(self, ttnn, mesh, model):
        self.ttnn, self.mesh, self.model = ttnn, mesh, model
        self.rt = Retarget(model, FIDELITY_ATTRS)
        self.tpf_orig = model.time_guidance_embed.time_proj_factor
        self.tpf32 = None
        arch = mesh.arch()
        hf4 = ttnn.MathFidelity.HiFi4
        self.hifi4 = dict(
            compute_config=ttnn.init_device_compute_kernel_config(arch, math_fidelity=hf4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True),
            sdpa_compute_kernel_config=ttnn.init_device_compute_kernel_config(arch, math_fidelity=hf4, math_approx_mode=False, fp32_dest_acc_en=True))
        self.hifi4["mm_compute_kernel_config"] = self.hifi4["ff_compute_kernel_config"] = self.hifi4["compute_config"]

    def counts(self) -> dict:
        return self.rt.counts()

    def set_kernels(self, values) -> None:
        """values = {attr: compute-kernel config} for the sites to change; an attribute left out, or values None, gets its original back (Retarget.set)."""
        self.rt.set(values)

    def apply(self, name: str) -> None:
        import math as _m
        import torch
        from models.tt_dit.utils import tensor
        c = CONFIGS[name]
        self.rt.set(None if c["fidelity"] == "hifi2" else self.hifi4)
        emb = self.model.time_guidance_embed
        if c["tp32"]:
            if self.tpf32 is None:
                half = 128                                     # 256 sinusoid channels / 2, as _create_time_proj_factor
                f = torch.exp(-_m.log(10000) * torch.arange(0, half, dtype=torch.float32) / half)
                self.tpf32 = self.ttnn.unsqueeze_to_4D(tensor.from_torch(f, dtype=self.ttnn.float32, device=self.mesh))
            emb.time_proj_factor = self.tpf32
        else:
            emb.time_proj_factor = self.tpf_orig

    def sdpa_chunks(self, q: int, k: int) -> int:
        n = 0
        for m in iter_modules(self.model):
            if hasattr(m, "sdpa_program_config"):
                m.sdpa_program_config = self.ttnn.SDPAProgramConfig(compute_with_storage_grid_size=m.sdpa_worker_grid, q_chunk_size=q, k_chunk_size=k, exp_approx_mode=False)
                n += 1
        return n


class Taps:
    """Instance-level wrappers around module.forward that convert each output to host numpy at once (time_embed is silu'd in place right after its forward) and score it against the oracle.
    Removed again before the trace is captured: a host read inside a capture is not allowed."""

    def __init__(self, ora: Oracle, step: int, want_fp32: bool):
        self.ora, self.step, self.want_fp32 = ora, step, want_fp32
        self.rows, self._wrapped = [], []

    def score(self, key, arr) -> None:
        ref = self.ora.ref(key, self.step)
        if ref is None:
            return
        row = dict(key=key, step=self.step)
        try:
            r = pcc64(ref, arr.reshape(ref.shape) if arr.size == ref.size else arr)
            row.update(pcc=r["pcc"], scale=r["scale"], resid=r["resid"], rrmse=r["rrmse"])
            if self.want_fp32:
                f = self.ora.ref(key, self.step, fp32=True)
                if f is not None:
                    r32 = pcc64(f, arr.reshape(f.shape))
                    row.update(fp32_pcc=r32["pcc"], fp32_rrmse=r32["rrmse"])
        except ValueError as e:
            row.update(pcc=math.nan, error=str(e), card_size=int(arr.size), ref_size=int(ref.size))
        self.rows.append(row)

    def tap(self, module, extract) -> None:
        orig = module.forward

        def wrapped(*a, **k):
            out = orig(*a, **k)
            for key, arr in extract(out).items():
                self.score(key, arr)
            return out
        module.forward = wrapped
        self._wrapped.append(module)

    def remove(self) -> None:
        for m in self._wrapped:
            del m.forward
        self._wrapped = []

    def install(self, model) -> None:
        def mod(out):
            import numpy as np
            a = np.stack([to_np(c).reshape(-1) for c in out])             # time_mod returns the 17 chunks as a list of tensors
            return {"mod_img": a[0:6], "mod_txt": a[6:12], "mod_single": a[12:15]}
        self.tap(model.time_guidance_embed, lambda out: {"time_embed": to_np(out)})
        self.tap(model.time_mod, mod)
        self.tap(model.x_embedder, lambda out: {"x_embedder": to_np(out)})
        for i, blk in enumerate(model.transformer_blocks):
            self.tap(blk, lambda out, i=i: {f"double{i}/img": to_np(out[0]), f"double{i}/txt": to_np(out[1])})
        for i, blk in enumerate(model.single_transformer_blocks):
            self.tap(blk, lambda out, i=i: {f"single{i}": to_np(out)})
        self.tap(model.norm_out, lambda out: {"norm_out": to_np(out)})
        self.tap(model.proj_out, lambda out: {"proj_out": to_np(out)})


def median(xs):
    s = sorted(xs)
    return s[len(s) // 2] if len(s) % 2 else 0.5 * (s[len(s) // 2 - 1] + s[len(s) // 2])


def run_case(ctx, cfg_name: str, case: str) -> dict:
    import numpy as np
    import torch
    ttnn, mesh, model = ctx["ttnn"], ctx["mesh"], ctx["model"]
    from models.tt_dit.utils import tensor
    from models.tt_dit.utils.tracing import Tracer
    ora = Oracle(ctx["oracle"], case)
    tok = ora.tokens()
    S, n_img = tok["double_img"], tok["img"]
    io = "io.safetensors"
    ts = ora.timesteps()
    sig = ora.meta["sigmas"]
    hs = [ora.torch(io, f"s{n}/hidden_states") for n in range(EULER_STEPS)]
    ref_np = [ora.np32(io, f"s{n}/noise_pred")[0] for n in range(EULER_STEPS)]                     # [S, 128]
    res = dict(config=cfg_name, case=case, tokens=tok, fed_timesteps=ts)

    def dev_in(step_hs, t):
        return (tensor.from_torch(step_hs, device=mesh), tensor.from_torch(torch.tensor([[t]], dtype=torch.float32), dtype=ttnn.float32, device=mesh))

    def host_in(step_hs, t):
        return (tensor.from_torch(step_hs, on_host=True), tensor.from_torch(torch.tensor([[t]], dtype=torch.float32), dtype=ttnn.float32, on_host=True))

    # constants of the case: prompt embedding (a device matmul in this config's arithmetic), rope tables
    prompt = ora.torch(io, "encoder_hidden_states")
    ctx_dev = tensor.from_torch(prompt, device=mesh)
    t0 = time.perf_counter()
    ep = model.context_embedder(ctx_dev)
    ttnn.synchronize_device(mesh)
    res["context_embedder_s"] = round(time.perf_counter() - t0, 3)
    stem = "stems_s0.safetensors"

    def rope(name):
        return tuple(tensor.from_torch(ora.torch(stem, f"{name}/{i}").unsqueeze(0).unsqueeze(0), device=mesh) for i in (0, 1))
    srope, prope = rope("pos_embed_img"), rope("pos_embed_txt")
    crope = (ttnn.concat([srope[0], prope[0]], dim=2), ttnn.concat([srope[1], prope[1]], dim=2))

    def step(spatial, timestep):
        return model.forward(spatial=spatial, embedded_prompt=ep, timestep=timestep, guidance=None, spatial_rope=srope, prompt_rope=prope, combined_rope=crope,
                             spatial_sequence_length=S, prompt_sequence_length=TXT, compute_prompt_output=False)

    tm = {}
    # 1. eager, clean: the first call compiles every program for this shape and config, the second is the steady eager time
    x, t = dev_in(hs[0], ts[0])
    t0 = time.perf_counter()
    o = step(x, t)
    ttnn.synchronize_device(mesh)
    tm["eager_first_s"] = round(time.perf_counter() - t0, 3)
    t0 = time.perf_counter()
    o2 = step(x, t)
    ttnn.synchronize_device(mesh)
    tm["eager_steady_s"] = round(time.perf_counter() - t0, 3)
    eager0 = to_np(o2).reshape(S, 128)
    res["context_embedder_row"] = None
    ce = ora.ref("context_embedder", 0)
    if ce is not None:
        r = pcc64(ce, to_np(ep).reshape(ce.shape))
        res["context_embedder_row"] = dict(pcc=r["pcc"], rrmse=r["rrmse"])
    # 2. eager, with taps: the per-block diagnostics, steps 0 and 3
    diag = []
    for dstep in ctx["diag_steps"]:
        x, t = dev_in(hs[dstep], ts[dstep])
        taps = Taps(ora, dstep, want_fp32=(dstep == 0))
        taps.install(model)
        try:
            step(x, t)
            ttnn.synchronize_device(mesh)
        finally:
            taps.remove()
        diag += taps.rows
    res["diag_rows"] = diag
    res["diag_locate"] = {f"s{s}": locate([r for r in diag if r["step"] == s]) for s in ctx["diag_steps"]}
    res["diag_locate_fp32"] = None
    r0 = [r for r in diag if r["step"] == 0 and "fp32_pcc" in r]
    if r0:
        res["diag_locate_fp32"] = locate([dict(key=r["key"], pcc=r["fp32_pcc"]) for r in r0])
    # 3. traced: capture on step 0, replay steps 1..3 (host tensors copied into the trace's input buffers), then repeat replays for timing
    tracer = Tracer(step, device=mesh)
    steps = []
    try:
        xh, th = host_in(hs[0], ts[0])
        t0 = time.perf_counter()
        out = tracer(xh, th)
        tm["capture_call_s"] = round(time.perf_counter() - t0, 3)                  # prep run + capture + first execute
        res["memory_after_capture"] = dram_view(ttnn, mesh)
        outs = {}
        for n in range(EULER_STEPS):
            xh, th = host_in(hs[n], ts[n])
            t0 = time.perf_counter()
            out = out if n == 0 else tracer(xh, th)
            call_s = time.perf_counter() - t0 if n else tm["capture_call_s"]
            t0 = time.perf_counter()
            arr = to_np(out).reshape(S, 128)
            rb_s = time.perf_counter() - t0
            outs[n] = arr
            vs = pcc64(ref_np[n][:n_img], arr[:n_img])
            full = pcc64(ref_np[n], arr)
            f32 = None
            if n == 0 and ora.has("fp32_io.safetensors", "s0/noise_pred"):
                f32 = pcc64(ora.np32("fp32_io.safetensors", "s0/noise_pred")[0][:n_img], arr[:n_img])
            steps.append(dict(step=n, call_s=round(call_s, 3), readback_s=round(rb_s, 3), shipped_slice=step_verdict(vs, f32), full_tokens=full))
        res["steps"] = steps
        res["step_gate"] = dict(ok=all(s["shipped_slice"]["ok"] for s in steps), min_pcc=min(s["shipped_slice"]["vs_bf16"]["pcc"] for s in steps),
                                max_rrmse=max(s["shipped_slice"]["vs_bf16"]["rrmse"] for s in steps), thresholds=dict(pcc_min=STEP_PCC_MIN, rrmse_max=STEP_RRMSE_MAX), slice="first %d tokens" % n_img)
        # controls, same invocation
        ctrl = comparator_controls(ref_np[0][:n_img], ref_np[3][:n_img])
        xh, th = host_in(hs[0], ts[0])
        reps, rb_reps, same = [], [], True
        for _ in range(ctx["reps"]):
            t0 = time.perf_counter()
            o_r = tracer(xh, th)
            ttnn.synchronize_device(mesh)                                           # blocking execute_trace is the Tracer default at 1 device; this makes the stop explicit
            reps.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            arr_r = to_np(o_r).reshape(S, 128)
            rb_reps.append(time.perf_counter() - t0)
            same = same and bool(np.array_equal(arr_r, outs[0]))
        xh, th = host_in(hs[0], ts[3])                                              # wrong timestep: the knob must be connected, so this must read worse than the right one
        wrong = pcc64(ref_np[0][:n_img], to_np(tracer(xh, th)).reshape(S, 128)[:n_img])
        right = steps[0]["shipped_slice"]["vs_bf16"]
        ctrl.update(replay_bit_identical=same, traced_equals_eager=bool(np.array_equal(eager0, outs[0])), traced_vs_eager=pcc64(eager0, outs[0]),
                    wrong_timestep=wrong, timestep_knob_connected=bool(wrong["rrmse"] > right["rrmse"]))
        res["controls"] = ctrl
        tm["replay_exec_s"] = [round(v, 4) for v in reps]
        tm["replay_median_s"] = round(median(reps), 4)
        tm["readback_median_s"] = round(median(rb_reps), 5)
        ctx.setdefault("step0_out", {})[(cfg_name, case)] = outs[0]
        # 4. the 4-step run the picture comes from: host Euler between traced steps (the host-noise path of the pipeline)
        if ctx["e2e"]:
            lat = ora.torch(io, "init_latents")
            refl = ora.torch(io, "ref_latents") if ora.has(io, "ref_latents") else None
            hin = torch.cat([lat, refl], 1) if refl is not None else lat
            res["input_assembly_equals_oracle_s0"] = bool(torch.equal(hin, hs[0]))
            odir = os.path.join(ctx["out"], cfg_name, case)
            os.makedirs(odir, exist_ok=True)
            e2e, wall0 = [], time.perf_counter()
            for n in range(EULER_STEPS):
                hin = torch.cat([lat, refl], 1) if refl is not None else lat
                xh, th = host_in(hin, ts[n])
                t0 = time.perf_counter()
                o_n = tracer(xh, th)
                noise = tensor.to_torch(o_n).reshape(1, S, 128)[:, :n_img].clone()
                lat = euler_step(lat, noise, *euler_step_check(sig, n))
                dt = time.perf_counter() - t0
                after = ora.np32(io, f"s{n}/latents_after")
                r = pcc64(after, lat.to(torch.float32).numpy())
                e2e.append(dict(step=n, wall_s=round(dt, 3), latents_vs_oracle_after=r))
                np.save(os.path.join(odir, f"latents_after_s{n}.npy"), lat.to(torch.float32).numpy())
            np.save(os.path.join(odir, "latents_final.npy"), lat.to(torch.float32).numpy())
            res["e2e"] = dict(steps=e2e, wall_4_steps_s=round(time.perf_counter() - wall0, 3), final_latents=os.path.join(cfg_name, case, "latents_final.npy"))
    finally:
        tracer.release_trace()
        for t_ in (ctx_dev, ep, *srope, *prope, *crope):
            try:
                ttnn.deallocate(t_)
            except Exception:                           # noqa: BLE001
                pass
    res["timing"] = tm
    return res


def cmd_smoke(a) -> int:
    ttnn = require_ttm_ttnn()
    import torch
    t0 = time.perf_counter()
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=L1_SMALL, trace_region_size=a.trace_region)
    out = dict(ttnn_file=ttnn.__file__, open_s=round(time.perf_counter() - t0, 2))
    try:
        g = mesh.compute_with_storage_grid_size()
        out.update(arch=str(mesh.arch()), grid=[g.x, g.y], devices=mesh.get_num_devices(), dram=dram_view(ttnn, mesh))
        x = ttnn.from_torch(torch.arange(32 * 32, dtype=torch.float32).reshape(1, 1, 32, 32).to(torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=mesh)
        y = ttnn.to_torch(ttnn.add(x, x)).to(torch.float32)
        out["tiny_add_exact"] = bool(torch.equal(y, 2 * torch.arange(32 * 32, dtype=torch.float32).reshape(1, 1, 32, 32).to(torch.bfloat16).to(torch.float32)))
    finally:
        ttnn.close_mesh_device(mesh)
    out["closed"] = True
    print("SMOKE " + json.dumps(out))
    return 0 if out.get("tiny_add_exact") else 1


def cmd_run(a) -> int:
    ttnn = require_ttm_ttnn()
    os.makedirs(a.out, exist_ok=True)
    cfgs = [c for c in a.configs.split(",") if c]
    cases = [c for c in a.cases.split(",") if c]
    t_start = time.perf_counter()
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=L1_SMALL, trace_region_size=a.trace_region)
    status = 0
    try:
        apply_attention_patch()
        t0 = time.perf_counter()
        model = build_model(ttnn, mesh, a.model)
        rerouted = install_tp1_addcmul(model, ttnn, mesh, log=lambda m: print('NOTE ' + m, flush=True))
        if rerouted != 2 * KLEIN["num_layers"]:
            raise RuntimeError(f"expected {2 * KLEIN['num_layers']} double-block projections rerouted to the factor-1 fused addcmul, got {rerouted}")
        ctx = dict(ttnn=ttnn, mesh=mesh, model=model, oracle=a.oracle, out=a.out, reps=a.reps, e2e=not a.no_e2e, diag_steps=[int(s) for s in a.diag_steps.split(",") if s])
        conf = Configurator(ttnn, mesh, model)
        info = dict(ttnn_file=ttnn.__file__, load_s=round(time.perf_counter() - t0, 1), memory_after_load=dram_view(ttnn, mesh), retarget_counts=conf.counts(), addcmul_rerouted=rerouted, argv=sys.argv[1:],
                    start=time.strftime("%FT%T%z"))
        if a.sdpa_chunks:
            q, k = (int(v) for v in a.sdpa_chunks.split(","))
            info["sdpa_chunks"] = dict(q=q, k=k, attention_modules=conf.sdpa_chunks(q, k))
        json.dump(info, open(os.path.join(a.out, "run_info.json"), "w"), indent=1)
        print("RUN_INFO " + json.dumps(info), flush=True)
        for cfg in cfgs:
            conf.apply(cfg)
            for case in cases:
                if a.deadline_s and time.perf_counter() - t_start > a.deadline_s:
                    print(f"DEADLINE: {a.deadline_s}s reached, skipping {cfg}/{case}", flush=True)
                    status = 3
                    continue
                t0 = time.perf_counter()
                try:
                    res = run_case(ctx, cfg, case)
                except Exception:                           # noqa: BLE001  recorded, then the next unit runs: a host-side refusal (shape, chunk) leaves the device usable
                    res = dict(config=cfg, case=case, error=traceback.format_exc())
                    status = status or 2
                res["unit_wall_s"] = round(time.perf_counter() - t0, 1)
                d = os.path.join(a.out, cfg, case)
                os.makedirs(d, exist_ok=True)
                json.dump(res, open(os.path.join(d, "result.json"), "w"), indent=1, default=str)
                gate = res.get("step_gate", {})
                print(f"UNIT {cfg}/{case} wall={res['unit_wall_s']}s gate_ok={gate.get('ok')} min_pcc={gate.get('min_pcc')} max_rrmse={gate.get('max_rrmse')} "
                      f"replay_median_s={res.get('timing', {}).get('replay_median_s')} error={'yes' if 'error' in res else 'no'}", flush=True)
        # the compute knob must be connected: step-0 outputs of different fidelity configs may not be bit-identical
        knob = {}
        keys = list(ctx.get("step0_out", {}))
        for case in cases:
            ks = [k for k in keys if k[1] == case]
            for i in range(1, len(ks)):
                knob[f"{ks[0][0]}__vs__{ks[i][0]}/{case}"] = pcc64(ctx["step0_out"][ks[0]], ctx["step0_out"][ks[i]])
        json.dump(knob, open(os.path.join(a.out, "knob_pairs.json"), "w"), indent=1)
    finally:
        ttnn.close_mesh_device(mesh)
    print(f"RUN_DONE status={status} wall_s={round(time.perf_counter() - t_start, 1)}", flush=True)
    return status


# ---- host side: decode, compare, table ----------------------------------------------------------------------------------------------------------------------
def decode_latents(lat, ids, model_dir: str, W: int, H: int):
    """The pipeline's tail after the last Euler step (pipeline_flux2_klein.py 905-922): scatter by ids, BN de-normalise, unpatchify, VAE decode, postprocess -> PIL."""
    import torch
    from diffusers import AutoencoderKLFlux2, Flux2KleinPipeline
    from diffusers.image_processor import VaeImageProcessor
    vae = AutoencoderKLFlux2.from_pretrained(os.path.join(model_dir, "vae"), torch_dtype=torch.bfloat16).eval()
    lh, lw = 2 * (H // 16), 2 * (W // 16)
    x = Flux2KleinPipeline._unpack_latents_with_ids(lat, ids, lh // 2, lw // 2)
    mean = vae.bn.running_mean.view(1, -1, 1, 1).to(x.device, x.dtype)
    std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(x.device, x.dtype)
    x = Flux2KleinPipeline._unpatchify_latents(x * std + mean)
    with torch.no_grad():
        img = vae.decode(x, return_dict=False)[0]
    return VaeImageProcessor(vae_scale_factor=16).postprocess(img, output_type="pil")[0], x


def cmd_decode(a) -> int:
    import numpy as np
    import torch
    from PIL import Image
    from safetensors import safe_open
    torch.set_num_threads(int(os.environ.get("NT", "16")))
    ora = Oracle(os.path.dirname(a.case_dir.rstrip("/")), os.path.basename(a.case_dir.rstrip("/")))
    ids = ora.torch("io.safetensors", "latent_ids")
    t0 = time.perf_counter()
    if a.control:
        lat = ora.torch("io.safetensors", "s3/latents_after")
    else:
        lat = torch.from_numpy(np.load(a.latents)).to(torch.bfloat16)
    img, x = decode_latents(lat, ids, a.model, ora.meta["W"], ora.meta["H"])
    wall = time.perf_counter() - t0
    img.save(a.out)
    out = dict(out=a.out, decode_wall_s=round(wall, 2), md5=md5_file(a.out))
    if a.control:
        out["decode_in_equals_oracle"] = bool(torch.equal(x, ora.torch("io.safetensors", "decode_in")))
        ref = np.array(Image.open(os.path.join(a.case_dir, f"{ora.case}.png")).convert("RGB"))
        out["pixels_equal_oracle_png"] = bool(np.array_equal(ref, np.array(img.convert("RGB"))))
    print("DECODE " + json.dumps(out))
    return 0 if not a.control or (out["decode_in_equals_oracle"] and out["pixels_equal_oracle_png"]) else 1


def cmd_compare(a) -> int:
    import numpy as np
    from PIL import Image
    A, B = (np.array(Image.open(p).convert("RGB")) for p in (a.a, a.b))
    if A.shape != B.shape:
        raise SystemExit(f"shape mismatch {A.shape} vs {B.shape}")
    out = dict(a=a.a, b=a.b, psnr_db=psnr(A, B), ssim=ssim(A, B), identical=bool(np.array_equal(A, B)), max_abs_diff=int(np.abs(A.astype(int) - B.astype(int)).max()))
    if a.jpg:
        diff = np.clip(np.abs(A.astype(int) - B.astype(int)) * 4, 0, 255).astype(np.uint8)
        Image.fromarray(np.concatenate([A, B, diff], axis=1)).save(a.jpg, quality=90)
        out["jpg"] = a.jpg
    print("COMPARE " + json.dumps(out))
    return 0


def cmd_table(a) -> int:
    rows = []
    for p in sorted(glob.glob(os.path.join(a.dir, "*", "*", "result.json"))):
        r = json.load(open(p))
        if "error" in r:
            rows.append(f"| {r['config']} | {r['case']} | ERROR | | | | | | |")
            continue
        g, t, d = r["step_gate"], r["timing"], r.get("diag_locate", {}).get("s0", {})
        s0 = r["steps"][0]["shipped_slice"]
        f32 = s0.get("vs_fp32") or {}
        rows.append("| {c} | {k} | {tok} | {rep} | {cap} | {pb:.5f} / {rb:.4f} | {pf} | {mp:.5f} / {mr:.4f} | {ok} | {w} |".format(
            c=r["config"], k=r["case"], tok=r["tokens"]["single"], rep=t["replay_median_s"], cap=t["capture_call_s"], pb=s0["vs_bf16"]["pcc"], rb=s0["vs_bf16"]["rrmse"],
            pf=("%.5f / %.4f" % (f32["pcc"], f32["rrmse"])) if f32 else "-", mp=g["min_pcc"], mr=g["max_rrmse"], ok=g["ok"], w=(d.get("lowest") or {}).get("key", "-")))
    print("| config | case | single tokens | traced s/step (median) | capture call s | s0 PCC / rrmse vs bf16 CPU | s0 vs fp32 CPU | worst of 4 steps PCC / rrmse | gate | lowest block (s0) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    print("\n".join(rows))
    return 0


def parse(argv: list):
    p = argparse.ArgumentParser(prog="h3_cardpics_r1.py")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("smoke")
    s.add_argument("--trace-region", type=int, default=TRACE_REGION)
    r = sub.add_parser("run")
    r.add_argument("--oracle", default="/oracle")
    r.add_argument("--model", default="/model")
    r.add_argument("--out", required=True)
    r.add_argument("--configs", default=",".join(CONFIGS))
    r.add_argument("--cases", default="ref0,ref1")
    r.add_argument("--reps", type=int, default=5)
    r.add_argument("--diag-steps", default="0,3")
    r.add_argument("--sdpa-chunks", default="")
    r.add_argument("--trace-region", type=int, default=TRACE_REGION)
    r.add_argument("--deadline-s", type=float, default=0.0)
    r.add_argument("--no-e2e", action="store_true")
    d = sub.add_parser("decode")
    d.add_argument("--latents")
    d.add_argument("--case-dir", required=True)
    d.add_argument("--model", default="./models/flux-2-klein-4b")
    d.add_argument("--out", required=True)
    d.add_argument("--control", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("--a", required=True)
    c.add_argument("--b", required=True)
    c.add_argument("--jpg")
    t = sub.add_parser("table")
    t.add_argument("dir")
    a = p.parse_args(argv)
    if a.cmd == "run":
        bad = [c_ for c_ in a.configs.split(",") if c_ not in CONFIGS] + [c_ for c_ in a.cases.split(",") if c_ not in ("ref0", "ref1")]
        if bad:
            p.error(f"unknown config or case: {bad}")
        if a.reps < 1:
            p.error("--reps must be >= 1")
        if a.sdpa_chunks and (a.sdpa_chunks.count(",") != 1 or not all(v.isdigit() and int(v) % 32 == 0 and int(v) > 0 for v in a.sdpa_chunks.split(","))):
            p.error("--sdpa-chunks is q,k, both positive multiples of 32")
    if a.cmd == "decode" and not a.control and not a.latents:
        p.error("decode needs --latents (or --control)")
    return a


def main(argv: list) -> int:
    a = parse(argv)
    return dict(smoke=cmd_smoke, run=cmd_run, decode=cmd_decode, compare=cmd_compare, table=cmd_table)[a.cmd](a)


# ---- selftest ---------------------------------------------------------------------------------------------------------------------------------------------
def _raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    return False


class _FakeMod:
    def __init__(self, kids=(), **attrs):
        self._k = list(kids)
        self.__dict__.update(attrs)

    def named_children(self):
        return [(f"c{i}", k) for i, k in enumerate(self._k)]


def _selftest_pure(chk) -> None:
    import numpy as np
    rng = np.random.default_rng(0)
    # bf16 rounding and the timestep the CPU transformer really sees
    chk("bf16_round: 964.84375 -> 964 (spacing 4 in [512,1024))", float(bf16_round(964.84375)), 964.0)
    chk("bf16_round: a tie rounds to even (1 + 2^-8 -> 1.0, 1 + 3*2^-8 -> 1.015625)", (float(bf16_round(1 + 2 ** -8)), float(bf16_round(1 + 3 * 2 ** -8))), (1.0, 1.015625))
    chk("bf16_round is idempotent on bf16 values", float(bf16_round(bf16_round(761.71875))), float(bf16_round(761.71875)))
    chk("fed_timestep: step 0 is exactly 1000", fed_timestep(1.0), 1000.0)
    chk("fed_timestep: R0's four fed values 1.0 / 0.96484375 / 0.90234375 / 0.76171875 -> 1000 / 964 / 904 / 760",
        [fed_timestep(v) for v in (1.0, 0.96484375, 0.90234375, 0.76171875)], [1000.0, 964.0, 904.0, 760.0])
    # single-stream order
    x = np.arange(2 * 7 * 3, dtype=np.float32).reshape(2, 7, 3)
    y = single_to_upstream(x, 2)
    chk("single_to_upstream moves the 2 text rows behind the 5 image rows", (y[:, :5].tolist() == x[:, 2:].tolist(), y[:, 5:].tolist() == x[:, :2].tolist()), (True, True))
    chk("single_to_upstream is red on the unpermuted order", bool(np.array_equal(y, x)), False)
    # the +1 on scale chunks
    raw = {"img": np.arange(6 * DIM, dtype=np.float64), "txt": np.zeros(6 * DIM), "single": np.zeros(3 * DIM)}
    e = expected_mod_chunks(raw)
    chk("expected_mod_chunks: img chunk order is the raw order, +1 only on chunks 1 and 4", (e["img"].shape, float(e["img"][1, 0] - raw["img"][DIM]), float(e["img"][4, 0] - raw["img"][4 * DIM]),
                                                                                           float(e["img"][0, 0] - raw["img"][0]), float(e["img"][5, 0] - raw["img"][5 * DIM])), ((6, DIM), 1.0, 1.0, 0.0, 0.0))
    chk("expected_mod_chunks: single has one scale chunk (index 1)", (e["single"][:, 0] == [0.0, 1.0, 0.0]).all().item(), True)
    chk("expected_mod_chunks refuses a wrong-sized stem", _raises(lambda: expected_mod_chunks({"img": np.zeros(5)}), ValueError), True)
    chk("TIME_MOD_LAYOUT adds up to the 17 chunks tt_dit emits", sum(n for _, n, _ in TIME_MOD_LAYOUT), 17)
    # locate
    keys = block_keys()
    chk("block_keys: 6 stems + 10 double + 20 single + 2 = 38, in execution order", (len(keys), keys[6], keys[16], keys[-1]), (38, "double0/img", "single0", "proj_out"))
    rows = [dict(key=k, pcc=1 - 1e-5 * (i + 1)) for i, k in enumerate(keys)]
    loc = locate(rows)
    chk("locate: nothing flagged when every PCC is above 0.998", (loc["flagged"], loc["lowest"]["key"]), ([], "proj_out"))
    rows[20]["pcc"] = 0.99
    loc = locate(rows)
    chk("locate: a planted dip is flagged, the lowest, and the largest chain drop", (loc["first_flagged"], loc["lowest"]["key"], loc["largest_drop"]["key"]), (keys[20], keys[20], keys[20]))
    rows[20]["pcc"] = float("nan")
    chk("locate: a NaN PCC counts as flagged and lowest", (locate(rows)["first_flagged"], locate(rows)["lowest"]["key"]), (keys[20], keys[20]))
    # gate and its controls
    a = rng.standard_normal((3520, 128)).astype(np.float32)
    b = rng.standard_normal((3520, 128)).astype(np.float32)
    ctl = comparator_controls(a, b)
    chk("controls: identity exactly (1, 1, 0)", ctl["identity_exact"], True)
    chk("controls: an unrelated tensor and a token-reversed copy are both red", (ctl["adjacent_red"], ctl["reversed_red"]), (True, True))
    near = a + 0.02 * rng.standard_normal(a.shape).astype(np.float32)
    v = step_verdict(pcc64(a, near))
    chk("step_verdict accepts a 2% noise copy and refuses a 50% one", (v["ok"], step_verdict(pcc64(a, a + 0.5 * rng.standard_normal(a.shape).astype(np.float32)))["ok"]), (True, False))
    # source patch
    src = "x\n    assert (\n        sequence_1_length == spatial.shape[1]\n    ), 'm'\ny\n"
    chk("patch_source swaps the one assert operand", "q.shape[2]" in patch_source(src) and "spatial.shape[1]" not in patch_source(src), True)
    chk("patch_source refuses a source with no match or two", (_raises(lambda: patch_source("nothing"), ValueError), _raises(lambda: patch_source(src + src), ValueError)), (True, True))
    # Retarget on a fake tree
    leaf1, leaf2 = _FakeMod(compute_config="A"), _FakeMod(compute_config="A", mm_compute_kernel_config="M")
    root = _FakeMod([leaf1, _FakeMod([leaf2])], sdpa_compute_kernel_config="S")
    rt = Retarget(root, FIDELITY_ATTRS)
    chk("Retarget finds every site", rt.counts(), dict(compute_config=2, mm_compute_kernel_config=1, sdpa_compute_kernel_config=1))
    rt.set(dict(compute_config="B", sdpa_compute_kernel_config="T"))
    chk("Retarget.set swaps those attributes and leaves the others", (leaf1.compute_config, leaf2.compute_config, leaf2.mm_compute_kernel_config, root.sdpa_compute_kernel_config), ("B", "B", "M", "T"))
    rt.set(None)
    chk("Retarget.set(None) restores the originals exactly", (leaf1.compute_config, leaf2.compute_config, root.sdpa_compute_kernel_config), ("A", "A", "S"))
    # shrink candidates for the fused matmul's L1 budget
    sc = shrink_candidates(10, 8, 12, 1, 4, 96)
    fp = [2 * (m * k + k * n) + 3 * m * n for m, k, n in sc]
    chk("shrink_candidates: starts at the given blocking, footprint non-increasing, every N a multiple of sbw dividing n_t, every M a multiple of sbh",
        (sc[0], fp == sorted(fp, reverse=True), all(n % 4 == 0 and 96 % n == 0 for _, _, n in sc), all(m >= 1 for m, _, _ in sc), len(set(sc)) == len(sc)), ((10, 8, 12), True, True, True, True))
    chk("shrink_candidates: the last candidate is strictly smaller than the first in footprint", fp[-1] < fp[0], True)
    # the factor-1 addcmul routing
    calls = []

    class _Lin(_FakeMod):
        def __call__(self, *a, **k):                      # tt_dit's Module.__call__ is `return self.forward(*a, **k)`, so an instance-level forward wins
            return self.forward(*a, **k)

        def forward(self, x, **kw):
            calls.append(("plain", x, kw))
            return "plain-out"

    class _Attn(_FakeMod):
        def _to_out_fused_addcmul(self, *a):
            calls.append(("fused", a))
            return "fused-out"
    l1, l2 = _Lin(), _Lin()
    at = _Attn([l1, l2], to_out=l1, to_add_out=l2)
    root2 = _FakeMod([at, _FakeMod(to_out=None)])
    chk("install_tp1_addcmul reroutes both projections of each attention, skips a missing one", install_tp1_addcmul(root2), 2)
    out_f = l1(x="X", addcmul_a="R", addcmul_b="G", parallel_config="P", core_grid="C")
    out_p = l2("Y", compute_kernel_config="K")
    chk("a call carrying an addcmul goes to _to_out_fused_addcmul(x, residual, gate, linear, None, None); one without goes to the original forward",
        (out_f, calls[0], out_p, calls[1][:2]), ("fused-out", ("fused", ("X", "R", "G", l1, None, None)), "plain-out", ("plain", "Y")))
    # image metrics
    img = rng.integers(0, 256, (64, 96, 3), dtype=np.uint8)
    noisy = np.clip(img.astype(int) + rng.integers(-6, 7, img.shape), 0, 255).astype(np.uint8)
    other = rng.integers(0, 256, img.shape, dtype=np.uint8)
    chk("psnr: identical -> None; noise -> finite and above an unrelated image's", (psnr(img, img), psnr(img, noisy) is not None and psnr(img, noisy) > psnr(img, other)), (None, True))
    chk("ssim: identity is 1.0, noise < 1, unrelated lower still", (round(ssim(img, img), 9), ssim(img, noisy) < 1.0, ssim(img, noisy) > ssim(img, other)), (1.0, True, True))
    # config table and parser
    chk("CONFIGS: three, each with a known fidelity", sorted((k, v["fidelity"]) for k, v in CONFIGS.items()), [("bf16_hifi2", "hifi2"), ("bf16_hifi2_tp32", "hifi2"), ("bf16_hifi4", "hifi4")])
    ok = ["run", "--out", "/tmp/x"]
    chk("parse: run defaults to all configs and both cases", (parse(ok).configs, parse(ok).cases), (",".join(CONFIGS), "ref0,ref1"))
    for label, extra in (("unknown config", ["--configs", "fp8"]), ("unknown case", ["--cases", "ref2"]), ("reps 0", ["--reps", "0"]), ("odd chunks", ["--sdpa-chunks", "48,64"]), ("one chunk", ["--sdpa-chunks", "64"])):
        chk(f"parse refuses: {label}", _raises(lambda e=extra: parse(ok + e), SystemExit), True)
    chk("parse refuses: decode with neither --latents nor --control", _raises(lambda: parse(["decode", "--case-dir", "/x", "--out", "/y"]), SystemExit), True)
    src = open(__file__).read()
    chk("torch / ttnn / numpy / safetensors / PIL / diffusers are imported only inside functions",
        [l for l in src.splitlines() if l.startswith(("import torch", "import ttnn", "import numpy", "from safetensors", "from PIL", "from diffusers", "from models"))], [])


def _selftest_torch(chk) -> None:
    import torch
    sample = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]], dtype=torch.bfloat16)
    noise = torch.tensor([[[0.5, -0.5], [0.25, 0.75]]], dtype=torch.bfloat16)
    out = euler_step(sample, noise, 1.0, 0.5)
    chk("euler_step: x + (s1 - s0) * v, bf16 in and out", (out.dtype, out.tolist()), (torch.bfloat16, [[[0.75, 2.25], [2.875, 3.625]]]))
    dt = torch.tensor(0.5, dtype=torch.float32) - torch.tensor(1.0, dtype=torch.float32)
    chk("a 0-d float32 times a bf16 tensor stays bf16 (the rounding euler_step reproduces)", (dt * noise).dtype, torch.bfloat16)
    chk("euler_step is red against the wrong sign", torch.equal(out, euler_step(sample, -noise, 1.0, 0.5)), False)


def _selftest_oracle(chk, root: str) -> None:
    import torch
    for case in ("ref0", "ref1"):
        if not os.path.isfile(os.path.join(root, case, "meta.json")):
            print(f"  SKIP  oracle section for {case} (no {root}/{case})")
            continue
        ora = Oracle(root, case)
        io = "io.safetensors"
        sig = ora.meta["sigmas"]
        n_img = ora.tokens()["img"]
        same = []
        for n in range(EULER_STEPS):
            lat = ora.torch(io, f"s{n}/hidden_states")[:, :n_img]
            noise = ora.torch(io, f"s{n}/noise_pred")[:, :n_img]
            same.append(torch.equal(euler_step(lat, noise, *euler_step_check(sig, n)), ora.torch(io, f"s{n}/latents_after")))
        chk(f"{case}: host euler_step reproduces the oracle's latents_after bit-for-bit at all 4 steps", same, [True] * 4)
        chk(f"{case}: fed timesteps are 1000 / 964 / 904 / 760", ora.timesteps(), [1000.0, 964.0, 904.0, 760.0])
        S = ora.tokens()["double_img"]
        hs = ora.torch(io, "s0/hidden_states")
        want = torch.cat([ora.torch(io, "init_latents"), ora.torch(io, "ref_latents")], 1) if ora.has(io, "ref_latents") else ora.torch(io, "init_latents")
        chk(f"{case}: init_latents (+ ref_latents) is exactly step 0's hidden_states [1,{S},128]", (tuple(hs.shape), torch.equal(hs, want)), ((1, S, 128), True))
        chk(f"{case}: diagnostic refs exist for every key at step 0 and the blocks at step 3",
            ([k for k in block_keys() if ora.ref(k, 0) is None], [k for k in block_keys() if k.startswith(("double", "single")) and ora.ref(k, 3) is None]), ([], []))
        r = ora.ref("single19", 0)
        chk(f"{case}: single19 is image tokens only, the earlier singles are permuted to [img|txt]", (r.shape[1], ora.ref("single0", 0).shape[1]), (S, S + TXT))
        c = comparator_controls(ora.np32(io, "s0/noise_pred")[0][:n_img], ora.np32(io, "s3/noise_pred")[0][:n_img])
        chk(f"{case}: on the real oracle, identity is exact and both known-bad controls go red", (c["identity_exact"], c["adjacent_red"], c["reversed_red"]), (True, True, True))


def _selftest_ttnn(chk, model_dir: str) -> None:
    import ttnn
    from models.tt_dit.models.transformers import transformer_flux2 as tf
    chk("TIME_MOD_LAYOUT equals tt_dit's _TIME_MOD_SOURCES (chunk counts and scale indices)", tuple((n, s) for _, n, s in TIME_MOD_LAYOUT), tuple((n, s) for _, n, s in tf._TIME_MOD_SOURCES))
    import inspect
    import textwrap
    from models.tt_dit.blocks import attention_opt as ao
    chk("the attention patch applies to the installed upstream source and still compiles", bool(compile(patch_source(textwrap.dedent(inspect.getsource(ao.Attention.forward))), "<p>", "exec")), True)
    if not os.path.isfile(os.path.join(model_dir, "transformer", "diffusion_pytorch_model.safetensors")):
        print(f"  SKIP  stub-model section (no {model_dir}/transformer)")
        return
    from safetensors.torch import load_file
    from models.tt_dit.layers import module as modmod
    from models.tt_dit.models.transformers.transformer_flux2 import Flux2Transformer
    from models.tt_dit.parallel.config import DiTGParallelConfigNoCFG, ParallelFactor

    class Stub:                                                  # a device-less mesh: enough surface for construction; nothing is allocated
        shape = (1, 1)

        def arch(self):
            return ttnn.device.Arch.BLACKHOLE

        def compute_with_storage_grid_size(self):
            return ttnn.CoreCoord(11, 10)

        def get_num_devices(self):
            return 1

        def id(self):
            return 0

        def get_devices(self):
            return [self]

        def __getattr__(self, n):
            raise AttributeError("STUB needs " + n)

    class Ccl:
        topology, num_links = ttnn.Topology.Linear, 1

        def __getattr__(self, n):
            raise AttributeError("CCL needs " + n)
    saved = (ttnn.unsqueeze_to_4D, ttnn.zeros, ttnn.ones, ttnn.from_torch, modmod.Parameter.load_torch_tensor)
    try:
        ttnn.unsqueeze_to_4D = lambda t: t
        ttnn.zeros = lambda *a, **k: ("zeros",)
        ttnn.ones = lambda *a, **k: ("ones",)
        ttnn.from_torch = lambda x, *a, **k: ("fake", tuple(x.shape))
        pc = DiTGParallelConfigNoCFG(tensor_parallel=ParallelFactor(factor=1, mesh_axis=1), sequence_parallel=ParallelFactor(factor=1, mesh_axis=0))
        m = Flux2Transformer(**KLEIN, device=Stub(), ccl_manager=Ccl(), parallel_config=pc, padding_config=None)
        m.time_guidance_embed.guidance_embedder = None
        n_params = len(list(m.named_parameters())) + sum(len(list(c.named_parameters())) for c in iter_modules(m) if c is not m)
        got = {}
        modmod.Parameter.load_torch_tensor = lambda self, t, /: got.__setitem__(id(self), tuple(t.shape))
        miss, unexp = [], []
        m._load_torch_state_dict_inner(load_file(os.path.join(model_dir, "transformer", "diffusion_pytorch_model.safetensors")), module_key_prefix="", missing_keys=miss, unexpected_keys=unexp)
        chk("klein checkpoint -> Flux2Transformer (guidance embedder removed): no missing and no unexpected keys, every parameter loaded", (miss, unexp, len(got) == n_params), ([], [], True))
        rt = Retarget(m, FIDELITY_ATTRS)
        c = rt.counts()
        chk("Retarget reaches the compute configs of every layer: 25 attention blocks' mm + sdpa configs, 5 ff configs, many Linear configs",
            (c.get("mm_compute_kernel_config"), c.get("sdpa_compute_kernel_config"), c.get("ff_compute_kernel_config"), c.get("compute_config", 0) > 60), (25, 25, 5, True))
        chk("install_tp1_addcmul reroutes exactly the 10 double-block projections of the real klein structure (single blocks are pre_only: no to_out)", install_tp1_addcmul(m), 10)
    finally:
        ttnn.unsqueeze_to_4D, ttnn.zeros, ttnn.ones, ttnn.from_torch, modmod.Parameter.load_torch_tensor = saved


def selftest() -> int:
    fails = []

    def chk(label, got, want):
        print(f"  {'PASS' if got == want else 'FAIL'}  {label}" + ("" if got == want else f" (got {got!r} want {want!r})"))
        if got != want:
            fails.append(label)

    try:
        _selftest_pure(chk)
    except ImportError as e:
        print(f"  SKIP  pure section needs numpy ({e})")
        return 1
    try:
        import torch  # noqa: F401
        _selftest_torch(chk)
        _selftest_oracle(chk, os.environ.get("H3CP_ORACLE", "/oracle" if os.path.isdir("/oracle") else "./oracle"))
    except ImportError:
        print("  SKIP  torch / oracle sections (no torch or safetensors in this interpreter)")
    try:
        import ttnn  # noqa: F401
        from models.tt_dit.models.transformers import transformer_flux2  # noqa: F401
        _selftest_ttnn(chk, os.environ.get("H3CP_MODEL", "/model"))
    except ImportError:
        print("  SKIP  ttnn section (no ttnn 0.81.1 + tt_dit on the path; run it in the blackhole-host image with the /ttm mount)")
    if fails:
        print(f"h3_cardpics_r1.py selftest FAIL {len(fails)}")
        return 1
    print("h3_cardpics_r1.py selftest PASS")
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        sys.exit(selftest())
    sys.exit(main(sys.argv[1:]))
