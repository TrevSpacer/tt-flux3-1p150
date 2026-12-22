# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""cardpics_attn.py -- FLUX 3's attention arm (plan h3-f3-attn): which SDPA op runs, on which core grid, with which chunk sizes and which exp mode. Stdlib only at import.

Grammar (shared by picspeed's --sweep and h3_cardpics_f3gate's --attn): `stock`, or `+`-joined tokens, each at most once:
  plain     ttnn's plain non-causal scaled_dot_product_attention in place of joint SDPA with an empty joint stream (a flat split over every core, not head-major's 96)
  sdpa      the SDPA worker grid set to the full compute grid (picspeed's GRIDS token: one token keeps one meaning)
  <q>,<k>   SDPA chunk sizes, positive multiples of 32
  xa        SDPAProgramConfig(exp_approx_mode=True)
  kv8       K and V cast to bfloat8_b before the op
The canonical label orders them plain, sdpa, q,k, xa, kv8.

Class: measured, never declared. An arm is class A only when its output equals the same precision's stock arm bit for bit (the sweep's equal, G-STEP card_md5 at every gated step,
the r8 png_md5 6/6); anything else is class B and ships only with G-STEP PASS, ORACLE rows and the operator's blind eye.
"""
from __future__ import annotations    # blackhole-host runs Python 3.10: keep the annotations unevaluated

from dataclasses import dataclass

OP_TOKENS = ("plain", "xa", "kv8")
GRID_TOKEN = "sdpa"
_CALLS = 0


@dataclass(frozen=True)
class AttnArm:
    plain: bool = False
    full_grid: bool = False
    chunks: tuple | None = None
    xa: bool = False
    kv8: bool = False

    @property
    def is_stock(self):
        return self == STOCK


STOCK = AttnArm()


def _chunks(spec, tok):
    parts = tok.split(",")
    try:
        q, k = (int(x) for x in parts)
    except ValueError:
        raise ValueError(f"attention arm {spec!r}: chunk token {tok!r} is not two integers q,k") from None
    if q <= 0 or k <= 0 or q % 32 or k % 32:
        raise ValueError(f"attention arm {spec!r}: chunks {tok!r} must be positive multiples of 32")
    return q, k


def parse(spec):
    """'plain+sdpa+96,512' -> AttnArm; 'stock' -> STOCK. ValueError names the spec on an empty token, stock among others, a repeat, a second chunk token, an unknown token, bad chunks."""
    allowed = f"stock, or + of {', '.join(('plain', GRID_TOKEN, '<q>,<k>', 'xa', 'kv8'))}"
    toks = [t.strip() for t in str(spec).split("+")]
    if any(not t for t in toks):
        raise ValueError(f"attention arm {spec!r}: an empty token (allowed: {allowed})")
    if toks == ["stock"]:
        return STOCK
    if "stock" in toks:
        raise ValueError(f"attention arm {spec!r}: stock takes no other token (allowed: {allowed})")
    if len(set(toks)) != len(toks):
        raise ValueError(f"attention arm {spec!r}: a token repeats (allowed: {allowed})")
    f = {}
    for t in toks:
        if t in OP_TOKENS:
            f[t] = True
        elif t == GRID_TOKEN:
            f["full_grid"] = True
        elif "," in t:
            if "chunks" in f:
                raise ValueError(f"attention arm {spec!r}: two chunk tokens (allowed: {allowed})")
            f["chunks"] = _chunks(spec, t)
        else:
            raise ValueError(f"attention arm {spec!r}: unknown token {t!r} (allowed: {allowed})")
    return AttnArm(**f)


def label(arm):
    if arm.is_stock:
        return "stock"
    parts = (["plain"] if arm.plain else []) + ([GRID_TOKEN] if arm.full_grid else []) + ([f"{arm.chunks[0]},{arm.chunks[1]}"] if arm.chunks else []) \
        + (["xa"] if arm.xa else []) + (["kv8"] if arm.kv8 else [])
    return "+".join(parts)


def capture(model):
    """-> {attention: (worker grid, SDPAProgramConfig)} as they are now: the objects apply(STOCK) puts back by identity. picspeed's sweep filter."""
    import h3_cardpics_r1 as r1
    return {m: (m.sdpa_worker_grid, m.sdpa_program_config) for m in r1.iter_modules(model) if hasattr(m, "sdpa_program_config") and hasattr(m, "sdpa_worker_grid")}


def apply(ttnn, mesh, arm, stock):
    """Set `arm` on every captured attention, then the op. Two-phase: every new (grid, config) pair is built before any is assigned, so a config the op refuses changes nothing.
    -> the number of attentions. RuntimeError when `stock` is empty: the knob would not be connected."""
    if not stock:
        raise RuntimeError("no attention carries sdpa_program_config and sdpa_worker_grid: the knob is not connected")
    full = mesh.compute_with_storage_grid_size()
    new = {}
    for m, (g0, c0) in stock.items():
        if arm.is_stock:
            new[m] = (g0, c0)
            continue
        g = (full.x, full.y) if arm.full_grid else g0
        q, k = arm.chunks or (c0.q_chunk_size, c0.k_chunk_size)
        new[m] = (g, ttnn.SDPAProgramConfig(compute_with_storage_grid_size=g, q_chunk_size=q, k_chunk_size=k, exp_approx_mode=arm.xa))
    for m, (g, c) in new.items():
        m.sdpa_worker_grid, m.sdpa_program_config = g, c
    set_op(ttnn, plain=arm.plain, kv8=arm.kv8)
    return len(stock)


def set_op(ttnn, plain, kv8):
    """Install the hook on ttnn.transformer.joint_scaled_dot_product_attention, or put the original back. The original is kept once, so a hook never wraps a hook."""
    tr = ttnn.transformer
    orig = getattr(tr, "_cardpics_joint", None)
    if orig is None:
        orig = tr.joint_scaled_dot_product_attention
        if getattr(orig, "_cardpics_attn_hook", False):
            raise RuntimeError("joint SDPA is already a cardpics_attn hook with no original kept")
        tr._cardpics_joint = orig
    tr.joint_scaled_dot_product_attention = _hook(ttnn, orig, plain, kv8) if (plain or kv8) else orig


def _hook(ttnn, joint, plain, kv8):
    def hook(q, k, v, jq, jk, jv, *, joint_strategy, program_config, compute_kernel_config, **more):
        global _CALLS
        if more or jq.shape[2] != 0:
            raise RuntimeError(f"cardpics_attn hook covers only an empty joint stream and attention_opt's keywords: joint length {jq.shape[2]}, extra keywords {sorted(more)}")
        _CALLS += 1
        if kv8:
            k, v = ttnn.typecast(k, ttnn.bfloat8_b), ttnn.typecast(v, ttnn.bfloat8_b)
        if not plain:
            return joint(q, k, v, jq, jk, jv, joint_strategy=joint_strategy, program_config=program_config, compute_kernel_config=compute_kernel_config)
        out = ttnn.transformer.scaled_dot_product_attention(q, k, v, is_causal=False, program_config=program_config, compute_kernel_config=compute_kernel_config)
        # The empty jq stands in for the joint output: attention_opt.py:674 skips a length-0 joint output, and FLUX 3 drops it (tt_flux3.py:119) and deallocates nothing (tt_flux3.py:15).
        return out, jq
    hook._cardpics_attn_hook = True
    return hook


def calls():
    return _CALLS


def reset_calls():
    global _CALLS
    _CALLS = 0
