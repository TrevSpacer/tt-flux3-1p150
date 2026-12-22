#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""pup_card_small.py -- the upsampler's first card rung: the small random config, eager, one card, per-token logits against the numpy oracle plus an op gate on the softplus (tt-llm-port step 5). NOT YET RUN ON A CARD: written and gated on numpy only.

  python3 -I pup_card_small.py --selftest                  no device, no torch: the same decoder code on the numpy backend, against pup_decode_ref.Decoder
  PUP_CARD_RUN_APPROVED=1 TT_VISIBLE_DEVICES=<card> python3 pup_card_small.py run --card <card> --out OUT.json        through pup_card_run.sh, which holds the claim

Decoder holds the blueprint's op order (pup_decode_ref.BatchedDecoder, N = 1) over a small op set. NpOps and TtnnOps implement that set: the selftest gates the code the card runs, and only the op mapping in TtnnOps is new at the card rung.
Eager, DRAM interleaved, HiFi4 with fp32 dest, every activation fp32: this rung locks the math. Speed, fusion, trace and the real-dimension matmul layout belong to the rungs after it.
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)
import pup_decode_ref as ref  # noqa: E402
import pup_gate as gate  # noqa: E402

PROMPT = (3, 17, 41, 9, 28, 55, 2, 36)
TOKENS = 24


class NpOps:
    """The op set, on numpy float32: what fp32-dest device arithmetic should compute, without its rounding."""
    name = "numpy-fp32"

    def put(self, a, fmt="fp32"):
        return np.asarray(a, dtype=np.float32)

    def get(self, x):
        return np.asarray(x, dtype=np.float64)

    def mm(self, a, b):
        return a @ b

    def add(self, a, b):
        return a + b

    def sub(self, a, b):
        return a - b

    def mul(self, a, b):
        return a * b

    def div(self, a, b):
        return a / b

    def rec(self, a):
        return 1.0 / a

    def exp(self, a):
        return np.exp(a)

    def log(self, a):
        return np.log(a)

    def sqrt(self, a):
        return np.sqrt(a)

    def relu(self, a):
        return np.maximum(a, 0.0)

    def abs(self, a):
        return np.abs(a)

    def neg(self, a):
        return -a

    def rsum(self, a, dim):
        return a.sum(dim, keepdims=True)

    def rmean(self, a, dim):
        return a.mean(dim, keepdims=True)

    def rmax(self, a, dim):
        return a.max(dim, keepdims=True)

    def concat(self, xs, dim):
        return np.concatenate(xs, axis=dim)

    def reshape(self, a, shape):
        return a.reshape(shape)

    def slice(self, a, dim, lo, hi):
        idx = [slice(None)] * a.ndim
        idx[dim] = slice(lo, hi)
        return a[tuple(idx)]

    def repeat(self, a, r, dim):
        return np.repeat(a, r, axis=dim)

    def swap(self, a, d0, d1):
        return np.swapaxes(a, d0, d1)


FP32_BYTES = 4
TILE_DIM = 32


def padded_bytes(shape):
    """Bytes a fp32 TILE tensor of this shape holds: the last two dims padded to whole tiles."""
    sh = [int(d) for d in shape]
    lead = 1
    for d in sh[:-2]:
        lead *= d
    rows = sh[-2] if len(sh) > 1 else 1
    t = TILE_DIM
    return lead * (-(-rows // t) * t) * (-(-sh[-1] // t) * t) * FP32_BYTES


class TtnnOps(NpOps):
    """The same set on ttnn, one card. Names read from the 0.81.1 tree by grep; never imported in this job."""
    name = "ttnn"
    l1_max = 0          # bytes; 0 keeps every intermediate in DRAM. A class default: hw2_cores.AdoptedPrefillOps and the tests build the ops without __init__. hw2_pipe.fast_ops sets it on the instance
    mm_cfg = {}         # (K, N) -> matmul program config for a [rows <= 32, K] @ [K, N] weight; empty lets ttnn choose. Replaced, never mutated, by hw2_pipe.fast_ops

    def __init__(self, card_trace_bytes=0):
        import torch
        import ttnn
        path = os.path.abspath(ttnn.__file__)
        if "/ttm-2610/" not in path:
            raise SystemExit(f"refusing: ttnn imported from {path}, not the side-by-side 0.81.1 install (ttm-2610)")
        self.t, self.torch = ttnn, torch
        self.dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=24576, trace_region_size=card_trace_bytes)
        self.kc = ttnn.init_device_compute_kernel_config(self.dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False)
        self.mem = ttnn.DRAM_MEMORY_CONFIG
        self.fmt = dict(fp32=ttnn.float32, bf16=ttnn.bfloat16, bfp8=ttnn.bfloat8_b)

    def close(self):
        self.t.close_mesh_device(self.dev)

    def put(self, a, fmt="fp32"):
        x = self.torch.from_numpy(np.array(a, dtype=np.float32))
        return self.t.from_torch(x, dtype=self.fmt[fmt], layout=self.t.TILE_LAYOUT, device=self.dev, memory_config=self.mem)

    def get(self, x):
        return self.t.to_torch(x).double().numpy()

    def mc(self, *xs, shape=None):
        """Where an op's result lives: DRAM, or L1 when its biggest operand (or `shape`, the result's own) is at most l1_max bytes tile-padded. Persistent state is written by copy into DRAM tensors, so only intermediates move."""
        if not self.l1_max:
            return self.mem
        size = padded_bytes(shape) if shape is not None else max(padded_bytes(x.shape) for x in xs if hasattr(x, "shape"))
        return self.t.L1_MEMORY_CONFIG if size <= self.l1_max else self.mem

    def mm(self, a, b):
        pg = self.mm_cfg.get((int(a.shape[-1]), int(b.shape[-1]))) if len(a.shape) == 2 and int(a.shape[0]) <= TILE_DIM else None     # a decode row block: one tile of rows
        return self.t.matmul(a, b, program_config=pg, compute_kernel_config=self.kc, dtype=self.t.float32, memory_config=self.mc(shape=tuple(a.shape)[:-1] + (b.shape[-1],)))

    def add(self, a, b):
        return self.t.add(a, b, memory_config=self.mc(a, b))

    def sub(self, a, b):
        return self.t.subtract(a, b, memory_config=self.mc(a, b))

    def mul(self, a, b):
        return self.t.multiply(a, b, memory_config=self.mc(a, b))

    def div(self, a, b):
        return self.t.multiply(a, self.t.reciprocal(b, memory_config=self.mc(a)), memory_config=self.mc(a))

    def rec(self, a):
        return self.t.reciprocal(a, memory_config=self.mc(a))

    def exp(self, a):
        return self.t.exp(a, memory_config=self.mc(a))

    def log(self, a):
        return self.t.log(a, memory_config=self.mc(a))

    def sqrt(self, a):
        return self.t.sqrt(a, memory_config=self.mc(a))

    def relu(self, a):
        return self.t.relu(a, memory_config=self.mc(a))

    def abs(self, a):
        return self.t.abs(a, memory_config=self.mc(a))

    def neg(self, a):
        return self.t.neg(a, memory_config=self.mc(a))

    def rsum(self, a, dim):
        return self.t.sum(a, dim=dim, keepdim=True, compute_kernel_config=self.kc, memory_config=self.mc(a))

    def rmean(self, a, dim):
        return self.t.mean(a, dim=dim, keepdim=True, compute_kernel_config=self.kc, memory_config=self.mc(a))

    def rmax(self, a, dim):
        return self.t.max(a, dim=dim, keepdim=True, compute_kernel_config=self.kc, memory_config=self.mc(a))

    def concat(self, xs, dim):
        return self.t.concat(xs, dim=dim, memory_config=self.mc(*xs))

    def reshape(self, a, shape):
        return self.t.reshape(a, list(shape), memory_config=self.mc(a))

    def slice(self, a, dim, lo, hi):
        rank = len(a.shape)
        d = dim % rank
        st = [0] * rank
        en = list(a.shape)
        st[d], en[d] = lo, hi
        return self.t.slice(a, st, en, memory_config=self.mc(a))

    def repeat(self, a, r, dim):
        return self.t.repeat_interleave(a, r, dim=dim, memory_config=self.mc(a))

    def swap(self, a, d0, d1):
        return self.t.transpose(a, d0, d1, memory_config=self.mc(a))


def softplus(o, x):
    """The accurate form: relu(x) + log(1 + exp(-|x|)). The stock SFPU softplus returns 0 below x = -6, and a GDN built on it forgets nothing and drifts (FINDINGS "GDN drift")."""
    return o.add(o.relu(x), o.log(o.add(o.exp(o.neg(o.abs(x))), 1.0)))


def sigmoid(o, x):
    return o.rec(o.add(o.exp(o.neg(x)), 1.0))


def silu(o, x):
    return o.mul(x, sigmoid(o, x))


def rsqrt_mean(o, x, eps, reduce=None):
    return o.rec(o.sqrt(o.add((reduce or o.rmean)(o.mul(x, x), -1), eps)))


class Decoder:
    """One sequence, O(1) per token. Every shape keeps a leading batch of 1, as the device tensors do."""
    def __init__(self, o, cfg, w, fmt="bf16", softplus_fn=softplus):
        self.o, self.c, self.fmt, self.softplus = o, cfg, fmt, softplus_fn
        self.emb = np.asarray(w["model.language_model.embed_tokens.weight"], dtype=np.float32)
        self.d = {}
        for name, a in w.items():
            if "embed_tokens" in name:
                continue
            a = np.asarray(a, dtype=np.float32)
            if name.endswith("_proj.weight") or name.endswith(("in_proj_qkv.weight", "in_proj_z.weight", "in_proj_a.weight", "in_proj_b.weight")) or name == "lm_head.weight":
                self.d[name] = o.put(a.T, fmt)                                       # transposed once at load: x [1, in] @ W.T [in, out]
            elif name.endswith("conv1d.weight"):
                self.d[name] = [o.put(a[:, 0, j].reshape(1, -1)) for j in range(cfg.K)]
            elif name.endswith(("A_log",)):
                self.d[name] = o.put(np.exp(a).reshape(1, -1))                       # folded to exp(A_log) once, on the host in fp64 precision
            elif name.endswith("dt_bias"):
                self.d[name] = o.put(a.reshape(1, -1))
            elif name.endswith("linear_attn.norm.weight"):
                self.d[name] = o.put(a.reshape(1, 1, -1))                            # used as is: GDN's norm gamma is not zero-centered
            else:
                n = a.size
                shape = (1, 1, n) if ("q_norm" in name or "k_norm" in name) else (1, n)
                self.d[name] = o.put((1.0 + a).reshape(shape))                       # zero-centered gamma, 1 + w folded in fp32 before upload
        self.state = [dict() for _ in cfg.layer_types]
        self.pos = 0
        self.fold_reads = 0
        self.last_S_touched = False

    def rms(self, x, gamma):
        return self.o.mul(self.o.mul(x, rsqrt_mean(self.o, x, self.c.eps)), gamma)

    def gdn(self, i, h):
        o, c, st = self.o, self.c, self.state[i]
        p = f"model.language_model.layers.{i}.linear_attn."
        qkv = o.mm(h, self.d[p + "in_proj_qkv.weight"])
        z = o.reshape(o.mm(h, self.d[p + "in_proj_z.weight"]), (1, c.Nv, c.vd))
        b = o.mm(h, self.d[p + "in_proj_b.weight"])
        a = o.mm(h, self.d[p + "in_proj_a.weight"])
        hist = st.get("conv")
        if hist is None:
            hist = [o.put(np.zeros((1, c.C))) for _ in range(c.K - 1)]
        taps = hist + [qkv]
        acc = None
        for j, t in enumerate(taps):
            term = o.mul(t, self.d[p + "conv1d.weight"][j])
            acc = term if acc is None else o.add(acc, term)
        st["conv"] = taps[1:]
        act = silu(o, acc)
        q = o.reshape(o.slice(act, 1, 0, c.key_dim), (1, c.Nk, c.kd))
        k = o.reshape(o.slice(act, 1, c.key_dim, 2 * c.key_dim), (1, c.Nk, c.kd))
        v = o.reshape(o.slice(act, 1, 2 * c.key_dim, c.C), (1, c.Nv, c.vd))
        rep = c.Nv // c.Nk
        q = o.mul(o.mul(q, rsqrt_mean(o, q, 1e-6, lambda y, d: o.rsum(y, d))), 1.0 / math.sqrt(c.kd))
        k = o.mul(k, rsqrt_mean(o, k, 1e-6, lambda y, d: o.rsum(y, d)))
        q, k = o.repeat(q, rep, 1), o.repeat(k, rep, 1)
        g = o.neg(o.mul(self.d[p + "A_log"], self.softplus(o, o.add(a, self.d[p + "dt_bias"]))))
        d = o.reshape(o.exp(g), (1, c.Nv, 1))
        beta = o.reshape(sigmoid(o, b), (1, c.Nv, 1))
        S = st.get("S")
        if S is None:
            S = o.put(np.zeros((1, c.Nv, c.kd, c.vd)))
        qr, kr = o.reshape(q, (1, c.Nv, 1, c.kd)), o.reshape(k, (1, c.Nv, 1, c.kd))
        both = o.mm(o.concat([qr, kr], 2), S)                                        # the fold: [q; k] @ S, one state read
        self.fold_reads += 1
        qS = o.reshape(o.slice(both, 2, 0, 1), (1, c.Nv, c.vd))
        kS = o.reshape(o.slice(both, 2, 1, 2), (1, c.Nv, c.vd))
        delta = o.mul(beta, o.sub(v, o.mul(d, kS)))
        d4 = o.reshape(d, (1, c.Nv, 1, 1))
        st["S"] = o.add(o.mul(d4, S), o.mm(o.reshape(k, (1, c.Nv, c.kd, 1)), o.reshape(delta, (1, c.Nv, 1, c.vd))))
        qk = o.rsum(o.mul(q, k), -1)
        out = o.add(o.mul(d, qS), o.mul(qk, delta))
        n = o.mul(out, rsqrt_mean(o, out, c.eps))
        n = o.mul(o.mul(self.d[p + "norm.weight"], n), silu(o, z))
        return o.mm(o.reshape(n, (1, c.Nv * c.vd)), self.d[p + "out_proj.weight"])

    def rope(self, x, cos, sin):
        o = self.o
        r = cos.shape[-1]
        n = r // 2
        xr = o.slice(x, 2, 0, r)
        rot = o.concat([o.neg(o.slice(xr, 2, n, r)), o.slice(xr, 2, 0, n)], 2)
        return o.concat([o.add(o.mul(xr, self.cos), o.mul(rot, self.sin)), o.slice(x, 2, r, self.c.hd)], 2)

    def attn(self, i, h, cos, sin):
        o, c, st = self.o, self.c, self.state[i]
        p = f"model.language_model.layers.{i}.self_attn."
        qg = o.reshape(o.mm(h, self.d[p + "q_proj.weight"]), (1, c.Nh, 2 * c.hd))
        q, gate_ = o.slice(qg, 2, 0, c.hd), o.reshape(o.slice(qg, 2, c.hd, 2 * c.hd), (1, c.Nh * c.hd))
        q = self.rms(q, self.d[p + "q_norm.weight"])
        k = self.rms(o.reshape(o.mm(h, self.d[p + "k_proj.weight"]), (1, c.Nkv, c.hd)), self.d[p + "k_norm.weight"])
        v = o.reshape(o.mm(h, self.d[p + "v_proj.weight"]), (1, c.Nkv, c.hd))
        q, k = self.rope(q, cos, sin), self.rope(k, cos, sin)
        k4, v4 = o.reshape(k, (1, c.Nkv, 1, c.hd)), o.reshape(v, (1, c.Nkv, 1, c.hd))
        st["K"] = k4 if "K" not in st else o.concat([st["K"], k4], 2)
        st["V"] = v4 if "V" not in st else o.concat([st["V"], v4], 2)
        rep = c.Nh // c.Nkv
        K, V = o.repeat(st["K"], rep, 1), o.repeat(st["V"], rep, 1)
        sc = o.mul(o.mm(o.reshape(q, (1, c.Nh, 1, c.hd)), o.swap(K, -2, -1)), c.hd ** -0.5)
        sc = o.sub(sc, o.rmax(sc, -1))
        wts = o.exp(sc)
        wts = o.div(wts, o.rsum(wts, -1))
        out = o.reshape(o.mm(wts, V), (1, c.Nh * c.hd))
        return o.mm(o.mul(out, sigmoid(o, gate_)), self.d[p + "o_proj.weight"])

    def step(self, token):
        o, c = self.o, self.c
        pos3 = np.array([self.pos] * 3)
        cos, sin = ref.rope_tables(c, pos3, np.float32)
        self.cos, self.sin = o.put(cos.reshape(1, 1, -1)), o.put(sin.reshape(1, 1, -1))
        h = o.put(self.emb[int(token)].reshape(1, -1))
        for i, t in enumerate(c.layer_types):
            p = f"model.language_model.layers.{i}."
            n = self.rms(h, self.d[p + "input_layernorm.weight"])
            h = o.add(h, self.gdn(i, n) if t == "linear_attention" else self.attn(i, n, cos, sin))
            n = self.rms(h, self.d[p + "post_attention_layernorm.weight"])
            act = o.mul(silu(o, o.mm(n, self.d[p + "mlp.gate_proj.weight"])), o.mm(n, self.d[p + "mlp.up_proj.weight"]))
            h = o.add(h, o.mm(act, self.d[p + "mlp.down_proj.weight"]))
        h = self.rms(h, self.d["model.language_model.norm.weight"])
        self.pos += 1
        return o.get(o.mm(h, self.d["lm_head.weight"])).reshape(-1)


def oracle_chain(cfg, w, prompt, n, softplus_fn=ref.softplus):
    """The numpy oracle, float64: the prompt, then its own greedy chain. -> tokens fed, logits per token."""
    dec = ref.Decoder(cfg, w, softplus_fn=softplus_fn)
    fed, out = [], []
    tok = None
    for i in range(len(prompt) + n):
        tok = prompt[i] if i < len(prompt) else int(np.argmax(out[-1]))
        fed.append(int(tok))
        out.append(dec.step(tok))
    return fed, np.stack(out)


def gate_softplus(o, fn=softplus, bar=5e-7):
    """G-SOFTPLUS, one op on the backend against the exact value, across the gate's whole range. fp32 absolute error, since 1 + exp(-|x|) rounds to 1 near x = -17: a value that small changes no fp32 decay."""
    x = np.linspace(-24.0, 24.0, 1024, dtype=np.float32)
    got = o.get(fn(o, o.put(x.reshape(1, -1)))).reshape(-1)
    err = np.abs(got - np.logaddexp(0.0, x.astype(np.float64)))
    i = int(np.argmax(err / np.maximum(1.0, np.abs(x))))
    worst = float(err[i] / max(1.0, abs(float(x[i]))))
    return dict(gate="G-SOFTPLUS", ok=worst <= bar, bar=bar, worst_abs_err=worst, at_x=float(x[i]))


def run_arm(o, cfg, w, fed, want, fmt, softplus_fn=softplus):
    dec = Decoder(o, cfg, w, fmt, softplus_fn=softplus_fn)
    t0 = time.perf_counter()
    got = np.stack([dec.step(t) for t in fed])
    s = time.perf_counter() - t0
    g1, g2 = gate.gate_pcc(want, got, gate.PCC_BAR), gate.gate_argmax(want, got, gate.ARGMAX_BAR)
    return dict(fmt=fmt, backend=o.name, tokens=len(fed), seconds=round(s, 2), s_per_token=round(s / len(fed), 4), pcc=g1, argmax=g2, ok=g1["ok"] and g2["ok"], fold_reads=dec.fold_reads), got


def cmd_run(argv):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--card", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--arm", action="append", choices=("bf16", "bfp8"))
    a = p.parse_args(argv)
    if os.environ.get("PUP_CARD_RUN_APPROVED") != "1":
        print("REFUSED: PUP_CARD_RUN_APPROVED is not 1. The operator's yes for this rung comes through the orchestrator.")
        return 3
    if os.environ.get("TT_VISIBLE_DEVICES") != str(a.card):
        print(f"REFUSED: TT_VISIBLE_DEVICES is {os.environ.get('TT_VISIBLE_DEVICES')!r}, not {a.card}: opening the mesh would also initialise the other card")
        return 3
    cfg = ref.small_config()
    w, wrong = ref.random_weights(cfg, 0), ref.random_weights(cfg, 1)
    fed, want = oracle_chain(cfg, w, PROMPT, TOKENS)
    _, other = oracle_chain(cfg, wrong, PROMPT, TOKENS)
    t0 = time.perf_counter()
    o = TtnnOps()
    rows = dict(open_s=round(time.perf_counter() - t0, 2), arms=[])
    try:
        rows["softplus"] = gate_softplus(o)
        print("ROW " + json.dumps(rows["softplus"]), flush=True)
        for fmt in a.arm or ("bf16", "bfp8"):
            row, got = run_arm(o, cfg, w, fed, want, fmt)
            # the comparator on the card's own logits: another seed's logits must fail, in the same invocation
            row["red_other_seed_pcc_ok"] = gate.gate_pcc(other, got)["ok"]
            row["red_other_seed_argmax_ok"] = gate.gate_argmax(other, got)["ok"]
            rows["arms"].append(row)
            print("ROW " + json.dumps(row), flush=True)
    finally:
        o.close()                                                                   # a closed mesh on every path: never leave the board for card-unwedge
    ok = len(rows["arms"]) > 0 and rows["softplus"]["ok"] and all(r["ok"] and not r["red_other_seed_pcc_ok"] for r in rows["arms"])
    rows["verdict"] = "PASS" if ok else "FAIL"
    with open(a.out, "w") as f:
        json.dump(rows, f, indent=1)
    print(f"RUNG {rows['verdict']}")
    return 0 if ok else 1


def selftest():
    fails = []

    def chk(label, ok, extra=""):
        print(f"  {'PASS' if ok else 'FAIL'}  {label} {extra}")
        if not ok:
            fails.append(label)
    cfg = ref.small_config()
    w = ref.random_weights(cfg, 0)
    fed, want = oracle_chain(cfg, w, PROMPT, TOKENS)
    o = NpOps()
    row, got = run_arm(o, cfg, w, fed, want, "bf16")
    chk("the card's decoder code on numpy fp32 passes both gates against the float64 oracle", row["ok"], f"worst PCC {row['pcc']['worst_pcc']:.9f} scale {row['pcc']['worst_scale']:.6f} residual {row['pcc']['worst_residual']:.2e}, argmax {row['argmax']['agree']}")
    chk("PCC is well clear of the bar, so a card failure is not this file's arithmetic", row["pcc"]["worst_pcc"] > 0.9999)
    chk("the fold reads the state once per GDN per token", row["fold_reads"] == sum(1 for t in cfg.layer_types if t == "linear_attention") * len(fed), row["fold_reads"])
    # red: each named mistake fails a gate of this file's, in this invocation
    w2 = dict(w)
    w2["model.language_model.layers.0.linear_attn.dt_bias"] = w["model.language_model.layers.0.linear_attn.dt_bias"] + 3.0
    r, _ = run_arm(o, cfg, w2, fed, want, "bf16")
    chk("red: a shifted dt_bias fails", not r["ok"], f"worst PCC {r['pcc']['worst_pcc']:.4f}")

    def stock(oo, x):
        return np.where(np.asarray(x) < -6.0, 0.0, softplus(oo, x)).astype(np.float32)
    chk("the op gate passes the accurate softplus", gate_softplus(o)["ok"], gate_softplus(o)["worst_abs_err"])
    chk("red: the op gate fails the stock SFPU softplus", not gate_softplus(o, stock)["ok"], gate_softplus(o, stock)["worst_abs_err"])
    # why the op gate exists: this fault gets past the logit gates at this length, in the dead zone it is built to expose
    w3 = dict(w)
    for i, t in enumerate(cfg.layer_types):
        if t == "linear_attention":
            w3[f"model.language_model.layers.{i}.linear_attn.dt_bias"] = np.asarray(w[f"model.language_model.layers.{i}.linear_attn.dt_bias"]) - 8.0
    fed3, want3 = oracle_chain(cfg, w3, PROMPT, TOKENS)
    r, _ = run_arm(o, cfg, w3, fed3, want3, "bf16", softplus_fn=stock)
    chk("the logit gates cannot see the stock softplus in 32 tokens: the op gate is not redundant", r["ok"], f"worst PCC {r['pcc']['worst_pcc']:.6f}")

    class NoRopeDecoder(Decoder):
        def rope(self, x, cos, sin):
            return x
    dec = NoRopeDecoder(o, cfg, w, "bf16")
    got2 = np.stack([dec.step(t) for t in fed])
    chk("red: a decoder without RoPE fails", not gate.gate_pcc(want, got2)["ok"], f"worst PCC {gate.gate_pcc(want, got2)['worst_pcc']:.4f}")
    w4 = ref.random_weights(cfg, 1)
    _, other = oracle_chain(cfg, w4, PROMPT, TOKENS)
    chk("red: the run's own control, another seed's logits, fails", not gate.gate_pcc(other, got)["ok"])
    # the backends cover one op set
    missing = sorted(n for n in vars(NpOps) if not n.startswith("__") and n != "name" and n not in vars(TtnnOps))
    chk("TtnnOps implements every op the decoder uses", missing == [], missing)
    if fails:
        print(f"pup_card_small.py selftest FAIL {len(fails)}")
        return 1
    print("pup_card_small.py selftest PASS")
    return 0


def main(argv):
    if argv == ["--selftest"]:
        return selftest()
    if argv and argv[0] == "run":
        return cmd_run(argv[1:])
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
