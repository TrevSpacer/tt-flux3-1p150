#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""pup_card_real.py -- the upsampler's text decode on real weights, one P150: one decode step, run eager and traced, gated against the fp32 reference on the card's own weights. A rung, not a deployment: nothing here is reached by the live path.

  python3 -I pup_card_real.py --selftest                                                                        numpy only: the card's step on the numpy backend, against the reference
  PUP_CARD_RUN_APPROVED=1 pup_real_run.sh 1 <max_s> --case a01 --cache CACHE --ref REF.npz --oracle DIR --out OUT.json        blackhole-host, through the runner, which holds the claim

The prefill runs on the CPU: pup_real_ref.py saves each layer's state after all prefill tokens but the last, this file uploads it, and the card computes from the last prefill token on. Vision and references are out of scope: m07 and m08 start from the oracle's saved embeddings.
CardStep has one shape per token, so the eager arm and the traced arm run the same ops:
  - persistent state (conv history, S, K, V, inputs) is written in place, with ttnn.copy at the end of the step: a trace bakes buffer addresses
  - K and V hold a fixed Tcap rows, and a mask hides rows not written yet. Rejected: concat per token, as pup_card_small.Decoder; it cannot be traced, and in eager it re-tiles the whole cache per token
  - a K-V head serves its Nh // Nkv query heads in one batched matmul over [1, Nkv, Tcap, hd], so nothing is interleaved. Rejected: repeat_interleave of K and V, which reads and writes the cache four times over
Math locked before speed: HiFi4, fp32 dest, every activation fp32, every intermediate DRAM interleaved. Weights: projections and lm_head bfp8; conv taps, gammas, exp(A_log) and dt_bias fp32, under 2 MB together, so the format saves nothing there.
"""
import json
import math
import os
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import pup_card_small as pc     # noqa: E402
import pup_decode_ref as ref    # noqa: E402
import pup_gate as gate         # noqa: E402
import pup_real_ref as rr       # noqa: E402

MASK_BIG = 1e4                  # added to a score of a row not written yet, ahead of its exp: scores on real weights stay well inside this, and the mask multiply zeroes the row anyway
TILE = 32
TRACE_REGION = 1_500_000_000    # the region is reserved, not spent: the run reports what the capture used where ttnn can tell


def tile_cap(n):
    return TILE * math.ceil(n / TILE)


class NpRealOps(pc.NpOps):
    """The numpy backend with the in-place writes a traced step needs."""
    name = "numpy-fp32-real"

    def write(self, dst, arr):
        dst[...] = np.asarray(arr, dtype=np.float32)

    def copy(self, src, dst):
        dst[...] = src

    def sync(self):
        pass


class TtnnRealOps(pc.TtnnOps):
    def write(self, dst, arr):
        host = self.t.from_torch(self.torch.from_numpy(np.array(arr, dtype=np.float32)), dtype=self.t.float32, layout=self.t.TILE_LAYOUT)
        self.t.copy_host_to_device_tensor(host, dst)

    def copy(self, src, dst):
        self.t.copy(src, dst)

    def sync(self):
        self.t.synchronize_device(self.dev)

    def load(self, path):
        return self.t.load_tensor(path, device=self.dev)

    def dram_gb(self):
        """Bytes allocated on the card's DRAM now, read from the allocator."""
        return self.allocated_gb(self.t.BufferType.DRAM)

    def trace_gb(self):
        """Bytes the captured traces hold in the reserved trace region, read from its allocator."""
        return self.allocated_gb(self.t.BufferType.TRACE)

    def allocated_gb(self, kind):
        v = self.t.get_memory_view(self.dev, kind)
        return round(v.num_banks * v.total_bytes_allocated_per_bank / 1e9, 4)

    def set_fidelity(self, name):
        """Fidelity of every matmul and reduce in the step, fp32 dest kept. Set before the step runs: a program is cached with its config."""
        self.kc = self.t.init_device_compute_kernel_config(self.dev.arch(), math_fidelity=getattr(self.t.MathFidelity, name), math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False)


class CardStep:
    """One decode step at one fixed shape, over persistent tensors. matrix(name) gives a weight W.T on the backend; small(name) gives a small tensor as fp32 numpy."""
    def __init__(self, o, c, matrix, small, tcap):
        self.o, self.c, self.tcap = o, c, tcap
        self.r = 2 * (int(c.hd * c.partial) // 2)
        self.d = {}
        self.layers = []
        for i, t in enumerate(c.layer_types):
            p = f"model.language_model.layers.{i}."
            self.fold_gamma(small, p + "input_layernorm.weight", (1, -1))
            self.fold_gamma(small, p + "post_attention_layernorm.weight", (1, -1))
            for m in ("gate", "up", "down"):
                self.d[f"{p}mlp.{m}_proj.weight"] = matrix(f"{p}mlp.{m}_proj.weight")
            if t == "linear_attention":
                q = p + "linear_attn."
                for m in ("qkv", "z", "a", "b"):
                    self.d[f"{q}in_proj_{m}.weight"] = matrix(f"{q}in_proj_{m}.weight")
                self.d[q + "out_proj.weight"] = matrix(q + "out_proj.weight")
                conv = small(q + "conv1d.weight")
                self.d[q + "conv1d.weight"] = [o.put(conv[:, 0, j].reshape(1, -1)) for j in range(c.K)]
                self.d[q + "A_log"] = o.put(np.exp(small(q + "A_log")).reshape(1, -1))
                self.d[q + "dt_bias"] = o.put(small(q + "dt_bias").reshape(1, -1))
                self.d[q + "norm.weight"] = o.put(small(q + "norm.weight").reshape(1, 1, -1))     # GDN's gamma is not zero-centered
                self.layers.append(dict(conv=[o.put(np.zeros((1, c.C))) for _ in range(c.K - 1)], S=o.put(np.zeros((1, c.Nv, c.kd, c.vd)))))
            else:
                q = p + "self_attn."
                for m in ("q", "k", "v", "o"):
                    self.d[f"{q}{m}_proj.weight"] = matrix(f"{q}{m}_proj.weight")
                self.fold_gamma(small, q + "q_norm.weight", (1, 1, -1))
                self.fold_gamma(small, q + "k_norm.weight", (1, 1, -1))
                self.layers.append(dict(K=o.put(np.zeros((1, c.Nkv, tcap, c.hd))), V=o.put(np.zeros((1, c.Nkv, tcap, c.hd)))))
        self.fold_gamma(small, "model.language_model.norm.weight", (1, -1))
        self.d[rr.LM_HEAD] = matrix(rr.LM_HEAD)
        self.in_h = o.put(np.zeros((1, c.D)))
        self.in_cos, self.in_sin = o.put(np.zeros((1, 1, self.r))), o.put(np.zeros((1, 1, self.r)))
        self.in_e, self.in_m = o.put(np.zeros((1, 1, tcap, 1))), o.put(np.zeros((1, 1, tcap, 1)))

    def fold_gamma(self, small, name, shape):
        self.d[name] = self.o.put((1.0 + small(name)).reshape(shape))                                 # zero-centered gamma, 1 + w in fp32 before upload

    def load_state(self, get):
        """Write the state after the CPU prefill. get(layer, name) -> array or None; None means an empty layer (no prefill yet)."""
        c, o = self.c, self.o
        for i, t in enumerate(c.layer_types):
            st = self.layers[i]
            if t == "linear_attention":
                conv, S = get(i, "conv"), get(i, "S")
                for j in range(c.K - 1):
                    o.write(st["conv"][j], conv[j].reshape(1, -1) if conv is not None else np.zeros((1, c.C)))
                o.write(st["S"], S[None] if S is not None else np.zeros((1, c.Nv, c.kd, c.vd)))
            else:
                for name in ("K", "V"):
                    a, full = get(i, name), np.zeros((1, c.Nkv, self.tcap, c.hd), dtype=np.float32)
                    if a is not None and len(a):
                        full[0, :, :len(a)] = a.swapaxes(0, 1)
                    o.write(st[name], full)

    def set_inputs(self, x, pos3, row):
        """Write one token's inputs: its embedding row, its RoPE, and which cache row it takes."""
        o, c = self.o, self.c
        cos, sin = ref.rope_tables(c, tuple(int(v) for v in pos3), np.float32)
        e = np.zeros((1, 1, self.tcap, 1), dtype=np.float32)
        e[0, 0, row, 0] = 1.0
        m = np.zeros_like(e)
        m[0, 0, :row + 1, 0] = 1.0
        o.write(self.in_h, np.asarray(x, dtype=np.float32).reshape(1, -1))
        o.write(self.in_cos, cos.reshape(1, 1, -1))
        o.write(self.in_sin, sin.reshape(1, 1, -1))
        o.write(self.in_e, e)
        o.write(self.in_m, m)

    def rms(self, x, gamma):
        return self.o.mul(self.o.mul(x, pc.rsqrt_mean(self.o, x, self.c.eps)), gamma)

    def gdn(self, i, h):
        o, c, st = self.o, self.c, self.layers[i]
        p = f"model.language_model.layers.{i}.linear_attn."
        qkv = o.mm(h, self.d[p + "in_proj_qkv.weight"])
        z = o.reshape(o.mm(h, self.d[p + "in_proj_z.weight"]), (1, c.Nv, c.vd))
        b = o.mm(h, self.d[p + "in_proj_b.weight"])
        a = o.mm(h, self.d[p + "in_proj_a.weight"])
        hist = st["conv"]
        taps = hist + [qkv]
        acc = None
        for j, t in enumerate(taps):
            term = o.mul(t, self.d[p + "conv1d.weight"][j])
            acc = term if acc is None else o.add(acc, term)
        act = pc.silu(o, acc)
        q = o.reshape(o.slice(act, 1, 0, c.key_dim), (1, c.Nk, c.kd))
        k = o.reshape(o.slice(act, 1, c.key_dim, 2 * c.key_dim), (1, c.Nk, c.kd))
        v = o.reshape(o.slice(act, 1, 2 * c.key_dim, c.C), (1, c.Nv, c.vd))
        rep = c.Nv // c.Nk
        q = o.mul(o.mul(q, pc.rsqrt_mean(o, q, 1e-6, lambda y, d: o.rsum(y, d))), 1.0 / math.sqrt(c.kd))
        k = o.mul(k, pc.rsqrt_mean(o, k, 1e-6, lambda y, d: o.rsum(y, d)))
        q, k = o.repeat(q, rep, 1), o.repeat(k, rep, 1)
        g = o.neg(o.mul(self.d[p + "A_log"], pc.softplus(o, o.add(a, self.d[p + "dt_bias"]))))
        d = o.reshape(o.exp(g), (1, c.Nv, 1))
        beta = o.reshape(pc.sigmoid(o, b), (1, c.Nv, 1))
        S = st["S"]
        qr, kr = o.reshape(q, (1, c.Nv, 1, c.kd)), o.reshape(k, (1, c.Nv, 1, c.kd))
        both = o.mm(o.concat([qr, kr], 2), S)                                                         # the fold: [q; k] @ S, one state read
        qS = o.reshape(o.slice(both, 2, 0, 1), (1, c.Nv, c.vd))
        kS = o.reshape(o.slice(both, 2, 1, 2), (1, c.Nv, c.vd))
        delta = o.mul(beta, o.sub(v, o.mul(d, kS)))
        d4 = o.reshape(d, (1, c.Nv, 1, 1))
        S_new = o.add(o.mul(d4, S), o.mm(o.reshape(k, (1, c.Nv, c.kd, 1)), o.reshape(delta, (1, c.Nv, 1, c.vd))))
        qk = o.rsum(o.mul(q, k), -1)
        out = o.add(o.mul(d, qS), o.mul(qk, delta))
        n = o.mul(out, pc.rsqrt_mean(o, out, c.eps))
        n = o.mul(o.mul(self.d[p + "norm.weight"], n), pc.silu(o, z))
        result = o.mm(o.reshape(n, (1, c.Nv * c.vd)), self.d[p + "out_proj.weight"])
        o.copy(S_new, S)
        for j in range(c.K - 2):                                                                      # oldest first: each row moves before it is overwritten
            o.copy(hist[j + 1], hist[j])
        o.copy(qkv, hist[c.K - 2])
        return result

    def rope(self, x):
        o = self.o
        r, n = self.r, self.r // 2
        xr = o.slice(x, 2, 0, r)
        rot = o.concat([o.neg(o.slice(xr, 2, n, r)), o.slice(xr, 2, 0, n)], 2)
        return o.concat([o.add(o.mul(xr, self.in_cos), o.mul(rot, self.in_sin)), o.slice(x, 2, r, self.c.hd)], 2)

    def attn(self, i, h):
        o, c, st = self.o, self.c, self.layers[i]
        p = f"model.language_model.layers.{i}.self_attn."
        qg = o.reshape(o.mm(h, self.d[p + "q_proj.weight"]), (1, c.Nh, 2 * c.hd))
        q, gate_ = o.slice(qg, 2, 0, c.hd), o.reshape(o.slice(qg, 2, c.hd, 2 * c.hd), (1, c.Nh * c.hd))
        q = self.rope(self.rms(q, self.d[p + "q_norm.weight"]))
        k = self.rope(self.rms(o.reshape(o.mm(h, self.d[p + "k_proj.weight"]), (1, c.Nkv, c.hd)), self.d[p + "k_norm.weight"]))
        v = o.reshape(o.mm(h, self.d[p + "v_proj.weight"]), (1, c.Nkv, c.hd))
        k4, v4 = o.reshape(k, (1, c.Nkv, 1, c.hd)), o.reshape(v, (1, c.Nkv, 1, c.hd))
        K = o.add(o.mul(st["K"], self.keep), o.mul(k4, self.in_e))
        V = o.add(o.mul(st["V"], self.keep), o.mul(v4, self.in_e))
        rep = c.Nh // c.Nkv
        qt = o.swap(o.reshape(q, (1, c.Nkv, rep, c.hd)), -2, -1)
        sc = o.add(o.mul(o.mm(K, qt), c.hd ** -0.5), self.future)                                     # [1, Nkv, Tcap, rep]
        wts = o.mul(o.exp(o.sub(sc, o.rmax(sc, -2))), self.in_m)
        wts = o.div(wts, o.rsum(wts, -2))
        out = o.reshape(o.mm(o.swap(wts, -2, -1), V), (1, c.Nh * c.hd))
        result = o.mm(o.mul(out, pc.sigmoid(o, gate_)), self.d[p + "o_proj.weight"])
        o.copy(K, st["K"])
        o.copy(V, st["V"])
        return result

    def step(self):
        """One token, from the persistent inputs to the logits tensor. No host write and no host read: this is the function a trace captures."""
        o, c = self.o, self.c
        self.keep = o.add(o.neg(self.in_e), 1.0)
        self.future = o.mul(o.sub(self.in_m, 1.0), MASK_BIG)
        h = self.in_h
        for i, t in enumerate(c.layer_types):
            p = f"model.language_model.layers.{i}."
            n = self.rms(h, self.d[p + "input_layernorm.weight"])
            h = o.add(h, self.gdn(i, n) if t == "linear_attention" else self.attn(i, n))
            n = self.rms(h, self.d[p + "post_attention_layernorm.weight"])
            act = o.mul(pc.silu(o, o.mm(n, self.d[p + "mlp.gate_proj.weight"])), o.mm(n, self.d[p + "mlp.up_proj.weight"]))
            h = o.add(h, o.mm(act, self.d[p + "mlp.down_proj.weight"]))
        h = self.rms(h, self.d["model.language_model.norm.weight"])
        return o.mm(h, self.d[rr.LM_HEAD])


def rss_gb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS"):
                return round(int(line.split()[1]) / 1048576, 2)
    return None


def peak_rss_gb():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576, 2)


def stats(ms):
    a = np.asarray(ms, dtype=np.float64)
    if not a.size:
        return None
    return dict(n=int(a.size), median=round(float(np.median(a)), 2), mean=round(float(a.mean()), 2), p90=round(float(np.percentile(a, 90)), 2), min=round(float(a.min()), 2), max=round(float(a.max()), 2)) if a.size else None


def drive_token(step, o, z, j, row0, advance, read=True):
    """One teacher-forced token: write its inputs, advance the card, read its logits unless the token is prefill. -> (logits fp32 or None, device ms, read ms)."""
    x = z["prefill_x"] if j == 0 else z["gen_x"][j - 1]
    t0 = time.perf_counter()
    step.set_inputs(x, z["pos"][j], row0 + j)
    lm = advance()
    o.sync()
    t1 = time.perf_counter()
    got = o.get(lm).reshape(-1).astype(np.float32) if read else None
    return got, (t1 - t0) * 1e3, (time.perf_counter() - t1) * 1e3


def run_eager(step, o, z, n, row0, skip=0):
    """Every token through the ops directly; the first `skip` are prefill and are not read. The first token compiles every program, so it is reported apart."""
    logits, dev, read = [], [], []
    for j in range(skip + n):
        got, d, r = drive_token(step, o, z, j, row0, step.step, read=j >= skip)
        dev.append(d)
        if got is not None:
            logits.append(got)
            read.append(r)
            print(f"eager token {j} device {d:.1f} ms read {r:.1f} ms argmax {int(np.argmax(got))}", flush=True)
    return np.stack(logits), dev, read, None


def run_traced(step, o, z, n, row0, skip=0):
    """Token 0 eager (the program cache is warm from the eager arm or from this call), then capture, which records and does not execute, then replay for the rest; the first `skip` tokens are prefill and are not read."""
    t = o.t
    logits, dev, read = [], [], []
    got, d, r = drive_token(step, o, z, 0, row0, step.step, read=skip == 0)
    dev.append(d)
    if got is not None:
        logits.append(got)
        read.append(r)
    t0 = time.perf_counter()
    tid = t.begin_trace_capture(o.dev, cq_id=0)
    lm = step.step()
    t.end_trace_capture(o.dev, tid, cq_id=0)
    capture_s = round(time.perf_counter() - t0, 2)
    print(f"trace captured in {capture_s} s, trace region holds {o.trace_gb()} GB", flush=True)
    try:
        def replay():
            t.execute_trace(o.dev, tid, cq_id=0, blocking=False)
            return lm
        for j in range(1, skip + n):
            got, d, r = drive_token(step, o, z, j, row0, replay, read=j >= skip)
            dev.append(d)
            if got is not None:
                logits.append(got)
                read.append(r)
            if j < 4 or j % 128 == 0:
                print(f"traced token {j} device {d:.2f} ms read {r:.1f} ms", flush=True)
    finally:
        t.release_trace(o.dev, tid)
    return np.stack(logits), dev, read, capture_s


def gate_row(got, want_same, stock, other, n):
    """(a) card vs the numpy reference on the same rounded weights; (b) the format's cost, against the stock oracle; (c) the red controls, in this invocation."""
    m = min(n, len(other))
    return dict(a_vs_same_weights=rr.gates(want_same, got),
                b_vs_stock=rr.gates(stock, got),
                c_red=dict(other_prompt=rr.gates(other[:m], got[:m])["ok"], other_prompt_worst_pcc=gate.gate_pcc(other[:m], got[:m])["worst_pcc"],
                           shifted_token=rr.gates(want_same[:-1], got[1:])["ok"], shifted_worst_pcc=gate.gate_pcc(want_same[:-1], got[1:])["worst_pcc"]))


def card_chain(inputs_embeds, positions, z):
    """The whole chain through the card's step: the oracle's prefill arrays [N, D] and [N, 3], then the reference's generated tokens. Only the inputs come from the CPU."""
    return dict(prefill_x=inputs_embeds[0], gen_x=np.concatenate([inputs_embeds[1:], z["gen_x"]]), pos=np.concatenate([positions[:len(inputs_embeds) - 1], z["pos"]]))


def state_getter(z):
    return lambda i, name: z[f"state_{i}_{name}"] if f"state_{i}_{name}" in z else None


def cmd_run(argv):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--card", type=int, required=True)
    p.add_argument("--case", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--oracle", required=True)
    p.add_argument("--other", default="m07")
    p.add_argument("--tokens", type=int, default=0)
    p.add_argument("--modes", default="eager,trace")
    p.add_argument("--prefill", default="cpu", choices=("cpu", "card"))
    p.add_argument("--fidelity", default="HiFi4", choices=("HiFi4", "HiFi2", "LoFi"))
    p.add_argument("--cold-load", action="store_true", help="evict this cache's clean pages first, so the load reads the disk")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if os.environ.get("PUP_CARD_RUN_APPROVED") != "1":
        print("REFUSED: PUP_CARD_RUN_APPROVED is not 1.")
        return 3
    if os.environ.get("TT_VISIBLE_DEVICES") != str(a.card):
        print(f"REFUSED: TT_VISIBLE_DEVICES is {os.environ.get('TT_VISIBLE_DEVICES')!r}, not {a.card}")
        return 3
    c = ref.Cfg()
    ck = rr.Checkpoint()
    z_ref = np.load(a.ref)
    z = dict(prefill_x=z_ref["prefill_x"], gen_x=z_ref["gen_x"], pos=z_ref["pos"])
    state = {k: z_ref[k] for k in z_ref.files if k.startswith("state_")}
    want = z_ref["logits"]
    n = min(a.tokens, len(want)) if a.tokens else len(want)
    want = want[:n]
    orc = np.load(f"{a.oracle}/{a.case}.npz")
    stock = orc["logits"][:n]
    other = np.load(f"{a.oracle}/{a.other}.npz")["logits"][:n]
    prefill_cpu = len(state[f"state_{c.layer_types.index('full_attention')}_K"])                      # tokens in the CPU's cache: all of the prefill but its last
    tcap = tile_cap(prefill_cpu + len(want))
    if a.prefill == "card":                                                                           # the whole chain through the card's step: nothing comes from the CPU but the inputs
        z = card_chain(orc["inputs_embeds"], orc["positions"].T, z)
        state, row0, skip = {}, 0, prefill_cpu
    else:
        row0, skip = prefill_cpu, 0
    rows = dict(case=a.case, tokens=n, prefill=a.prefill, prefill_tokens=prefill_cpu + 1, tcap=tcap, fidelity=a.fidelity, fmt="bfp8 projections and lm_head; fp32 conv taps, gammas, A_log, dt_bias; fp32 state; fp32 dest; DRAM interleaved", modes=[])
    if a.cold_load:
        for name in os.listdir(a.cache):
            fd = os.open(os.path.join(a.cache, name), os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
    t0 = time.perf_counter()
    o = TtnnRealOps(card_trace_bytes=TRACE_REGION)
    rows["open_s"] = round(time.perf_counter() - t0, 2)
    try:
        o.set_fidelity(a.fidelity)
        rows["softplus"] = pc.gate_softplus(o)
        print("ROW " + json.dumps(rows["softplus"]), flush=True)
        t0 = time.perf_counter()
        step = CardStep(o, c, lambda name: o.load(rr.cache_path(a.cache, name)), ck.fp32, tcap)
        o.sync()                                                                                      # the queue is asynchronous: the weights are on the card only here
        rows["load_s"] = round(time.perf_counter() - t0, 2)
        rows["dram_after_load_gb"] = o.dram_gb()
        rows["rss_after_load_gb"] = rss_gb()
        print("LOADED " + json.dumps({k: rows[k] for k in ("open_s", "load_s", "dram_after_load_gb", "rss_after_load_gb")}), flush=True)
        for mode in a.modes.split(","):
            t0 = time.perf_counter()
            step.load_state(lambda i, name: state.get(f"state_{i}_{name}"))
            state_s = round(time.perf_counter() - t0, 2)
            t0 = time.perf_counter()
            got, dev, read, capture_s = (run_eager if mode == "eager" else run_traced)(step, o, z, n, row0, skip)
            wall_s = round(time.perf_counter() - t0, 1)
            row = dict(mode=mode, state_upload_s=state_s, wall_s=wall_s, capture_s=capture_s, token0_ms=round(dev[0], 1), prefill_ms=stats(dev[1:skip]), device_ms_after_token0=stats(dev[max(1, skip):]), read_ms=stats(read[1:]), dram_gb=o.dram_gb(), trace_gb=o.trace_gb(), rss_gb=rss_gb(), peak_rss_gb=peak_rss_gb(), **gate_row(got, want, stock, other, n))
            rows["modes"].append(row)
            print("ROW " + json.dumps(row), flush=True)
            np.save(f"{a.out}.{mode}.npy", got)
            with open(a.out, "w") as f:
                json.dump(rows, f, indent=1)
    finally:
        o.close()                                                                                     # a closed mesh on every path
    good = rows["softplus"]["ok"] and rows["modes"] and all(r["a_vs_same_weights"]["ok"] and not r["c_red"]["other_prompt"] and not r["c_red"]["shifted_token"] for r in rows["modes"])
    rows["verdict"] = "PASS" if good else "FAIL"
    with open(a.out, "w") as f:
        json.dump(rows, f, indent=1)
    print("RUNG " + rows["verdict"], flush=True)
    return 0 if good else 1


def selftest():
    fails = []

    def chk(label, ok, note=""):
        print(f"  {'PASS' if ok else 'FAIL'}  {label} {note}")
        if not ok:
            fails.append(label)
    c = ref.small_config()
    w = ref.random_weights(c, 0)
    W = rr.DictWeights(w)
    r = np.random.default_rng(3)
    ids = r.integers(0, c.vocab, size=24)
    emb = w[rr.EMBED]
    prefill = 14
    x, pos = rr.chain(emb[ids[:prefill]], np.arange(prefill).reshape(-1, 1).repeat(3, axis=1), ids[prefill:], lambda t: emb[int(t)])
    n = len(ids) - prefill
    want, states = rr.layer_stream(c, W, x, pos, prefill - 1, n)
    stream_z = dict(prefill_x=x[prefill - 1], gen_x=x[prefill:], pos=pos[prefill - 1:])
    state = rr.state_arrays(states)
    o = NpRealOps()
    build = lambda tcap: CardStep(o, c, lambda name: o.put(W.matrix(name)), W.small, tcap)   # noqa: E731

    def run(step, st):
        step.load_state(lambda i, name: st.get(f"state_{i}_{name}"))
        return np.stack([drive_token(step, o, stream_z, j, prefill - 1, step.step)[0] for j in range(n)])
    tcap = tile_cap(len(x))
    chk("the cache capacity is a whole number of tiles", tile_cap(33) == 64 and tile_cap(32) == 32 and tcap % TILE == 0)
    step = build(tcap)
    got = run(step, state)
    g = gate.gate_pcc(want, got, bar=1 - 1e-6)
    chk("the card's step on numpy, from the CPU prefill state, matches the reference", g["ok"] and gate.gate_argmax(want, got, bar=1.0)["ok"], f"worst PCC {g['worst_pcc']:.10f}")
    # the persistent form must not depend on how much spare cache there is: the mask is doing its job
    big = run(build(tcap + 3 * TILE), state)
    chk("spare cache rows change nothing: the mask holds", gate.gate_pcc(got, big, bar=1 - 1e-9)["ok"], f"max diff {float(np.abs(got - big).max()):.2e}")
    # a second load restores the same run: the traced arm reuses the loaded weights
    again = run(step, state)
    chk("reloading the state repeats the run exactly", np.array_equal(got, again))
    # the prefill as one token at a time from an empty state: the same logits as the CPU prefill
    full = build(tcap)
    full.load_state(lambda i, name: None)
    fz = dict(prefill_x=x[0], gen_x=x[1:], pos=pos)
    whole = np.stack([drive_token(full, o, fz, j, 0, full.step)[0] for j in range(len(x))])[-n:]
    chk("a card-side prefill gives the same logits as the CPU's state", gate.gate_pcc(want, whole, bar=1 - 1e-6)["ok"], f"worst PCC {gate.gate_pcc(want, whole, bar=1 - 1e-6)['worst_pcc']:.10f}")
    # the same through the rung's own entry: prefill tokens are stepped and not read, and the oracle's arrays make the chain
    full.load_state(lambda i, name: None)
    skipped, dev, read, _ = run_eager(full, o, card_chain(x[:prefill], pos[:prefill], stream_z), n, 0, prefill - 1)
    chk("--prefill card through the rung's entry reads only the generated tokens", len(skipped) == n and len(dev) == len(x) and len(read) == n and gate.gate_pcc(want, skipped, bar=1 - 1e-6)["ok"], f"{len(skipped)} read of {len(dev)}")
    chk("a statistic of no tokens is absent, not a crash: --prefill cpu has no prefill arm", stats([]) is None and stats([1.0, 3.0])["median"] == 2.0)
    # red: each way the state handoff can go wrong must fail
    bad_state = dict(state)
    gi = next(i for i, t in enumerate(c.layer_types) if t == "linear_attention")
    ai = next(i for i, t in enumerate(c.layer_types) if t == "full_attention")
    bad_state[f"state_{gi}_S"] = np.zeros_like(state[f"state_{gi}_S"])
    chk("red: an empty S fails", not gate.gate_pcc(want, run(build(tcap), bad_state), bar=0.9999)["ok"])
    bad_state = dict(state)
    bad_state[f"state_{gi}_conv"] = state[f"state_{gi}_conv"][::-1].copy()
    chk("red: a reversed conv history fails", not gate.gate_pcc(want, run(build(tcap), bad_state), bar=1 - 1e-6)["ok"])
    bad_state = dict(state)
    bad_state[f"state_{ai}_K"] = state[f"state_{ai}_K"][:-1]
    chk("red: a cache one row short fails", not gate.gate_pcc(want, run(build(tcap), bad_state), bar=1 - 1e-6)["ok"])
    other, _ = rr.layer_stream(c, rr.DictWeights(ref.random_weights(c, 1)), x, pos, prefill - 1, n)
    rg = gate_row(got, want, want, other, n)
    chk("the rung's own gates: the same logits pass", rg["a_vs_same_weights"]["ok"])
    chk("red: another model's logits fail in the same row", not rg["c_red"]["other_prompt"], f"worst {rg['c_red']['other_prompt_worst_pcc']:.4f}")
    chk("red: a token shift fails in the same row", not rg["c_red"]["shifted_token"], f"worst {rg['c_red']['shifted_worst_pcc']:.4f}")
    chk("the bars are the rung's own", gate.PCC_BAR == 0.99 and gate.ARGMAX_BAR == 0.99)
    missing = sorted(n_ for n_ in vars(NpRealOps) if not n_.startswith("__") and n_ != "name" and n_ not in vars(TtnnRealOps))
    chk("the card backend implements every in-place op", missing == [], missing)
    if fails:
        print(f"pup_card_real.py selftest FAIL {len(fails)}")
        return 1
    print("pup_card_real.py selftest PASS")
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
