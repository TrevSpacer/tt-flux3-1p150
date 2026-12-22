#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""hw2_prefill.py -- the upsampler's prefill on one P150 (rung P1 of h3-f3-hw2): every prompt and reference token through the 32 language layers in one eager pass, the state read back to
host RAM and handed to M1's batched decode through BatchStep.load_rows. A rung, not a deployment: nothing here is reached by the live path.

  python3 -I hw2_prefill.py --selftest                                                                       numpy only: the small model against pup_real_ref.layer_stream
  PUP_CARD_RUN_APPROVED=1 hw2_run.sh prefill <card 0|1> <max_s> --cache DIR --refs DIR --oracle DIR --free DIR --cpu-prefill JSONL --out DIR [--cases a01,m07,m08] [--chunks 64,128] [--stage0-only] [--mm split|plain]

The math (blueprint section 4): GDN layers by the chunked WY form of the gated delta rule, with the cumulative decays as matmuls of g against 0/1 masks and the per-chunk inverse by
doubling block substitution; attention layers in query blocks of QBLOCK rows against every key up to the block's end. T is padded to a BUCKET multiple; a pad row has g = 0 and beta = 0
(inert in the recurrence) and is causally after every real row (inert in attention). The gated CardStep's rms, rope, projections and decode are reused, not restated.
Rung P1, one card session:
  Stage 0   a 4-layer tile-aligned random model (tile_config) at T = STAGE0_T (two query blocks), per chunk, gated against the fp32 reference; red: A_log + 1 on layer 0 fails
  per arm   per case: a cold and a warm prefill; G-P1-DET (cold == warm), G-P1-STATE (every state name, float64 PCC and scale), two host reds; G-P1-TOKENS (the B1 decode from the
            card's state against free/card_<case>.npz: equal, tie (D15) or fork)
  verdict   pick_arm: the fastest passing arm, 64 within SPEED_TIE; kill when any case's card_s >= its warm CPU prefill_s (H3)
--mm split (default): the prefill's matmuls through split_mm, because ttnn.matmul cuts an fp32 operand toward zero and P1's first Stage 0 read every state ~0.24 % small
(R-F3-HW2-3, R-F3-HW2-DIAG-1); plain keeps ttnn.matmul as is (the red control). The decode is M1's, plain either way.
Exit 0 PASS, 3 refused (nothing written), 5 FAIL or error (summary.json written).
"""
import gc
import json
import math
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import pup_batch as pb          # noqa: E402
import pup_card_real as real    # noqa: E402
import pup_card_small as pc     # noqa: E402
import pup_decode_ref as ref    # noqa: E402
import pup_free as free         # noqa: E402
import pup_gate as gate         # noqa: E402
import pup_real_ref as rr       # noqa: E402

BUCKET = 256                    # D8: one program set per bucket; prompts span ~1-2.4k tokens
CHUNKS = (64, 128)
QBLOCK = 512                    # D9: a block's scores are 67 MB at Tp 2048
STAGE0_T = 600                  # H2: Tp 768, two query blocks
STATE_PCC_BAR = 0.9999
STATE_SCALE_TOL = 1e-3
TOKEN_PCC_BAR = 0.9999
TIE_FACTOR = 2.0                # D15
SPEED_TIE = 0.05
CASES = ("a01", "m07", "m08")


class NpPrefillOps(real.NpRealOps):
    """The numpy backend with the layout moves the conv needs: on numpy they are no-ops."""
    def to_rm(self, a):
        return a

    def to_tile(self, a):
        return a

    def put_rm(self, a):
        return np.asarray(a, dtype=np.float32)

    def hi(self, a):
        """a on the bf16 grid (round to nearest even), as fp32."""
        u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32).astype(np.uint64)
        return (((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16).astype(np.uint32).view(np.float32)

    def on_grid(self, w):
        return bool(np.array_equal(self.hi(w), w))


class TtnnPrefillOps(real.TtnnRealOps):
    def to_rm(self, a):
        return self.t.to_layout(a, self.t.ROW_MAJOR_LAYOUT, memory_config=self.mem)

    def to_tile(self, a):
        return self.t.to_layout(a, self.t.TILE_LAYOUT, memory_config=self.mem)

    def put_rm(self, a):
        return self.t.from_torch(self.torch.from_numpy(np.array(a, dtype=np.float32)), dtype=self.t.float32, layout=self.t.ROW_MAJOR_LAYOUT, device=self.dev, memory_config=self.mem)

    def hi(self, a):
        """a on the bf16 grid, back in fp32: exact in either matmul source register."""
        return self.t.typecast(self.t.typecast(a, self.t.bfloat16, memory_config=self.mem), self.t.float32, memory_config=self.mem)

    def on_grid(self, w):
        """A bf16 or block-float tensor (the bfp8 weight cache, pup_real_ref.py cmd_convert) is already on the grid; only fp32 has a remainder."""
        return w.dtype != self.t.float32


MM_MODES = ("split", "plain")


def split_mm(a, b, *, mm, hi, sub, add, b_split=None):
    """a @ b to ~2^-16 from products whose operands the card's matmul reads exactly. ttnn.matmul cuts an fp32 operand toward zero (~9 mantissa bits on in0, 10 on in1;
    R-F3-HW2-DIAG-1), which shrinks every product ~0.1 %. hi is the bf16 grid, sub the exact fp32 difference: a = ah + al, b = bh + bl, and a @ b ~ ah@bh + ah@bl + al@bh
    (al@bl, ~2^-16 of the product, is dropped). b_split: b's (bh, bl) split once by the caller; bl None when b is on the grid (a bfp8 or bf16 weight, a 0/1 mask): two products."""
    ah = hi(a)
    al = sub(a, ah)
    if b_split is None:
        bh = hi(b)
        bl = sub(b, bh)
    else:
        bh, bl = b_split
    out = mm(ah, bh)
    if bl is not None:
        out = add(out, mm(ah, bl))
    return add(out, mm(al, bh))


class SplitMmOps:
    """The prefill's op set: mm through split_mm on the backend's own primitives (its matmul keeps the session's kernel config and fidelity); every other name is the backend's.
    The decode keeps the plain backend: run_p1 hands decode `o`, not this."""
    def __init__(self, base):
        self.base = base
        self.known = {}                                                         # id -> (tensor, bh, bl); the tensor is held, so its id cannot be reused while known

    def __getattr__(self, name):
        return getattr(self.__dict__["base"], name)

    def split_once(self, w, on_grid=None):
        """Split a right-hand operand the prefill reuses (a weight, a mask) once, at build. -> w."""
        if id(w) not in self.known:
            b = self.base
            if b.on_grid(w) if on_grid is None else on_grid:
                self.known[id(w)] = (w, w, None)
            else:
                bh = b.hi(w)
                self.known[id(w)] = (w, bh, b.sub(w, bh))
        return w

    def mm(self, a, b):
        k = self.known.get(id(b))
        b0 = self.base
        return split_mm(a, b, mm=b0.mm, hi=b0.hi, sub=b0.sub, add=b0.add, b_split=None if k is None else k[1:])


def prefill_ops(o, mm):
    """The op set a PrefillStep runs on: the backend itself (plain) or its split-matmul wrap (split, the default since R-F3-HW2-DIAG-1)."""
    if mm not in MM_MODES:
        raise ValueError(f"--mm takes {'|'.join(MM_MODES)}, not {mm!r}")
    return SplitMmOps(o) if mm == "split" else o


def bucket(T, rows=BUCKET):
    return rows * math.ceil(T / rows)


def tile_config():
    """Stage 0's model: the real kernel shapes at 1/16 of the width, every dim tile-aligned, GDN x3 then attention."""
    return ref.Cfg(D=256, M=512, vocab=256, layer_types=["linear_attention"] * 3 + ["full_attention"], hd=256, Nh=4, Nkv=2, kd=128, Nk=2, Nv=4, vd=128, K=4, eps=1e-6, theta=1e7,
                   partial=0.25, mrope=(11, 11, 10))


def chunk_masks(C):
    """The 0/1 constants of one chunk size, as numpy (blueprint section 4). PAIR[u, t*C+s] = 1 iff s < u <= t, so g @ PAIR is G_t - G_s with no cancellation (D4)."""
    lv = int(round(math.log2(C)))
    if 2 ** lv != C:
        raise ValueError(f"chunk {C} is not a power of two")
    u = np.arange(C)
    t_, v_ = u[:, None], u[None, :]
    return dict(U_incl=u[:, None] <= u[None, :], L_strict=u[:, None] > u[None, :],
                PAIR=((u[:, None, None] > u[None, None, :]) & (u[:, None, None] <= u[None, :, None])).reshape(C, C * C), ones_col=np.ones((C, 1)),
                Ls4=(t_ > v_)[None, None], Li4=(t_ >= v_)[None, None], eye4=np.eye(C)[None, None],
                dmasks=[(((t_ >> (s + 1)) == (v_ >> (s + 1))) & ((t_ >> s) != (v_ >> s)) & (t_ > v_))[None, None] for s in range(lv)])


def chunk_consts(o, C):
    m = chunk_masks(C)
    put = lambda a: o.put(np.asarray(a, dtype=np.float32))   # noqa: E731
    return {k: ([put(x) for x in v] if k == "dmasks" else put(v)) for k, v in m.items()}


def tri_inverse(o, A, eye4, dmasks):
    """(I + A)^-1 for a strictly lower A, by doubling block substitution (D5): the block-diagonal inverse at size 2, then each level fills the lower-left block of every 2^(s+1) block
    with -T22 A21 T11. Never forms a power of A."""
    T = o.neg(o.sub(o.mul(A, dmasks[0]), eye4))
    for m in dmasks[1:]:
        T = o.sub(T, o.mm(o.mm(T, o.mul(A, m)), T))
    return T


class PrefillStep(real.CardStep):
    """The prefill at one chunk size over a bucket of rows. The weights and small tensors are CardStep's own (tcap = one tile keeps its unused decode buffers small)."""
    def __init__(self, o, c, matrix, small, chunk, qblock=QBLOCK, bucket_rows=BUCKET):
        once = getattr(o, "split_once", None)                                  # split ops (prefill_ops): every weight and decay mask split once, here, not per call
        super().__init__(o, c, (lambda nm: once(matrix(nm))) if once else matrix, small, real.TILE)
        self.chunk, self.qblock, self.bucket_rows = chunk, qblock, bucket_rows
        self.k = chunk_consts(o, chunk)
        if once:
            for m in ("U_incl", "PAIR", "ones_col", "L_strict"):
                once(self.k[m], on_grid=True)
        self.zpad = o.put_rm(np.zeros((c.K - 1, c.C)))
        self.S0 = o.put(np.zeros((c.Nv, 1, c.kd, c.vd)))
        self.nw4 = {i: o.reshape(self.d[f"model.language_model.layers.{i}.linear_attn.norm.weight"], (1, 1, 1, c.vd)) for i, t in enumerate(c.layer_types) if t == "linear_attention"}
        self.blocks = {}

    def block_masks(self, Tp):
        if Tp not in self.blocks:
            out = []
            for q0 in range(0, Tp, self.qblock):
                q1 = min(q0 + self.qblock, Tp)
                tril = (np.arange(q1)[None, :] <= (q0 + np.arange(q1 - q0))[:, None]).astype(np.float32)
                out.append((q0, q1, self.o.put(tril.reshape(1, 1, q1 - q0, q1)), self.o.put(((tril - 1.0) * real.MASK_BIG).reshape(1, 1, q1 - q0, q1))))
            self.blocks[Tp] = out
        return self.blocks[Tp]

    def run(self, x, pos3, probe=None, pad_fill=0.0):
        """x [T, D] fp32, pos3 [3, T]. -> (state arrays named as rr.state_arrays, timings). Each phase ends on a sync, so its clock holds its own work."""
        o, c = self.o, self.c
        T = len(x)
        Tp = bucket(T, self.bucket_rows)
        assert Tp % self.chunk == 0, (Tp, self.chunk)
        xp = np.full((Tp, c.D), pad_fill, dtype=np.float32)
        xp[:T] = x
        cos, sin = rr.rope_all(c, np.asarray(pos3).T)
        cp, sp = np.zeros((Tp, 1, self.r), dtype=np.float32), np.zeros((Tp, 1, self.r), dtype=np.float32)
        cp[:T, 0], sp[:T, 0] = cos, sin
        m = np.zeros((Tp, 1), dtype=np.float32)
        m[:T] = 1.0
        t0 = time.perf_counter()
        h = o.put(xp)
        self.in_cos, self.in_sin = o.put(cp), o.put(sp)
        self.in_mask = o.put(m)
        o.sync()
        t1 = time.perf_counter()
        held = {}
        last = len(c.layer_types) - 1
        for i, t in enumerate(c.layer_types):
            p = f"model.language_model.layers.{i}."
            n = self.rms(h, self.d[p + "input_layernorm.weight"])
            dh, held[i] = (self.gdn_prefill if t == "linear_attention" else self.attn_prefill)(i, n, T, Tp)
            h = o.add(h, dh)
            if i < last:                                                       # the last layer's MLP and the final norm feed no state
                n = self.rms(h, self.d[p + "post_attention_layernorm.weight"])
                act = o.mul(pc.silu(o, o.mm(n, self.d[p + "mlp.gate_proj.weight"])), o.mm(n, self.d[p + "mlp.up_proj.weight"]))
                h = o.add(h, o.mm(act, self.d[p + "mlp.down_proj.weight"]))
            if probe:
                probe(i)
        o.sync()
        t2 = time.perf_counter()
        states = {}
        for i, st in held.items():
            if "S" in st:
                states[f"state_{i}_conv"] = np.asarray(o.get(st["conv"]), dtype=np.float32).reshape(c.K - 1, c.C)
                states[f"state_{i}_S"] = np.asarray(o.get(st["S"]), dtype=np.float32).reshape(c.Nv, c.kd, c.vd)
            else:
                states[f"state_{i}_K"] = np.asarray(o.get(st["K"]), dtype=np.float32)[:T]
                states[f"state_{i}_V"] = np.asarray(o.get(st["V"]), dtype=np.float32)[:T]
        t3 = time.perf_counter()
        held.clear()
        return states, dict(T=T, Tp=Tp, chunk=self.chunk, upload_s=round(t1 - t0, 4), prefill_s=round(t2 - t1, 4), readback_s=round(t3 - t2, 4))

    def gdn_prefill(self, i, n, T, Tp):
        o, c, d, k, C = self.o, self.c, self.d, self.k, self.chunk
        p = f"model.language_model.layers.{i}.linear_attn."
        nch, rep = Tp // C, c.Nv // c.Nk
        qkv = o.mm(n, d[p + "in_proj_qkv.weight"])
        z4 = o.reshape(o.mm(n, d[p + "in_proj_z.weight"]), (1, Tp, c.Nv, c.vd))
        b = o.mm(n, d[p + "in_proj_b.weight"])
        a = o.mm(n, d[p + "in_proj_a.weight"])
        taps = d[p + "conv1d.weight"]
        padded = o.concat([self.zpad, o.to_rm(qkv)], 0)                        # D7: row-major history, the reference's tap order (pup_real_ref.py:158-161)
        acc = o.mul(o.to_tile(o.slice(padded, 0, 0, Tp)), taps[0])
        for j in range(1, c.K - 1):
            acc = o.add(acc, o.mul(o.to_tile(o.slice(padded, 0, j, j + Tp)), taps[j]))
        acc = o.add(acc, o.mul(qkv, taps[c.K - 1]))
        conv = o.slice(padded, 0, T, T + c.K - 1)
        act = pc.silu(o, acc)
        q = o.reshape(o.slice(act, 1, 0, c.key_dim), (1, Tp, c.Nk, c.kd))
        kk = o.reshape(o.slice(act, 1, c.key_dim, 2 * c.key_dim), (1, Tp, c.Nk, c.kd))
        v = o.reshape(o.slice(act, 1, 2 * c.key_dim, c.C), (1, Tp, c.Nv, c.vd))
        q = o.mul(o.mul(q, pc.rsqrt_mean(o, q, 1e-6, lambda y, dd: o.rsum(y, dd))), 1.0 / math.sqrt(c.kd))       # the decode's own l2 (pup_card_real.py:176-177)
        kk = o.mul(kk, pc.rsqrt_mean(o, kk, 1e-6, lambda y, dd: o.rsum(y, dd)))
        Q4 = o.reshape(o.repeat(o.swap(q, 1, 2), rep, 1), (c.Nv, nch, C, c.kd))
        K4 = o.reshape(o.repeat(o.swap(kk, 1, 2), rep, 1), (c.Nv, nch, C, c.kd))
        V4 = o.reshape(o.swap(v, 1, 2), (c.Nv, nch, C, c.vd))
        g = o.mul(o.neg(o.mul(pc.softplus(o, o.add(a, d[p + "dt_bias"])), d[p + "A_log"])), self.in_mask)       # d[A_log] holds exp(A_log); a pad's g is 0
        beta = o.mul(pc.sigmoid(o, b), self.in_mask)
        g2 = o.reshape(o.swap(g, 0, 1), (c.Nv * nch, C))
        gam = o.reshape(o.exp(o.mm(g2, k["U_incl"])), (c.Nv, nch, C, 1))
        E = o.exp(o.reshape(o.mm(g2, k["PAIR"]), (c.Nv, nch, C, C)))
        gC = o.reshape(o.exp(o.mm(g2, k["ones_col"])), (c.Nv, nch, 1, 1))
        dec = o.reshape(o.exp(o.mm(g2, k["L_strict"])), (c.Nv, nch, C, 1))
        bcol = o.reshape(o.swap(beta, 0, 1), (c.Nv, nch, C, 1))
        KT = o.swap(K4, -2, -1)
        A = o.mul(o.mul(o.mm(K4, KT), o.mul(E, k["Ls4"])), bcol)
        Tm = tri_inverse(o, A, k["eye4"], k["dmasks"])
        U = o.mm(Tm, o.mul(V4, bcol))
        W = o.mm(Tm, o.mul(K4, o.mul(bcol, gam)))
        P = o.mul(o.mm(Q4, KT), o.mul(E, k["Li4"]))
        Qg = o.mul(Q4, gam)
        KdT = o.swap(o.mul(K4, dec), -2, -1)
        KW = o.mm(KdT, W)
        Bc = o.mm(KdT, U)
        S, starts = self.S0, []
        for ci in range(nch):                                                   # D6: S <- S gC - KW S + Bc
            starts.append(S)
            S = o.add(o.sub(o.mul(S, o.slice(gC, 1, ci, ci + 1)), o.mm(o.slice(KW, 1, ci, ci + 1), S)), o.slice(Bc, 1, ci, ci + 1))
        S_all = o.concat(starts, 1)
        O = o.add(o.mm(o.sub(Qg, o.mm(P, W)), S_all), o.mm(P, U))
        O = o.swap(o.reshape(O, (1, c.Nv, Tp, c.vd)), 1, 2)
        on = o.mul(O, pc.rsqrt_mean(o, O, c.eps))
        on = o.mul(o.mul(on, self.nw4[i]), pc.silu(o, z4))
        dh = o.mm(o.reshape(on, (Tp, c.Nv * c.vd)), d[p + "out_proj.weight"])
        return dh, dict(conv=conv, S=S)

    def attn_prefill(self, i, n, T, Tp):
        o, c, d = self.o, self.c, self.d
        p = f"model.language_model.layers.{i}.self_attn."
        rep = c.Nh // c.Nkv
        qg = o.reshape(o.mm(n, d[p + "q_proj.weight"]), (Tp, c.Nh, 2 * c.hd))
        q = self.rope(self.rms(o.slice(qg, 2, 0, c.hd), d[p + "q_norm.weight"]))
        gate_ = o.reshape(o.slice(qg, 2, c.hd, 2 * c.hd), (Tp, c.Nh * c.hd))
        kk = self.rope(self.rms(o.reshape(o.mm(n, d[p + "k_proj.weight"]), (Tp, c.Nkv, c.hd)), d[p + "k_norm.weight"]))
        v = o.reshape(o.mm(n, d[p + "v_proj.weight"]), (Tp, c.Nkv, c.hd))
        q4 = o.reshape(o.swap(o.reshape(q, (1, Tp, c.Nh, c.hd)), 1, 2), (c.Nkv, rep, Tp, c.hd))
        k4 = o.repeat(o.reshape(o.swap(o.reshape(kk, (1, Tp, c.Nkv, c.hd)), 1, 2), (c.Nkv, 1, Tp, c.hd)), rep, 1)
        v4 = o.repeat(o.reshape(o.swap(o.reshape(v, (1, Tp, c.Nkv, c.hd)), 1, 2), (c.Nkv, 1, Tp, c.hd)), rep, 1)
        kT = o.swap(k4, -2, -1)
        outs = []
        for q0, q1, tril, maskadd in self.block_masks(Tp):
            sc = o.add(o.mul(o.mm(o.slice(q4, 2, q0, q1), o.slice(kT, 3, 0, q1)), c.hd ** -0.5), maskadd)
            w = o.mul(o.exp(o.sub(sc, o.rmax(sc, -1))), tril)
            w = o.div(w, o.rsum(w, -1))
            outs.append(o.mm(w, o.slice(v4, 2, 0, q1)))
        out = o.reshape(o.swap(o.reshape(o.concat(outs, 2), (1, c.Nh, Tp, c.hd)), 1, 2), (Tp, c.Nh * c.hd))
        dh = o.mm(o.mul(out, pc.sigmoid(o, gate_)), d[p + "o_proj.weight"])
        return dh, dict(K=kk, V=v)


def state_gate(got, want, bar=STATE_PCC_BAR, tol=STATE_SCALE_TOL, names=None):
    """Every state name, float64: (PCC, scale of want onto got, residual). A row is ok at pcc >= bar and |1 - scale| <= tol, or when the arrays are equal (a constant array has no PCC)."""
    rows = []
    for n in (names if names is not None else sorted(k for k in want if k.startswith("state_"))):
        g, w = got.get(n), want.get(n)
        if g is None or w is None or np.shape(g) != np.shape(w):
            rows.append(dict(name=n, ok=False, pcc=None, scale=None, res=None, why="missing" if g is None or w is None else f"shape {np.shape(g)} vs {np.shape(w)}"))
            continue
        pcc, s, res = gate.pcc_scale_residual(g, w)
        rows.append(dict(name=n, ok=bool((pcc >= bar and abs(1.0 - s) <= tol) or np.array_equal(g, w)), pcc=pcc, scale=s, res=res))
    worst = min(rows, key=lambda r: -math.inf if r["pcc"] is None else r["pcc"]) if rows else None
    return dict(ok=bool(rows) and all(r["ok"] for r in rows), worst=worst, bar=bar, tol=tol, n=len(rows), failed=[r["name"] for r in rows if not r["ok"]][:8])


class TokenGate:
    """G-P1-TOKENS for one row, fed step by step (H1): no logits row is kept. Each row before the first token difference adds its float64 PCC and max |difference| against the
    reference's row; the fork row itself adds only the reference's top-two margin there, so the prefix measures the path's own noise and not the fork (D15)."""
    def __init__(self, ref_tokens, ref_logits):
        self.ref_tokens = [int(t) for t in ref_tokens]
        self.ref_logits = ref_logits
        self.first_diff = self.margin = self.worst_pcc = None
        self.rows, self.max_abs = 0, 0.0

    def add(self, j, row):
        if self.first_diff is not None or j >= len(self.ref_logits) or j >= len(self.ref_tokens):
            return
        if int(np.argmax(row)) != self.ref_tokens[j]:
            self.first_diff = j
            _, _, v1, v2 = free.top_two(np.asarray(self.ref_logits[j]))
            self.margin = float(v1 - v2)
            return
        want = np.asarray(self.ref_logits[j], dtype=np.float64)
        got = np.asarray(row, dtype=np.float32).astype(np.float64)
        pcc = gate.pcc_scale_residual(want, got)[0]
        self.worst_pcc = pcc if self.worst_pcc is None else min(self.worst_pcc, pcc)
        self.max_abs = max(self.max_abs, float(np.max(np.abs(got - want))))
        self.rows += 1

    def result(self, tokens, stopped=None, ref_stopped=None):
        tokens = [int(t) for t in tokens]
        same_stop = ref_stopped is None or str(stopped) == str(ref_stopped)
        if tokens == self.ref_tokens and same_stop:
            verdict = "equal"
        elif self.first_diff is not None and self.rows > 0 and self.worst_pcc >= TOKEN_PCC_BAR and self.margin <= TIE_FACTOR * self.max_abs:
            verdict = "tie"
        else:
            verdict = "fork"
        return dict(verdict=verdict, ok=verdict != "fork", first_diff=self.first_diff, prefix_pcc=self.worst_pcc, prefix_max_abs=self.max_abs, prefix_rows=self.rows, margin=self.margin,
                    n=len(tokens), ref_n=len(self.ref_tokens), stopped=None if stopped is None else str(stopped), ref_stopped=None if ref_stopped is None else str(ref_stopped))


def token_gate(tokens, logits, ref_tokens, ref_logits, stopped=None, ref_stopped=None):
    tg = TokenGate(ref_tokens, ref_logits)
    for j, row in enumerate(logits):
        tg.add(j, row)
    return tg.result(tokens, stopped, ref_stopped)


def say(s):
    print(s, flush=True)


def decode(o, c, matrix, small, embed_row, firsts, gets, tcap, max_new, sink=None, traced=True, log=say, probe=None):
    """M1's run_phase protocol (pup_batch.py:358-423) for one BatchStep of len(firsts) rows: build, load the rows' states, step 0 eager, capture ahead of step 1, replay.
    probe(label), if given, runs after the build and after the capture. The trace is released and the step dropped in finally, before anything else builds. -> (run or None, info)."""
    b = len(firsts)
    info = dict(b=b, tcap=tcap, traced=traced, error=None, aborted=False)
    box = dict(step=None, tid=None, lm=None, capturing=False)
    run = None
    t_wall = time.perf_counter()
    try:
        t1 = time.perf_counter()
        box["step"] = pb.BatchStep(o, c, matrix, small, tcap, b)
        o.sync()
        info["build_s"] = round(time.perf_counter() - t1, 2)
        info["dram_gb_after_build"] = o.dram_gb() if traced else None
        if probe:
            probe("decode built")
        box["step"].load_rows(list(gets))

        def prepare():
            t2 = time.perf_counter()
            box["capturing"] = True
            box["tid"] = o.t.begin_trace_capture(o.dev, cq_id=0)
            box["lm"] = box["step"].step()
            o.t.end_trace_capture(o.dev, box["tid"], cq_id=0)
            box["capturing"] = False
            info["capture_s"] = round(time.perf_counter() - t2, 2)
            info["trace_gb"] = o.trace_gb()
            if probe:
                probe("decode captured")

        def advance(j):
            if j == 0 or not traced:
                return box["step"].step()
            o.t.execute_trace(o.dev, box["tid"], cq_id=0, blocking=False)
            return box["lm"]

        def progress(j, n_live, d, rd):
            log(f"decode B{b} step {j} live {n_live} device {d:.2f} ms read {rd:.1f} ms")
        run = pb.batch_loop(box["step"], o, list(firsts), embed_row, advance, max_new=max_new, prepare=prepare if traced else None, sink=sink, progress=progress)
        info["price"] = pb.price(run, b)
    except Exception as e:     # never bare: timeout's SIGINT must reach the caller's close
        traceback.print_exc()
        info["error"] = f"{type(e).__name__}: {e}"
        info["aborted"] = box["capturing"]
    finally:
        if box["tid"] is not None:
            try:
                o.t.release_trace(o.dev, box["tid"])
            except Exception as e:
                traceback.print_exc()
                info["error"] = (info["error"] + "; " if info["error"] else "") + f"release_trace {type(e).__name__}: {e}"
                info["aborted"] = True
        box.clear()
        gc.collect()
        info["wall_s"] = round(time.perf_counter() - t_wall, 2)
    return run, info


def firsts_of(E, P):
    """free.prepare_case's hand-off (pup_free.py:146-154) from the oracle's arrays: the prefill is E[:N-1] at P[:, :N-1]; the last prompt token is the decode's step 0."""
    N = len(E)
    return dict(x=np.asarray(E[N - 1], dtype=np.float32), pos=tuple(int(v) for v in np.asarray(P)[:, N - 1]), row0=N - 1, next_pos=free.next_position(P))


def parse_chunks(s):
    out = []
    for part in str(s).split(","):
        if not part.strip().isdigit():
            raise ValueError(f"chunk {part!r} is not a whole number")
        C = int(part)
        if C not in CHUNKS:
            raise ValueError(f"chunk {C} is not one of {', '.join(str(x) for x in CHUNKS)}")
        if C in out:
            raise ValueError(f"chunk {C} is listed twice")
        out.append(C)
    return out


def parse_cases(s):
    cases = [x.strip() for x in str(s).split(",") if x.strip()]
    if len(cases) < 2 or len(set(cases)) != len(cases) or not set(cases) <= set(CASES):
        raise ValueError(f"--cases needs two or more distinct names from {', '.join(CASES)} (the red compares two cases)")
    return cases


def card_s(t):
    return t["upload_s"] + t["prefill_s"] + t["readback_s"]


def pick_arm(arms, cpu_s):
    """arms {C: dict(ok, card_s {case: s})}. The passing arm with the least total card_s; the smallest chunk when it is within SPEED_TIE of that (the smaller transient). kill (H3) is
    any case whose card_s is not under its warm CPU prefill_s. -> dict(chunk, kill, card_s, cpu_s, totals); chunk None when no arm passed."""
    passed = {C: a for C, a in arms.items() if a.get("ok")}
    if not passed:
        return dict(chunk=None, kill=None, card_s=None, cpu_s=cpu_s, totals={})
    tot = {C: float(sum(a["card_s"].values())) for C, a in passed.items()}
    best = min(tot, key=lambda C: (tot[C], C))
    small_c = min(CHUNKS)
    if small_c in tot and tot[small_c] <= tot[best] * (1.0 + SPEED_TIE):
        best = small_c
    cs = passed[best]["card_s"]
    return dict(chunk=best, kill=any(cs[k] >= cpu_s[k] for k in cs), card_s=cs, cpu_s=cpu_s, totals=tot)


def in_use(path):
    return os.path.exists(path) and (not os.path.isdir(path) or bool(os.listdir(path)))


def card_refusal(a):
    """The three refusals every card tool makes first, in this order. -> message or None."""
    if os.environ.get("PUP_CARD_RUN_APPROVED") != "1":
        return "PUP_CARD_RUN_APPROVED is not 1. The operator's yes for this rung comes through the orchestrator."
    if os.environ.get("TT_VISIBLE_DEVICES") != str(a.card):
        return f"TT_VISIBLE_DEVICES is {os.environ.get('TT_VISIBLE_DEVICES')!r}, not {a.card}: opening the mesh would also initialise the other card"
    if in_use(a.out):
        return f"--out {a.out} is in use; a re-run takes a new directory"
    return None


def write_summary(out, summary):
    tmp = os.path.join(out, "summary.json.tmp")
    with open(tmp, "w") as f:
        json.dump(summary, f, indent=1, default=pb.jsonable)
    os.replace(tmp, os.path.join(out, "summary.json"))


def load_p1_inputs(a, cases):
    """Refusals 6-8 and the CPU prep, before the device opens. -> (prep {case: ...}, cpu_s {case: s}) or a refusal string."""
    paths = {case: dict(ref=os.path.join(a.refs, f"ref_{case}_bfp8.npz"), oracle=os.path.join(a.oracle, f"{case}.npz"), free=os.path.join(a.free, f"card_{case}.npz")) for case in cases}
    missing = [v for case in cases for v in (*paths[case].values(), paths[case]["free"] + ".logits.npy")] + [a.cpu_prefill]
    missing = [v for v in missing if not os.path.isfile(v)]
    if missing:
        return f"missing {', '.join(missing)}"
    cpu_s = {}
    with open(a.cpu_prefill) as f:
        for line in f:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and row.get("run") == 1 and row.get("case") in cases and isinstance(row.get("prefill_s"), (int, float)) and not isinstance(row.get("prefill_s"), bool):
                cpu_s[row["case"]] = float(row["prefill_s"])
    lack = [case for case in cases if case not in cpu_s]
    if lack:
        return f"{a.cpu_prefill} has no run == 1 row with a numeric prefill_s for {', '.join(lack)} (R0a)"
    prep = {}
    for case in cases:
        orc = np.load(paths[case]["oracle"])
        E, P = np.asarray(orc["inputs_embeds"], dtype=np.float32), np.asarray(orc["positions"], dtype=np.int64)
        N = len(E)
        fr = pb.load_free(paths[case]["free"])
        tcap = free.capacity(N - 1, len(orc["tokens"]), 0)
        if fr["meta"].get("tcap") != tcap:
            return f"{case}'s own cache size is {tcap}, its free reference ran at {fr['meta'].get('tcap')}"
        zr = np.load(paths[case]["ref"])
        prep[case] = dict(x=E[:N - 1], pos3=P[:, :N - 1], first=firsts_of(E, P), free=fr, tcap=tcap, want={k: zr[k] for k in zr.files if k.startswith("state_")})
    return prep, cpu_s


def stage0(o, chunks, log=say, mm="split"):
    """Stage 0 (N1): the composite card error against fp32 numpy on tile_config, before any real weight is read; red: A_log + 1 on layer 0. mm: prefill_ops' mode. -> dict."""
    o = prefill_ops(o, mm)
    c0 = tile_config()
    W0 = rr.DictWeights(ref.random_weights(c0, 0))
    x0 = np.random.default_rng(0).standard_normal((STAGE0_T + 1, c0.D)).astype(np.float32)
    t = np.arange(STAGE0_T + 1)
    pos0 = np.stack([t, t // 2, t % 7], axis=1).astype(np.int64)
    _, want0 = rr.layer_stream(c0, W0, x0, pos0, STAGE0_T, 1)
    want = rr.state_arrays(want0)
    lname = next(f"model.language_model.layers.{i}.linear_attn.A_log" for i, ty in enumerate(c0.layer_types) if ty == "linear_attention")
    bent = lambda nm: W0.small(nm) + 1.0 if nm == lname else W0.small(nm)    # noqa: E731
    out = dict(T=STAGE0_T, Tp=bucket(STAGE0_T), mm=mm, arms={}, red=None)
    for C in chunks:
        got, tm = PrefillStep(o, c0, lambda nm: o.put(W0.matrix(nm)), W0.small, C).run(x0[:STAGE0_T], pos0[:STAGE0_T].T)
        g = state_gate(got, want)
        out["arms"][str(C)] = dict(gate=g, timing=tm)
        log(f"stage0 C{C} ok {g['ok']} worst {g['worst']}")
    got, _ = PrefillStep(o, c0, lambda nm: o.put(W0.matrix(nm)), bent, chunks[0]).run(x0[:STAGE0_T], pos0[:STAGE0_T].T)
    rg = state_gate(got, want)
    out["red"] = dict(chunk=chunks[0], gate_ok=rg["ok"], worst=rg["worst"], ok=not rg["ok"])
    out["ok"] = all(v["gate"]["ok"] for v in out["arms"].values())
    return out


def run_p1(o, c, matrix, small, embed_row, prep, cpu_s, a, cases, chunks, summary, traced=True, stage0_only=False, log=say, mm="split"):
    """The card job once the device is open: Stage 0, then each arm over every case, the prefill on prefill_ops(o, mm) and the decode on o. summary.json is rewritten after
    every step. -> 0 PASS or 5 FAIL."""
    errors = []
    try:
        summary["stage0"] = stage0(o, chunks, log, mm=mm)
    except Exception as e:
        traceback.print_exc()
        summary["stage0"] = dict(ok=False, error=f"{type(e).__name__}: {e}", red=None)
        errors.append("stage0")
    write_summary(a.out, summary)
    s0 = summary["stage0"]
    s0_ok, s0_red = bool(s0.get("ok")), bool(s0.get("red") and s0["red"]["ok"])
    arms, go = {}, True                                                         # an aborted capture ends the device work (pup_batch.py:429-441)
    if not stage0_only and s0_ok:
        for C in chunks:
            if not go:
                break
            arm = dict(chunk=C, cases={}, ok=False)
            summary["arms"][str(C)] = arm
            step = None
            try:
                step = PrefillStep(prefill_ops(o, mm), c, matrix, small, C)
            except Exception as e:
                traceback.print_exc()
                arm["error"] = f"{type(e).__name__}: {e}"
                errors.append(f"C{C} build")
            for k, case in enumerate(cases):
                if step is None or not go:
                    break
                pr = prep[case]
                row = dict(case=case, error=None)
                arm["cases"][case] = row
                cold = warm = None
                try:
                    cold, row["cold"] = step.run(pr["x"], pr["pos3"])
                    warm, row["warm"] = step.run(pr["x"], pr["pos3"])
                    row["card_s"] = round(card_s(row["warm"]), 4)
                    names = sorted(pr["want"])
                    row["det"] = sorted(cold) == sorted(warm) and all(np.array_equal(cold[n], warm[n]) for n in warm)
                    row["state"] = state_gate(warm, pr["want"])
                    other = prep[cases[(k + 1) % len(cases)]]["want"]
                    sc = [n for n in names if n.endswith(("_S", "_conv"))]
                    cv = [n for n in names if n.endswith("_conv")]
                    rn = state_gate(warm, other, names=sc)
                    rl = state_gate(warm, {n: np.roll(pr["want"][n], 1, axis=0) for n in cv}, names=cv)
                    row["red_next"] = dict(against=cases[(k + 1) % len(cases)], gate_ok=rn["ok"], ok=not rn["ok"])
                    row["red_roll"] = dict(gate_ok=rl["ok"], ok=not rl["ok"])
                    del cold
                    gc.collect()
                    fr = pr["free"]
                    tg = TokenGate(fr["tokens"], fr["logits"])

                    def sink(j, L, live_before, tg=tg):
                        if live_before[0]:
                            tg.add(j, L[0])
                    run, info = decode(o, c, matrix, small, embed_row, [pr["first"]], [lambda i, nm, st=warm: st.get(f"state_{i}_{nm}")], pr["tcap"], free.MAX_NEW_TOKENS,
                                       sink=sink, traced=traced, log=log)
                    row["decode"] = info
                    row["tokens"] = tg.result(run["tokens"][0], run["stopped"][0], fr["stopped"]) if run is not None else None
                    if run is not None:
                        np.savez(os.path.join(a.out, f"p1_{case}_c{C}_b1.npz"), tokens=np.asarray(run["tokens"][0], dtype=np.int64), stopped=np.str_(run["stopped"][0]),
                                 meta=json.dumps(dict(case=case, chunk=C, verdict=row["tokens"]["verdict"]), default=pb.jsonable))
                    if info["error"]:
                        row["error"] = info["error"]
                    if info["aborted"]:
                        go = False
                except Exception as e:
                    traceback.print_exc()
                    row["error"] = f"{type(e).__name__}: {e}"
                finally:
                    cold = warm = None
                    gc.collect()
                row["ok"] = bool(not row["error"] and row.get("det") and row.get("state", {}).get("ok") and row.get("tokens") and row["tokens"]["ok"]
                                 and row["red_next"]["ok"] and row["red_roll"]["ok"])
                if row["error"]:
                    errors.append(f"C{C} {case}")
                write_summary(a.out, summary)
                log("ROW " + json.dumps(dict(chunk=C, case=case, ok=row["ok"], card_s=row.get("card_s"), state_worst=(row.get("state") or {}).get("worst"),
                                             tokens=(row.get("tokens") or {}).get("verdict"), error=row["error"]), default=pb.jsonable))
            step = None
            gc.collect()
            arm["ok"] = len(arm["cases"]) == len(cases) and all(r["ok"] for r in arm["cases"].values())
            arms[C] = dict(ok=arm["ok"], card_s={case: r.get("card_s") for case, r in arm["cases"].items()})
            write_summary(a.out, summary)
    chosen = pick_arm(arms, cpu_s)
    ties = [case for case, r in summary["arms"].get(str(chosen["chunk"]), {}).get("cases", {}).items() if (r.get("tokens") or {}).get("verdict") == "tie"] if chosen["chunk"] else []
    verdict = dict(softplus=bool(summary["softplus"]["ok"]), stage0=s0_ok, stage0_red=s0_red, arms={str(C): v["ok"] for C, v in arms.items()}, chosen=chosen, ties=ties, errors=errors,
                   stage0_only=stage0_only, aborted=not go)
    verdict["pass"] = verdict["softplus"] and s0_ok and s0_red and not errors and go and (stage0_only or chosen["chunk"] is not None)
    summary["verdict"] = verdict
    summary["peak_rss_gb"] = real.peak_rss_gb()
    write_summary(a.out, summary)
    log("VERDICT " + json.dumps(verdict, default=pb.jsonable))
    return 0 if verdict["pass"] else 5


def cmd_run(argv):
    import argparse
    p = argparse.ArgumentParser(prog="hw2_prefill.py run")
    p.add_argument("--card", type=int, required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--refs", required=True)
    p.add_argument("--oracle", required=True)
    p.add_argument("--free", required=True)
    p.add_argument("--cpu-prefill", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cases", default=",".join(CASES))
    p.add_argument("--chunks", default=",".join(str(C) for C in CHUNKS))
    p.add_argument("--stage0-only", action="store_true")
    p.add_argument("--mm", default="split", help="split (default): the prefill's matmuls through split_mm (R-F3-HW2-DIAG-1); plain: ttnn.matmul as is, the red control")
    a = p.parse_args(argv)
    bad = card_refusal(a)
    if bad:
        print(f"REFUSED: {bad}")
        return 3
    if a.mm not in MM_MODES:
        print(f"REFUSED: --mm takes {'|'.join(MM_MODES)}, not {a.mm!r}")
        return 3
    try:
        chunks = parse_chunks(a.chunks)
        cases = parse_cases(a.cases)
    except ValueError as e:
        print(f"REFUSED: {e}")
        return 3
    got = load_p1_inputs(a, cases)
    if isinstance(got, str):
        print(f"REFUSED: {got}")
        return 3
    prep, cpu_s = got
    os.makedirs(a.out, exist_ok=True)
    c = ref.Cfg()
    summary = dict(tool="hw2_prefill.py", rung="P1", card=a.card, cases=cases, chunks=chunks, bucket=BUCKET, qblock=QBLOCK, stage0_T=STAGE0_T, fidelity="HiFi4", mm=a.mm, cpu_prefill_s=cpu_s,
                   own_tcap={k: v["tcap"] for k, v in prep.items()}, T={k: len(v["x"]) for k, v in prep.items()}, stage0=None, arms={}, verdict=None)
    ck = rr.Checkpoint()
    table = free.embed_table(ck)
    embed_row = lambda t: rr.bf16_bytes_to_f32(table[t])   # noqa: E731
    t0 = time.perf_counter()
    o = TtnnPrefillOps(card_trace_bytes=real.TRACE_REGION)
    summary["open_s"] = round(time.perf_counter() - t0, 2)
    try:
        o.set_fidelity("HiFi4")
        summary["softplus"] = pc.gate_softplus(o)
        matrix = pb.memo_matrix(lambda name: o.load(rr.cache_path(a.cache, name)))
        return run_p1(o, c, matrix, ck.fp32, embed_row, prep, cpu_s, a, cases, chunks, summary, traced=True, stage0_only=a.stage0_only, mm=a.mm)
    finally:
        o.close()


def selftest():
    import argparse
    import tempfile
    fails = []

    def chk(label, ok, note=""):
        print(f"  {'PASS' if ok else 'FAIL'}  {label} {note}")
        if not ok:
            fails.append(label)
    o = NpPrefillOps()
    rng = np.random.default_rng(11)
    # 1. the inverse
    C = 64
    eye = np.eye(C)
    km = chunk_masks(C)
    dm = [o.put(m) for m in km["dmasks"]]
    eye4 = o.put(km["eye4"])
    A1 = (0.5 * rng.uniform(-1, 1, (C, C)) * np.tril(np.ones((C, C)), -1)).astype(np.float32)
    Kr = rng.standard_normal((C, 128))
    Kr /= np.linalg.norm(Kr, axis=1, keepdims=True)
    br = rng.uniform(0, 1, C)
    G = np.cumsum(-rng.uniform(0, 0.2, C))
    A2 = (br[:, None] * (Kr @ Kr.T) * np.exp(G[:, None] - G[None, :]) * np.tril(np.ones((C, C)), -1)).astype(np.float32)
    errs = [float(np.max(np.abs(np.asarray(tri_inverse(o, A[None, None], eye4, dm), dtype=np.float64)[0, 0] - np.linalg.inv(eye + A.astype(np.float64))))) for A in (A1, A2)]
    short = float(np.max(np.abs(np.asarray(tri_inverse(o, A1[None, None], eye4, dm[:-1]), dtype=np.float64)[0, 0] - np.linalg.inv(eye + A1.astype(np.float64)))))
    chk("1. tri_inverse = inv(I + A) at C 64 within 1e-5 (random 0.5 U(-1,1); unit keys, beta, decays); red: the last level dropped is off by > 1e-2", max(errs) <= 1e-5 and short > 1e-2,
        f"max abs {errs[0]:.2e} {errs[1]:.2e}, dropped {short:.2e}")
    # 2. the decay masks
    C = 8
    km = chunk_masks(C)
    g = -rng.uniform(0, 1, (5, C))
    Gc = np.cumsum(g, axis=1)
    brute = np.zeros((5, C, C))
    for t in range(C):
        for s in range(t):
            brute[:, t, s] = Gc[:, t] - Gc[:, s]
    suffix = np.flip(np.cumsum(np.flip(g, 1), 1), 1) - g
    pair_bad = ((np.arange(C)[:, None, None] >= np.arange(C)[None, None, :]) & (np.arange(C)[:, None, None] <= np.arange(C)[None, :, None])).reshape(C, C * C)
    ok2 = np.allclose((g @ km["PAIR"]).reshape(5, C, C), brute, atol=1e-12) and np.allclose(g @ km["U_incl"], Gc, atol=1e-12) and np.allclose(g @ km["L_strict"], suffix, atol=1e-12)
    chk("2. g @ PAIR = G_t - G_s (s < t, else 0); g @ U_incl = cumsum; g @ L_strict = the strict suffix; red: PAIR with s <= u differs", ok2 and not np.allclose((g @ pair_bad).reshape(5, C, C), brute))
    # 3. state parity on the small model
    c = ref.small_config()
    w = ref.random_weights(c, 0)
    W = rr.DictWeights(w)

    def mk(weights=W, chunk=4):
        return PrefillStep(o, c, lambda nm: o.put(weights.matrix(nm)), weights.small, chunk, qblock=8, bucket_rows=16)

    def chain(T, seed=3):
        x = np.random.default_rng(seed).standard_normal((T + 1, c.D)).astype(np.float32) * 0.5
        t = np.arange(T + 1)
        return x, np.stack([t, t // 2, t % 5], axis=1).astype(np.int64)
    worst, ok3 = 1.0, True
    for T in (1, 3, 4, 5, 37):
        x, pos = chain(T)
        want = rr.state_arrays(rr.layer_stream(c, W, x, pos, T, 1)[1])
        for C in (4, 8):
            g3 = state_gate(mk(chunk=C).run(x[:T], pos[:T].T)[0], want, bar=1 - 1e-6)
            ok3 = ok3 and g3["ok"]
            worst = min(worst, g3["worst"]["pcc"] if g3["worst"]["pcc"] is not None else -1.0)
    chk("3. the card prefill's state = layer_stream's at T 1, 3, 4, 5, 37, chunks 4 and 8, bucket 16, query block 8 (PCC >= 1 - 1e-6, |1 - scale| <= 1e-3, every name)", ok3, f"worst {worst:.10f}")
    # 4. pads are inert
    x, pos = chain(5)
    s0, _ = mk().run(x[:5], pos[:5].T, pad_fill=0.0)
    s7, _ = mk().run(x[:5], pos[:5].T, pad_fill=7.5)
    chk("4. pads filled 0.0 and 7.5 give array_equal states (H5: a bounded pad never reaches a real row)", sorted(s0) == sorted(s7) and all(np.array_equal(s0[n], s7[n]) for n in s0))
    # 5. reds and the identity floor
    x, pos = chain(37)
    want = rr.state_arrays(rr.layer_stream(c, W, x, pos, 37, 1)[1])
    g0 = next(i for i, t in enumerate(c.layer_types) if t == "linear_attention")
    bent = dict(w)
    bent[f"model.language_model.layers.{g0}.linear_attn.A_log"] = w[f"model.language_model.layers.{g0}.linear_attn.A_log"] + 1.0
    r_alog = state_gate(mk(rr.DictWeights(bent)).run(x[:37], pos[:37].T)[0], want, bar=1 - 1e-6)
    x2, _ = chain(37, seed=4)
    r_x = state_gate(mk().run(x2[:37], pos[:37].T)[0], want, bar=1 - 1e-6)
    floor = state_gate(want, want)
    chk("5. red: A_log + 1 on layer 0 fails; red: another x fails; the identity floor reads worst PCC exactly 1.0", not r_alog["ok"] and not r_x["ok"] and floor["ok"] and floor["worst"]["pcc"] == 1.0,
        f"A_log worst {r_alog['worst']['pcc']:.6f}, x worst {r_x['worst']['pcc']:.6f}")
    # 6. the hand-off to the decode
    emb = w[rr.EMBED]
    T = 11
    x, pos = chain(T)
    E, P = x, pos.T
    first = firsts_of(E, P)
    got, _ = mk().run(E[:T], P[:, :T])
    want = rr.state_arrays(rr.layer_stream(c, W, x, pos, T, 1)[1])
    no = real.NpRealOps()

    def dec(states):
        seen = []

        def sink(j, L, live_before):
            seen.append(L[0].copy())
        run, info = decode(no, c, W.matrix, W.small, lambda t: emb[int(t)], [first], [lambda i, nm: states.get(f"state_{i}_{nm}")], 64, 8, sink=sink, traced=False, log=lambda s: None)
        return run, np.stack(seen) if seen else None, info
    ra, la, ia = dec(got)
    rb, lb, ib = dec(want)
    ok6 = ra is not None and rb is not None and not ia["error"] and len(ra["tokens"][0]) == 8 and ra["tokens"][0].tolist() == rb["tokens"][0].tolist()
    g6 = gate.gate_pcc(np.asarray(lb, dtype=np.float64), np.asarray(la, dtype=np.float64), bar=1 - 1e-6) if ok6 else dict(ok=False, worst_pcc=float("nan"))
    chk("6. the decode from the card prefill's state gives layer_stream-state's 8 tokens, logits PCC >= 1 - 1e-6 (pup_batch follows)", ok6 and g6["ok"], f"worst {g6['worst_pcc']:.10f}")
    # 7. the token gate
    n, V = 12, 40
    rl = np.random.default_rng(7).standard_normal((n, V)).astype(np.float32)
    rl[np.arange(n), np.arange(n) % V] += 4.0
    rt = rl.argmax(1)
    j = 8
    tie_ref = rl.copy()
    a_, b_ = int(rt[j]), (int(rt[j]) + 1) % V
    tie_ref[j, b_] = tie_ref[j, a_] - np.float32(1e-6)
    noise = np.random.default_rng(8).uniform(-1e-5, 1e-5, (n, V)).astype(np.float32)
    card = tie_ref + noise
    card[j, b_], card[j, a_] = tie_ref[j, a_], tie_ref[j, b_]
    ct = card.argmax(1)
    far_ref = tie_ref.copy()
    far_ref[j, b_] = far_ref[j, a_] - np.float32(1.0)
    card_far = far_ref + noise
    card_far[j, b_] = far_ref[j, a_] + np.float32(0.5)
    v_eq = token_gate(rt, rl, rt, rl, "eos", "eos")
    v_tie = token_gate(ct, card, tie_ref.argmax(1), tie_ref)
    v_far = token_gate(card_far.argmax(1), card_far, far_ref.argmax(1), far_ref)
    v_stop = token_gate(rt, rl, rt, rl, "eos", "max_new")
    chk("7. token_gate: equal; a late fork at a 1e-6 margin over 1e-5 prefix noise is a tie; at margin 1.0 a fork; a stop mismatch a fork",
        v_eq["verdict"] == "equal" and v_tie["verdict"] == "tie" and v_tie["first_diff"] == j and v_far["verdict"] == "fork" and v_far["first_diff"] == j and v_stop["verdict"] == "fork"
        and not v_far["ok"] and v_tie["ok"], f"{v_eq['verdict']} {v_tie['verdict']}@{v_tie['first_diff']} {v_far['verdict']} {v_stop['verdict']}")
    # 8. bucket
    chk("8. bucket(1) = 256, bucket(256) = 256, bucket(257) = 512", (bucket(1), bucket(256), bucket(257)) == (256, 256, 512))
    # 9. --chunks
    reds = []
    for s in ("48", "64,64", "x", "512", ""):
        try:
            parse_chunks(s)
            reds.append(s)
        except ValueError:
            pass
    chk("9. parse_chunks reads 64,128; red: 48, 64,64, x, 512 and an empty list raise", parse_chunks("64,128") == [64, 128] and parse_chunks("128") == [128] and not reds, f"accepted {reds}")
    # 10. pick_arm
    cpu = dict(a01=10.0, m07=10.0)
    arm = lambda ok, s64: dict(ok=ok, card_s=dict(a01=s64, m07=s64))   # noqa: E731
    fast = pick_arm({64: arm(True, 2.0), 128: arm(True, 1.0)}, cpu)
    near = pick_arm({64: arm(True, 1.04), 128: arm(True, 1.0)}, cpu)
    far = pick_arm({64: arm(True, 1.06), 128: arm(True, 1.0)}, cpu)
    kill = pick_arm({64: dict(ok=True, card_s=dict(a01=1.0, m07=10.0))}, cpu)
    none = pick_arm({64: arm(False, 1.0), 128: arm(False, 1.0)}, cpu)
    chk("10. pick_arm: the faster arm; a 4% slower 64 wins; a 6% slower 64 loses; kill when one case's card_s >= its cpu_s; no passing arm gives chunk None",
        fast["chunk"] == 128 and not fast["kill"] and near["chunk"] == 64 and far["chunk"] == 128 and kill["kill"] is True and none["chunk"] is None)
    # 11. the P1 job, untraced on numpy: the inputs from files in the card's formats, Stage 0, both arms, the reds, the saves and the verdict
    with tempfile.TemporaryDirectory() as d:
        dirs = {k: os.path.join(d, k) for k in ("refs", "oracle", "free")}
        for v in dirs.values():
            os.makedirs(v)
        cases = list(CASES)
        rows = []
        for k, case in enumerate(cases):
            N = (12, 9, 14)[k]
            ids = np.random.default_rng(20 + k).integers(0, c.vocab, size=N)
            E = emb[ids].astype(np.float32)
            P = np.stack([np.arange(N)] * 3).astype(np.int64)
            P[1:, 2:5] = 2                                                      # an image-like block: the first generated position is max + 1, not N
            stock = np.random.default_rng(30 + k).integers(0, c.vocab, size=6)
            np.savez(os.path.join(dirs["oracle"], f"{case}.npz"), inputs_embeds=E, positions=P, tokens=stock)
            _, sts = rr.layer_stream(c, W, E, P.T, N - 1, 1)
            np.savez(os.path.join(dirs["refs"], f"ref_{case}_bfp8.npz"), **rr.state_arrays(sts))
            tcap = free.capacity(N - 1, len(stock), 0)
            solo = real.CardStep(no, c, lambda nm: no.put(W.matrix(nm)), W.small, tcap)
            solo.load_state((lambda st: lambda i, nm: st.get(f"state_{i}_{nm}"))(rr.state_arrays(sts)))
            f = firsts_of(E, P)
            fr = free.free_loop(solo, no, f["x"], f["pos"], f["next_pos"], f["row0"], lambda t: emb[int(t)], lambda j: solo.step())
            free.save_run(os.path.join(dirs["free"], f"card_{case}.npz"), fr, case=case, tcap=tcap)
            rows.append(dict(case=case, run=0, prefill_s=0.5))
            rows.append(dict(case=case, run=1, prefill_s=1e3))
        cpu_path = os.path.join(d, "cpu.jsonl")
        with open(cpu_path, "w") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))

        def job(name, bend=None):
            out = os.path.join(d, name)
            a = argparse.Namespace(card=1, refs=dirs["refs"], oracle=dirs["oracle"], free=dirs["free"], cpu_prefill=cpu_path, out=out)
            prep, cpu_s = load_p1_inputs(a, cases)
            if bend:
                bend(prep)
            os.makedirs(out)
            summ = dict(softplus=pc.gate_softplus(o), stage0=None, arms={}, verdict=None)
            rc = run_p1(o, c, pb.memo_matrix(lambda nm: o.put(W.matrix(nm))), W.small, lambda t: emb[int(t)], prep, cpu_s, a, cases, list(CHUNKS), summ, traced=False, log=lambda s: None)
            return rc, summ, set(os.listdir(out))
        rc, summ, files = job("p1")
        v = summ["verdict"]
        want_files = {f"p1_{case}_c{C}_b1.npz" for case in cases for C in CHUNKS} | {"summary.json"}
        verdicts = [summ["arms"][str(C)]["cases"][case]["tokens"]["verdict"] for C in CHUNKS for case in cases]
        chk("11. P1 on numpy: Stage 0 and its red, both arms with DET, STATE, TOKENS and both reds on every case, every save, PASS with a chosen chunk",
            rc == 0 and v["pass"] and v["stage0"] and v["stage0_red"] and v["chosen"]["chunk"] in CHUNKS and v["chosen"]["kill"] is False and want_files <= files, f"rc {rc} {verdicts} {v}")

        def bend_state(prep):
            nm = next(n for n in sorted(prep["m07"]["want"]) if n.endswith("_S"))
            prep["m07"]["want"][nm] = prep["m07"]["want"][nm] * np.float32(1.01)
        rc, summ, _ = job("p1-bent", bend_state)
        chk("11b. red: m07's reference S scaled by 1.01 fails G-P1-STATE on both arms and the run, rc 5",
            rc == 5 and not summ["verdict"]["pass"] and summ["verdict"]["chosen"]["chunk"] is None and all(not summ["arms"][str(C)]["cases"]["m07"]["state"]["ok"] for C in CHUNKS), f"rc {rc}")
        a = argparse.Namespace(card=1, refs=dirs["refs"], oracle=dirs["oracle"], free=dirs["free"], cpu_prefill=os.path.join(d, "none.jsonl"), out=os.path.join(d, "x"))
        r1 = load_p1_inputs(a, cases)
        with open(os.path.join(d, "warm0.jsonl"), "w") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows if r["run"] == 0))
        r2 = load_p1_inputs(argparse.Namespace(**dict(vars(a), cpu_prefill=os.path.join(d, "warm0.jsonl"))), cases)
        chk("11c. refusals: a missing jsonl is named; a jsonl with no run == 1 row is refused", isinstance(r1, str) and "none.jsonl" in r1 and isinstance(r2, str) and "run == 1" in r2)
    if fails:
        print(f"hw2_prefill.py selftest FAIL {len(fails)}")
        return 1
    print("hw2_prefill.py selftest PASS")
    return 0


def main(argv):
    if argv[:1] == ["--selftest"]:
        return selftest()
    if argv[:1] == ["run"]:
        return cmd_run(argv[1:])
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
