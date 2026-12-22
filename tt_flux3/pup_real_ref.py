#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""pup_real_ref.py -- the host side of the upsampler's real-weights card rung: stream the checkpoint, cache the card's tensors, and run the fp32 reference on the card's exact weights. Opens no device.

  python3 -I pup_real_ref.py --selftest                                       numpy only, no checkpoint
  pup_real_ref.py convert --fmt bfp8 --out CACHE                              blackhole-host, ttnn venv: one tensor at a time, checkpoint -> ttnn tile tensor on disk
  pup_real_ref.py ref --case a01 --weights CACHE|raw --oracle DIR --out NPZ   blackhole-host, ttnn venv: fp32 logits and the prefill state; gated against the stock oracle
Both run with TT_VISIBLE_DEVICES=1: ttnn's first tile conversion starts the driver on every visible card even with no mesh open, so an unset variable reaches card 0.

The reference walks the model one LAYER at a time over the whole token chain, not one token at a time over the whole model. A layer's output at token t depends only on its input up to t, so the two orders compute the same numbers, and this one holds
one layer's weights (at most 4 GB, lm_head) where the token order needs 32 GB in fp32. The matmuls run as [T, in] @ [in, out] in one BLAS call. Rejected: pup_decode_ref.Decoder token by token, as in R-F3-PUP-4; it does not fit the unit's 22 GB.
"""
import json
import math
import os
import struct
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import pup_decode_ref as ref    # noqa: E402
import pup_gate as gate         # noqa: E402

try:
    from tt_flux3 import config as f3cfg
except ImportError:
    import config as f3cfg

CHECKPOINT = os.path.join(f3cfg.DEFAULT_PUP_DIR, "model.safetensors")
EMBED = "model.language_model.embed_tokens.weight"
LM_HEAD = "lm_head.weight"
MATRIX_SUFFIXES = ("_proj.weight", "in_proj_qkv.weight", "in_proj_z.weight", "in_proj_a.weight", "in_proj_b.weight", LM_HEAD)


def is_card_matrix(name):
    """The weights the card holds in the block format, as x @ W.T. Everything else (conv taps, gammas, A_log, dt_bias) stays exact in fp32: all of it together is under 2 MB, so the format saves nothing there."""
    return name != EMBED and "visual" not in name and name.endswith(MATRIX_SUFFIXES)


def is_text(name):
    return "visual" not in name


def bf16_bytes_to_f32(raw):
    return (np.asarray(raw, dtype=np.uint32) << 16).view(np.float32)


class Checkpoint:
    """One safetensors file, read tensor by tensor from a memmap. Nothing stays in host RAM between reads."""
    def __init__(self, path=CHECKPOINT):
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.head = json.loads(f.read(n))
        self.head.pop("__metadata__", None)
        self.path, self.base = path, 8 + n

    def names(self):
        return [k for k in self.head if is_text(k)]

    def raw(self, name):
        v = self.head[name]
        if v["dtype"] not in ("BF16", "F32"):
            raise ValueError(f"{name}: dtype {v['dtype']}")
        dt = np.uint16 if v["dtype"] == "BF16" else np.float32
        return np.memmap(self.path, dtype=dt, mode="r", offset=self.base + v["data_offsets"][0], shape=tuple(v["shape"])), v["dtype"]

    def fp32(self, name):
        a, kind = self.raw(name)
        return bf16_bytes_to_f32(a) if kind == "BF16" else np.array(a)

    def row(self, name, i):
        a, kind = self.raw(name)
        return bf16_bytes_to_f32(a[int(i)]) if kind == "BF16" else np.array(a[int(i)])


class RawWeights:
    """The checkpoint's own values in fp32. The reference's sanity arm: it must land on R-F3-PUP-4's fp32 reading."""
    label = "raw"

    def __init__(self, ck):
        self.ck = ck

    def matrix(self, name):
        return self.ck.fp32(name).T

    def small(self, name):
        return self.ck.fp32(name)


class CachedWeights(RawWeights):
    """The matrices exactly as the card holds them: the ttnn tensor file, unpacked by ttnn. Small tensors stay exact, as on the card."""
    def __init__(self, ck, cache):
        super().__init__(ck)
        self.cache, self.label = cache, os.path.basename(cache.rstrip("/"))

    def matrix(self, name):
        import ttnn
        return np.asarray(ttnn.to_torch(ttnn.load_tensor(cache_path(self.cache, name))).float().numpy(), dtype=np.float32)


class DictWeights:
    """A state dict in memory: the selftest's small random model."""
    label = "dict"

    def __init__(self, w):
        self.w = w

    def matrix(self, name):
        return np.asarray(self.w[name], dtype=np.float32).T

    def small(self, name):
        return np.asarray(self.w[name], dtype=np.float32)


def cache_path(cache, name):
    return os.path.join(cache, name.replace("/", "_") + ".tensorbin")


def silu(x):
    return x * (1.0 / (1.0 + np.exp(-x)))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def rms(x, gamma, eps):
    return x * (1.0 / np.sqrt((x * x).mean(-1, keepdims=True) + eps)) * (1.0 + gamma)


def l2(x):
    return x * (1.0 / np.sqrt((x * x).sum(-1, keepdims=True) + 1e-6))


def rotate(x):
    n = x.shape[-1] // 2
    return np.concatenate([-x[..., n:], x[..., :n]], axis=-1)


def rope_all(c, pos):
    """cos, sin per token: [T, r] from positions [T, 3]."""
    tabs = [ref.rope_tables(c, p, np.float32) for p in pos]
    return np.stack([t[0] for t in tabs]), np.stack([t[1] for t in tabs])


def apply_rope(x, cos, sin):
    """x [T, H, hd]; cos, sin [T, r]."""
    r = cos.shape[-1]
    head = x[..., :r]
    return np.concatenate([head * cos[:, None] + rotate(head) * sin[:, None], x[..., r:]], axis=-1)


def gdn_layer(c, W, p, h, keep):
    """One GDN layer over [T, D]. keep = tokens already consumed when the state is saved; -> (output [T, D], the state at that point: conv history and S)."""
    T = h.shape[0]
    qkv = h @ W.matrix(p + "in_proj_qkv.weight")
    z = (h @ W.matrix(p + "in_proj_z.weight")).reshape(T, c.Nv, c.vd)
    b = h @ W.matrix(p + "in_proj_b.weight")
    a = h @ W.matrix(p + "in_proj_a.weight")
    taps = W.small(p + "conv1d.weight")[:, 0, :]
    padded = np.concatenate([np.zeros((c.K - 1, c.C), dtype=np.float32), qkv])
    acc = padded[0:T] * taps[:, 0]
    for j in range(1, c.K):
        acc = acc + padded[j: j + T] * taps[:, j]
    act = silu(acc)
    rep = c.Nv // c.Nk
    q = np.repeat(l2(act[:, :c.key_dim].reshape(T, c.Nk, c.kd)) * (1.0 / math.sqrt(c.kd)), rep, axis=1).astype(np.float32)
    k = np.repeat(l2(act[:, c.key_dim:2 * c.key_dim].reshape(T, c.Nk, c.kd)), rep, axis=1).astype(np.float32)
    v = act[:, 2 * c.key_dim:].reshape(T, c.Nv, c.vd)
    g = -np.exp(W.small(p + "A_log")) * np.logaddexp(np.float32(0.0), a + W.small(p + "dt_bias"))
    d, beta = np.exp(g), sigmoid(b)
    qk = (q * k).sum(-1, keepdims=True)
    S = np.zeros((c.Nv, c.kd, c.vd), dtype=np.float32)
    out = np.empty((T, c.Nv, c.vd), dtype=np.float32)
    state = {}
    for t in range(T):
        if t == keep:
            state = dict(conv=padded[keep: keep + c.K - 1].copy(), S=S.copy())
        qS = np.matmul(q[t][:, None, :], S)[:, 0, :]
        kS = np.matmul(k[t][:, None, :], S)[:, 0, :]
        dt = d[t][:, None]
        delta = beta[t][:, None] * (v[t] - dt * kS)
        S = d[t][:, None, None] * S + k[t][:, :, None] * delta[:, None, :]
        out[t] = dt * qS + qk[t] * delta
    n = out * (1.0 / np.sqrt((out * out).mean(-1, keepdims=True) + c.eps))
    n = W.small(p + "norm.weight") * n * silu(z)
    return n.reshape(T, -1) @ W.matrix(p + "out_proj.weight"), state


def attn_layer(c, W, p, h, cos, sin, keep):
    """One attention layer over [T, D], in the card's grouped form: a key-value head serves Nh // Nkv query heads, so nothing is interleaved. -> (output [T, D], the state: K and V of the first `keep` tokens)."""
    T = h.shape[0]
    qg = (h @ W.matrix(p + "q_proj.weight")).reshape(T, c.Nh, 2 * c.hd)
    q = apply_rope(rms(qg[:, :, :c.hd], W.small(p + "q_norm.weight"), c.eps), cos, sin)
    gate_ = qg[:, :, c.hd:].reshape(T, -1)
    k = apply_rope(rms((h @ W.matrix(p + "k_proj.weight")).reshape(T, c.Nkv, c.hd), W.small(p + "k_norm.weight"), c.eps), cos, sin)
    v = (h @ W.matrix(p + "v_proj.weight")).reshape(T, c.Nkv, c.hd)
    rep = c.Nh // c.Nkv
    out = np.empty((T, c.Nh, c.hd), dtype=np.float32)
    scale = np.float32(c.hd ** -0.5)
    for t in range(T):
        for i in range(c.Nkv):
            sc = (q[t, i * rep:(i + 1) * rep] @ k[:t + 1, i].T) * scale
            wts = np.exp(sc - sc.max(-1, keepdims=True))
            wts = wts / wts.sum(-1, keepdims=True)
            out[t, i * rep:(i + 1) * rep] = wts @ v[:t + 1, i]
    state = dict(K=k[:keep].copy(), V=v[:keep].copy())
    return (out.reshape(T, -1) * sigmoid(gate_)) @ W.matrix(p + "o_proj.weight"), state


def layer_stream(c, W, x, pos, keep, n_logits, progress=None):
    """Teacher-forced logits of the last n_logits tokens of the chain x [T, D] at positions [T, 3], and the per-layer state after the first `keep` tokens. fp32 throughout."""
    cos, sin = rope_all(c, pos)
    h = np.asarray(x, dtype=np.float32).copy()
    states = []
    for i, t in enumerate(c.layer_types):
        p = f"model.language_model.layers.{i}."
        n = rms(h, W.small(p + "input_layernorm.weight"), c.eps)
        if t == "linear_attention":
            dh, st = gdn_layer(c, W, p + "linear_attn.", n, keep)
        else:
            dh, st = attn_layer(c, W, p + "self_attn.", n, cos, sin, keep)
        h = h + dh
        states.append(st)
        n = rms(h, W.small(p + "post_attention_layernorm.weight"), c.eps)
        act = silu(n @ W.matrix(p + "mlp.gate_proj.weight")) * (n @ W.matrix(p + "mlp.up_proj.weight"))
        h = h + act @ W.matrix(p + "mlp.down_proj.weight")
        if progress:
            progress(i)
    h = rms(h[-n_logits:], W.small("model.language_model.norm.weight"), c.eps)
    return h @ W.matrix(LM_HEAD), states


def chain(prefill_x, prefill_pos, tokens, embed_row):
    """The teacher-forced chain: the whole prefill, then each generated token but the last. The last prefill token yields logits[0]. Generated positions continue from the prefill's maximum, on every axis: stock rope_deltas, and on a prompt with images (m07, m08) that is not the token count.
    -> (x [T, D], pos [T, 3])."""
    n_gen = len(tokens) - 1
    x = np.empty((len(prefill_x) + n_gen, prefill_x.shape[1]), dtype=np.float32)
    x[:len(prefill_x)] = prefill_x
    for j, t in enumerate(tokens[:-1]):
        x[len(prefill_x) + j] = embed_row(t)
    next_pos = int(np.max(prefill_pos)) + 1
    tail = np.arange(next_pos, next_pos + n_gen).reshape(-1, 1).repeat(3, axis=1)
    return x, np.concatenate([prefill_pos, tail]).astype(np.int64)


def state_arrays(states):
    """Per-layer state -> flat names, for one npz."""
    out = {}
    for i, st in enumerate(states):
        for k, v in st.items():
            out[f"state_{i}_{k}"] = v
    return out


def top2_gap(row):
    """(top1 - top2) / std of one logits row: how near a tie the token is, the unit of R-F3-PUP-8 and R-F3-PUP-9."""
    a = np.partition(np.asarray(row, dtype=np.float64), -2)[-2:]
    return float((a[1] - a[0]) / np.std(row))


def flip_report(want, got, limit=20):
    """Every argmax flip, with the reference's top-two gap at that token and what each side chose."""
    ra, ga = np.argmax(want, axis=1), np.argmax(got, axis=1)
    return [dict(token=int(i), want=int(ra[i]), got=int(ga[i]), ref_gap=round(top2_gap(want[i]), 5), got_gap=round(top2_gap(got[i]), 5)) for i in np.nonzero(ra != ga)[0][:limit]]


def gates(want, got):
    """The rung's two gates at their own bars, reported with the flips and their gaps."""
    p, a = gate.gate_pcc(want, got), gate.gate_argmax(want, got)
    return dict(pcc=p, argmax=a, flips=flip_report(want, got), ok=p["ok"] and a["ok"])


def require_visible_card():
    """ttnn starts the card driver at its first tile conversion, on every card it can see."""
    if not os.environ.get("TT_VISIBLE_DEVICES"):
        raise SystemExit("REFUSED: set TT_VISIBLE_DEVICES: ttnn's first tile conversion starts the driver on every visible card")


def cmd_convert(a):
    """One tensor at a time: fp32 from the checkpoint, W.T, tiles in the block format, dumped. Resumes over files already there; the rename makes a half-written tensor impossible to mistake for a finished one."""
    require_visible_card()
    import torch
    import ttnn
    ck = Checkpoint(a.checkpoint)
    os.makedirs(a.out, exist_ok=True)
    dtype = dict(bfp8=ttnn.bfloat8_b, bf16=ttnn.bfloat16)[a.fmt]
    names = [k for k in ck.names() if is_card_matrix(k)]
    t_all = time.perf_counter()
    rows = []
    for j, name in enumerate(names):
        path = cache_path(a.out, name)
        if os.path.exists(path):
            continue
        t0 = time.perf_counter()
        wt = ck.fp32(name).T
        host = ttnn.from_torch(torch.from_numpy(np.array(wt)), dtype=dtype, layout=ttnn.TILE_LAYOUT)
        del wt
        part = path + ".part.tensorbin"                                             # ttnn refuses any other extension
        ttnn.dump_tensor(part, host)
        del host
        os.replace(part, path)
        rows.append(dict(name=name, gb=round(os.path.getsize(path) / 1e9, 4), s=round(time.perf_counter() - t0, 2)))
        print(f"[{j + 1}/{len(names)}] " + json.dumps(rows[-1]), flush=True)
    total = sum(os.path.getsize(cache_path(a.out, k)) for k in names)
    summary = dict(fmt=a.fmt, tensors=len(names), gb=round(total / 1e9, 3), s=round(time.perf_counter() - t_all, 1), rss_gb=round(__import__("resource").getrusage(0).ru_maxrss / 1048576, 2))
    with open(os.path.join(a.out, "MANIFEST.json"), "w") as f:
        json.dump(dict(summary, names=names), f, indent=1)
    print("CONVERTED " + json.dumps(summary), flush=True)
    return 0


def cmd_ref(a):
    if a.weights != "raw":
        require_visible_card()
    ck = Checkpoint(a.checkpoint)
    W = RawWeights(ck) if a.weights == "raw" else CachedWeights(ck, a.weights)
    z = np.load(f"{a.oracle}/{a.case}.npz")
    tokens, stock = z["tokens"], z["logits"]
    n = min(a.tokens, len(tokens)) if a.tokens else len(tokens)
    tokens, stock = tokens[:n], stock[:n]
    x, pos = chain(z["inputs_embeds"], z["positions"].T, tokens, lambda t: ck.row(EMBED, t))
    N = len(z["inputs_embeds"])
    t0 = time.perf_counter()
    logits, states = layer_stream(ref.Cfg(), W, x, pos, N - 1, n, progress=lambda i: print(f"layer {i} {time.perf_counter() - t0:.1f} s", flush=True))
    s = time.perf_counter() - t0
    g = gates(stock, logits)
    row = dict(case=a.case, weights=W.label, tokens=n, prefill=N, T=len(x), seconds=round(s, 1), rss_gb=round(__import__("resource").getrusage(0).ru_maxrss / 1048576, 2), vs_stock=g)
    np.savez(a.out, logits=logits, tokens=tokens, prefill_x=z["inputs_embeds"][-1], pos=pos[N - 1:], gen_x=x[N:], **state_arrays(states))
    print("ROW " + json.dumps(row), flush=True)
    return 0


def selftest():
    fails = []

    def chk(label, ok, note=""):
        print(f"  {'PASS' if ok else 'FAIL'}  {label} {note}")
        if not ok:
            fails.append(label)
    c = ref.small_config()
    w = ref.random_weights(c, 0)
    W = DictWeights(w)
    emb = w[EMBED]
    r = np.random.default_rng(2)
    ids = r.integers(0, c.vocab, size=20)
    prefill_pos = np.arange(12).reshape(-1, 1).repeat(3, axis=1)
    x, pos = chain(emb[ids[:12]], prefill_pos, ids[12:], lambda t: emb[int(t)])
    chk("chain: the last generated token is not fed, its logits come from the token before it", len(x) == 19 and np.array_equal(x[12], emb[ids[12]]))
    got, states = layer_stream(c, W, x, pos, 11, 8)
    dec = ref.Decoder(c, w, dtype=np.float64)
    want = np.stack([dec.step_embed(x[t], tuple(pos[t])) for t in range(len(x))])[-8:]
    g = gate.gate_pcc(want, got, bar=1 - 1e-6)
    chk("the layer order computes what the token-order decode computes", g["ok"] and gate.gate_argmax(want, got, bar=1.0)["ok"], f"worst PCC {g['worst_pcc']:.10f}")
    chk("the matmul weights stay in the reference's fp32", got.dtype == np.float32)
    gi = next(i for i, t in enumerate(c.layer_types) if t == "linear_attention")
    ai = next(i for i, t in enumerate(c.layer_types) if t == "full_attention")
    chk("the saved state is the token-order decode's own: S", np.allclose(states[gi]["S"], _token_state(c, w, x, pos, gi, 11)["S"], atol=1e-5))
    chk("the saved state is the token-order decode's own: K", np.allclose(states[ai]["K"].swapaxes(0, 1), np.stack(_token_state(c, w, x, pos, ai, 11)["K"], axis=1), atol=1e-5))
    chk("the conv history holds K - 1 rows", states[gi]["conv"].shape == (c.K - 1, c.C))
    img_pos = np.concatenate([np.zeros((3, 3), dtype=np.int64), np.array([[1, 2, 3]] * 3)])
    _, p2 = chain(emb[ids[:6]], img_pos, ids[6:9], lambda t: emb[int(t)])
    chk("generated positions continue from the prefill's maximum, not the token count", p2[6].tolist() == [4, 4, 4] and p2[7].tolist() == [5, 5, 5], p2[6:].tolist())
    # red controls: the wrong thing must fail the gate this file reports
    wrong, _ = layer_stream(c, DictWeights(ref.random_weights(c, 1)), x, pos, 11, 8)
    chk("red: another seed's logits fail", not gates(want, wrong)["ok"])
    bad = dict(w)
    name = f"model.language_model.layers.{gi}.linear_attn.conv1d.weight"
    bad[name] = w[name][:, :, ::-1]
    lg, _ = layer_stream(c, DictWeights(bad), x, pos, 11, 8)
    chk("red: flipped conv taps fail", not gate.gate_pcc(want, lg, bar=0.9999)["ok"])
    pos_off = pos.copy()
    pos_off[-8:] += 500
    lg, _ = layer_stream(c, W, x, pos_off, 11, 8)
    chk("red: positions off by 500 fail", not gate.gate_pcc(want, lg, bar=1 - 1e-6)["ok"])
    # the gap and the flip report
    row = np.array([1.0, 3.0, 2.0, 0.0])
    chk("top-two gap is in logit std", abs(top2_gap(row) - 1.0 / np.std(row)) < 1e-12)
    a = np.array([[0.0, 2.0, 1.0], [5.0, 1.0, 0.0]])
    b = np.array([[0.0, 1.0, 2.0], [5.0, 1.0, 0.0]])
    fl = flip_report(a, b)
    chk("a flip is named with both choices", [(f["token"], f["want"], f["got"]) for f in fl] == [(0, 1, 2)], fl)
    # the streamed reader
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "x.safetensors")
        arr = np.array([[0x3F80, 0xC000], [0x0000, 0x4040]], dtype=np.uint16)
        head = json.dumps({"__metadata__": {}, "a.weight": dict(dtype="BF16", shape=[2, 2], data_offsets=[0, 8]), "model.visual.x": dict(dtype="BF16", shape=[0], data_offsets=[8, 8])}).encode()
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", len(head)) + head + arr.tobytes())
        ck = Checkpoint(path)
        chk("bf16 reads as its exact fp32 value", ck.fp32("a.weight").tolist() == [[1.0, -2.0], [0.0, 3.0]])
        chk("one row reads alone", ck.row("a.weight", 1).tolist() == [0.0, 3.0])
        chk("the vision tower is not a text tensor", ck.names() == ["a.weight"])
    chk("only projections go to the block format", [is_card_matrix(n) for n in ("lm_head.weight", "model.language_model.layers.0.mlp.gate_proj.weight", "model.language_model.layers.0.linear_attn.in_proj_qkv.weight", "model.language_model.layers.0.linear_attn.conv1d.weight", "model.language_model.layers.0.input_layernorm.weight", EMBED, "model.visual.blocks.0.mlp.linear_fc1_proj.weight")] == [True, True, True, False, False, False, False])
    if fails:
        print(f"pup_real_ref.py selftest FAIL {len(fails)}")
        return 1
    print("pup_real_ref.py selftest PASS")
    return 0


def _token_state(c, w, x, pos, layer, keep):
    dec = ref.Decoder(c, w, dtype=np.float64)
    for t in range(keep):
        dec.step_embed(x[t], tuple(pos[t]))
    return dec.state[layer]


def main(argv):
    if argv == ["--selftest"]:
        return selftest()
    import argparse
    p = argparse.ArgumentParser(prog="pup_real_ref.py")
    sub = p.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("convert")
    v.add_argument("--fmt", default="bfp8", choices=("bfp8", "bf16"))
    v.add_argument("--out", required=True)
    v.add_argument("--checkpoint", default=CHECKPOINT)
    e = sub.add_parser("ref")
    e.add_argument("--case", required=True)
    e.add_argument("--weights", required=True)
    e.add_argument("--oracle", required=True)
    e.add_argument("--tokens", type=int, default=0)
    e.add_argument("--out", required=True)
    e.add_argument("--checkpoint", default=CHECKPOINT)
    a = p.parse_args(argv)
    return cmd_convert(a) if a.cmd == "convert" else cmd_ref(a)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
