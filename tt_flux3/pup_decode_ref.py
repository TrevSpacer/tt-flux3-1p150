#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""pup_decode_ref.py -- numpy decode oracle of the FLUX 3 prompt upsampler (text model only), tt-llm-port steps 2 and 3. Read from transformers 5.19.0 modeling_qwen3_5.py, on blackhole-host:
  <venv>/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py: GDN :494-653, gated norm :208-224, delta rule :428-488, attention :739-811, MLP :814-828, RMSNorm :831-848, layer :851-904, RoPE :139-205.

  python3 -I pup_decode_ref.py --selftest                        numpy only: per-sequence decode, batched device blueprint, every red control
  <flux3-venv>/bin/python -I pup_decode_ref.py torchgate         blackhole-host CPU: step 2's gate against Qwen3_5ForCausalLM on the small random config (red control included)
  <flux3-venv>/bin/python -I pup_decode_ref.py realgate --ids IDS.npz --weights model.safetensors --tokens 40 --out OUT.json     blackhole-host CPU: the same oracle on the real weights, against pup_oracle's logits

Decoder: the O(1) recurrent decode. Carries, per layer: GDN (3-tap conv history, recurrent state [h, kd, vd]) or attention (growing K, V). One token in, one logits vector out; never a re-run of a prefix.
BatchedDecoder: the same decode as the device will run it (`decode_batched_ttnn`, step 3). Differences from Decoder, each a planned device op:
  - weights as x @ W.T on [N, 1, D] rows; the conv as four element-wise taps on [N, C] rows, in hist order
  - q, k computed once per key head [N, Nk, kd] and interleaved to Nv only where a matmul needs it (Nv // Nk = 2 here)
  - the GDN fold (the fused kernel `gdn_rec_fused` of the Qwen3.8 stack): qk = [q; k] @ S once, then
        d = exp(g); kS = d * (k @ S); delta = beta * (v - kS); S' = d * S + k.T @ delta; out = d * (q @ S) + (q . k) * delta
    so the state is read once per token, not twice, and the output needs no second read of S'
  - the gate g in fp32 with the accurate softplus. softplus_mode="device_stock" reproduces the stock SFPU defect (0 for x < -6; FINDINGS.md "ROOT CAUSE of the GDN drift"), the red control for it
  - attention q as [N, Nh, hd], K and V caches in [N, Nkv, T, hd], interleaved by Nh // Nkv at the SDPA
"""
import json
import math
import sys
import time

import numpy as np


class Cfg:
    def __init__(self, **k):
        self.D = k.get("D", 4096)                     # hidden_size
        self.M = k.get("M", 12288)                    # intermediate_size
        self.vocab = k.get("vocab", 248320)
        self.layer_types = k.get("layer_types", (["linear_attention"] * 3 + ["full_attention"]) * 8)
        self.hd = k.get("hd", 256)                    # head_dim
        self.Nh = k.get("Nh", 16)                     # num_attention_heads
        self.Nkv = k.get("Nkv", 4)                    # num_key_value_heads
        self.kd = k.get("kd", 128)                    # linear_key_head_dim
        self.Nk = k.get("Nk", 16)                     # linear_num_key_heads
        self.Nv = k.get("Nv", 32)                     # linear_num_value_heads
        self.vd = k.get("vd", 128)                    # linear_value_head_dim
        self.K = k.get("K", 4)                        # linear_conv_kernel_dim
        self.eps = k.get("eps", 1e-6)
        self.theta = k.get("theta", 1e7)              # rope_theta
        self.partial = k.get("partial", 0.25)         # partial_rotary_factor
        self.mrope = k.get("mrope", (11, 11, 10))
        self.key_dim = self.kd * self.Nk
        self.value_dim = self.vd * self.Nv
        self.C = self.key_dim * 2 + self.value_dim

    def torch_config(self):
        return dict(hidden_size=self.D, intermediate_size=self.M, vocab_size=self.vocab, num_hidden_layers=len(self.layer_types), layer_types=list(self.layer_types), head_dim=self.hd,
                    num_attention_heads=self.Nh, num_key_value_heads=self.Nkv, linear_key_head_dim=self.kd, linear_num_key_heads=self.Nk, linear_num_value_heads=self.Nv, linear_value_head_dim=self.vd,
                    linear_conv_kernel_dim=self.K, rms_norm_eps=self.eps, attention_bias=False, attn_output_gate=True, hidden_act="silu", tie_word_embeddings=False, mlp_only_layers=[],
                    rope_parameters=dict(rope_type="default", rope_theta=self.theta, partial_rotary_factor=self.partial, mrope_interleaved=True, mrope_section=list(self.mrope)))


def small_config():
    """Every path of the real model at a fraction of the size: GDN then attention then GDN, GQA, v heads = 2 x k heads, partial RoPE with all three axes."""
    return Cfg(D=48, M=96, vocab=64, layer_types=["linear_attention", "linear_attention", "full_attention", "linear_attention", "full_attention"], hd=32, Nh=4, Nkv=2, kd=8, Nk=4, Nv=8, vd=8)


def random_weights(cfg, seed=0, scale=0.15):
    """A state dict named as the real checkpoint (model.language_model.* + lm_head.weight), weights as torch Linear: [out, in]. Fixed seed, numpy only."""
    r = np.random.default_rng(seed)

    def lin(out, inp):
        return (r.normal(0.0, scale, size=(out, inp))).astype(np.float32)
    w = {"model.language_model.embed_tokens.weight": r.normal(0, 1.0, size=(cfg.vocab, cfg.D)).astype(np.float32),
         "model.language_model.norm.weight": r.normal(0, .1, size=cfg.D).astype(np.float32),
         "lm_head.weight": lin(cfg.vocab, cfg.D)}
    for i, t in enumerate(cfg.layer_types):
        p = f"model.language_model.layers.{i}."
        w[p + "input_layernorm.weight"] = r.normal(0, .1, size=cfg.D).astype(np.float32)
        w[p + "post_attention_layernorm.weight"] = r.normal(0, .1, size=cfg.D).astype(np.float32)
        w[p + "mlp.gate_proj.weight"] = lin(cfg.M, cfg.D)
        w[p + "mlp.up_proj.weight"] = lin(cfg.M, cfg.D)
        w[p + "mlp.down_proj.weight"] = lin(cfg.D, cfg.M)
        if t == "linear_attention":
            q = p + "linear_attn."
            w[q + "in_proj_qkv.weight"] = lin(cfg.C, cfg.D)
            w[q + "in_proj_z.weight"] = lin(cfg.value_dim, cfg.D)
            w[q + "in_proj_b.weight"] = lin(cfg.Nv, cfg.D)
            w[q + "in_proj_a.weight"] = lin(cfg.Nv, cfg.D)
            w[q + "out_proj.weight"] = lin(cfg.D, cfg.value_dim)
            w[q + "conv1d.weight"] = r.normal(0, .5, size=(cfg.C, 1, cfg.K)).astype(np.float32)
            w[q + "A_log"] = r.normal(0, 1.0, size=cfg.Nv).astype(np.float32)
            w[q + "dt_bias"] = r.normal(-1.0, 1.0, size=cfg.Nv).astype(np.float32)
            w[q + "norm.weight"] = (1.0 + r.normal(0, .1, size=cfg.vd)).astype(np.float32)
        else:
            q = p + "self_attn."
            w[q + "q_proj.weight"] = lin(cfg.Nh * cfg.hd * 2, cfg.D)
            w[q + "k_proj.weight"] = lin(cfg.Nkv * cfg.hd, cfg.D)
            w[q + "v_proj.weight"] = lin(cfg.Nkv * cfg.hd, cfg.D)
            w[q + "o_proj.weight"] = lin(cfg.D, cfg.Nh * cfg.hd)
            w[q + "q_norm.weight"] = r.normal(0, .1, size=cfg.hd).astype(np.float32)
            w[q + "k_norm.weight"] = r.normal(0, .1, size=cfg.hd).astype(np.float32)
    return w


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


def softplus(x):
    return np.logaddexp(0.0, x)


def softplus_device_stock(x):
    """The stock SFPU softplus as measured (FINDINGS.md): 0 below x = -6. For the red control only."""
    return np.where(x < -6.0, 0.0, np.logaddexp(0.0, x))


def rms_norm(x, w, eps):
    """Qwen3_5RMSNorm, zero-centered gamma: x * rsqrt(mean(x^2) + eps) * (1 + w)."""
    return x * (1.0 / np.sqrt((x * x).mean(-1, keepdims=True) + eps)) * (1.0 + w)


def l2norm(x, eps=1e-6):
    return x * (1.0 / np.sqrt((x * x).sum(-1, keepdims=True) + eps))


def rope_tables(cfg, pos3, dtype=np.float64):
    """cos, sin of one token at positions (t, h, w): the interleaved 3-axis recomposition, Qwen3_5TextRotaryEmbedding.forward + recomposition_frequencies. -> arrays of 2 * n."""
    dim = int(cfg.hd * cfg.partial)
    inv = 1.0 / (cfg.theta ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
    f = np.outer(np.asarray(pos3, dtype=np.float32), inv).astype(np.float32)
    cos, sin = np.cos(f), np.sin(f)

    def recomp(a):
        out = a[0].copy()
        for axis, offset in ((1, 1), (2, 2)):
            idx = slice(offset, cfg.mrope[axis] * 3, 3)
            out[idx] = a[axis][idx]
        return np.concatenate([out, out], axis=-1)
    return recomp(cos).astype(dtype), recomp(sin).astype(dtype)


def rotate_half(x):
    n = x.shape[-1] // 2
    return np.concatenate([-x[..., n:], x[..., :n]], axis=-1)


def apply_rope(x, cos, sin):
    r = cos.shape[-1]
    return np.concatenate([x[..., :r] * cos + rotate_half(x[..., :r]) * sin, x[..., r:]], axis=-1)


class Decoder:
    """One sequence, one token at a time. Weights are read through `w[name]`; nothing is copied, so a real-scale run holds them once."""
    def __init__(self, cfg, w, dtype=np.float64, softplus_fn=softplus):
        self.cfg, self.w, self.dtype, self.softplus = cfg, w, dtype, softplus_fn
        self.state = [dict() for _ in cfg.layer_types]
        self.pos = 0

    def embed(self, token):
        return np.asarray(self.w["model.language_model.embed_tokens.weight"][int(token)], dtype=self.dtype)

    def gdn(self, i, h):
        c, w, st = self.cfg, self.w, self.state[i]
        p = f"model.language_model.layers.{i}.linear_attn."
        qkv = w[p + "in_proj_qkv.weight"].dot(h)
        z = w[p + "in_proj_z.weight"].dot(h).reshape(-1, c.vd)
        b = w[p + "in_proj_b.weight"].dot(h)
        a = w[p + "in_proj_a.weight"].dot(h)
        conv = np.asarray(w[p + "conv1d.weight"], dtype=self.dtype)[:, 0, :]        # [C, K]; F.conv1d does not flip, so tap j meets history position j
        hist = st.setdefault("conv", np.zeros((c.C, c.K - 1), dtype=self.dtype))
        new = np.concatenate([hist, qkv[:, None]], axis=-1)
        st["conv"] = new[:, 1:]
        qkv = silu((new * conv).sum(-1))
        q = qkv[:c.key_dim].reshape(-1, c.kd)
        k = qkv[c.key_dim:2 * c.key_dim].reshape(-1, c.kd)
        v = qkv[2 * c.key_dim:].reshape(-1, c.vd)
        beta = sigmoid(b)
        g = -np.exp(np.asarray(w[p + "A_log"], dtype=self.dtype)) * self.softplus(a + np.asarray(w[p + "dt_bias"], dtype=self.dtype))
        rep = c.Nv // c.Nk
        q = np.repeat(q, rep, axis=0)
        k = np.repeat(k, rep, axis=0)
        q = l2norm(q) / math.sqrt(c.kd)
        k = l2norm(k)
        S = st.get("S")
        if S is None:
            S = np.zeros((c.Nv, c.kd, c.vd), dtype=self.dtype)
        S = S * np.exp(g)[:, None, None]
        kv_mem = (S * k[:, :, None]).sum(-2)
        delta = (v - kv_mem) * beta[:, None]
        S = S + k[:, :, None] * delta[:, None, :]
        st["S"] = S
        out = (S * q[:, :, None]).sum(-2)
        # Qwen3_5RMSNormGated
        norm = out * (1.0 / np.sqrt((out * out).mean(-1, keepdims=True) + c.eps))
        norm = np.asarray(w[p + "norm.weight"], dtype=self.dtype) * norm * silu(z)
        return w[p + "out_proj.weight"].dot(norm.reshape(-1))

    def attn(self, i, h, cos, sin):
        c, w, st = self.cfg, self.w, self.state[i]
        p = f"model.language_model.layers.{i}.self_attn."
        qg = w[p + "q_proj.weight"].dot(h).reshape(c.Nh, 2 * c.hd)
        q, gate = qg[:, :c.hd], qg[:, c.hd:].reshape(-1)
        q = rms_norm(q, np.asarray(w[p + "q_norm.weight"], dtype=self.dtype), c.eps)
        k = rms_norm(w[p + "k_proj.weight"].dot(h).reshape(c.Nkv, c.hd), np.asarray(w[p + "k_norm.weight"], dtype=self.dtype), c.eps)
        v = w[p + "v_proj.weight"].dot(h).reshape(c.Nkv, c.hd)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        st.setdefault("K", []).append(k)
        st.setdefault("V", []).append(v)
        rep = c.Nh // c.Nkv
        K = np.repeat(np.stack(st["K"], axis=1), rep, axis=0)                      # [Nh, T, hd], interleaved as repeat_kv
        V = np.repeat(np.stack(st["V"], axis=1), rep, axis=0)
        sc = (q[:, None, :] * K).sum(-1) * c.hd ** -0.5                            # [Nh, T]
        sc = sc - sc.max(-1, keepdims=True)
        wts = np.exp(sc)
        wts = wts / wts.sum(-1, keepdims=True)
        out = (wts[:, :, None] * V).sum(1).reshape(-1)
        return w[p + "o_proj.weight"].dot(out * sigmoid(gate))

    def step_embed(self, x, pos3=None):
        c, w = self.cfg, self.w
        pos3 = pos3 if pos3 is not None else (self.pos, self.pos, self.pos)
        cos, sin = rope_tables(c, pos3, self.dtype)
        h = np.asarray(x, dtype=self.dtype)
        for i, t in enumerate(c.layer_types):
            p = f"model.language_model.layers.{i}."
            n = rms_norm(h, np.asarray(w[p + "input_layernorm.weight"], dtype=self.dtype), c.eps)
            h = h + (self.gdn(i, n) if t == "linear_attention" else self.attn(i, n, cos, sin))
            n = rms_norm(h, np.asarray(w[p + "post_attention_layernorm.weight"], dtype=self.dtype), c.eps)
            h = h + w[p + "mlp.down_proj.weight"].dot(silu(w[p + "mlp.gate_proj.weight"].dot(n)) * w[p + "mlp.up_proj.weight"].dot(n))
        h = rms_norm(h, np.asarray(w["model.language_model.norm.weight"], dtype=self.dtype), c.eps)
        self.pos += 1
        return w["lm_head.weight"].dot(h)

    def step(self, token, pos3=None):
        return self.step_embed(self.embed(token), pos3)


class BatchedDecoder:
    """decode_batched_ttnn: N sequences in lockstep, in the device's op order (module docstring). Every array keeps the device's shape, so the op list reads off this code."""
    def __init__(self, cfg, w, N, dtype=np.float64, softplus_fn=softplus):
        self.cfg, self.w, self.N, self.dtype, self.softplus = cfg, w, N, dtype, softplus_fn
        self.state = [dict() for _ in cfg.layer_types]
        self.pos = np.zeros(N, dtype=np.int64)
        self.op_log = []

    def op(self, name):
        self.op_log.append(name)

    def linear(self, x, name):
        """ttnn.linear on [N, D]: x @ W.T. Weight stays [out, in] in the checkpoint, transposed once at dump."""
        self.op(f"matmul {name.split('layers.')[-1]}")
        return x @ self.w[name].T

    def gdn(self, i, h):
        c, w, st, N = self.cfg, self.w, self.state[i], self.N
        p = f"model.language_model.layers.{i}.linear_attn."
        qkv = self.linear(h, p + "in_proj_qkv.weight")
        z = self.linear(h, p + "in_proj_z.weight").reshape(N, c.Nv, c.vd)
        b = self.linear(h, p + "in_proj_b.weight")
        a = self.linear(h, p + "in_proj_a.weight")
        hist = st.setdefault("conv", [np.zeros((N, c.C), dtype=self.dtype) for _ in range(c.K - 1)])
        taps = hist + [qkv]
        conv = np.asarray(w[p + "conv1d.weight"], dtype=self.dtype)[:, 0, :]
        self.op("conv: 4 element-wise tap multiplies + add (fp32, HiFi4)")
        act = silu(sum(t * conv[:, j] for j, t in enumerate(taps)))
        st["conv"] = taps[1:]
        q = act[:, :c.key_dim].reshape(N, c.Nk, c.kd)
        k = act[:, c.key_dim:2 * c.key_dim].reshape(N, c.Nk, c.kd)
        v = act[:, 2 * c.key_dim:].reshape(N, c.Nv, c.vd)
        rep = c.Nv // c.Nk
        q, k = l2norm(q) / math.sqrt(c.kd), l2norm(k)                               # Nk heads, once: the Nv // Nk copies are the same row
        q, k = np.repeat(q, rep, axis=1), np.repeat(k, rep, axis=1)
        g = -np.exp(np.asarray(w[p + "A_log"], dtype=self.dtype)) * self.softplus(a + np.asarray(w[p + "dt_bias"], dtype=self.dtype))
        self.op("gate g: fp32, accurate softplus")
        d = np.exp(g)[:, :, None]
        beta = sigmoid(b)[:, :, None]
        S = st.get("S")
        if S is None:
            S = np.zeros((N, c.Nv, c.kd, c.vd), dtype=self.dtype)
        self.op("fold: [q;k] @ S (one state read)")
        kS = np.einsum("nhk,nhkv->nhv", k, S)
        qS = np.einsum("nhk,nhkv->nhv", q, S)
        delta = beta * (v - d * kS)
        st["S"] = d[:, :, None] * S + k[:, :, :, None] * delta[:, :, None, :]
        qk = (q * k).sum(-1, keepdims=True)
        out = d * qS + qk * delta
        norm = out * (1.0 / np.sqrt((out * out).mean(-1, keepdims=True) + c.eps))
        norm = np.asarray(w[p + "norm.weight"], dtype=self.dtype) * norm * silu(z)
        self.op("gated norm: fp32")
        return self.linear(norm.reshape(N, -1), p + "out_proj.weight")

    def attn(self, i, h, cos, sin):
        c, w, st, N = self.cfg, self.w, self.state[i], self.N
        p = f"model.language_model.layers.{i}.self_attn."
        qg = self.linear(h, p + "q_proj.weight").reshape(N, c.Nh, 2 * c.hd)
        q, gate = qg[:, :, :c.hd], qg[:, :, c.hd:].reshape(N, -1)
        q = rms_norm(q, np.asarray(w[p + "q_norm.weight"], dtype=self.dtype), c.eps)
        k = rms_norm(self.linear(h, p + "k_proj.weight").reshape(N, c.Nkv, c.hd), np.asarray(w[p + "k_norm.weight"], dtype=self.dtype), c.eps)
        v = self.linear(h, p + "v_proj.weight").reshape(N, c.Nkv, c.hd)
        q = apply_rope(q, cos[:, None], sin[:, None])
        k = apply_rope(k, cos[:, None], sin[:, None])
        st.setdefault("K", []).append(k)
        st.setdefault("V", []).append(v)
        self.op("KV cache write, then SDPA over q, K, V (interleaved Nh // Nkv)")
        rep = c.Nh // c.Nkv
        K = np.repeat(np.stack(st["K"], axis=2), rep, axis=1)                      # [N, Nh, T, hd]
        V = np.repeat(np.stack(st["V"], axis=2), rep, axis=1)
        sc = (q[:, :, None, :] * K).sum(-1) * c.hd ** -0.5
        sc = sc - sc.max(-1, keepdims=True)
        wts = np.exp(sc)
        wts = wts / wts.sum(-1, keepdims=True)
        out = (wts[:, :, :, None] * V).sum(2).reshape(N, -1)
        return self.linear(out * sigmoid(gate), p + "o_proj.weight")

    def step_embed(self, x, pos3=None):
        """x: [N, D]; pos3: [N, 3] or None for positions counted per sequence."""
        c, w = self.cfg, self.w
        pos3 = pos3 if pos3 is not None else np.stack([self.pos] * 3, axis=1)
        tables = [rope_tables(c, p, self.dtype) for p in pos3]
        cos, sin = np.stack([t[0] for t in tables]), np.stack([t[1] for t in tables])
        h = np.asarray(x, dtype=self.dtype)
        for i, t in enumerate(c.layer_types):
            p = f"model.language_model.layers.{i}."
            self.op("rms_norm: fp32, gamma as a separate row-broadcast multiply")
            n = rms_norm(h, np.asarray(w[p + "input_layernorm.weight"], dtype=self.dtype), c.eps)
            h = h + (self.gdn(i, n) if t == "linear_attention" else self.attn(i, n, cos, sin))
            n = rms_norm(h, np.asarray(w[p + "post_attention_layernorm.weight"], dtype=self.dtype), c.eps)
            act = silu(self.linear(n, p + "mlp.gate_proj.weight")) * self.linear(n, p + "mlp.up_proj.weight")
            h = h + self.linear(act, p + "mlp.down_proj.weight")
        h = rms_norm(h, np.asarray(w["model.language_model.norm.weight"], dtype=self.dtype), c.eps)
        self.pos += 1
        return self.linear(h, "lm_head.weight")

    def step(self, tokens):
        emb = self.w["model.language_model.embed_tokens.weight"]
        return self.step_embed(np.stack([np.asarray(emb[int(t)], dtype=self.dtype) for t in tokens]))


def decode_chain(dec, tokens):
    """Teacher-forced logits of a token chain, one step at a time: the whole prefix is the prefill. -> [n, vocab]."""
    return np.stack([dec.step(t) for t in tokens])


def greedy(cfg, w, prompt, n, cls=Decoder, **kw):
    dec = cls(cfg, w, **kw)
    last = None
    for t in prompt:
        last = dec.step(t)
    out = []
    for _ in range(n):
        t = int(np.argmax(last))
        out.append(t)
        last = dec.step(t)
    return out


def read_safetensors(path, names=None):
    """A torch-free checkpoint reader: BF16 -> fp32 by shifting into the float32 bit pattern, embed_tokens left memmapped (one row is read per token). -> {name: array}."""
    import struct
    f = open(path, "rb")
    n = struct.unpack("<Q", f.read(8))[0]
    head = json.loads(f.read(n))
    head.pop("__metadata__", None)
    base = 8 + n
    out = {}
    for k, v in head.items():
        if names is not None and not names(k):
            continue
        a, b = v["data_offsets"]
        if v["dtype"] == "BF16":
            raw = np.memmap(path, dtype=np.uint16, mode="r", offset=base + a, shape=tuple(v["shape"]))
            if k.endswith("embed_tokens.weight"):
                out[k] = LazyBF16(raw)
                continue
            out[k] = bf16_to_f32(raw)
        else:
            out[k] = np.memmap(path, dtype=np.float32, mode="r", offset=base + a, shape=tuple(v["shape"]))
    return out


def bf16_to_f32(u16):
    return (np.asarray(u16, dtype=np.uint32) << 16).view(np.float32)


class LazyBF16:
    def __init__(self, raw):
        self.raw = raw

    def __getitem__(self, i):
        return bf16_to_f32(self.raw[i])


def cmd_torchgate():
    """Step 2: the numpy decode against Qwen3_5ForCausalLM on a small random config. Prefill through the torch chunk path, then token by token."""
    import torch
    from transformers import Qwen3_5ForCausalLM
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    import pup_gate as gate
    cfg = small_config()
    w = random_weights(cfg, seed=11)
    hf = Qwen3_5TextConfig(**cfg.torch_config())
    m = Qwen3_5ForCausalLM(hf).eval().to(torch.float32)
    sd = {k.replace("model.language_model.", "model."): torch.from_numpy(np.array(v)) for k, v in w.items()}     # ForCausalLM names the text model `model`; the checkpoint's ForConditionalGeneration, `model.language_model`
    missing, unexpected = m.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print("STATE missing", missing[:8], "unexpected", unexpected[:8])
        return 1
    r = np.random.default_rng(3)
    for prefill in (1, 7, 24):
        ids = r.integers(0, cfg.vocab, size=prefill + 30).tolist()
        with torch.no_grad():
            out = m(input_ids=torch.tensor([ids[:prefill]]), use_cache=True)
            past = out.past_key_values
            t_logits = [out.logits[0, -1].numpy()]
            for t in ids[prefill:-1]:
                out = m(input_ids=torch.tensor([[t]]), past_key_values=past, use_cache=True)
                past = out.past_key_values
                t_logits.append(out.logits[0, -1].numpy())
        t_logits = np.stack(t_logits)
        dec = Decoder(cfg, w)
        n_logits = []
        for j, t in enumerate(ids[:-1]):
            lg = dec.step(t)
            if j >= prefill - 1:
                n_logits.append(lg)
        n_logits = np.stack(n_logits)
        g1, g2 = gate.gate_pcc(t_logits, n_logits, bar=1 - 1e-8), gate.gate_argmax(t_logits, n_logits, bar=1.0)
        c = gate.run_controls(t_logits, np.argmax(t_logits, axis=1).tolist())
        # the knob-is-connected control: a real weight change must move the torch logits
        bad = dict(w)
        bad["model.language_model.layers.0.linear_attn.A_log"] = w["model.language_model.layers.0.linear_attn.A_log"] + 1.0
        red = gate.gate_pcc(t_logits, decode_chain(Decoder(cfg, bad), ids[:-1])[prefill - 1:], bar=1 - 1e-8)
        print(json.dumps(dict(prefill=prefill, tokens=len(n_logits), pcc=g1["worst_pcc"], scale=g1["worst_scale"], residual=g1["worst_residual"], argmax=g2["agree"], pcc_ok=g1["ok"], argmax_ok=g2["ok"], controls=gate.controls_passed(c), red_weight_change_ok=red["ok"], red_pcc=red["worst_pcc"])), flush=True)
        if not (g1["ok"] and g2["ok"]) or red["ok"]:
            print("torchgate FAIL")
            return 1
    print("torchgate PASS")
    return 0


def cmd_realgate(argv):
    """The numpy decode on the real weights vs pup_oracle.py's stock logits for the same token chain. Prefill is the same recurrent decode, so this is slow by design; CPU only."""
    import argparse
    import pup_gate as gate
    p = argparse.ArgumentParser()
    p.add_argument("--ids", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--tokens", type=int, default=40)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    z = np.load(a.ids)
    t0 = time.perf_counter()
    w = read_safetensors(a.weights, names=lambda k: not k.startswith("model.visual"))
    load_s = time.perf_counter() - t0
    cfg = Cfg()
    dec = Decoder(cfg, w, dtype=np.float32)
    prompt = z["input_ids"].tolist()
    pos = z["positions"] if "positions" in z else None
    if "inputs_embeds" in z:                                                       # refs: vision embeddings already merged by the stock path
        embeds = z["inputs_embeds"]
    else:
        embeds = None
    t0 = time.perf_counter()
    last = None
    for j, t in enumerate(prompt):
        x = embeds[j] if embeds is not None else dec.embed(t)
        last = dec.step_embed(x, tuple(pos[:, j]) if pos is not None else None)
    prefill_s = time.perf_counter() - t0
    ref = z["logits"][: a.tokens]
    got = [last]
    t0 = time.perf_counter()
    for t in z["tokens"][: a.tokens - 1]:
        got.append(dec.step(int(t)))
    decode_s = time.perf_counter() - t0
    got = np.stack(got)
    g1, g2 = gate.gate_pcc(ref, got), gate.gate_argmax(ref, got, bar=1.0)
    row = dict(case=str(z["case"]) if "case" in z else None, input_tokens=len(prompt), tokens=len(got), load_s=round(load_s, 1), prefill_s=round(prefill_s, 1), s_per_token=round(decode_s / max(1, len(got) - 1), 3), pcc=g1, argmax=g2)
    print(json.dumps(row))
    with open(a.out, "w") as f:
        json.dump(row, f)
    return 0 if g1["ok"] and g2["ok"] else 1


def selftest():
    fails = []

    def chk(label, got, want=True):
        ok = got == want
        print(f"  {'PASS' if ok else 'FAIL'}  {label}" + ("" if ok else f" (got {got!r} want {want!r})"))
        if not ok:
            fails.append(label)
    import pup_gate as gate
    cfg = small_config()
    w = random_weights(cfg, seed=5)
    r = np.random.default_rng(1)
    seqs = [r.integers(0, cfg.vocab, size=20).tolist() for _ in range(3)]
    per_seq = [decode_chain(Decoder(cfg, w), s) for s in seqs]
    # O(1): the decode step sees no prefix, and two decoders never share state
    d1 = Decoder(cfg, w)
    a = d1.step(seqs[0][0])
    d2 = Decoder(cfg, w)
    chk("two decoders do not share state", np.array_equal(a, d2.step(seqs[0][0])))
    chk("the state moves: a second step differs", not np.array_equal(a, d1.step(seqs[0][0])))
    # step 3: the batched blueprint against the per-sequence decode
    bd = BatchedDecoder(cfg, w, 3)
    batched = np.stack([bd.step([s[j] for s in seqs]) for j in range(20)], axis=1)
    for n in range(3):
        g = gate.gate_pcc(per_seq[n], batched[n], bar=1 - 1e-12)
        chk(f"blueprint seq {n}: per-token PCC 1 - 1e-12 against the per-sequence decode", g["ok"])
        chk(f"blueprint seq {n}: argmax agrees", gate.gate_argmax(per_seq[n], batched[n], bar=1.0)["ok"])
        chk(f"blueprint seq {n}: logits equal to 1e-9 relative", float(np.abs(per_seq[n] - batched[n]).max() / np.abs(per_seq[n]).max()) < 1e-9)
    chk("the fold's op log has one state read per GDN layer per token", sum("one state read" in o for o in bd.op_log), 20 * 3)
    chk("the op log names every matmul of the small config", sum(o.startswith("matmul") for o in bd.op_log), 20 * (3 * (4 + 1 + 3) + 2 * (4 + 3) + 1))
    # red controls: each defect the gate must see
    bad_conv = dict(w)
    bad_conv["model.language_model.layers.0.linear_attn.conv1d.weight"] = w["model.language_model.layers.0.linear_attn.conv1d.weight"][:, :, ::-1]
    chk("red: a flipped conv tap order fails the gate", not gate.gate_pcc(per_seq[0], decode_chain(Decoder(cfg, bad_conv), seqs[0]), bar=0.9999)["ok"])
    c2 = small_config()
    c2.theta = 1e4
    chk("red: rope_theta 1e4 for 1e7 fails the gate", not gate.gate_pcc(per_seq[0], decode_chain(Decoder(c2, w), seqs[0]), bar=1 - 1e-6)["ok"])
    # the SFPU defect: dead-zone softplus against the accurate one, with gates pushed into the region where the model lives on the real weights (FINDINGS: x < -6 in 5-58% of evaluations)
    wd = dict(w)
    for i, t in enumerate(cfg.layer_types):
        if t == "linear_attention":
            wd[f"model.language_model.layers.{i}.linear_attn.dt_bias"] = np.full(cfg.Nv, -8.0, dtype=np.float32)
            wd[f"model.language_model.layers.{i}.linear_attn.in_proj_a.weight"] = w[f"model.language_model.layers.{i}.linear_attn.in_proj_a.weight"] * 0.01
            wd[f"model.language_model.layers.{i}.linear_attn.A_log"] = np.full(cfg.Nv, math.log(800.0), dtype=np.float32)
    good, dead = Decoder(cfg, wd), Decoder(cfg, wd, softplus_fn=softplus_device_stock)
    decode_chain(good, seqs[0])
    decode_chain(dead, seqs[0])
    S, Sd = good.state[0]["S"], dead.state[0]["S"]
    chk("red: the stock SFPU softplus moves the recurrent state by more than 5%", float(np.linalg.norm(S - Sd) / np.linalg.norm(S)) > 0.05)
    chk("softplus: accurate stays above zero at x = -12", float(softplus(np.array(-12.0))) > 0)
    chk("softplus: the stock model is zero at x = -7", float(softplus_device_stock(np.array(-7.0))), 0.0)
    # the BF16 reader on a value with a known bit pattern
    chk("bf16 reader: 1.0 is 0x3F80", float(bf16_to_f32(np.array([0x3F80], dtype=np.uint16))[0]), 1.0)
    chk("bf16 reader: -2.0 is 0xC000", float(bf16_to_f32(np.array([0xC000], dtype=np.uint16))[0]), -2.0)
    # real shapes
    real = Cfg()
    chk("real config: 24 GDN and 8 attention layers", (real.layer_types.count("linear_attention"), real.layer_types.count("full_attention")), (24, 8))
    chk("real config: conv channels 8192, as the checkpoint", real.C, 8192)
    chk("real config: rope: 32 frequencies, tripled sections cover them", int(real.hd * real.partial) // 2, sum(real.mrope))
    if fails:
        print(f"pup_decode_ref.py selftest FAIL {len(fails)}")
        return 1
    print("pup_decode_ref.py selftest PASS")
    return 0


def main(argv):
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    if argv == ["--selftest"]:
        return selftest()
    if argv and argv[0] == "torchgate":
        return cmd_torchgate()
    if argv and argv[0] == "realgate":
        return cmd_realgate(argv[1:])
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
