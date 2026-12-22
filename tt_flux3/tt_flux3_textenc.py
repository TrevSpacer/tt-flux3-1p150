#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""On-card Qwen3-VL-4B Text Encoder for FLUX 3 Image Klein (layers 0..31 only, BFP8 weights ~3.2 GiB DRAM, host embed_tokens lookup).
Produces [1, L, 20480] BF16 prompt_embeds directly on the P150 device with zero CPU transformer compute!
"""
import gc, json, math, os, time
import numpy as np
import torch
from safetensors.torch import load_file

try:
    from tt_flux3 import config as f3cfg
except ImportError:
    import config as f3cfg
f3cfg.bootstrap_sys_path()
import ttnn
import h3_cardpics_r1 as r1

MODEL_DIR = f3cfg.DEFAULT_MODEL_DIR
TE_DIR = os.path.join(MODEL_DIR, "text_encoder")

# Qwen3-VL-4B text_config constants (verified from text_encoder/config.json)
D = 2560
M = 9728
NH = 32
NKV = 8
HD = 128
EPS = 1e-6
ROPE_THETA = 5_000_000.0
TAP_LAYERS = (4, 8, 12, 16, 20, 24, 28, 32)  # HF hidden_states indices -> after block i in (3,7,11,15,19,23,27,31)
N_LAYERS = max(TAP_LAYERS)                   # 32 (layers 32..35 are never used!)
TAP_SET = frozenset(k - 1 for k in TAP_LAYERS)
# Align right-padded prompt length to 256 (matching Blackhole SDPA 256-token q_chunk:
# unlocks LoFi SDPA for all prompts <= 256 tokens and shares ONE persistent trace slot across prompts!)
PAD_MULTIPLE = 256
MAX_SEQ = 8192
TILE_SIZE = 32
N_TAPS = len(TAP_LAYERS)
PERMUTE_BHLD = (0, 2, 1, 3)


def build_rope_cos_sin(position_ids_1d: torch.Tensor):
    """Standard Qwen3 half-rotated RoPE cos/sin for 1D position_ids [L]. -> (cos, sin) float32 [1, 1, L, HD]."""
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, HD, 2, dtype=torch.float32) / HD))
    freqs = torch.outer(position_ids_1d.float(), inv_freq)  # [L, HD/2]
    emb = torch.cat([freqs, freqs], dim=-1)                 # [L, HD]
    return emb.cos().unsqueeze(0).unsqueeze(0), emb.sin().unsqueeze(0).unsqueeze(0)


def build_causal_pad_mask(real_len: int, padded_len: int):
    """Additive attention mask [1, 1, padded_len, padded_len]: causal + mask out padded keys (>= real_len)."""
    # Matches HF Qwen3 attention_mask + causal mask
    m = torch.full((padded_len, padded_len), -1e4, dtype=torch.bfloat16)
    tril = torch.tril(torch.ones((padded_len, padded_len), dtype=torch.bool))
    valid_k = torch.arange(padded_len)[None, :] < real_len
    keep = tril & valid_k
    # For padded query rows (q >= real_len), attend to valid_k (or keep diagonal to avoid NaN softmax)
    for q in range(real_len, padded_len):
        keep[q, :real_len] = True
    m.masked_fill_(keep, 0.0)
    return m.unsqueeze(0).unsqueeze(0)


class OnCardQwen3TextEncoder:
    """32-layer Qwen3-VL-4B text tower on 1 P150 (~3.2 GiB BFP8 weights, host embed_tokens)."""

    def __init__(self, mesh, te_dir=TE_DIR, weight_dtype=ttnn.bfloat8_b, fidelity="HiFi3"):
        self.mesh = mesh
        self.te_dir = te_dir
        self.weight_dtype = weight_dtype
        self.kc_mm = ttnn.init_device_compute_kernel_config(
            mesh.arch(),
            math_fidelity=getattr(ttnn.MathFidelity, fidelity),
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self.kc_sdpa = ttnn.init_device_compute_kernel_config(
            mesh.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
        )
        self.embed_table = None
        self.layers = []
        self.tok = None
        self._load()

    def _put(self, t: torch.Tensor, dtype):
        return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def _load(self):
        t0 = time.perf_counter()
        # Load lightweight tokenizer (use tokenizers directly if transformers not in ttm venv)
        tok_path = os.path.join(self.te_dir, "tokenizer.json")
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(tok_path)
        self.pad_id = self.tok.token_to_id("<|endoftext|>")

        idx = json.load(open(os.path.join(self.te_dir, "model.safetensors.index.json")))
        wm = idx["weight_map"]
        # Load shards once on host, keep only layers 0..31 + embed_tokens
        needed = {"model.language_model.embed_tokens.weight"}
        for i in range(N_LAYERS):
            p = f"model.language_model.layers.{i}."
            for s in ("input_layernorm.weight", "post_attention_layernorm.weight",
                      "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                      "self_attn.o_proj.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight",
                      "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"):
                needed.add(p + s)
        shards = sorted(set(wm[k] for k in needed if k in wm))
        sd = {}
        for sh_name in shards:
            raw = load_file(os.path.join(self.te_dir, sh_name))
            for k in list(raw.keys()):
                if k in needed:
                    sd[k] = raw[k]
            del raw

        self.embed_table = sd.pop("model.language_model.embed_tokens.weight").to(torch.bfloat16)  # stays on host (~742 MiB)
        for i in range(N_LAYERS):
            p = f"model.language_model.layers.{i}."
            w_q = sd.pop(p + "self_attn.q_proj.weight").T  # [D, NH*HD]
            w_k = sd.pop(p + "self_attn.k_proj.weight").T  # [D, NKV*HD]
            w_v = sd.pop(p + "self_attn.v_proj.weight").T  # [D, NKV*HD]
            w_qkv = torch.cat([w_q, w_k, w_v], dim=1)      # [D, 6144]
            w_o = sd.pop(p + "self_attn.o_proj.weight").T  # [4096, D]
            w_gate = sd.pop(p + "mlp.gate_proj.weight").T  # [D, M]
            w_up = sd.pop(p + "mlp.up_proj.weight").T      # [D, M]
            w_gu = torch.cat([w_gate, w_up], dim=1)        # [D, 2*M]
            w_down = sd.pop(p + "mlp.down_proj.weight").T  # [M, D]

            layer = dict(
                in_norm=self._put(sd.pop(p + "input_layernorm.weight").reshape(1, 1, 1, D), ttnn.bfloat16),
                post_norm=self._put(sd.pop(p + "post_attention_layernorm.weight").reshape(1, 1, 1, D), ttnn.bfloat16),
                q_norm=self._put(sd.pop(p + "self_attn.q_norm.weight").reshape(1, 1, 1, HD), ttnn.bfloat16),
                k_norm=self._put(sd.pop(p + "self_attn.k_norm.weight").reshape(1, 1, 1, HD), ttnn.bfloat16),
                w_qkv=self._put(w_qkv, self.weight_dtype),
                w_o=self._put(w_o, self.weight_dtype),
                w_gu=self._put(w_gu, self.weight_dtype),
                w_down=self._put(w_down, ttnn.bfloat16 if (4 <= i <= 7) else self.weight_dtype),
            )
            self.layers.append(layer)
        sd.clear()
        gc.collect()
        self.load_s = round(time.perf_counter() - t0, 2)

    def tokenize(self, prompt: str):
        """Exact Qwen3 chat template + right-pad to multiple of 80 (matching Flux3TextEncoderStep)."""
        text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        ids = self.tok.encode(text, add_special_tokens=False).ids[:MAX_SEQ]
        real_len = len(ids)
        pad_len = min(math.ceil(real_len / PAD_MULTIPLE) * PAD_MULTIPLE, MAX_SEQ)
        padded = ids + [self.pad_id] * (pad_len - real_len)
        pos = torch.arange(pad_len, dtype=torch.long)
        pos[real_len:] = 1
        return torch.tensor(padded, dtype=torch.long), real_len, pad_len, pos

    def _apply_rope(self, x, cos, sin):
        # x: [1, H, L, HD]
        h = int(x.shape[1])
        seq_len = int(x.shape[2])
        half = HD // 2
        x1 = ttnn.slice(x, [0, 0, 0, 0], [1, h, seq_len, half])
        x2 = ttnn.slice(x, [0, 0, 0, half], [1, h, seq_len, HD])
        neg_x2 = ttnn.neg(x2)
        ttnn.deallocate(x2)
        rot = ttnn.concat([neg_x2, x1], dim=-1)
        ttnn.deallocate(neg_x2)
        ttnn.deallocate(x1)
        xc = ttnn.multiply(x, cos)
        rs = ttnn.multiply(rot, sin)
        ttnn.deallocate(rot)
        out = ttnn.add(xc, rs)
        ttnn.deallocate(xc)
        ttnn.deallocate(rs)
        return out

    def encode_to_device(self, prompt: str):
        """Run 32-layer Qwen3-VL-4B on card -> [1, L, 20480] BF16 tensor ALREADY ON CARD DRAM!"""
        ids, real_len, seq_len, pos = self.tokenize(prompt)
        # Pad sequence length to multiple of 32 for clean TILE ops
        l_tile = ((seq_len + TILE_SIZE - 1) // TILE_SIZE) * TILE_SIZE
        x_host = self.embed_table[ids]  # [L, D] bf16
        if l_tile > seq_len:
            x_host = torch.cat([x_host, torch.zeros((l_tile - seq_len, D), dtype=torch.bfloat16)], dim=0)
            pos = torch.cat([pos, torch.ones((l_tile - seq_len,), dtype=torch.long)], dim=0)

        cos_h, sin_h = build_rope_cos_sin(pos)
        mask_h = build_causal_pad_mask(real_len, l_tile)

        h = self._put(x_host.unsqueeze(0).unsqueeze(0), ttnn.bfloat16)  # [1, 1, L_tile, D]
        cos = self._put(cos_h, ttnn.bfloat16)
        sin = self._put(sin_h, ttnn.bfloat16)
        mask = self._put(mask_h, ttnn.bfloat16)
        scale = HD ** -0.5

        taps = []
        try:
            for i, ly in enumerate(self.layers):
                n = ttnn.rms_norm(h, epsilon=EPS, weight=ly["in_norm"], compute_kernel_config=self.kc_mm)
                qkv = ttnn.matmul(n, ly["w_qkv"], compute_kernel_config=self.kc_mm)
                ttnn.deallocate(n)
                q_flat = ttnn.slice(qkv, [0, 0, 0, 0], [1, 1, l_tile, NH * HD])
                k_flat = ttnn.slice(qkv, [0, 0, 0, NH * HD], [1, 1, l_tile, (NH + NKV) * HD])
                v_flat = ttnn.slice(qkv, [0, 0, 0, (NH + NKV) * HD], [1, 1, l_tile, (NH + 2 * NKV) * HD])
                ttnn.deallocate(qkv)

                q = ttnn.permute(ttnn.reshape(q_flat, (1, l_tile, NH, HD)), PERMUTE_BHLD)
                ttnn.deallocate(q_flat)
                k = ttnn.permute(ttnn.reshape(k_flat, (1, l_tile, NKV, HD)), PERMUTE_BHLD)
                ttnn.deallocate(k_flat)
                v = ttnn.permute(ttnn.reshape(v_flat, (1, l_tile, NKV, HD)), PERMUTE_BHLD)
                ttnn.deallocate(v_flat)

                q_n = ttnn.rms_norm(q, epsilon=EPS, weight=ly["q_norm"], compute_kernel_config=self.kc_mm)
                ttnn.deallocate(q)
                q = self._apply_rope(q_n, cos, sin)
                ttnn.deallocate(q_n)

                k_n = ttnn.rms_norm(k, epsilon=EPS, weight=ly["k_norm"], compute_kernel_config=self.kc_mm)
                ttnn.deallocate(k)
                k = self._apply_rope(k_n, cos, sin)
                ttnn.deallocate(k_n)

                attn_out = ttnn.transformer.scaled_dot_product_attention(
                    q, k, v, attn_mask=mask, is_causal=False, scale=scale, compute_kernel_config=self.kc_sdpa
                )
                ttnn.deallocate(q)
                ttnn.deallocate(k)
                ttnn.deallocate(v)
                attn_perm = ttnn.permute(attn_out, PERMUTE_BHLD)
                ttnn.deallocate(attn_out)
                attn_flat = ttnn.reshape(attn_perm, (1, 1, l_tile, NH * HD))
                o_proj = ttnn.matmul(attn_flat, ly["w_o"], compute_kernel_config=self.kc_mm)
                ttnn.deallocate(attn_perm)
                h_mid = ttnn.add(h, o_proj)
                ttnn.deallocate(o_proj)
                if i - 1 not in TAP_SET or l_tile != seq_len:
                    ttnn.deallocate(h)
                h = h_mid

                n2 = ttnn.rms_norm(h, epsilon=EPS, weight=ly["post_norm"], compute_kernel_config=self.kc_mm)
                gu = ttnn.matmul(n2, ly["w_gu"], compute_kernel_config=self.kc_mm)
                ttnn.deallocate(n2)
                gate = ttnn.slice(gu, [0, 0, 0, 0], [1, 1, l_tile, M])
                up = ttnn.slice(gu, [0, 0, 0, M], [1, 1, l_tile, 2 * M])
                ttnn.deallocate(gu)
                silu_gate = ttnn.silu(gate)
                ttnn.deallocate(gate)
                gated = ttnn.multiply(silu_gate, up)
                ttnn.deallocate(silu_gate)
                ttnn.deallocate(up)
                mlp = ttnn.matmul(gated, ly["w_down"], compute_kernel_config=self.kc_mm)
                ttnn.deallocate(gated)
                h_next = ttnn.add(h, mlp)
                ttnn.deallocate(mlp)
                ttnn.deallocate(h)
                h = h_next

                if i in TAP_SET:
                    taps.append(h if l_tile == seq_len else ttnn.slice(h, [0, 0, 0, 0], [1, 1, seq_len, D]))

            stacked = ttnn.concat(taps, dim=-1)
            # Note: reshape returns a new Python wrapper sharing stacked's device buffer;
            # never deallocate stacked here or out (pe_dev) becomes a dangling buffer!
            out = ttnn.reshape(stacked, (1, seq_len, N_TAPS * D))
            return out, seq_len, real_len
        finally:
            for t_ in (cos, sin, mask):
                if t_ is not None and t_.is_allocated():
                    ttnn.deallocate(t_)
            for t_ in taps:
                if t_ is not None and t_.is_allocated():
                    ttnn.deallocate(t_)
            if h is not None and h.is_allocated():
                ttnn.deallocate(h)


def test_against_oracle():
    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=65536, trace_region_size=16_000_000)
    try:
        d0 = r1.dram_view(ttnn, dev)
        enc = OnCardQwen3TextEncoder(dev, weight_dtype=ttnn.bfloat8_b, fidelity="HiFi3")
        d1 = r1.dram_view(ttnn, dev)
        dram_used_mib = round(d1["allocated_mib"] - d0["allocated_mib"], 1)
        print(f"TEXTENC LOADED: load_s={enc.load_s} dram_used_mib={dram_used_mib} dram_free_mib={d1['free_mib']}", flush=True)

        oracle_root = os.environ.get("FLUX3_ORACLE_DIR", "")
        if not oracle_root:
            raise RuntimeError("Set FLUX3_ORACLE_DIR to run oracle comparison")
        out_res = dict(load_s=enc.load_s, dram_used_mib=dram_used_mib, cases={})
        for cname in ("k0", "k1"):
            meta = json.load(open(os.path.join(oracle_root, "r0", cname, "meta.json")))
            io = load_file(os.path.join(oracle_root, "r0", cname, "io.safetensors"))
            want = io["encoder_hidden_states"]  # [1, L, 20480] bf16
            cap = meta.get("caption")
            if not cap:
                cap_path = os.path.join(oracle_root, "captions", f"{cname}.txt")
                if os.path.isfile(cap_path):
                    cap = open(cap_path).read()
            if not cap:
                print(f"WARN: no caption text found for {cname}, keys={list(meta.keys())}", flush=True)
                continue
            # Warm once (compile), then time 3 runs
            t_cold = time.perf_counter()
            got_dev, L, rlen = enc.encode_to_device(cap)
            ttnn.synchronize_device(dev)
            cold_s = time.perf_counter() - t_cold

            times = []
            for _ in range(3):
                t0 = time.perf_counter()
                got_dev, L, rlen = enc.encode_to_device(cap)
                ttnn.synchronize_device(dev)
                times.append(time.perf_counter() - t0)
            got = ttnn.to_torch(got_dev).reshape(1, L, 8 * D).to(torch.bfloat16)

            a = got.float().reshape(-1).double()
            b = want.float().reshape(-1).double()
            if a.shape == b.shape:
                am, bm = a - a.mean(), b - b.mean()
                pcc = float((am @ bm) / (am.norm() * bm.norm() + 1e-30))
                rel = float((a - b).norm() / (b.norm() + 1e-30))
                scale = float((a @ b) / (b @ b + 1e-30))
            else:
                pcc, rel, scale = -1.0, -1.0, -1.0
            out_res["cases"][cname] = dict(
                L=L, real_len=rlen, want_shape=list(want.shape), got_shape=list(got.shape),
                cold_s=round(cold_s, 3), warm_s=round(float(np.median(times)), 4),
                pcc=round(pcc, 6), scale=round(scale, 6), rel_l2=round(rel, 6),
            )
            print(f"TEXTENC {cname}:", json.dumps(out_res["cases"][cname]), flush=True)

        os.makedirs(f3cfg.DEFAULT_OUT_DIR, exist_ok=True)
        with open(os.path.join(f3cfg.DEFAULT_OUT_DIR, "card0_textenc_results.json"), "w") as f:
            json.dump(out_res, f, indent=2)
    finally:
        ttnn.close_mesh_device(dev)


if __name__ == "__main__":
    test_against_oracle()
