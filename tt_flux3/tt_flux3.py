#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""tt_flux3.py -- the FLUX 3 Image Klein transformer in ttnn, composed of tt_dit 0.81.1 parts (plan h3-flux3-port P1-P4). tt_dit itself is not edited.

`key_map` is pure (no ttnn, no torch): it says where every one of the 359 checkpoint tensors goes, and a test holds it to the real index. The ttnn classes are built inside
`_tt()` so this module imports on a host with no ttnn.

The arch diff, in one place:
  * mode block (FLUX.3 Flux3ModeTransformerBlock) = tt_dit Flux2SingleTransformerBlock: norm -> attn || swiglu ff -> proj_out([attn, mlp]) -> addcmul gate. FLUX.3's attn to_out
    and ff.linear_out are both bias-free and summed, so [attn, mlp] @ cat(W_o, W_ff_out)^T is that sum: the two weights are concatenated into the parent's proj_out.
  * joint block (Flux3SingleTransformerBlock) = the same block over ONE sequence [img, ref, txt] with per-token (shift, 1+scale, gate) in place of the broadcast vector.
    The per-token mods come from one one-hot matmul per step (onehot [1,S,32] @ mods [1,32,9216], HiFi4 + fp32 acc: a one-hot row copies one bf16 value exactly).
  * the last joint block keeps the image tokens only ([:, :n_img] on the residual, the attention output and the gate), as the parent's compute_prompt_output=False does.
  * time: TE(fed(t)) + TTE(fed(target)) for the image tokens, TE(0) + TTE(fed(target)) for txt and ref = CombinedTimestepGuidanceTextProjEmbeddings (timestep + guidance).
  * modulation: two merged linears (time_mod_img: 8 chunks, time_mod_zero: 12), the +1 of every scale chunk folded into the bias (cardpics_f3shape.MOD_SOURCES).
Segfault guard: no ttnn.deallocate anywhere in this file (G-SEG-1); the ref stream is None at 0 refs and stream_plan refuses L <= 0 or S > S_MAX before any op (G-SEG-2).
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import cardpics_f3shape as sh  # noqa: E402

CFG = dict(in_channels=128, num_layers=5, num_single_layers=28, attention_head_dim=128, num_attention_heads=24, joint_attention_dim=20480)
DIM = CFG["attention_head_dim"] * CFG["num_attention_heads"]       # 3072
BLOCK_PREFIX = {"txt_mode_blocks": "txt_blocks", "mode_blocks.image": "img_blocks", "mode_blocks.image_cond": "ref_blocks", "single_transformer_blocks": "joint_blocks"}
_BLOCK_RE = re.compile(r"^(txt_mode_blocks|mode_blocks\.image_cond|mode_blocks\.image|single_transformer_blocks)\.(\d+)\.(.+)$")
_IN_BLOCK = {"attn.to_q.weight": ("attn.to_q.weight", 0), "attn.to_k.weight": ("attn.to_k.weight", 0), "attn.to_v.weight": ("attn.to_v.weight", 0),
             "attn.norm_q.weight": ("attn.norm_q.weight", 0), "attn.norm_k.weight": ("attn.norm_k.weight", 0),
             "attn.to_out.0.weight": ("attn.to_out.weight", 0), "ff.linear_out.weight": ("attn.to_out.weight", 1),       # concatenated on dim 1 -> the parent's proj_out
             "ff.linear_in.weight": ("proj_mlp.weight", 0)}                                                                  # rolled by half (swiglu order)
_TOP = {"timestep_embedder.linear_1.weight": "time_guidance_embed.timestep_embedder.linear_1.weight",
        "timestep_embedder.linear_2.weight": "time_guidance_embed.timestep_embedder.linear_2.weight",
        "target_timestep_embedder.linear_1.weight": "time_guidance_embed.guidance_embedder.linear_1.weight",
        "target_timestep_embedder.linear_2.weight": "time_guidance_embed.guidance_embedder.linear_2.weight",
        "x_embedders.image.weight": "x_embedder_img.weight", "x_embedders.image_cond.weight": "x_embedder_ref.weight",
        "context_embedder.weight": "context_embedder.weight", "proj_out.weight": "proj_out.weight"}


def key_map(names):
    """checkpoint key -> (tt key, part). `part` orders the pieces of a merged tensor (to_out | ff.linear_out; the modulation sources). An unknown key raises KeyError."""
    mods = {}
    for target, srcs in (("time_mod_img.weight", sh.MOD_SOURCES["img"]), ("time_mod_zero.weight", sh.MOD_SOURCES["zero"])):
        for part, (prefix, _, _) in enumerate(srcs):
            mods[prefix + ".weight"] = (target, part)
    out = {}
    for k in names:
        m = _BLOCK_RE.match(k)
        if m:
            sub = _IN_BLOCK.get(m.group(3))
            if sub is None:
                raise KeyError(k)
            out[k] = (f"{BLOCK_PREFIX[m.group(1)]}.{m.group(2)}.{sub[0]}", sub[1])
        elif k in mods:
            out[k] = mods[k]
        elif k in _TOP:
            out[k] = (_TOP[k], 0)
        else:
            raise KeyError(k)
    return out


def load_state(model_dir):
    """Both transformer shards merged into one dict (r1.build_model loads a single file)."""
    import json
    from safetensors.torch import load_file
    d = os.path.join(model_dir, "transformer")
    idx = json.load(open(os.path.join(d, "diffusion_pytorch_model.safetensors.index.json")))
    state = {}
    for shard in sorted(set(idx["weight_map"].values())):
        state.update(load_file(os.path.join(d, shard)))
    key_map(state)                        # every key accounted for before anything touches the device
    return state


_NS = None


def _tt():
    """Build the ttnn classes once (imports tt_dit). -> namespace with F3ModeBlock, F3JointBlock, TtFlux3, build."""
    global _NS
    if _NS is not None:
        return _NS
    import types
    import torch
    import ttnn
    from models.tt_dit.blocks.attention_opt import Attention
    from models.tt_dit.layers.embeddings import CombinedTimestepGuidanceTextProjEmbeddings
    from models.tt_dit.layers.linear import ColParallelLinear, RowParallelLinear, prepare_chunked_linear_output
    from models.tt_dit.layers.module import Module, ModuleList
    from models.tt_dit.layers.normalization import DistributedLayerNorm
    from models.tt_dit.models.transformers.transformer_flux2 import Flux2SingleTransformerBlock
    from models.tt_dit.utils.substate import rename_substate

    class F3ModeBlock(Flux2SingleTransformerBlock):
        """A FLUX.3 mode block: the parent block with FLUX.3's weight layout."""

        def _prepare_torch_state(self, state):
            if "attn.to_out.0.weight" in state:
                state["attn.to_out.weight"] = torch.cat([state.pop("attn.to_out.0.weight"), state.pop("ff.linear_out.weight")], dim=1)
            w = state.pop("ff.linear_in.weight", None)
            if w is not None:
                state["proj_mlp.weight"] = torch.roll(w, shifts=w.shape[0] // 2, dims=0)
            super()._prepare_torch_state(state)

        def run(self, x, n, rope, mods):
            return self.forward(spatial_prompt_concat=x, spatial_size=n, time_embed=None, combined_rope=rope, temb_mod_params=mods, spatial_sequence_length=n,
                                compute_prompt_output=True)

    class F3JointBlock(F3ModeBlock):
        """A FLUX.3 joint block over [img, ref, txt] with per-token mods; `last` keeps the image tokens only."""
        _stage_tap = None                                   # diagnosis only (h3_cardpics_f3gate --stages): tap(name, tensor) after each stage of an eager run; None in every traced run

        def run(self, x, S, n_img, rope, tok, last=False):
            shift, scale1, gate = tok                       # [1, S, D/tp] each
            x_c = ttnn.squeeze(self.norm(ttnn.unsqueeze(x, 0), dynamic_weight=ttnn.unsqueeze(scale1, 0), dynamic_bias=ttnn.unsqueeze(shift, 0)), 0)
            x_a, _ = self.attn.forward(sequence_1=x_c, sequence_1_rope=rope, sequence_1_length=S)
            if last:                                        # slices only; nothing a slice reads or returns is deallocated (G-SEG-1)
                x_c, x_a, x, gate = x_c[:, :n_img, :], x_a[:, :n_img, :], x[:, :n_img, :], gate[:, :n_img, :]
            mlp = self.proj_mlp(x_c, parallel_config=self._parallel_config, use_heuristic_mmcfg=True,
                                core_grid=Attention.get_core_grid(x_c.shape[-2], self._mesh_device.compute_with_storage_grid_size()))
            p = self.proj_out([x_a, mlp])
            out = ttnn.addcmul(x, p, gate)
            if self._stage_tap is not None:
                for name, t in (("x", x), ("shift", shift), ("scale1", scale1), ("gate", gate), ("x_c", x_c), ("x_a", x_a), ("mlp", mlp), ("p", p), ("out", out)):
                    self._stage_tap(name, t)
            return out

    class TtFlux3(Module):
        def __init__(self, *, mesh, parallel_config, ccl_manager):
            super().__init__()
            tp_axis = parallel_config.tensor_parallel.mesh_axis
            kw = dict(dim=DIM, num_heads=CFG["num_attention_heads"], head_dim=CFG["attention_head_dim"], device=mesh, ccl_manager=ccl_manager, parallel_config=parallel_config,
                      padding_config=None)
            self.time_guidance_embed = CombinedTimestepGuidanceTextProjEmbeddings(embedding_dim=DIM, pooled_projection_dim=0, bias=False, with_guidance=True, mesh_device=mesh)
            spec = sh.merged_mod_spec()
            self._chunks = {k: v["n_chunks"] for k, v in spec.items()}
            self._scale_idx = {k: set(v["scale_idx"]) for k, v in spec.items()}
            self.time_mod_img = ColParallelLinear(DIM, self._chunks["img"] * DIM, bias=True, mesh_device=mesh, mesh_axis=tp_axis, chunks=self._chunks["img"])
            self.time_mod_zero = ColParallelLinear(DIM, self._chunks["zero"] * DIM, bias=True, mesh_device=mesh, mesh_axis=tp_axis, chunks=self._chunks["zero"])
            self.context_embedder = ColParallelLinear(CFG["joint_attention_dim"], DIM, bias=False, mesh_device=mesh, mesh_axis=tp_axis)
            self.x_embedder_img = ColParallelLinear(CFG["in_channels"], DIM, bias=False, mesh_device=mesh, mesh_axis=tp_axis)
            self.x_embedder_ref = ColParallelLinear(CFG["in_channels"], DIM, bias=False, mesh_device=mesh, mesh_axis=tp_axis)
            self.txt_blocks = ModuleList(F3ModeBlock(**kw) for _ in range(CFG["num_layers"]))
            self.img_blocks = ModuleList(F3ModeBlock(**kw) for _ in range(CFG["num_layers"]))
            self.ref_blocks = ModuleList(F3ModeBlock(**kw) for _ in range(CFG["num_layers"]))
            self.joint_blocks = ModuleList(F3JointBlock(**kw) for _ in range(CFG["num_single_layers"]))
            self.norm_out = DistributedLayerNorm(DIM, norm_eps=1e-6, norm_elementwise_affine=False, mesh_device=mesh, mesh_axis=tp_axis, ccl_manager=ccl_manager)
            self.proj_out = RowParallelLinear(DIM, CFG["in_channels"], bias=False, mesh_device=mesh, mesh_axis=tp_axis, ccl_manager=ccl_manager)
            self.mesh, self._tp = mesh, parallel_config.tensor_parallel.factor
            self.onehot_cfg = ttnn.init_device_compute_kernel_config(mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True,
                                                                     packer_l1_acc=True)

        def _prepare_torch_state(self, state):
            for name, srcs in (("img", sh.MOD_SOURCES["img"]), ("zero", sh.MOD_SOURCES["zero"])):
                ws = [state.pop(p + ".weight", None) for p, _, _ in srcs]
                if all(w is not None for w in ws):
                    state[f"time_mod_{name}.weight"] = torch.cat(ws, dim=0)
                    state[f"time_mod_{name}.bias"] = torch.cat([torch.full([DIM], 1.0 if i in self._scale_idx[name] else 0.0) for i in range(self._chunks[name])])
                prepare_chunked_linear_output(state, prefix=f"time_mod_{name}", device_count=self._tp, chunks=self._chunks[name])
            for src, dst in (("timestep_embedder", "time_guidance_embed.timestep_embedder"), ("target_timestep_embedder", "time_guidance_embed.guidance_embedder"),
                             ("x_embedders.image_cond", "x_embedder_ref"), ("x_embedders.image", "x_embedder_img")):
                rename_substate(state, src, dst)
            for src, dst in BLOCK_PREFIX.items():
                if src == "mode_blocks.image":
                    for k in [k for k in state if k.startswith("mode_blocks.image.")]:
                        state["img_blocks." + k[len("mode_blocks.image."):]] = state.pop(k)
                else:
                    rename_substate(state, src, dst)

        def temb(self, t_fed, target_fed, zero):
            """-> (img mods [8 chunks], zero mods [12 chunks]); each chunk [1, 1, D/tp] bf16, scale chunks already 1+scale."""
            out = []
            for name, t in (("img", t_fed), ("zero", zero)):
                e = self.time_guidance_embed(timestep=t, guidance=target_fed)
                ttnn.silu(e, output_tensor=e)
                e = e.reshape([e.shape[-2], 1, e.shape[-1]])
                out.append(getattr(self, f"time_mod_{name}")(e, dtype=ttnn.bfloat16))
            return out

        def tok_mods(self, m_img, m_ref, m_txt, onehot, tap=None):
            """Per-token (shift, 1+scale, gate), each [1, S, D/tp]: onehot [1, S, 32] @ [m_img; m_ref; m_txt; 0...] [1, 32, 3D/tp]."""
            r_img, r_txt = ttnn.concat(list(m_img), dim=-1), ttnn.concat(list(m_txt), dim=-1)
            r_ref = ttnn.concat(list(m_ref), dim=-1) if m_ref is not None else ttnn.zeros_like(r_img)     # 0 refs: a zero row no token selects
            mods = ttnn.concat([r_img, r_ref, r_txt], dim=-2)                                     # [1, 3, 3D/tp]
            mods = ttnn.pad(mods, [(0, 0), (0, sh.ONEHOT_K - 3), (0, 0)], value=0.0)
            tok = ttnn.matmul(onehot, mods, compute_kernel_config=self.onehot_cfg)
            if tap is not None:                                                                   # G-BLOCK's one-hot check: every token's row must equal its segment's row exactly
                tap("tok_rows", mods)
                tap("tok", tok)
            d = m_img[0].shape[-1]
            return tok, (tok[:, :, :d], tok[:, :, d:2 * d], tok[:, :, 2 * d:3 * d])

        def forward(self, img, ref, prompt, t_fed, target_fed, zero, ropes, onehot, plan, tap=None, red=False):
            """img [1, n_img, 128], ref [1, n_ref, 128] | None, prompt [1, L, 20480], t_fed / target_fed / zero float32 [1, 1], ropes dict(img, ref, txt, joint) of (cos, sin),
            onehot [1, S, 32] bf16, plan = cardpics_f3shape.stream_plan(...). -> [1, n_img, 128].
            G-BLOCK only (eager, never traced): tap(name, tensor) after every block, names as f3_oracle's taps (txt_mode.i, mode.image.i, mode.image_cond.i, joint.i = the [img, ref, txt]
            sequence); red=True swaps shift and scale of image mode block 0, the gate's red control."""
            tap = tap or (lambda name, t: None)
            n_img, n_ref, L, S = plan["img"], plan["ref"], plan["txt"], plan["S"]
            assert (ref is None) == (n_ref is None) and L > 0
            mi, mz = self.temb(t_fed, target_fed, zero)
            x = self.x_embedder_img(img)
            for i, b in enumerate(self.img_blocks):
                m = (mi[1], mi[0], mi[2]) if red and i == 0 else tuple(mi[0:3])
                x = b.run(x, n_img, ropes["img"], m)
                tap(f"mode.image.{i}", x)
            t = self.context_embedder(prompt)
            for i, b in enumerate(self.txt_blocks):
                t = b.run(t, L, ropes["txt"], tuple(mz[0:3]))
                tap(f"txt_mode.{i}", t)
            parts = [x]
            if ref is not None:
                r = self.x_embedder_ref(ref)
                for i, b in enumerate(self.ref_blocks):
                    r = b.run(r, n_ref, ropes["ref"], tuple(mz[3:6]))
                    tap(f"mode.image_cond.{i}", r)
                parts.append(r)
            parts.append(t)
            seq = ttnn.concat(parts, dim=1)
            _, tok = self.tok_mods(mi[3:6], mz[9:12] if ref is not None else None, mz[6:9], onehot, tap=tap)
            last = len(self.joint_blocks) - 1
            for i, b in enumerate(self.joint_blocks):
                seq = b.run(seq, S, n_img, ropes["joint"], tok, last=(i == last))
                tap(f"joint.{i}", seq)
            out = ttnn.squeeze(self.norm_out(ttnn.unsqueeze(seq, 0), dynamic_weight=mi[6], dynamic_bias=mi[7]), 0)
            return self.proj_out(out, gather_output=True)

    def build(mesh, model_dir, tp=1):
        from models.tt_dit.parallel.config import DiTGParallelConfigNoCFG, ParallelFactor
        from models.tt_dit.parallel.manager import CCLManager
        ccl = CCLManager(mesh_device=mesh, num_links=1, topology=ttnn.Topology.Linear)
        pc = DiTGParallelConfigNoCFG(tensor_parallel=ParallelFactor(factor=tp, mesh_axis=1), sequence_parallel=ParallelFactor(factor=1, mesh_axis=0))
        model = TtFlux3(mesh=mesh, parallel_config=pc, ccl_manager=ccl)
        inc = model.load_torch_state_dict(load_state(model_dir), strict=True)
        if list(inc.missing_keys) or list(inc.unexpected_keys):
            raise RuntimeError(f"weights: missing {list(inc.missing_keys)[:5]} unexpected {list(inc.unexpected_keys)[:5]}")
        return model

    _NS = types.SimpleNamespace(F3ModeBlock=F3ModeBlock, F3JointBlock=F3JointBlock, TtFlux3=TtFlux3, build=build)
    return _NS


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        import json
        fx = os.path.join(os.path.dirname(HERE), "tests", "fixtures", "flux3_transformer_index.json")
        m = key_map(sorted(json.load(open(fx))["weight_map"]))
        ok = len(m) == 359
        print(f"  {'PASS' if ok else 'FAIL'}  key_map maps all 359 checkpoint keys")
        print(f"tt_flux3.py selftest {'PASS' if ok else 'FAIL'}")
        sys.exit(0 if ok else 1)
    print(__doc__)
    sys.exit(2)
