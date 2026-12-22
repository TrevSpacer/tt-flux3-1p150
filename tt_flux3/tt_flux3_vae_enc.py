#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""On-card Flux2VaeEncoder (~160 MiB) + TextEncoder scale-check on Card 0!
Reuses tt_dit's VaeConv2d, VaeDownBlock, VaeMidBlock, Linear to encode reference images directly on 1 P150!
"""
import gc, itertools, json, os, time
import numpy as np
import torch
from safetensors.torch import load_file
from PIL import Image

try:
    from tt_flux3 import config as f3cfg
except ImportError:
    import config as f3cfg
f3cfg.bootstrap_sys_path()
import ttnn
import h3_cardpics_r1 as r1
import cardpics_f3shape as sh
from models.tt_dit.layers.linear import Linear
from models.tt_dit.layers.module import Module, ModuleList, Parameter
from models.tt_dit.parallel.config import Flux2VaeParallelConfig, ParallelFactor
from models.tt_dit.utils.substate import pop_substate, rename_substate
from models.tt_dit.utils.tensor import local_device_to_torch
from models.tt_dit.models.vae.vae import (
    VaeContext,
    VaeConv2d,
    VaeMidBlock,
    VaeNormDescGroup,
    VaeResnetBlock,
    _norm,
)
import tt_flux3_textenc as te_mod

MODEL_DIR = f3cfg.DEFAULT_MODEL_DIR

# --- Conv3d Reference VAE Encoder constants (Rule 2a named constants) ---
CONV3D_IN_PAD_CH = 32
CONV3D_DS_MAX_C_BLK = 128
CONV3D_DS_H_BLK = 8
CONV3D_DS_W_BLK = 8
CONV3D_KERNEL_3X3 = (1, 3, 3)
CONV3D_STRIDE_2 = (1, 2, 2)
CONV3D_PAD_ZERO = (0, 0, 0)
CONV3D_KERNEL_ELEMS = 9
CONV3D_ENC_BLOCKINGS = {
    "conv_in": (32, 64, 8, 16),
    "down1_c1": (128, 64, 8, 16),
    "down2_c1": (128, 64, 8, 8),
    "conv_out": (128, 64, 4, 8),
}
DEFAULT_NORM_GROUPS = 32
DEFAULT_NORM_EPS = 1e-6
DEFAULT_BN_EPS = 1e-4
LATENT_PATCH_SIZE = 2
LATENT_MEAN_CH = 32
LATENT_PACKED_CH = 128
DOWN1_IDX = 1
DOWN2_IDX = 2
STRIDE2_PAD_SPEC = [(0, 0), (0, 1), (0, 1), (0, 0)]
PATCH_PERMUTE_ORDER = [0, 1, 3, 5, 2, 4]


def _safe_dealloc(t) -> None:
    if t is not None and t.is_allocated():
        ttnn.deallocate(t)


class Conv3dDownsampler(Module):
    """Zero-L1_SMALL stride-2 asymmetric-pad (0,1,0,1) 3x3 downsampler via ttnn.experimental.conv3d."""

    def __init__(self, *, num_channels: int, ctx: VaeContext):
        super().__init__()
        grid = ctx.device.compute_with_storage_grid_size()
        c_blk = min(CONV3D_DS_MAX_C_BLK, num_channels)
        self.num_channels = num_channels
        self._ctx = ctx
        self.conv_config = ttnn.Conv3dConfig(
            weights_dtype=ttnn.bfloat16,
            T_out_block=1,
            H_out_block=CONV3D_DS_H_BLK,
            W_out_block=CONV3D_DS_W_BLK,
            C_out_block=c_blk,
            C_in_block=c_blk,
            compute_with_storage_grid_size=(grid.x, grid.y),
        )
        self.weight = Parameter(
            total_shape=[CONV3D_KERNEL_ELEMS * num_channels, num_channels],
            device=ctx.device,
            pad_value=0,
        )
        self.bias = Parameter(total_shape=[1, num_channels], device=ctx.device, pad_value=0)
        self.compute_kernel_config = ttnn.init_device_compute_kernel_config(
            ctx.device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

    def _prepare_torch_state(self, state):
        if "conv.weight" in state:
            state["weight"] = state.pop("conv.weight")
        if "conv.bias" in state:
            state["bias"] = state.pop("conv.bias")
        if "weight" in state:
            w = state["weight"].unsqueeze(2)
            w_tt = ttnn.from_torch(w, dtype=ttnn.bfloat16, pad_value=0)
            prep = ttnn.experimental.prepare_conv3d_weights(
                weight_tensor=w_tt,
                C_in_block=self.conv_config.C_in_block,
                device=self._ctx.device,
            )
            state["weight"] = local_device_to_torch(prep)
        if "bias" in state:
            state["bias"] = state["bias"].reshape(1, -1)

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor:
        n, h, w, c = x.shape
        x_rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT) if x.layout != ttnn.ROW_MAJOR_LAYOUT else x
        x_pad = ttnn.pad(x_rm, STRIDE2_PAD_SPEC, value=0.0)
        if x_rm is not x:
            _safe_dealloc(x_rm)
        x_5d = ttnn.reshape(x_pad, (n, 1, h + 1, w + 1, c))
        y = ttnn.experimental.conv3d(
            input_tensor=x_5d,
            weight_tensor=self.weight.data,
            bias_tensor=self.bias.data,
            device=self._ctx.device,
            config=self.conv_config,
            output_channels=self.num_channels,
            kernel_size=CONV3D_KERNEL_3X3,
            stride=CONV3D_STRIDE_2,
            padding=CONV3D_PAD_ZERO,
            padding_mode="zeros",
            dtype=ttnn.bfloat16,
            compute_kernel_config=self.compute_kernel_config,
        )
        _safe_dealloc(x_pad)
        _, _, h2, w2, c2 = y.shape
        y4 = ttnn.reshape(y, (n, h2, w2, c2))
        y_tile = ttnn.to_layout(y4, ttnn.TILE_LAYOUT)
        _safe_dealloc(y)
        return y_tile


class Conv3dDownBlock(Module):
    """Encoder down-block using Conv3d resnet convs + Conv3d stride-2 downsampler (0 B L1_SMALL)."""

    def __init__(self, *, in_channels, out_channels, num_layers, downsample, norm, ctx):
        super().__init__()
        self.resnets = ModuleList(
            VaeResnetBlock(
                in_channels=in_channels if i == 0 else out_channels,
                out_channels=out_channels,
                norm=norm,
                ctx=ctx,
            )
            for i in range(num_layers)
        )
        self.downsampler = Conv3dDownsampler(num_channels=out_channels, ctx=ctx) if downsample else None

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor:
        for blk in self.resnets:
            x_next = blk.forward(x)
            _safe_dealloc(x)
            x = x_next
        if self.downsampler is not None:
            x_next = self.downsampler.forward(x)
            _safe_dealloc(x)
            x = x_next
        return x


class Flux2VaeEncoder(Module):
    """Zero-L1_SMALL 100%-Conv3d Flux2VaeEncoder for reference-image encoding on 1 P150 (~69 MiB DRAM, ~62 ms)."""
    _PATCH_SIZE = LATENT_PATCH_SIZE

    def __init__(self, *, device, parallel_config, ccl_manager=None, in_channels=3, block_out_channels=(128, 256, 512, 512), layers_per_block=2, z_channels=32):
        super().__init__()
        del parallel_config
        ctx = VaeContext(
            tp_axis=None, device=device, ccl_manager=ccl_manager,
            h_mesh_axis=None, h_factor=1, w_mesh_axis=None, w_factor=1, use_conv3d=True,
        )
        self._ctx = ctx
        grid = device.compute_with_storage_grid_size()
        norm_desc = VaeNormDescGroup(num_groups=DEFAULT_NORM_GROUPS, eps=DEFAULT_NORM_EPS)
        # Pad RGB input 3 -> 32 channels (exact zero-padding) so conv_in runs cleanly on Conv3d (0 B L1_SMALL)
        self.conv_in = VaeConv2d(CONV3D_IN_PAD_CH, block_out_channels[0], kernel_size=3, padding=1, ctx=ctx)
        ch_pairs = [(block_out_channels[0], block_out_channels[0])] + list(itertools.pairwise(block_out_channels))
        self.down_blocks = ModuleList(
            Conv3dDownBlock(
                in_channels=ch_in, out_channels=ch_out, num_layers=layers_per_block,
                downsample=(i != len(block_out_channels) - 1),
                norm=norm_desc, ctx=ctx,
            )
            for i, (ch_in, ch_out) in enumerate(ch_pairs)
        )
        self.mid_block = VaeMidBlock(num_channels=block_out_channels[-1], norm=norm_desc, ctx=ctx)
        self.conv_norm_out = _norm(norm_desc, num_channels=block_out_channels[-1], ctx=ctx, activation_fn="silu")
        # encoder conv_out produces 2 * z_channels (mean + logvar = 64 channels)
        self.conv_out = VaeConv2d(block_out_channels[-1], 2 * z_channels, kernel_size=3, padding=1, tensor_parallel=False, ctx=ctx)
        self.quant_conv = Linear(2 * z_channels, 2 * z_channels, mesh_device=ctx.device)
        bn_size = self._PATCH_SIZE ** 2 * z_channels  # 128
        self.bn_running_mean = Parameter(total_shape=[bn_size], device=ctx.device)
        self.bn_running_var = Parameter(total_shape=[bn_size], device=ctx.device)
        self.bn_eps = DEFAULT_BN_EPS
        self._bn_std = None

        # Assign 11x10 Conv3d blockings to encoder layers absent from tt_dit's decoder table
        def _set_c3d(mod, key):
            ci, co, hb, wb = CONV3D_ENC_BLOCKINGS[key]
            mod.inner.conv_config = ttnn.Conv3dConfig(
                weights_dtype=ttnn.bfloat16,
                T_out_block=1,
                H_out_block=hb,
                W_out_block=wb,
                C_out_block=co,
                C_in_block=ci,
                compute_with_storage_grid_size=(grid.x, grid.y),
            )

        _set_c3d(self.conv_in, "conv_in")
        _set_c3d(self.down_blocks[DOWN1_IDX].resnets[0].conv1, "down1_c1")
        _set_c3d(self.down_blocks[DOWN2_IDX].resnets[0].conv1, "down2_c1")
        _set_c3d(self.conv_out, "conv_out")

        kc_h2 = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        kc_h4 = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        for m in r1.iter_modules(self):
            if hasattr(m, "compute_kernel_config"):
                m.compute_kernel_config = kc_h2
        self.conv_in.inner.compute_kernel_config = kc_h4
        self.conv_out.inner.compute_kernel_config = kc_h4

    def _prepare_torch_state(self, state):
        pop_substate(state, "decoder")
        pop_substate(state, "post_quant_conv")
        if "quant_conv.weight" in state:
            state["quant_conv.weight"] = state["quant_conv.weight"].squeeze(-1).squeeze(-1)
        if "bn.running_mean" in state:
            state["bn_running_mean"] = state.pop("bn.running_mean")
        if "bn.running_var" in state:
            state["bn_running_var"] = state.pop("bn.running_var")
        state.pop("bn.num_batches_tracked", None)
        rename_substate(state, "encoder", "")
        if "conv_in.weight" in state:
            w = state["conv_in.weight"]
            if w.shape[1] < CONV3D_IN_PAD_CH:
                kh, kw = w.shape[-2], w.shape[-1]
                pad = torch.zeros(
                    (w.shape[0], CONV3D_IN_PAD_CH - w.shape[1], kh, kw),
                    dtype=w.dtype,
                )
                state["conv_in.weight"] = torch.cat([w, pad], dim=1)
        for k in list(state.keys()):
            if ".downsamplers.0." in k:
                state[k.replace(".downsamplers.0.", ".downsampler.")] = state.pop(k)

    def forward(self, x):
        return self.encode_image_to_tokens(x)

    def encode_image_to_tokens(self, img_nhwc_bf16: torch.Tensor):
        """Input: [1, H, W, 3] in [-1, 1] bf16 -> [1, (H/16)*(W/16), 128] normalized patchified latent tokens on device!"""
        if self._bn_std is None:
            v_eps = ttnn.add(self.bn_running_var.data, self.bn_eps)
            self._bn_std = ttnn.sqrt(v_eps)
            _safe_dealloc(v_eps)
        b, h, w, c = img_nhwc_bf16.shape
        if c < CONV3D_IN_PAD_CH:
            pad_buf = torch.zeros((b, h, w, CONV3D_IN_PAD_CH), dtype=img_nhwc_bf16.dtype)
            pad_buf[..., :c] = img_nhwc_bf16
            img_in = pad_buf
        else:
            img_in = img_nhwc_bf16.contiguous()
        x = ttnn.from_torch(img_in, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self._ctx.device)
        moments = mean = mean_rm = p_perm = toks = sub = None
        try:
            x_next = self.conv_in.forward(x)
            _safe_dealloc(x)
            x = x_next
            for blk in self.down_blocks:
                x = blk.forward(x)
            x_next = self.mid_block.forward(x)
            _safe_dealloc(x)
            x = x_next
            x_next = self.conv_norm_out.forward(x)
            _safe_dealloc(x)
            x = x_next
            x_next = self.conv_out.forward(x)
            _safe_dealloc(x)
            x = x_next
            moments = self.quant_conv.forward(x)  # [1, H/8, W/8, 64]
            _safe_dealloc(x)
            x = None
            h8, w8 = int(moments.shape[1]), int(moments.shape[2])
            mean = ttnn.slice(moments, [0, 0, 0, 0], [1, h8, w8, LATENT_MEAN_CH])
            _safe_dealloc(moments)
            moments = None
            # Patchify: (1, H8, W8, 32) -> (1, H8/2, 2, W8/2, 2, 32) -> permute(0, 1, 3, 5, 2, 4) -> (1, n_tok, 128)
            mean_rm = ttnn.to_layout(mean, ttnn.ROW_MAJOR_LAYOUT)
            _safe_dealloc(mean)
            mean = None
            p = mean_rm.reshape([1, h8 // LATENT_PATCH_SIZE, LATENT_PATCH_SIZE, w8 // LATENT_PATCH_SIZE, LATENT_PATCH_SIZE, LATENT_MEAN_CH])
            p_perm = ttnn.permute(p, PATCH_PERMUTE_ORDER)
            _safe_dealloc(mean_rm)
            mean_rm = None
            toks_rm = p_perm.reshape([1, (h8 // LATENT_PATCH_SIZE) * (w8 // LATENT_PATCH_SIZE), LATENT_PACKED_CH])
            toks = ttnn.to_layout(toks_rm, ttnn.TILE_LAYOUT)
            _safe_dealloc(p_perm)
            p_perm = None
            sub = ttnn.subtract(toks, self.bn_running_mean.data)
            _safe_dealloc(toks)
            toks = None
            normed = ttnn.divide(sub, self._bn_std)
            _safe_dealloc(sub)
            sub = None
            return normed
        except Exception:
            for t_ in (x, moments, mean, mean_rm, p_perm, toks, sub):
                _safe_dealloc(t_)
            raise


def main():
    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=65536, trace_region_size=16_000_000)
    try:
        oracle_root = os.environ.get("FLUX3_ORACLE_DIR", "")
        if not oracle_root:
            raise RuntimeError("Set FLUX3_ORACLE_DIR to run oracle comparison")
        enc = te_mod.OnCardQwen3TextEncoder(dev, weight_dtype=ttnn.bfloat8_b, fidelity="HiFi3")
        io_k0 = load_file(os.path.join(oracle_root, "r0", "k0", "io.safetensors"))
        want = io_k0["encoder_hidden_states"]  # [1, 240, 20480]
        cap_k0 = open(os.path.join(oracle_root, "captions", "k0.txt")).read()
        got_dev, L, rlen = enc.encode_to_device(cap_k0)
        ttnn.synchronize_device(dev)
        got = ttnn.to_torch(got_dev).reshape(1, L, 20480).to(torch.bfloat16)

        def stats(a, b):
            a, b = a.float().reshape(-1).double(), b.float().reshape(-1).double()
            am, bm = a - a.mean(), b - b.mean()
            pcc = float((am @ bm) / (am.norm() * bm.norm() + 1e-30))
            sc = float((a @ b) / (b @ b + 1e-30))
            return dict(pcc=round(pcc, 6), scale=round(sc, 6), a_std=round(float(a.std()), 4), b_std=round(float(b.std()), 4))

        print("TE_DIAG real_tokens:", stats(got[:, :rlen], want[:, :rlen]), flush=True)
        print("TE_DIAG pad_tokens:", stats(got[:, rlen:], want[:, rlen:]), flush=True)
        for ti in range(8):
            s_t = stats(got[:, :rlen, ti*2560:(ti+1)*2560], want[:, :rlen, ti*2560:(ti+1)*2560])
            print(f"TE_DIAG tap {ti} (layer {te_mod.TAP_LAYERS[ti]}):", s_t, flush=True)
        del enc
        gc.collect()

        # 2. Build & Verify Flux2VaeEncoder on Card 0!
        d0 = r1.dram_view(ttnn, dev)
        pc = Flux2VaeParallelConfig(
            tp_parallel=None,
            h_parallel=ParallelFactor(factor=1, mesh_axis=0),
            w_parallel=ParallelFactor(factor=1, mesh_axis=1),
        )
        t_ld = time.perf_counter()
        venc = Flux2VaeEncoder(device=dev, parallel_config=pc)
        vae_sd = load_file(os.path.join(MODEL_DIR, "vae", "diffusion_pytorch_model.safetensors"))
        inc = venc.load_torch_state_dict(vae_sd, strict=True)
        d1 = r1.dram_view(ttnn, dev)
        print(f"VAE_ENC LOADED: load_s={time.perf_counter()-t_ld:.2f} missing={list(inc.missing_keys)[:5]} unexpected={list(inc.unexpected_keys)[:5]} dram_used_mib={d1['allocated_mib']-d0['allocated_mib']:.1f}", flush=True)

        # Test against real k1 reference image oracle!
        meta_k1 = json.load(open(os.path.join(oracle_root, "r0", "k1", "meta.json")))
        io_k1 = load_file(os.path.join(oracle_root, "r0", "k1", "io.safetensors"))
        want_ref = io_k1["image_cond_hidden_states"]  # [1, n_ref, 128]
        print("k1 refs meta:", meta_k1.get("refs"), "ref_px:", meta_k1.get("ref_px"), "want_ref shape:", list(want_ref.shape), flush=True)

        ref_name = meta_k1["refs"][0]
        ref_path = None
        for dp, _, fns in os.walk(oracle_root):
            if ref_name in fns:
                ref_path = os.path.join(dp, ref_name)
                break
        if ref_path:
            im = Image.open(ref_path).convert("RGB")
            fw, fh = sh.fit_ref(*im.size, meta_k1["ref_px"])
            s = max(fw / im.size[0], fh / im.size[1])
            rs = im.resize((max(fw, round(im.size[0] * s)), max(fh, round(im.size[1] * s))), Image.Resampling.LANCZOS)
            left, top = (rs.size[0] - fw) // 2, (rs.size[1] - fh) // 2
            im = rs.crop((left, top, left + fw, top + fh))
            arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0  # [-1, 1] [H, W, 3]
            img_t = torch.from_numpy(arr).unsqueeze(0).to(torch.bfloat16)

            # Warm + time!
            t_c = time.perf_counter()
            got_ref_dev = venc.encode_image_to_tokens(img_t)
            ttnn.synchronize_device(dev)
            cold_s = time.perf_counter() - t_c
            times = []
            for _ in range(3):
                t0 = time.perf_counter()
                got_ref_dev = venc.encode_image_to_tokens(img_t)
                ttnn.synchronize_device(dev)
                times.append(time.perf_counter() - t0)
            got_ref = ttnn.to_torch(got_ref_dev).reshape(want_ref.shape).to(torch.bfloat16)
            st = stats(got_ref, want_ref)
            print(f"VAE_ENC k1 ({fw}x{fh}): cold_s={cold_s:.3f} warm_s={float(np.median(times)):.4f} {st}", flush=True)
        else:
            print("WARN: ref image not found:", ref_name, flush=True)
    finally:
        ttnn.close_mesh_device(dev)


if __name__ == "__main__":
    main()
