#!/usr/bin/env python3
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
from models.tt_dit.models.vae.vae import VaeContext, VaeConv2d, VaeMidBlock, VaeNormDescGroup, VaeDownBlock, _norm
import tt_flux3_textenc as te_mod

MODEL_DIR = f3cfg.DEFAULT_MODEL_DIR


class Flux2VaeEncoder(Module):
    """Mirror of tt_dit Flux2VaeDecoder for reference-image encoding on 1 P150 (~160 MiB DRAM)."""
    _PATCH_SIZE = 2

    def __init__(self, *, device, parallel_config, ccl_manager=None, in_channels=3, block_out_channels=(128, 256, 512, 512), layers_per_block=2, z_channels=32):
        super().__init__()
        ctx = VaeContext(
            tp_axis=None, device=device, ccl_manager=ccl_manager,
            h_mesh_axis=None, h_factor=1, w_mesh_axis=None, w_factor=1, use_conv3d=False,
        )
        self._ctx = ctx
        eps = 1e-6
        self.conv_in = VaeConv2d(in_channels, block_out_channels[0], kernel_size=3, padding=1, ctx=ctx)
        ch_pairs = [(block_out_channels[0], block_out_channels[0])] + list(itertools.pairwise(block_out_channels))
        self.down_blocks = ModuleList(
            VaeDownBlock(
                in_channels=ch_in, out_channels=ch_out, num_layers=layers_per_block,
                downsample=(i != len(block_out_channels) - 1),
                norm=VaeNormDescGroup(num_groups=32, eps=eps), ctx=ctx,
            )
            for i, (ch_in, ch_out) in enumerate(ch_pairs)
        )
        self.mid_block = VaeMidBlock(num_channels=block_out_channels[-1], norm=VaeNormDescGroup(num_groups=32, eps=eps), ctx=ctx)
        self.conv_norm_out = _norm(VaeNormDescGroup(num_groups=32, eps=eps), num_channels=block_out_channels[-1], ctx=ctx, activation_fn="silu")
        # encoder conv_out produces 2 * z_channels (mean + logvar = 64 channels)
        self.conv_out = VaeConv2d(block_out_channels[-1], 2 * z_channels, kernel_size=3, padding=1, tensor_parallel=False, ctx=ctx)
        self.quant_conv = Linear(2 * z_channels, 2 * z_channels, mesh_device=ctx.device)
        bn_size = self._PATCH_SIZE ** 2 * z_channels  # 128
        self.bn_running_mean = Parameter(total_shape=[bn_size], device=ctx.device)
        self.bn_running_var = Parameter(total_shape=[bn_size], device=ctx.device)
        self.bn_eps = 1e-4
        # Clear decoder-tuned slice_params on stride-2 downsamplers so 512x512 (out_w=64 -> max 2 slices) never asks for 4 slices!
        for blk in self.down_blocks:
            ds = getattr(blk, "downsampler", None)
            if ds is not None and hasattr(ds, "conv") and hasattr(ds.conv, "inner"):
                ds.conv.inner.slice_params = {}
                ds.conv.inner.slice_default = {}

    def _prepare_torch_state(self, state):
        pop_substate(state, "decoder")
        pop_substate(state, "post_quant_conv")
        if "quant_conv.weight" in state:
            state["quant_conv.weight"] = state["quant_conv.weight"].squeeze(2, 3)
        if "bn.running_mean" in state:
            state["bn_running_mean"] = state.pop("bn.running_mean")
        if "bn.running_var" in state:
            state["bn_running_var"] = state.pop("bn.running_var")
        state.pop("bn.num_batches_tracked", None)
        # Rename encoder.down_blocks.i.downsamplers.0 -> down_blocks.i.downsampler
        rename_substate(state, "encoder", "")
        for k in list(state.keys()):
            if ".downsamplers.0." in k:
                state[k.replace(".downsamplers.0.", ".downsampler.")] = state.pop(k)

    def forward(self, x):
        return self.encode_image_to_tokens(x)

    def encode_image_to_tokens(self, img_nhwc_bf16: torch.Tensor):
        """Input: [1, H, W, 3] in [-1, 1] bf16 -> [1, (H/16)*(W/16), 128] normalized patchified latent tokens on device!"""
        x = ttnn.from_torch(img_nhwc_bf16.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self._ctx.device)
        x = self.conv_in.forward(x)
        for blk in self.down_blocks:
            x = blk.forward(x)
        x = self.mid_block.forward(x)
        x = self.conv_norm_out.forward(x)
        x = self.conv_out.forward(x)
        moments = self.quant_conv.forward(x)  # [1, H/8, W/8, 64]
        # Mode = first 32 channels (mean)
        H8, W8 = int(moments.shape[1]), int(moments.shape[2])
        mean = ttnn.slice(moments, [0, 0, 0, 0], [1, H8, W8, 32])
        # Patchify: (1, H8, W8, 32) -> (1, H8/2, 2, W8/2, 2, 32) -> permute(0, 1, 3, 5, 2, 4) -> (1, n_tok, 128)
        # Matching Flux3VaeEncoderStep._patchify_latents: (B, C, H/2, 2, W/2, 2) -> (B, C, 2, 2, H/2, W/2) -> (B, C*4, H/2, W/2) -> tokens (B, H/2*W/2, C*4)
        mean_rm = ttnn.to_layout(mean, ttnn.ROW_MAJOR_LAYOUT)
        p = mean_rm.reshape([1, H8 // 2, 2, W8 // 2, 2, 32])
        p = ttnn.permute(p, [0, 1, 3, 5, 2, 4])
        toks = p.reshape([1, (H8 // 2) * (W8 // 2), 128])
        toks = ttnn.to_layout(toks, ttnn.TILE_LAYOUT)
        std = ttnn.sqrt(self.bn_running_var.data + self.bn_eps)
        normed = ttnn.divide(ttnn.subtract(toks, self.bn_running_mean.data), std)
        return normed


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
