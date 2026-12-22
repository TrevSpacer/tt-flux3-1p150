#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""h3_cardpics_r0.py -- R0 of the FLUX.2 klein 4B card port: the CPU baseline and the oracle tensors R1 is gated against. CPU only; no device is opened.

  <flux venv>/bin/python -I h3_cardpics_r0.py time   --prompt-file P --seed N --out-dir D [--ref IMG --ref-area N] [--repeat 2] [--W 1280 --H 704 --steps 4]
  <flux venv>/bin/python -I h3_cardpics_r0.py oracle --prompt-file P --seed N --out-dir D [--ref IMG ... --ref-area N] [--fp32 transformer,vae,te]     (`oracle` takes up to 4 refs; `time` one)
  <flux venv>/bin/python -I h3_cardpics_r0.py floors [--steps 1,2,3] CASE_DIR ...      float32 transformer on the bf16 oracle's own inputs for those steps -> CASE_DIR/fp32_floor_steps.safetensors
  python3 h3_cardpics_r0.py manifest ROOT      write ROOT/MANIFEST.json (md5 + size of every file under ROOT)
  python3 h3_cardpics_r0.py verify ROOT        re-hash against MANIFEST.json; rc 0 iff every file matches
  python3 h3_cardpics_r0.py --selftest         no torch needed (a torch section runs only where torch imports)

`time` is h3_anchor_gen.py's pipeline call (same prompt, seed, refs, bf16, NT threads) with timers around each stage, one process per config, so its wall compares with h3_bank's wall_s.
`oracle` is the same call with hooks that keep the tensors, then a float32 re-run of the step-0 transformer, the VAE decode and the text encoder on the same inputs.
`pcc64` is the comparator R1 reuses: (PCC, best-fit scale, post-scale residual) in float64 (.lane-lens.md §4).
"""
import argparse
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DRIVER_DIR = os.environ.get("H3Q_DRIVER_DIR", os.path.join(os.path.dirname(HERE), "sweetspot"))   # where h3_anchor_gen.py lives (blackhole-host: ./driver)
TEXT_TOKENS = 512            # the pipeline pads every prompt to this (pipeline_flux2_klein.py max_sequence_length)
PX_PER_TOKEN = 16            # VAE /8 and a 2x2 patch: one image token covers 16x16 pixels
MIN_AVAIL_GIB = 40           # pipeline 15 GiB + captured tensors + one float32 module at a time (the text encoder, 16 GiB)
FP32_PARTS = ("transformer", "vae", "te")
TENSOR_GROUPS_BLOCK_STEPS = "first_last"


def ag():
    """h3_anchor_gen.py, imported from DRIVER_DIR: its parse / prepare_refs / call_kwargs are the production call, so this file does not restate them."""
    if DRIVER_DIR not in sys.path:
        sys.path.insert(0, DRIVER_DIR)
    import h3_anchor_gen
    return h3_anchor_gen


# ---- pure core: arithmetic, comparator, stage table, manifest (no torch) ----------------------------------------------------------------------------------
def ref_tokens(w: int, h: int, area: int) -> int:
    """Image tokens one reference adds: h3_anchor_gen's resize to `area`, then the pipeline floors each side to a multiple of 16 (pipeline_flux2_klein.py, the `multiple_of` lines)."""
    rw, rh = ag().ref_size(w, h, area)
    return (rw // PX_PER_TOKEN) * (rh // PX_PER_TOKEN)


def token_counts(W: int, H: int, refs: list) -> dict:
    """refs = [(w, h, ref_area)]. double_img = the image stream of the 5 double blocks; single = text + image + refs, the stream of the 20 single blocks."""
    img = (W // PX_PER_TOKEN) * (H // PX_PER_TOKEN)
    ref = sum(ref_tokens(*r) for r in refs)
    return dict(img=img, ref=ref, txt=TEXT_TOKENS, double_img=img + ref, single=img + ref + TEXT_TOKENS)


def pcc64(a, b) -> dict:
    """float64 comparator, `a` the oracle and `b` the candidate. pcc = Pearson; scale = least-squares s in a ~ s*b (through the origin); resid = |a - s*b| / |a| after that fit;
    rrmse = RMSE / std(a), the definition of tt_dit's assert_quality (models/tt_dit/utils/check.py), so upstream's bars compare directly."""
    import numpy as np
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    ac, bc = a - a.mean(), b - b.mean()
    den = math.sqrt(float(ac @ ac) * float(bc @ bc))
    bb, aa = float(b @ b), float(a @ a)
    s = float(a @ b) / bb if bb > 0 else math.nan
    return dict(pcc=float(ac @ bc) / den if den > 0 else math.nan, scale=s, resid=float(np.linalg.norm(a - s * b)) / math.sqrt(aa) if aa > 0 else math.nan,
                rrmse=math.sqrt(float(np.mean((a - b) ** 2))) / float(a.std()) if a.std() > 0 else math.nan)


def gate_ok(res: dict, pcc_min: float, rrmse_max: float) -> bool:
    return res["pcc"] >= pcc_min and res["rrmse"] <= rrmse_max          # a NaN fails both comparisons


class Events:
    """Stage timer: `wrap` replaces obj.name with a version that logs (stage, seconds) into `rows`."""

    def __init__(self, clock=time.perf_counter):
        self.clock = clock
        self.rows = []

    def wrap(self, obj, name: str, stage: str) -> None:
        fn = getattr(obj, name)

        def timed(*a, **k):
            t = self.clock()
            try:
                return fn(*a, **k)
            finally:
                self.rows.append((stage, self.clock() - t))
        setattr(obj, name, timed)


SCALAR_STAGES = ("text", "prep_latents", "ref_encode", "sched", "vae_decode", "postprocess")      # vae_encode runs inside ref_encode and is reported beside the table, not in it


def stage_table(rows: list, wall_s: float) -> dict:
    """-> seconds per stage; the transformer calls stay one per step, and other_s is whatever the timers did not cover, so the parts add to the wall."""
    t = {f"{s}_s": round(sum(v for k, v in rows if k == s), 3) for s in SCALAR_STAGES}
    t["transformer_s"] = [round(v, 3) for k, v in rows if k == "transformer"]
    t["vae_encode_s"] = round(sum(v for k, v in rows if k == "vae_encode"), 3)
    t["other_s"] = round(wall_s - sum(v for k, v in t.items() if k != "vae_encode_s" and not isinstance(v, list)) - sum(t["transformer_s"]), 3)
    return t


def md5_file(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(root: str) -> dict:
    files = {}
    for dp, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(dp, f)
            rel = os.path.relpath(p, root)
            if rel != "MANIFEST.json":
                files[rel] = dict(md5=md5_file(p), bytes=os.path.getsize(p))
    m = dict(created=time.strftime("%FT%T%z"), total_bytes=sum(v["bytes"] for v in files.values()), files=dict(sorted(files.items())))
    json.dump(m, open(os.path.join(root, "MANIFEST.json"), "w"), indent=1)
    return m


def verify_manifest(root: str) -> list:
    """-> the relative paths that are missing or whose md5 differs from MANIFEST.json."""
    m = json.load(open(os.path.join(root, "MANIFEST.json")))
    return [rel for rel, v in m["files"].items() if not os.path.isfile(os.path.join(root, rel)) or md5_file(os.path.join(root, rel)) != v["md5"]]


def loadavg() -> list:
    return [float(x) for x in open("/proc/loadavg").read().split()[:3]]


def parse(argv: list):
    if not argv or argv[0] not in ("time", "oracle", "manifest", "verify", "floors"):
        raise ValueError("first argument must be one of: time oracle manifest verify floors")
    cmd, rest = argv[0], argv[1:]
    if cmd == "floors":
        fl = argparse.ArgumentParser(add_help=False)
        fl.add_argument("--steps", default="1,2,3")
        f, dirs = fl.parse_known_args(rest)
        steps = tuple(int(x) for x in f.steps.split(",") if x.strip() != "")
        if not steps or any(n < 0 for n in steps) or not dirs or any(not os.path.isfile(os.path.join(d, "io.safetensors")) for d in dirs):
            raise ValueError("floors takes --steps (non-negative integers) and one or more oracle case directories that hold io.safetensors")
        return argparse.Namespace(cmd=cmd, steps=steps, dirs=dirs)
    if cmd in ("manifest", "verify"):
        if len(rest) != 1 or not os.path.isdir(rest[0]):
            raise ValueError(f"{cmd} takes one existing directory")
        return argparse.Namespace(cmd=cmd, root=rest[0])
    mine = argparse.ArgumentParser(add_help=False)
    mine.add_argument("--out-dir", required=True)
    mine.add_argument("--repeat", type=int, default=1)
    mine.add_argument("--fp32", default=",".join(FP32_PARTS))
    m, rest = mine.parse_known_args(rest)
    parts = tuple(p for p in m.fp32.split(",") if p)
    if m.repeat < 1 or any(p not in FP32_PARTS for p in parts):
        raise ValueError(f"--repeat >= 1 and --fp32 a comma list of {FP32_PARTS}")
    g = ag().parse(rest + ["--out", os.path.join(m.out_dir, "x.png")])          # the production refusals (steps, geometry, refs, prompt) stay in one place
    if len(g.ref) > 1 and cmd == "time":
        raise ValueError("`time` takes at most one --ref (`oracle` takes the production four)")
    g.cmd, g.out_dir, g.repeat, g.fp32 = cmd, m.out_dir, m.repeat, parts
    return g


# ---- torch side: timers and tensor capture hooked onto the real pipeline -----------------------------------------------------------------------------------
STEMS = ("x_embedder", "context_embedder", "time_guidance_embed", "double_stream_modulation_img", "double_stream_modulation_txt", "single_stream_modulation", "norm_out", "proj_out")


def time_module(ev: Events, mod, stage: str) -> None:
    starts = []
    mod.register_forward_pre_hook(lambda m, a, k: starts.append(ev.clock()), with_kwargs=True)
    mod.register_forward_hook(lambda m, a, k, out: ev.rows.append((stage, ev.clock() - starts.pop())), with_kwargs=True)


def attach_timers(pipe, ev: Events) -> None:
    ev.wrap(pipe, "encode_prompt", "text")
    ev.wrap(pipe, "prepare_latents", "prep_latents")
    ev.wrap(pipe, "prepare_image_latents", "ref_encode")
    ev.wrap(pipe.vae, "encode", "vae_encode")
    ev.wrap(pipe.vae, "decode", "vae_decode")
    ev.wrap(pipe.scheduler, "step", "sched")
    ev.wrap(pipe.image_processor, "postprocess", "postprocess")
    time_module(ev, pipe.transformer, "transformer")


class Capture:
    """Clones of the tensors a run passes through, keyed 'group/name' (a group is one safetensors file). Blocks are kept at `block_steps`, stems at `stem_steps`,
    every step's transformer input and output always. `tag` prefixes the group (the float32 run uses 'fp32_'); `inputs` says whether the transformer inputs are kept."""

    def __init__(self, block_steps, stem_steps=(0,), tag: str = "", inputs: bool = True):
        self.block_steps, self.stem_steps, self.tag, self.inputs = set(block_steps), set(stem_steps), tag, inputs
        self.step, self.pos_calls, self.store = -1, 0, {}

    def put(self, key: str, t) -> None:
        self.store[self.tag + key] = t.detach().clone().contiguous()

    def put_out(self, prefix: str, out, names=None) -> None:
        """A tensor is stored under `prefix`; a tuple under prefix/<names[i]>, or prefix/<i> when no names are given."""
        outs = out if isinstance(out, tuple) else (out,)
        for i, t in enumerate(outs):
            self.put(f"{prefix}/{names[i] if names else i}" if len(outs) > 1 else prefix, t)


def attach_transformer(cap: Capture, tr) -> None:
    def pre(m, a, k):
        cap.step += 1
        cap.pos_calls = 0
        if cap.inputs:
            for n in ("hidden_states", "timestep"):
                cap.put(f"io/s{cap.step}/{n}", k[n])
            if cap.step == 0:
                for n in ("encoder_hidden_states", "img_ids", "txt_ids"):
                    cap.put(f"io/{n}", k[n])
    tr.register_forward_pre_hook(pre, with_kwargs=True)
    tr.register_forward_hook(lambda m, a, k, out: cap.put(f"io/s{cap.step}/noise_pred", out[0] if isinstance(out, tuple) else out), with_kwargs=True)
    def keeper(group: str, name: str, steps: set, names=None):
        def hook(m, a, out):                    # returns None: a forward hook that returns anything else would replace the module's output
            if cap.step in steps:
                cap.put_out(f"{group}_s{cap.step}/{name}", out, names)
        return hook
    for i, b in enumerate(tr.transformer_blocks):          # a double block returns (text, image); a single block returns the text+image stream, text first
        b.register_forward_hook(keeper("blocks", f"double{i}", cap.block_steps, ("txt", "img")))
    for i, b in enumerate(tr.single_transformer_blocks):
        b.register_forward_hook(keeper("blocks", f"single{i}", cap.block_steps))
    for name in STEMS:
        getattr(tr, name).register_forward_hook(keeper("stems", name, cap.stem_steps))

    def pos(m, a, out):
        if cap.step in cap.stem_steps:
            cap.put_out(f"stems_s{cap.step}/pos_embed_{'img' if cap.pos_calls == 0 else 'txt'}", out)
        cap.pos_calls += 1
    tr.pos_embed.register_forward_hook(pos)


def tap(cap: Capture, obj, name: str, ins=(), outs=()) -> None:
    """Replace obj.name with a version that keeps its first positional args under `ins` and the items of its (tuple) result under `outs`."""
    fn = getattr(obj, name)

    def tapped(*a, **k):
        for key, t in zip(ins, a):
            cap.put(key, t)
        r = fn(*a, **k)
        for key, t in zip(outs, r):
            cap.put(key, t)
        return r
    setattr(obj, name, tapped)


def attach_pipe(cap: Capture, pipe) -> None:
    attach_transformer(cap, pipe.transformer)
    tap(cap, pipe, "prepare_latents", outs=("io/init_latents", "io/latent_ids"))
    tap(cap, pipe, "prepare_image_latents", outs=("io/ref_latents", "io/ref_ids"))
    tap(cap, pipe.vae, "encode", ins=("io/ref_pixels",))
    tap(cap, pipe.vae, "decode", ins=("io/decode_in",), outs=("io/decode_out",))
    step = pipe.scheduler.step
    pipe.scheduler.step = lambda *a, **k: (lambda r: (cap.put(f"io/s{cap.step}/latents_after", r[0]), r)[1])(step(*a, **k))

    def te_inputs(m, a, k):
        cap.put("io/input_ids", k["input_ids"])
        cap.put("io/attention_mask", k["attention_mask"])
    pipe.text_encoder.register_forward_pre_hook(te_inputs, with_kwargs=True)


def save_groups(store: dict, out_dir: str) -> list:
    """One safetensors file per group (the key text before the first '/'). -> the file names written."""
    from safetensors.torch import save_file
    groups = {}
    for key, t in store.items():
        g, rest = key.split("/", 1)
        groups.setdefault(g, {})[rest] = t
    os.makedirs(out_dir, exist_ok=True)
    for g, d in groups.items():
        save_file(d, os.path.join(out_dir, f"{g}.safetensors"))
    return sorted(f"{g}.safetensors" for g in groups)


def floor_rows(bf16: dict, fp32: dict, alias: dict) -> list:
    """The bf16 run against the float32 run of the same inputs, key by key: the noise floor any device port sits on top of."""
    rows = []
    for k, t32 in fp32.items():
        base = k[len("fp32_"):]
        t16 = bf16.get(alias.get(base, base))
        if t16 is not None and t16.shape == t32.shape:
            rows.append(dict(key=base, **{n: round(v, 8) for n, v in pcc64(t32.float().numpy(), t16.float().numpy()).items()}))
    return rows


def cmd_time(a) -> int:
    g = ag()
    t_proc = time.perf_counter()
    import torch
    from diffusers import Flux2KleinPipeline
    torch.set_num_threads(int(os.environ.get("NT", "16")))
    import_s = time.perf_counter() - t_proc
    refs = g.prepare_refs(a.ref, a.ref_area) if a.ref else None
    t = time.perf_counter()
    pipe = Flux2KleinPipeline.from_pretrained(g.MODEL, dtype=torch.bfloat16)
    load_s = time.perf_counter() - t
    ev = Events()
    attach_timers(pipe, ev)
    os.makedirs(a.out_dir, exist_ok=True)
    cfg, runs = f"ref{len(a.ref)}", []
    for i in range(a.repeat):
        ev.rows.clear()
        la = loadavg()
        t = time.perf_counter()
        img = pipe(**g.call_kwargs(a, refs), generator=torch.Generator("cpu").manual_seed(a.seed)).images[0]
        call_s = time.perf_counter() - t
        png = os.path.join(a.out_dir, f"{cfg}_run{i}.png")
        t = time.perf_counter()
        img.save(png)
        runs.append(dict(run=i, call_s=round(call_s, 3), save_s=round(time.perf_counter() - t, 3), **stage_table(ev.rows, call_s), loadavg_start=la, loadavg_end=loadavg(), png=os.path.basename(png), png_md5=md5_file(png)))
        print("RUN", json.dumps(runs[-1]), flush=True)
    rec = dict(config=cfg, W=a.W, H=a.H, steps=a.steps, seed=a.seed, cfg=a.cfg, nt=torch.get_num_threads(), ref=a.ref, ref_area=a.ref_area if a.ref else None, prompt_file=a.prompt_file,
               torch=torch.__version__, import_s=round(import_s, 2), load_s=round(load_s, 2), runs=runs, proc_s=round(time.perf_counter() - t_proc, 2), end=time.strftime("%FT%T%z"))
    json.dump(rec, open(os.path.join(a.out_dir, f"time_{cfg}.json"), "w"), indent=1)
    print("TIME", json.dumps(dict(config=cfg, import_s=rec["import_s"], load_s=rec["load_s"], call_s=[r["call_s"] for r in runs], proc_s=rec["proc_s"])), flush=True)
    return 0


def run_fp32(a, tok, store: dict) -> Capture:
    """Float32 re-run of the parts named in a.fp32 on the inputs the bf16 run saw. -> the Capture holding 'fp32_*' groups."""
    import torch
    from diffusers import AutoencoderKLFlux2, Flux2KleinPipeline, Flux2Transformer2DModel
    from transformers import Qwen3ForCausalLM
    g = ag()
    f32 = Capture(block_steps=(0,), tag="fp32_", inputs=False)
    with torch.no_grad():
        if "transformer" in a.fp32:
            tr = Flux2Transformer2DModel.from_pretrained(os.path.join(g.MODEL, "transformer"), dtype=torch.float32).eval()
            attach_transformer(f32, tr)
            t = time.perf_counter()
            tr(hidden_states=store["io/s0/hidden_states"].float(), encoder_hidden_states=store["io/encoder_hidden_states"].float(), timestep=store["io/s0/timestep"].float(),
               img_ids=store["io/img_ids"], txt_ids=store["io/txt_ids"], guidance=None, return_dict=False)
            print(f"FP32 transformer step 0: {time.perf_counter() - t:.1f}s", flush=True)
            del tr
            gc.collect()
        if "vae" in a.fp32:
            vae = AutoencoderKLFlux2.from_pretrained(os.path.join(g.MODEL, "vae"), dtype=torch.float32).eval()
            t = time.perf_counter()
            f32.put("io/decode_out", vae.decode(store["io/decode_in"].float(), return_dict=False)[0])
            print(f"FP32 vae decode: {time.perf_counter() - t:.1f}s", flush=True)
            del vae
            gc.collect()
        if "te" in a.fp32:
            te = Qwen3ForCausalLM.from_pretrained(os.path.join(g.MODEL, "text_encoder"), dtype=torch.float32).eval()
            t = time.perf_counter()
            f32.put("io/prompt_embeds", Flux2KleinPipeline._get_qwen3_prompt_embeds(text_encoder=te, tokenizer=tok, prompt=a.prompt, dtype=torch.float32, device=torch.device("cpu")))
            print(f"FP32 text encoder: {time.perf_counter() - t:.1f}s", flush=True)
            del te
            gc.collect()
    return f32


def cmd_floors(a) -> int:
    """The floor of the steps run_fp32 does not cover: the float32 transformer fed the bf16 oracle's own input of each step (teacher forced, as run_fp32 does for step 0), its noise
    prediction kept as s<n>/noise_pred. The card's rrmse vs the bf16 oracle at step n is read against rrmse(bf16 oracle, this) at the same step."""
    import torch
    from diffusers import Flux2Transformer2DModel
    from safetensors import safe_open
    from safetensors.torch import save_file
    g = ag()
    torch.set_num_threads(int(os.environ.get("NT", "16")))
    tr = Flux2Transformer2DModel.from_pretrained(os.path.join(g.MODEL, "transformer"), dtype=torch.float32).eval()
    for d in a.dirs:
        out = {}
        with safe_open(os.path.join(d, "io.safetensors"), framework="pt") as f, torch.no_grad():
            enc, img_ids, txt_ids = (f.get_tensor(k) for k in ("encoder_hidden_states", "img_ids", "txt_ids"))
            for n in a.steps:
                t = time.perf_counter()
                pred = tr(hidden_states=f.get_tensor(f"s{n}/hidden_states").float(), encoder_hidden_states=enc.float(), timestep=f.get_tensor(f"s{n}/timestep").float(),
                          img_ids=img_ids, txt_ids=txt_ids, guidance=None, return_dict=False)[0]
                out[f"s{n}/noise_pred"] = pred.detach().clone().contiguous()
                print(f"FLOORS {d} fp32 transformer step {n}: {time.perf_counter() - t:.1f}s", flush=True)
        save_file(out, os.path.join(d, "fp32_floor_steps.safetensors"))
        gc.collect()
    return 0


def cmd_oracle(a) -> int:
    g = ag()
    av = g.avail_gib()
    print(f"GATE avail_gib={av:.1f} need>={MIN_AVAIL_GIB}", flush=True)
    if av < MIN_AVAIL_GIB:
        print("GATE FAIL", flush=True)
        return 3
    t_proc, start = time.perf_counter(), time.strftime("%FT%T%z")
    import torch
    import diffusers
    import transformers
    from diffusers import Flux2KleinPipeline
    from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu
    torch.set_num_threads(int(os.environ.get("NT", "16")))
    refs = g.prepare_refs(a.ref, a.ref_area) if a.ref else None
    pipe = Flux2KleinPipeline.from_pretrained(g.MODEL, dtype=torch.bfloat16)
    cap = Capture(block_steps={0, a.steps - 1})
    attach_pipe(cap, pipe)
    cfg = f"ref{len(a.ref)}"
    out = os.path.join(a.out_dir, cfg)
    os.makedirs(out, exist_ok=True)
    t = time.perf_counter()
    img = pipe(**g.call_kwargs(a, refs), generator=torch.Generator("cpu").manual_seed(a.seed)).images[0]
    call_s = time.perf_counter() - t
    png = os.path.join(out, f"{cfg}.png")
    img.save(png)
    st = cap.store
    packed = torch.randn((1, 128, a.H // PX_PER_TOKEN, a.W // PX_PER_TOKEN), generator=torch.Generator("cpu").manual_seed(a.seed), dtype=torch.bfloat16).reshape(1, 128, -1).permute(0, 2, 1)
    want = token_counts(a.W, a.H, [(*r.size, a.ref_area) for r in refs] if refs else [])
    got = dict(img=st["io/init_latents"].shape[1], ref=st["io/ref_latents"].shape[1] if "io/ref_latents" in st else 0, txt=st["io/encoder_hidden_states"].shape[1],
               double_img=st["blocks_s0/double0/img"].shape[1], single=st["blocks_s0/single0"].shape[1])
    meta = dict(config=cfg, argv=sys.argv[1:], start=start, call_s=round(call_s, 2), W=a.W, H=a.H, steps=a.steps, seed=a.seed, cfg=a.cfg, nt=torch.get_num_threads(), ref=a.ref,
                ref_area=a.ref_area if a.ref else None, ref_size=list(refs[0].size) if refs else None, ref_sizes=[list(r.size) for r in refs] if refs else [], prompt_file=a.prompt_file, png_md5=md5_file(png),
                torch=torch.__version__, diffusers=diffusers.__version__, transformers=transformers.__version__, model=g.MODEL, loadavg=loadavg(),
                tokens_arithmetic=want, tokens_measured=got, tokens_agree=want == got,
                noise_regen_equals_captured=bool(torch.equal(packed, st["io/init_latents"])),
                timesteps=pipe.scheduler.timesteps.tolist(), sigmas=pipe.scheduler.sigmas.tolist(),
                mu=compute_empirical_mu(image_seq_len=got["img"], num_steps=a.steps), image_seq_len=got["img"],
                timestep_fed_to_transformer=[st[f"io/s{i}/timestep"].float().tolist() for i in range(a.steps)])
    files = save_groups(st, out)
    print("ORACLE bf16", json.dumps(dict(config=cfg, call_s=meta["call_s"], tokens=got, tokens_agree=meta["tokens_agree"], noise_regen=meta["noise_regen_equals_captured"], files=files)), flush=True)
    tok, bf = pipe.tokenizer, dict(st)
    del pipe, cap, st
    gc.collect()
    if a.fp32:
        f32 = run_fp32(a, tok, bf)
        meta["fp32_files"] = save_groups(f32.store, out)
        floor = floor_rows(bf, f32.store, {"io/prompt_embeds": "io/encoder_hidden_states"})
        json.dump(floor, open(os.path.join(out, "floor_bf16_vs_fp32.json"), "w"), indent=1)
        print("FLOOR", json.dumps(dict(n=len(floor), min_pcc=min(r["pcc"] for r in floor) if floor else None, worst=min(floor, key=lambda r: r["pcc"])["key"] if floor else None)), flush=True)
    meta.update(end=time.strftime("%FT%T%z"), proc_s=round(time.perf_counter() - t_proc, 1))
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    return 0


def main(argv: list) -> int:
    try:
        a = parse(argv)
    except ValueError as e:
        print(f"REFUSE {e}", file=sys.stderr)
        return 2
    if a.cmd == "manifest":
        m = write_manifest(a.root)
        print(f"MANIFEST {len(m['files'])} files {m['total_bytes'] / 2 ** 30:.2f} GiB")
        return 0
    if a.cmd == "verify":
        bad = verify_manifest(a.root)
        print(f"VERIFY {'OK' if not bad else 'BAD ' + ' '.join(bad)}")
        return 1 if bad else 0
    return {"time": cmd_time, "oracle": cmd_oracle, "floors": cmd_floors}[a.cmd](a)


def _selftest_torch(chk) -> list:
    """The hooks on a fake transformer with the real module names: steps asked for are kept, others are not, clones do not alias, the timer logs one row per call."""
    import torch
    from torch import nn
    fails = []

    class Blk(nn.Module):
        def forward(self, hidden_states, encoder_hidden_states):
            return encoder_hidden_states + 1, hidden_states + 1

    class Single(nn.Module):
        def forward(self, hidden_states):
            return hidden_states * 2

    class Pos(nn.Module):
        def forward(self, ids):
            return ids.float(), ids.float() + 1

    class Tr(nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer_blocks = nn.ModuleList([Blk(), Blk()])
            self.single_transformer_blocks = nn.ModuleList([Single()])
            for n in STEMS:
                setattr(self, n, nn.Identity())
            self.pos_embed = Pos()

        def forward(self, hidden_states, encoder_hidden_states, timestep, img_ids, txt_ids, return_dict=False):
            self.time_guidance_embed(timestep)
            self.double_stream_modulation_img(timestep)
            self.double_stream_modulation_txt(timestep)
            self.single_stream_modulation(timestep)
            h, e = self.x_embedder(hidden_states), self.context_embedder(encoder_hidden_states)
            self.pos_embed(img_ids)
            self.pos_embed(txt_ids)
            for b in self.transformer_blocks:
                e, h = b(hidden_states=h, encoder_hidden_states=e)
            h = self.single_transformer_blocks[0](hidden_states=torch.cat([e, h], dim=1))
            return (self.proj_out(self.norm_out(h)),)

    tr, cap, ev = Tr(), Capture(block_steps={0, 2}), Events()
    attach_transformer(cap, tr)
    time_module(ev, tr, "transformer")
    x = torch.zeros(1, 4, 3)
    for _ in range(3):
        tr(hidden_states=x, encoder_hidden_states=torch.zeros(1, 2, 3), timestep=torch.ones(1), img_ids=torch.zeros(4, 4, dtype=torch.long), txt_ids=torch.zeros(2, 4, dtype=torch.long))
    x += 5
    groups = sorted({k.split("/")[0] for k in cap.store})
    chk("capture: groups are io, blocks at steps 0 and 2 only, stems at step 0 only", groups, ["blocks_s0", "blocks_s2", "io", "stems_s0"])
    chk("capture: double block 1 image output at step 0 = input + 2 blocks", cap.store["blocks_s0/double1/img"].tolist(), torch.full((1, 4, 3), 2.0).tolist())
    chk("capture: single block keeps the whole text+image stream", tuple(cap.store["blocks_s2/single0"].shape), (1, 6, 3))
    chk("capture: pos_embed img then txt, cos and sin", sorted(k for k in cap.store if "pos_embed" in k), ["stems_s0/pos_embed_img/0", "stems_s0/pos_embed_img/1", "stems_s0/pos_embed_txt/0", "stems_s0/pos_embed_txt/1"])
    chk("capture: every step keeps its noise_pred and hidden_states", sorted(k for k in cap.store if k.startswith("io/s") and k.endswith(("noise_pred", "hidden_states"))), [f"io/s{i}/{n}" for i in range(3) for n in ("hidden_states", "noise_pred")])
    chk("capture: a stored input is a clone (editing x afterwards does not change it)", cap.store["io/s0/hidden_states"].sum().item(), 0.0)
    chk("timer: one transformer row per call", [s for s, _ in ev.rows], ["transformer"] * 3)
    d = tempfile.mkdtemp(prefix="h3cp_tt_")
    try:
        from safetensors.torch import load_file
    except ImportError:
        print("  SKIP  safetensors round trip (not installed)")
        return fails
    names = save_groups(cap.store, d)
    back = load_file(os.path.join(d, "blocks_s0.safetensors"))
    chk("save_groups: one file per group and the tensors read back equal", (names, torch.equal(back["double1/img"], cap.store["blocks_s0/double1/img"])), (["blocks_s0.safetensors", "blocks_s2.safetensors", "io.safetensors", "stems_s0.safetensors"], True))
    return fails


def selftest():
    import numpy as np
    fails = []

    def chk(label, got, want):
        print(f"  {'PASS' if got == want else 'FAIL'}  {label}" + ("" if got == want else f" (got {got!r} want {want!r})"))
        if got != want:
            fails.append(label)

    d = tempfile.mkdtemp(prefix="h3cp_t_")
    # token arithmetic: pinned against the brief's 3520 / 4032 / 6336 and the run-89 reference's own size
    chk("ref_tokens 768x768 at 589824 = 2304", ref_tokens(768, 768, 589824), 2304)
    chk("ref_tokens 1280x704 at 589824 = 2240 (resize to 1035x569, floor to 1024x560)", ref_tokens(1280, 704, 589824), 2240)
    chk("token_counts 1280x704, no ref", token_counts(1280, 704, []), dict(img=3520, ref=0, txt=512, double_img=3520, single=4032))
    chk("token_counts 1280x704, one 768x768 ref", token_counts(1280, 704, [(768, 768, 589824)]), dict(img=3520, ref=2304, txt=512, double_img=5824, single=6336))
    # the comparator: identity is exactly 1, a scaled copy reads scale, an unrelated tensor is red
    rng = np.random.default_rng(0)
    x = rng.standard_normal(4096)
    r = pcc64(x, x)
    chk("pcc64 identity control is exactly (1.0, 1.0, 0.0)", (r["pcc"], r["scale"], r["resid"]), (1.0, 1.0, 0.0))
    r = pcc64(x, 0.5 * x)
    chk("pcc64 of a half-scale copy: pcc 1, scale 2 (a = scale * b), residual 0", (round(r["pcc"], 12), round(r["scale"], 12), round(r["resid"], 12)), (1.0, 2.0, 0.0))
    r = pcc64(x, x + 0.05 * rng.standard_normal(4096))
    chk("pcc64 of x vs x+noise: 0.99 < pcc < 1", 0.99 < r["pcc"] < 1.0, True)
    bad = pcc64(x, rng.standard_normal(4096))
    chk("pcc64 of two unrelated tensors is red (pcc < 0.1)", bad["pcc"] < 0.1, True)
    chk("gate_ok accepts the near copy and refuses the unrelated pair", (gate_ok(r, 0.996, 0.09), gate_ok(bad, 0.996, 0.09)), (True, False))
    chk("pcc64 refuses a shape mismatch", _raises(lambda: pcc64(x, x[:10]), ValueError), True)
    # stage table: the parts and 'other' add to the wall
    rows = [("text", 3.0), ("ref_encode", 4.0), ("transformer", 10.0), ("transformer", 11.0), ("sched", 0.1), ("vae_decode", 5.0), ("postprocess", 0.4)]
    t = stage_table(rows, 40.0)
    chk("stage_table sums parts and other to the wall", round(t["text_s"] + t["ref_encode_s"] + sum(t["transformer_s"]) + t["sched_s"] + t["vae_decode_s"] + t["postprocess_s"] + t["other_s"], 6), 40.0)
    chk("stage_table keeps per-step transformer times in call order", t["transformer_s"], [10.0, 11.0])
    # the stage timer wraps a plain method and records its time through a fake clock
    ticks = iter([0.0, 2.5])
    ev = Events(clock=lambda: next(ticks))

    class Obj:
        def f(self, a):
            return a + 1
    o = Obj()
    ev.wrap(o, "f", "text")
    chk("Events.wrap returns the wrapped result and logs (stage, seconds)", (o.f(1), ev.rows), (2, [("text", 2.5)]))
    # manifest: a flipped byte is red
    root = os.path.join(d, "root")
    os.makedirs(os.path.join(root, "a"))
    open(os.path.join(root, "a", "x.bin"), "wb").write(b"hello")
    open(os.path.join(root, "y.json"), "w").write("{}")
    m = write_manifest(root)
    chk("manifest lists both files with md5 + size", (sorted(m["files"]), m["files"]["a/x.bin"]), (["a/x.bin", "y.json"], dict(md5=hashlib.md5(b"hello").hexdigest(), bytes=5)))
    chk("verify passes on the untouched tree", verify_manifest(root), [])
    open(os.path.join(root, "a", "x.bin"), "wb").write(b"hellp")
    chk("verify is red on a flipped byte", verify_manifest(root), ["a/x.bin"])
    os.remove(os.path.join(root, "y.json"))
    chk("verify is red on a missing file", sorted(verify_manifest(root)), ["a/x.bin", "y.json"])
    # parsing: the production refusals still hold through ag.parse, and the new flags are checked
    p = os.path.join(d, "p.txt")
    open(p, "w").write("A film still.\n")
    ok = ["time", "--prompt-file", p, "--seed", "2601", "--out-dir", os.path.join(d, "o")]
    a = parse(ok)
    chk("defaults = production call (1280x704, 4 steps, cfg 1.0, no ref), repeat 1", (a.cmd, a.W, a.H, a.steps, a.cfg, a.ref, a.repeat), ("time", 1280, 704, 4, 1.0, [], 1))
    chk("oracle defaults fp32 to all three parts", parse(["oracle"] + ok[1:]).fp32, FP32_PARTS)
    chk("--fp32 narrows the float32 parts", parse(["oracle"] + ok[1:] + ["--fp32", "vae"]).fp32, ("vae",))
    for label, extra in (("steps 0", ["--steps", "0"]), ("W not a multiple of 32", ["--W", "1281"]), ("repeat 0", ["--repeat", "0"]), ("fp32 part unknown", ["--fp32", "gpu"]),
                         ("two refs", ["--ref", p, "--ref", p]), ("missing ref file", ["--ref", d + "/none.png"])):
        chk(f"refused: {label}", _raises(lambda e=extra: parse(ok + e), (ValueError, SystemExit)), True)
    chk("refused: no subcommand", _raises(lambda: parse(["--prompt-file", p]), (ValueError, SystemExit)), True)
    # R-CARDPICS-PROBE-3: `oracle` takes up to four refs (the production path), `time` still one; `floors` parses its steps and directories
    chk("oracle takes 2 and 4 refs", [len(parse(["oracle"] + ok[1:] + sum([["--ref", p]] * n, [])).ref) for n in (2, 4)], [2, 4])
    chk("oracle refuses 5 refs", _raises(lambda: parse(["oracle"] + ok[1:] + sum([["--ref", p]] * 5, [])), (ValueError, SystemExit)), True)
    chk("time still refuses 2 refs", _raises(lambda: parse(ok + ["--ref", p, "--ref", p]), (ValueError, SystemExit)), True)
    open(os.path.join(d, "io.safetensors"), "wb").write(b"x")
    chk("floors defaults to steps 1,2,3", parse(["floors", d]).steps, (1, 2, 3))
    chk("floors --steps 0,3 over two dirs", (lambda b: (b.steps, len(b.dirs)))(parse(["floors", "--steps", "0,3", d, d])), ((0, 3), 2))
    chk("floors refuses a dir without io.safetensors, no dir, and no steps", [_raises(lambda e=e: parse(["floors"] + e), (ValueError, SystemExit)) for e in ([os.path.join(d, "o")], [], ["--steps", "", d])], [True, True, True])
    chk("token_counts, two refs of unequal aspect (3008x2000 + 3840x1886 at 589824): 2262 + 2244, 8026 image-stream tokens, not a multiple of 32",
        (lambda t: (t["ref"], t["double_img"], t["double_img"] % 32 != 0))(token_counts(1280, 704, [(3008, 2000, 589824), (3840, 1886, 589824)])), (4506, 8026, True))
    src = open(__file__).read()
    chk("torch/diffusers/safetensors are imported only inside functions", [l for l in src.splitlines() if l.startswith(("import torch", "from diffusers", "import diffusers", "from safetensors", "import numpy"))], [])
    # the torch section: hooks capture the steps asked for and nothing else
    try:
        import torch
    except ImportError:
        print("  SKIP  torch section (no torch in this interpreter; run it in the flux venv)")
        torch = None
    if torch is not None:
        fails += _selftest_torch(chk)
    if fails:
        print(f"h3_cardpics_r0.py selftest FAIL {len(fails)}")
        return 1
    print("h3_cardpics_r0.py selftest PASS")
    return 0


def _raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    return False


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        sys.exit(selftest())
    sys.exit(main(sys.argv[1:]))
