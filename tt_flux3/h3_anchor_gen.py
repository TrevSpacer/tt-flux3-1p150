#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""h3_anchor_gen.py -- ONE FLUX.2 klein 4B still, CPU. The parameterised form of anchor.py (its prompt and seed were literals; the call is the same).

  <flux venv>/bin/python -I h3_anchor_gen.py --prompt-file P --seed N --out STILL.png [--W 1280 --H 704 --steps 4 --cfg 1.0]
  ... [--ref IMG ...] [--ref-area N]         up to 4 reference images (a picture look's [[picture.ref]]), each resized to at most N pixels, passed as the pipeline's `image`
  python3 h3_anchor_gen.py --selftest        no torch needed: parsing and refusals
  <flux venv>/bin/python h3_anchor_gen.py --check-venv      rc 0 iff this venv's Flux2KleinPipeline takes `image` (prints "VENV diffusers=<v> image=yes|no")

Launched by h3_bank.py `anchor` inside its own cgroup (MemoryMax 30 GiB, CPUQuota, OOMScoreAdjust 800); NT (default 16) is the torch thread count, and it is the same
under a quota, so the image is byte-identical to anchor.py's for the same prompt + seed. The prompt file's bytes are the prompt (trailing newline stripped).
"""
import argparse
import hashlib
import inspect
import json
import math
import os
import subprocess
import sys
import tempfile
import time

MODEL = os.environ.get("H3Q_FLUX_MODEL", "./models/flux-2-klein-4b")
REF_AREA_MIN, REF_AREA_MAX, MAX_REFS = 65536, 1024 * 1024, 4      # the bounds h3 enforces at `check`; this file cannot import h3, so they are repeated here
REF_SIDE_MIN, REF_ASPECT_MAX, REF_MAX_PIXELS = 64, 8, 50_000_000   # the klein pipeline refuses a ref with a side < 64 or an aspect > 8 (pipeline_flux2_klein.py:766-767)
STEPS_MAX, CFG_MAX = 50, 10.0
MIN_AVAIL_GIB, MIN_ROOT_GIB = 26, 100     # anchor.py gated 40 GiB; its own RSS is ~15 GiB and h3_bank.py caps it at 30 -> 26 leaves the cap honest


def avail_gib(path="/proc/meminfo"):
    return [int(l.split()[1]) for l in open(path) if l.startswith("MemAvailable")][0] / 2 ** 20


def parse(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--W", type=int, default=1280)
    ap.add_argument("--H", type=int, default=704)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--ref", action="append", default=[])
    ap.add_argument("--ref-area", type=int, default=REF_AREA_MAX)
    a = ap.parse_args(argv)
    if a.W % 32 or a.H % 32:
        raise ValueError(f"W,H must be multiples of 32, got {a.W}x{a.H}")
    if not 1 <= a.steps <= STEPS_MAX or a.seed < 0:
        raise ValueError(f"1 <= steps <= {STEPS_MAX} and seed >= 0")
    if not (math.isfinite(a.cfg) and 0 <= a.cfg <= CFG_MAX):
        raise ValueError(f"cfg must be finite and in 0..{CFG_MAX}, got {a.cfg}")
    if len(a.ref) > MAX_REFS:
        raise ValueError(f"at most {MAX_REFS} --ref images, got {len(a.ref)}")
    if not REF_AREA_MIN <= a.ref_area <= REF_AREA_MAX:
        raise ValueError(f"--ref-area must be in {REF_AREA_MIN}..{REF_AREA_MAX}, got {a.ref_area}")
    for r in a.ref:
        if not os.path.isfile(r):
            raise ValueError(f"reference image {r} not found")
    if not os.path.isfile(a.prompt_file):
        raise ValueError(f"prompt file {a.prompt_file} not found")
    a.prompt = open(a.prompt_file).read().rstrip("\n")
    if not a.prompt.strip():
        raise ValueError("empty prompt")
    if not a.out.endswith(".png"):
        raise ValueError("--out must end in .png")
    return a


def gate(avail, root_free, min_avail=MIN_AVAIL_GIB, min_root=MIN_ROOT_GIB):
    return avail >= min_avail and root_free >= min_root


def ref_size(w, h, area):
    """The size a ref is resized to: unchanged when it already fits `area`, else scaled to it (the arithmetic of diffusers' _resize_to_target_area; never an up-scale)."""
    if w * h <= area:
        return w, h
    s = math.sqrt(area / (w * h))
    return int(w * s), int(h * s)


def _shape_ok(w, h):
    return min(w, h) >= REF_SIDE_MIN and max(w, h) <= REF_ASPECT_MAX * min(w, h)


def ref_ok(w, h, area):
    """True iff the pipeline will take this ref: the raw image and the image after the resize both have sides >= 64 and aspect <= 8, and the raw one is at most 50 MP."""
    return w * h <= REF_MAX_PIXELS and _shape_ok(w, h) and _shape_ok(*ref_size(w, h, area))


def call_kwargs(a, refs=None):
    """The pipeline call. Without refs it is exactly the five keywords anchor.py used, so a render's anchors are unchanged."""
    kw = dict(prompt=a.prompt, height=a.H, width=a.W, guidance_scale=a.cfg, num_inference_steps=a.steps)
    if refs:
        kw["image"] = refs
    return kw


def prepare_refs(paths, area):
    """-> the PIL images (RGB, resized to at most `area` pixels), or ValueError naming the file the pipeline would refuse."""
    from PIL import Image
    out = []
    for r in paths:
        im = Image.open(r).convert("RGB")
        if not ref_ok(*im.size, area):
            raise ValueError(f"reference image {r} is {im.size[0]}x{im.size[1]}: the pipeline needs sides >= {REF_SIDE_MIN} and aspect <= {REF_ASPECT_MAX} after the resize to {area} pixels")
        size = ref_size(*im.size, area)
        out.append(im if size == im.size else im.resize(size, Image.Resampling.LANCZOS))
    return out


def check_venv():
    """rc 0 iff this venv's Flux2KleinPipeline takes an `image` (reference images); the last line is what h3's picture preflight reads."""
    try:
        import diffusers
        has = "image" in inspect.signature(diffusers.Flux2KleinPipeline.__call__).parameters
        ver = diffusers.__version__
    except (ImportError, AttributeError) as e:
        print(f"VENV diffusers=absent image=no ({e})")
        return 1
    print(f"VENV diffusers={ver} image={'yes' if has else 'no'}")
    return 0 if has else 1


def run(a):
    av = avail_gib()
    st = os.statvfs("/")
    fr = st.f_bavail * st.f_frsize / 2 ** 30
    print(f"GATE avail_gib={av:.1f} root_free_gib={fr:.1f}", flush=True)
    if not gate(av, fr):
        print("GATE FAIL", flush=True)
        return 3
    refs = prepare_refs(a.ref, a.ref_area) if a.ref else None            # before the model load: a ref the pipeline would refuse costs nothing
    import torch
    from diffusers import Flux2KleinPipeline
    torch.set_num_threads(int(os.environ.get("NT", "16")))
    t0 = time.time()
    pipe = Flux2KleinPipeline.from_pretrained(MODEL, dtype=torch.bfloat16)
    ls = time.time() - t0
    print(f"LOAD {ls:.1f}s", flush=True)
    t = time.time()
    img = pipe(**call_kwargs(a, refs), generator=torch.Generator("cpu").manual_seed(a.seed)).images[0]
    img.save(a.out)
    r = dict(name=os.path.basename(a.out), seed=a.seed, w=a.W, h=a.H, steps=a.steps, cfg=a.cfg, wall_s=round(time.time() - t, 1), load_s=round(ls, 1),
             ref_area=a.ref_area if a.ref else None, ref_md5s=[hashlib.md5(open(x, "rb").read()).hexdigest() for x in a.ref])
    print("JOB", json.dumps(r), flush=True)
    print("DONE", flush=True)
    return 0


def selftest():
    fails = []

    def chk(label, got, want):
        print(f"  {'PASS' if got == want else 'FAIL'}  {label}" + ("" if got == want else f" (got {got!r} want {want!r})"))
        if got != want:
            fails.append(label)

    def bad(label, argv):
        try:
            parse(argv)
            chk(label, "accepted", "refused")
        except (ValueError, SystemExit):
            chk(label, "refused", "refused")
    d = tempfile.mkdtemp(prefix="h3anc_t_")
    p = os.path.join(d, "p.txt")
    open(p, "w").write("A film still.\n")
    a = parse(["--prompt-file", p, "--seed", "8101", "--out", os.path.join(d, "x.png")])
    chk("defaults = anchor.py's call (1280x704, 4 steps, cfg 1.0)", (a.W, a.H, a.steps, a.cfg, a.seed), (1280, 704, 4, 1.0, 8101))
    chk("prompt = file bytes minus the trailing newline", a.prompt, "A film still.")
    bad("W not a multiple of 32", ["--prompt-file", p, "--seed", "1", "--out", "x.png", "--W", "1281"])
    bad("missing prompt file", ["--prompt-file", d + "/none", "--seed", "1", "--out", "x.png"])
    open(os.path.join(d, "e.txt"), "w").write("\n")
    bad("empty prompt", ["--prompt-file", os.path.join(d, "e.txt"), "--seed", "1", "--out", "x.png"])
    bad("out not .png", ["--prompt-file", p, "--seed", "1", "--out", "x.jpg"])
    bad("seed missing", ["--prompt-file", p, "--out", "x.png"])
    bad("negative seed", ["--prompt-file", p, "--seed", "-3", "--out", "x.png"])
    chk("gate: 30 GiB avail, 200 free -> go", gate(30, 200), True)
    chk("gate: 20 GiB avail -> refuse", gate(20, 200), False)
    chk("gate: 80 GiB avail but root 50 GiB free -> refuse (rule >= 100)", gate(80, 50), False)
    mi = os.path.join(d, "mi")
    open(mi, "w").write("MemTotal: 1 kB\nMemAvailable: 33554432 kB\n")
    chk("avail_gib reads MemAvailable from a mock meminfo", avail_gib(mi), 32.0)
    src = open(__file__).read()
    chk("torch/diffusers are imported only inside run() or check_venv()", [l for l in src.splitlines() if l.startswith(("import torch", "from diffusers", "import diffusers"))], [])
    # reference images (picture looks): defaults, the pipeline call, the resize arithmetic, the accept rule, the bounds
    chk("defaults: no refs, ref_area = 1 MP", (a.ref, a.ref_area), ([], 1048576))
    chk("call_kwargs without refs = exactly today's five keys (the no-change pin)", sorted(call_kwargs(a)), ["guidance_scale", "height", "num_inference_steps", "prompt", "width"])
    chk("call_kwargs with refs adds image", "image" in call_kwargs(a, ["IMG"]) and call_kwargs(a, ["IMG"])["image"], ["IMG"])
    chk("ref_size: 1024x1024 at 1 MP is unchanged", ref_size(1024, 1024, 1048576), (1024, 1024))
    chk("ref_size: 2048x1536 at 1 MP", ref_size(2048, 1536, 1048576), (1182, 886))
    chk("ref_size: 640x480 at 1 MP is not up-scaled", ref_size(640, 480, 1048576), (640, 480))
    chk("ref_size: 4000x500 at 65536", ref_size(4000, 500, 65536), (724, 90))
    chk("ref_ok: a raw 8:1 4000x500 at 65536 resizes to 724x90 (aspect 8.04): refused", ref_ok(4000, 500, 65536), False)
    chk("ref_ok: the same ref at 1 MP resizes to 2896x362 (aspect exactly 8): accepted", ref_ok(4000, 500, 1048576), True)
    chk("ref_ok: a side of 63 is refused", ref_ok(63, 500, 1048576), False)
    chk("ref_ok: 10000x6000 (> 50 MP raw) is refused", ref_ok(10000, 6000, 1048576), False)
    ok = ["--prompt-file", p, "--seed", "1", "--out", "x.png"]
    r1 = os.path.join(d, "r1.png")
    open(r1, "wb").write(b"x")
    chk("--ref and --ref-area parse", (lambda b: (b.ref, b.ref_area))(parse(ok + ["--ref", r1, "--ref-area", "524288"])), ([r1], 524288))
    bad("5 refs", ok + sum([["--ref", r1]] * 5, []))
    bad("a missing ref file", ok + ["--ref", d + "/none.png"])
    bad("ref-area 65535", ok + ["--ref-area", "65535"])
    bad("ref-area 1048577", ok + ["--ref-area", "1048577"])
    bad("steps 0", ok + ["--steps", "0"])
    bad("steps 51", ok + ["--steps", "51"])
    bad("cfg -1", ok + ["--cfg", "-1"])
    bad("cfg nan", ok + ["--cfg", "nan"])
    bad("cfg 10.5", ok + ["--cfg", "10.5"])
    fake = os.path.join(d, "fake")
    os.makedirs(os.path.join(fake, "diffusers"))
    for label, sig, rc, want in (("with an image parameter", "self, image=None, prompt=None", 0, "image=yes"), ("without an image parameter", "self, prompt=None", 1, "image=no")):
        open(os.path.join(fake, "diffusers", "__init__.py"), "w").write(f'__version__ = "0.0-fake"\n\n\nclass Flux2KleinPipeline:\n    def __call__({sig}):\n        pass\n')
        r = subprocess.run([sys.executable, __file__, "--check-venv"], capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=fake))
        chk(f"--check-venv, a pipeline {label}", (r.returncode, want in r.stdout, "diffusers=0.0-fake" in r.stdout), (rc, True, True))
    if fails:
        print(f"h3_anchor_gen.py selftest FAIL {len(fails)}")
        return 1
    print("h3_anchor_gen.py selftest PASS")
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        sys.exit(selftest())
    if sys.argv[1:] == ["--check-venv"]:
        sys.exit(check_venv())
    try:
        sys.exit(run(parse(sys.argv[1:])))
    except ValueError as e:
        print(f"REFUSE {e}", file=sys.stderr)
        sys.exit(2)
