#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""cardpics_serve.py -- R4 of the FLUX.2 klein 4B card port: ONE batch-resident process that owns blackhole-host card 0 for the length of a batch of pictures.

  python3 cardpics_serve.py --selftest                       card-free, torch-free, ssh-free: the lifecycle, the claim, admission, the job schema
  python3 cardpics_serve.py check BATCH.jsonl                parse a batch file, print one line per job (shape, tokens), exit 2 on the first bad line
  <ttm venv: PYTHONPATH=$TT_METAL_HOME> python3 cardpics_serve.py serve BATCH.jsonl --report R.json    (normally launched by r2_run.sh)

Lifecycle (run_server): admit -> claim -> open -> {prep job k+1 on the CPU while the card runs job k} -> close mesh -> release claim.
  * ADMISSION runs before any claim and has no override: TT_MODE=cards-free in ~/.config/tt-node.conf, `systemctl --user is-active ltx25-card` = inactive, idle board power 17-29 W.
  * THE CLAIM IS TAKEN FROM THIS PROCESS' OWN PID (TT_CLAIM_PID). tt_claim.sh records `${TT_CLAIM_PID:-$PPID}` and calls the claim [STALE] once that pid is gone; r1_run.sh claimed from a
    `$( )` subshell whose pid died at once, so R1's claim read [STALE] while the card was in use. SELF-HELD (same agent string, a leaked claim of a dead server) is refused, never adopted.
  * RELEASE ORDER: the mesh is closed first, then the claim is released, on every exit path (a job error, an open failure, SIGTERM, SIGINT, a second signal during the close).
    Nothing here ever sends a kill signal to an open mesh; the signal handlers raise, the `finally` does the work, and further signals are ignored while it runs.
Job file: one JSON object per line, exactly the fields h3_anchor_gen.py's klein path takes (see JOB_KEYS and parse_job). Output per job: <out> (PNG) and <out minus .png>.json (h3's provenance
sidecar, h3.SIDECAR_KEYS in h3's order, then variant/trial for a trial, then `engine`).
"""
import argparse
import collections
import concurrent.futures
import glob
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(os.path.dirname(HERE), "sweetspot"), os.path.dirname(HERE)):      # `python3 -I` drops the script directory; the deployed driver keeps h3_anchor_gen.py one level up
    if _p not in sys.path:
        sys.path.insert(0, _p)
import h3_anchor_gen as ag    # noqa: E402  stdlib-only at import: the ref bounds, ref_size and the CPU path's parsing rules
import cardpics_cache    # noqa: E402  stdlib only
import cardpics_spool as sp    # noqa: E402  stdlib only: the file protocol with h3's stills driver

AGENT = "h3-cardpics-r2"                 # the default claim label; `serve --agent` picks another from AGENTS (R4b claims as h3-cardpics-r4b)
AGENTS = ("h3-cardpics-r2", "h3-cardpics-r4b")
SESSION_AGENTS = ("h3-cardpics-s0", "h3-cardpics-s1")     # `session` claims as the label of its card (unit cardpics-s<card>)
POLL_S = 1.0                                                # a blocked session looks at the spool this often
PEER_LIVE_S = 10 * POLL_S                                   # an idle session rewrites its ready file every poll: older than this, a peer is not counted idle (h3-warm-both)
HOST, CARD = "blackhole-host", 0
SIDECAR_KEYS = ("look", "look_md5", "model", "steps", "cfg", "ref_area", "ref_md5s", "seed", "prompt_md5", "png_md5", "w", "h", "wall_s")    # = tools/h3 SIDECAR_KEYS (a test pins it)
MODEL_NAME = "flux2-klein-4b"
F3_MODEL = "flux3-image-klein"
MODELS = {      # one server, one model per session (plan h3-flux3-port P8); the flux3 trace_region is the largest measured trace plus 20% (R-F3-R2-13)
    MODEL_NAME: dict(max_refs=ag.MAX_REFS, steps=4, dir="./models/flux-2-klein-4b", text_python="python3", trace_region=120_000_000),
    F3_MODEL: dict(max_refs=10, steps=16, dir="./models/flux-3-image-klein", text_python="python3", trace_region=7_320_000),
}
F3_AGENTS = tuple(f"h3-f3-r{n}" for n in range(1, 10))      # f3gate_run.sh's per-rung claim labels (release-net takes them)
JOB_KEYS = frozenset({"prompt", "prompt_file", "seed", "out", "w", "h", "steps", "cfg", "ref_area", "refs", "look", "look_md5", "variant", "trial", "model", "L", "caption_file"})
PW_LO, PW_HI = 17, 29                                  # idle board power, integer watts (truncated); literals on purpose: no environment variable reaches them
SIZE_MIN, SIZE_MAX = 64, 4096
NODE_CONF = os.path.expanduser("~/.config/tt-node.conf")
CLAIM_SCRIPT = os.path.expanduser("~/workspace/TenstorrentExecution/tt_claim.sh")


class JobError(ValueError):
    pass


class ClaimRefused(RuntimeError):
    pass


class AdmissionRefused(RuntimeError):
    pass


# ---- jobs ---------------------------------------------------------------------------------------------------------------------------------------------------
def _int(j, k, default, lo, hi):
    v = j.get(k, default)
    if type(v) is not int or not lo <= v <= hi:
        raise JobError(f"{k} must be an integer in {lo}..{hi}, got {v!r}")
    return v


def _opt_str(j, k):
    v = j.get(k)
    if v is not None and not isinstance(v, str):
        raise JobError(f"{k} must be a string or absent, got {v!r}")
    return v


def parse_job(obj):
    """One batch line (JSON text or an already parsed dict) -> the normalised job dict, or JobError. The rules are h3_anchor_gen.parse's, plus: cfg must be 1.0 (the card path has no CFG pass)."""
    if isinstance(obj, (str, bytes)):
        try:
            obj = json.loads(obj)
        except ValueError as e:
            raise JobError(f"not JSON: {e}") from None
    if not isinstance(obj, dict):
        raise JobError(f"a job is a JSON object, got {type(obj).__name__}")
    unknown = sorted(set(obj) - JOB_KEYS)
    if unknown:
        raise JobError(f"unknown job field(s) {unknown}; the fields are {sorted(JOB_KEYS)}")
    prompt, pfile = obj.get("prompt"), obj.get("prompt_file")
    if (prompt is None) == (pfile is None):
        raise JobError("exactly one of prompt / prompt_file")
    if prompt is not None and (not isinstance(prompt, str) or not prompt.strip()):
        raise JobError("empty prompt")
    if pfile is not None:
        if not isinstance(pfile, str) or not os.path.isfile(pfile):
            raise JobError(f"prompt file {pfile!r} not found")
        if not open(pfile, encoding="utf-8").read().rstrip("\n").strip():
            raise JobError("empty prompt")
    out = obj.get("out")
    if not isinstance(out, str) or not out.endswith(".png"):
        raise JobError("out must be a path ending in .png")
    w, h = _int(obj, "w", 1280, SIZE_MIN, SIZE_MAX), _int(obj, "h", 704, SIZE_MIN, SIZE_MAX)
    if w % 32 or h % 32:
        raise JobError(f"w, h must be multiples of 32, got {w}x{h}")
    cfg = obj.get("cfg", 1.0)
    if isinstance(cfg, bool) or not isinstance(cfg, (int, float)) or not math.isfinite(cfg) or float(cfg) != 1.0:
        raise JobError(f"cfg must be 1.0 (the distilled klein card path has no CFG pass), got {cfg!r}")
    model = obj.get("model") or MODEL_NAME
    if model not in MODELS:
        raise JobError(f"model {model!r} is not one of {sorted(MODELS)}")
    spec = MODELS[model]
    cfile = obj.get("caption_file")
    if model == F3_MODEL:
        if not isinstance(cfile, str) or not os.path.isfile(cfile) or not open(cfile, encoding="utf-8").read().strip():
            raise JobError(f"caption_file {cfile!r} must be an existing non-empty file for {F3_MODEL} (the upsampler's caption)")
    elif cfile is not None:
        raise JobError(f"caption_file is for {F3_MODEL} only, not {model}")
    refs = obj.get("refs", [])
    if not isinstance(refs, list) or not all(isinstance(r, str) for r in refs):
        raise JobError("refs must be a list of file paths")
    if len(refs) > spec["max_refs"]:
        raise JobError(f"at most {spec['max_refs']} refs for {model}, got {len(refs)}")
    for r in refs:
        if not os.path.isfile(r):
            raise JobError(f"reference image {r} not found")
    area = obj.get("ref_area")
    if area is not None and (type(area) is not int or not ag.REF_AREA_MIN <= area <= ag.REF_AREA_MAX):
        raise JobError(f"ref_area must be an integer in {ag.REF_AREA_MIN}..{ag.REF_AREA_MAX}, got {area!r}")
    j = dict(prompt=prompt, prompt_file=pfile, seed=_int(obj, "seed", None, 0, 2 ** 63 - 1) if "seed" in obj else None, out=out, w=w, h=h,
             steps=_int(obj, "steps", spec["steps"], 1, ag.STEPS_MAX), cfg=1.0, refs=list(refs), ref_area=(area or ag.REF_AREA_MAX) if refs else None,
             look=_opt_str(obj, "look"), look_md5=_opt_str(obj, "look_md5"), variant=_opt_str(obj, "variant"), trial=_opt_str(obj, "trial"), model=model, caption_file=cfile)
    if j["seed"] is None:
        raise JobError("seed is required")
    if (j["variant"] is None) != (j["trial"] is None):
        raise JobError("variant and trial go together (a trial sidecar carries both)")
    j["id"] = os.path.basename(out)[:-4]
    return j


def parse_batch(lines):
    """-> the jobs of a batch file's lines (blank lines skipped). JobError names the 1-based line; two jobs may not write one output."""
    jobs, seen = [], {}
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            j = parse_job(line)
        except JobError as e:
            raise JobError(f"line {n}: {e}") from None
        if j["out"] in seen:
            raise JobError(f"line {n}: out {j['out']} is also line {seen[j['out']]}'s")
        seen[j["out"]] = n
        jobs.append(j)
    return jobs


def prompt_text(j):
    """The prompt the pipeline sees: a file's bytes minus trailing newlines (h3_anchor_gen.parse), an inline prompt as given."""
    return open(j["prompt_file"], encoding="utf-8").read().rstrip("\n") if j["prompt_file"] else j["prompt"]


def prompt_md5(j):
    """What h3 records as prompt_md5 (still_md5): the md5 of the prompt file's text / the inline string."""
    data = open(j["prompt_file"], "rb").read() if j["prompt_file"] else j["prompt"].encode()
    return hashlib.md5(data).hexdigest()


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sidecar(j, *, png_md5, wall_s, prompt_md5, ref_md5s, engine):
    """h3.sidecar_bytes' document for one picture, byte-compatible (json.dumps(indent=1) + newline), plus `engine` last (FLUX 3: then the caption's md5)."""
    d = dict(look=j["look"], look_md5=j["look_md5"], model=j.get("model") or MODEL_NAME, steps=j["steps"], cfg=float(j["cfg"]), ref_area=j["ref_area"], ref_md5s=list(ref_md5s), seed=j["seed"],
             prompt_md5=prompt_md5, png_md5=png_md5, w=j["w"], h=j["h"], wall_s=wall_s)
    if j["variant"] is not None:
        d.update(look_md5=None, variant=j["variant"], trial=j["trial"])      # h3.sidecar_bytes: a trial has no look yet
    d["engine"] = engine
    if j.get("model") == F3_MODEL:
        d["caption_md5"] = md5_file(j["caption_file"])
    return (json.dumps(d, indent=1) + "\n").encode()


# ---- shapes -------------------------------------------------------------------------------------------------------------------------------------------------
def ref_grid(w, h, area):
    """(rows, cols) of 16-pixel tokens a ref of raw size w x h contributes: the CPU path's resize to `area` (ag.ref_size), then the pipeline floors each side to a multiple of 16."""
    sw, sh = ag.ref_size(w, h, area)
    return sh // 16, sw // 16


def n_tokens(w, h, grids):
    img = (h // 16) * (w // 16)
    ref = sum(r * c for r, c in grids)
    return dict(img=img, ref=ref, total=img + ref)


def shape_key(j):
    """What forces a new trace: the picture size and each ref's token grid. Reads the refs' headers only."""
    from PIL import Image
    return (j["w"], j["h"], tuple(ref_grid(*Image.open(r).size, j["ref_area"]) for r in j["refs"]))


def group_by_shape(rows):
    """rows = [(id, shape)] -> the same rows grouped by shape, groups in first-appearance order, original order inside a group: one trace per group instead of one per switch."""
    order, groups = [], collections.defaultdict(list)
    for r in rows:
        if r[1] not in groups:
            order.append(r[1])
        groups[r[1]].append(r)
    return [r for s in order for r in groups[s]]


# ---- admission and the claim --------------------------------------------------------------------------------------------------------------------------------
Verdict = collections.namedtuple("Verdict", "ok reason")


def band_class(p):
    """microwatts (int or a digit string) -> in | low | high | bad. Integer watts, truncated: 29.999 W is in, 30.0 W is high."""
    if isinstance(p, str) and p.isdigit():
        p = int(p)
    if type(p) is not int or p < 0:
        return "bad"
    w = p // 1_000_000
    return "low" if w < PW_LO else "high" if w > PW_HI else "in"


def card_isolated(env, card):
    """True iff this process can open only its own card: UMD enumerates every /dev/tenstorrent/N it can see and initialises them all, so without TT_VISIBLE_DEVICES=<card> the host-direct open would
    touch card 1 (another lane's). The value must be exactly the claimed card's id."""
    return env.get("TT_VISIBLE_DEVICES") == str(card)


def admission(mode_line, svc_state, power_uw):
    """Pure verdict. No override: the band and the two names are literals of this file."""
    if mode_line != "TT_MODE=cards-free":
        return Verdict(False, f"node mode is {mode_line!r}, not TT_MODE=cards-free")
    if svc_state != "inactive":
        return Verdict(False, f"ltx25-card is {svc_state!r}, not inactive")
    k = band_class(power_uw)
    if k != "in":
        return Verdict(False, f"idle board power {power_uw!r} uW is {k}; the band is {PW_LO}-{PW_HI} W")
    return Verdict(True, "")


def read_mode_line(path=NODE_CONF):
    """`grep TT_MODE <conf> | head -n 1`."""
    try:
        for line in open(path):
            if "TT_MODE" in line:
                return line.rstrip("\n")
    except OSError:
        pass
    return ""


def read_service_state(name="ltx25-card"):
    try:
        r = subprocess.run(["systemctl", "--user", "is-active", name], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return r.stdout.splitlines()[0].strip() if r.stdout.strip() else ""


def read_power_uw(card=CARD):
    """First line of the first hwmon power1_input of the card (microwatts as text), or None."""
    for p in sorted(glob.glob(f"/sys/class/tenstorrent/tenstorrent!{card}/device/hwmon/hwmon*/power1_input")):
        try:
            return open(p).read().splitlines()[0].strip()
        except (OSError, IndexError):
            continue
    return None


def default_runner(argv, env):
    r = subprocess.run(argv, capture_output=True, text=True, env=env, timeout=90)
    return r.returncode, (r.stdout + r.stderr).strip()


def live_proof(status_text, pid, agent=AGENT):
    """True iff a status line shows OUR agent holding a card with OUR pid and no [STALE] mark."""
    for line in status_text.splitlines():
        toks = line.split()
        if f"agent={agent}" in toks and f"pid={pid}" in toks and "[STALE]" not in line:
            return True
    return False


class CardClaim:
    """tt_claim.sh claim / status / release for ONE card, recorded under this process' pid."""

    def __init__(self, script, host, card, runner=default_runner, agent=AGENT):
        self.script, self.host, self.card, self.runner, self.agent = script, host, card, runner, agent
        self.held = False
        self.t_claim = None
        self.last_release = None

    def _env(self):
        return dict(os.environ, TT_CLAIM_PID=str(os.getpid()))

    def claim(self):
        rc, out = self.runner(["bash", self.script, "claim", self.host, str(self.card), self.agent], self._env())
        if rc != 0 or out.startswith("SELF-HELD"):
            raise ClaimRefused(f"claim of {self.host} card{self.card} refused (rc={rc}): {out}")
        self.held, self.t_claim = True, time.time()
        return out

    def status(self):
        return self.runner(["bash", self.script, "status", self.host], self._env())[1]

    def release(self):
        if not self.held:
            return None
        rc, out = self.runner(["bash", self.script, "release", self.host, str(self.card), self.agent], self._env())
        self.held = False
        self.last_release = (rc, out, round(time.time() - self.t_claim, 1))
        return self.last_release


# ---- the lifecycle ------------------------------------------------------------------------------------------------------------------------------------------
def _raise_term(signum, frame):
    raise SystemExit(128 + signum)


def _raise_int(signum, frame):
    raise KeyboardInterrupt


class ListSource:
    """A finished batch as a job source: take() hands the jobs out in order, then None."""

    def __init__(self, jobs):
        self.q = collections.deque(jobs)

    def take(self, block):
        return self.q.popleft() if self.q else None


def run_server(be, jobs, log=lambda m: None):
    """admit -> claim -> open -> jobs (prep of k+1 overlaps the card running k) -> close -> release. `jobs` is a list or a source with take(block) -> job | None (None from take(True) ends the run;
    take(False) never waits). `be` supplies admit/claim/open/prep/run/close/release and, optionally, done(job, row) after every row. Admission failure raises with nothing claimed. After
    admission, close() and release() run on EVERY path (a job error is a row, anything else propagates after the cleanup), signals are ignored while they run, and a failing close()
    cannot skip release()."""
    src = jobs if hasattr(jobs, "take") else ListSource(jobs)
    old = {s: signal.signal(s, h) for s, h in ((signal.SIGTERM, _raise_term), (signal.SIGINT, _raise_int))}
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="prep")
    rows = []
    try:
        be.admit()
        try:
            be.claim()
            be.open()
            done = getattr(be, "done", None)
            j = src.take(True)
            fut = pool.submit(be.prep, j) if j is not None else None
            while j is not None:
                row, err = None, None
                try:
                    prepped = fut.result()
                except Exception as e:      # noqa: BLE001  one bad job is a row, not the end of the batch
                    prepped, err = None, e
                ahead = src.take(False)     # the job in hand runs first: only a non-blocking look at what is waiting
                fut = pool.submit(be.prep, ahead) if ahead is not None else None
                if err is None:
                    try:
                        row = be.run(j, prepped)
                    except Exception as e:  # noqa: BLE001
                        err = e
                if row is None:
                    row = dict(id=j["id"], ok=False, error=f"{type(err).__name__}: {err}")
                    log(f"JOB {j['id']} FAILED: {err}")
                rows.append(row)
                if done is not None:
                    done(j, row)
                j = ahead
                if j is None:
                    j = src.take(True)
                    fut = pool.submit(be.prep, j) if j is not None else None
        finally:
            for s in old:
                signal.signal(s, signal.SIG_IGN)
            try:
                be.close()
            except Exception as e:          # noqa: BLE001  logged; the release below still runs
                log(f"CLOSE FAILED: {type(e).__name__}: {e}")
            finally:
                be.release()
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        for s, h in old.items():
            signal.signal(s, h)
    return rows


# ---- the real backend ---------------------------------------------------------------------------------------------------------------------------------------
def pdt():
    """Now in America/Los_Angeles (the operator's PDT), ISO with the zone abbreviation."""
    return subprocess.run(["date", "+%FT%T%Z"], capture_output=True, text=True, env=dict(os.environ, TZ="America/Los_Angeles")).stdout.strip()


class CardBackend:
    """Wires cardpics_host.Engine / HostPipe into run_server's interface and owns the claim."""

    def __init__(self, a, log):
        self.a, self.log = a, log
        self.claim_ = CardClaim(a.claim_script, a.host, a.card, agent=a.agent)
        self.engine = self.hp = self.worker = None
        self.t0 = time.perf_counter()
        self.first_picture_s = None
        self.status_proofs = []
        self.edges = []

    def _edge(self, what, extra=""):
        line = f"EDGE {what} at {pdt()} {extra}".rstrip()
        self.edges.append(line)
        self.log(line)

    def admit(self):
        if not card_isolated(os.environ, self.a.card):
            raise AdmissionRefused(f"TT_VISIBLE_DEVICES is {os.environ.get('TT_VISIBLE_DEVICES')!r}, not {str(self.a.card)!r}: opening the mesh would also initialise the other card")
        for _ in range(1 + (12 if self.a.settle else 0)):
            mode, svc, power = read_mode_line(), read_service_state(), read_power_uw(self.a.card)
            v = admission(mode, svc, power)
            self.log(f"ADMIT mode={mode!r} ltx25-card={svc!r} power_uw={power!r} -> {'OK' if v.ok else 'REFUSE: ' + v.reason}")
            if v.ok:
                return
            if not (self.a.settle and mode == "TT_MODE=cards-free" and svc == "inactive" and band_class(power) == "high"):
                break                                  # only a hot tail is waited for; low / unreadable / another mode refuses at once
            time.sleep(15)
        raise AdmissionRefused(v.reason)

    def claim(self):
        out = self.claim_.claim()
        self._edge("CLAIM", f"card{self.a.card} pid={os.getpid()}: {out}")
        self.proof("after-claim")

    def proof(self, label):
        txt = self.claim_.status()
        live = live_proof(txt, os.getpid(), self.a.agent)
        self.status_proofs.append(dict(label=label, text=txt, live=live, pdt=pdt()))
        self.log(f"STATUS {label}: {txt.replace(chr(10), ' ; ')} -> live={live}")

    def _f3(self):
        return getattr(self.a, "model_key", MODEL_NAME) == F3_MODEL

    def precision(self):
        """FLUX 3's kernel-precision arm: the session's --precision, else the gated control."""
        import cardpics_f3host as f3h
        return getattr(self.a, "precision", None) or f3h.CONTROL

    def attention(self):
        """FLUX 3's attention arm (a cardpics_attn label): the session's --attn, else stock."""
        return getattr(self.a, "attn_arm", None) or "stock"

    def engine_tag(self):
        if self._f3():
            import cardpics_f3host as f3h
            return f3h.engine_tag(self.a.card, self.precision(), self.attention())
        import cardpics_host as host
        return host.engine_tag(self.a.card)

    def _install_trace_cache(self):
        if getattr(self.a, "trace_cache", 0):
            cardpics_cache.install_trace_cache(self.engine, self.a.trace_cache, self.log)

    def open(self):
        if self._f3():
            import cardpics_f3host as f3h
            self.worker = f3h.F3TextWorker(self.a.model, nt=self.a.text_nt, log=self.log, text_memo=getattr(self.a, "text_memo", 0))
            self.engine = f3h.F3Engine(self.a.model, self.a.trace_region, vae_attn=self.a.vae_attn, log=self.log, precision=self.precision(), attn=self.attention())
            self.engine.open()                          # sets engine.mesh before anything can fail
            self.hp = f3h.F3HostPipe(self.a.model, self.engine, self.worker, log=self.log, card=self.a.card)
            self.worker.ready()
            self._install_trace_cache()
            self.log(f"OPEN {F3_MODEL} precision={self.precision()} attn={self.attention()} load_s={self.engine.timings.get('load_s')} dram={self.engine.timings.get('dram_after_load')}")
            return
        import cardpics_host as host
        self.worker = host.TextWorker(self.a.model, python=self.a.text_python, nt=self.a.text_nt, log=self.log, text_memo=getattr(self.a, "text_memo", 0))      # starts loading Qwen3 + the ref encoder now, while the mesh opens
        self.engine = host.Engine(self.a.model, self.a.trace_region, vae_attn=self.a.vae_attn, gil_probe=self.a.gil_probe, log=self.log, rope_dtype=getattr(self.a, "rope_dtype", None))
        self.engine.open()                              # sets engine.mesh before anything can fail, so close() always has the mesh
        self.hp = host.HostPipe(self.a.model, self.engine, self.worker, log=self.log, dump_z=self.a.dump_z, card=self.a.card)
        self.worker.ready()
        self._install_trace_cache()
        self.log(f"OPEN load_s={self.engine.timings.get('load_s')} dram={self.engine.timings.get('dram_after_load')}")

    def prep(self, j):
        return self.hp.prep(j)

    def run(self, j, prepped):
        row = self.hp.run(j, prepped)
        if self.first_picture_s is None:
            self.first_picture_s = round(time.perf_counter() - self.t0, 1)
            row["cold_start_s"] = self.first_picture_s
            self.proof("mid-run (after first picture)")
        self.log("ROW " + json.dumps({k: v for k, v in row.items() if k != "sidecar"}))
        return row

    def close(self):
        try:
            if self.engine is not None:
                self.proof("before-close")
                self.engine.close()
                self.engine = None
        finally:
            if self.worker is not None:       # CPU-only child; after the mesh, so a slow worker exit cannot delay close_mesh_device
                self.worker.close()
                self.worker = None

    def release(self):
        r = self.claim_.release()
        if r is not None:
            self._edge("RELEASE", f"card{self.a.card} rc={r[0]} held={r[2]}s: {r[1]}")
            self.log(f"STATUS after release: {self.claim_.status().replace(chr(10), ' ; ')}")
            self.log(f"POWER after release: card{self.a.card} {read_power_uw(self.a.card)} uW")


class VaeGateBackend(CardBackend):
    """The VAE gate in run_server's lifecycle: same admission, own-pid claim, close-then-release. Only the VAE is loaded (the transformer's trace region and weights are not needed); each
    'job' is one step of the gate: an eager gate per attention fidelity, then the traced timing."""

    def open(self):
        import cardpics_host as host
        self.engine = host.Engine(self.a.model, self.a.trace_region, vae_attn=self.a.attn[0], gil_probe=False, log=self.log, transformer=False)
        self.engine.open()
        self.log(f"OPEN vae only: open_mesh_s={self.engine.timings.get('open_mesh_s')} vae_load_s={self.engine.timings.get('vae_load_s')} dram={self.engine.timings.get('dram_after_load')}")

    def prep(self, j):
        return None

    def run(self, j, _):
        import cardpics_host as host
        e, t0 = self.engine, time.perf_counter()
        if e.vae_attn != j["attn"]:
            e.rebuild_vae(j["attn"])
        if j["kind"] == "gate":
            r = host.vae_gate(e, self.a.oracle, self.a.cases, self.a.out, log=self.log)
        else:
            r = host.vae_traced_timing(e, self.a.oracle, self.a.cases[0], self.a.out, log=self.log)
        if self.first_picture_s is None:
            self.first_picture_s = round(time.perf_counter() - self.t0, 1)
            self.proof("mid-run (after first VAE step)")
        return dict(id=j["id"], ok=bool(r.get("ok", "traced_error" not in r)), result=r, step_wall_s=round(time.perf_counter() - t0, 2))


class SessionSource:
    """The jobs of one card session: whatever the spool holds, until a reason to stop. take() hands out one parsed job at a time (job["spool_name"] names its spool file) and returns None
    when the session should end: a YIELD, the node leaving cards-free, ltx25-card active, `idle_s` with no job (the clock starts at the first take and moves on every result), or `max_s` of
    life. A cancelled run's job, a malformed one and one the schema refuses get a failed result and are skipped; a job of the trace shape just run is preferred (no retrace)."""

    def __init__(self, spool, card, idle_s, log, max_s, clock=time.monotonic, mode_reader=None, svc_reader=None, poll_s=POLL_S, sleep=time.sleep, *, model_key=MODEL_NAME, size=None,
                 captions=False):
        self.spool, self.card, self.idle_s, self.log, self.max_s, self.model_key = spool, card, idle_s, log, max_s, model_key
        self.captions = captions                                             # the caption card's session (--pup-cache): takes caption jobs, ahead of pictures (plan h3-f3-cardcap)
        self.size = size                                                     # (W, H): take only jobs of that size (a size change inside a session fails, R-F3-TUNE-1); None takes any
        self.clock, self.mode_reader, self.svc_reader = clock, mode_reader or read_mode_line, svc_reader or read_service_state
        self.poll_s, self.sleep = poll_s, sleep
        self.t_start, self.idle_since, self.shape, self.live, self.why = clock(), None, None, False, None
        self.halted = None                                                   # set by halt(): the session takes nothing more (the card's device state is unknown)

    def halt(self, why):
        self.halted = why

    def _stop(self):
        if self.halted:
            return self.halted
        if sp.want_yield(self.spool):
            return "YIELD"
        mode, svc = self.mode_reader(), self.svc_reader()
        if mode != "TT_MODE=cards-free":
            return f"node mode is {mode!r}"
        if svc != "inactive":
            return f"ltx25-card is {svc!r}"
        now = self.clock()
        if now - self.t_start > self.max_s:
            return f"self-limit {self.max_s} s"
        if self.idle_since is None:
            self.idle_since = now
        return None

    def _prefer(self, job):
        if job.get("kind") == sp.CAPTION_KIND:                               # a group's pictures wait on its captions: they go first
            return self.captions
        return self.shape is not None and _job_shape(job) == self.shape

    def _fail(self, name, error):
        sp.finish(self.spool, self.card, name, dict(ok=False, png_md5=None, wall_s=None, engine=None, error=error, card=self.card))
        self.log(f"SKIP {name}: {error}")

    def _accept(self, obj):
        if obj.get("kind") == sp.CAPTION_KIND:
            return self.captions
        return (obj.get("model") or MODEL_NAME) == self.model_key and (self.size is None or (obj.get("w", 1280), obj.get("h", 704)) == self.size)

    def _end(self, why):
        if why != self.why:
            self.log(f"SESSION END: {why}")
        self.why = why

    def take(self, block):
        while True:
            why = self._stop()
            if why:
                self._end(why)
                return None
            self.refresh()
            r = sp.take(self.spool, self.card, self._prefer, accept=self._accept)
            if r is None and block and sp.foreign(self.spool, self._accept):          # only another model's or size's jobs wait: end now so h3 can start that session
                self._end("foreign model or size")
                return None
            if r is None and self.clock() - self.idle_since >= self.idle_s:         # idle is judged only after a take found nothing: a job that lands as it runs out is served
                self._end(f"idle {self.idle_s} s")
                return None
            if r is not None:
                name, obj = r
                if obj is None:
                    self._fail(name, "malformed spool job")
                    continue
                if sp.cancelled(self.spool, name[:-5].rpartition(".")[0]):
                    self._fail(name, "cancelled (h3 stop)")
                    continue
                cap = obj.get("kind") == sp.CAPTION_KIND
                try:
                    if cap:
                        import cardpics_f3cardcap as f3cc
                        job = f3cc.parse_caption_job(obj)
                    else:
                        job = parse_job(obj)
                except ValueError as e:                                      # JobError is a ValueError
                    self._fail(name, str(e))
                    continue
                if cap and not block:                                        # the run loop's look-ahead holds no caption: it stays queued for the first free caption card, and no picture jumps it (R-F3-SR-5)
                    sp.untake(self.spool, self.card, name)
                    return None
                if not cap and not block and sp.idle_peer(self.spool, self.card, obj, PEER_LIVE_S):    # another card sits idle on this shape: it starts the job now (h3-warm-both)
                    sp.untake(self.spool, self.card, name)
                    self.log(f"LOOKAHEAD {name}: left for idle card(s)")
                    return None
                job["spool_name"], self.shape, self.idle_since = name, None if cap else _job_shape(obj), self.clock()     # a caption job drops the held traces
                return job
            if not block:
                return None
            self.sleep(self.poll_s)

    def ready(self):
        """The session is open: from here on the client may count on it."""
        self.live = True
        sp.mark_live(self.spool, self.card, model=self.model_key, size=self.size, captions=self.captions)

    def refresh(self):
        if self.live:
            sp.mark_live(self.spool, self.card, model=self.model_key, size=self.size, captions=self.captions)

    def mark_done(self, name):
        self.idle_since = self.clock()
        self.refresh()

    def close(self):
        """Give back every job this session still holds (taken, no result): they return to jobs/ for the next session."""
        for n in sp.orphans(self.spool, self.card):
            try:
                sp.untake(self.spool, self.card, n)
            except OSError as e:
                self.log(f"UNTAKE FAILED {n}: {e}")


def _job_shape(obj):
    """What forces a new trace, read from the raw spool job without opening any ref (shape_key needs the image headers)."""
    return (obj.get("w", 1280), obj.get("h", 704), obj.get("ref_area"), tuple(obj.get("refs") or ()), obj.get("model"), obj.get("L"))


class SessionBackend(CardBackend):
    """CardBackend fed by a SessionSource: one result file per job, a ready file once the card is open, and every claim edge also appended to the spool's edges.log."""

    def __init__(self, a, log, src):
        super().__init__(a, log)
        self.src, self.cap = src, None
        self.returned = set()                           # spool names taken but given back unrun (the caption card stopped): no result, src.close() returns them to jobs/

    def _edge(self, what, extra=""):
        super()._edge(what, extra)
        try:
            with open(os.path.join(self.a.spool, "edges.log"), "a") as f:
                f.write(self.edges[-1] + "\n")
        except OSError as e:
            self.log(f"EDGES.LOG WRITE FAILED: {e}")

    def open(self):
        super().open()
        if getattr(self.a, "pup_cache", None):
            import cardpics_f3cardcap as f3cc
            self.cap = f3cc.CardCaptioner(self.engine, self.a.pup_cache, self.log)    # held before open(): close() closes a half-open captioner (H1)
            self.cap.open()                                                         # the pup weights load before any FLUX 3 trace exists
        for n in sp.orphans(self.a.spool, self.a.card):
            sp.finish(self.a.spool, self.a.card, n, dict(ok=False, png_md5=None, wall_s=None, engine=None, error=f"previous session on card {self.a.card} ended mid-picture", card=self.a.card))
        self.src.ready()                                # last: the client may rely on the card only when everything above succeeded

    def _captioner(self, j):
        if self.cap is None:
            raise JobError("this session takes no captions (no --pup-cache)")
        return self.cap

    def prep(self, j):
        return self._captioner(j).prep(j) if j.get("kind") == sp.CAPTION_KIND else super().prep(j)

    def run(self, j, prepped):
        stopped = getattr(self.cap, "stopped", None)
        if stopped:                                     # no device work after an aborted capture: the job run_server took ahead goes back to the spool (/saudit h3-f3-cardcap VULN-1)
            self.returned.add(j["spool_name"])
            raise JobError(f"caption card stopped: {stopped}; job returned to the spool")
        if sp.cancelled(self.a.spool, j["spool_name"][:-5].rpartition(".")[0]):
            raise JobError("cancelled (h3 stop)")
        if j.get("kind") == sp.CAPTION_KIND:
            row = dict(self._captioner(j).run(j, prepped), id=j["id"], kind=sp.CAPTION_KIND)
            if getattr(self.cap, "stopped", None):
                self.src.halt(f"caption card stopped: {self.cap.stopped}")
            return row
        return super().run(j, prepped)

    def done(self, j, row):
        if j["spool_name"] in self.returned:
            self.log(f"RETURNED {j['spool_name']}: not run, back to the spool at session close")
            return
        ok = bool(row.get("ok"))
        if j.get("kind") == sp.CAPTION_KIND:
            res = dict(ok=ok, error=None if ok else row.get("error"), card=self.a.card, engine=row.get("engine"), wall_s=row.get("wall_s"),
                       **{k: row.get(k) for k in ("items", "tcap", "prefill_s", "decode_s", "dram_free_mib")})
        else:
            res = dict(ok=ok, png_md5=row.get("png_md5") if ok else None, wall_s=row.get("job_wall_s"), engine=self.engine_tag() if ok else None,
                       error=None if ok else row.get("error"), card=self.a.card)
        try:
            sp.finish(self.a.spool, self.a.card, j["spool_name"], res)
        except OSError as e:
            self.log(f"RESULT WRITE FAILED {j['spool_name']}: {e}")
        self.src.mark_done(j["spool_name"])

    def close(self):
        sp.clear_live(self.a.spool, self.a.card)        # first: a client must stop counting on this card before its mesh goes
        cap, self.cap = self.cap, None
        try:
            if cap is not None:
                cap.close()                             # host references only; a raise here still closes the engine below (H1)
        finally:
            super().close()


def summarize(rows):
    """Steady-state numbers over the successful rows: per shape group, the first picture of a group is the cold (retrace) one and is reported apart."""
    caps = [r for r in rows if r.get("kind") == sp.CAPTION_KIND]                      # the caption card's B8 jobs: counted apart, never a picture group
    rows = [r for r in rows if r.get("kind") != sp.CAPTION_KIND]
    ok = [r for r in rows if r.get("ok")]
    groups = collections.defaultdict(list)
    for r in ok:
        groups[r.get("shape_label", "?")].append(r)
    out = {}
    for label, rs in groups.items():
        warm = [r for r in rs if not r.get("retraced")]

        def med(key, src):
            v = sorted(r[key] for r in src if isinstance(r.get(key), (int, float)))
            return v[len(v) // 2] if v else None
        out[label] = dict(n=len(rs), n_warm=len(warm), retrace_s=[r.get("retrace_s") for r in rs if r.get("retraced")],
                          wall_s_median=med("job_wall_s", warm), card_s_median=med("card_s", warm), transformer_s_median=med("transformer_s", warm), vae_s_median=med("vae_s", warm),
                          prep_text_s_median=med("text_s", warm), prep_ref_s_median=med("ref_s", warm), host_other_s_median=med("host_other_s", warm))
    rep = dict(groups=out, jobs=len(rows), ok=len(ok), failed=len(rows) - len(ok))
    if caps:
        rep["captions"] = dict(jobs=len(caps), ok=sum(1 for r in caps if r.get("ok")), keys=sum(len(r.get("items") or ()) for r in caps))
    return rep


def cmd_check(a):
    jobs = parse_batch(open(a.batch).read().splitlines())
    for j in jobs:
        k = shape_key(j)
        print(f"{j['id']}: {j['w']}x{j['h']} refs={len(j['refs'])} tokens={n_tokens(j['w'], j['h'], k[2])} seed={j['seed']}")
    print(f"{len(jobs)} job(s) OK")
    return 0


def _logger(path):
    log_f = open(path, "a") if path else None

    def log(m):
        line = f"[{pdt()}] {m}"
        print(line, flush=True)
        if log_f:
            log_f.write(line + "\n")
            log_f.flush()
    return log


def _drive(a, be, jobs, log):
    """run_server with the exit-code mapping and the report both commands share. -> (status, report dict)."""
    status, err, rows = 0, None, []
    try:
        rows = run_server(be, jobs, log=log)
        status = 0 if all(r.get("ok") for r in rows) else 2
    except AdmissionRefused as e:
        log(f"REFUSE (nothing claimed): {e}")
        status, err = 10, str(e)
    except ClaimRefused as e:
        log(f"CLAIM REFUSED: {e}")
        status, err = 8, str(e)
    except (SystemExit, KeyboardInterrupt) as e:
        log(f"INTERRUPTED ({type(e).__name__}); mesh closed and claim released")
        status, err = 130, type(e).__name__
    except Exception as e:      # noqa: BLE001
        log(f"FAILED: {type(e).__name__}: {e}")
        status, err = 1, f"{type(e).__name__}: {e}"
    rep = dict(argv=sys.argv[1:], status=status, error=err, rows=rows, summary=summarize(rows), edges=be.edges, status_proofs=be.status_proofs, cold_start_s=be.first_picture_s,
               process_wall_s=round(time.perf_counter() - be.t0, 1), engine=(be.engine.timings if be.engine else None))
    if a.report:
        json.dump(rep, open(a.report, "w"), indent=1, default=str)
    log(f"DONE status={status} jobs={len(rows)} ok={sum(1 for r in rows if r.get('ok'))} wall_s={rep['process_wall_s']}")
    return status, rep


def cmd_serve(a):
    log = _logger(a.log)
    jobs = parse_batch(open(a.batch).read().splitlines())
    keyed = group_by_shape([(j["id"], shape_key(j), j) for j in jobs]) if a.group else [(j["id"], None, j) for j in jobs]
    status, _ = _drive(a, CardBackend(a, log), [r[2] for r in keyed], log)
    if status == 130:
        raise SystemExit(130)
    return status


def cmd_vaegate(a):
    """The VAE decode gate on the card: oracle decode_in -> card VAE vs the oracle's decode_out, per attention fidelity, then the traced timing."""
    log = _logger(a.log)
    a.attn = [x for x in a.attn_list.split(",") if x]
    if not a.attn or any(x not in ("default", "hifi4") for x in a.attn):
        raise JobError(f"--attn-list must be default and/or hifi4, got {a.attn_list!r}")
    a.cases = a.case_list.split(",")
    a.vae_attn, a.gil_probe = a.attn[0], False
    os.makedirs(a.out, exist_ok=True)
    jobs = [dict(id=f"gate-{x}", kind="gate", attn=x) for x in a.attn] + [dict(id=f"traced-{a.attn[0]}", kind="traced", attn=a.attn[0])]
    status, _ = _drive(a, VaeGateBackend(a, log), jobs, log)
    if status == 130:
        raise SystemExit(130)
    return status


def session_trace_region(a):
    """The session's trace region: the model's measured one sized for --trace-cache, plus the pup decode's trace on the caption card (hw2_cores.PUP_TRACE_BYTES, H11)."""
    base = cardpics_cache.trace_region_for(MODELS[a.model_key]["trace_region"], a.trace_cache)
    if not getattr(a, "pup_cache", None):
        return base
    import cardpics_f3cardcap as f3cc
    return base + f3cc.PUP_TRACE_BYTES


def cmd_session(a):
    """Serve the spool on one card until idle, yield or the self-limit; the claim label must be the card's (`h3-cardpics-s<card>`), checked before anything is touched."""
    if a.agent != f"h3-cardpics-s{a.card}":
        print(f"REFUSE --agent {a.agent!r} is not the label of card {a.card} (h3-cardpics-s{a.card})", file=sys.stderr)
        return 3
    if a.log:
        os.makedirs(os.path.dirname(os.path.abspath(a.log)), exist_ok=True)
    if os.environ.get("TT_METAL_CACHE"):
        os.makedirs(os.environ["TT_METAL_CACHE"], exist_ok=True)
    log = _logger(a.log)
    a.dump_z, a.gil_probe, a.vae_attn, a.group = None, False, "default", False
    a.trace_region = session_trace_region(a)
    src = SessionSource(a.spool, a.card, a.idle_s, log, a.max_s, model_key=a.model_key, size=a.size, captions=bool(a.pup_cache))
    try:
        status, _ = _drive(a, SessionBackend(a, log, src), src, log)
    finally:
        src.close()
    if status == 130:
        raise SystemExit(130)
    return status


def cmd_release_net(a):
    """The unit's ExecStopPost: release this agent's claim on this card, but only once the session process that holds it is gone.  systemd runs this after TimeoutStopSec even while the session
    is alive with its mesh open (SendSIGKILL=no), and an orphan keeps its claim: the claim records the session's own pid (TT_CLAIM_PID), so a live pid, or a claim with no pid, is left alone."""
    c = CardClaim(a.claim_script, a.host, a.card, agent=a.agent)
    m = re.search(rf"card{a.card}: agent={re.escape(a.agent)}( .*|$)", c.status(), re.M)
    if not m:
        print(f"safety net: nothing held by {a.agent} on card{a.card}")
        return 0
    pid = re.search(r"\bpid=(\d+)\b", m.group(1))
    if pid is None:
        print(f"safety net: card{a.card} is held by {a.agent} but the claim records no pid; not releasing")
    elif os.path.isdir(f"/proc/{pid.group(1)}"):
        print(f"safety net: card{a.card} is held by {a.agent} and its pid {pid.group(1)} is alive; not releasing")
    else:
        c.held, c.t_claim = True, time.time()
        r = c.release()
        print(f"safety net RELEASED card{a.card}: rc={r[0]} {r[1]}")
    return 0


def _size_arg(v):
    """--size WxH -> (W, H), each side SIZE_MIN..SIZE_MAX and a multiple of 32 (parse_job's bounds)"""
    try:
        w, h = (int(x) for x in v.split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be WxH, got {v!r}") from None
    if not (SIZE_MIN <= w <= SIZE_MAX and SIZE_MIN <= h <= SIZE_MAX) or w % 32 or h % 32:
        raise argparse.ArgumentTypeError(f"each side must be a multiple of 32 in {SIZE_MIN}..{SIZE_MAX}, got {v!r}")
    return w, h


def parse(argv):
    p = argparse.ArgumentParser(prog="cardpics_serve.py")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("batch")
    s = sub.add_parser("serve")
    s.add_argument("batch")
    s.add_argument("--model", default=os.environ.get("H3CP_MODEL", "./models/flux-2-klein-4b"))
    s.add_argument("--report")
    s.add_argument("--log")
    s.add_argument("--host", default=HOST)
    s.add_argument("--card", type=int, default=CARD, choices=[0, 1])
    s.add_argument("--agent", default=AGENT, choices=AGENTS, help="the claim label (unique per run: two drivers sharing one can release each other's card)")
    s.add_argument("--claim-script", default=CLAIM_SCRIPT)
    s.add_argument("--trace-region", type=int, default=120_000_000)
    s.add_argument("--vae-attn", choices=["default", "hifi4"], default="default")
    s.add_argument("--rope-dtype", choices=["float32"])
    s.add_argument("--text-python", default="python3", help="interpreter of the CPU text/ref worker: the CPU path's own venv (torch 2.14.1), for bit-equal prompt embeddings")
    s.add_argument("--text-nt", type=int, default=16, help="torch threads of the text worker")
    s.add_argument("--trace-cache", type=int, default=0, help="hold up to N captured traces, one per shape, so a switch back to a shape held costs no recapture (0 = the stock one-trace path)")
    s.add_argument("--text-memo", type=int, default=0, help="keep the last N text encodes of the prep child: the same prompt again costs no encode (0 = off)")
    s.add_argument("--no-group", dest="group", action="store_false", help="run the jobs in file order instead of grouped by shape")
    s.add_argument("--no-settle", dest="settle", action="store_false", help="refuse at once on a hot reading instead of waiting up to 3 min for the thermal tail")
    s.add_argument("--dump-z", metavar="DIR", help="also save every picture's VAE input there (<id>.z.safetensors), for cardpics_split.py")
    s.add_argument("--gil-probe", action="store_true", help="count a spinning thread's ticks during the first blocking trace replay")
    n = sub.add_parser("session", help="serve an h3 spool on one card until idle (the unit h3 stills starts)")
    n.add_argument("--spool", required=True)
    n.add_argument("--card", type=int, required=True, choices=[0, 1])
    n.add_argument("--agent", required=True, choices=SESSION_AGENTS)
    n.add_argument("--idle-s", type=int, default=300, help="release and exit after this long with no job")
    n.add_argument("--max-s", type=int, required=True, help="self-limit: finish the picture in hand, release and exit after this many seconds of life")
    n.add_argument("--model-key", choices=sorted(MODELS), default=MODEL_NAME, help="the one model this session serves (spool jobs of another model are left queued)")
    n.add_argument("--size", type=_size_arg, default=None, metavar="WxH", help="the one picture size this session serves (spool jobs of another size are left queued; default: any)")
    n.add_argument("--model", default=None, help="model directory (default: the key's, or $H3CP_MODEL for flux2-klein-4b)")
    n.add_argument("--report")
    n.add_argument("--log")
    n.add_argument("--host", default=HOST)
    n.add_argument("--claim-script", default=CLAIM_SCRIPT)
    n.add_argument("--text-python", default=None, help="interpreter of the CPU prep child (default: the key's venv)")
    n.add_argument("--text-nt", type=int, default=16)
    n.add_argument("--no-settle", dest="settle", action="store_false")
    n.add_argument("--trace-cache", type=int, default=0, help="hold up to N captured traces, one per shape, so a switch back to a shape held costs no recapture (0 = the stock one-trace path)")
    n.add_argument("--text-memo", type=int, default=0, help="keep the last N text encodes of the prep child: the same prompt again costs no encode (0 = off)")
    n.add_argument("--precision", default=None, help="FLUX 3 only: the kernel-precision arm (cardpics_f3host.PRECISIONS); default the gated control bf16_hifi4")
    n.add_argument("--attn", dest="attn_arm", default=None, help="FLUX 3 only: the attention arm (cardpics_attn grammar, e.g. xa); default stock, today's attention")
    n.add_argument("--pup-cache", default=None, metavar="DIR", help="FLUX 3 only: the caption card. Load the prompt-rewrite model from this bfp8 cache at open and take caption jobs (plan h3-f3-cardcap)")
    r = sub.add_parser("release-net", help="release this agent's claim on this card if it is still held (the unit's ExecStopPost)")
    r.add_argument("--card", type=int, required=True, choices=[0, 1])
    r.add_argument("--agent", required=True, choices=SESSION_AGENTS + F3_AGENTS)
    r.add_argument("--host", default=HOST)
    r.add_argument("--claim-script", default=CLAIM_SCRIPT)
    v = sub.add_parser("vaegate")
    v.add_argument("--oracle", required=True, help="the R0 oracle root (holds ref0/ and ref1/)")
    v.add_argument("--case-list", default="ref0,ref1")
    v.add_argument("--attn-list", default="default,hifi4", help="VAE attention fidelities to gate, in order; the traced timing runs on the first")
    v.add_argument("--out", required=True)
    v.add_argument("--model", default=os.environ.get("H3CP_MODEL", "./models/flux-2-klein-4b"))
    v.add_argument("--report")
    v.add_argument("--log")
    v.add_argument("--host", default=HOST)
    v.add_argument("--card", type=int, default=CARD, choices=[0])
    v.add_argument("--agent", default=AGENT, choices=AGENTS)
    v.add_argument("--claim-script", default=CLAIM_SCRIPT)
    v.add_argument("--trace-region", type=int, default=60_000_000)
    v.add_argument("--no-settle", dest="settle", action="store_false")
    s.set_defaults(model_key=MODEL_NAME)
    v.set_defaults(model_key=MODEL_NAME)
    a = p.parse_args(argv)
    if a.cmd == "session":
        spec = MODELS[a.model_key]
        if a.model is None:
            a.model = os.environ.get("H3CP_MODEL", spec["dir"]) if a.model_key == MODEL_NAME else spec["dir"]
        if a.text_python is None:
            a.text_python = spec["text_python"]
        if a.precision is not None:
            import cardpics_f3host as f3h
            if a.model_key != F3_MODEL:
                p.error("--precision is FLUX 3's: it needs --model-key flux3-image-klein")
            if a.precision not in f3h.PRECISIONS:
                p.error(f"--precision {a.precision!r} is not one of {sorted(f3h.PRECISIONS)}")
        if a.attn_arm is not None:
            import cardpics_attn
            if a.model_key != F3_MODEL:
                p.error("--attn is FLUX 3's: it needs --model-key flux3-image-klein")
            try:
                a.attn_arm = cardpics_attn.label(cardpics_attn.parse(a.attn_arm))
            except ValueError as e:
                p.error(str(e))
        if a.pup_cache is not None:
            if a.model_key != F3_MODEL:
                p.error("--pup-cache is FLUX 3's caption card: it needs --model-key flux3-image-klein")
            if not os.path.isabs(a.pup_cache):
                p.error(f"--pup-cache {a.pup_cache!r} is not an absolute path")
    return a


# ---- selftest -----------------------------------------------------------------------------------------------------------------------------------------------
def selftest():
    fails = []

    def chk(label, got, want):
        ok = got == want
        print(f"  {'PASS' if ok else 'FAIL'}  {label}" + ("" if ok else f" (got {got!r} want {want!r})"))
        if not ok:
            fails.append(label)

    def refused(fn, exc=JobError):
        try:
            fn()
        except exc:
            return True
        return False
    d = tempfile.mkdtemp(prefix="cp_serve_t_")
    base = dict(prompt="A film still.", seed=7, out=os.path.join(d, "a.png"))
    j = parse_job(dict(base))
    chk("job defaults are the CPU path's (1280x704, 4 steps, cfg 1.0, no refs)", (j["w"], j["h"], j["steps"], j["cfg"], j["refs"], j["ref_area"], j["id"]), (1280, 704, 4, 1.0, [], None, "a"))
    for label, bad in (("w=1281", dict(w=1281)), ("cfg=2.0", dict(cfg=2.0)), ("cfg=nan", dict(cfg=float("nan"))), ("seed=-1", dict(seed=-1)), ("unknown key", dict(typo=1)),
                       ("out .jpg", dict(out="x.jpg")), ("5 refs", dict(refs=["a"] * 5)), ("ref_area=100", dict(ref_area=100)), ("prompt=None", dict(prompt=None))):
        chk(f"parse_job refuses {label}", refused(lambda b=bad: parse_job({**base, **b})), True)
    chk("batch refuses a duplicate out and names the bad line", (refused(lambda: parse_batch([json.dumps(base)] * 2)), refused(lambda: parse_batch([json.dumps(base), "{x"]))), (True, True))
    chk("ref_grid: 1280x704 at 589824 -> the run-89 ref's 35 x 64 tokens (2240)", (ref_grid(1280, 704, 589824), n_tokens(1280, 704, [ref_grid(1280, 704, 589824)])["total"]), ((35, 64), 5760))
    src = open(os.path.join(os.path.dirname(HERE), "h3")).read() if os.path.isfile(os.path.join(os.path.dirname(HERE), "h3")) else ""
    if src:
        import re
        m = re.search(r"^SIDECAR_KEYS = \((.*?)\)$", src, re.M)
        chk("SIDECAR_KEYS = tools/h3's", SIDECAR_KEYS, tuple(re.findall(r'"([a-z0-9_]+)"', m.group(1))))
    for label, args, ok in (("cards-free, 19 W", ("TT_MODE=cards-free", "inactive", 19_000_000), True), ("30 W", ("TT_MODE=cards-free", "inactive", 30_000_000), False),
                            ("16.9 W", ("TT_MODE=cards-free", "inactive", 16_999_999), False), ("service active", ("TT_MODE=cards-free", "active", 19_000_000), False),
                            ("another mode", ("TT_MODE=ltx25", "inactive", 19_000_000), False), ("unreadable power", ("TT_MODE=cards-free", "inactive", None), False)):
        chk(f"admission: {label}", admission(*args).ok, ok)
    calls = []

    def runner(argv, env):
        calls.append((argv, env))
        return 0, "CLAIMED"
    c = CardClaim("/x/tt_claim.sh", "blackhole-host", 0, runner=runner)
    c.claim()
    chk("claim is recorded under this process' pid", calls[0][1]["TT_CLAIM_PID"], str(os.getpid()))
    chk("SELF-HELD is refused, not adopted", refused(lambda: CardClaim("/x", "blackhole-host", 0, runner=lambda a, e: (0, "SELF-HELD blackhole-host card0")).claim(), ClaimRefused), True)
    line = f"blackhole-host card0: agent={AGENT} arc=? since=2026-10-26T21:00:00Z pid={os.getpid()}"
    chk("live_proof: our pid, no STALE -> True; STALE -> False; another pid -> False", (live_proof(line, os.getpid()), live_proof(line + " [STALE]", os.getpid()), live_proof(line, 1)), (True, False, False))
    ev = []

    class Fake:
        def admit(self): ev.append("admit")
        def claim(self): ev.append("claim")
        def open(self): ev.append("open")
        def prep(self, j): return j["id"]
        def run(self, j, p):
            time.sleep(0.01)
            if j["id"] == "b":
                raise RuntimeError("boom")
            return dict(id=j["id"], ok=True)
        def close(self): ev.append("close"); raise RuntimeError("close failed")
        def release(self): ev.append("release")
    js = [parse_job({**base, "out": os.path.join(d, f"{n}.png")}) for n in "abc"]
    rows = run_server(Fake(), js)
    chk("lifecycle: a job error is one row; close failing does not skip release", ([r["ok"] for r in rows], ev), ([True, False, True], ["admit", "claim", "open", "close", "release"]))
    if fails:
        print(f"cardpics_serve.py selftest FAIL {len(fails)}")
        return 1
    print("cardpics_serve.py selftest PASS")
    return 0


def main(argv):
    if argv == ["--selftest"]:
        return selftest()
    a = parse(argv)
    return {"check": cmd_check, "serve": cmd_serve, "vaegate": cmd_vaegate, "session": cmd_session, "release-net": cmd_release_net}[a.cmd](a)


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except JobError as e:
        print(f"REFUSE {e}", file=sys.stderr)
        sys.exit(2)
