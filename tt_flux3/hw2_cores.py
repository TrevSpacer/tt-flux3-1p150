#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""hw2_cores.py -- rung M2 of h3-f3-hw2: the upsampler (prefill on the card + the B8 decode) and FLUX 3 at 2K with 6 refs co-resident on one P150, on the mesh the FLUX 3 engine opens.
Each side runs with the other's weights resident and the other's trace released, and each must give the bits it gives alone. A measurement rung: nothing here reaches the live path.

  python3 -I hw2_cores.py --selftest                                                                          numpy and fakes: the phase order, the drop, the gates, the digests
  PUP_CARD_RUN_APPROVED=1 hw2_run.sh cores <card 0|1> <max_s> --cache DIR --oracle DIR --job JSONL --out DIR --chunk C [--want-md5 MD5] [--tcap 2432] [--floor-mib 2048] [--model DIR]

One session: admit, open the FLUX 3 engine (no trace), adopt its mesh for the pup ops, load every pup weight (before any FLUX 3 trace exists), then
  Xpre  P0  drop  X0  P1  drop  X1
X = prefill a01, m07, m08 on the card, then one traced B8 decode over M2_ROWS at --tcap: md5 digests of the states, of each row's tokens and of each row's logits stream.
P = one FLUX 3 picture of the job's one line, written as p0.png / p1.png. drop = the engine releases its trace, and holds none after.
Gates: G-M2-PUP (X0 and X1 equal Xpre's digests), G-M2-PIC (p0 and p1 md5 equal --want-md5, the control's alone picture), G-M2-DRAM (the least free DRAM over every probe >= --floor-mib,
an unreadable probe fails, and no error names an allocation). Exit 0 PASS, 3 refused (nothing written), 5 FAIL or error (summary.json written).
"""
import gc
import hashlib
import json
import os
import re
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.dirname(HERE), os.path.join(TOOLS, "cardpics"), os.path.join(TOOLS, "flux3")]
import hw2_prefill as hp        # noqa: E402
import pup_batch as pb          # noqa: E402
import pup_card_real as real    # noqa: E402
import pup_card_small as pc     # noqa: E402
import pup_decode_ref as ref    # noqa: E402
import pup_free as free         # noqa: E402
import pup_real_ref as rr       # noqa: E402

CASES = hp.CASES
TCAP_M2 = pb.TCAP_M1
M2_ROWS = ("a01", "m07", "m08", "a01", "m07", "m08", "a01", "m07")
PUP_TRACE_BYTES = 64_000_000    # the B8 decode's trace, added to FLUX 3's own trace region
FLOOR_MIB = 2048
WANT_MD5 = "a9dd71fea702bbc0e233affd42508b4b"     # k6_s2614 at the control bf16_hifi4 (R-F3-SPEED-11, R-F3-SPEED-16)
F3_DIR = "./models/flux-3-image-klein"
SEQUENCE = ("Xpre", "P0", "drop", "X0", "P1", "drop", "X1")
JOB_SHAPE = dict(w=2048, h=1120, steps=16, refs=6)
ALLOC_RE = re.compile(r"alloc|out of memory", re.I)


class AdoptedPrefillOps(hp.TtnnPrefillOps):
    """The pup ops on a mesh someone else opened (pup_card_small.py:106-116 without the open). close() closes nothing: the engine's close stays the only close_mesh_device."""
    def __init__(self, ttnn, torch, dev):
        path = os.path.abspath(ttnn.__file__)
        if "/ttm-2610/" not in path:
            raise SystemExit(f"refusing: ttnn imported from {path}, not the side-by-side 0.81.1 install (ttm-2610)")
        self.t, self.torch, self.dev = ttnn, torch, dev
        self.kc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False)
        self.mem = ttnn.DRAM_MEMORY_CONFIG
        self.fmt = dict(fp32=ttnn.float32, bf16=ttnn.bfloat16, bfp8=ttnn.bfloat8_b)

    def close(self):
        return None


def state_digest(states):
    h = hashlib.md5()
    for n in sorted(states):
        h.update(n.encode())
        h.update(np.ascontiguousarray(states[n], dtype=np.float32).tobytes())
    return h.hexdigest()


def x_phase(o, c, matrix, small, embed_row, items, chunk, tcap, probe, traced=True, log=hp.say):
    """items {case: dict(x, pos3, first)}. -> dict(states {case: md5}, tokens [md5 per row], logits [md5 per row], price, timing, decode, error)."""
    out = dict(states={}, tokens=None, logits=None, price=None, timing={}, decode=None, error=None, mm="split")
    st, step = {}, None
    t0 = time.perf_counter()
    try:
        step = hp.PrefillStep(hp.prefill_ops(o, "split"), c, matrix, small, chunk)          # the prefill P1b gated (R-F3-HW2-4); the decode below keeps o
        for case in CASES:
            st[case], out["timing"][case] = step.run(items[case]["x"], items[case]["pos3"])
            out["states"][case] = state_digest(st[case])
            probe(f"prefill {case}")
    except Exception as e:
        traceback.print_exc()
        out["error"] = f"prefill {type(e).__name__}: {e}"
    finally:
        step = None
        gc.collect()
    if out["error"] is None:
        hs = [hashlib.md5() for _ in M2_ROWS]

        def sink(j, L, live_before):
            for r in range(len(M2_ROWS)):
                if live_before[r]:
                    hs[r].update(np.ascontiguousarray(L[r], dtype=np.float32).tobytes())
        run, info = hp.decode(o, c, matrix, small, embed_row, [items[k]["first"] for k in M2_ROWS], [(lambda s: lambda i, nm: s.get(f"state_{i}_{nm}"))(st[k]) for k in M2_ROWS],
                              tcap, free.MAX_NEW_TOKENS, sink=sink, traced=traced, log=log, probe=probe)
        out["decode"] = info
        if info["error"] or run is None:
            out["error"] = f"decode {info['error']}"
        else:
            out["tokens"] = [hashlib.md5(np.asarray(t, dtype=np.int64).tobytes()).hexdigest() for t in run["tokens"]]
            out["logits"] = [h.hexdigest() for h in hs]
            out["price"] = info.get("price")
            out["stopped"] = [str(s) for s in run["stopped"]]
    st.clear()
    gc.collect()
    out["wall_s"] = round(time.perf_counter() - t0, 2)
    return out


def m2_gates(phases, probes, want_md5, floor_mib, errors):
    """phases {name: dict}; probes [dict(label, free_mib | error)]. -> dict(pup, pic, dram), each with ok."""
    x = {k: phases.get(k) for k in ("Xpre", "X0", "X1")}
    keys = ("states", "tokens", "logits")
    whole = all(v is not None and not v.get("error") and all(v.get(f) for f in keys) for v in x.values())
    diff = [f"{k}.{f}" for k in ("X0", "X1") for f in keys if whole and x[k][f] != x["Xpre"][f]]
    pup = dict(ok=whole and not diff, differ=diff, x_errors={k: (v or {}).get("error") for k, v in x.items() if not v or v.get("error")})
    md5s = [(phases.get(k) or {}).get("md5") for k in ("P0", "P1")]
    pic = dict(ok=md5s[0] is not None and md5s[0] == md5s[1] == want_md5, p0=md5s[0], p1=md5s[1], want=want_md5)
    unread = [p.get("label") for p in probes if "error" in p or not isinstance(p.get("free_mib"), (int, float))]
    frees = [p["free_mib"] for p in probes if isinstance(p.get("free_mib"), (int, float))]
    min_free = min(frees) if frees else None
    texts = list(errors) + [str(v.get("error")) for v in phases.values() if isinstance(v, dict) and v.get("error")]
    alloc = [t for t in texts if ALLOC_RE.search(t)]
    dram = dict(ok=bool(probes) and not unread and min_free is not None and min_free >= floor_mib and not alloc, min_free_mib=min_free, floor_mib=floor_mib, unreadable=unread,
                alloc_errors=alloc, n_probes=len(probes))
    return dict(pup=pup, pic=pic, dram=dram)


def run_m2(be, make_ops, load_pup, xp, jobs, a, summary, dram, md5_of, log=hp.say):
    """The session. make_ops(mesh) -> ops; load_pup(o) -> matrix, every pup weight loaded; xp(o, matrix, probe) -> an X phase; jobs {"P0": job, "P1": job}; dram() -> one DRAM view.
    The engine's close runs in finally whatever happened. -> 0 PASS or 5 FAIL."""
    phases, probes, errors, done = summary["phases"], summary["probes"], [], []

    def probe(label):
        v = dict(dram())
        v["label"] = label
        probes.append(v)

    def note(name, row):
        phases[name if name != "drop" else f"drop{done.count('drop')}"] = row
        hp.write_summary(a.out, summary)
        log("PHASE " + json.dumps(dict(name=name, **{k: v for k, v in row.items() if k in ("error", "md5", "wall_s", "tracer_after")}), default=pb.jsonable))
    try:
        be.admit()
        be.open()
        assert be.engine.tracer is None, "the FLUX 3 engine holds a trace after open"
        probe("engine open")
        o = make_ops(be.engine.mesh)
        o.set_fidelity("HiFi4")
        summary["softplus"] = pc.gate_softplus(o)
        t0 = time.perf_counter()
        matrix = load_pup(o)
        summary["pup_load_s"] = round(time.perf_counter() - t0, 2)
        probe("pup weights loaded")
        for name in SEQUENCE:
            t0 = time.perf_counter()
            if name.startswith("X"):
                row = xp(o, matrix, probe)
            elif name.startswith("P"):
                job = jobs[name]
                be.run(job, be.prep(job))
                row = dict(md5=md5_of(job["out"]), out=job["out"])
                probe(f"picture {name}")
            else:
                be.engine._drop_trace()
                row = dict(tracer_after=be.engine.tracer is not None)
                assert be.engine.tracer is None, "the engine still holds a trace after _drop_trace"
            row["wall_s"] = round(time.perf_counter() - t0, 2)
            note(name, row)
            done.append(name)
    except Exception as e:
        traceback.print_exc()
        errors.append(f"{type(e).__name__}: {e}")
    finally:
        try:
            be.close()
            summary["closed"] = True
        except Exception as e:
            traceback.print_exc()
            errors.append(f"close {type(e).__name__}: {e}")
    g = m2_gates(phases, probes, a.want_md5, a.floor_mib, errors)
    verdict = dict(softplus=bool((summary.get("softplus") or {}).get("ok")), pup=g["pup"]["ok"], pic=g["pic"]["ok"], dram=g["dram"]["ok"], gates=g, errors=errors, done=done)
    verdict["pass"] = verdict["softplus"] and verdict["pup"] and verdict["pic"] and verdict["dram"] and not errors and tuple(done) == SEQUENCE
    summary["verdict"] = verdict
    summary["peak_rss_gb"] = real.peak_rss_gb()
    hp.write_summary(a.out, summary)
    log("VERDICT " + json.dumps(verdict, default=pb.jsonable))
    return 0 if verdict["pass"] else 5


def force_load(o, c, small, cache):
    """Every pup weight onto the card now (a CardStep at one tile reads them all through the memo), the step itself dropped. -> matrix."""
    matrix = pb.memo_matrix(lambda name: o.load(rr.cache_path(cache, name)))
    step = real.CardStep(o, c, matrix, small, real.TILE)
    del step
    gc.collect()
    return matrix


def md5_file(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def cmd_run(argv):
    import argparse
    p = argparse.ArgumentParser(prog="hw2_cores.py run")
    p.add_argument("--card", type=int, required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--oracle", required=True)
    p.add_argument("--job", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--chunk", type=int, required=True)
    p.add_argument("--want-md5", default=WANT_MD5)
    p.add_argument("--tcap", type=int, default=TCAP_M2)
    p.add_argument("--floor-mib", type=int, default=FLOOR_MIB)
    p.add_argument("--model", default=F3_DIR)
    a = p.parse_args(argv)

    def refuse(msg):
        print(f"REFUSED: {msg}")
        return 3
    bad = hp.card_refusal(a)
    if bad:
        return refuse(bad)
    if a.chunk not in hp.CHUNKS:
        return refuse(f"--chunk {a.chunk} is not one of {', '.join(str(C) for C in hp.CHUNKS)}")
    if a.tcap < real.TILE or real.tile_cap(a.tcap) != a.tcap:
        return refuse(f"--tcap {a.tcap} is not a whole number of {real.TILE}-row tiles")
    if a.floor_mib < 0:
        return refuse("--floor-mib must be at least 0")
    if not re.fullmatch(r"[0-9a-f]{32}", a.want_md5):
        return refuse("--want-md5 is not 32 lowercase hex digits")
    try:
        lines = [x for x in open(a.job).read().splitlines() if x.strip()]
        obj = json.loads(lines[0]) if len(lines) == 1 else None
    except (OSError, ValueError) as e:
        return refuse(f"--job {a.job}: {type(e).__name__}")
    if not isinstance(obj, dict):
        return refuse(f"--job {a.job} is not exactly one line holding a JSON object")
    shape = dict(w=obj.get("w"), h=obj.get("h"), steps=obj.get("steps"), refs=len(obj.get("refs") or []))
    if shape != JOB_SHAPE:
        return refuse(f"--job is {shape}, not the 2K 16-step 6-ref shape {JOB_SHAPE}")
    paths = {case: os.path.join(a.oracle, f"{case}.npz") for case in CASES}
    missing = [v for v in paths.values() if not os.path.isfile(v)]
    if missing:
        return refuse(f"missing {', '.join(missing)}")
    items = {}
    for case in CASES:
        z = np.load(paths[case])
        E, P = np.asarray(z["inputs_embeds"], dtype=np.float32), np.asarray(z["positions"], dtype=np.int64)
        N = len(E)
        own = free.capacity(N - 1, len(z["tokens"]), 0)
        if a.tcap < own:
            return refuse(f"--tcap {a.tcap} is below {case}'s own cache size {own}")
        items[case] = dict(x=E[:N - 1], pos3=P[:, :N - 1], first=hp.firsts_of(E, P), own_tcap=own)
    import cardpics_serve as serve
    try:
        jobs = {name: serve.parse_job(dict(obj, out=os.path.join(os.path.abspath(a.out), f"{name.lower()}.png"))) for name in ("P0", "P1")}
    except serve.JobError as e:
        return refuse(f"--job: {e}")
    os.makedirs(a.out, exist_ok=True)
    c = ref.Cfg()
    summary = dict(tool="hw2_cores.py", rung="M2", card=a.card, chunk=a.chunk, tcap=a.tcap, rows=list(M2_ROWS), floor_mib=a.floor_mib, want_md5=a.want_md5, model=a.model,
                   job=obj, own_tcap={k: v["own_tcap"] for k, v in items.items()}, pup_trace_bytes=PUP_TRACE_BYTES, fidelity="HiFi4", f3_precision="control (CardBackend.precision)",
                   phases={}, probes=[], verdict=None)
    ck = rr.Checkpoint()
    table = free.embed_table(ck)
    embed_row = lambda t: rr.bf16_bytes_to_f32(table[t])   # noqa: E731
    import torch
    import ttnn
    import h3_cardpics_r1 as r1
    ns = argparse.Namespace(card=a.card, host="blackhole-host", agent="f3pup-hw2-cores", claim_script=serve.CLAIM_SCRIPT, settle=False, model_key=serve.F3_MODEL, precision=None, trace_cache=0,
                            model=a.model, text_nt=16, text_memo=0, trace_region=serve.MODELS[serve.F3_MODEL]["trace_region"] + PUP_TRACE_BYTES, vae_attn="default")
    summary["trace_region"] = ns.trace_region
    be = serve.CardBackend(ns, hp.say)
    return run_m2(be, lambda mesh: AdoptedPrefillOps(ttnn, torch, mesh), lambda o: force_load(o, c, ck.fp32, a.cache),
                  lambda o, matrix, probe: x_phase(o, c, matrix, ck.fp32, embed_row, items, a.chunk, a.tcap, probe),
                  jobs, a, summary, lambda: r1.dram_view(ttnn, be.engine.mesh), md5_file)


def selftest():
    import argparse
    import inspect
    import tempfile
    import types
    fails = []

    def chk(label, ok, note=""):
        print(f"  {'PASS' if ok else 'FAIL'}  {label} {note}")
        if not ok:
            fails.append(label)

    class Engine:
        def __init__(self, calls, leave):
            self.calls, self.leave, self.tracer, self.mesh = calls, leave, None, "mesh"

        def _drop_trace(self):
            self.calls.append("drop")
            self.tracer = "left" if self.leave else None

    class Backend:
        def __init__(self, calls, leave=False):
            self.calls, self.leave, self.engine = calls, leave, None

        def admit(self):
            self.calls.append("admit")

        def open(self):
            self.calls.append("open")
            self.engine = Engine(self.calls, self.leave)

        def prep(self, j):
            return j["id"]

        def run(self, j, prepped):
            self.calls.append(j["id"].upper())
            open(j["out"], "wb").write(b"picture")
            self.engine.tracer = "f3"
            return dict(id=j["id"])

        def close(self):
            self.calls.append("close")
    class NpOps(hp.NpPrefillOps):
        def set_fidelity(self, name):
            self.fidelity = name
    pic_md5 = hashlib.md5(b"picture").hexdigest()
    digest = dict(states=dict(a01="s"), tokens=["t"] * 8, logits=["l"] * 8, error=None)

    def session(d, name, leave=False, raise_in=None, frees=(4000.0,), want=pic_md5, bend=None):
        calls = []
        out = os.path.join(d, name)
        os.makedirs(out)
        a = argparse.Namespace(out=out, want_md5=want, floor_mib=FLOOR_MIB)
        summ = dict(phases={}, probes=[], verdict=None)
        free_it = iter(list(frees) * 100)
        xs = iter(("Xpre", "X0", "X1"))

        def xp(o, matrix, probe):
            nm = next(xs)
            calls.append(nm)
            if nm == raise_in:
                raise RuntimeError(f"boom in {nm}")
            probe(f"prefill {nm}")
            row = json.loads(json.dumps(digest))
            if bend and nm == bend[0]:
                row[bend[1]] = ["bent"] * 8
            return row
        jobs = {k: dict(id=k.lower(), out=os.path.join(out, f"{k.lower()}.png")) for k in ("P0", "P1")}
        rc = run_m2(Backend(calls, leave), lambda mesh: NpOps(), lambda o: calls.append("load") or "matrix", xp, jobs, a, summ,
                    lambda: dict(free_mib=next(free_it)), md5_file, log=lambda s: None)
        return rc, calls, summ
    with tempfile.TemporaryDirectory() as d:
        rc, calls, summ = session(d, "ok")
        rc_x, calls_x, summ_x = session(d, "raise", raise_in="X0")
        chk("1. the order is admit, open, load, Xpre, P0, drop, X0, P1, drop, X1, close, and PASS; an exception in X0 still closes (and fails)",
            rc == 0 and calls == ["admit", "open", "load", "Xpre", "P0", "drop", "X0", "P1", "drop", "X1", "close"] and summ["closed"]
            and rc_x == 5 and calls_x[-1] == "close" and "X1" not in calls_x and not summ_x["verdict"]["pass"], f"{calls} | {calls_x}")
        rc_l, calls_l, summ_l = session(d, "leave", leave=True)
        chk("2. red: a drop that leaves a tracer fails the assert, no X phase runs after it, and the verdict fails",
            rc_l == 5 and "X0" not in calls_l and calls_l[-1] == "close" and any("still holds a trace" in e for e in summ_l["verdict"]["errors"]), f"{calls_l}")
        rc_b, _, summ_b = session(d, "bent", bend=("X1", "logits"))
        rc_w, _, summ_w = session(d, "wrong", want="0" * 32)
        rc_f, _, summ_f = session(d, "low", frees=(4000.0, 2047.0))
        g_unread = m2_gates(summ["phases"], summ["probes"] + [dict(label="x", error="RuntimeError()")], pic_md5, FLOOR_MIB, [])
        g_alloc = m2_gates(summ["phases"], summ["probes"], pic_md5, FLOOR_MIB, ["RuntimeError: Out of Memory: Not enough space to allocate 1 B DRAM buffer"])
        chk("3. gate reds: one changed logits digest fails G-M2-PUP; a wrong md5 fails G-M2-PIC; a min free of 2047 fails G-M2-DRAM, as do an unreadable probe and an allocation error",
            summ["verdict"]["pup"] and summ["verdict"]["pic"] and summ["verdict"]["dram"]
            and rc_b == 5 and not summ_b["verdict"]["pup"] and summ_b["verdict"]["gates"]["pup"]["differ"] == ["X1.logits"] and summ_b["verdict"]["pic"]
            and rc_w == 5 and not summ_w["verdict"]["pic"] and summ_w["verdict"]["pup"]
            and rc_f == 5 and not summ_f["verdict"]["dram"] and summ_f["verdict"]["gates"]["dram"]["min_free_mib"] == 2047.0
            and not g_unread["dram"]["ok"] and g_unread["dram"]["unreadable"] == ["x"] and not g_alloc["dram"]["ok"])
    # 4. x_phase on numpy, the small model
    o = hp.NpPrefillOps()
    c = ref.small_config()
    w = ref.random_weights(c, 0)
    W = rr.DictWeights(w)
    emb = w[rr.EMBED]
    items = {}
    for k, case in enumerate(CASES):
        N = (12, 9, 14)[k]
        E = emb[np.random.default_rng(50 + k).integers(0, c.vocab, size=N)].astype(np.float32)
        P = np.stack([np.arange(N)] * 3).astype(np.int64)
        items[case] = dict(x=E[:N - 1], pos3=P[:, :N - 1], first=hp.firsts_of(E, P))
    matrix = pb.memo_matrix(lambda nm: o.put(W.matrix(nm)))
    seen = []
    xa, xb = (x_phase(o, c, matrix, W.small, lambda t: emb[int(t)], items, 4, 64, lambda s: seen.append(s), traced=False, log=lambda s: None) for _ in range(2))
    bent = dict(items, m07=dict(items["m07"], x=items["m07"]["x"] * np.float32(1.001)))
    xc = x_phase(o, c, matrix, W.small, lambda t: emb[int(t)], bent, 4, 64, lambda s: None, traced=False, log=lambda s: None)
    same = all(xa[f] == xb[f] for f in ("states", "tokens", "logits"))
    chk("4. x_phase twice on numpy gives equal digests (states, tokens, logits); red: m07's x x 1.001 changes m07's state digest and its rows' logits; probes after each prefill and the build",
        xa["error"] is None and same and len(xa["tokens"]) == 8 and xc["states"]["m07"] != xa["states"]["m07"] and xc["states"]["a01"] == xa["states"]["a01"]
        and xc["logits"][1] != xa["logits"][1] and xc["logits"][0] == xa["logits"][0] and seen[:4] == ["prefill a01", "prefill m07", "prefill m08", "decode built"],
        f"{xa['error']} {seen[:4]}")
    # 5. the adopted ops close nothing
    closed = []
    fake = types.SimpleNamespace(__file__="/fake/ttnn/__init__.py", init_device_compute_kernel_config=lambda *x, **k: "kc", MathFidelity=types.SimpleNamespace(HiFi4="HiFi4"),
                                 DRAM_MEMORY_CONFIG="dram", float32="f32", bfloat16="bf16", bfloat8_b="bfp8", close_mesh_device=lambda dev: closed.append(dev))
    ad = AdoptedPrefillOps(fake, None, types.SimpleNamespace(arch=lambda: "bh"))
    ad.close()
    src = inspect.getsource(AdoptedPrefillOps.close) + inspect.getsource(AdoptedPrefillOps.__init__)
    refused = False
    try:
        AdoptedPrefillOps(types.SimpleNamespace(**dict(vars(fake), __file__="/usr/lib/ttnn/__init__.py")), None, types.SimpleNamespace(arch=lambda: "bh"))
    except SystemExit:
        refused = True
    chk("5. AdoptedPrefillOps.close is a no-op (no close_mesh_device or open_mesh_device in its methods; a fake's close is never called) and a ttnn outside ttm-2610 is refused",
        not closed and "close_mesh_device" not in src and "open_mesh_device" not in src and ad.kc == "kc" and refused)
    if fails:
        print(f"hw2_cores.py selftest FAIL {len(fails)}")
        return 1
    print("hw2_cores.py selftest PASS")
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
