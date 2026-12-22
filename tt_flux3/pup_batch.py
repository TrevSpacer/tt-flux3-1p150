#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""pup_batch.py -- the upsampler's text decode, B prompts at a time on one P150 (rung M1 of h3-f3-hw): CardStep's ops through a batch-axis proxy, lockstep to the longest row, gated bit-equal to today's single-prompt card decode (R-F3-PUP-13, eye-approved in R-F3-PUP-16). A rung, not a deployment: nothing here is reached by the live path.

  python3 -I pup_batch.py --selftest                                                                         numpy only: the small model, every row against its own single-prompt chain
  PUP_CARD_RUN_APPROVED=1 pup_batch_run.sh <card 0|1> <max_s> --cache DIR --refs DIR --oracle DIR --free DIR --out DIR [--bs 2,4,8,16,32] [--tcap 2432] [--cases a01,m07,m08] [--max-new N]      blackhole-host, through the runner, which holds the claim

Phases, one card session, each with its own BatchStep and trace:
  G0   gate, per case: B=1 at the case's own cache size. Tokens equal, logits ndiff 0 and the stop reason equal to free/card_<case>.npz.
  G1   reported: B=1 at --tcap for each case whose own cache size differs, against the same reference. Each --tcap B=1 run is saved as b1_<case>_t<tcap>.npz, the reference of G2.
  G2   reported, per B: rows cases[i % n] at --tcap, each against its case's B=1 run at --tcap. Price per caption (D8) from the lockstep timers.
  G3   gate: B3 (8 when listed, else the largest B) with the rows rotated by one. Every row bit-equal to the B3 run's first row of the same case.
  red  gate: in the smallest-B phase, row 0 against the reference of cases[1] is not token-equal.
PASS = G-SOFTPLUS ok and every G0 and G3 and red, with no error in a G0, B3 or G3 phase. Exit 0 PASS, 5 FAIL, 3 refused, 2 usage.
Frozen rows (stopped by EOS, the cache or --max-new) keep their inputs and write no cache row; their GDN state still advances on the repeated input, and their logits are never read.
"""
import gc
import json
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import pup_card_real as real    # noqa: E402
import pup_card_small as pc     # noqa: E402
import pup_decode_ref as ref    # noqa: E402
import pup_free as free         # noqa: E402
import pup_gate as gate         # noqa: E402
import pup_real_ref as rr       # noqa: E402

TCAP_M1 = 2432                  # the largest own cache size of the three cases: a01 1216, m07 2016, m08 2432 (free/card_<case>.npz meta)
BS_DEFAULT = (2, 4, 8, 16, 32)
B_MAX = 32                      # one full tile of rows: past it the weight read stops being shared for free
CASES_DEFAULT = ("a01", "m07", "m08")
B3_PREFERRED = 8


class BatchOps:
    """CardStep's backend with the batch axis made B: every reshape in the step names the batch as a leading 1 (pup_card_real.py gdn and attn), and this turns it into B. Every other op passes through."""
    def __init__(self, o, b):
        self._o, self.b = o, b

    def __getattr__(self, name):
        return getattr(self._o, name)

    def reshape(self, a, shape):
        if shape[0] != 1:
            raise ValueError(f"reshape {tuple(shape)}: the batch axis must be a leading 1")
        return self._o.reshape(a, (self.b,) + tuple(shape[1:]))


def memo_matrix(load):
    """matrix(name) for every BatchStep of one session: each weight is loaded once and shared."""
    cache = {}

    def get(name):
        if name not in cache:
            cache[name] = load(name)
        return cache[name]
    return get


class BatchStep(real.CardStep):
    """CardStep at B rows: the weights and small constants are CardStep's own, at batch 1, broadcast over the rows; the state and the per-token inputs are B rows."""
    def __init__(self, o, c, matrix, small, tcap, b):
        super().__init__(BatchOps(o, b), c, matrix, small, tcap)
        self.b = b
        o = self.o
        for i, t in enumerate(c.layer_types):
            if t == "linear_attention":
                self.layers[i] = dict(conv=[o.put(np.zeros((b, c.C))) for _ in range(c.K - 1)], S=o.put(np.zeros((b, c.Nv, c.kd, c.vd))))
            else:
                self.layers[i] = dict(K=o.put(np.zeros((b, c.Nkv, tcap, c.hd))), V=o.put(np.zeros((b, c.Nkv, tcap, c.hd))))
        self.in_h = o.put(np.zeros((b, c.D)))
        self.in_cos, self.in_sin = o.put(np.zeros((b, 1, self.r))), o.put(np.zeros((b, 1, self.r)))
        self.in_e, self.in_m = o.put(np.zeros((b, 1, tcap, 1))), o.put(np.zeros((b, 1, tcap, 1)))

    def load_state(self, get):
        raise TypeError("BatchStep: use load_rows / set_rows")

    def set_inputs(self, x, pos3, row):
        raise TypeError("BatchStep: use load_rows / set_rows")

    def load_rows(self, gets):
        """Each row's state after its CPU prefill. gets[r](layer, name) -> array or None, as CardStep.load_state; at b=1 this writes the arrays load_state writes."""
        c, o, b = self.c, self.o, self.b
        assert len(gets) == b, (len(gets), b)
        for i, t in enumerate(c.layer_types):
            st = self.layers[i]
            if t == "linear_attention":
                convs = [g(i, "conv") for g in gets]
                states = [g(i, "S") for g in gets]
                for j in range(c.K - 1):
                    o.write(st["conv"][j], np.stack([cv[j].reshape(-1) if cv is not None else np.zeros(c.C, dtype=np.float32) for cv in convs]))
                o.write(st["S"], np.stack([s if s is not None else np.zeros((c.Nv, c.kd, c.vd), dtype=np.float32) for s in states]))
            else:
                for name in ("K", "V"):
                    full = np.zeros((b, c.Nkv, self.tcap, c.hd), dtype=np.float32)
                    for r, g in enumerate(gets):
                        a = g(i, name)
                        if a is not None and len(a):
                            full[r, :, :len(a)] = a.swapaxes(0, 1)
                    o.write(st[name], full)

    def set_rows(self, xs, pos3s, rows, live):
        """Every row's inputs for one step. A live row writes its cache row; a frozen row writes none and keeps reading up to its last row."""
        o, c, b = self.o, self.c, self.b
        cos, sin = [], []
        for pos3 in pos3s:
            cs, sn = ref.rope_tables(c, tuple(int(v) for v in pos3), np.float32)
            cos.append(cs.reshape(1, -1))
            sin.append(sn.reshape(1, -1))
        e = np.zeros((b, 1, self.tcap, 1), dtype=np.float32)
        m = np.zeros_like(e)
        for r in range(b):
            m[r, 0, :rows[r] + 1, 0] = 1.0
            if live[r]:
                e[r, 0, rows[r], 0] = 1.0
        o.write(self.in_h, np.stack([np.asarray(x, dtype=np.float32).reshape(-1) for x in xs]))
        o.write(self.in_cos, np.stack(cos))
        o.write(self.in_sin, np.stack(sin))
        o.write(self.in_e, e)
        o.write(self.in_m, m)


class RowCompare:
    """One row's logits against a reference chain, token by token, so no row's logits need be held."""
    def __init__(self, ref_tokens, ref_logits):
        self.ref_tokens, self.ref_logits = ref_tokens, ref_logits
        self.ndiff, self.first_diff, self.max_abs = 0, None, 0.0

    def add(self, j, row):
        if j >= len(self.ref_logits):
            return
        want = np.asarray(self.ref_logits[j], dtype=np.float32)
        if not np.array_equal(row, want):
            self.ndiff += int(np.count_nonzero(row != want))
            self.first_diff = j if self.first_diff is None else self.first_diff
            self.max_abs = max(self.max_abs, float(np.max(np.abs(row.astype(np.float64) - want))))

    def result(self, tokens, stopped=None, ref_stopped=None):
        tokens = [int(t) for t in tokens]
        return dict(tokens_equal=tokens == [int(t) for t in self.ref_tokens], n=len(tokens), ref_n=len(self.ref_tokens), ndiff=self.ndiff, first_diff=self.first_diff, max_abs=self.max_abs,
                    stopped_equal=None if ref_stopped is None else stopped == ref_stopped)


def compare_row(tokens, logits, ref_tokens, ref_logits, stopped=None, ref_stopped=None):
    rc = RowCompare(ref_tokens, ref_logits)
    for j, row in enumerate(logits):
        rc.add(j, np.asarray(row, dtype=np.float32))
    return rc.result(tokens, stopped, ref_stopped)


def bit_equal(cmp):
    return bool(cmp) and cmp["tokens_equal"] and cmp["ndiff"] == 0 and cmp["stopped_equal"] is not False


def batch_loop(step, o, firsts, embed_row, advance, max_new=free.MAX_NEW_TOKENS, eos=free.EOS, prepare=None, sink=None, progress=None):
    """Greedy generation from each row's last prefill token, every row in lockstep until the last one stops; free.free_loop per row. firsts[r] = dict(x, pos, row0, next_pos).
    sink(j, logits [b, vocab] fp32, live before this step) sees every step's logits; prepare(), if given, runs ahead of step 1, out of the clock: the trace capture.
    -> dict(tokens [per row], stopped [per row], device_ms, read_ms, pick_ms, live [rows per step], steps)."""
    b = step.b
    x = [f["x"] for f in firsts]
    pos = [tuple(f["pos"]) for f in firsts]
    row = [int(f["row0"]) for f in firsts]
    live = [True] * b
    tokens, stopped = [[] for _ in range(b)], [None] * b
    dev, read, pick, n_live = [], [], [], []
    j = 0
    while True:
        for r in range(b):
            if live[r] and firsts[r]["row0"] + j >= step.tcap:
                live[r], stopped[r] = False, "tcap"
        if not any(live):
            break
        if j == 1 and prepare:
            prepare()
        live_before = list(live)
        t0 = time.perf_counter()
        step.set_rows(x, pos, row, live)
        lm = advance(j)
        o.sync()
        t1 = time.perf_counter()
        L = np.asarray(o.get(lm), dtype=np.float32).reshape(b, -1)
        t2 = time.perf_counter()
        ids = np.argmax(L, axis=1)                  # the first of a tie, as free.top_two
        for r in range(b):
            if not live[r]:
                continue
            tok = int(ids[r])
            tokens[r].append(tok)
            if tok in eos:
                live[r], stopped[r] = False, "eos"
                continue
            x[r] = embed_row(tok)
            v = firsts[r]["next_pos"] + j
            pos[r] = (v, v, v)
            row[r] = firsts[r]["row0"] + j + 1
            if len(tokens[r]) >= max_new:
                live[r], stopped[r] = False, "max_new"
        t3 = time.perf_counter()
        dev.append((t1 - t0) * 1e3)
        read.append((t2 - t1) * 1e3)
        pick.append((t3 - t2) * 1e3)
        n_live.append(sum(live_before))
        if sink:
            sink(j, L, live_before)
        if progress and (j < 4 or j % 64 == 0):
            progress(j, n_live[-1], dev[-1], read[-1])
        j += 1
    return dict(tokens=[np.array(t, dtype=np.int64) for t in tokens], stopped=stopped, device_ms=np.array(dev), read_ms=np.array(read), pick_ms=np.array(pick), live=n_live, steps=len(dev))


def price(run, b):
    """D8: card seconds per caption at B rows, from the medians over steps >= 1 (step 0 is eager and, at a new shape, a compile). None below 2 timed steps."""
    dev, read, pick = (np.asarray(run[k], dtype=np.float64) for k in ("device_ms", "read_ms", "pick_ms"))
    if len(dev) < 2:
        return None
    steps = int(run["steps"])
    per_step_ms = float(np.median(dev[1:]) + np.median(read[1:]) + np.median(pick[1:]))
    price_s = steps * per_step_ms / 1000.0 / b
    n_tokens = sum(len(t) for t in run["tokens"])
    return dict(steps=steps, device_ms=real.stats(dev[1:]), read_ms=real.stats(read[1:]), pick_ms=real.stats(pick[1:]), device_ms_token0=round(float(dev[0]), 2),
                clock_s=round(float(dev.sum() + read.sum() + pick.sum()) / 1000.0, 3), price_s=round(price_s, 4),
                captions_per_card_hour=round(3600.0 / price_s, 1) if price_s > 0 else None, lockstep_eff=round(n_tokens / (steps * b), 4))


def parse_bs(s):
    """'2,4,8' -> [2, 4, 8]: whole numbers, unique, in order, each 1..B_MAX. Anything else raises ValueError."""
    out = []
    for part in str(s).split(","):
        b = int(part)
        if not 1 <= b <= B_MAX:
            raise ValueError(f"B {b} is outside 1..{B_MAX}")
        if b in out:
            raise ValueError(f"B {b} is listed twice")
        out.append(b)
    return out


def b3_of(bs):
    return B3_PREFERRED if B3_PREFERRED in bs else max(bs)


def jsonable(v):
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    raise TypeError(f"{type(v).__name__} is not JSON")


def save_tokens(path, run):
    """A G2/G3 phase's tokens [b, steps], padded with -1, and each row's stop reason."""
    pad = np.full((len(run["tokens"]), run["steps"]), -1, dtype=np.int64)
    for r, t in enumerate(run["tokens"]):
        pad[r, :len(t)] = t
    np.savez(path, tokens=pad, stopped=np.array([str(s) for s in run["stopped"]]), live=np.array(run["live"], dtype=np.int64))


def load_free(path):
    z = np.load(path)
    return dict(tokens=z["tokens"], logits=np.load(path + ".logits.npy", mmap_mode="r"), stopped=str(z["stopped"]), meta=json.loads(str(z["meta"])))


def cmd_run(argv):
    import argparse
    p = argparse.ArgumentParser(prog="pup_batch.py run")
    p.add_argument("--card", type=int, required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--refs", required=True)
    p.add_argument("--oracle", required=True)
    p.add_argument("--free", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--bs", default=",".join(str(b) for b in BS_DEFAULT))
    p.add_argument("--tcap", type=int, default=TCAP_M1)
    p.add_argument("--cases", default=",".join(CASES_DEFAULT))
    p.add_argument("--max-new", type=int, default=free.MAX_NEW_TOKENS)
    a = p.parse_args(argv)
    if os.environ.get("PUP_CARD_RUN_APPROVED") != "1":
        print("REFUSED: PUP_CARD_RUN_APPROVED is not 1.")
        return 3
    if os.environ.get("TT_VISIBLE_DEVICES") != str(a.card):
        print(f"REFUSED: TT_VISIBLE_DEVICES is {os.environ.get('TT_VISIBLE_DEVICES')!r}, not {a.card}")
        return 3
    if os.path.exists(a.out) and (not os.path.isdir(a.out) or os.listdir(a.out)):
        print(f"REFUSED: --out {a.out} is in use; a re-run takes a new directory")
        return 3
    try:
        bs = parse_bs(a.bs)
    except ValueError as e:
        print(f"REFUSED: --bs: {e}")
        return 3
    cases = [s.strip() for s in a.cases.split(",") if s.strip()]
    if len(cases) < 2 or len(set(cases)) != len(cases) or not all(s.replace("_", "").isalnum() and s.isascii() for s in cases):
        print("REFUSED: --cases needs two or more distinct names of letters, digits and _ (the red control compares two cases)")
        return 3
    if a.max_new < 1 or a.tcap < real.TILE or real.tile_cap(a.tcap) != a.tcap:
        print(f"REFUSED: --max-new must be at least 1 and --tcap a whole number of {real.TILE}-row tiles")
        return 3
    paths = {}
    for case in cases:
        paths[case] = dict(ref=os.path.join(a.refs, f"ref_{case}_bfp8.npz"), oracle=os.path.join(a.oracle, f"{case}.npz"), free=os.path.join(a.free, f"card_{case}.npz"))
        missing = [v for v in (*paths[case].values(), paths[case]["free"] + ".logits.npy") if not os.path.isfile(v)]
        if missing:
            print(f"REFUSED: missing {', '.join(missing)}")
            return 3
    # CPU work, before the device opens: every case's prefill state and first token, its reference chain, the embedding table
    c, firsts, getters, own, frees = None, {}, {}, {}, {}
    for case in cases:
        c, state, first_x, first_pos, next_pos, prefill_cpu, _stock_len, tcap = free.prepare_case(argparse.Namespace(ref=paths[case]["ref"], oracle=a.oracle, case=case, budget=0))
        frees[case] = load_free(paths[case]["free"])
        if frees[case]["meta"].get("tcap") != tcap:
            print(f"REFUSED: {case}'s own cache size is {tcap}, its reference ran at {frees[case]['meta'].get('tcap')}")
            return 3
        if a.tcap < tcap:
            print(f"REFUSED: --tcap {a.tcap} is below {case}'s own cache size {tcap}")
            return 3
        firsts[case] = dict(x=first_x, pos=tuple(int(v) for v in first_pos), row0=prefill_cpu, next_pos=next_pos)
        getters[case] = (lambda st: lambda i, name: st.get(f"state_{i}_{name}"))(state)
        own[case] = tcap
    os.makedirs(a.out, exist_ok=True)
    summary = dict(tool="pup_batch.py", card=a.card, tcap=a.tcap, bs=bs, b3=b3_of(bs), cases=cases, own_tcap=own, max_new=a.max_new, fidelity="HiFi4", phases=[], verdict=None)
    ck = rr.Checkpoint()
    table = free.embed_table(ck)
    embed_row = lambda t: rr.bf16_bytes_to_f32(table[t])   # noqa: E731
    t0 = time.perf_counter()
    o = real.TtnnRealOps(card_trace_bytes=real.TRACE_REGION)
    summary["open_s"] = round(time.perf_counter() - t0, 2)
    try:
        o.set_fidelity("HiFi4")
        summary["softplus"] = pc.gate_softplus(o)
        matrix = memo_matrix(lambda name: o.load(rr.cache_path(a.cache, name)))
        return run_phases(o, c, matrix, ck.fp32, embed_row, dict(firsts=firsts, getters=getters, own=own, frees=frees), a, cases, bs, summary, traced=True)
    finally:
        o.close()


def run_phases(o, c, matrix, small, embed_row, prep, a, cases, bs, summary, traced=True):
    """The card job once the device is open: G0, G1, then G2 per B with G3 right after the B3 phase, so an abort at a larger B cannot cost the gate. Each phase is written to summary.json as it ends, then the verdict.
    prep = dict(firsts, getters, own, frees), each per case; a carries card, tcap, max_new and out. traced=False steps every token eagerly: selftest check 15's numpy dry run. -> 0 PASS or 5 FAIL."""
    firsts, getters, own, frees = prep["firsts"], prep["getters"], prep["own"], prep["frees"]
    b3 = b3_of(bs)

    def write_summary():
        tmp = os.path.join(a.out, "summary.json.tmp")
        with open(tmp, "w") as f:
            json.dump(summary, f, indent=1, default=jsonable)
        os.replace(tmp, os.path.join(a.out, "summary.json"))

    def run_phase(label, rows, tcap, refs, keep=(), extra=()):
        """One BatchStep, one trace, one lockstep run. refs[r] = dict(tokens, logits, stopped) or None. -> (row, kept logits {row: [n, vocab]}, run or None)."""
        b = len(rows)
        out = dict(label=label, b=b, tcap=tcap, cases=list(rows), error=None, aborted=False)
        box = dict(step=None, tid=None, lm=None, capturing=False)
        kept = {r: [] for r in keep}
        run = None
        t_wall = time.perf_counter()
        try:
            t1 = time.perf_counter()
            box["step"] = BatchStep(o, c, matrix, small, tcap, b)
            o.sync()
            out["build_s"] = round(time.perf_counter() - t1, 2)
            out["dram_gb_after_build"] = o.dram_gb() if traced else None
            box["step"].load_rows([getters[k] for k in rows])
            comps = [RowCompare(rf["tokens"], rf["logits"]) if rf else None for rf in refs]

            def prepare():
                t2 = time.perf_counter()
                box["capturing"] = True
                box["tid"] = o.t.begin_trace_capture(o.dev, cq_id=0)
                box["lm"] = box["step"].step()
                o.t.end_trace_capture(o.dev, box["tid"], cq_id=0)
                box["capturing"] = False
                out["capture_s"] = round(time.perf_counter() - t2, 2)
                out["trace_gb"] = o.trace_gb()

            def advance(j):
                if j == 0 or not traced:
                    return box["step"].step()
                o.t.execute_trace(o.dev, box["tid"], cq_id=0, blocking=False)
                return box["lm"]

            def sink(j, L, live_before):
                for r in range(b):
                    if live_before[r]:
                        if comps[r]:
                            comps[r].add(j, L[r])
                        if r in kept:
                            kept[r].append(L[r].copy())
                for r, rc in extra:
                    if live_before[r]:
                        rc.add(j, L[r])

            def progress(j, n_live, d, rd):
                print(f"{label} step {j} live {n_live} device {d:.2f} ms read {rd:.1f} ms", flush=True)
            run = batch_loop(box["step"], o, [firsts[k] for k in rows], embed_row, advance, max_new=a.max_new, prepare=prepare if traced else None, sink=sink, progress=progress)
            out["rows"] = [dict(case=rows[r], tokens=len(run["tokens"][r]), stopped=run["stopped"][r],
                                compare=comps[r].result(run["tokens"][r], run["stopped"][r], refs[r]["stopped"]) if comps[r] else None) for r in range(b)]
            out["price"] = price(run, b)
        except Exception as e:     # D11; never bare: timeout's SIGINT must reach o.close()
            traceback.print_exc()
            out["error"] = f"{type(e).__name__}: {e}"
            out["aborted"] = box["capturing"]
        finally:
            if box["tid"] is not None:
                try:
                    o.t.release_trace(o.dev, box["tid"])
                except Exception as e:
                    traceback.print_exc()
                    out["error"] = (out["error"] + "; " if out["error"] else "") + f"release_trace {type(e).__name__}: {e}"
                    out["aborted"] = True
            box.clear()                                                                        # D10, H3: the dead state goes before the next phase builds
            gc.collect()
            out["wall_s"] = round(time.perf_counter() - t_wall, 2)
        return out, {r: np.stack(v) for r, v in kept.items() if v}, run

    def record(row, gate_name, ok=None):
        row["gate"], row["ok"] = gate_name, ok
        summary["phases"].append(row)
        write_summary()
        print("ROW " + json.dumps(row, default=jsonable), flush=True)
        return not row["aborted"]

    go = True
    ref_tcap = {}

    def save_b1(case, run, kept):
        ref_tcap[case] = dict(tokens=run["tokens"][0], logits=kept[0], stopped=run["stopped"][0])
        free.save_run(os.path.join(a.out, f"b1_{case}_t{a.tcap}.npz"), dict(tokens=run["tokens"][0], logits=kept[0], device_ms=run["device_ms"], read_ms=run["read_ms"], pick_ms=run["pick_ms"], stopped=run["stopped"][0]),
                      case=case, tcap=a.tcap, b=1, backend=f"card {a.card}" if traced else "numpy", fidelity="HiFi4")
    for case in cases:                                                                          # G0
        if not go:
            break
        keep = (0,) if own[case] == a.tcap else ()
        row, kept, run = run_phase(f"G0 {case}", [case], own[case], [frees[case]], keep)
        cmp = row.get("rows", [{}])[0].get("compare") if not row["error"] else None
        go = record(row, "G0", bit_equal(cmp) and not row["error"])
        if keep and run is not None and 0 in kept:
            save_b1(case, run, kept)
    for case in cases:                                                                          # G1
        if not go or own[case] == a.tcap:
            continue
        row, kept, run = run_phase(f"G1 {case}", [case], a.tcap, [frees[case]], (0,))
        go = record(row, "G1")
        if run is not None and 0 in kept:
            save_b1(case, run, kept)
    red, g3_ok = None, False
    for b in bs:                                                                                # G2; B3, then G3 at once
        if not go:
            break
        rows = [cases[i % len(cases)] for i in range(b)]
        keep = tuple(rows.index(k) for k in dict.fromkeys(rows)) if b == b3 else ()
        extra = [(0, RowCompare(ref_tcap[cases[1]]["tokens"], ref_tcap[cases[1]]["logits"]))] if b == min(bs) and cases[1] in ref_tcap else []
        row, kept, run = run_phase(f"G2 B{b}", rows, a.tcap, [ref_tcap.get(k) for k in rows], keep, extra)
        if extra and run is not None:
            red = extra[0][1].result(run["tokens"][0])
            row["red"] = dict(row0=cases[0], against=cases[1], tokens_equal=red["tokens_equal"], ok=not red["tokens_equal"])
        kept_b3 = {}
        if run is not None:
            save_tokens(os.path.join(a.out, f"b{b}.npz"), run)
            kept_b3 = {rows[r]: dict(tokens=run["tokens"][r], logits=lg, stopped=run["stopped"][r]) for r, lg in kept.items()}
        go = record(row, "B3" if b == b3 else "G2")
        if go and b == b3 and len(kept_b3) == len(dict.fromkeys(rows)):                         # G3: the B3 rows rotated by one
            rot = rows[1:] + rows[:1]
            row, _, run = run_phase(f"G3 B{b3} rotated", rot, a.tcap, [kept_b3[k] for k in rot])
            g3_ok = not row["error"] and len(row.get("rows", [])) == len(rot) and all(bit_equal(r["compare"]) for r in row["rows"])
            if run is not None:
                save_tokens(os.path.join(a.out, f"b{b3}_rot.npz"), run)
            go = record(row, "G3", g3_ok)
    g0 = [r for r in summary["phases"] if r["gate"] == "G0"]
    errors = [r["label"] for r in summary["phases"] if r["error"] and r["gate"] in ("G0", "B3", "G3")]
    verdict = dict(softplus=bool(summary["softplus"]["ok"]), g0=len(g0) == len(cases) and all(r["ok"] for r in g0), g3=g3_ok, red=red is not None and not red["tokens_equal"], errors=errors,
                   aborted=[r["label"] for r in summary["phases"] if r["aborted"]])
    verdict["pass"] = verdict["softplus"] and verdict["g0"] and verdict["g3"] and verdict["red"] and not errors and not verdict["aborted"]
    summary["verdict"] = verdict
    summary["peak_rss_gb"] = real.peak_rss_gb()
    write_summary()
    print("VERDICT " + json.dumps(verdict), flush=True)
    return 0 if verdict["pass"] else 5


def selftest():
    fails = []

    def chk(label, ok, note=""):
        print(f"  {'PASS' if ok else 'FAIL'}  {label} {note}")
        if not ok:
            fails.append(label)
    c = ref.small_config()
    w = ref.random_weights(c, 0)
    W = rr.DictWeights(w)
    emb = w[rr.EMBED]
    o = real.NpRealOps()
    rng = np.random.default_rng(5)
    N = 8
    lens = (14, 9, 11)
    cases = []
    for n in lens:
        ids = rng.integers(0, c.vocab, size=n)
        pre_pos = np.arange(n).reshape(-1, 1).repeat(3, axis=1)
        _, states = rr.layer_stream(c, W, emb[ids].astype(np.float32), pre_pos, n - 1, 1)
        cases.append(dict(state=rr.state_arrays(states), first=dict(x=emb[ids[-1]], pos=tuple(pre_pos[-1]), row0=n - 1, next_pos=n)))
    tcap = real.tile_cap(max(lens) + N)

    def embed_row(t):
        return emb[int(t)]

    def getter(k):
        st = cases[k]["state"]
        return lambda i, name: st.get(f"state_{i}_{name}")

    def solo(k):
        step = real.CardStep(o, c, lambda name: o.put(W.matrix(name)), W.small, tcap)
        step.load_state(getter(k))
        f = cases[k]["first"]
        return free.free_loop(step, o, f["x"], f["pos"], f["next_pos"], f["row0"], embed_row, lambda j: step.step(), max_new=N, eos=())
    solos = [solo(k) for k in range(len(cases))]

    def batch(order, tcap_=tcap, max_new=N, eos=(), ops=o, prepare=None):
        step = BatchStep(ops, c, lambda name: ops.put(W.matrix(name)), W.small, tcap_, len(order))
        step.load_rows([getter(k) for k in order])
        seen = [[] for _ in order]

        def sink(j, L, live_before):
            for r, lv in enumerate(live_before):
                if lv:
                    seen[r].append(L[r].copy())
        run = batch_loop(step, ops, [cases[k]["first"] for k in order], embed_row, lambda j: step.step(), max_new=max_new, eos=eos, prepare=prepare, sink=sink)
        run["logits"] = [np.stack(s) if s else np.zeros((0, c.vocab), dtype=np.float32) for s in seen]
        return run

    def follows(tokens, logits, want_tokens, want_logits, bar=1 - 1e-6):
        if list(tokens) != list(want_tokens) or np.shape(logits) != np.shape(want_logits):
            return False, "tokens differ"
        g = gate.gate_pcc(np.asarray(want_logits, dtype=np.float64), np.asarray(logits, dtype=np.float64), bar=bar)
        return g["ok"], f"worst {g['worst_pcc']:.9f}"
    # 1. B=1 is today's single-prompt decode, bit for bit
    one = [batch([k]) for k in range(len(cases))]
    chk("1. B=1 gives each single-prompt chain's tokens and logits bit-equal", all(one[k]["tokens"][0].tolist() == solos[k]["tokens"].tolist() and np.array_equal(one[k]["logits"][0], solos[k]["logits"]) for k in range(len(cases))))
    # 2. B=3: each row follows its own chain
    three = batch([0, 1, 2])
    res = [follows(three["tokens"][r], three["logits"][r], solos[r]["tokens"], solos[r]["logits"]) for r in range(3)]
    chk("2. B=3 rows follow their own single-prompt chains", all(ok for ok, _ in res), "; ".join(n for _, n in res))
    # 3. rotated rows: no row position changes a case's answer
    rot = batch([1, 2, 0])
    res = [follows(rot["tokens"][(k - 1) % 3], rot["logits"][(k - 1) % 3], three["tokens"][k], three["logits"][k]) for k in range(3)]
    chk("3. B=3 rotated gives each case the tokens and logits of the unrotated run", all(ok for ok, _ in res), "; ".join(n for _, n in res))
    # 4. EOS freezes one row; the others go on
    pick = None
    for k in range(3):
        chain = solos[k]["tokens"].tolist()
        others = set(t for q in range(3) if q != k for t in solos[q]["tokens"].tolist())
        for j in range(2, N - 1):
            if chain[j] not in others and chain[j] not in chain[:j]:
                pick = (k, j, chain[j])
                break
        if pick:
            break
    chk("4a. the fixture has an EOS token one row reaches first and the others never", pick is not None)
    if pick:
        k, j, tok = pick
        stop = batch([0, 1, 2], eos=(tok,))
        frozen = stop["tokens"][k].tolist() == solos[k]["tokens"].tolist()[:j + 1] and stop["stopped"][k] == "eos" and len(stop["logits"][k]) == j + 1
        rest = [follows(stop["tokens"][q], stop["logits"][q], solos[q]["tokens"], solos[q]["logits"]) for q in range(3) if q != k]
        chk("4. EOS stops one row and freezes it while the others follow their chains", frozen and all(ok for ok, _ in rest) and all(stop["stopped"][q] == "max_new" for q in range(3) if q != k), f"row {k} stops at token {j}")
    # 5. a full cache stops each row at its own edge
    full = batch([0, 1, 2], tcap_=32, max_new=100)
    chk("5. a full cache stops each row at 32 - row0 tokens with tcap, on its own chain",
        all(full["stopped"][r] == "tcap" and len(full["tokens"][r]) == 32 - cases[r]["first"]["row0"] and full["tokens"][r][:N].tolist() == solos[r]["tokens"].tolist() for r in range(3)) and full["steps"] == max(32 - f["first"]["row0"] for f in cases),
        str([len(t) for t in full["tokens"]]))

    # 6. one host read per step for the whole batch, and one capture ahead of step 1
    class Counting(real.NpRealOps):
        gets = 0

        def get(self, x):
            self.gets += 1
            return super().get(x)
    co, calls = Counting(), []
    counted = batch([0, 1, 2], ops=co, prepare=lambda: calls.append(1))
    chk("6. one o.get per step for the whole batch, and the capture runs once ahead of step 1", co.gets == counted["steps"] == N and calls == [1], f"{co.gets} gets, {counted['steps']} steps")
    # 7. set_rows: one-hot per live row, none for a frozen row, which keeps reading to its last row
    st7 = BatchStep(o, c, lambda name: o.put(W.matrix(name)), W.small, 32, 3)
    xs = [emb[1], emb[2], emb[3]]
    st7.set_rows(xs, [(5, 5, 5), (7, 7, 7), (9, 9, 9)], [5, 7, 9], [True, False, True])
    e, m = np.asarray(st7.in_e)[:, 0, :, 0], np.asarray(st7.in_m)[:, 0, :, 0]
    ok7 = e[0, 5] == 1 and e[0].sum() == 1 and e[1].sum() == 0 and e[2, 9] == 1 and e[2].sum() == 1
    ok7 = ok7 and all(m[r, :rw + 1].all() and not m[r, rw + 1:].any() for r, rw in enumerate((5, 7, 9))) and np.array_equal(np.asarray(st7.in_h), np.stack(xs).astype(np.float32))
    chk("7. set_rows writes each live row's cache row, none for a frozen row, and keeps its read mask at :row+1", bool(ok7))
    # 8. the proxy
    bo = BatchOps(o, 3)
    ok8 = bo.reshape(np.zeros((3, 6), dtype=np.float32), (1, 2, 3)).shape == (3, 2, 3) and bo.put(np.ones(2)).dtype == np.float32
    try:
        bo.reshape(np.zeros((3, 6), dtype=np.float32), (2, 9))
        chk("8. BatchOps turns a leading 1 into B; red: a leading 2 raises", False)
    except ValueError:
        chk("8. BatchOps turns a leading 1 into B; red: a leading 2 raises", ok8)
    # 9. weights load once a session
    loads = {}

    def loader(name):
        loads[name] = loads.get(name, 0) + 1
        return o.put(W.matrix(name))
    shared = memo_matrix(loader)
    BatchStep(o, c, shared, W.small, tcap, 1)
    BatchStep(o, c, shared, W.small, tcap, 3)
    chk("9. memo_matrix loads each weight once across a b=1 and a b=3 build", bool(loads) and set(loads.values()) == {1}, f"{len(loads)} weights")
    # 10. the comparator, and its reds
    tk, lg = solos[0]["tokens"], solos[0]["logits"]
    same = compare_row(tk, lg, tk, lg, "eos", "eos")
    bent = lg.copy()
    bent[2, 5] += 1.0
    one_off = compare_row(tk, bent, tk, lg)
    short = compare_row(tk[:-1], lg[:-1], tk, lg)
    chk("10. compare_row: same is ndiff 0; red: one element at token 2 is ndiff 1 at 2; red: a shorter chain is not token-equal",
        same["tokens_equal"] and same["ndiff"] == 0 and same["stopped_equal"] and one_off["ndiff"] == 1 and one_off["first_diff"] == 2 and one_off["max_abs"] > 0 and not short["tokens_equal"] and bit_equal(same) and not bit_equal(one_off))
    # 11. red: a row against another case's chain
    chk("11. red: a B=3 row compared with another case's chain is not token-equal", not compare_row(three["tokens"][0], three["logits"][0], solos[1]["tokens"], solos[1]["logits"])["tokens_equal"])
    # 12. the batch pick is free.top_two's
    tie = np.array([[1, 5, 5, 2], [3, 3, 0, 0]], dtype=np.float32)
    chk("12. np.argmax(axis=1) keeps the first of a tie, as free.top_two", np.argmax(tie, axis=1).tolist() == [1, 0] == [free.top_two(r)[0] for r in tie])
    # 13. --bs
    reds = []
    for s in ("0", "33", "x", "2,2", ""):
        try:
            parse_bs(s)
            reds.append(s)
        except ValueError:
            pass
    chk("13. parse_bs reads 2,4,8,16,32; red: 0, 33, x, 2,2 and an empty list raise", parse_bs("2,4,8,16,32") == [2, 4, 8, 16, 32] and not reds, f"accepted {reds}")
    # 14. the price, and H2's reds
    syn = dict(steps=10, device_ms=[100.0] * 10, read_ms=[30.0] * 10, pick_ms=[2.0] * 10, tokens=[np.arange(10)] * 4)
    pr = price(syn, 4)
    empty = dict(steps=0, device_ms=[], read_ms=[], pick_ms=[], tokens=[])
    lone = dict(steps=1, device_ms=[100.0], read_ms=[30.0], pick_ms=[2.0], tokens=[np.arange(1)])
    chk("14. price: 10 steps of 132 ms over 4 rows is 0.33 s a caption; red: 0 or 1 timed steps give None",
        pr is not None and abs(pr["price_s"] - 0.33) < 1e-9 and pr["captions_per_card_hour"] == 10909.1 and pr["lockstep_eff"] == 1.0 and price(empty, 4) is None and price(lone, 4) is None, str(pr and pr["price_s"]))
    # 15. the card job's phase sequence, untraced on numpy: the order, the reference hand-off G0 -> G1 -> G2 -> G3, the saves, summary.json and the verdict (saudit h3-f3-hw VULN-2)
    import argparse
    import tempfile
    names = ["a", "b", "c"]

    def dry_run(frees, bs):
        prep = dict(firsts={nm: cases[k]["first"] for k, nm in enumerate(names)}, getters={nm: getter(k) for k, nm in enumerate(names)}, own={nm: tcap for nm in names}, frees=frees)
        with tempfile.TemporaryDirectory() as d:
            job = argparse.Namespace(card=1, tcap=2 * tcap, max_new=N, out=d)
            summary = dict(cases=names, bs=bs, b3=b3_of(bs), softplus=pc.gate_softplus(o), phases=[], verdict=None)
            rc = run_phases(o, c, memo_matrix(lambda name: o.put(W.matrix(name))), W.small, embed_row, prep, job, names, bs, summary, traced=False)
            with open(os.path.join(d, "summary.json")) as f:
                return rc, summary, set(os.listdir(d)), json.load(f)
    frees = {nm: dict(tokens=solos[k]["tokens"], logits=solos[k]["logits"], stopped=solos[k]["stopped"], meta=dict(tcap=tcap)) for k, nm in enumerate(names)}
    rc, summ, files, disk = dry_run(frees, [1, 8, 9])
    labels = [p["label"] for p in summ["phases"]]
    want = ["G0 a", "G0 b", "G0 c", "G1 a", "G1 b", "G1 c", "G2 B1", "G2 B8", "G3 B8 rotated", "G2 B9"]
    saves = {f"b1_{nm}_t{2 * tcap}.npz" for nm in names} | {f"b1_{nm}_t{2 * tcap}.npz.logits.npy" for nm in names} | {"b1.npz", "b8.npz", "b8_rot.npz", "b9.npz", "summary.json"}
    chk("15. the phases run G0, G1, G2 with the red, B3, G3 rotated, then the larger B, and PASS, with summary.json and every save",
        rc == 0 and summ["verdict"]["pass"] and disk["verdict"]["pass"] and labels == want and saves <= files and summ["phases"][6]["red"]["ok"], f"rc {rc} {labels} {summ['verdict']}")
    bent = dict(frees, b=dict(frees["b"], logits=frees["b"]["logits"].copy()))
    bent["b"]["logits"][3, 7] += 1e-3
    rc, summ, _, _ = dry_run(bent, [1, 3])
    chk("15b. red: one logit changed in case b's reference fails G0 b and the run, rc 5", rc == 5 and not summ["verdict"]["g0"] and [p["ok"] for p in summ["phases"][:3]] == [True, False, True], f"rc {rc}")
    if fails:
        print(f"pup_batch.py selftest FAIL {len(fails)}")
        return 1
    print("pup_batch.py selftest PASS")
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
