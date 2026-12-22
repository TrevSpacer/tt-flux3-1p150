#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""pup_free.py -- the upsampler free-running on real rounded weights: each next token is the backend's own top token, fed back, until EOS or the stock limit. A reading for the operator's eye, with no pass bar. Nothing here is reached by the live path.

  python3 -I pup_free.py --selftest                                                                                     numpy only
  PUP_CARD_RUN_APPROVED=1 PUP_TOOL=pup_free.py pup_real_run.sh 1 <max_s> --case a01 --cache CACHE --ref REF.npz --oracle DIR --out OUT.npz    blackhole-host, card, through the runner
  PUP_CARD_RUN_APPROVED=1 PUP_TOOL=pup_free.py pup_real_run.sh 1 <max_s> --bf16-out DIR --cache CACHE                    blackhole-host, through the runner: the card's rounded weights as bf16 files, for the numpy arm (ttnn's unpack starts the driver)
  pup_free.py numpy --case a01 --bf16 DIR --ref REF.npz --oracle DIR --out OUT.npz                                       blackhole-host CPU, no driver: the same CardStep on numpy, the same rounded weights
  <flux3-venv>/bin/python -I pup_free.py compare --case a01 --oracle DIR --card CARD.npz [--numpy NP.npz] --ref REF.npz --out DIR      the text, the first difference, the word diff

Stock's rule, read from diffusers' upsample_prompt and generation_config.json: greedy (do_sample=False), no repetition settings, EOS 248046 or 248044, at most MAX_NEW_TOKENS new tokens; the EOS token counts as generated.
The prefill runs on the CPU, as in R-F3-PUP-10: the reference's saved state goes up, the card computes from the last prefill token on. Vision and references stay out of scope: m07 and m08 start from the oracle's saved embeddings.
K and V have a fixed capacity (Tcap, as in pup_card_real): a run that reaches it stops with stopped="tcap" and is rerun with a larger --budget. Rejected: Tcap sized for 3584 new tokens; it would price every token at a cache four times the size, for a length no caption has reached.
The numpy arm holds the weights as bf16 files (the rounded values are exactly representable, and the conversion refuses if not) and widens each block of rows to fp32 only for its matmul, on threads over fixed row blocks, so a run is repeatable. Rejected: holding them in fp32, 32 GB against the unit's 22 GB limit.
"""
import difflib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import pup_card_real as real    # noqa: E402
import pup_card_small as pc     # noqa: E402
import pup_decode_ref as ref    # noqa: E402
import pup_gate as gate         # noqa: E402
import pup_real_ref as rr       # noqa: E402

MAX_NEW_TOKENS = 3584
EOS = (248046, 248044)
ROWS_PER_BLOCK = 256
PROCESSOR_DIR = os.path.dirname(rr.CHECKPOINT)


def top_two(row):
    """(top id, second id, top value, second value). The top is np.argmax's, the first of a tie; stock's chain took the same rule in its recording."""
    top = int(np.argmax(row))
    a = np.argpartition(row, -2)[-2:]
    second = int(a[0]) if int(a[1]) == top else int(a[1])
    return top, second, float(row[top]), float(row[second])


def free_loop(step, o, first_x, first_pos, next_pos, row0, embed_row, advance, max_new=MAX_NEW_TOKENS, eos=EOS, prepare=None, progress=None):
    """Greedy generation from the last prefill token. advance(j) moves the backend one token and returns its logits tensor; prepare(), if given, runs ahead of token 1, out of the clock: the trace capture.
    -> dict(tokens, logits [n, vocab] fp32, device_ms, read_ms, pick_ms, stopped)."""
    tokens, logits, dev, read, pick = [], [], [], [], []
    stopped = "max_new"
    x, pos = first_x, tuple(first_pos)
    for j in range(max_new):
        if row0 + j >= step.tcap:
            stopped = "tcap"
            break
        if j == 1 and prepare:
            prepare()
        t0 = time.perf_counter()
        step.set_inputs(x, pos, row0 + j)
        lm = advance(j)
        o.sync()
        t1 = time.perf_counter()
        row = np.asarray(o.get(lm), dtype=np.float32).reshape(-1)
        t2 = time.perf_counter()
        tok = top_two(row)[0]
        logits.append(row)
        tokens.append(tok)
        dev.append((t1 - t0) * 1e3)
        read.append((t2 - t1) * 1e3)
        if progress:
            progress(j, tok, dev[-1], read[-1])
        if tok in eos:
            stopped = "eos"
            pick.append((time.perf_counter() - t2) * 1e3)
            break
        x = embed_row(tok)
        v = next_pos + j
        pos = (v, v, v)
        pick.append((time.perf_counter() - t2) * 1e3)
    return dict(tokens=np.array(tokens, dtype=np.int64), logits=np.stack(logits) if logits else np.zeros((0, 0), dtype=np.float32), device_ms=np.array(dev), read_ms=np.array(read), pick_ms=np.array(pick), stopped=stopped)


def next_position(positions_3n):
    """The first generated token's position: the prefill's maximum + 1, on every axis, as rr.chain and stock rope_deltas. positions_3n: the oracle's [3, N]."""
    return int(np.max(positions_3n)) + 1


def capacity(prefill_cpu, stock_len, budget):
    """The cache rows: every CPU prefill row, the last prefill token, and budget generated tokens (budget 0: 1.5x stock's own length)."""
    return real.tile_cap(prefill_cpu + (budget or (stock_len + stock_len // 2)))


def save_run(path, run, **meta):
    tmp = path + ".tmp.npy"
    np.save(tmp, run["logits"])
    os.replace(tmp, path + ".logits.npy")
    np.savez(path, tokens=run["tokens"], device_ms=run["device_ms"], read_ms=run["read_ms"], pick_ms=run["pick_ms"], stopped=run["stopped"], meta=json.dumps(meta))


def timing(run):
    def st(a):
        return real.stats(a)
    n = len(run["tokens"])
    return dict(tokens=n, stopped=run["stopped"], device_ms_token0=round(float(run["device_ms"][0]), 1) if n else None, device_ms=st(run["device_ms"][1:]), read_ms=st(run["read_ms"][1:]), pick_ms=st(run["pick_ms"]))


class Bf16Matrix:
    """A weight on disk as bf16, used as x @ W: rows are widened to fp32 a block at a time, on threads, and summed in row order. Holds no fp32 between calls. x is [1, in], every matmul of the step that takes a weight."""
    __array_ufunc__ = None

    def __init__(self, path, pool):
        self.raw, self.pool = np.load(path, mmap_mode="r"), pool

    def _block(self, x, lo, hi):
        return x[:, lo:hi] @ rr.bf16_bytes_to_f32(self.raw[lo:hi])

    def __rmatmul__(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2 or x.shape[0] != 1 or x.shape[1] != self.raw.shape[0]:
            raise ValueError(f"x @ W takes [1, {self.raw.shape[0]}], got {x.shape}")
        spans = [(lo, min(lo + ROWS_PER_BLOCK, self.raw.shape[0])) for lo in range(0, self.raw.shape[0], ROWS_PER_BLOCK)]
        out = None
        for part in self.pool.map(lambda s: self._block(x, s[0], s[1]), spans):
            out = part if out is None else out + part
        return out


def to_bf16(a):
    """An fp32 array as bf16 bytes; refuses a value bf16 cannot hold exactly."""
    a = np.asarray(a, dtype=np.float32)
    bits = a.view(np.uint32)
    if np.any(bits & 0xFFFF):
        raise ValueError("a value is not exactly representable in bf16")
    return (bits >> 16).astype(np.uint16)


def bf16_path(d, name):
    return os.path.join(d, name.replace("/", "_") + ".bf16.npy")


def embed_table(ck):
    """The input embedding table in host RAM, as bf16: 2 GB, read once, so the clock of a token does not hold a disk seek."""
    return np.array(ck.raw(rr.EMBED)[0])


def prepare_case(a):
    c = ref.Cfg()
    z_ref = np.load(a.ref)
    state = {k: z_ref[k] for k in z_ref.files if k.startswith("state_")}
    orc = np.load(f"{a.oracle}/{a.case}.npz")
    prefill_cpu = len(state[f"state_{c.layer_types.index('full_attention')}_K"])
    stock_len = len(orc["tokens"])
    tcap = capacity(prefill_cpu, stock_len, a.budget)
    return c, state, z_ref["prefill_x"], z_ref["pos"][0], next_position(orc["positions"]), prefill_cpu, stock_len, tcap


def cmd_run(argv):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--card", type=int, required=True)
    p.add_argument("--case")
    p.add_argument("--cache", required=True)
    p.add_argument("--ref")
    p.add_argument("--oracle")
    p.add_argument("--out")
    p.add_argument("--bf16-out")
    p.add_argument("--budget", type=int, default=0)
    p.add_argument("--max-new", type=int, default=MAX_NEW_TOKENS)
    a = p.parse_args(argv)
    if os.environ.get("PUP_CARD_RUN_APPROVED") != "1":
        print("REFUSED: PUP_CARD_RUN_APPROVED is not 1.")
        return 3
    if os.environ.get("TT_VISIBLE_DEVICES") != str(a.card):
        print(f"REFUSED: TT_VISIBLE_DEVICES is {os.environ.get('TT_VISIBLE_DEVICES')!r}, not {a.card}")
        return 3
    if a.bf16_out:
        return convert_bf16(a)
    c, state, first_x, first_pos, next_pos, prefill_cpu, stock_len, tcap = prepare_case(a)
    ck = rr.Checkpoint()
    table = embed_table(ck)
    embed_row = lambda t: rr.bf16_bytes_to_f32(table[t])   # noqa: E731
    t0 = time.perf_counter()
    o = real.TtnnRealOps(card_trace_bytes=real.TRACE_REGION)
    meta = dict(case=a.case, backend="card 1", prefill="cpu", prefill_tokens=prefill_cpu + 1, tcap=tcap, stock_tokens=stock_len, fidelity="HiFi4", open_s=round(time.perf_counter() - t0, 2))
    tid = [None]
    try:
        o.set_fidelity("HiFi4")
        meta["softplus"] = pc.gate_softplus(o)
        t0 = time.perf_counter()
        step = real.CardStep(o, c, lambda name: o.load(rr.cache_path(a.cache, name)), ck.fp32, tcap)
        o.sync()
        meta["load_s"] = round(time.perf_counter() - t0, 2)
        step.load_state(lambda i, name: state.get(f"state_{i}_{name}"))
        meta["dram_gb"] = o.dram_gb()
        lm_box = [None]

        def prepare():
            t1 = time.perf_counter()
            tid[0] = o.t.begin_trace_capture(o.dev, cq_id=0)
            lm_box[0] = step.step()
            o.t.end_trace_capture(o.dev, tid[0], cq_id=0)
            meta["capture_s"] = round(time.perf_counter() - t1, 2)
            meta["trace_gb"] = o.trace_gb()

        def advance(j):
            if j == 0:
                return step.step()
            o.t.execute_trace(o.dev, tid[0], cq_id=0, blocking=False)
            return lm_box[0]

        def progress(j, tok, d, r):
            if j < 4 or j % 64 == 0:
                print(f"token {j} id {tok} device {d:.2f} ms read {r:.1f} ms", flush=True)
        t0 = time.perf_counter()
        run = free_loop(step, o, first_x, first_pos, next_pos, prefill_cpu, embed_row, advance, max_new=a.max_new, prepare=prepare, progress=progress)
        meta["wall_s"] = round(time.perf_counter() - t0, 2)
    finally:
        if tid[0] is not None:
            o.t.release_trace(o.dev, tid[0])
        o.close()
    meta.update(timing(run), peak_rss_gb=real.peak_rss_gb())
    save_run(a.out, run, **meta)
    print("ROW " + json.dumps(meta), flush=True)
    return 0


def convert_bf16(a):
    """The card's rounded matrices, unpacked by ttnn, one file per weight. Resumes over files already there."""
    rr.require_visible_card()
    os.makedirs(a.bf16_out, exist_ok=True)
    import ttnn
    names = [k for k in rr.Checkpoint().names() if rr.is_card_matrix(k)]
    t0 = time.perf_counter()
    for j, name in enumerate(names):
        path = bf16_path(a.bf16_out, name)
        if os.path.exists(path):
            continue
        w = ttnn.to_torch(ttnn.load_tensor(rr.cache_path(a.cache, name))).float().numpy()
        tmp = path + ".part.npy"
        np.save(tmp, to_bf16(w))
        del w
        os.replace(tmp, path)
        if j % 16 == 0:
            print(f"[{j + 1}/{len(names)}] {name} {time.perf_counter() - t0:.0f} s", flush=True)
    gb = round(sum(os.path.getsize(bf16_path(a.bf16_out, k)) for k in names) / 1e9, 2)
    print("BF16 " + json.dumps(dict(tensors=len(names), gb=gb, s=round(time.perf_counter() - t0, 1), peak_rss_gb=real.peak_rss_gb())), flush=True)
    return 0


def cmd_numpy(argv):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--case", required=True)
    p.add_argument("--bf16", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--oracle", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--budget", type=int, default=0)
    p.add_argument("--max-new", type=int, default=MAX_NEW_TOKENS)
    p.add_argument("--threads", type=int, default=12)
    a = p.parse_args(argv)
    if "ttnn" in sys.modules:
        raise SystemExit("REFUSED: the numpy arm opens no driver")
    c, state, first_x, first_pos, next_pos, prefill_cpu, stock_len, tcap = prepare_case(a)
    ck = rr.Checkpoint()
    table = embed_table(ck)
    o = real.NpRealOps()
    with ThreadPoolExecutor(a.threads) as pool:
        t0 = time.perf_counter()
        step = real.CardStep(o, c, lambda name: Bf16Matrix(bf16_path(a.bf16, name), pool), ck.fp32, tcap)
        step.load_state(lambda i, name: state.get(f"state_{i}_{name}"))
        meta = dict(case=a.case, backend="numpy fp32", prefill="cpu", prefill_tokens=prefill_cpu + 1, tcap=tcap, stock_tokens=stock_len, threads=a.threads, rows_per_block=ROWS_PER_BLOCK, load_s=round(time.perf_counter() - t0, 2))

        def progress(j, tok, d, r):
            if j < 4 or j % 16 == 0:
                print(f"token {j} id {tok} step {d:.0f} ms rss {real.rss_gb()} GB", flush=True)
        t0 = time.perf_counter()
        run = free_loop(step, o, first_x, first_pos, next_pos, prefill_cpu, lambda t: rr.bf16_bytes_to_f32(table[t]), lambda j: step.step(), max_new=a.max_new, progress=progress)
        meta["wall_s"] = round(time.perf_counter() - t0, 2)
    meta.update(timing(run), peak_rss_gb=real.peak_rss_gb())
    save_run(a.out, run, **meta)
    print("ROW " + json.dumps(meta), flush=True)
    return 0


def first_difference(a, b):
    """Index of the first token that differs, or the shorter length when one chain is a prefix of the other, or None."""
    a, b = list(map(int, a)), list(map(int, b))
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def word_diff(a, b, limit=60):
    """Word-level edits from caption a to caption b: lines of '-old +new', with the word index."""
    wa, wb = a.split(), b.split()
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, wa, wb, autojunk=False).get_opcodes():
        if tag != "equal":
            out.append(f"@{i1}: -[{' '.join(wa[i1:i2])}] +[{' '.join(wb[j1:j2])}]")
    return out[:limit], len(out), len(wa), len(wb)


def side_at(logits, tokens, i):
    """A chain's choice at token i, its runner-up, and its top-two gap in logit std. None past the chain's end."""
    if i >= len(tokens):
        return None
    t, s, _, _ = top_two(logits[i])
    return dict(top=t, second=s, gap=round(rr.top2_gap(logits[i]), 5), took=int(tokens[i]))


def compare_chains(name_a, tok_a, log_a, name_b, tok_b, log_b):
    d = first_difference(tok_a, tok_b)
    row = dict(a=name_a, b=name_b, identical=d is None, first_difference=d, tokens_a=len(tok_a), tokens_b=len(tok_b))
    if d is not None:
        row["at_first_difference"] = {name_a: side_at(log_a, tok_a, d), name_b: side_at(log_b, tok_b, d)}
    return row


def prefix_gate(ref_logits, got, n):
    """Up to the chain's first difference from stock, the free run saw the same tokens as the teacher-forced reference on the same weights, so its logits must match it. The red control is the same comparison shifted one token: it must fail."""
    m = min(n, len(ref_logits), len(got))
    if m < 2:
        return dict(tokens=m, ok=None)
    g = gate.gate_pcc(ref_logits[:m], got[:m])
    a = gate.gate_argmax(ref_logits[:m], got[:m], bar=1.0)
    red = gate.gate_pcc(ref_logits[:m - 1], got[1:m])
    return dict(tokens=m, worst_pcc=g["worst_pcc"], pcc_ok=g["ok"], argmax_agree=a["agree"], red_shift_worst=red["worst_pcc"], red_failed=not red["ok"])


def cmd_compare(argv):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--case", required=True)
    p.add_argument("--oracle", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--card", required=True)
    p.add_argument("--numpy")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(PROCESSOR_DIR)

    def text(ids):
        return proc.decode(np.asarray(ids), skip_special_tokens=True).strip()
    orc = np.load(f"{a.oracle}/{a.case}.npz")
    stock_tok, stock_log = orc["tokens"], orc["logits"]
    stock_cap = str(orc["caption"])
    stock_text = text(stock_tok)
    row = dict(case=a.case, decode_control_stock_tokens_give_stock_caption=stock_text == stock_cap)
    os.makedirs(a.out, exist_ok=True)

    def write(name, s):
        with open(os.path.join(a.out, f"{a.case}.{name}"), "w") as f:
            f.write(s)
    write("stock.txt", stock_cap)
    ref_log = np.load(a.ref)["logits"]
    arms = {}
    for name, path in (("card", a.card), ("numpy", a.numpy)):
        if not path:
            continue
        z = np.load(path)
        tok = z["tokens"]
        log = np.load(path + ".logits.npy", mmap_mode="r")
        meta = json.loads(str(z["meta"]))
        cap = text(tok)
        write(f"{name}.txt", cap)
        arms[name] = (tok, log, cap)
        vs = compare_chains("stock", stock_tok, stock_log, name, tok, log)
        vs["identical_text"] = cap == stock_cap
        vs["prefix_vs_same_weights_ref"] = prefix_gate(ref_log, log, vs["first_difference"] if vs["first_difference"] is not None else len(tok))
        vs["stopped"] = str(z["stopped"])
        vs["timing"] = {k: meta.get(k) for k in ("wall_s", "device_ms", "read_ms", "pick_ms", "device_ms_token0", "tcap", "capture_s", "dram_gb", "peak_rss_gb")}
        edits, n_edits, wa, wb = word_diff(stock_cap, cap)
        vs["word_diff"] = dict(edits=n_edits, words_stock=wa, words_other=wb)
        write(f"{name}.diff.txt", "\n".join(edits) + "\n")
        row[f"stock_vs_{name}"] = vs
    if "card" in arms and "numpy" in arms:
        t1, l1, c1 = arms["card"]
        t2, l2, c2 = arms["numpy"]
        vs = compare_chains("card", t1, l1, "numpy", t2, l2)
        vs["identical_text"] = c1 == c2
        edits, n_edits, wa, wb = word_diff(c1, c2)
        vs["word_diff"] = dict(edits=n_edits, words_card=wa, words_numpy=wb)
        write("card_vs_numpy.diff.txt", "\n".join(edits) + "\n")
        row["card_vs_numpy"] = vs
    with open(os.path.join(a.out, f"{a.case}.json"), "w") as f:
        json.dump(row, f, indent=1)
    print("ROW " + json.dumps(row), flush=True)
    return 0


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
    r = np.random.default_rng(3)
    prefill = 14
    ids = r.integers(0, c.vocab, size=prefill)
    pre_pos = np.arange(prefill).reshape(-1, 1).repeat(3, axis=1)
    o = real.NpRealOps()

    def build(tcap, W_=W):
        return real.CardStep(o, c, lambda name: o.put(W_.matrix(name)), W_.small, tcap)
    # the greedy chain, from the token-order reference on the same weights
    dec = ref.Decoder(c, w, dtype=np.float64)
    want_log, want_tok = [], []
    for t in range(prefill):
        lg = dec.step_embed(emb[ids[t]], tuple(pre_pos[t]))
    for j in range(10):
        want_log.append(np.array(lg))
        want_tok.append(int(np.argmax(lg)))
        lg = dec.step_embed(emb[want_tok[-1]], (prefill + j, prefill + j, prefill + j))
    x, pos = rr.chain(emb[ids], pre_pos, want_tok, lambda t: emb[int(t)])
    _, states = rr.layer_stream(c, W, x, pos, prefill - 1, 1)
    state = rr.state_arrays(states)

    def run(step, st=state, **kw):
        step.load_state(lambda i, name: st.get(f"state_{i}_{name}"))
        return free_loop(step, o, emb[ids[prefill - 1]], pre_pos[prefill - 1], prefill, prefill - 1, lambda t: emb[int(t)], lambda j: step.step(), **kw)
    got = run(build(real.tile_cap(prefill + 10)), max_new=10, eos=())
    chk("the free run on the card's step follows the reference's greedy chain", got["tokens"].tolist() == want_tok, got["tokens"].tolist())
    g = gate.gate_pcc(np.stack(want_log), got["logits"], bar=1 - 1e-5)
    chk("and its logits match the reference's", g["ok"], f"worst {g['worst_pcc']:.9f}")
    chk("max_new stops the run", got["stopped"] == "max_new" and len(got["tokens"]) == 10)
    stop_at = want_tok[3]
    if stop_at not in want_tok[:3]:
        eos_run = run(build(real.tile_cap(prefill + 10)), max_new=10, eos=(stop_at,))
        chk("EOS stops the run and counts as generated, as in stock", eos_run["stopped"] == "eos" and eos_run["tokens"].tolist() == want_tok[:4])
    capped = run(build(32), max_new=100, eos=())
    chk("a full cache stops the run and says so", capped["stopped"] == "tcap" and len(capped["tokens"]) == 32 - (prefill - 1), capped["stopped"])
    calls = []
    run(build(real.tile_cap(prefill + 4)), max_new=3, eos=(), prepare=lambda: calls.append(1))
    chk("the capture runs once, ahead of token 1", calls == [1])
    # the stored weights
    a32 = np.array([[1.0, -2.5, 0.0078125, 0.0]], dtype=np.float32)
    chk("a bf16 value round-trips exactly", np.array_equal(rr.bf16_bytes_to_f32(to_bf16(a32)), a32))
    try:
        to_bf16(np.array([1.0 + 2 ** -20], dtype=np.float32))
        chk("red: a value bf16 cannot hold is refused", False)
    except ValueError:
        chk("red: a value bf16 cannot hold is refused", True)
    import tempfile
    with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor(3) as pool:
        names = {n: W.matrix(n) for n in w if rr.is_card_matrix(n) and w[n].ndim == 2}
        rounded = {n: rr.bf16_bytes_to_f32((np.asarray(m, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)) for n, m in names.items()}   # cut to bf16 by truncation: a fixed set of rounded weights
        for n, m in rounded.items():
            np.save(bf16_path(d, n), to_bf16(m))

        class Rounded(rr.DictWeights):
            def matrix(self, name):
                return rounded[name] if name in rounded else super().matrix(name)
        Wr = Rounded(w)
        whole = run(build(real.tile_cap(prefill + 6), Wr), st=rr.state_arrays(rr.layer_stream(c, Wr, x, pos, prefill - 1, 1)[1]), max_new=6, eos=())
        lazy = real.CardStep(o, c, lambda name: Bf16Matrix(bf16_path(d, name), pool), W.small, real.tile_cap(prefill + 6))
        by_blocks = run(lazy, st=rr.state_arrays(rr.layer_stream(c, Wr, x, pos, prefill - 1, 1)[1]), max_new=6, eos=())
        chk("the block-wise bf16 matmul gives the in-memory run's tokens", whole["tokens"].tolist() == by_blocks["tokens"].tolist())
        g = gate.gate_pcc(whole["logits"], by_blocks["logits"], bar=1 - 1e-6)
        chk("and its logits", g["ok"], f"worst {g['worst_pcc']:.9f}")
        again = run(real.CardStep(o, c, lambda name: Bf16Matrix(bf16_path(d, name), pool), W.small, real.tile_cap(prefill + 6)), st=rr.state_arrays(rr.layer_stream(c, Wr, x, pos, prefill - 1, 1)[1]), max_new=6, eos=())
        chk("a repeat is bit-identical: the row blocks are fixed", np.array_equal(by_blocks["logits"], again["logits"]))
        m0 = next(iter(names))
        try:
            np.zeros((2, rounded[m0].shape[0])) @ Bf16Matrix(bf16_path(d, m0), pool)
            chk("red: a batch is refused, the blocks assume one row", False)
        except ValueError:
            chk("red: a batch is refused, the blocks assume one row", True)
    # the helpers
    row = np.array([1.0, 5.0, 5.0, 2.0], dtype=np.float32)
    chk("top_two names a tie's two sides, the top being the first", top_two(row)[:2] == (1, 2))
    chk("the first difference", first_difference([1, 2, 3], [1, 9, 3]) == 1 and first_difference([1, 2], [1, 2]) is None and first_difference([1, 2], [1, 2, 3]) == 2)
    chk("the next position continues from the prefill's maximum", next_position(np.array([[0, 1, 2], [0, 7, 7], [0, 3, 4]])) == 8)
    chk("capacity is whole tiles and defaults to 1.5x stock", capacity(830, 256, 0) == 1216 and capacity(830, 256, 512) == 1344)
    edits, n, _, _ = word_diff("a b c d", "a x c d e")
    chk("the word diff names the edits", n == 2 and edits[0] == "@1: -[b] +[x]", edits)
    lg = np.stack(want_log)
    pg = prefix_gate(lg, lg, 5)
    chk("the prefix gate passes the same logits", pg["pcc_ok"] and pg["argmax_agree"] == 1.0)
    chk("red: the prefix gate's shifted control fails in the same row", pg["red_failed"], pg["red_shift_worst"])
    chk("the bars are the rung's own", gate.PCC_BAR == 0.99 and gate.ARGMAX_BAR == 0.99)
    if fails:
        print(f"pup_free.py selftest FAIL {len(fails)}")
        return 1
    print("pup_free.py selftest PASS")
    return 0


def main(argv):
    if argv == ["--selftest"]:
        return selftest()
    if argv and argv[0] in ("run", "numpy", "compare"):
        return dict(run=cmd_run, numpy=cmd_numpy, compare=cmd_compare)[argv[0]](argv[1:])
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
