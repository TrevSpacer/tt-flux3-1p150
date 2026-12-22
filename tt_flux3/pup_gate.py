#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""pup_gate.py -- the numeric gates of the upsampler port, and the red control that proves each can fail. Numpy only: runs on Main in the selftest, on blackhole-host on real logits.

  python3 -I pup_gate.py compare REF.npz TEST.npz [--pcc 0.99] [--argmax 0.99] [--json]
  python3 -I pup_gate.py red REF.npz                       the controls against one oracle file: every gate must go red on its known-bad input
  python3 -I pup_gate.py --selftest

A logits file (pup_oracle.py writes it) holds `tokens` (the argmax chain the run produced, int64, n), and `logits` (n x vocab, float32) or `top_idx` + `top_val` (n x K).
Gates, per .lane-lens.md §4: everything in float64 and reported as (PCC, best-fit scale, post-scale residual); an identity control must read exactly 1.0.
  G-PCC     teacher-forced per-token logits PCC >= bar, on the worst token, not a mean (a mean hides one bad token)
  G-ARGMAX  teacher-forced top-1 agreement >= bar; `flips` lists the token indices
  G-TOKENS  free-run token ids identical: this is the shipping gate of a lossless lever, and of nothing else
A caption is one greedy chain, so one flip changes every later token. expected_identical(p, n) = p ** n is why G-ARGMAX at 0.98 is not G-TOKENS (see the report).
"""
import json
import sys

import numpy as np

PCC_BAR = 0.99
ARGMAX_BAR = 0.99


def pcc_scale_residual(a, b):
    """-> (PCC, best-fit scale s of b -> a, residual ||a - s b|| / ||a||), float64."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size != b.size:
        raise ValueError(f"size {a.size} != {b.size}")
    da, db = a - a.mean(), b - b.mean()
    saa, sbb = float((da * da).sum()), float((db * db).sum())
    if saa == 0.0 or sbb == 0.0:
        return (1.0 if saa == sbb and np.array_equal(a, b) else 0.0), 0.0, float("inf")
    pcc = float((da * db).sum()) / float(np.sqrt(saa * sbb))                       # one sqrt of the product: sqrt(x * x) is exactly x in IEEE, so an identity reads exactly 1.0
    s = float((a * b).sum() / max((b * b).sum(), 1e-300))
    res = float(np.linalg.norm(a - s * b) / max(np.linalg.norm(a), 1e-300))
    return pcc, s, res


def per_token_pcc(ref, test):
    """Per-row (PCC, scale, residual) for two n x vocab arrays."""
    if ref.shape != test.shape:
        raise ValueError(f"shape {ref.shape} != {test.shape}")
    return [pcc_scale_residual(r, t) for r, t in zip(ref, test)]


def gate_pcc(ref, test, bar=PCC_BAR):
    rows = per_token_pcc(ref, test)
    pccs = [r[0] for r in rows]
    worst = int(np.argmin(pccs))
    return dict(gate="G-PCC", ok=bool(min(pccs) >= bar), bar=bar, worst_pcc=pccs[worst], worst_token=worst, worst_scale=rows[worst][1], worst_residual=rows[worst][2], mean_pcc=float(np.mean(pccs)), n=len(pccs))


def gate_argmax(ref, test, bar=ARGMAX_BAR):
    ra, ta = np.argmax(ref, axis=1), np.argmax(test, axis=1)
    flips = np.nonzero(ra != ta)[0]
    agree = 1.0 - flips.size / max(ra.size, 1)
    return dict(gate="G-ARGMAX", ok=bool(agree >= bar), bar=bar, agree=agree, flips=flips.tolist()[:50], n_flips=int(flips.size), n=int(ra.size))


def gate_tokens(ref_ids, test_ids):
    ref_ids, test_ids = list(map(int, ref_ids)), list(map(int, test_ids))
    first = next((i for i, (a, b) in enumerate(zip(ref_ids, test_ids)) if a != b), None)
    if first is None and len(ref_ids) != len(test_ids):
        first = min(len(ref_ids), len(test_ids))
    return dict(gate="G-TOKENS", ok=first is None, first_divergence=first, n_ref=len(ref_ids), n_test=len(test_ids))


def expected_identical(top1, n):
    """The chance a free-run chain of n tokens stays identical, when each token agrees with probability top1. A planning figure: flips are not independent."""
    return float(top1) ** int(n)


def red_inputs(logits, seed=0):
    """Known-bad versions of a good logits array, one per failure the gates exist to catch."""
    rng = np.random.default_rng(seed)
    logits = np.asarray(logits, dtype=np.float64)
    spread = float(logits.std()) or 1.0
    noise = logits + rng.normal(0.0, spread, size=logits.shape)                  # same scale, destroyed shape: PCC near sqrt(1/2) or lower
    shift = np.roll(logits, 1, axis=0)                                           # off by one token: the classic cache or chain bug
    one = logits.copy()
    j = int(np.argmin(logits[-1]))
    one[-1, j] = logits[-1].max() + 10.0 * spread                                 # one token flipped hard, the others exact: a mean would pass, the worst-token gate may not
    return dict(noise=noise, shift=shift, one_flip=one)


def run_controls(logits, ids=None):
    """-> {control: (gate, ok)} Every entry must be False for the controls to pass, and identity True."""
    bad = red_inputs(logits)
    out = dict(identity_pcc=gate_pcc(logits, logits)["ok"], identity_exact=gate_pcc(logits, logits)["worst_pcc"], identity_argmax=gate_argmax(logits, logits)["ok"])
    out["noise_pcc"] = gate_pcc(logits, bad["noise"])["ok"]
    out["shift_pcc"] = gate_pcc(logits, bad["shift"])["ok"]
    # the one-flip control proves the argmax gate sees a single token at a bar of 1.0
    out["one_flip_argmax_at_1"] = gate_argmax(logits, bad["one_flip"], bar=1.0)["ok"]
    if ids is not None:
        cut = list(map(int, ids))
        out["tokens_identity"] = gate_tokens(cut, cut)["ok"]
        changed = cut[:]
        changed[len(changed) // 2] += 1
        out["tokens_changed"] = gate_tokens(cut, changed)["ok"]
        out["tokens_truncated"] = gate_tokens(cut, cut[:-1])["ok"]
    return out


def controls_passed(c):
    want_true = ("identity_pcc", "identity_argmax", "tokens_identity")
    want_false = ("noise_pcc", "shift_pcc", "one_flip_argmax_at_1", "tokens_changed", "tokens_truncated")
    return all(c.get(k, True) for k in want_true) and not any(c.get(k, False) for k in want_false) and c.get("identity_exact", 1.0) == 1.0


def load_logits(path):
    z = np.load(path)
    if "logits" in z:
        return z["tokens"], z["logits"]
    if "top_idx" in z:                                                             # the top-k form: PCC over the union is the caller's business; argmax stays exact
        raise ValueError(f"{path} holds top-k only; PCC needs full logits")
    raise ValueError(f"{path} has no logits")


def cmd_compare(argv):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("ref")
    p.add_argument("test")
    p.add_argument("--pcc", type=float, default=PCC_BAR)
    p.add_argument("--argmax", type=float, default=ARGMAX_BAR)
    a = p.parse_args(argv)
    ri, rl = load_logits(a.ref)
    ti, tl = load_logits(a.test)
    n = min(len(rl), len(tl))
    rows = [gate_pcc(rl[:n], tl[:n], a.pcc), gate_argmax(rl[:n], tl[:n], a.argmax), gate_tokens(ri, ti)]
    for r in rows:
        print(json.dumps(r))
    return 0 if all(r["ok"] for r in rows) else 1


def cmd_red(argv):
    ids, logits = load_logits(argv[0])
    c = run_controls(logits, ids)
    print(json.dumps(c))
    ok = controls_passed(c)
    print(f"controls {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def selftest():
    fails = []

    def chk(label, got, want):
        ok = got == want
        print(f"  {'PASS' if ok else 'FAIL'}  {label}" + ("" if ok else f" (got {got!r} want {want!r})"))
        if not ok:
            fails.append(label)
    rng = np.random.default_rng(7)
    good = rng.normal(0, 3, size=(40, 2000))
    good[np.arange(40), rng.integers(0, 2000, 40)] += 30.0                         # peaked, like real logits
    ids = np.argmax(good, axis=1).tolist()
    chk("identity is exactly 1.0, in float64", all(pcc_scale_residual(r, r)[0] == 1.0 for r in good), True)
    chk("scale: b = a / 2 reads scale 2 and no residual", (round(pcc_scale_residual(good[0], good[0] / 2)[1], 9), pcc_scale_residual(good[0], good[0] / 2)[2] < 1e-12), (2.0, True))
    c = run_controls(good, ids)
    chk("controls pass on a good array", controls_passed(c), True)
    chk("red: noise fails G-PCC", c["noise_pcc"], False)
    chk("red: off-by-one fails G-PCC", c["shift_pcc"], False)
    chk("red: one flipped token fails G-ARGMAX at 1.0", c["one_flip_argmax_at_1"], False)
    chk("red: a changed token fails G-TOKENS", c["tokens_changed"], False)
    chk("red: a truncated chain fails G-TOKENS", c["tokens_truncated"], False)
    broken = dict(c, noise_pcc=True)
    chk("the control check itself fails when a red control went green", controls_passed(broken), False)
    g = gate_tokens([1, 2, 3], [1, 9, 3])
    chk("first divergence is named", g["first_divergence"], 1)
    chk("worst token, not mean: one bad row of 40 fails", gate_pcc(good, np.vstack([good[:-1], rng.normal(0, 3, size=(1, 2000))]))["ok"], False)
    chk("the same one bad row barely moves the mean", gate_pcc(good, np.vstack([good[:-1], rng.normal(0, 3, size=(1, 2000))]))["mean_pcc"] > 0.97, True)
    chk("0.98 top-1 over 265 tokens leaves about 0.5% identical chains", round(expected_identical(0.9807, 265), 3), 0.006)
    chk("0.9999 top-1 over 265 tokens leaves about 97%", round(expected_identical(0.9999, 265), 2), 0.97)
    try:
        gate_pcc(good, good[:-1])
        chk("shape red", False, True)
    except ValueError:
        chk("shape red", True, True)
    if fails:
        print(f"pup_gate.py selftest FAIL {len(fails)}")
        return 1
    print("pup_gate.py selftest PASS")
    return 0


def main(argv):
    if argv == ["--selftest"]:
        return selftest()
    if argv and argv[0] == "compare":
        return cmd_compare(argv[1:])
    if argv and argv[0] == "red":
        return cmd_red(argv[1:])
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
