# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""cardpics_f3cardcap.py -- FLUX 3's prompt-rewrite captions on the caption card, inside its picture session (plan h3-f3-cardcap, .LocalBrain/AgentArtefact/h3-f3-cardcap).

A caption job (spool kind "caption") names up to BATCH keys whose embeds the driver's CPU child wrote to work/<key>.npz (hw2_embed's format). The session that holds FLUX 3's mesh
prefills each key on the card (hw2_prefill.PrefillStep, split matmuls), decodes the group as one batch at the smallest bucket that holds it (BUCKETS; hw2_prefill.decode, the chain
E1 gated and the operator's eye passed at B8, R-F3-HW2-6/9; plan h3-f3-smallrun) and writes work/<key>.tok.npz (tokens int64, stopped, meta); the CPU child turns tokens into the caption text. Nothing numeric lives here: the hw2 chain is reused
unchanged, imported by _load_lib() at open, so this module stays stdlib-only at import (the driver's python has no numpy).
"""
import gc
import json
import os
import re
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import cardpics_spool as sp  # noqa: E402

JOB_KIND = sp.CAPTION_KIND
MODEL = "flux3-image-klein"
BATCH, CHUNK, BUDGET, MAX_NEW, FIDELITY = 8, 128, 1024, 3584, "HiFi4"     # E1's group, chunk, budget, pup_free.MAX_NEW_TOKENS and fidelity (D7)
PUP_TRACE_BYTES, FLOOR_MIB = 64_000_000, 2048                          # = hw2_cores.PUP_TRACE_BYTES, FLOOR_MIB (asserted by the tests)
TCAP_MAX = 3168                                                        # the largest cache size with a DRAM measurement (E1 group 2); raising it needs a stage-B DRAM row (H5)
ENGINE_ID = f"card-b{BATCH}-c{CHUNK}-b{BUDGET}"     # the caption cache class (h3 D10): frozen at its B8 value, so captions cached before h3-f3-smallrun keep serving;
                                                     # a job's real batch is engine_of(batch_of(len(keys))), in its result row and tok meta
FAST_DECODE = os.environ.get("CARDPICS_CAPTION_FAST", "1") != "0"      # 0: the host-driven decode chain, 69 ms a token instead of 56 (hw2_pipe); same tokens either way
BUCKETS = (1, 2, 4, 8)                               # plan h3-f3-smallrun D1: B1 is the reference chain, B8 E1's (R-F3-HW2-6/9); B2 and B4 ship on G-SR-TOK + the eye
KEY_RE = re.compile(r"^[0-9A-Za-z_-]{1,64}$")
JOB_KEYS = frozenset(("kind", "model", "work", "keys"))


def batch_of(n):
    """-> the smallest bucket that holds n keys (1 <= n <= BATCH; anything else raises ValueError)"""
    if not 1 <= n <= BATCH:
        raise ValueError(f"a caption group holds 1..{BATCH} keys, not {n}")
    return next(b for b in BUCKETS if b >= n)


def engine_of(b):
    """-> the engine id of a decode at batch b, e.g. card-b4-c128-b1024"""
    return f"card-b{b}-c{CHUNK}-b{BUDGET}"


def group_size(n, ncap):
    """-> the caption group size for a run with n misses and ncap caption cards (D3): the misses spread evenly over the cards, at most BATCH a group; ncap 1 is the greedy BATCH"""
    return min(BATCH, -(-n // ncap))


def parse_caption_job(obj):
    """-> the job with id "caption <n>", or ValueError naming the first break: exactly {kind, model, work, keys}; kind caption, model FLUX 3; work an absolute path with no ..;
    keys a list of 1..BATCH unique names matching KEY_RE (a key becomes a file name under work)."""
    if not isinstance(obj, dict):
        raise ValueError(f"a caption job is a JSON object, not {type(obj).__name__}")
    if set(obj) != JOB_KEYS:
        raise ValueError(f"a caption job has exactly the keys {sorted(JOB_KEYS)}, not {sorted(obj)}")
    if obj["kind"] != JOB_KIND or obj["model"] != MODEL:
        raise ValueError(f"a caption job is kind {JOB_KIND!r} for {MODEL}, not {obj['kind']!r} for {obj['model']!r}")
    work = obj["work"]
    if not isinstance(work, str) or not os.path.isabs(work) or ".." in work.split("/"):
        raise ValueError(f"caption job work {work!r} is not an absolute path without ..")
    keys = obj["keys"]
    if not isinstance(keys, list) or not 1 <= len(keys) <= BATCH:
        raise ValueError(f"caption job keys must be a list of 1..{BATCH} names, not {keys!r}"[:200])
    for k in keys:
        if not isinstance(k, str) or not KEY_RE.fullmatch(k):      # fullmatch: `$` alone lets a trailing newline through
            raise ValueError(f"caption job key {k!r} does not match {KEY_RE.pattern}"[:200])
    if len(set(keys)) != len(keys):
        raise ValueError(f"caption job keys repeat: {keys!r}"[:200])
    return dict(obj, id=f"caption {len(keys)}")


def _load_lib():
    """-> the hw2 chain and its device libraries. The repo tree keeps it under ../flux3pup/card and ../flux3pup; the deployed driver dir holds it flat beside this file (D4, D14)."""
    import importlib
    import types
    up = os.path.dirname(HERE)
    for d in (os.path.join(up, "flux3pup", "card"), os.path.join(up, "flux3pup")):
        if os.path.isdir(d) and d not in sys.path:
            sys.path.append(d)
    names = dict(hp="hw2_prefill", hc="hw2_cores", cap="hw2_cardcap", real="pup_card_real", pc="pup_card_small", ref="pup_decode_ref", free="pup_free", rr="pup_real_ref",
                 r1="h3_cardpics_r1", pipe="hw2_pipe", np="numpy", ttnn="ttnn", torch="torch")
    return types.SimpleNamespace(**{k: importlib.import_module(m) for k, m in names.items()})


class CardCaptioner:
    """The pup weights on the FLUX 3 engine's mesh and the B8 caption job. open() runs once at session open, before any picture; run() drops the engine's held traces first
    (the next picture of a shape retraces). close() releases nothing on the device: the engine's close is the only close_mesh_device. lib: the chain (tests pass a fake)."""

    def __init__(self, engine, cache, log, lib=None):
        self.engine, self.cache, self.log, self.lib = engine, cache, log, lib
        self.o = self.c = self.small = self.matrix = self.embed_row = self.table = None     # table: the embedding table on the card, for the fast decode (None: the host-driven chain)
        self.stopped = None                          # why this card does no more device work (an aborted capture); the session ends on it

    def open(self):
        t0 = time.perf_counter()
        L = self.lib = self.lib or _load_lib()
        self.o = L.hc.AdoptedPrefillOps(L.ttnn, L.torch, self.engine.mesh)
        self.o.set_fidelity(FIDELITY)
        soft = L.pc.gate_softplus(self.o)
        if not (isinstance(soft, dict) and soft.get("ok")):
            raise RuntimeError(f"caption card: the softplus gate failed on this card ({soft!r})"[:300])
        ck = L.rr.Checkpoint()
        table = L.free.embed_table(ck)
        self.embed_row = lambda t: L.rr.bf16_bytes_to_f32(table[t])
        self.c, self.small = L.ref.Cfg(), ck.fp32
        self.matrix = L.hc.force_load(self.o, self.c, self.small, self.cache)       # every pup weight now, before any FLUX 3 trace exists
        if FAST_DECODE and hasattr(L, "pipe"):
            self.table = L.pipe.upload_table(self.o, table)                         # 2 GB: the fast decode's next-token embedding, on the card
        self.log(f"CAPTIONS open engine={ENGINE_ID} cache {self.cache} fidelity {FIDELITY} fast_decode {self.table is not None} softplus worst {soft.get('worst_abs_err')} in {time.perf_counter() - t0:.1f} s")

    def prep(self, job):
        """host side only (run_server's prep thread): each key's prefill rows and first decode row from work/<key>.npz"""
        got = self.lib.cap.load_prep(job["work"], list(job["keys"]))
        if isinstance(got, str):
            raise RuntimeError(f"caption job: {got}"[:300])
        return got

    def _dram(self, row, label):
        v = self.lib.r1.dram_view(self.lib.ttnn, self.engine.mesh)
        f = v.get("free_mib") if isinstance(v, dict) else None
        if not isinstance(f, (int, float)):
            self.log(f"CAPTION dram {label}: unreadable ({v!r})"[:300])
            return
        row["dram_free_mib"] = f if row["dram_free_mib"] is None else min(row["dram_free_mib"], f)
        self.log(f"CAPTION dram {label}: free {f} MiB" + (f", BELOW the {FLOOR_MIB} MiB floor" if f < FLOOR_MIB else ""))

    def _save(self, work, key, tokens, stopped, meta):
        np = self.lib.np
        tmp = os.path.join(work, f".{key}.tok.tmp.npz")
        np.savez(tmp, tokens=np.asarray(tokens, dtype=np.int64), stopped=np.str_(stopped), meta=json.dumps(meta))
        os.replace(tmp, os.path.join(work, f"{key}.tok.npz"))

    def _decode(self, firsts, gets, tcap):
        """-> (run, info) of the group's decode: the fast one (hw2_pipe: L1 intermediates, 1D multicast matmuls, the card's own argmax and next embedding; the same tokens as the chain, R-F3-DECSPEED), or the host-driven chain (hw2_prefill.decode).
        The fast ops' matmul configs are a decode row block's, so they are off again before the next prefill."""
        L = self.lib
        if self.table is None:
            return L.hp.decode(self.o, self.c, self.matrix, self.small, self.embed_row, firsts, gets, tcap, MAX_NEW, traced=True, log=self.log)
        L.pipe.fast_ops(self.o)
        try:
            return L.pipe.pipe_decode(self.o, self.c, self.matrix, self.small, self.table, self.embed_row, firsts, gets, tcap, MAX_NEW, L.pipe.LAG, False, self.log)
        finally:
            L.pipe.plain_ops(self.o)

    def run(self, job, prep):
        """-> the result row: dict(ok, error, engine, items [dict(key, n_tokens, stopped)], tcap, prefill_s, decode_s, dram_free_mib, wall_s). A group is padded to batch_of(len(keys))
        rows with copies of its last key (a pad row's tokens are dropped); its cache size is tile_cap(max(N - 1) + BUDGET), refused above TCAP_MAX before any device call."""
        t0 = time.perf_counter()
        L, keys = self.lib, job["keys"]
        b = batch_of(len(keys))                      # parse_caption_job admits 1..BATCH keys
        row = dict(ok=False, error=None, engine=engine_of(b), items=None, tcap=None, prefill_s=None, decode_s=None, dram_free_mib=None, wall_s=None)
        states, stage = {}, "tcap"
        try:
            if self.stopped:                         # no device call after an aborted capture (E1's runner stops the same way, hw2_cardcap.py:123-136)
                row["error"] = f"caption card stopped: {self.stopped}"[:300]
                return row
            tcap = row["tcap"] = L.real.tile_cap(max(prep[k]["N"] - 1 for k in keys) + BUDGET)
            if tcap > TCAP_MAX:
                row["error"] = f"tcap {tcap} above the gated {TCAP_MAX}"
                return row
            stage = "drop"
            self.engine._drop_trace()
            self._dram(row, "after drop")
            stage = "prefill"
            step, card_s = L.hp.PrefillStep(L.hp.prefill_ops(self.o, "split"), self.c, self.matrix, self.small, CHUNK), 0.0
            try:
                for k in keys:
                    states[k], tm = step.run(prep[k]["x"], prep[k]["pos3"])
                    card_s += L.hp.card_s(tm)
            finally:
                step = None
                gc.collect()
            row["prefill_s"] = round(card_s, 3)
            self._dram(row, "after prefill")
            stage = "decode"
            rows = list(keys) + [keys[-1]] * (b - len(keys))
            def getter(st):                          # one row's prefill state, as decode reads it
                return lambda i, nm: st.get(f"state_{i}_{nm}")
            gets = [getter(states[k]) for k in rows]
            out, info = self._decode([prep[k]["first"] for k in rows], gets, tcap)
            gets = None
            self._dram(row, "after decode")
            row["decode_s"] = info.get("wall_s")
            if info.get("aborted"):                  # a capture that did not end (or a trace not released): the mesh's state is unknown
                self.stopped = f"decode aborted mid-capture ({info.get('error')})"[:200]
                self.log(f"caption card stopped: {self.stopped}; no more device work in this session")
            why = info.get("error") or ("aborted mid-capture" if info.get("aborted") else None) or ("no run" if out is None else None)
            if why:
                row["error"] = f"decode: {why}"[:300]
                return row
            stage = "write"
            items = []
            for r, k in enumerate(keys):
                self._save(job["work"], k, out["tokens"][r], out["stopped"][r], dict(key=k, row=r, engine=engine_of(b), tcap=tcap, chunk=CHUNK, b=b, keys=len(keys)))
                items.append(dict(key=k, n_tokens=len(out["tokens"][r]), stopped=str(out["stopped"][r])))
            row.update(ok=True, items=items)
            self.log(f"CAPTION job {len(keys)} key(s) B{b} tcap {tcap} prefill {row['prefill_s']} s decode {row['decode_s']} s")
            return row
        except Exception as e:                       # noqa: BLE001  the group fails as one row; the driver captions its keys on the CPU
            traceback.print_exc()
            row["error"] = f"{stage}: {type(e).__name__}: {e}"[:300]
            return row
        finally:
            states.clear()
            gc.collect()
            row["wall_s"] = round(time.perf_counter() - t0, 3)

    def close(self):
        """idempotent, and safe after a failed open: drops the host's references to the pup weights and ops (the device memory goes with the engine's close)"""
        o = getattr(self, "o", None)
        self.o = self.matrix = self.embed_row = self.small = self.table = None
        if o is not None:
            o.close()
        gc.collect()
