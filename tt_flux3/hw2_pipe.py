#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""hw2_pipe.py -- the fast B1..B8 caption decode of FLUX 3's prompt rewrite, with the same tokens as the host-driven chain (hw2_prefill.decode).

Three switches, each bit-exact against the chain (R-F3-DECSPEED-1..3):
  fast_ops(o)   per-token intermediates up to L1_MAX bytes in L1 (the cache tensors and the logits stay in DRAM) and 1D-multicast program configs for the two weight shapes in MM_CFGS
  PipeStep      the captured step ends in the next token: logits to ROW_MAJOR, argmax on the card (first of a tie, as np.argmax), that id's bf16 embedding row typecast to fp32 and copied into the input row
  pipe_decode   steps >= 1 are one trace each with the inputs enqueued ahead and the ids read `lag` steps behind; step 0 is eager and checked against the host's pick

  python3 -I hw2_pipe.py --selftest      numpy only
"""
import collections
import gc
import hashlib
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import pup_batch as pb          # noqa: E402
import pup_card_real as real    # noqa: E402
import pup_decode_ref as ref    # noqa: E402
import pup_free as free         # noqa: E402

TILE = real.TILE
L1_MAX = 4 << 20                # bytes: an intermediate up to this, tile-padded, lives in L1 (the cache tensors and the logits are bigger)
LAG = 2                         # steps the ids are read behind the enqueue: 0 would idle the card on the host's read, 2 hides it (enqueue is 0.1 ms)

MM_CFGS = {     # (K, N) of a weight -> (cores, grid, in0_block_w): micro2, each 4 to 5 times fewer microseconds than ttnn's pick and the output bits equal
    (12288, 4096): (48, (11, 5), 8),        # down_proj: 242 -> 142 us
    (4096, 4096): (88, (11, 8), 16),        # linear_attn out_proj and in_proj_z, attention o_proj: 85 -> 51 us
}
MS = 1e3                        # milliseconds in a second
DIGITS = 2                      # decimals kept on a reported duration
LOG_FIRST, LOG_EVERY = 4, 64    # the progress line: the first steps, then every this many
SUBBLOCK_W = (4, 3, 2, 1)       # fp32 dest holds 4 tiles


def fast_ops(o, l1=L1_MAX, cfg=True):
    """Switch the shared ops to the fast decode's placement and matmul configs, before its step is built. A config is a decode row block's (one tile of rows), so the caller undoes this with plain_ops before any prefill."""
    o.l1_max = l1
    o.mm_cfg = {}
    if cfg:
        for (K, N), (cores, grid, ibw) in MM_CFGS.items():
            pcn = -(-(N // TILE) // cores)
            o.mm_cfg[(K, N)] = o.t.MatmulMultiCoreReuseMultiCast1DProgramConfig(compute_with_storage_grid_size=grid, in0_block_w=ibw, out_subblock_h=1, out_subblock_w=next(w for w in SUBBLOCK_W if pcn % w == 0),
                                                                                per_core_M=1, per_core_N=pcn, fuse_batch=True, fused_activation=None, mcast_in0=True)


def plain_ops(o):
    o.l1_max = 0
    o.mm_cfg = {}


class PipeStep(pb.BatchStep):
    """BatchStep whose captured step ends in the next token: the logits to ROW_MAJOR, argmax on the card, that id's bf16 embedding row typecast to fp32 and copied into the input row. The host's work per token is
    four small input writes (RoPE, cache row masks) that do not depend on any token."""
    def __init__(self, o, c, matrix, small, tcap, b, table):
        super().__init__(o, c, matrix, small, tcap, b)
        self.table = table
        self.keep = []

    def pick(self, lm):
        t, b = self.o.t, self.b
        ids = t.argmax(t.to_layout(lm, t.ROW_MAJOR_LAYOUT), dim=-1, keepdim=False)
        emb = t.embedding(t.reshape(ids, (b, 1)), self.table, layout=t.TILE_LAYOUT)
        t.copy(t.reshape(t.typecast(emb, t.float32), (b, self.c.D)), self.in_h)
        return ids

    def pipe_step(self):
        lm = self.step()
        return lm, self.pick(lm)

    def write_pos(self, pos3s, rows, live):
        """set_rows without the embedding row. The host tensors are returned: an enqueued write may still read them."""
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
            if live[r] and rows[r] < self.tcap:
                e[r, 0, rows[r], 0] = 1.0
        hosts = []
        for dst, arr in ((self.in_cos, np.stack(cos)), (self.in_sin, np.stack(sin)), (self.in_e, e), (self.in_m, m)):
            h = o.t.from_torch(o.torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)), dtype=o.t.float32, layout=o.t.TILE_LAYOUT)
            o.t.copy_host_to_device_tensor(h, dst)
            hosts.append(h)
        return hosts


def upload_table(o, table):
    """The embedding table (uint16 bf16 bits, [vocab, D]) as a ROW_MAJOR bf16 tensor in DRAM. 2 GB: counted in the arm's DRAM."""
    t = o.t
    x = o.torch.from_numpy(np.ascontiguousarray(table).view(np.int16)).view(o.torch.bfloat16)
    return t.from_torch(x, dtype=t.bfloat16, layout=t.ROW_MAJOR_LAYOUT, device=o.dev, memory_config=o.mem)


def digest(row):
    return hashlib.sha1(np.ascontiguousarray(row, dtype=np.float32).tobytes()).hexdigest()[:16]


def pipe_decode(o, c, matrix, small, table, embed_row, first, gets, tcap, max_new, lag, check, log):
    """B1 (or B rows) decode with the card picking its own tokens. Step 0 is eager and checked against the host's pick; steps >= 1 are one captured step each, the inputs enqueued ahead, the ids read `lag` steps behind.
    check (lag 0 only): every step also reads the logits and the input row back and compares the card's id to np.argmax and its embedding row to embed_row, bit for bit, and keeps each logits row's digest.
    -> (run dict or None, info)."""
    b = len(first)
    info = dict(b=b, tcap=tcap, lag=lag, check=check, error=None, aborted=False, id_mismatch=0, embed_mismatch=0)
    box = dict(step=None, tid=None, out=None, capturing=False)
    run = None
    t_wall = time.perf_counter()
    t = o.t
    try:
        t1 = time.perf_counter()
        box["step"] = st = PipeStep(o, c, matrix, small, tcap, b, table)
        o.sync()
        info["build_s"] = round(time.perf_counter() - t1, DIGITS)
        info["dram_gb_after_build"] = o.dram_gb()
        st.load_rows(list(gets))
        eos = free.EOS
        x = [f["x"] for f in first]
        pos = [tuple(f["pos"]) for f in first]
        row = [int(f["row0"]) for f in first]
        live = [True] * b
        tokens, stopped, digests = [[] for _ in range(b)], [None] * b, [[] for _ in range(b)]
        j_end = max(min(max_new, tcap - int(f["row0"])) for f in first)
        stamps = [time.perf_counter()]

        def take(j, ids, L=None):
            for r in range(b):
                if live[r] and first[r]["row0"] + j >= tcap:
                    live[r], stopped[r] = False, "tcap"
            for r in range(b):
                if not live[r]:
                    continue
                tok = int(ids[r])
                if L is not None:
                    digests[r].append(digest(L[r]))
                tokens[r].append(tok)
                if tok in eos:
                    live[r], stopped[r] = False, "eos"
                elif len(tokens[r]) >= max_new:
                    live[r], stopped[r] = False, "max_new"
            stamps.append(time.perf_counter())

        # step 0: eager, the host's own pick beside the card's
        st.set_rows(x, pos, row, live)
        lm, ids = st.pipe_step()
        o.sync()
        L = np.asarray(o.get(lm), dtype=np.float32).reshape(b, -1)
        want = np.argmax(L, axis=1)
        got = t.to_torch(ids).reshape(-1).numpy().astype(np.int64)[:b]
        if not np.array_equal(want, got):
            info["id_mismatch"] += 1
        t_in = t.to_torch(st.in_h).float().numpy().reshape(b, -1)
        info["embed_mismatch"] += int(sum(not np.array_equal(t_in[r], embed_row(int(want[r]))) for r in range(b)))
        take(0, want, L)
        for r in range(b):
            if live[r]:
                v = first[r]["next_pos"]
                pos[r], row[r] = (v, v, v), first[r]["row0"] + 1
        if any(live) and j_end > 1:
            box["capturing"] = True
            box["tid"] = t.begin_trace_capture(o.dev, cq_id=0)
            try:
                box["out"] = st.pipe_step()
            finally:
                t.end_trace_capture(o.dev, box["tid"], cq_id=0)     # an open capture would hang the mesh close
                box["capturing"] = False
            info["trace_gb"] = o.trace_gb()
        lm, ids = box["out"] if box["out"] else (None, None)
        pending = collections.deque()
        j_next = j_proc = 1
        enq_ms = []
        while any(live) and j_proc < j_end:
            while j_next < j_end and j_next - j_proc <= lag:
                te = time.perf_counter()
                v = [first[r]["next_pos"] + j_next - 1 for r in range(b)]
                rows = [first[r]["row0"] + j_next for r in range(b)]
                lv = [first[r]["row0"] + j_next < tcap for r in range(b)]
                hosts = st.write_pos([(a, a, a) for a in v], rows, lv)
                t.execute_trace(o.dev, box["tid"], cq_id=0, blocking=False)
                hid = t.from_device(ids, blocking=False)
                pending.append((j_next, hosts, hid, t.record_event(o.dev, 0)))
                enq_ms.append((time.perf_counter() - te) * MS)
                j_next += 1
            j, hosts, hid, ev = pending.popleft()
            t.event_synchronize(ev)
            got = t.to_torch(hid).reshape(-1).numpy().astype(np.int64)[:b]
            if check:
                Lj = np.asarray(o.get(lm), dtype=np.float32).reshape(b, -1)
                want = np.argmax(Lj, axis=1)
                if not np.array_equal(want[:b], got):
                    info["id_mismatch"] += 1
                t_in = t.to_torch(st.in_h).float().numpy().reshape(b, -1)
                info["embed_mismatch"] += int(sum(not np.array_equal(t_in[r], embed_row(int(want[r]))) for r in range(b)))
                take(j, want, Lj)
            else:
                take(j, got)
            j_proc = j + 1
            if j < LOG_FIRST or j % LOG_EVERY == 0:
                log(f"pipe B{b} lag {lag} step {j} live {sum(live)} ms {(stamps[-1] - stamps[-2]) * MS:.1f}")
        o.sync()
        dt = np.diff(np.asarray(stamps)) * MS
        run = dict(tokens=[np.array(tk, dtype=np.int64) for tk in tokens], stopped=stopped, step_ms=dt[1:], enqueue_ms=np.array(enq_ms), digests=digests, steps=len(dt))
    except Exception as e:     # never bare: timeout's SIGINT must reach the caller's close
        traceback.print_exc()
        info["error"] = f"{type(e).__name__}: {e}"
        info["aborted"] = box["capturing"]
    finally:
        try:
            o.sync()
        except Exception:      # noqa: BLE001
            traceback.print_exc()
        if box["tid"] is not None:
            try:
                t.release_trace(o.dev, box["tid"])
            except Exception as e:
                traceback.print_exc()
                info["error"] = (info["error"] + "; " if info["error"] else "") + f"release_trace {type(e).__name__}: {e}"
                info["aborted"] = True
        box.clear()
        gc.collect()
        info["wall_s"] = round(time.perf_counter() - t_wall, DIGITS)
    return run, info


def selftest():
    fails = []

    def chk(label, ok):
        print(("  PASS  " if ok else "  FAIL  ") + label)
        if not ok:
            fails.append(label)

    class Ops:
        pass

    class T:
        class MatmulMultiCoreReuseMultiCast1DProgramConfig:
            def __init__(self, **kw):
                self.kw = kw
    o = Ops()
    o.t = T
    fast_ops(o)
    chk("fast_ops sets L1 and a config per MM_CFGS shape", o.l1_max == L1_MAX and set(o.mm_cfg) == set(MM_CFGS))
    chk("each config's cores cover its N tiles", all(o.mm_cfg[k].kw["per_core_N"] * MM_CFGS[k][0] >= k[1] // TILE for k in MM_CFGS))
    chk("each config's grid holds its cores", all(MM_CFGS[k][0] <= MM_CFGS[k][1][0] * MM_CFGS[k][1][1] for k in MM_CFGS))
    chk("each K divides into in0_block_w tiles", all((k[0] // TILE) % MM_CFGS[k][2] == 0 for k in MM_CFGS))
    plain_ops(o)
    chk("plain_ops restores DRAM and ttnn's pick", o.l1_max == 0 and o.mm_cfg == {})
    chk("digest differs on one flipped bit", digest(np.zeros(4, np.float32)) != digest(np.array([0, 0, 0, 1e-45], np.float32)))
    print("hw2_pipe selftest " + ("FAIL" if fails else "PASS"))
    return 1 if fails else 0


def main(argv):
    if argv == ["--selftest"]:
        return selftest()
    print("usage: hw2_pipe.py --selftest   (a library: hw2_decspeed.py measures it, cardpics_f3cardcap.py runs it)")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
