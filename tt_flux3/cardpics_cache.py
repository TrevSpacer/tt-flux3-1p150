#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""cardpics_cache.py -- the reference-latent cache key and cache. Standard library only: it is imported by the card process (ttm venv) and by the CPU text worker (flux2klein venv) alike."""
import collections
import hashlib
import threading
import time

REF_CACHE_MAX = 64


def content_key(*arrays, extra=""):
    """md5 over shapes, dtypes and raw bytes of tensors/arrays (anything with .numpy() or the buffer protocol) + a string. The reference-latent cache key: it is a function of the PREPROCESSED
    tensors the VAE sees, so it subsumes the file md5 (same bytes -> same tensor) and also changes when the resize / crop path changes."""
    h = hashlib.md5(extra.encode())
    for a in arrays:
        a = a.detach().cpu().contiguous().numpy() if hasattr(a, "numpy") else a
        h.update(f"{a.shape}{a.dtype}".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _key_part(v):
    if hasattr(v, "numpy") or hasattr(v, "tobytes"):
        return content_key(v)
    return repr(v)


def memo_forward(module, cap):
    """Replace module.forward by a bounded memo on its exact call, so a prompt seen before costs no encode (same input -> the very output object of the first call: nothing downstream may mutate it,
    and the two pipelines stack or slice hidden states into new tensors). Off unless a worker's --text-memo asks. -> the memo, with .hits and .misses."""
    class Memo:
        hits = misses = 0
    memo, store, fn = Memo(), {}, module.forward

    def forward(*a, **kw):
        key = "|".join(_key_part(v) for v in a) + "|" + "|".join(f"{k}={_key_part(kw[k])}" for k in sorted(kw))
        if key in store:
            memo.hits += 1
            return store[key]
        memo.misses += 1
        out = fn(*a, **kw)
        if len(store) >= cap:
            store.pop(next(iter(store)))
        store[key] = out
        return out
    module.forward = forward
    return memo


class RefCache:
    """key -> value, bounded, thread-safe; counts hits and misses. The compute runs under the lock: the prep thread and the card thread never encode the same ref twice."""

    def __init__(self, cap=REF_CACHE_MAX):
        self.cap, self.d, self.lock = cap, {}, threading.Lock()
        self.hits = self.misses = 0
        self.encode_s = []

    def get_or_compute(self, key, fn):
        with self.lock:
            if key in self.d:
                self.hits += 1
                return self.d[key], True
            t0 = time.perf_counter()
            val = fn()
            self.encode_s.append(round(time.perf_counter() - t0, 3))
            self.misses += 1
            if len(self.d) >= self.cap:
                self.d.pop(next(iter(self.d)))
            self.d[key] = val
            return val, False


class TraceLru:
    """Which held trace to evict: pure bookkeeping for install_trace_cache. touch(key) -> keys to evict so that at most n are held, the touched one included."""

    def __init__(self, n):
        if n < 1:
            raise ValueError("a trace cache holds at least one trace")
        self.n, self.keys = n, collections.OrderedDict()

    def __contains__(self, key):
        return key in self.keys

    def touch(self, key):
        self.keys[key] = True
        self.keys.move_to_end(key)
        out = []
        while len(self.keys) > self.n:
            old, _ = self.keys.popitem(last=False)
            out.append(old)
        return out


def trace_region_for(base, n):
    """Bytes of trace region a session opens with to hold n traces. A base that is one trace's room (flux3: the largest measured plus 20%) grows with n; flux2's 120 MB already held four (t2f2, R-PICSPEED)."""
    return base if n <= 1 or base >= 100_000_000 else base * n


TRACE_STATE = ("tracer", "ropes", "_srope", "_prope", "_crope", "_S", "plan", "_r", "_onehot", "key")


def install_trace_cache(engine, n, log):
    """Hold up to n captured traces, one per shape, on an open engine (one size only: a new latent size keeps VAE allocations the older traces can overwrite, so a size change drops them all).
    Tracer caveat 1: a tensor allocated after a capture may be overwritten by that trace's replay, so a switch back to a held trace rewrites its constant tensors from host copies."""
    ttnn = engine.ttnn
    lru, held = TraceLru(n), {}
    orig_retrace, orig_drop = engine._retrace, engine._drop_trace
    stats = engine.timings.setdefault("trace_cache", dict(hit=0, miss=0, evict=0, refresh_s=0.0))
    size = [None]

    def park():
        if engine.key is not None:
            held[engine.key]["state"] = {k: getattr(engine, k, None) for k in TRACE_STATE}
            engine.tracer, engine.ropes, engine.key = None, (), None

    def drop_entry(key):
        ent = held.pop(key)
        for k, v in ent["state"].items():
            setattr(engine, k, v)
        orig_drop()
        engine.tracer, engine.ropes, engine.key = None, (), None

    def retrace(key, *a):
        hw = getattr(engine, "latent_hw", None)
        if size[0] is not None and hw != size[0]:
            drop_all()
        size[0] = hw
        park()
        if key in held:
            for k, v in held[key]["state"].items():
                setattr(engine, k, v)
            t0 = time.perf_counter()
            for h, t in zip(held[key]["hosts"], engine.ropes):
                ttnn.copy_host_to_device_tensor(h, t)
            stats["hit"] += 1
            stats["refresh_s"] = round(stats["refresh_s"] + time.perf_counter() - t0, 4)
            lru.touch(key)
            return
        for old in lru.touch(key):
            stats["evict"] += 1
            drop_entry(old)
        stats["miss"] += 1
        engine._drop_trace = orig_drop      # the engine's retrace drops "the old trace": it was parked above, and the held ones stay
        try:
            orig_retrace(key, *a)
        finally:
            engine._drop_trace = drop_trace
        held[key] = dict(hosts=[ttnn.from_device(t) for t in engine.ropes], state=None)     # before the capture: the Tracer captures on its first call

    def drop_all():
        park()
        for k in list(held):
            lru.keys.pop(k, None)
            if held[k]["state"] is not None:
                drop_entry(k)
            else:
                held.pop(k)

    def drop_trace():
        drop_all()
        orig_drop()

    engine._retrace, engine._drop_trace = retrace, drop_trace
    log(f"KNOB trace-cache n={n}")
