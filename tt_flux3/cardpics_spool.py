# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""cardpics_spool.py -- the file protocol between `h3 stills` (stills.py, system python) and the card session servers (cardpics_serve.py session, ttm venv). Stdlib only.

Layout under SPOOL: jobs/RUN.SEQ.json (queued) · taken/cN/ (one session's) · results/RUN/SEQ.json · cancel/RUN · YIELD · live/cN (ready file) · reclaimed/.
Every ownership change is one os.rename, so a job file is in exactly one place; a result is written whole (tmp + os.replace) before the taken file goes."""
import json
import os
import re
import time


DEFAULT_MODEL = "flux2-klein-4b"          # a job, or a ready file, that names no model is FLUX.2 (every file written before FLUX 3 existed)
DEFAULT_SIZE = (1280, 704)                # a ready file that names no size serves 1280x704 (every file written before a session pinned its size)
CAPTION_KIND = "caption"                  # a FLUX 3 caption job (plan h3-f3-cardcap): only the caption card's session takes it; it is no picture of any model or size


class SpoolError(ValueError):
    pass


def _mk(*parts: str) -> str:
    d = os.path.join(*parts)
    os.makedirs(d, exist_ok=True)
    return d


def _put(path: str, obj) -> None:
    tmp = os.path.join(os.path.dirname(path), "." + os.path.basename(path) + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


_NAME = re.compile(r"^[^.].*\.\d{4,}\.json$")      # RUN.SEQ.json as submit() writes it; any other name in jobs/ or taken/ is not ours and is left where it is (moving it would add a path that can race a taker)


def _ours(name: str) -> bool:
    return _NAME.match(name) is not None


def _split(name: str):
    run, _, seq = name[:-5].rpartition(".")
    return run, int(seq)


def submit(spool: str, run: str, seq: int, job: dict) -> str:
    name = f"{run}.{seq:04d}.json"
    _put(os.path.join(_mk(spool, "jobs"), name), job)
    return name


def _read(jobs: str, n: str):
    """-> the parsed job, or None when the file is malformed or gone."""
    try:
        with open(os.path.join(jobs, n)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def take(spool: str, card: int, prefer=None, accept=None):
    """Claim the oldest job (or the oldest `prefer(job)` match) by renaming it into taken/c<card>/. -> (name, job | None) or None; job is None for a malformed file.
    `accept(job)` filters first: a job it refuses stays in jobs/ for another session; a malformed file still passes, so it gets failed as before."""
    jobs = os.path.join(spool, "jobs")
    try:
        names = sorted(n for n in os.listdir(jobs) if _ours(n))
    except FileNotFoundError:
        return None
    if accept is not None or prefer is not None:
        parsed = {n: _read(jobs, n) for n in names}                         # one read per job per poll: a big atlas queues hundreds
        if accept is not None:
            names = [n for n in names if not isinstance(parsed[n], dict) or accept(parsed[n])]
        if prefer is not None:
            names = [n for n in names if isinstance(parsed[n], dict) and prefer(parsed[n])] + names
    dst = _mk(spool, "taken", f"c{card}")
    for n in names:
        try:
            os.rename(os.path.join(jobs, n), os.path.join(dst, n))
        except FileNotFoundError:
            continue                                                        # another taker or a reclaim got it first
        try:
            with open(os.path.join(dst, n)) as f:
                return n, json.load(f)
        except (OSError, ValueError):
            return n, None
    return None


def untake(spool: str, card: int, name: str) -> None:
    try:
        os.rename(os.path.join(spool, "taken", f"c{card}", name), os.path.join(_mk(spool, "jobs"), name))
    except FileNotFoundError:
        pass


def finish(spool: str, card: int, name: str, result: dict) -> None:
    run, seq = _split(name)
    _put(os.path.join(_mk(spool, "results", run), f"{seq:04d}.json"), result)
    try:
        os.unlink(os.path.join(spool, "taken", f"c{card}", name))
    except FileNotFoundError:
        pass


def reclaim(spool: str, run: str) -> list:
    """Take back this run's jobs nobody has taken. -> the seqs it got; the files are deleted."""
    jobs, got = os.path.join(spool, "jobs"), []
    try:
        names = sorted(n for n in os.listdir(jobs) if _ours(n) and n.startswith(f"{run}."))
    except FileNotFoundError:
        return got
    dst = _mk(spool, "reclaimed")
    for n in names:
        try:
            os.rename(os.path.join(jobs, n), os.path.join(dst, n))
        except FileNotFoundError:
            continue                                                        # a session took it: its result will come
        os.unlink(os.path.join(dst, n))
        got.append(_split(n)[1])
    return got


def result(spool: str, run: str, seq: int):
    try:
        with open(os.path.join(spool, "results", run, f"{seq:04d}.json")) as f:
            return json.load(f)
    except (FileNotFoundError, ValueError):
        return None


def cancel(spool: str, run: str) -> None:
    open(os.path.join(_mk(spool, "cancel"), run), "w").close()


def cancelled(spool: str, run: str) -> bool:
    return os.path.exists(os.path.join(spool, "cancel", run))


def want_yield(spool: str) -> bool:
    return os.path.exists(os.path.join(spool, "YIELD"))


def request_yield(spool: str) -> None:
    open(os.path.join(_mk(spool), "YIELD"), "w").close()


def clear_yield(spool: str) -> None:
    try:
        os.unlink(os.path.join(spool, "YIELD"))
    except FileNotFoundError:
        pass


def mark_live(spool: str, card: int, model=None, size=None, captions=False) -> None:
    """captions: this session takes caption jobs; written only when True, so every other ready file keeps its bytes"""
    d = dict(pid=os.getpid(), t=time.time())
    if model is not None:
        d["model"] = model
    if size is not None:
        d["size"] = list(size)
    if captions:
        d["captions"] = True
    _put(os.path.join(_mk(spool, "live"), f"c{card}"), d)


def clear_live(spool: str, card: int) -> None:
    try:
        os.unlink(os.path.join(spool, "live", f"c{card}"))
    except FileNotFoundError:
        pass


def _live_file(spool: str, card: int, live_s: float, now=None):
    """-> the ready file's dict while it is fresh AND names a pid that is still alive, else None."""
    p = os.path.join(spool, "live", f"c{card}")
    try:
        fresh = (now if now is not None else time.time()) - os.stat(p).st_mtime <= live_s
        with open(p) as f:
            d = json.load(f)
        pid = int(d["pid"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return d if fresh and os.path.isdir(f"/proc/{pid}") else None


def live(spool: str, card: int, live_s: float, now=None, model=None) -> bool:
    """A session counts only while its ready file is fresh AND names a pid that is still alive; with `model`, only a session serving that model (no model key = FLUX.2)."""
    d = _live_file(spool, card, live_s, now)
    if d is None:
        return False
    return model is None or (d.get("model") or DEFAULT_MODEL) == model


def live_model(spool: str, card: int, live_s: float, now=None):
    """-> the model a live session on this card serves (FLUX.2 when its ready file names none), or None when no session is live."""
    d = _live_file(spool, card, live_s, now)
    return None if d is None else (d.get("model") or DEFAULT_MODEL)


def live_size(spool: str, card: int, live_s: float, now=None):
    """-> (W, H) a live session on this card serves (DEFAULT_SIZE when its ready file names none), or None when no session is live."""
    d = _live_file(spool, card, live_s, now)
    return None if d is None else tuple(d.get("size") or DEFAULT_SIZE)


def live_captions(spool: str, card: int, live_s: float, now=None) -> bool:
    """True when a live session on this card takes caption jobs (its ready file says so)."""
    d = _live_file(spool, card, live_s, now)
    return d is not None and d.get("captions") is True


def idle_peer(spool: str, card: int, job: dict, live_s: float, now=None) -> bool:
    """True when another card's session is live (ready file fresh within `live_s`, pid alive), holds no job, and serves this job's model and size: it would take the job now.
    A session's look-ahead leaves such a job queued for it (h3-warm-both). A session holding a job has an orphan in taken/, so two sessions never yield to each other."""
    try:
        names = os.listdir(os.path.join(spool, "live"))
    except OSError:
        return False
    want = ((job.get("model") or DEFAULT_MODEL), (job.get("w", DEFAULT_SIZE[0]), job.get("h", DEFAULT_SIZE[1])))
    for n in names:
        m = re.fullmatch(r"c(\d+)", n)
        if m is None or int(m.group(1)) == card:
            continue
        peer = int(m.group(1))
        d = _live_file(spool, peer, live_s, now)
        if d is None or orphans(spool, peer):
            continue
        if ((d.get("model") or DEFAULT_MODEL), tuple(d.get("size") or DEFAULT_SIZE)) == want:
            return True
    return False


def foreign(spool: str, accept) -> bool:
    """True when jobs/ holds at least one job of a live (not cancelled) run that `accept` refuses, and none it takes: the session serves the wrong model for what is queued.
    A caption job counts neither way: it waits for the caption card, not for a picture session of another model."""
    jobs = os.path.join(spool, "jobs")
    try:
        names = sorted(n for n in os.listdir(jobs) if _ours(n))
    except FileNotFoundError:
        return False
    theirs = False
    for n in names:
        j = _read(jobs, n)
        if not isinstance(j, dict) or j.get("kind") == CAPTION_KIND or cancelled(spool, _split(n)[0]):
            continue
        if accept(j):
            return False
        theirs = True
    return theirs


def orphans(spool: str, card: int) -> list:
    """Names in taken/c<card>/ that have no result (a session died holding them). A taken file whose result exists is stale and is removed."""
    d, out = os.path.join(spool, "taken", f"c{card}"), []
    try:
        names = sorted(os.listdir(d))
    except FileNotFoundError:
        return out
    for n in names:
        if not _ours(n):
            continue
        run, seq = _split(n)
        if result(spool, run, seq) is None:
            out.append(n)
        else:
            try:
                os.unlink(os.path.join(d, n))
            except FileNotFoundError:
                pass
    return out
