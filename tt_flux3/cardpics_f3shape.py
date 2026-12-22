#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""cardpics_f3shape.py -- FLUX 3 Image Klein token shapes and keys, stdlib only. Shared by h3 (plan-time S check), the prep worker, the CPU oracle and tt_flux3.

  python3 -I cardpics_f3shape.py --selftest

Token counts: one image token per 16x16 px (VAE /8, 2x2 patchify); the text window is the chat-templated prompt length rounded up to a multiple of 80,
capped at 8192 (diffusers modular_pipelines/flux3/encoders.py Flux3TextEncoderStep: pad_multiple=80, max_sequence_length=8192).
The joint sequence the card runs is [img, ref, txt] (attention over one sequence with per-token rope is order-free; P2 of the h3-flux3-port plan).
"""
import hashlib
import math
import sys

S_MAX = 20480            # the largest joint sequence the card path accepts (plan P2: caps the dense per-token modulation at 377 MB)
GRID = 16                # pixels per token side
PAD_MULTIPLE = 80        # text window multiple (encoders.py pad_multiple)
L_MAX = 8192             # text window cap (encoders.py max_sequence_length)
ONEHOT_K = 32            # one-hot segment matrix width: one tile; columns 0..2 = img, ref, txt
SEGMENTS = ("img", "ref", "txt")
CAPTION_KEY_TAG = "f3cap1"

# the merged modulation linears (plan P3): (checkpoint prefix, chunks, index of the scale chunk inside the group). Row order = chunk order of the merged weight.
MOD_SOURCES = {
    "img": (("early_stream_modulations.image.linear", 3, 1), ("single_stream_modulations.image.linear", 3, 1), ("norm_out.linear", 2, 0)),
    "zero": (("early_stream_modulations.txt.linear", 3, 1), ("early_stream_modulations.image_cond.linear", 3, 1),
             ("single_stream_modulations.txt.linear", 3, 1), ("single_stream_modulations.image_cond.linear", 3, 1)),
}


def fit_ref(w, h, area):
    """-> (w, h) a reference is resized to: <= area pixels, both sides a multiple of 16 (floored), aspect kept, never an up-scale. Equal to flux3/f3_cases.fit_ref (a test pins it)."""
    s = min(1.0, (area / (w * h)) ** 0.5)
    fw, fh = max(GRID, int(w * s) // GRID * GRID), max(GRID, int(h * s) // GRID * GRID)
    while fw * fh > area and (fw > GRID or fh > GRID):
        if fw >= fh:
            fw -= GRID
        else:
            fh -= GRID
    return fw, fh


def img_tokens(W, H):
    return (W // GRID) * (H // GRID)


def ref_tokens(sizes):
    """sizes: [(w, h)] as fitted. -> total reference tokens."""
    return sum(img_tokens(w, h) for w, h in sizes)


def txt_len(n_tokens):
    """The padded text window for a chat-templated prompt of n_tokens tokens (encoders.py: min(ceil(n/80)*80, 8192))."""
    if n_tokens <= 0:
        raise ValueError(f"text length {n_tokens} must be > 0")
    return min(math.ceil(n_tokens / PAD_MULTIPLE) * PAD_MULTIPLE, L_MAX)


def stream_plan(n_img, n_ref, L):
    """-> dict(img=n_img, ref=None|n_ref, txt=L, S=...). The ref stream is None at 0 refs, so no zero-length stream ever reaches the device (G-SEG-2).
    Raises ValueError on n_img <= 0, n_ref < 0, L <= 0 or S > S_MAX, before any device op."""
    if n_img <= 0 or n_ref < 0 or L <= 0:
        raise ValueError(f"bad stream lengths img={n_img} ref={n_ref} txt={L}")
    S = n_img + n_ref + L
    if S > S_MAX:
        raise ValueError(f"S = {n_img} + {n_ref} + {L} = {S} > {S_MAX}")
    return dict(img=n_img, ref=n_ref or None, txt=L, S=S)


def onehot_rows(n_img, n_ref, L, k=ONEHOT_K):
    """[S][k] 0/1 rows: token i of the joint sequence [img, ref, txt] has a 1 in its segment's column (0 img, 1 ref, 2 txt)."""
    plan = stream_plan(n_img, n_ref, L)
    rows = []
    for col, n in ((0, plan["img"]), (1, plan["ref"] or 0), (2, plan["txt"])):
        r = [0] * k
        r[col] = 1
        rows.extend(list(r) for _ in range(n))
    return rows


def merged_mod_spec():
    """-> {"img"|"zero": dict(sources, n_chunks, scale_idx)}; scale_idx are the merged chunk indices that get the folded +1 bias."""
    out = {}
    for name, src in MOD_SOURCES.items():
        idx, base = [], 0
        for _, n, s in src:
            idx.append(base + s)
            base += n
        out[name] = dict(sources=src, n_chunks=base, scale_idx=idx)
    return out


def caption_key(prompt_bytes, ref_md5s, index_md5, ref_area=None, engine=None):
    """Cache key of one upsampled caption: md5(prompt bytes, ref md5s in order, the area they are fitted to, upsampler weight-index md5[, engine], tag).
    engine (plan h3-f3-cardcap D10): the caption card's engine id; None (the CPU path) adds nothing, so every CPU key and cache file keeps its bytes."""
    h = hashlib.md5()
    h.update(prompt_bytes)
    for m in ref_md5s:
        h.update(b"\0ref\0" + m.encode())
    if ref_md5s and ref_area is not None:
        h.update(b"\0area\0" + str(ref_area).encode())
    h.update(b"\0idx\0" + index_md5.encode())
    if engine:
        h.update(b"\0engine\0" + engine.encode())
    h.update(b"\0" + CAPTION_KEY_TAG.encode())
    return h.hexdigest()


def typed_key(text_bytes, index_md5):
    """Cache key of one typed caption (h3 look tune): its file holds the words themselves. Refs are left out, they cannot change L, so one text across seeds and refs shares a file; the tag
    keeps it apart from an upsampled caption of the same prompt bytes."""
    return hashlib.md5(text_bytes + b"\0typed\0" + index_md5.encode()).hexdigest()


def pup_index_md5(pup_dir):
    """The upsampler's weight identity for caption_key: md5 over the (path, sha256 | blob id) rows of its FETCH_MANIFEST.json (f3_fetch.py writes it; the repo ships one
    model.safetensors and no index file), else md5 of config.json. Download time is not in it, so a re-fetch of the same weights keeps the key."""
    import json
    import os
    man = os.path.join(pup_dir, "FETCH_MANIFEST.json")
    if os.path.isfile(man):
        rows = sorted((f["path"], f.get("sha256") or f.get("blob_id") or "") for f in json.load(open(man))["files"])
        return hashlib.md5(json.dumps(rows).encode()).hexdigest()
    return hashlib.md5(open(os.path.join(pup_dir, "config.json"), "rb").read()).hexdigest()


def selftest():
    fails = []

    def chk(label, got, want):
        ok = got == want
        print(f"  {'PASS' if ok else 'FAIL'}  {label}" + ("" if ok else f" (got {got!r} want {want!r})"))
        if not ok:
            fails.append(label)

    def raises(fn):
        try:
            fn()
        except ValueError:
            return True
        return False
    chk("img_tokens 1280x704 = 3520", img_tokens(1280, 704), 3520)
    chk("txt_len rounds up to 80, caps at 8192", (txt_len(1), txt_len(80), txt_len(81), txt_len(9000)), (80, 80, 160, 8192))
    chk("stream_plan: 0 refs -> ref None", stream_plan(3520, 0, 400)["ref"], None)
    chk("stream_plan: S = 20480 accepted, 20481 refused", (stream_plan(3520, 20480 - 3520 - 80, 80)["S"], raises(lambda: stream_plan(3520, 20480 - 3520 - 79, 80))), (20480, True))
    chk("stream_plan: L <= 0 refused", raises(lambda: stream_plan(3520, 0, 0)), True)
    rows = onehot_rows(2, 1, 3)
    chk("onehot_rows: [img, img, ref, txt, txt, txt] columns, one 1 per row", ([r.index(1) for r in rows], {sum(r) for r in rows}), ([0, 0, 1, 2, 2, 2], {1}))
    s = merged_mod_spec()
    chk("merged_mod_spec: 8 / 12 chunks, scale {1,4,6} / {1,4,7,10}", (s["img"]["n_chunks"], s["img"]["scale_idx"], s["zero"]["n_chunks"], s["zero"]["scale_idx"]), (8, [1, 4, 6], 12, [1, 4, 7, 10]))
    k = caption_key(b"p", ["a"], "i")
    chk("caption_key changes with prompt, ref list, index", (k != caption_key(b"q", ["a"], "i"), k != caption_key(b"p", ["b"], "i"), k != caption_key(b"p", ["a"], "j")), (True, True, True))
    chk("typed_key: stable, changes with text and index, never a caption_key", (typed_key(b"p", "i") == typed_key(b"p", "i"), typed_key(b"p", "i") != typed_key(b"q", "i"), typed_key(b"p", "i") != typed_key(b"p", "j"), typed_key(b"p", "i") != caption_key(b"p", [], "i")), (True, True, True, True))
    chk("fit_ref: never up-scales, floors to 16", (fit_ref(256, 256, 1 << 20), fit_ref(1001, 777, 1 << 20)), ((256, 256), (992, 768)))
    if fails:
        print(f"cardpics_f3shape.py selftest FAIL {len(fails)}")
        return 1
    print("cardpics_f3shape.py selftest PASS")
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        sys.exit(selftest())
    print(__doc__)
    sys.exit(2)
