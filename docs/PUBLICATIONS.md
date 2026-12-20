# Public Releases & Tenstorrent Ecosystem Publications

Canonical record of every public artifact published for **tt-flux3-1p150** by **[TrevSpacer](https://github.com/TrevSpacer)**.

---

## 1. Live Public Artifacts (Published 2026-12-19)

| Platform | Resource | Live URL | State / Details |
|---|---|---|---|
| **GitHub Repository** | `TrevSpacer/tt-flux3-1p150` | https://github.com/TrevSpacer/tt-flux3-1p150 | Public, Apache-2.0 (`Copyright 2026 TrevSpacer`), DCO-signed commits (`10102414+TrevSpacer@users.noreply.github.com`), topics: `tenstorrent`, `blackhole`, `p150`, `ttnn`, `tt-metal`, `flux3`, `diffusion`, `comfyui` |
| **GitHub Release** | `v1.0.0` | https://github.com/TrevSpacer/tt-flux3-1p150/releases/tag/v1.0.0 | Initial public release (`cb7effd`), full 6-model 1× Blackhole P150 runtime + 4 custom C++ kernels + HTTP server + ComfyUI nodes |
| **Hugging Face Hub** | `TrevSpacer/flux-3-image-klein_p150x1` | https://huggingface.co/TrevSpacer/flux-3-image-klein_p150x1 | `tt-model-catalog` model bundle card (`README.md` + `tt-model.yaml`), Apache-2.0, references upstream BFL weights via `WeightsRef` (zero redistributed weights) |
| **Tenstorrent Directory** | `tenstorrent/tt-awesome` PR #335 | https://github.com/tenstorrent/tt-awesome/pull/335 | Adds `entries/ai-models/tt-flux3-1p150.json` (`affiliation: "community"`, `author: "TrevSpacer"`, categories `["ai-models", "kernels"]`); passed `scripts/validate.py` with 0 errors |
| **Tenstorrent Discussions** | `tenstorrent/tt-metal` Discussion #70654 | https://github.com/tenstorrent/tt-metal/discussions/70654 | Show and tell announcement with silicon-verified 1× P150 timings, 6-model breakdown, and ComfyUI links |
| **Upstream `tt-metal` Issue** | `tenstorrent/tt-metal` Issue #70655 | https://github.com/tenstorrent/tt-metal/issues/70655 | Bug report: `Conv2d` `slice_params` / `slice_default` applies stride-1 width slicing to stride-2 `VaeDownsampler` convs (`512×512` crash) |
| **Upstream `tt-metal` PR** | `tenstorrent/tt-metal` Draft PR #70656 | https://github.com/tenstorrent/tt-metal/pull/70656 | Minimal DCO-signed fix in `models/tt_dit/layers/conv2d.py` (`if self.stride == (1, 1) else None`), linked to `#70655` and `TrevSpacer/tt-flux3-1p150` |

---

## 2. What Is Published Where (and Why)

### GitHub (`https://github.com/TrevSpacer/tt-flux3-1p150`)
- **Contains:** Full Python runtime (`tt_flux3/`), 4 JIT-compiled Blackhole C++ `generic_op` kernels (`tt_flux3/flux3_bh_kernels.py`), ComfyUI custom nodes & 3 workflows (`comfyui/`), engineering notes & prompting templates (`docs/`), showcase images (`assets/`), release hygiene & node unit tests (`tests/`, `comfyui/tests/`), and ecosystem metadata (`community/`).
- **Attribution files:** `LICENSE` (Apache-2.0), `NOTICE` (upstream BFL/Qwen/Tenstorrent license boundaries), `CITATION.cff` (enables GitHub's "Cite this repository" widget), `pyproject.toml`.
- **Does NOT contain:** Any model weights (users download gated weights directly from `black-forest-labs/flux-3-image-klein` and optionally `black-forest-labs/flux-3-image-klein-pup`).

### Hugging Face (`https://huggingface.co/TrevSpacer/flux-3-image-klein_p150x1`)
- **Contains:** Model card (`community/hf-bundle/README.md`) with `tt-model-catalog` YAML frontmatter + machine-readable manifest (`community/hf-bundle/tt-model.yaml`) pinning `ttnn 0.81.1`, `tt-metal` commit `d80d9482a418cf04ddcbeecf6adb67010d3091e6`, upstream Hugging Face weight repo revisions, HTTP endpoints, and verified 1× P150 benchmark numbers.
- **Purpose:** Discovery in the Tenstorrent `tt-model-catalog` ecosystem without duplicating 30 GB of upstream weights.

### Upstream Tenstorrent Repos
- **`tenstorrent/tt-awesome` (#335):** Community directory listing so Blackhole P150 owners browsing Tenstorrent's official awesome list find `tt-flux3-1p150` under **AI & Models** and **Custom Kernels**.
- **`tenstorrent/tt-metal` (#70654, #70655, #70656):** Community Show & Tell discussion plus a focused, single-purpose bug-fix PR for `tt_dit`'s strided `Conv2d` slicing bug discovered during the 1-card FLUX 3 bring-up.

---

## 3. Updating Future Releases (`v1.x.y`)

1. Run the verification gate before committing:
   ```bash
   python3 -m unittest discover -s tests -v
   python3 -m unittest discover -s comfyui/tests -v
   ```
2. Commit with DCO sign-off (`git commit -s`), tag (`git tag -a v1.x.y -m "..."`), and push to GitHub:
   ```bash
   git push origin main --tags
   ```
3. If `community/hf-bundle/` changed, sync it to Hugging Face:
   ```bash
   hf upload TrevSpacer/flux-3-image-klein_p150x1 ./community/hf-bundle . \
     --repo-type model --commit-message "Sync tt-model-catalog card for v1.x.y"
   ```
