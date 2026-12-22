# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""Central path and runtime configuration for tt-flux3-1p150.

Resolves model weights, caches, and TT-Metal paths from environment variables
with portable defaults under ~/.cache/tt-flux3-1p150.
"""
from __future__ import annotations

import os
import sys

DEFAULT_CACHE_ROOT = os.path.expanduser(
    os.environ.get("FLUX3_CACHE_ROOT", "~/.cache/tt-flux3-1p150")
)
DEFAULT_MODEL_DIR = os.environ.get(
    "FLUX3_MODEL_DIR",
    os.path.join(DEFAULT_CACHE_ROOT, "models", "flux-3-image-klein"),
)
DEFAULT_PUP_DIR = os.environ.get(
    "FLUX3_PUP_DIR",
    os.path.join(DEFAULT_CACHE_ROOT, "models", "flux-3-image-klein-pup"),
)
DEFAULT_PUP_CACHE = os.environ.get(
    "FLUX3_PUP_CACHE",
    os.path.join(DEFAULT_CACHE_ROOT, "pup_cache_bfp8"),
)
DEFAULT_KERNEL_DIR = os.environ.get(
    "FLUX3_KERNEL_DIR",
    os.path.join(DEFAULT_CACHE_ROOT, "bh_kernels"),
)
DEFAULT_OUT_DIR = os.environ.get(
    "FLUX3_OUT_DIR",
    os.path.join(os.getcwd(), "out"),
)
DEFAULT_SERVER_HOST = os.environ.get("FLUX3_HOST", "127.0.0.1")
DEFAULT_SERVER_PORT = int(os.environ.get("FLUX3_PORT", "8199"))

FLUX3_HF_REPO = "black-forest-labs/flux-3-image-klein"
FLUX3_PUP_HF_REPO = "black-forest-labs/flux-3-image-klein-pup"


def bootstrap_sys_path() -> None:
    """Ensure local package directory and TT_METAL_HOME are on sys.path."""
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    if pkg_dir not in sys.path:
        sys.path.insert(0, pkg_dir)
    tt_metal_home = os.environ.get("TT_METAL_HOME", "").strip()
    if tt_metal_home and os.path.isdir(tt_metal_home) and tt_metal_home not in sys.path:
        sys.path.insert(0, tt_metal_home)
