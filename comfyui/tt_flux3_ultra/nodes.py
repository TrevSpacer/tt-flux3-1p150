"""ComfyUI custom nodes for the FLUX 3 Image Klein Ultra-v2 HTTP server (1x Blackhole P150).

Pure stdlib HTTP client (urllib) + ComfyUI's built-in torch/numpy/PIL.
Dispatches generation and prompt upsampling to FLUX3_SERVER_URL (default http://127.0.0.1:8199).
"""
from __future__ import annotations

import base64
import io
import json
import os
import urllib.error
import urllib.request

import numpy as np
import torch
from PIL import Image

# --- Constants & Data-Driven Tables (Rule 2) ---
DEFAULT_SERVER_URL = os.environ.get("FLUX3_SERVER_URL", "http://127.0.0.1:8199")

# Ordered (key, friendly ComfyUI dropdown label) table — keeps raw keys backward-compatible!
PROFILE_TABLE: tuple[tuple[str, str], ...] = (
    ("ultra",       "ultra — Best Quality (16 steps, ~9.2s 2K) [Default]"),
    ("direct10",    "direct10 — Fast Draft (10 steps, ~5.3s 2K / 2.4s 1K)"),
    ("quality",     "quality — Balanced Fast (12 steps, ~7.7s 2K)"),
    ("fast16",      "fast16 — Fast 16-Step (16 steps, ~8.3s 2K)"),
    ("balanced",    "balanced — High Precision SDPA (16 steps, ~9.7s 2K)"),
    ("ultra_exact", "ultra_exact — Max Fidelity Reference (16 steps, ~10.2s 2K)"),
)
PROFILE_LABELS = [label for _, label in PROFILE_TABLE]
PROFILE_LABEL_TO_KEY = {label: key for key, label in PROFILE_TABLE}
PROFILE_VALID_KEYS = frozenset(key for key, _ in PROFILE_TABLE)
DEFAULT_PROFILE_LABEL = PROFILE_LABELS[0]

# Ordered resolution presets (all multiples of 16, verified on 1x Blackhole P150)
CUSTOM_RESOLUTION_LABEL = "Custom (use width & height below)"
RESOLUTION_PRESETS: dict[str, tuple[int, int] | None] = {
    "2K Widescreen 16:9 (2048x1120) [Default]": (2048, 1120),
    "2K Portrait 9:16 (1120x2048)":             (1120, 2048),
    "2K Square 1:1 (1536x1536)":                (1536, 1536),
    "2K Cinema 21:9 (2304x992)":                (2304, 992),
    "2K Classic 4:3 (1792x1344)":               (1792, 1344),
    "1K Square Fast (1024x1024)":               (1024, 1024),
    "1K Widescreen Fast (1280x720)":            (1280, 720),
    "1K Portrait Fast (720x1280)":              (720, 1280),
    CUSTOM_RESOLUTION_LABEL:                    None,
}
RESOLUTION_LABELS = list(RESOLUTION_PRESETS.keys())
DEFAULT_RESOLUTION_LABEL = RESOLUTION_LABELS[0]

DEFAULT_WIDTH = 2048
DEFAULT_HEIGHT = 1120
MIN_DIM_PX = 256
MAX_DIM_PX = 3072
DIM_STEP_PX = 16

DEFAULT_SEED = 2601
MAX_SEED = 2_147_483_647

DEFAULT_PUP_MAX_NEW = 256
MIN_PUP_MAX_NEW = 16
MAX_PUP_MAX_NEW = 1024
PUP_STEP = 16

DEFAULT_REF_AREA = 262_144
MIN_REF_AREA = 65_536
MAX_REF_AREA = 1_048_576
REF_AREA_STEP = 16_384
MAX_REFS = 10

DEFAULT_TIMEOUT_S = 180
MIN_TIMEOUT_S = 15
MAX_TIMEOUT_S = 600
TIMEOUT_STEP_S = 15

UINT8_MAX = 255.0
RGB_CHANNELS = 3
COMFY_IMAGE_NDIM = 4
SINGLE_IMAGE_NDIM = 3


def resolve_profile_key(profile: str) -> str:
    """Map either a friendly dropdown label or a raw profile key ('ultra', 'direct10', ...) to the API key."""
    if profile in PROFILE_LABEL_TO_KEY:
        return PROFILE_LABEL_TO_KEY[profile]
    if profile in PROFILE_VALID_KEYS:
        return profile
    raise ValueError(f"unknown profile {profile!r}; choose from {sorted(PROFILE_VALID_KEYS)}")


def resolve_dimensions(resolution: str, custom_width: int, custom_height: int) -> tuple[int, int]:
    """Return (width, height) from a named preset or Custom width/height inputs."""
    if resolution in RESOLUTION_PRESETS:
        dims = RESOLUTION_PRESETS[resolution]
        if dims is not None:
            return dims
        return int(custom_width), int(custom_height)
    raise ValueError(f"unknown resolution preset {resolution!r}; choose from {RESOLUTION_LABELS}")


def validate_generate_args(
    prompt: str,
    profile: str,
    width: int,
    height: int,
    pup_max_new_tokens: int,
) -> str:
    """Fail fast on invalid FLUX 3 parameters before hitting the network; returns normalized profile key."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    profile_key = resolve_profile_key(profile)
    if width < MIN_DIM_PX or width > MAX_DIM_PX or height < MIN_DIM_PX or height > MAX_DIM_PX:
        raise ValueError(
            f"width/height must be in [{MIN_DIM_PX}, {MAX_DIM_PX}], got {width}x{height}"
        )
    if width % DIM_STEP_PX != 0 or height % DIM_STEP_PX != 0:
        raise ValueError(
            f"width/height must be multiples of {DIM_STEP_PX}, got {width}x{height}"
        )
    if not (MIN_PUP_MAX_NEW <= pup_max_new_tokens <= MAX_PUP_MAX_NEW):
        raise ValueError(
            f"pup_max_new_tokens must be in [{MIN_PUP_MAX_NEW}, {MAX_PUP_MAX_NEW}]"
        )
    return profile_key


def _tensor_slice_to_png_b64(frame: torch.Tensor) -> str:
    arr = frame.detach().cpu().float().clamp(0.0, 1.0).numpy()
    if arr.shape[-1] > RGB_CHANNELS:
        arr = arr[..., :RGB_CHANNELS]
    u8 = np.rint(arr * UINT8_MAX).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(u8, mode="RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def comfy_images_to_b64_list(images: list[torch.Tensor | None]) -> list[str]:
    """Convert one or more optional ComfyUI IMAGE tensors ([B,H,W,C]) to base64 PNG strings."""
    encoded: list[str] = []
    for tensor in images:
        if tensor is None:
            continue
        if tensor.ndim == COMFY_IMAGE_NDIM:
            for idx in range(int(tensor.shape[0])):
                encoded.append(_tensor_slice_to_png_b64(tensor[idx]))
        elif tensor.ndim == SINGLE_IMAGE_NDIM:
            encoded.append(_tensor_slice_to_png_b64(tensor))
        else:
            raise ValueError(f"expected 3D or 4D ComfyUI IMAGE tensor, got shape {tuple(tensor.shape)}")
    if len(encoded) > MAX_REFS:
        raise ValueError(f"too many reference images ({len(encoded)}); maximum supported is {MAX_REFS}")
    return encoded


def png_b64_to_comfy_image(png_b64: str) -> torch.Tensor:
    """Decode base64 PNG from tt01 into a ComfyUI [1, H, W, 3] float32 tensor in [0, 1]."""
    raw = base64.b64decode(png_b64)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / UINT8_MAX
    return torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0)


def _post_json(url: str, payload: dict, timeout_s: int) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        try:
            err_msg = json.loads(detail).get("error", detail)
        except Exception:
            err_msg = detail
        raise RuntimeError(f"FLUX 3 server HTTP {exc.code} at {url}: {err_msg}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Cannot reach FLUX 3 server at {url} ({exc.reason}). "
            "Check `systemctl --user status flux3.service` on tt01."
        ) from exc
    if not data.get("ok"):
        raise RuntimeError(f"FLUX 3 server returned error: {data.get('error', data)}")
    return data


class TTFlux3Generate:
    """Generate 2K/1K images or 1..10-ref I2I edits via tt01's FLUX 3 Ultra-v2 P150 server."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": "Describe what you want to generate (or edit, when reference images are connected).",
                    },
                ),
                "profile": (
                    PROFILE_LABELS,
                    {
                        "default": DEFAULT_PROFILE_LABEL,
                        "tooltip": "Draft fast with direct10 (~5.3s 2K), then switch to ultra (~9.2s 2K) for final quality!",
                    },
                ),
                "resolution": (
                    RESOLUTION_LABELS,
                    {
                        "default": DEFAULT_RESOLUTION_LABEL,
                        "tooltip": "Pick a preset aspect ratio, or choose 'Custom' to use width & height below.",
                    },
                ),
                "seed": ("INT", {"default": DEFAULT_SEED, "min": 0, "max": MAX_SEED}),
                "auto_upsample": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Turn ON if you only typed a short idea (adds ~13s on-card 9B prompt expansion).",
                    },
                ),
            },
            "optional": {
                "ref_image_1": ("IMAGE", {"tooltip": "Optional I2I reference image (or ImageBatch up to 10 refs)"}),
                "ref_image_2": ("IMAGE", {"tooltip": "Optional 2nd I2I reference image"}),
                "ref_image_3": ("IMAGE", {"tooltip": "Optional 3rd I2I reference image"}),
                "width": (
                    "INT",
                    {
                        "default": DEFAULT_WIDTH,
                        "min": MIN_DIM_PX,
                        "max": MAX_DIM_PX,
                        "step": DIM_STEP_PX,
                        "tooltip": "Only used when resolution = 'Custom (use width & height below)'",
                    },
                ),
                "height": (
                    "INT",
                    {
                        "default": DEFAULT_HEIGHT,
                        "min": MIN_DIM_PX,
                        "max": MAX_DIM_PX,
                        "step": DIM_STEP_PX,
                        "tooltip": "Only used when resolution = 'Custom (use width & height below)'",
                    },
                ),
                "pup_max_new_tokens": (
                    "INT",
                    {"default": DEFAULT_PUP_MAX_NEW, "min": MIN_PUP_MAX_NEW, "max": MAX_PUP_MAX_NEW, "step": PUP_STEP},
                ),
                "ref_area": (
                    "INT",
                    {"default": DEFAULT_REF_AREA, "min": MIN_REF_AREA, "max": MAX_REF_AREA, "step": REF_AREA_STEP},
                ),
                "server_url": (
                    "STRING",
                    {"default": DEFAULT_SERVER_URL, "tooltip": "tt01 FLUX 3 Ultra-v2 HTTP server URL (auto-configured)"},
                ),
                "timeout_s": (
                    "INT",
                    {"default": DEFAULT_TIMEOUT_S, "min": MIN_TIMEOUT_S, "max": MAX_TIMEOUT_S, "step": TIMEOUT_STEP_S},
                ),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("image", "used_prompt", "metrics_json")
    FUNCTION = "generate"
    CATEGORY = "Tenstorrent/FLUX3"
    DESCRIPTION = (
        "FLUX 3 Image Klein Ultra-v2 on tt01 (1x Blackhole P150, all 6 models resident). "
        "Pick a speed/quality profile and resolution preset, optionally connect 1..10 reference images."
    )

    def generate(
        self,
        prompt: str,
        profile: str = DEFAULT_PROFILE_LABEL,
        resolution: str = DEFAULT_RESOLUTION_LABEL,
        seed: int = DEFAULT_SEED,
        auto_upsample: bool = False,
        ref_image_1=None,
        ref_image_2=None,
        ref_image_3=None,
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        pup_max_new_tokens: int = DEFAULT_PUP_MAX_NEW,
        ref_area: int = DEFAULT_REF_AREA,
        server_url: str = DEFAULT_SERVER_URL,
        timeout_s: int = DEFAULT_TIMEOUT_S,
    ):
        eff_w, eff_h = resolve_dimensions(resolution, width, height)
        profile_key = validate_generate_args(prompt, profile, eff_w, eff_h, int(pup_max_new_tokens))
        ref_b64 = comfy_images_to_b64_list([ref_image_1, ref_image_2, ref_image_3])
        payload: dict = {
            "prompt": prompt,
            "profile": profile_key,
            "width": eff_w,
            "height": eff_h,
            "seed": int(seed),
            "auto_upsample": bool(auto_upsample),
            "pup_max_new_tokens": int(pup_max_new_tokens),
            "ref_area": int(ref_area),
        }
        if ref_b64:
            payload["ref_b64"] = ref_b64

        url = f"{server_url.rstrip('/')}/generate"
        resp = _post_json(url, payload, int(timeout_s))
        image_tensor = png_b64_to_comfy_image(resp["png_b64"])
        metrics = resp.get("metrics") or {}
        used_prompt = metrics.get("upsampled_prompt") or prompt
        return (image_tensor, used_prompt, json.dumps(metrics, indent=2))


class TTFlux3UpsamplePrompt:
    """Standalone on-card Qwen3.5-9B Prompt Upsampler (PUP) on tt01 (~13s)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": "Type a short idea (e.g. 'a red fox in a snowy pine forest at dawn').",
                    },
                ),
                "max_new_tokens": (
                    "INT",
                    {"default": DEFAULT_PUP_MAX_NEW, "min": MIN_PUP_MAX_NEW, "max": MAX_PUP_MAX_NEW, "step": PUP_STEP},
                ),
            },
            "optional": {
                "ref_image_1": ("IMAGE", {"tooltip": "Optional I2I reference image for vision-grounded upsampling"}),
                "ref_image_2": ("IMAGE", {"tooltip": "Optional 2nd reference image"}),
                "ref_image_3": ("IMAGE", {"tooltip": "Optional 3rd reference image"}),
                "ref_area": (
                    "INT",
                    {"default": DEFAULT_REF_AREA, "min": MIN_REF_AREA, "max": MAX_REF_AREA, "step": REF_AREA_STEP},
                ),
                "server_url": (
                    "STRING",
                    {"default": DEFAULT_SERVER_URL, "tooltip": "tt01 FLUX 3 Ultra-v2 HTTP server URL (auto-configured)"},
                ),
                "timeout_s": (
                    "INT",
                    {"default": DEFAULT_TIMEOUT_S, "min": MIN_TIMEOUT_S, "max": MAX_TIMEOUT_S, "step": TIMEOUT_STEP_S},
                ),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("upsampled_prompt", "metrics_json")
    FUNCTION = "upsample"
    CATEGORY = "Tenstorrent/FLUX3"
    DESCRIPTION = (
        "Expands a short idea (with optional reference images) into a detailed photographic prompt on tt01 (~13s). "
        "Wire upsampled_prompt into TT FLUX 3 Ultra-v2 Generate to reuse across multiple seeds and profiles!"
    )

    def upsample(
        self,
        prompt: str,
        max_new_tokens: int = DEFAULT_PUP_MAX_NEW,
        ref_image_1=None,
        ref_image_2=None,
        ref_image_3=None,
        ref_area: int = DEFAULT_REF_AREA,
        server_url: str = DEFAULT_SERVER_URL,
        timeout_s: int = DEFAULT_TIMEOUT_S,
    ):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if not (MIN_PUP_MAX_NEW <= int(max_new_tokens) <= MAX_PUP_MAX_NEW):
            raise ValueError(
                f"max_new_tokens must be in [{MIN_PUP_MAX_NEW}, {MAX_PUP_MAX_NEW}]"
            )
        ref_b64 = comfy_images_to_b64_list([ref_image_1, ref_image_2, ref_image_3])
        payload: dict = {
            "prompt": prompt,
            "max_new_tokens": int(max_new_tokens),
            "ref_area": int(ref_area),
        }
        if ref_b64:
            payload["ref_b64"] = ref_b64

        url = f"{server_url.rstrip('/')}/upsample"
        resp = _post_json(url, payload, int(timeout_s))
        return (resp["upsampled_prompt"], json.dumps(resp.get("metrics") or {}, indent=2))


NODE_CLASS_MAPPINGS = {
    "TTFlux3Generate": TTFlux3Generate,
    "TTFlux3UpsamplePrompt": TTFlux3UpsamplePrompt,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TTFlux3Generate": "TT FLUX 3 Ultra-v2 Generate",
    "TTFlux3UpsamplePrompt": "TT FLUX 3 9B Prompt Upsampler (PUP)",
}
