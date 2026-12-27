# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""ComfyUI custom nodes for the FLUX 3 Image Klein Ultra-v2 HTTP server (1x Blackhole P150).

Pure stdlib HTTP client (urllib) + ComfyUI's built-in torch/numpy/PIL.
Dispatches generation and prompt upsampling to FLUX3_SERVER_URL (default http://127.0.0.1:8199).
"""
from __future__ import annotations

import base64
import io
import ipaddress
import json
import os
from pathlib import Path
import socket
import stat
import urllib.error
import urllib.parse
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
    "QHD 16:9 Max Multi-Ref (2560x1440)":       (2560, 1440),
    "3K Wide Pure T2I Only (3072x1536)":        (3072, 1536),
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

DEFAULT_PUP_MAX_NEW = 512
MIN_PUP_MAX_NEW = 16
MAX_PUP_MAX_NEW = 1024
PUP_STEP = 16

REF_AREA_256 = 65_536
REF_AREA_512 = 262_144
REF_AREA_768 = 589_824
REF_AREA_1MP = 1_048_576
DEFAULT_REF_AREA = REF_AREA_512
MIN_REF_AREA = REF_AREA_256
MAX_REF_AREA = REF_AREA_1MP
REF_AREA_STEP = 16_384
MAX_REFS = 10

AUTO_REF_AREA_LABEL = "Auto — Smart Safe (768² for 1-4 square, 512² for 5+ or wide) [Default]"
REF_AREA_TABLE: tuple[tuple[int | None, str], ...] = (
    (None,         AUTO_REF_AREA_LABEL),
    (REF_AREA_768, "768² Sharp Pro (589,824 — 1-4 square refs, +30% sharp)"),
    (REF_AREA_1MP, "1MP Hero Macro (1,048,576 — 1-2 square refs)"),
    (REF_AREA_512, "512² Standard / Wide-Safe (262,144 — 5-10 or 16:9 refs)"),
    (REF_AREA_256, "256² Fast Low-Token (65,536 — draft only)"),
)
REF_AREA_LABELS = [label for _, label in REF_AREA_TABLE]
REF_AREA_LABEL_TO_INT = {label: val for val, label in REF_AREA_TABLE}
DEFAULT_REF_AREA_LABEL = REF_AREA_LABELS[0]

AUTO_SHARP_MAX_REFS = 4
AUTO_SQUARE_MAX_ASPECT = 1.35
QHD_PIXEL_THRESHOLD = 3_000_000
AUTO_QHD_SHARP_MAX_REFS = 1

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


def _inspect_ref_tensors(images: list[torch.Tensor | None] | None) -> tuple[int, bool]:
    """Return (total_ref_count, has_wide_or_tall_ref) across optional 3D/4D ComfyUI IMAGE tensors."""
    count = 0
    has_wide = False
    for tensor in images or []:
        if tensor is None:
            continue
        if tensor.ndim == COMFY_IMAGE_NDIM:
            b, h, w = int(tensor.shape[0]), int(tensor.shape[1]), int(tensor.shape[2])
            count += b
        elif tensor.ndim == SINGLE_IMAGE_NDIM:
            h, w = int(tensor.shape[0]), int(tensor.shape[1])
            count += 1
        else:
            continue
        short_side = max(1, min(h, w))
        if max(h, w) / short_side > AUTO_SQUARE_MAX_ASPECT:
            has_wide = True
    return count, has_wide


def resolve_ref_area(
    ref_area: str | int,
    images: list[torch.Tensor | None] | None = None,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
) -> int:
    """Map a ref_area preset label (including Auto — Smart Safe) or legacy integer to a safe pixel area."""
    if isinstance(ref_area, int) and not isinstance(ref_area, bool):
        val = ref_area
    elif isinstance(ref_area, str):
        key = ref_area.strip()
        if key == AUTO_REF_AREA_LABEL or key.lower() == "auto":
            n_refs, has_wide = _inspect_ref_tensors(images)
            if n_refs == 0:
                return REF_AREA_512
            is_qhd = (int(width) * int(height)) >= QHD_PIXEL_THRESHOLD
            max_sharp = AUTO_QHD_SHARP_MAX_REFS if is_qhd else AUTO_SHARP_MAX_REFS
            if has_wide or n_refs > max_sharp:
                return REF_AREA_512
            return REF_AREA_768
        if key in REF_AREA_LABEL_TO_INT:
            mapped = REF_AREA_LABEL_TO_INT[key]
            assert mapped is not None
            return mapped
        try:
            val = int(key)
        except ValueError as exc:
            raise ValueError(
                f"unknown ref_area {ref_area!r}; choose from {REF_AREA_LABELS} or an integer in [{MIN_REF_AREA}, {MAX_REF_AREA}]"
            ) from exc
    else:
        raise ValueError(f"ref_area must be a preset string or int, got {type(ref_area).__name__}")

    if not (MIN_REF_AREA <= val <= MAX_REF_AREA):
        raise ValueError(f"ref_area must be in [{MIN_REF_AREA}, {MAX_REF_AREA}], got {val}")
    return val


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


DEFAULT_STACK_API_URL = os.environ.get("H3_VIDEO_SERVER_URL", "http://127.0.0.1:8197")
DEFAULT_OWNER_TOKEN_FILE = str(Path.home() / ".config" / "h3-video-api" / "owner.token")
OWNER_TOKEN_HEADER = "X-H3-Owner-Token"
MAX_OWNER_TOKEN_BYTES = 256
STACK_HEALTH_PROBE_TIMEOUT_S = 2.0
STACK_SWITCH_DEFAULT_TIMEOUT_S = 180
STACK_SWITCH_CLIENT_MARGIN_S = 15
LOCAL_IMAGE_BACKEND_PORT = 8199
LOCAL_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
H3_IMAGE_HEALTH_SERVICE = "minimax-h3-image-4p150"
HTTP_STATUS_OK = 200
STACK_ERROR_PREVIEW_CHARS = 300
_STACK_HTTP_FN = None


def _std_stack_http_call(
    method: str,
    url: str,
    body: bytes | None = None,
    timeout_s: float = 30.0,
    headers: dict[str, str] | None = None,
) -> tuple[int, bytes, dict[str, str]]:
    hdrs: dict[str, str] = {}
    if body is not None:
        hdrs["Content-Type"] = "application/json"
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=body, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
            return int(resp.status), resp.read(), {k.lower(): v for k, v in resp.headers.items()}
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read(), {k.lower(): v for k, v in (exc.headers.items() if exc.headers else ())}


def _is_local_8199_url(server_url: str) -> bool:
    parsed = urllib.parse.urlparse(server_url.strip())
    if parsed.scheme != "http" or parsed.port != LOCAL_IMAGE_BACKEND_PORT:
        return False
    host = (parsed.hostname or "").strip().lower()
    if not host or host in ("0.0.0.0", "::"):
        return False
    if host in LOCAL_LOOPBACK_HOSTS:
        return True
    env_hosts: set[str] = set()
    comfy_listen = (os.environ.get("COMFY_LISTEN") or "").strip().lower()
    if comfy_listen and comfy_listen not in ("0.0.0.0", "::"):
        env_hosts.add(comfy_listen)
    for item in (os.environ.get("H3_STACK_LOCAL_HOSTS") or "").split(","):
        cleaned = item.strip().lower()
        if cleaned and cleaned not in ("0.0.0.0", "::"):
            env_hosts.add(cleaned)
    if host in env_hosts:
        return True
    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        return False
    if ip_obj.is_unspecified or ip_obj.is_multicast:
        return False
    fam = socket.AF_INET6 if isinstance(ip_obj, ipaddress.IPv6Address) else socket.AF_INET
    s = socket.socket(fam, socket.SOCK_DGRAM)
    try:
        s.bind((str(ip_obj), 0))
        return True
    except OSError:
        return False
    finally:
        s.close()


def _get_current_comfy_prompt_id() -> str | None:
    try:
        from comfy_execution.utils import current_prompt_id, get_executing_context  # type: ignore

        pid = current_prompt_id.get()
        if pid:
            return str(pid)
        ctx = get_executing_context()
        if ctx is not None and getattr(ctx, "prompt_id", None):
            return str(ctx.prompt_id)
    except Exception:
        pass
    try:
        import server  # type: ignore

        inst = getattr(server, "PromptServer", None)
        inst = getattr(inst, "instance", None) if inst is not None else None
        pid = getattr(inst, "last_prompt_id", None) if inst is not None else None
        if pid:
            return str(pid)
    except Exception:
        pass
    return None


def _read_owner_token() -> str | None:
    tok_path = (os.environ.get("H3_OWNER_TOKEN_FILE") or DEFAULT_OWNER_TOKEN_FILE).strip()
    if not tok_path:
        return None
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(tok_path, flags)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_OWNER_TOKEN_BYTES:
            os.close(fd)
            return None
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            tok = fh.read(MAX_OWNER_TOKEN_BYTES + 1).strip()
        return tok or None
    except OSError:
        try:
            os.close(fd)
        except OSError:
            pass
        return None


def _format_stack_http_error(code: int, raw: bytes, target: str) -> str:
    txt = raw.decode("utf-8", errors="replace").strip()
    detail = txt[:STACK_ERROR_PREVIEW_CHARS]
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            detail = str(obj.get("error") or detail)
            if obj.get("retry_after_s") is not None and "retry" not in detail.lower():
                detail = f"{detail} (retry_after_s={obj['retry_after_s']})"
    except Exception:
        pass
    return f"Cannot switch local stack to {target!r} (HTTP {code}): {detail}"


def _ensure_local_flux3_stack(
    server_url: str,
    *,
    stack_api_url: str | None = None,
    switch_timeout_s: int = STACK_SWITCH_DEFAULT_TIMEOUT_S,
    http_fn=None,
) -> None:
    """Auto-switch local :8199 from MiniMax-H3-Image (or down) to FLUX 3 via :8197/stack."""
    if not _is_local_8199_url(server_url):
        return
    parsed = urllib.parse.urlparse(server_url.strip())
    base_8199 = f"{parsed.scheme}://{parsed.netloc}"
    call = http_fn if http_fn is not None else (_STACK_HTTP_FN if _STACK_HTTP_FN is not None else _std_stack_http_call)
    saw_h3image = False
    try:
        code, raw, _hdrs = call("GET", f"{base_8199}/health", None, STACK_HEALTH_PROBE_TIMEOUT_S, None)
        if code == HTTP_STATUS_OK:
            obj = json.loads(raw.decode("utf-8"))
            if isinstance(obj, dict) and obj.get("ok") is True:
                if str(obj.get("service") or "") != H3_IMAGE_HEALTH_SERVICE:
                    return
                saw_h3image = True
    except Exception:
        pass

    api_base = (stack_api_url or os.environ.get("H3_VIDEO_SERVER_URL") or DEFAULT_STACK_API_URL).strip().rstrip("/")
    print("[tt-flux3] Switching local stack -> flux3 (~25-60s)...", flush=True)
    payload: dict = {"stack": "flux3"}
    headers: dict[str, str] = {}
    api_parsed = urllib.parse.urlparse(api_base)
    if api_parsed.scheme == "http" and (api_parsed.hostname or "").strip().lower() in LOCAL_LOOPBACK_HOSTS:
        tok = _read_owner_token()
        if tok:
            headers[OWNER_TOKEN_HEADER] = tok
            pid = _get_current_comfy_prompt_id()
            if pid:
                payload["caller_prompt_id"] = pid
    try:
        sc, sraw, _sh = call(
            "POST",
            f"{api_base}/stack",
            json.dumps(payload).encode("utf-8"),
            int(switch_timeout_s) + STACK_SWITCH_CLIENT_MARGIN_S,
            headers,
        )
    except Exception as exc:
        if saw_h3image:
            raise RuntimeError(f"Failed to contact stack switch gateway at {api_base}/stack: {exc}") from exc
        # Standalone FLUX 3 host without :8197 gateway: let normal _post_json surface the :8199 error.
        return
    if sc != HTTP_STATUS_OK:
        raise RuntimeError(_format_stack_http_error(sc, sraw, "flux3"))
    try:
        resp = json.loads(sraw.decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Invalid JSON from {api_base}/stack: {exc}") from exc
    if not isinstance(resp, dict) or not resp.get("ok"):
        raise RuntimeError(_format_stack_http_error(sc, sraw, "flux3"))
    print(f"[tt-flux3] Stack ready: flux3 ({resp.get('elapsed_s', 0.0)}s)", flush=True)


def _post_json(url: str, payload: dict, timeout_s: int) -> dict:
    _ensure_local_flux3_stack(url, switch_timeout_s=max(STACK_SWITCH_DEFAULT_TIMEOUT_S, int(timeout_s)))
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
                        "tooltip": "Turn ON only for short 5-30w T2I ideas (uses 512 tokens). Keep OFF for detailed prompts, BBox JSON, and ALL I2I/Multi-Ref!",
                    },
                ),
            },
            "optional": {
                "ref_image_1": ("IMAGE", {"tooltip": "Optional I2I reference image (or ImageBatch up to 10 refs)"}),
                "ref_image_2": ("IMAGE", {"tooltip": "Optional 2nd I2I reference image"}),
                "ref_image_3": ("IMAGE", {"tooltip": "Optional 3rd I2I reference image"}),
                "ref_image_4": ("IMAGE", {"tooltip": "Optional 4th I2I reference image (e.g. Face A + Traits B + Style 1 + Style 2)"}),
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
                    {
                        "default": DEFAULT_PUP_MAX_NEW,
                        "min": MIN_PUP_MAX_NEW,
                        "max": MAX_PUP_MAX_NEW,
                        "step": PUP_STEP,
                        "tooltip": "Default 512 prevents mid-sentence truncation when auto_upsample is ON.",
                    },
                ),
                "ref_area": (
                    REF_AREA_LABELS,
                    {
                        "default": DEFAULT_REF_AREA_LABEL,
                        "tooltip": "Auto picks 768² (+30% sharp) for 1-4 square refs and 512² for 5+ refs or 16:9 wide refs (prevents L1_SMALL OOM).",
                    },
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
        ref_image_4=None,
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        pup_max_new_tokens: int = DEFAULT_PUP_MAX_NEW,
        ref_area: str | int = DEFAULT_REF_AREA_LABEL,
        server_url: str = DEFAULT_SERVER_URL,
        timeout_s: int = DEFAULT_TIMEOUT_S,
    ):
        eff_w, eff_h = resolve_dimensions(resolution, width, height)
        profile_key = validate_generate_args(prompt, profile, eff_w, eff_h, int(pup_max_new_tokens))
        ref_inputs = [ref_image_1, ref_image_2, ref_image_3, ref_image_4]
        eff_ref_area = resolve_ref_area(ref_area, ref_inputs, eff_w, eff_h)
        ref_b64 = comfy_images_to_b64_list(ref_inputs)
        payload: dict = {
            "prompt": prompt,
            "profile": profile_key,
            "width": eff_w,
            "height": eff_h,
            "seed": int(seed),
            "auto_upsample": bool(auto_upsample),
            "pup_max_new_tokens": int(pup_max_new_tokens),
            "ref_area": eff_ref_area,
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
    """Standalone on-card Qwen3.5-9B Prompt Upsampler (PUP) on tt01 (~6-13s at 38 tok/s via C++20 flux3d)."""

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
                    {
                        "default": DEFAULT_PUP_MAX_NEW,
                        "min": MIN_PUP_MAX_NEW,
                        "max": MAX_PUP_MAX_NEW,
                        "step": PUP_STEP,
                        "tooltip": "Default 512 avoids mid-sentence truncation. Prepend 'TARGET CANVAS: 16:9\\n' for widescreen framing.",
                    },
                ),
            },
            "optional": {
                "ref_image_1": ("IMAGE", {"tooltip": "Optional I2I reference image (hand-crafted I2I prompts beat PUP for strict identity)"}),
                "ref_image_2": ("IMAGE", {"tooltip": "Optional 2nd reference image"}),
                "ref_image_3": ("IMAGE", {"tooltip": "Optional 3rd reference image"}),
                "ref_image_4": ("IMAGE", {"tooltip": "Optional 4th reference image"}),
                "ref_area": (
                    REF_AREA_LABELS,
                    {
                        "default": DEFAULT_REF_AREA_LABEL,
                        "tooltip": "Auto picks 768² for 1-4 square refs and 512² for 5+ or wide refs.",
                    },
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
        "Expands a short idea (with optional reference images) into a detailed photographic prompt on tt01 (~6-13s at 38 tok/s via C++20 flux3d). "
        "Wire upsampled_prompt into TT FLUX 3 Ultra-v2 Generate to reuse across multiple seeds and profiles!"
    )

    def upsample(
        self,
        prompt: str,
        max_new_tokens: int = DEFAULT_PUP_MAX_NEW,
        ref_image_1=None,
        ref_image_2=None,
        ref_image_3=None,
        ref_image_4=None,
        ref_area: str | int = DEFAULT_REF_AREA_LABEL,
        server_url: str = DEFAULT_SERVER_URL,
        timeout_s: int = DEFAULT_TIMEOUT_S,
    ):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if not (MIN_PUP_MAX_NEW <= int(max_new_tokens) <= MAX_PUP_MAX_NEW):
            raise ValueError(
                f"max_new_tokens must be in [{MIN_PUP_MAX_NEW}, {MAX_PUP_MAX_NEW}]"
            )
        ref_inputs = [ref_image_1, ref_image_2, ref_image_3, ref_image_4]
        eff_ref_area = resolve_ref_area(ref_area, ref_inputs)
        ref_b64 = comfy_images_to_b64_list(ref_inputs)
        payload: dict = {
            "prompt": prompt,
            "max_new_tokens": int(max_new_tokens),
            "ref_area": eff_ref_area,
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
