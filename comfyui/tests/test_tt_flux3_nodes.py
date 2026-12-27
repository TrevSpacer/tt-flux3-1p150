# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the TT FLUX 3 Ultra-v2 ComfyUI custom node pack."""
from __future__ import annotations

import base64
import io
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch
from PIL import Image

COMFY_ROOT = Path(__file__).resolve().parents[1]
if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))

import tt_flux3_ultra  # noqa: E402
from tt_flux3_ultra import nodes as f3nodes  # noqa: E402


def _make_png_b64(width: int = 32, height: int = 16, rgb: tuple[int, int, int] = (200, 100, 50)) -> str:
    img = Image.new("RGB", (width, height), color=rgb)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class TestTTFlux3ComfyNodes(unittest.TestCase):
    def test_exports_all_six_profiles_and_resolution_presets(self):
        self.assertIn("TTFlux3Generate", tt_flux3_ultra.NODE_CLASS_MAPPINGS)
        self.assertIn("TTFlux3UpsamplePrompt", tt_flux3_ultra.NODE_CLASS_MAPPINGS)
        self.assertIn("TTFlux3Generate", tt_flux3_ultra.NODE_DISPLAY_NAME_MAPPINGS)
        self.assertIn("TTFlux3UpsamplePrompt", tt_flux3_ultra.NODE_DISPLAY_NAME_MAPPINGS)

        inp = f3nodes.TTFlux3Generate.INPUT_TYPES()
        labels = inp["required"]["profile"][0]
        self.assertEqual(len(labels), 6)
        resolved = [f3nodes.resolve_profile_key(lbl) for lbl in labels]
        self.assertEqual(
            resolved,
            ["ultra", "direct10", "quality", "fast16", "balanced", "ultra_exact"],
        )
        # Raw keys stay backward-compatible too
        for key in ("ultra", "direct10", "fast16", "quality", "balanced", "ultra_exact"):
            self.assertEqual(f3nodes.resolve_profile_key(key), key)

        # Resolution presets resolve to exact 16-aligned dimensions
        self.assertEqual(
            f3nodes.resolve_dimensions("2K Widescreen 16:9 (2048x1120) [Default]", 512, 512),
            (2048, 1120),
        )
        self.assertEqual(
            f3nodes.resolve_dimensions("1K Square Fast (1024x1024)", 2048, 1120),
            (1024, 1024),
        )
        self.assertEqual(
            f3nodes.resolve_dimensions(f3nodes.CUSTOM_RESOLUTION_LABEL, 1280, 768),
            (1280, 768),
        )

    def test_validation_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            f3nodes.validate_generate_args("   ", "ultra", 2048, 1120, 256)
        with self.assertRaises(ValueError):
            f3nodes.validate_generate_args("a cat", "nonexistent", 2048, 1120, 256)
        with self.assertRaises(ValueError):
            f3nodes.validate_generate_args("a cat", "ultra", 1000, 1024, 256)
        with self.assertRaises(ValueError):
            f3nodes.validate_generate_args("a cat", "ultra", 4096, 1024, 256)

    def test_image_roundtrip_single_batch_and_rgba(self):
        batch_rgb = torch.full((2, 16, 24, 3), 0.5, dtype=torch.float32)
        rgba = torch.full((1, 16, 24, 4), 1.0, dtype=torch.float32)
        b64_list = f3nodes.comfy_images_to_b64_list([batch_rgb, None, rgba])
        self.assertEqual(len(b64_list), 3)

        decoded = f3nodes.png_b64_to_comfy_image(b64_list[2])
        self.assertEqual(tuple(decoded.shape), (1, 16, 24, 3))
        self.assertEqual(decoded.dtype, torch.float32)
        self.assertTrue(torch.allclose(decoded, torch.ones_like(decoded)))

        too_many = torch.zeros((11, 16, 16, 3), dtype=torch.float32)
        with self.assertRaises(ValueError):
            f3nodes.comfy_images_to_b64_list([too_many])

    def test_generate_node_maps_friendly_labels_and_presets(self):
        fake_png = _make_png_b64(32, 16, (255, 0, 128))
        fake_resp = {
            "ok": True,
            "png_b64": fake_png,
            "metrics": {
                "wall_total_s": 5.31,
                "profile": "direct10",
                "trace_hit": True,
                "upsampled_prompt": "Expanded cinematic cat portrait",
            },
        }
        node = f3nodes.TTFlux3Generate()
        ref = torch.zeros((1, 16, 16, 3), dtype=torch.float32)

        with mock.patch.object(f3nodes, "_post_json", return_value=fake_resp) as m_post:
            img_t, used_prompt, metrics_str = node.generate(
                prompt="a cat",
                profile="direct10 — Fast Draft (10 steps, ~5.3s 2K / 2.4s 1K)",
                resolution="1K Square Fast (1024x1024)",
                seed=42,
                auto_upsample=True,
                ref_image_1=ref,
                pup_max_new_tokens=180,
                server_url="http://127.0.0.1:8199/",
            )

        self.assertEqual(tuple(img_t.shape), (1, 16, 32, 3))
        self.assertAlmostEqual(float(img_t[0, 0, 0, 0]), 1.0, places=3)
        self.assertAlmostEqual(float(img_t[0, 0, 0, 1]), 0.0, places=3)
        self.assertEqual(used_prompt, "Expanded cinematic cat portrait")
        self.assertEqual(json.loads(metrics_str)["profile"], "direct10")

        url_arg, payload_arg, _timeout = m_post.call_args[0]
        self.assertEqual(url_arg, "http://127.0.0.1:8199/generate")
        self.assertEqual(payload_arg["profile"], "direct10")
        self.assertEqual(payload_arg["width"], 1024)
        self.assertEqual(payload_arg["height"], 1024)
        self.assertTrue(payload_arg["auto_upsample"])
        self.assertEqual(len(payload_arg["ref_b64"]), 1)

    def test_upsample_node_calls_upsample_endpoint(self):
        fake_resp = {
            "ok": True,
            "upsampled_prompt": "Detailed snowy alpine red fox at sunrise",
            "metrics": {"pup_s": 13.2, "pup_out_tokens": 160},
        }
        node = f3nodes.TTFlux3UpsamplePrompt()
        with mock.patch.object(f3nodes, "_post_json", return_value=fake_resp) as m_post:
            prompt_out, metrics_str = node.upsample(
                prompt="red fox",
                max_new_tokens=160,
                server_url="http://127.0.0.1:8199",
            )
        self.assertEqual(prompt_out, "Detailed snowy alpine red fox at sunrise")
        self.assertEqual(json.loads(metrics_str)["pup_out_tokens"], 160)
        self.assertEqual(m_post.call_args[0][0], "http://127.0.0.1:8199/upsample")

    def test_mastery_defaults_pup_512_and_ref_area_presets(self):
        # Phase 3A proof: 256 truncates 4/4 captions; default must be 512
        self.assertEqual(f3nodes.DEFAULT_PUP_MAX_NEW, 512)
        gen_inp = f3nodes.TTFlux3Generate.INPUT_TYPES()
        pup_inp = f3nodes.TTFlux3UpsamplePrompt.INPUT_TYPES()
        self.assertEqual(gen_inp["optional"]["pup_max_new_tokens"][1]["default"], 512)
        self.assertEqual(pup_inp["required"]["max_new_tokens"][1]["default"], 512)

        # ref_area exposes the smart Auto preset + 4 silicon-verified 256-aligned presets
        ref_labels = gen_inp["optional"]["ref_area"][0]
        self.assertIsInstance(ref_labels, list)
        self.assertEqual(len(ref_labels), 5)
        self.assertEqual(gen_inp["optional"]["ref_area"][1]["default"], f3nodes.DEFAULT_REF_AREA_LABEL)
        self.assertEqual(pup_inp["optional"]["ref_area"][0], ref_labels)

        # Verify verified high-res presets exist in RESOLUTION_PRESETS
        self.assertEqual(
            f3nodes.resolve_dimensions("QHD 16:9 Max Multi-Ref (2560x1440)", 512, 512),
            (2560, 1440),
        )
        self.assertEqual(
            f3nodes.resolve_dimensions("3K Wide Pure T2I Only (3072x1536)", 512, 512),
            (3072, 1536),
        )

    def test_resolve_ref_area_auto_smart_safe_and_backcompat(self):
        sq_ref = torch.zeros((1, 1024, 1024, 3), dtype=torch.float32)
        wide_ref = torch.zeros((1, 1120, 2048, 3), dtype=torch.float32)
        five_sq = torch.zeros((5, 512, 512, 3), dtype=torch.float32)

        # Auto picks 768^2 (589,824) for 1-4 square refs at 2K
        self.assertEqual(
            f3nodes.resolve_ref_area(f3nodes.AUTO_REF_AREA_LABEL, [sq_ref], 2048, 1120),
            589_824,
        )
        self.assertEqual(
            f3nodes.resolve_ref_area(f3nodes.AUTO_REF_AREA_LABEL, [sq_ref, sq_ref, sq_ref, sq_ref], 2048, 1120),
            589_824,
        )
        # Auto drops safely to 512^2 (262,144) for any 16:9 widescreen ref (avoids L1_SMALL OOM)
        self.assertEqual(
            f3nodes.resolve_ref_area(f3nodes.AUTO_REF_AREA_LABEL, [sq_ref, wide_ref], 2048, 1120),
            262_144,
        )
        # Auto drops safely to 512^2 for 5+ refs (fits S_MAX=20,480)
        self.assertEqual(
            f3nodes.resolve_ref_area(f3nodes.AUTO_REF_AREA_LABEL, [five_sq], 2048, 1120),
            262_144,
        )
        # Auto drops safely to 512^2 at QHD (2560x1440) with 2+ refs, keeps 768^2 for 1 square ref
        self.assertEqual(
            f3nodes.resolve_ref_area(f3nodes.AUTO_REF_AREA_LABEL, [sq_ref], 2560, 1440),
            589_824,
        )
        self.assertEqual(
            f3nodes.resolve_ref_area(f3nodes.AUTO_REF_AREA_LABEL, [sq_ref, sq_ref], 2560, 1440),
            262_144,
        )
        # Explicit preset labels + legacy integer/string values stay 100% compatible
        self.assertEqual(f3nodes.resolve_ref_area(262_144, [sq_ref], 2048, 1120), 262_144)
        self.assertEqual(f3nodes.resolve_ref_area("589824", [sq_ref], 2048, 1120), 589_824)
        self.assertEqual(
            f3nodes.resolve_ref_area("1MP Hero Macro (1,048,576 — 1-2 square refs)", [sq_ref], 2048, 1120),
            1_048_576,
        )
        with self.assertRaises(ValueError):
            f3nodes.resolve_ref_area("invalid_preset", [sq_ref], 2048, 1120)

    def test_generate_sends_auto_resolved_ref_area_integer(self):
        fake_png = _make_png_b64(32, 16, (10, 20, 30))
        fake_resp = {"ok": True, "png_b64": fake_png, "metrics": {"profile": "ultra"}}
        node = f3nodes.TTFlux3Generate()
        sq_ref = torch.zeros((1, 512, 512, 3), dtype=torch.float32)
        wide_ref = torch.zeros((1, 1120, 2048, 3), dtype=torch.float32)

        with mock.patch.object(f3nodes, "_post_json", return_value=fake_resp) as m_post:
            node.generate(prompt="portrait", ref_image_1=sq_ref)
            self.assertEqual(m_post.call_args[0][1]["ref_area"], 589_824)
            self.assertEqual(m_post.call_args[0][1]["pup_max_new_tokens"], 512)

            node.generate(prompt="relight room", ref_image_1=wide_ref)
            self.assertEqual(m_post.call_args[0][1]["ref_area"], 262_144)

    def test_four_ref_slots_wired_directly(self):
        fake_png = _make_png_b64(32, 16, (40, 80, 120))
        fake_gen = {"ok": True, "png_b64": fake_png, "metrics": {"profile": "ultra"}}
        fake_pup = {"ok": True, "upsampled_prompt": "4-ref scene", "metrics": {"pup_s": 10.0}}
        refs = [torch.full((1, 64, 64, 3), 0.1 * (i + 1), dtype=torch.float32) for i in range(4)]

        gen_inp = f3nodes.TTFlux3Generate.INPUT_TYPES()["optional"]
        pup_inp = f3nodes.TTFlux3UpsamplePrompt.INPUT_TYPES()["optional"]
        self.assertIn("ref_image_4", gen_inp)
        self.assertIn("ref_image_4", pup_inp)

        with mock.patch.object(f3nodes, "_post_json", return_value=fake_gen) as m_post:
            f3nodes.TTFlux3Generate().generate(
                prompt="4-ref face+trait+2style",
                ref_image_1=refs[0],
                ref_image_2=refs[1],
                ref_image_3=refs[2],
                ref_image_4=refs[3],
            )
            payload = m_post.call_args[0][1]
            self.assertEqual(len(payload["ref_b64"]), 4)
            self.assertEqual(payload["ref_area"], 589_824)

        with mock.patch.object(f3nodes, "_post_json", return_value=fake_pup) as m_post:
            f3nodes.TTFlux3UpsamplePrompt().upsample(
                prompt="4-ref scene",
                ref_image_1=refs[0],
                ref_image_2=refs[1],
                ref_image_3=refs[2],
                ref_image_4=refs[3],
            )
            self.assertEqual(len(m_post.call_args[0][1]["ref_b64"]), 4)


    def test_auto_switch_local_8199_h3image_to_flux3_and_errors(self):
        import os
        import tempfile

        gen_it = f3nodes.TTFlux3Generate.INPUT_TYPES()
        self.assertEqual(
            list(gen_it["required"].keys()),
            ["prompt", "profile", "resolution", "seed", "auto_upsample"],
        )
        self.assertEqual(
            list(gen_it["optional"].keys()),
            [
                "ref_image_1", "ref_image_2", "ref_image_3", "ref_image_4",
                "width", "height", "pup_max_new_tokens", "ref_area", "server_url", "timeout_s",
            ],
        )
        pup_it = f3nodes.TTFlux3UpsamplePrompt.INPUT_TYPES()
        self.assertEqual(list(pup_it["required"].keys()), ["prompt", "max_new_tokens"])

        calls = []

        def _fake_http(method, url, body=None, timeout_s=30, headers=None):
            pl = json.loads(body.decode("utf-8")) if body else {}
            calls.append((method, url, pl, dict(headers or {})))
            if method == "GET" and url == "http://127.0.0.1:8199/health":
                return 200, json.dumps({"ok": True, "service": "minimax-h3-image-4p150"}).encode("utf-8"), {}
            if method == "POST" and url == "http://127.0.0.1:8197/stack":
                return 200, json.dumps({"ok": True, "switched": True, "active_stack": "flux3", "elapsed_s": 25.0}).encode("utf-8"), {}
            raise AssertionError(f"Unexpected call: {method} {url}")

        with tempfile.TemporaryDirectory() as td:
            tok = Path(td) / "owner.token"
            tok.write_text("flux3-owner-secret-token-12345678\n", encoding="utf-8")
            os.chmod(tok, 0o600)
            with (
                mock.patch.dict(os.environ, {"H3_OWNER_TOKEN_FILE": str(tok)}),
                mock.patch.object(f3nodes, "_get_current_comfy_prompt_id", return_value="pid-f3-1"),
            ):
                f3nodes._ensure_local_flux3_stack("http://127.0.0.1:8199", http_fn=_fake_http)

        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1][0], "POST")
        self.assertEqual(calls[1][1], "http://127.0.0.1:8197/stack")
        self.assertEqual(calls[1][2], {"stack": "flux3", "caller_prompt_id": "pid-f3-1"})
        self.assertEqual(calls[1][3].get("X-H3-Owner-Token"), "flux3-owner-secret-token-12345678")

        calls.clear()

        def _http_flux3(method, url, body=None, timeout_s=30, headers=None):
            calls.append((method, url))
            return 200, json.dumps({"ok": True, "service": "h3-flux3-tp4-coresident"}).encode("utf-8"), {}

        f3nodes._ensure_local_flux3_stack("http://127.0.0.1:8199", http_fn=_http_flux3)
        self.assertEqual(len(calls), 1)

        calls.clear()
        f3nodes._ensure_local_flux3_stack("http://10.255.255.1:8199", http_fn=_fake_http)
        self.assertEqual(calls, [])

        for code, msg in (
            (409, "Main ComfyUI busy"),
            (423, "Stack locked by operator: pin"),
            (429, "Cooldown active"),
        ):
            def _http_err(method, url, body=None, timeout_s=30, headers=None, _c=code, _m=msg):
                if url.endswith("/health"):
                    return 200, json.dumps({"ok": True, "service": "minimax-h3-image-4p150"}).encode("utf-8"), {}
                return _c, json.dumps({"ok": False, "error": _m}).encode("utf-8"), {}

            with self.assertRaisesRegex(RuntimeError, str(code)):
                f3nodes._ensure_local_flux3_stack("http://127.0.0.1:8199", http_fn=_http_err)


    def test_auto_switch_adds_client_timeout_margin(self):
        seen_timeouts = []

        def _fake_http(method, url, body=None, timeout_s=30, headers=None):
            seen_timeouts.append((method, url, float(timeout_s)))
            if method == "GET" and url.endswith("/health"):
                return 200, json.dumps({"ok": True, "service": "minimax-h3-image-4p150"}).encode("utf-8"), {}
            if method == "POST" and url.endswith("/stack"):
                return 200, json.dumps({"ok": True, "switched": True, "active_stack": "flux3", "elapsed_s": 25.0}).encode("utf-8"), {}
            raise AssertionError(f"Unexpected call: {method} {url}")

        self.assertGreaterEqual(f3nodes.STACK_SWITCH_CLIENT_MARGIN_S, 15)
        f3nodes._ensure_local_flux3_stack("http://127.0.0.1:8199", switch_timeout_s=180, http_fn=_fake_http)
        self.assertEqual(
            seen_timeouts[-1],
            ("POST", "http://127.0.0.1:8197/stack", 180.0 + float(f3nodes.STACK_SWITCH_CLIENT_MARGIN_S)),
        )


if __name__ == "__main__":
    unittest.main()
