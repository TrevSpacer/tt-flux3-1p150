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


if __name__ == "__main__":
    unittest.main()
