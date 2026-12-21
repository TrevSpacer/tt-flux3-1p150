# ComfyUI Quickstart — FLUX 3 Image Klein Ultra-v2 (1× Blackhole P150)

**By [TrevSpacer](https://github.com/TrevSpacer)**

Use the `tt-flux3-1p150` HTTP server (either the drop-in **zero-Python C++20 `flux3d`** in [`cpp/`](../cpp/README.md) or Python `tt-flux3-server`) directly inside ComfyUI with zero extra Python packages (`urllib` + ComfyUI's built-in `torch`, `numpy`, `PIL`).

## 1. Install the Custom Nodes

Copy or symlink `comfyui/tt_flux3_ultra` into your ComfyUI `custom_nodes` directory:

```bash
ln -s /path/to/tt-flux3-1p150/comfyui/tt_flux3_ultra /path/to/ComfyUI/custom_nodes/tt_flux3_ultra
```

Restart ComfyUI. If your `tt-flux3-server` runs on another host or port, set:

```bash
export FLUX3_SERVER_URL=http://<server-ip>:8199
```

(Defaults to `http://127.0.0.1:8199`.)

## 2. Import the Ready-Made Workflows

Drag any JSON file from `comfyui/workflows/` onto the ComfyUI canvas:

1. **`01-FLUX3-Simple-Text-to-Image.json`** — Pick a resolution preset (`2K Widescreen 16:9`, `QHD 2560x1440`, `9:16`, `1:1`, or `1K Fast`) and profile (`direct10` for ~5.4 s drafts → `ultra` for ~9.4 s finals), write `220–380w` prose, and click **Queue**.
2. **`02-FLUX3-Smart-Prompt-Builder-PUP.json`** — Write a short `5–30` word T2I idea prefixed with `TARGET CANVAS: 16:9`; the on-card 9B PUP node expands it cleanly with `max_new_tokens = 512` (fixing `256`-token truncation) before generating.
3. **`03-FLUX3-Image-Edit-and-MultiRef-I2I.json`** — Load `1–10` reference images with `ref_area = Auto — Smart Safe` (automatically selects `768²` / `+30%` sharpness for `1–4` square refs and `512²` for `5+` refs or `16:9` widescreen refs) and `auto_upsample = false`.
4. **`04-FLUX3-Pro-BBox-and-StyleBlend.json`** — Native `t2i_bbox` / `i2i_bbox` JSON spatial layouts (`[y_min, x_min, y_max, x_max]` on `0–1000` grid) and Explicit Attribute-Extraction multi-style blending cheat sheet.
5. **`05-FLUX3-DualStyle-and-FaceTrait-4Ref.json`** — Directly wired 4-slot reference workflow (`ref_image_1..4`: Primary Face A + Specific Trait Donor B + Style 1 Texture/Lighting + Style 2 Linework/Palette) ready to feed straight into MiniMax H3 (`fl2va`) for 24fps animation.

For full empirical prompting, `0→10` reference scaling, anti-drift Star-Topology editing, and style-blending rules, see [`docs/FLUX3_MASTERY_GUIDE.md`](../docs/FLUX3_MASTERY_GUIDE.md) and [`docs/PROMPT_COOKBOOK.json`](../docs/PROMPT_COOKBOOK.json).

## 3. Run the Node Unit Tests

```bash
python3 -m unittest discover -s comfyui/tests -v
```
