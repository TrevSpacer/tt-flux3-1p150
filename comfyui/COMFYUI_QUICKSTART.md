# ComfyUI Quickstart — FLUX 3 Image Klein Ultra-v2 (1× Blackhole P150)

**By [TrevSpacer](https://github.com/TrevSpacer)**

Use the `tt-flux3-1p150` HTTP server directly inside ComfyUI with zero extra Python packages (`urllib` + ComfyUI's built-in `torch`, `numpy`, `PIL`).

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

1. **`01-FLUX3-Simple-Text-to-Image.json`** — Pick a resolution preset (e.g., `2K Widescreen 16:9 (2048x1120)`) and profile (`ultra` for best quality, `direct10` for ~5.4 s drafts), type a prompt, and click **Queue**.
2. **`02-FLUX3-Smart-Prompt-Builder-PUP.json`** — Write a short 1-sentence idea; the on-card 9B PUP node expands it into rich FLUX 3 prose before generating.
3. **`03-FLUX3-Image-Edit-and-MultiRef-I2I.json`** — Load 1–4 reference images (character, material, outfit, prop) and describe how to combine or edit them.

## 3. Run the Node Unit Tests

```bash
python3 -m unittest discover -s comfyui/tests -v
```
