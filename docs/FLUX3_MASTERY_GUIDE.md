# FLUX 3 Image Klein — Empirical Mastery Guide (1× Blackhole P150)

> **Evidence Base:** `1,046` unique controlled generations (`1,038` OK, `8` deliberate hardware/token-boundary probes, `213.92` min of live 1× Blackhole P150 inference) visually audited across `70+` contact sheets and `1:1` native `512px` detail crops.  
> **Companion Templates:** [`PROMPT_COOKBOOK.json`](./PROMPT_COOKBOOK.json) · [`PROMPT_AND_MULTIREFERENCE_TEMPLATE.md`](./PROMPT_AND_MULTIREFERENCE_TEMPLATE.md) · [`COMFYUI_QUICKSTART.md`](../comfyui/COMFYUI_QUICKSTART.md)

---

## Executive Cheat Sheet — The 12 Empirically Proven Laws

1. **Write `220–380` words of continuous BFL generative prose** (`Medium/Stock → Lens/Aperture → Mixed-Kelvin Directional Light → Foreground → Midground → Background ~1/6`). Never use Midjourney tag-soup (`8k, masterpiece, unreal engine 5`) — it degrades lighting/physics and can even stamp hallucinated AI watermarks.
2. **Describe what IS present, never what is NOT present.** Negative phrasing (`"not smiling"`, `"no trees"`, `"no blur"`) reliably leaks the forbidden trait; positive phrasing obeys `100%`.
3. **Kill the AI plastic look with `2–4` ordinary physical cues** (`fine skin pores`, `subtle smile lines`, `stray flyaways`, `creased fabric`, `mixed 2700K/6500K lighting`, `candid off-camera gaze`, `Portra 400 grain`). Avoid stacking extreme flaws (collapses into caricature).
4. **Pure B&W requires zero color adjectives in the prompt body.** Hue words (`"red"`, `"crimson"`) inside an Ilford HP5 prompt leak selective color (`col=11.5`); stripping color words produces pure silver-gelatin monochrome (`col=1.6–2.6`).
5. **For exact counts `> 5` identical items, enumerate left-to-right** (or use `t2i_bbox`). Aggregate counts cliff around `6` (`7 → 6`, `11 → 9`); left-to-right enumeration hits `7/7` exact mugs and `5/5` distinct people in exact order.
6. **Set `pup_max_new_tokens = 512` + `TARGET CANVAS: W:H` ONLY for short `5–30` word T2I ideas.** `256` truncates `4/4` T2I captions mid-sentence. **Turn PUP OFF** for expert prompts, `t2i_bbox`, and **all I2I** (the 9B ViT misreads subtle facial features/fabrics and injects frontal pose freeze).
7. **Same-subject reference sweet spot = `2–3` multi-angle refs at `768²–1MP` — NOT `8–10` `512²` refs.** `0 → 1` yields ~`90%` likeness; `2–3` hits ~`98%` with full pose/lighting freedom; `5–10` same-person `512²` refs plateau while inducing **Reference Gravity** (frontal stare + flat lighting). On equal `8,192`-token budgets, **`2× 1MP` decisively beats `8× 512²`** (proven on both human portraits and patterned animals, `+30–43%` sharper fur).
8. **Use the 1-Slot `2×2` Turnaround Collage Cheat Code.** Pack 4 angles of a subject into ONE `1024×1024` `2×2` image + `"ONE single continuous photograph (never a split-screen or collage grid)"`. Produced **`0/17` grid leaks**, beat 4 separate refs on sharpness (`+13–36%`), composed cleanly inside 8-ref multi-concept scenes (`11` views in 1 pass), and frees `9` reference slots.
9. **Use `ref_area = 589,824` (`768²`) for `1–4` refs** (`+30.2%` mean sharpness across `451` multi-ref runs for `+1.46 s` hot). Use `1,048,576` (`1MP`) for `1–2` hero refs, and `262,144` (`512²`) for `5–10` ref scenes (keeps total tokens inside `S_MAX = 20,480`). *(Note: as of v1.1's 100%-`Conv3d` `Flux2VaeEncoder`, `16:9` widescreen refs also run cleanly at `768²` with `0 B` `L1_SMALL`; the ComfyUI node's **`Auto — Smart Safe`** preset still defaults wide refs to `512²` for speed and token budget, while explicit `768²` / `1MP` presets are now 100% OOM-free.)*
10. **Respect Text Veto, Slot Order & Circular Numeral Rotation.** Conflicting prompt text overrides visual reference identity (use aligned anchors or omit appearance traits); place full-frame **background environments in a middle/final slot (never slot #1)** when adding wall signage; keep **circular micro-numeral dials (watches) upright (`0°`, 12-at-top)** matching the reference (`>30°` tilt scrambles numerals even at `1MP`).
11. **For multi-style blending, never use bare artist names, percentages (`50%/50%`), or naive `"blend styles"`.** Bare artist names act as near no-ops; literal percentages split the frame into diptychs; naive `"blend styles of image 2 and image 3"` failed `8/8` times. Use **Explicit Attribute Extraction** + **Domain-Split** or **Role-Assigned** blending (cap at `1–3` orthogonal style refs; `4` conflicting plates duplicate subjects).
12. **Hard linear edit limit = `1–2` hops — use Star-Topology Editing.** Chaining linear I2I edits (`Hop 3–7`) deep-fries faces (`col 28.7 → 68.5`) even in BF16 (`ultra_exact`). Keep pristine `Hop 0` immutable and combine all cumulative edits into **one pass directly from `Hop 0`**.

---

## 1. Prompt Anatomy, Detail Ladder & Text Control

### 1.1 Prompt Length & Attention Mechanics
FLUX 3 Klein's Qwen3-VL-4B text encoder exhibits **zero late-token amnesia** up to `500+` words (`9/9` recall of a small crimson ceramic rooster placed at the final sentence of a 475-word prompt, `L=768`). Earlier mention increases visual scale/dominance; mid/late mention preserves natural secondary scale.

| Prompt Length | `L` Bucket | Typical Hot Wall (2K T2I) | Visual Behavior |
|---|---:|---:|---|
| `5–25` words | `256` | `9.4 s` | Framing & physics roulette (`2/6` seeds chop heads; invents gibberish labels). |
| `40–100` words | `256` | `9.4 s` | Solid composition skeleton, but flatter default lighting and softer textures. |
| **`220–380` words** | **`512–768`** | **`10.0–10.4 s`** | **Photographic sweet spot:** locks lens geometry, directional lighting, micro-textures, and object physics. |
| `420–650` words | `768–1024` | `10.4–15.4 s` | Works for wide architectural vistas; over-stuffs tight close-ups/macros (can fuse adjacent props). |

### 1.2 The 6-Beat Continuous Prose Formula
1. **Medium & Stock:** Active imperative (`"Create an unretouched 35mm documentary photograph on Kodak Portra 400 film..."`). Passive `"This image shows..."` flattens framing (`-58%` street sharpness).
2. **Camera, Lens & Height:** `"...shot at workbench eye level on a 50mm prime lens at f/2.0..."`
3. **Directional Mixed-Kelvin Lighting:** `"...lit strictly by warm 2700K incandescent banker's lamp light from frame-left balanced against cool 6200K overcast rain-beaded window light..."`
4. **Sharp Foreground Anchor:** Concrete tactile foreground objects & surface wear.
5. **Hero Midground Subject + Action + `2–4` Ordinary Imperfections:** Specific age/skin/hair/clothing/hand action + `fine pores`, `subtle crow's feet`, `stray flyaways`, `creased cuffs`, `off-camera candid gaze`.
6. **Background (`~1/6` of prompt):** Simplified silhouettes receding into natural optical bokeh + subtle film grain.

### 1.3 Typography Rules (`10/10` Exact)
- Put every exact string inside **double quotes `"..."`** in target casing (`"ALDER & PINE BAKERY"` stays ALL-CAPS; unquoted drifts to Title Case).
- Use explicit `\n` line breaks for multi-line menus, plaques, and magazine headlines.
- Name font class (Didone serif, chalk script, stenciled enamel), ink color, and physical surface.
- Large planar signage (`"EMBER & GRAIN / EST. 1978"`) survives steep `45°` receding perspective cleanly (`2/2` exact).

---

## 2. Optics, Film Stocks, Lighting & Profiles

- **True Optical Lens Geometry:** `16mm f/8` (wide converging perspective), `24mm tilt-shift f/8` (strictly parallel architectural verticals), `35mm f/2.8` (street documentary), `50mm f/2.0` (natural editorial), `85mm f/1.8` / `135mm f/2.0` (real background magnification & bokeh compression), `100mm macro f/5.6` (commercial product).
- **Verified Film Stocks & Sensors:**
  - `Kodak Portra 400` — #1 portrait & narrative realism (warm natural skin, gentle highlights, fine grain).
  - `CineStill 800T` — real ruby-red halation around lights + teal/amber nocturnal atmosphere.
  - `Kodachrome 64` — 1970s warm archival amber & muted slate shadows.
  - `Fujifilm Velvia 50` — saturated micro-contrast landscapes/botanicals.
  - `Ilford HP5 Plus 400` — pure silver-gelatin B&W (omit all hue words!).
  - `Hasselblad X2D RAW` — clinical neutral acuity for commercial products, architecture, and clean reference plates.
  - `Unposed smartphone snapshot` — deep small-sensor DOF & casual zero-production believability.
- **Profiles (`2048×1120`):** Use **`direct10`** (`5.4 s`) for rapid framing drafts, then lock seed and switch to **`ultra`** (`9.5 s`, visually indistinguishable from `ultra_exact` at 1:1 zoom) for final keepers.

---

## 3. Native Bounding Boxes (`t2i_bbox` & `i2i_bbox`)

FLUX 3 Klein natively accepts single-line JSON spatial layouts using **`[y_min, x_min, y_max, x_max]` on a `0–1000` integer grid** (turn `auto_upsample = false`!):
- **`t2i_bbox`:** Locked `5/5` single-object moves, `6/6` complex multi-person scenes, `8/8` flat-lay catalogs, and `6/6` consecutive seeds with pixel-locked framing repeatability.
- **`i2i_bbox` Multi-Ref:** Reference images via `<ref_image_1> .. <ref_image_10>` inside object descriptions. Essential for `6–10` ref multi-character scenes (prevented subject deletion & twin-cloning seen in naive 8-ref prose) and scales up to **`10/10` simultaneous refs** when concise (`L ≤ 1,280`, `ref_area = 262,144`).
- **`i2i_bbox` Surgical Edits:** Use `src_bbox` + `tgt_bbox` to swap/recolor/move objects, or **`"tgt_bbox": null`** for clean removal while keeping untouched areas locked.
- **Spatial Style-Zone Split:** Assign `[0,0,1000,500]` to Style A and `[0,500,1000,1000]` to Style B for razor-clean graphic split compositions.

---

## 4. Reference Photo Mastery (`1 → 10` Refs)

### 4.1 Same-Subject vs Multi-Concept Scaling
| Mode | Optimal Ref Count | `ref_area` | Hot Wall (2K) | Empirical Finding |
|---|---|---|---:|---|
| **Single Hero Subject** | `2–3` angles (front + 3/4) OR `1×` `2×2` Collage | `589,824` (`768²`) or `1,048,576` (`1MP`) | `12–19 s` | ~`97–98%` likeness with full pose/light freedom; beats `8–10× 512²` on equal token budget. |
| **Multi-Concept (`2–4` distinct)** | `2–4` (person + outfit + prop + swatch) | `589,824` (`768²`, square refs only) | `13–19 s` | `+30.2%` sharper than `512²` for `+1.46 s`; synthesizes tailored garments/objects directly from flat macro swatches. |
| **Multi-Concept (`5–10` distinct)** | `5–10` (up to 3 people + outfits + props + sign + env) | `262,144` (`512²`) | `17–26.8 s` | `10/10` concepts simultaneously with `0%` cross-bleed; use concise `i2i_bbox` (`L ≤ 1,280`) for 3+ people + props. |

### 4.2 Reference Photo Rules & Pose/Light Unlock
- **Good Source Photos:** Mid-chest-up `3/4` or frontal shot with full head, full hair silhouette, neck, and shoulders. Cluttered backgrounds cause `0%` bleed; dark lighting relights cleanly.
- **Avoid 3 Source Traps:**
  1. **Tight face-only crops** → triggers passport-pose freeze + hair-length drift.
  2. **Pure side profile alone** → locks output head into profile.
  3. **Tilting circular numeral dials (`>30°`)** → watch/gauge numerals scramble even at `1MP` + text anchors. Keep dials upright (`0°`, 12-at-top) on a stand or horizontal wrist + specify `"solid unperforated dial"`.
- **Breaking Pose & Lighting Freeze (Works From ONE Studio Headshot):**
  > Specify head/body rotation + off-camera gaze/action + **`"completely discard the frontal studio pose and flat gray studio lighting of the first image; relight the scene strictly with [exact Kelvin key & rim lights]"`.**
- **Anti-Drift Star-Topology:** Never chain `Img0 → Img1 → Img2 → Img3+` (deep-fries faces by Hop 3–5 even on BF16 `ultra_exact`). Keep `Img0` immutable and apply all cumulative edits in **1 Star pass directly from `Img0`**.

---

## 5. Multi-Style Mixing & Blending

- **Style Dominance Hierarchy:** `2D Anime > Ukiyo-e > Watercolor > Impasto Oil > 35mm Photo`. Stylized 2D media overwhelm photography unless fenced spatially.
- **Visual Style Refs (Mandatory Attribute Extraction):**
  1. Crop decorative borders/margins `7–8%` off style plates + add `"full-bleed edge-to-edge, zero margin or border"`.
  2. Extract concrete visual mechanics explicitly and exclude source subjects (`"taking ONLY the thick ochre-and-cobalt palette-knife oil impasto ridges from image 3 ... strictly omit the lighthouse and rocks"`).
  3. Cap at `1–3` orthogonal style refs (`4` conflicting style plates duplicate the subject side-by-side).
- **Two Proven Blending Grammars:**
  - **Role-Assigned Blending:** `Optics/Framing = Style A`, `Lighting/Stock = Style B`, `Brushwork/Grain = Style C`, `Color Accent = Style D`.
  - **Domain-Split Blending:** `Foreground Subject = Medium A` (anchor modern attire explicitly so 2D styles don't rewrite clothing), `Window/Background World = Medium B`.
- **Photo-to-Photo Color Grade Transfer:** Pass `1: Subject` + `2: Real Photo Mood Plate` and prompt `"borrowing ONLY the color grading, Kelvin contrast, and shadow depth from image 2 inside a completely different [location]; discard [source location]"`.
- **Surgical Face + Specific Trait Grafting & 4-Ref Stack (Face A + Traits B + Style 1 + Style 2):** Naive `"combining the person from Image 1 with traits from Image 2"` ignores Image 2 completely. Instead, lock **Image 1** as primary facial bone structure/gender/age, enumerate the exact discrete traits to graft from **Image 2** (`hair`, `eye color`, `scar`, `collar/wardrobe`) with `"do NOT copy Image 2's face shape"`, and split Style 1 (`texture/chiaroscuro`) vs Style 2 (`linework/rim palette`) across Images 3 & 4 (`auto_upsample = false` beats 9B PUP on facial fidelity and runs `2.4×` faster; verified bidirectionally in `05-FLUX3-DualStyle-and-FaceTrait-4Ref.json`).

---

## 6. Silicon-Verified 1× Blackhole P150 Operating Envelope

`S_MAX = 20,480`, `MAX_REFS = 10`, `PAD_MULTIPLE = 256`, `MAX_CACHED_TRACE_SLOTS = 1` (batch identical shapes for `1.50×` faster throughput: `11.26 s` hot vs `16.94 s` cold).

| Canvas (`W×H`) | MP | Safe Ref Ceiling | Typical Hot Wall | Notes & Guardrails |
|---|---:|---|---:|---|
| `1024×1024` | 1.05 | `10× 512²` / `4× 768²` / `2× 1MP` | `4.5 s` (T2I) | Best for generating clean `1:1` ref assets |
| **`2048×1120`** | **2.29** | **`10× 512²` (`L≤1280`), `4× 768²`, `2× 1MP`** | **`9.5–26.8 s`** | **Primary workhorse** (`10.3–11.9 GiB` DRAM free) |
| **`1536×1536`** | **2.36** | **`4× 512²` or `3× 768²`** | **`10.0–26.5 s`** | High micro-detail square format |
| `2304×992` / `1120×2048` | 2.29 | `2× 768²` or `4–5× 512²` | `12.6–19.2 s` | `21:9` Cinema / `9:16` Print Magazine Covers |
| **`2560×1440` (QHD)** | **3.69** | **`2× 512²` or `1× 768²` (Max Multi-Ref)** | **`19.4–29.5 s`** | **Uptime-proof high-res ceiling** even after `1,260+` mixed runs |
| `2816×1600` / `3072×1536` | 4.51–4.72 | `0` refs (Pure T2I) | `25.0–25.5 s` | v1.1 leak-free `_safe_tile_reshape` + automatic `trace_cache.clear()` VAE OOM retry eliminates long-uptime fragmentation crashes |

**`L1_SMALL` & DRAM Stability (v1.1 Fix):** Replacing `Conv2d` with 100%-`Conv3d` in `Flux2VaeEncoder` (`0 B` `L1_SMALL`) and avoiding `ttnn 0.81.1`'s `tiled_reshape` leak on non-32-aligned widths eliminates both `L1_SMALL` OOMs (unlocking `768²` even on `4× 16:9` widescreen refs) and multi-hour DRAM drift (`~12.54 GiB` free / `1,533 MiB` contiguous per bank held steady).
