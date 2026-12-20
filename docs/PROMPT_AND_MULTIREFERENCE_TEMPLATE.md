# FLUX 3 Image Klein — Prompting & Multi-Reference ("Custom Anything") Template

> Grounded in Black Forest Labs' official `prompt_upsampler.py` (`SYSTEM_PROMPTS["t2i"]`, `SYSTEM_PROMPTS["i2i"]`, `t2i_bbox`, `i2i_bbox`) and empirically verified across `1,046` controlled runs on 1× Tenstorrent Blackhole P150.  
> **Deep-Dive Handbook:** See [`FLUX3_MASTERY_GUIDE.md`](./FLUX3_MASTERY_GUIDE.md) and copy-paste [`PROMPT_COOKBOOK.json`](./PROMPT_COOKBOOK.json) for full `0→10` ref scaling, `2×2` turnaround collages, `ref_area = 768² / 1MP` rules, pose/lighting unlock, Star-Topology anti-drift editing, and multi-style blending.

---

## 1. Golden Rules for FLUX 3 Descriptions

FLUX 3 Image Klein was trained on structured, concrete visual captions — **not** tag lists.

| Do | Do NOT |
|---|---|
| Write **one continuous prose block** in the generative voice (`100–350` words for T2I; `50–150` words for multi-ref I2I). | Use tag lists or quality buzzwords (`masterpiece, 8k, ultra-detailed, photorealistic, best quality`). |
| Start with **medium + style**, then **camera + lighting + setting**, then **foreground subjects**, then **midground**, then **background (~1/6 of the prompt)**. | Write `"This image shows..."`, `"We can see..."`, or emotional commentary at the end. |
| **Explicitly profile every foreground person/face:** age range, skin tone, hair, eye color & gaze direction, expression, exact clothing, and exact hand/arm action. | Write vague `"crowds of people"` when you care about faces. |
| Use **frame-relative positions** (`frame-left`, `center`, `foreground`, `beneath the right counter`) and **exact counts**. | Use negative phrasing (`"no hat"`, `"without rain"`) — state what *is* present instead. |
| Transcribe rendered text **verbatim inside double quotes** (`"OPEN 24H"`) with typography, color, and placement. | Leave signage or text unspecified if you want legible lettering. |

---

## 2. Text-to-Image (T2I) Fill-In-The-Blank Template

```text
[MEDIUM & STYLE: e.g., "Detailed hand-drawn 2D Japanese theatrical anime film still" / "Cinematic 35mm anamorphic film photograph"]
in a [FRAMING & CAMERA: e.g., "widescreen composition, shot at eye level on a 50mm lens at f/2.8"]
set in [LOCATION & TIME: e.g., "a rain-slicked wooden night-market alley at dusk"],
lit by [LIGHTING & COLOR CONTRAST: e.g., "warm amber lantern light contrasting against cyan and magenta reflections on wet cobblestones"].

In the sharp foreground at [POSITION: frame-left / center / frame-right], [MAIN SUBJECT #1: age range, skin tone, hair, eye color & gaze, expression, exact clothing with colors/materials, exact pose & what each hand holds/does].
Beside them at [POSITION], [MAIN SUBJECT #2 (if any): full observable profile + spatial relation to Subject #1].

In the midground along [LEFT/RIGHT/CENTER], [CONCRETE PROPS, ARCHITECTURE, MATERIALS, EXACT COUNTS].
Overhead / in the upper frame, [SKY / CEILING / FLYING ELEMENTS WITH EXACT COUNT & COLORS].

In the distant out-of-focus background, [SIMPLIFIED SILHOUETTES, SHAPES, ATMOSPHERE — ~1/6 of prompt].
```

---

## 3. Multi-Reference ("Custom Character + Material + Object") Workflow

FLUX 3 natively supports **up to 10 reference images simultaneously** (`l = -1, -2, ..., -10`), all encoded on the same single Blackhole P150 card (`129 ms/ref` fresh, `25 ms` cached).

### Step A — Create Clean Reference Assets (`1024×1024`, ~3.9 s each on 1× P150)

1. **Character reference (`ref1_character.png`):**
   ```text
   Studio character reference portrait photograph on a clean neutral mid-gray backdrop, soft directional key light from upper left and subtle rim light, shot on an 85mm lens at f/4. Centered from the chest up, [AGE, SKIN TONE, DISTINCTIVE HAIR, EYE COLOR, ACCESSORIES, CALM EXPRESSION, SIMPLE PLAIN TOP]. Crisp focus across eyes, hair strands, and skin texture.
   ```
2. **Material swatch (`ref2_material.png`):**
   ```text
   Top-down macro studio material swatch photograph filling the entire square frame, even diffused raking side light showing micro-surface relief. A flat sheet of [BASE MATERIAL, TEXTURE/GRAIN, INLAYS/PATTERNS, FINISH/SHEEN, COLOR PALETTE].
   ```
3. **Object / prop (`ref3_object.png`):**
   ```text
   Orthographic studio product photograph of a single [OBJECT TYPE] centered vertically against a plain flat dark-slate studio background, even studio lighting with clean specular highlights. [EXACT SHAPE, MATERIALS, COLORS, MECHANISMS, DETAILS].
   ```

### Step B — Combine References into One 2K Scene

Reference each attached image **by ordinal** (`the first image`, `the second image`, `the third image`, ...) matching the exact order in `ref_paths` / `ref_images_b64`:

```bash
curl -s -X POST http://127.0.0.1:8199/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Create a wide-angle cinematic photograph featuring the woman from the first image, keeping her exact face, hair, and identity unchanged. She wears tactical armor forged from the obsidian-gold hexagonal steel in the second image and holds the cyan crystalline halberd from the third image.",
    "width": 2048,
    "height": 1120,
    "seed": 7200,
    "profile": "ultra",
    "ref_paths": [
      "./refs/ref1_character.png",
      "./refs/ref2_material.png",
      "./refs/ref3_object.png"
    ]
  }' | python3 -c "import sys, json, base64; r=json.load(sys.stdin); print(r['metrics']); open('out_3ref.png','wb').write(base64.b64decode(r['png_b64']))"
```

---

## 4. Dual-Style Merging, Surgical Face/Trait Grafting & 4-Ref Stack (Silicon-Verified)

Verified across a controlled 16-case multi-ref matrix (`5.7–17.9 s` per image on 1× Blackhole P150 with `Conv3d` zero-`L1_SMALL` encoder, including `4× 16:9` refs at `ref_area = 589,824`):

### Key Empirical Findings
1. **Naive blend phrasing fails completely:** `"blending the styles of Image 1 and Image 2"` dropped both styles into plain photography (`A1`, `B3`); `"combining the person from Image 1 with traits from Image 2"` ignored Image 2 completely (`C1`).
2. **Dual-Style Merging requires Orthogonal Axis Splitting + Negative Object Leakage:** Assign **one distinct visual axis** to each style reference (e.g., *lighting/chiaroscuro/brushwork* vs *ink contour outlines/palette/clouds*) and explicitly forbid copying each reference's literal scene or objects (`A2`, `A3`, `B4`, `B5`).
3. **Surgical Face + Specific Trait Grafting is 100% Bidirectional:** Lock **Image 1** as the primary facial bone structure/gender/age, enumerate the exact discrete traits to graft from **Image 2** (`hair`, `eye color`, `scar`, `collar/wardrobe`), and explicitly forbid copying Image 2's face shape (`C2` Face A + Traits B, `C3` Face B + Traits A — both succeeded cleanly at `5.7 s`).
4. **Full 4-Ref Stack (`Face A + Traits B + Style 1 + Style 2`):** Keep **`auto_upsample = false`** — direct role-locked prompts preserved tighter facial fidelity than 9B PUP while running `2.4×` faster (`17.7–17.9 s` vs `43.0 s`). Setting `ref_area = 589,824` (`768²`) yields noticeably crisper skin, brushwork, and engraved-metal detail even on `16:9` widescreen refs (`B5`, `C4c`).
5. **ComfyUI Workflow:** Import `comfyui/workflows/05-FLUX3-DualStyle-and-FaceTrait-4Ref.json`, which wires all four optional slots (`ref_image_1..4`) directly into `TTFlux3Generate`.

### Copy-Paste Template — Dual-Style Merging (2 Style Refs)
```text
[NEW SUBJECT & SCENE: e.g., "A solitary stone lighthouse on rugged cliffs during a dramatic storm."]
Image 1 provides ONLY the thick tactile impasto oil paint brushwork, warm golden chiaroscuro glow, and deep umber shadows — do NOT copy its table, candle, or interior.
Image 2 provides ONLY the crisp black ink contour outlines, stylized graphic clouds, and high-contrast rim highlights — do NOT copy its arches or architecture.
Fuse both styles seamlessly into a cohesive full-bleed hand-painted oil-and-ink cinema frame.
```

### Copy-Paste Template — Full 4-Ref Stack (Face A + Specific Traits B + Style 1 + Style 2)
```text
Cinematic portrait of a warrior standing in falling rain.
Image 1 is the primary face identity: preserve his exact weathered masculine facial bone structure, nose, strong square jaw, brow, and full beard.
From Image 2, graft ONLY these specific traits onto him: (1) her long braided silver-white hair, (2) her piercing pale ice-blue eyes, (3) her thin vertical scar across his left eyebrow and cheek, and (4) her dark engraved silver-and-obsidian collar — do NOT copy Image 2's female face shape or soften his jaw.
Image 3 provides ONLY the tactile thick impasto oil paint brushwork texture and sculpted classical chiaroscuro modeling on skin and armor — do NOT copy its room or objects.
Image 4 provides ONLY the electric cyan and hot magenta neon rim lights, falling rain streaks, and bold graphic black ink contour shadows — do NOT copy its alleyway.
Seamless full-bleed edge-to-edge oil-painted neon-noir graphic novel portrait.
```
