# L Handwriting

A personal handwritten TrueType font (`L Handwriting`, 104 glyphs) created from a single notebook photo of my handwriting using **Gemini + Nano Banana** and a reproducible Python vectorization & TrueType compilation pipeline.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/previews/specimen_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/previews/specimen_light.png">
    <img alt="L Handwriting font specimen" src="assets/previews/specimen_light.png" width="100%">
  </picture>
</p>

<details>
  <summary>View both Light &amp; Dark specimen previews</summary>
  <p align="center">
    <img alt="L Handwriting light specimen" src="assets/previews/specimen_light.png" width="100%">
    <img alt="L Handwriting dark specimen" src="assets/previews/specimen_dark.png" width="100%">
  </p>
</details>

---

## Quick Install

Download [`dist/l-handwriting.ttf`](dist/l-handwriting.ttf) (55 KB, TrueType) and install it like any standard font:

**Linux**
```bash
install -Dm644 dist/l-handwriting.ttf ~/.local/share/fonts/l-handwriting.ttf
fc-cache -f ~/.local/share/fonts
```

**macOS**
```bash
cp dist/l-handwriting.ttf ~/Library/Fonts/
```

**Windows**
Right-click `dist/l-handwriting.ttf` → **Install**.

> **Tip:** To use it as a custom Hand font in apps that support a user font override (such as `omadraw`), copy or symlink `dist/l-handwriting.ttf` to `~/.config/omadraw/hand.ttf` (or point `OMADRAW_HAND_FONT` to it).

---

## Character Coverage (104 Glyphs)

| Category | Glyphs |
| --- | --- |
| Uppercase (26) | `A B C D E F G H I J K L M N O P Q R S T U V W X Y Z` |
| Lowercase (26) | `a b c d e f g h i j k l m n o p q r s t u v w x y z` |
| Digits (10) | `0 1 2 3 4 5 6 7 8 9` |
| Punctuation & Symbols (32) | `! ? : ; & @ # $ ( ) [ ] { } / \ + - = * < > % ~ , . ' " _ \| ^ \`` |
| Typographic Extras (8) | `‘ ’ “ ” – — … •` |
| Control / Whitespace (2) | `.notdef`, `space` (`U+0020`, `U+00A0`) |

---

## How It Was Made

Converting a real smartphone photo of handwriting on ruled paper into a clean, readable TrueType font combines generative image cleanup/synthesis with deterministic computer vision and font engineering.

```
iPhone HEIC photo (ruled notebook)
        │
        ▼  pillow-heif (EXIF orient + tight crop)
Cropped handwriting reference (A–Z, a–z + margin digits)
        │
        ├──▶ Nano Banana ──▶ assets/sheets/letters_sheet.jpg  (52 letters, pure B&W)
        └──▶ Nano Banana ──▶ assets/sheets/symbols_sheet.jpg  (42 digits & symbols, style-matched)
                                        │
                                        ▼  scipy.ndimage (connected components + row baseline fit)
                            94 labeled glyph crops & baselines
                                        │
                                        ▼  4× bicubic supersampling + Gaussian smooth + vtracer splines
                            Smooth cubic Bézier SVG contours
                                        │
                                        ▼  point-in-polygon winding fix + fontTools Cu2QuPen
                            Quadratic TrueType outlines (1000 UPM)
                                        │
                                        ▼  FontBuilder (OS/2, hhea, cmap, hmtx, glyf, name, post)
                             dist/l-handwriting.ttf (55 KB)
```

### 1. Source Capture & Two-Sheet Specimen Generation (Nano Banana)

The starting point was a single 4284×5712 iPhone `HEIC` photo of hand-printed uppercase `A–Z` and lowercase `a–z` written with a gel pen on ruled/dotted notebook paper (with a few handwritten digits in the margin). Because cramming 95+ glyphs into a single image reduces per-glyph pixel resolution and blurs small punctuation, specimen generation was split into two dedicated `#000000`-on-`#FFFFFF` sheets:

1. **Letters Sheet ([`assets/sheets/letters_sheet.jpg`](assets/sheets/letters_sheet.jpg), `1024×1024`)**: Preserves the exact 6-row spatial layout (`A–K`, `L–V`, `W–Z`, `a–k`, `l–v`, `w–z`) from the original photo so Nano Banana retains 1:1 fidelity to every personal quirk (serifed `I`, top-barred `J`, curved `E`, tailed `Q`, hooked lowercase `q`, tall `s`, etc.) while stripping ruled lines, dot grid, reverse-page bleed-through, shadows, and perspective tilt.
2. **Digits & Symbols Sheet ([`assets/sheets/symbols_sheet.jpg`](assets/sheets/symbols_sheet.jpg), `1152×864`)**: Style-transfers the gel-pen stroke weight, rounded terminals, and handwritten digit forms from the reference photo to synthesize all 10 digits and 32 ASCII punctuation/operator symbols across 5 evenly spaced rows.

Measuring stroke thickness via Euclidean distance transform (`scipy.ndimage.distance_transform_edt`) confirmed that both sheets matched pen weight closely: a stroke-width-to-height ratio of **0.1165** on the letters sheet vs **0.1143** on the symbols sheet (<2% variance).

### 2. Connected-Component Segmentation & Tilted Baseline Fitting

<p align="center">
  <img alt="Glyph segmentation bounding boxes and fitted row baselines" src="assets/previews/segmentation.png" width="100%">
</p>

`scripts/build_font.py` extracts all 94 glyphs deterministically:
- Binarizes ink pixels (`intensity < 180`), removes stray speckles (`area < 15 px`), and locates horizontal row bands via vertical ink projections (`gap < 5 px`).
- Merges horizontally overlapping or closely adjacent components within each row (`merge_x_gap`) so multi-part glyphs (`i`, `j`, `!`, `?`, `:`, `;`, `=`, `%`, `"`) stay unified as single characters.
- Fits a linear least-squares baseline (`y = mx + b`) across non-descender characters in each row to absorb slight writing tilt and compute exact relative descender drops for `g`, `q`, and `y`.

### 3. 4× Supersampled Spline Tracing (`vtracer`)

Tracing raw ~50 px glyphs directly produces staircase artifacts along diagonal strokes. Instead, each cropped glyph is:
1. Masked tightly to exclude neighbor bleed and contrast-stretched (`[40, 220] → [0, 255]`).
2. Upscaled **4×** with bicubic interpolation, smoothed with a gentle Gaussian blur (`radius = 1.1`), and re-thresholded at `145` to produce clean ~200 px subpixel-accurate silhouettes.
3. Vectorized into cubic Bézier SVG paths using [`vtracer`](https://github.com/visioncortex/vtracer) (`Config.bw()`, spline mode, `corner_threshold = 55`, `splice_threshold = 45`, `length_threshold = 4.0`, `path_precision = 3`).

### 4. Winding Orientation & Cubic-to-Quadratic TrueType Compilation

TrueType `glyf` outlines require **quadratic** Bézier splines with strict contour winding in Y-up coordinates: **clockwise** for outer boundaries and **counter-clockwise** for inner counters/holes (otherwise closed loops such as `O`, `B`, `a`, `e`, `g`, `8`, `@`, `%` render filled in).

For every glyph, `build_font.py`:
- Splits SVG paths into closed subpaths, flips pixel Y-down coordinates into `1000 UPM` font space, and computes signed polygon areas.
- Determines containment nesting depth via ray-casting point-in-polygon tests, reversing any subpath whose winding doesn't match its parity (`even depth → CW`, `odd depth → CCW`).
- Converts cubic curves to TrueType quadratic curves using `fontTools.pens.cu2quPen.Cu2QuPen` (`max_err = 1.0`) and packs `glyf`, `loca`, `hmtx`, `cmap`, `head`, `hhea`, `OS/2`, `name`, `post`, and `maxp` via `FontBuilder`.

### 5. Typographic Metrics, Optical Tuning & Synthesized Glyphs

- **Font metrics (`1000 UPM`)**: `ascender = 920`, `descender = -280`, `lineGap = 80`, `capHeight = 770`, `xHeight = 434`. Cap height is intentionally tuned slightly larger (similar to Virgil / Excalifont) so casual handwritten text stays visually balanced alongside sans-serif UI fonts at 14–18 px.
- **Optical alignment**: Round-bottomed glyphs (`C G O S U a c e o s u 0 3 6 8 9`) get subtle `-12` to `-14` unit baseline overshoot; `Q` drops `-60` units for its tail; operators (`+ - = < > ~`) center on a shared visual math axis (`y ≈ 312`); and a few naturally compact hand-drawn letters (`X`, `O`, `u`, `v`) receive mild proportional boosts (`1.06×–1.18×`) so words flow smoothly without losing hand-drawn character.
- **Synthesized extras**: Smart/curly quotes (`‘ ’ “ ”`), horizontally stretched en/em dashes (`– —`), three-dot ellipsis (`…`), and a scaled centered bullet (`•`) are built programmatically from the traced handwritten punctuation outlines so stroke weight and ink texture stay 100% consistent.

---

## Rebuilding the Font

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/):

```bash
uv run scripts/build_font.py
```

This regenerates `dist/l-handwriting.ttf` and all preview images in `assets/previews/`.

Optional CLI flags:

```bash
uv run scripts/build_font.py \
  --letters assets/sheets/letters_sheet.jpg \
  --symbols assets/sheets/symbols_sheet.jpg \
  --out dist/l-handwriting.ttf \
  --previews assets/previews
```

---

## Repository Structure

```text
l-handwriting/
├── assets/
│   ├── sheets/
│   │   ├── letters_sheet.jpg     # Nano Banana cleaned A–Z / a–z sheet
│   │   └── symbols_sheet.jpg     # Nano Banana generated 0–9 + symbols sheet
│   └── previews/
│       ├── specimen_light.png    # Light-mode font specimen
│       ├── specimen_dark.png     # Dark-mode font specimen
│       └── segmentation.png      # Segmentation boxes & fitted row baselines
├── dist/
│   └── l-handwriting.ttf         # Compiled TrueType font (104 glyphs)
├── scripts/
│   └── build_font.py             # End-to-end segmentation, vectorization & TTF builder
├── pyproject.toml
├── LICENSE
└── README.md
```

## License

MIT License — see [`LICENSE`](LICENSE).
