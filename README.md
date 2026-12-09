# L Handwriting

A personal handwritten TrueType font (`L Handwriting` v2.0, 104 glyphs) built directly from multi-take notebook photos of my handwriting using deterministic computer vision cleanup, spline vectorization, and TrueType font compilation.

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

Download [`dist/l-handwriting.ttf`](dist/l-handwriting.ttf) (79 KB, TrueType) and install it like any standard font:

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
| Typographic Extras (8) | `– — … •` (handwritten) + `‘ ’ “ ”` (from handwritten `'` / `"`) |
| Control / Whitespace (2) | `.notdef`, `space` (`U+0020`, `U+00A0`) |

---

## How It Was Made

In v2.0, every letter, digit, punctuation mark, operator, dash, ellipsis, and bullet is extracted directly from real pen-on-paper handwriting — replacing v1's AI-synthesized symbols with 100% authentic handwritten forms.

```
Two 4284×5712 iPhone HEIC notebook photos
(2 takes of A–Z / a–z; 4 takes of 0–9, symbols & extras)
        │
        ▼  pillow-heif + auto-deskew + illumination normalization
        │  + hybrid vertical grey_closing (ruled-line & dot-grid removal)
        ▼  multi-take segmentation & best-take curation
        │  + pinhole healing & matched stroke-weight dilation
        ├──▶ assets/sheets/letters_sheet.png  (52 letters, 2048×1860 lossless B&W)
        └──▶ assets/sheets/symbols_sheet.png  (46 digits, symbols & extras, 2048×1860)
                                        │
                                        ▼  scipy.ndimage (connected components + row baseline fit)
                            98 labeled glyph crops & baselines
                                        │
                                        ▼  2× bicubic supersampling + Gaussian smooth + vtracer splines
                            Smooth cubic Bézier SVG contours
                                        │
                                        ▼  point-in-polygon winding fix + fontTools Cu2QuPen
                            Quadratic TrueType outlines (1000 UPM)
                                        │
                                        ▼  FontBuilder (OS/2, hhea, cmap, hmtx, glyf, name, post)
                             dist/l-handwriting.ttf (79 KB, 104 glyphs)
```

### 1. Multi-Take HEIC Capture & Deterministic Line Removal (`scripts/extract_sheets.py`)

Two 4284×5712 iPhone `HEIC` photos of gel-pen handwriting on ruled/dotted notebook paper were captured:
- **Letters photo**: 2 full takes of uppercase `A–Z` and lowercase `a–z`.
- **Digits & Symbols photo**: 4 full takes of `0–9`, 32 ASCII punctuation/bracket/operator glyphs, plus handwritten en-dash (`–`), em-dash (`—`), ellipsis (`…`), and bullet (`•`).

`scripts/extract_sheets.py` converts raw notebook photos into clean `#000000`-on-`#FFFFFF` canonical PNG sheets without generative artifacts:
1. **Illumination normalization & auto-deskew**: Estimates uneven paper lighting via an 8× downsampled 85th-percentile background field, divides out shadows, and rotates each page (`-1.50°` / `+1.50°`) to maximize horizontal projection variance of the ruled lines.
2. **Hybrid vertical morphological closing**: Combines `scipy.ndimage.grey_closing` with `(7, 1)` and `(5, 1)` kernels to build a clean ink seed that erases 2–3 px ruled lines and dot grids while preserving thin horizontal strokes (`-`, `=`, `_`) and small punctuation dots (`.`, `:`, `;`, `i`, `j`, `!`, `?`, `…`).
3. **Multi-take curation & stroke-weight matching**: Selects the cleanest take per glyph from labeled contact sheets, heals microscopic gel-pen pinholes (`< 18 px²`), and applies calibrated circular Euclidean dilation (`1.1 px` on letters, `2.2 px` on symbols) so both sheets match stroke-width-to-height ratio within **1.74%** (`0.1032` on letters vs `0.1014` on symbols, `11.66 px` median stroke width) into [`assets/sheets/letters_sheet.png`](assets/sheets/letters_sheet.png) and [`assets/sheets/symbols_sheet.png`](assets/sheets/symbols_sheet.png).

### 2. Connected-Component Segmentation & Tilted Baseline Fitting

<p align="center">
  <img alt="Glyph segmentation bounding boxes and fitted row baselines" src="assets/previews/segmentation.png" width="100%">
</p>

`scripts/build_font.py` extracts all 98 handwritten glyphs deterministically:
- Binarizes ink pixels (`intensity < 180`), removes stray speckles (`area < 15 px`), and locates horizontal row bands via vertical ink projections (`gap < 5 px`).
- Merges horizontally overlapping or closely adjacent components within each row (`merge_x_gap`: `32` for letters, `45` for symbols, `65` for the extras row) so multi-part glyphs (`i`, `j`, `!`, `?`, `:`, `;`, `=`, `%`, `"`, `…`) stay unified as single characters.
- Fits a linear least-squares baseline (`y = mx + b`) across non-descender characters in each row to compute exact relative descender drops for `g`, `j`, `p`, `q`, `y`, and `Q`.

### 3. 2× Supersampled Spline Tracing (`vtracer`)

Each ~113 px native glyph crop is:
1. Masked tightly to exclude neighbor bleed and contrast-stretched (`[40, 220] → [0, 255]`).
2. Upscaled **2×** with bicubic interpolation, smoothed with a gentle Gaussian blur (`radius = 1.1`), and re-thresholded at `145` to produce clean ~230 px subpixel-accurate silhouettes.
3. Vectorized into cubic Bézier SVG paths using [`vtracer`](https://github.com/visioncortex/vtracer) (`Config.bw()`, spline mode, `corner_threshold = 55`, `splice_threshold = 45`, `length_threshold = 4.0`, `path_precision = 3`).

### 4. Winding Orientation & Cubic-to-Quadratic TrueType Compilation

TrueType `glyf` outlines require **quadratic** Bézier splines with strict contour winding in Y-up coordinates: **clockwise** for outer boundaries and **counter-clockwise** for inner counters/holes (so closed loops such as `O`, `B`, `a`, `e`, `g`, `8`, `@`, `%`, `&`, `*` render cleanly).

For every glyph, `build_font.py`:
- Splits SVG paths into closed subpaths, flips pixel Y-down coordinates into `1000 UPM` font space, and computes signed polygon areas.
- Determines containment nesting depth via ray-casting point-in-polygon tests, reversing any subpath whose winding doesn't match its parity (`even depth → CW`, `odd depth → CCW`).
- Converts cubic curves to TrueType quadratic curves using `fontTools.pens.cu2quPen.Cu2QuPen` (`max_err = 1.0`) and packs `glyf`, `loca`, `hmtx`, `cmap`, `head`, `hhea`, `OS/2`, `name`, `post`, and `maxp` via `FontBuilder`.

### 5. Typographic Metrics & Optical Tuning

- **Font metrics (`1000 UPM`)**: `ascender = 920`, `descender = -280`, `lineGap = 80`, `capHeight = 770`, `xHeight = 504`.
- **Optical alignment**: Round-bottomed glyphs (`C G O S U a c e o s u 0 3 6 8 9`) get subtle `-12` to `-14` unit baseline overshoot; `Q` uses its measured tail drop clamped to `[-110, -35]`; operators (`+ - = < > * ~ – — •`) center on the visual math axis; curly quotes (`‘ ’ “ ”`) reuse the handwritten `'` and `"` outlines; and gentle optical scaling normalizes natural pen-size outliers (`A`, `B`, `C`, `O`, `R`, `W`, `X`, `Y`, `n`, `o`, `r`, `s`, `x`, brackets, `.`, `,`, and en/em dashes).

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
  --letters assets/sheets/letters_sheet.png \
  --symbols assets/sheets/symbols_sheet.png \
  --out dist/l-handwriting.ttf \
  --previews assets/previews
```

To re-extract canonical PNG sheets from the raw notebook HEIC photos (or inspect multi-take contact sheets):

```bash
uv run scripts/extract_sheets.py --contact-sheets
uv run scripts/extract_sheets.py
```

---

## Repository Structure

```text
l-handwriting/
├── assets/
│   ├── sheets/
│   │   ├── letters_sheet.png     # Lossless B&W A–Z / a–z sheet (from IMG_0833.HEIC)
│   │   └── symbols_sheet.png     # Lossless B&W 0–9, symbols & extras sheet (from IMG_0834.HEIC)
│   └── previews/
│       ├── specimen_light.png    # Light-mode font specimen
│       ├── specimen_dark.png     # Dark-mode font specimen
│       └── segmentation.png      # Segmentation boxes & fitted row baselines
├── dist/
│   └── l-handwriting.ttf         # Compiled TrueType font (v2.000, 104 glyphs)
├── scripts/
│   ├── extract_sheets.py         # HEIC deskew, ruled-line removal & canonical sheet builder
│   └── build_font.py             # End-to-end segmentation, vectorization & TTF builder
├── pyproject.toml
├── LICENSE
└── README.md
```

## License

MIT License — see [`LICENSE`](LICENSE).
