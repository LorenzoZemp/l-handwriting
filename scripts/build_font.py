#!/usr/bin/env python3
"""Build the L Handwriting TrueType font (`dist/l-handwriting.ttf`) from clean
black-on-white glyph specimen sheets and render specimen & pipeline previews.

Usage:
    uv run scripts/build_font.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy import ndimage
from svgpathtools import CubicBezier, Line, QuadraticBezier, parse_path
import vtracer
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.recordingPen import RecordingPen
from fontTools.pens.reverseContourPen import ReverseContourPen
from fontTools.pens.ttGlyphPen import TTGlyphPen

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LETTERS_SHEET = REPO_ROOT / "assets" / "sheets" / "letters_sheet.png"
DEFAULT_SYMBOLS_SHEET = REPO_ROOT / "assets" / "sheets" / "symbols_sheet.png"
DEFAULT_OUT_TTF = REPO_ROOT / "dist" / "l-handwriting.ttf"
DEFAULT_PREVIEW_DIR = REPO_ROOT / "assets" / "previews"

LETTERS_ROWS = [
    list("ABCDEFGHIJK"),
    list("LMNOPQRSTUV"),
    list("WXYZ"),
    list("abcdefghijk"),
    list("lmnopqrstuv"),
    list("wxyz"),
]

SYMBOLS_ROWS = [
    list("0123456789"),
    list("!?:;&@#$"),
    list("()[]{}/\\"),
    list("+-=*<>%~"),
    list(",.'\"_|^`"),
    ["\u2013", "\u2014", "\u2026", "\u2022"],  # – — … •
]

# OpenType / TrueType font metrics (1000 UPM)
UPM = 1000
ASCENDER = 920
DESCENDER = -280
LINE_GAP = 80
TARGET_CAP = 770.0
UPSCALE = 2


def segment_sheet(
    img_path: Path,
    expected_rows: list[list[str]],
    merge_x_gap: int,
    row_merge_x_gaps: dict[int, int] | None = None,
):
    """Segment a black-on-white glyph sheet into labeled bounding boxes and
    linearly fitted per-row baselines.
    """
    im_gray = Image.open(img_path).convert("L")
    arr = np.array(im_gray)
    h, w = arr.shape
    mask = arr < 180

    labeled, n = ndimage.label(mask)
    sizes = ndimage.sum(mask, labeled, range(1, n + 1))
    clean_mask = np.zeros_like(mask)
    comps = []
    slices = ndimage.find_objects(labeled)
    for i, (sl, sz) in enumerate(zip(slices, sizes), start=1):
        if sz < 15:
            continue
        ys, xs = sl
        y0, y1 = ys.start, ys.stop
        x0, x1 = xs.start, xs.stop
        clean_mask[ys, xs] |= labeled[ys, xs] == i
        comps.append(
            {
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
                "cx": (x0 + x1) / 2.0,
                "cy": (y0 + y1) / 2.0,
                "area": float(sz),
            }
        )

    row_proj = clean_mask.sum(axis=1) > 0
    runs: list[list[int]] = []
    in_run = False
    s = 0
    for y in range(h):
        if row_proj[y] and not in_run:
            s = y
            in_run = True
        elif not row_proj[y] and in_run:
            runs.append([s, y])
            in_run = False
    if in_run:
        runs.append([s, h])

    merged_runs: list[list[int]] = []
    for r in runs:
        if merged_runs and r[0] - merged_runs[-1][1] < 5:
            merged_runs[-1][1] = r[1]
        else:
            merged_runs.append(r)

    if len(merged_runs) != len(expected_rows):
        raise RuntimeError(
            f"{img_path.name}: detected {len(merged_runs)} rows, expected {len(expected_rows)}"
        )

    row_comps: list[list[dict]] = [[] for _ in range(len(merged_runs))]
    for c in comps:
        best_r = min(
            range(len(merged_runs)),
            key=lambda r: max(0.0, merged_runs[r][0] - c["cy"], c["cy"] - merged_runs[r][1]),
        )
        row_comps[best_r].append(c)

    glyphs: dict[str, dict] = {}
    row_baselines: dict[int, tuple[float, float]] = {}

    for r_idx, (r_boxes, expected_chars) in enumerate(zip(row_comps, expected_rows)):
        r_boxes.sort(key=lambda b: b["x0"])
        gap = row_merge_x_gaps.get(r_idx, merge_x_gap) if row_merge_x_gaps else merge_x_gap
        groups: list[dict] = []
        for b in r_boxes:
            if not groups:
                groups.append(dict(b))
            else:
                prev = groups[-1]
                if b["x0"] <= prev["x1"] + gap:
                    prev["x0"] = min(prev["x0"], b["x0"])
                    prev["y0"] = min(prev["y0"], b["y0"])
                    prev["x1"] = max(prev["x1"], b["x1"])
                    prev["y1"] = max(prev["y1"], b["y1"])
                    prev["cx"] = (prev["x0"] + prev["x1"]) / 2.0
                    prev["cy"] = (prev["y0"] + prev["y1"]) / 2.0
                    prev["area"] += b["area"]
                else:
                    groups.append(dict(b))

        if len(groups) != len(expected_chars):
            raise RuntimeError(
                f"{img_path.name} row {r_idx}: detected {len(groups)} glyphs, expected {len(expected_chars)}"
            )

        descenders = set("gjpqyQ")
        base_pts = [
            (g["cx"], g["y1"])
            for ch, g in zip(expected_chars, groups)
            if ch not in descenders
        ]
        if len(base_pts) >= 2:
            xs = np.array([p[0] for p in base_pts])
            ys = np.array([p[1] for p in base_pts])
            m, b_int = np.polyfit(xs, ys, 1)
            row_baselines[r_idx] = (float(m), float(b_int))
        else:
            row_baselines[r_idx] = (0.0, float(np.median([g["y1"] for g in groups])))

        for ch, g in zip(expected_chars, groups):
            g["char"] = ch
            g["row"] = r_idx
            m, b_int = row_baselines[r_idx]
            g["local_baseline"] = m * g["cx"] + b_int
            glyphs[ch] = g

    return im_gray, glyphs, row_baselines


def trace_crop_to_svg_paths(im_gray: Image.Image, bbox: dict, pad: int = 6):
    """Crop a single glyph, 4x supersample + smooth, and trace spline SVG paths."""
    w_img, h_img = im_gray.size
    x0 = max(0, bbox["x0"] - pad)
    y0 = max(0, bbox["y0"] - pad)
    x1 = min(w_img, bbox["x1"] + pad)
    y1 = min(h_img, bbox["y1"] + pad)

    crop = im_gray.crop((x0, y0, x1, y1))
    arr = np.array(crop)
    bx0, by0 = bbox["x0"] - x0, bbox["y0"] - y0
    bx1, by1 = bbox["x1"] - x0, bbox["y1"] - y0
    margin = 2
    mask_keep = np.zeros_like(arr, dtype=bool)
    mask_keep[
        max(0, by0 - margin) : min(arr.shape[0], by1 + margin),
        max(0, bx0 - margin) : min(arr.shape[1], bx1 + margin),
    ] = True
    arr[~mask_keep] = 255

    arr_f = np.clip((arr.astype(np.float32) - 40.0) / (220.0 - 40.0) * 255.0, 0, 255).astype(
        np.uint8
    )
    clean_crop = Image.fromarray(arr_f, mode="L")

    up_w = clean_crop.width * UPSCALE
    up_h = clean_crop.height * UPSCALE
    up = clean_crop.resize((up_w, up_h), Image.Resampling.BICUBIC)
    up = up.filter(ImageFilter.GaussianBlur(radius=1.1))
    up_arr = np.array(up)
    bin_arr = np.where(up_arr < 145, 0, 255).astype(np.uint8)
    bin_rgba = Image.fromarray(bin_arr, mode="L").convert("RGBA")

    cfg = vtracer.Config.bw()
    cfg.mode = "spline"
    cfg.filter_speckle = 12
    cfg.corner_threshold = 55
    cfg.length_threshold = 4.0
    cfg.max_iterations = 10
    cfg.splice_threshold = 45
    cfg.path_precision = 3
    svg_str = cfg.convert_pixels(bin_rgba.tobytes(), up_w, up_h)
    root = ET.fromstring(svg_str)

    paths_data = []
    for elem in root.iter():
        if elem.tag.endswith("path"):
            d = elem.attrib.get("d", "")
            fill = elem.attrib.get("fill", "#000000").lower()
            if fill in ("#ffffff", "white", "none"):
                continue
            tf = elem.attrib.get("transform", "")
            tx, ty = 0.0, 0.0
            if "translate(" in tf:
                inside = tf.split("translate(")[1].split(")")[0]
                parts = inside.replace(",", " ").split()
                tx = float(parts[0])
                ty = float(parts[1]) if len(parts) > 1 else 0.0
            if d.strip():
                paths_data.append((d, tx, ty))

    return paths_data, (x0, y0, up_w, up_h)


def split_subpaths(svg_path):
    subpaths = []
    cur = []
    for seg in svg_path:
        if cur and abs(seg.start - cur[-1].end) > 1e-2:
            subpaths.append(cur)
            cur = [seg]
        else:
            cur.append(seg)
    if cur:
        subpaths.append(cur)
    return subpaths


def subpath_signed_area(subpath, transform_fn) -> float:
    pts = []
    for seg in subpath:
        steps = 8 if not isinstance(seg, Line) else 2
        for k in range(steps):
            c = seg.point(k / steps)
            pts.append(transform_fn(c.real, c.imag))
    if len(pts) < 3:
        return 0.0
    area = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return 0.5 * area


def subpath_bbox_and_pts(subpath, transform_fn):
    pts = []
    for seg in subpath:
        steps = 12 if not isinstance(seg, Line) else 2
        for k in range(steps):
            c = seg.point(k / steps)
            pts.append(transform_fn(c.real, c.imag))
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (min(xs), min(ys), max(xs), max(ys)), pts


def point_in_poly(pt: tuple[float, float], poly: list[tuple[float, float]]) -> bool:
    x, y = pt
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def draw_svg_paths_to_recording_pen(paths_data, transform_fn) -> RecordingPen:
    """Orient contours for TrueType glyf (even depth outer -> CW, odd depth hole -> CCW)."""
    all_subs = []
    for d, tx, ty in paths_data:
        parsed = parse_path(d)
        for sub in split_subpaths(parsed):
            if not sub:
                continue

            def tf(x, y, _tx=tx, _ty=ty):
                return transform_fn(x + _tx, y + _ty)

            area = subpath_signed_area(sub, tf)
            if abs(area) < 4.0:
                continue
            bbox, poly = subpath_bbox_and_pts(sub, tf)
            all_subs.append(
                {
                    "sub": sub,
                    "tx": tx,
                    "ty": ty,
                    "area": area,
                    "bbox": bbox,
                    "poly": poly,
                }
            )

    for i, ci in enumerate(all_subs):
        depth = 0
        test_pt = ci["poly"][0]
        for j, cj in enumerate(all_subs):
            if i == j or abs(cj["area"]) <= abs(ci["area"]):
                continue
            bx0, by0, bx1, by1 = cj["bbox"]
            if bx0 <= test_pt[0] <= bx1 and by0 <= test_pt[1] <= by1:
                if point_in_poly(test_pt, cj["poly"]):
                    depth += 1
        ci["depth"] = depth

    rec = RecordingPen()
    for ci in all_subs:
        want_cw = ci["depth"] % 2 == 0
        is_cw = ci["area"] < 0
        need_reverse = want_cw != is_cw

        sub_rec = RecordingPen()
        tx, ty = ci["tx"], ci["ty"]
        sub = ci["sub"]
        start = transform_fn(sub[0].start.real + tx, sub[0].start.imag + ty)
        sub_rec.moveTo(start)
        for seg in sub:
            if isinstance(seg, Line):
                sub_rec.lineTo(transform_fn(seg.end.real + tx, seg.end.imag + ty))
            elif isinstance(seg, CubicBezier):
                sub_rec.curveTo(
                    transform_fn(seg.control1.real + tx, seg.control1.imag + ty),
                    transform_fn(seg.control2.real + tx, seg.control2.imag + ty),
                    transform_fn(seg.end.real + tx, seg.end.imag + ty),
                )
            elif isinstance(seg, QuadraticBezier):
                sub_rec.qCurveTo(
                    transform_fn(seg.control.real + tx, seg.control.imag + ty),
                    transform_fn(seg.end.real + tx, seg.end.imag + ty),
                )
            else:
                for k in range(1, 9):
                    pt = seg.point(k / 8.0)
                    sub_rec.lineTo(transform_fn(pt.real + tx, pt.imag + ty))
        sub_rec.closePath()

        if need_reverse:
            sub_rec.replay(ReverseContourPen(rec))
        else:
            sub_rec.replay(rec)

    return rec


def recording_to_ttglyph(rec: RecordingPen):
    tt_pen = TTGlyphPen(None)
    cu2qu = Cu2QuPen(tt_pen, max_err=1.0, reverse_direction=False)
    rec.replay(cu2qu)
    return tt_pen.glyph()


def get_recording_bounds(rec: RecordingPen):
    xs, ys = [], []
    for _op, args in rec.value:
        for pt in args:
            if isinstance(pt, tuple) and len(pt) == 2:
                xs.append(pt[0])
                ys.append(pt[1])
    if not xs:
        return (0.0, 0.0, 0.0, 0.0)
    return (min(xs), min(ys), max(xs), max(ys))


def translate_recording(rec: RecordingPen, dx: float, dy: float, sx: float = 1.0, sy: float = 1.0):
    out = RecordingPen()
    for op, args in rec.value:
        new_args = []
        for a in args:
            if isinstance(a, tuple) and len(a) == 2:
                new_args.append((round(a[0] * sx + dx, 2), round(a[1] * sy + dy, 2)))
            else:
                new_args.append(a)
        getattr(out, op)(*new_args)
    return out


def make_notdef():
    pen = TTGlyphPen(None)
    pen.moveTo((60, 0))
    pen.lineTo((60, 740))
    pen.lineTo((440, 740))
    pen.lineTo((440, 0))
    pen.closePath()
    pen.moveTo((120, 60))
    pen.lineTo((380, 60))
    pen.lineTo((380, 680))
    pen.lineTo((120, 680))
    pen.closePath()
    return pen.glyph(), 500


def render_segmentation_preview(
    letters_path: Path,
    g_let: dict,
    b_let: dict,
    symbols_path: Path,
    g_sym: dict,
    b_sym: dict,
    out_path: Path,
):
    """Render a side-by-side visualization of segmented bounding boxes and fitted baselines."""
    def annotate(img_path: Path, glyphs: dict, baselines: dict, title: str):
        im = Image.open(img_path).convert("RGB")
        draw = ImageDraw.Draw(im)
        # Draw fitted baselines per row
        rows_x: dict[int, list[int]] = {}
        for g in glyphs.values():
            rows_x.setdefault(g["row"], []).extend([g["x0"], g["x1"]])
        for r_idx, (m, b_int) in baselines.items():
            xs = rows_x.get(r_idx, [])
            if not xs:
                continue
            x0, x1 = min(xs) - 12, max(xs) + 12
            draw.line([(x0, m * x0 + b_int), (x1, m * x1 + b_int)], fill=(45, 165, 220), width=2)
        for ch, g in glyphs.items():
            draw.rectangle(
                [g["x0"] - 2, g["y0"] - 2, g["x1"] + 2, g["y1"] + 2],
                outline=(225, 65, 65),
                width=2,
            )
            draw.text((g["x0"], max(0, g["y0"] - 14)), ch, fill=(30, 85, 200))
        if glyphs:
            pad_c = 45
            cx0 = max(0, min(g["x0"] for g in glyphs.values()) - pad_c)
            cy0 = max(0, min(g["y0"] for g in glyphs.values()) - pad_c)
            cx1 = min(im.width, max(g["x1"] for g in glyphs.values()) + pad_c)
            cy1 = min(im.height, max(g["y1"] for g in glyphs.values()) + pad_c)
            im = im.crop((cx0, cy0, cx1, cy1))
        return im, title

    im1, _ = annotate(letters_path, g_let, b_let, "Letters Sheet (52 glyphs)")
    im2, _ = annotate(symbols_path, g_sym, b_sym, "Digits, Symbols & Extras Sheet (46 glyphs)")

    target_h = 620
    im1 = im1.resize((int(im1.width * target_h / im1.height), target_h), Image.Resampling.LANCZOS)
    im2 = im2.resize((int(im2.width * target_h / im2.height), target_h), Image.Resampling.LANCZOS)

    pad = 28
    gap = 24
    header_h = 44
    canvas = Image.new("RGB", (pad * 2 + im1.width + gap + im2.width, pad * 2 + header_h + target_h), (246, 247, 249))
    draw = ImageDraw.Draw(canvas)

    # Borders around panels
    x1 = pad
    x2 = pad + im1.width + gap
    y0 = pad + header_h
    canvas.paste(im1, (x1, y0))
    canvas.paste(im2, (x2, y0))
    draw.rectangle([x1 - 1, y0 - 1, x1 + im1.width, y0 + target_h], outline=(210, 215, 222), width=2)
    draw.rectangle([x2 - 1, y0 - 1, x2 + im2.width, y0 + target_h], outline=(210, 215, 222), width=2)

    # Captions
    try:
        cap_font = ImageFont.truetype("/usr/share/fonts/noto/NotoSans-Regular.ttf", 20)
    except OSError:
        cap_font = ImageFont.load_default()
    draw.text((x1, pad + 6), "1. Letters Sheet — 52 glyphs + fitted row baselines (blue)", fill=(36, 41, 47), font=cap_font)
    draw.text((x2, pad + 6), "2. Digits, Symbols & Extras Sheet — 46 glyphs + bounding boxes (red)", fill=(36, 41, 47), font=cap_font)

    canvas.save(out_path)
    print(f"Saved segmentation preview to {out_path}")


def render_specimen(ttf_path: Path, out_path: Path, dark: bool = False):
    """Render a clean editorial specimen poster in light or dark mode."""
    W, H = 1600, 1020
    if dark:
        bg = (22, 24, 28)
        fg = (238, 240, 244)
        accent = (130, 185, 255)
        muted = (145, 152, 164)
        rule = (42, 46, 54)
        card_bg = (30, 33, 39)
    else:
        bg = (252, 251, 248)
        fg = (26, 28, 34)
        accent = (38, 98, 200)
        muted = (118, 124, 136)
        rule = (232, 235, 240)
        card_bg = (244, 243, 238)

    im = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(im)

    try:
        ui_font = ImageFont.truetype("/usr/share/fonts/noto/NotoSans-Regular.ttf", 15)
    except OSError:
        ui_font = ImageFont.load_default()

    # Header
    title_font = ImageFont.truetype(str(ttf_path), 66)
    draw.text((56, 36), "L Handwriting", font=title_font, fill=fg)
    draw.text(
        (58, 128),
        "104 glyphs  •  TrueType (1000 UPM)  •  100% handwritten letters, digits & symbols",
        font=ui_font,
        fill=muted,
    )
    draw.line([(56, 162), (W - 56, 162)], fill=rule, width=2)

    # Full glyph showcase card
    draw.rounded_rectangle([56, 184, W - 56, 494], radius=14, fill=card_bg, outline=rule, width=1)
    y = 204
    charset_lines = [
        (46, "ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
        (46, "abcdefghijklmnopqrstuvwxyz"),
        (44, "0123456789   ! ? : ; & @ # $   ( ) [ ] { } / \\"),
        (44, "+ - = * < > % ~   , . ' \" _ | ^ `   – — … •"),
    ]
    for sz, text in charset_lines:
        f = ImageFont.truetype(str(ttf_path), sz)
        draw.text((84, y), text, font=f, fill=fg)
        y += int(sz * 1.48) + 4

    # Sentences & size waterfall
    y = 528
    samples = [
        (40, "The quick brown fox jumps over the lazy dog.", fg),
        (36, "Pack my box with five dozen liquor jugs! (2026)", fg),
        (32, "Architecture: Client -> API Gateway -> Auth Service -> Postgres DB [v2.4]", accent),
        (28, "Flow: notebook photos (HEIC) -> line removal -> vtracer -> Cu2Qu -> l-handwriting.ttf", fg),
        (24, "Notes: Latency < 12ms | 99.9% uptime | $1,600 + $1,300 = $2,900  —  \"looks natural!\"", fg),
        (20, "Medium body (20px): Hand-printed letterforms keep natural spacing, ascenders, and descenders.", muted),
        (16, "Small label (16px): Crisp quadratic TrueType curves remain legible even in compact diagram labels and sticky notes.", muted),
    ]
    for sz, text, col in samples:
        f = ImageFont.truetype(str(ttf_path), sz)
        # Subtle baseline guide
        draw.line([(56, y + int(sz * 0.92)), (W - 56, y + int(sz * 0.92))], fill=rule, width=1)
        draw.text((56, y), text, font=f, fill=col)
        y += int(sz * 1.62) + 22

    im.save(out_path)
    print(f"Saved specimen preview to {out_path}")


def build_font(
    letters_path: Path,
    symbols_path: Path,
    out_ttf: Path,
    preview_dir: Path | None = None,
):
    im_let, g_let, b_let = segment_sheet(letters_path, LETTERS_ROWS, merge_x_gap=32)
    im_sym, g_sym, b_sym = segment_sheet(
        symbols_path,
        SYMBOLS_ROWS,
        merge_x_gap=45,
        row_merge_x_gaps={5: 65},
    )

    cap_heights = [g["y1"] - g["y0"] for ch, g in g_let.items() if ch.isupper()]
    x_chars = set("acemnorsuvwxz")
    x_heights = [g["y1"] - g["y0"] for ch, g in g_let.items() if ch in x_chars]
    dig_heights = [g["y1"] - g["y0"] for ch, g in g_sym.items() if ch.isdigit()]

    med_cap = float(np.median(cap_heights))
    med_x = float(np.median(x_heights))
    med_dig = float(np.median(dig_heights))

    scale_let = TARGET_CAP / med_cap
    scale_sym = (TARGET_CAP * 0.95) / med_dig
    x_height_units = med_x * scale_let
    mid_axis = 0.5 * x_height_units + 95.0

    # Gentle optical normalization for compact/tall hand-drawn outliers while preserving exact stroke character
    optical_boost: dict[str, float] = {
        "A": 0.90,
        "B": 0.90,
        "C": 1.08,
        "O": 1.18,
        "R": 0.90,
        "W": 1.12,
        "X": 1.12,
        "Y": 0.80,
        "n": 1.08,
        "o": 1.14,
        "r": 1.08,
        "s": 0.82,
        "x": 1.24,
    }

    def sidebearings(ch: str) -> tuple[int, int]:
        if ch in ".,;:":
            return (38, 48)
        if ch in "'\"`^":
            return (34, 34)
        if ch in "([{":
            return (48, 26)
        if ch in ")]}":
            return (26, 48)
        if ch in "iIl1!|":
            return (48, 48)
        if ch in "+-=<>*~\u2013\u2014\u2022":
            return (46, 46)
        if ch == "_":
            return (20, 20)
        if ch in "fj":
            return (36, 34)
        return (38, 42)

    round_bottom = set("CGOSUaceosu03689")

    glyph_recs: dict[str, RecordingPen] = {}
    glyph_adv: dict[str, int] = {}

    # 1. Letters A-Z, a-z
    for ch, g in g_let.items():
        paths_data, (_cx0, _cy0, _up_w, up_h) = trace_crop_to_svg_paths(im_let, g, pad=6)
        boost = optical_boost.get(ch, 1.0)
        s = (scale_let * boost) / UPSCALE

        def tf_raw(px, py, _s=s, _uh=up_h):
            return (px * _s, (_uh - py) * _s)

        rec = draw_svg_paths_to_recording_pen(paths_data, tf_raw)
        xmin, ymin, xmax, ymax = get_recording_bounds(rec)
        if xmax <= xmin:
            continue

        gh = ymax - ymin
        if ch in ("g", "j", "p", "q", "y"):
            drop_px = g["y1"] - g["local_baseline"]
            target_ymin = max(-255.0, min(-110.0, -drop_px * scale_let * boost))
        elif ch == "Q":
            drop_px = g["y1"] - g["local_baseline"]
            target_ymin = max(-110.0, min(-35.0, -drop_px * scale_let * boost))
        elif ch in round_bottom:
            target_ymin = -14.0
        else:
            target_ymin = 0.0

        lsb, rsb = sidebearings(ch)
        glyph_recs[ch] = translate_recording(rec, lsb - xmin, target_ymin - ymin)
        glyph_adv[ch] = int(round((xmax - xmin) + lsb + rsb))

    # 2. Digits & symbols
    sym_boost: dict[str, float] = {
        "(": 1.25,
        ")": 1.25,
        "[": 1.25,
        "]": 1.25,
        ".": 0.72,
        ",": 0.78,
        "\u2013": 1.40,  # Ensure en-dash is visibly wider than hyphen '-'
        "\u2014": 1.25,  # Ensure em-dash is clearly wider than en-dash '–'
    }
    for ch, g in g_sym.items():
        paths_data, (_cx0, _cy0, _up_w, up_h) = trace_crop_to_svg_paths(im_sym, g, pad=6)
        boost = sym_boost.get(ch, 1.0)
        # For dashes, stretch horizontally only so stroke thickness stays identical
        sx_sym = boost
        sy_sym = 1.0 if ch in ("\u2013", "\u2014") else boost
        s = scale_sym / UPSCALE

        def tf_raw(px, py, _s=s, _sx=sx_sym, _sy=sy_sym, _uh=up_h):
            return (px * _s * _sx, (_uh - py) * _s * _sy)

        rec = draw_svg_paths_to_recording_pen(paths_data, tf_raw)
        xmin, ymin, xmax, ymax = get_recording_bounds(rec)
        if xmax <= xmin:
            continue

        gh = ymax - ymin
        if ch.isdigit():
            target_ymin = -12.0 if ch in round_bottom else 0.0
        elif ch in "!?:&@#$%":
            if ch == ":":
                target_ymin = max(12.0, (x_height_units - gh) * 0.5 + 15.0)
            elif ch == "$":
                target_ymin = -55.0
            else:
                target_ymin = 0.0
        elif ch == ";":
            target_ymin = -95.0
        elif ch == ",":
            target_ymin = -105.0
        elif ch == ".":
            target_ymin = 0.0
        elif ch == "_":
            target_ymin = -105.0
        elif ch in "'\"":
            target_ymin = 720.0 - gh
        elif ch in "^`":
            target_ymin = 755.0 - gh
        elif ch in "()[]{}/\\|":
            target_ymin = 345.0 - gh * 0.5
        elif ch in "+-=<>*~":
            target_ymin = (480.0 if ch == "*" else mid_axis) - gh * 0.5
        elif ch in ("\u2013", "\u2014", "\u2022"):
            target_ymin = mid_axis - gh * 0.5
        elif ch == "\u2026":
            target_ymin = 0.0
        else:
            target_ymin = 0.0

        lsb, rsb = sidebearings(ch)
        glyph_recs[ch] = translate_recording(rec, lsb - xmin, target_ymin - ymin)
        glyph_adv[ch] = int(round((xmax - xmin) + lsb + rsb))

    # 3. Curly quotes derived from handwritten ' and "
    extras: dict[str, tuple[RecordingPen, int]] = {}
    if "'" in glyph_recs:
        extras["\u2018"] = (glyph_recs["'"], glyph_adv["'"])
        extras["\u2019"] = (glyph_recs["'"], glyph_adv["'"])
    if '"' in glyph_recs:
        extras["\u201C"] = (glyph_recs['"'], glyph_adv['"'])
        extras["\u201D"] = (glyph_recs['"'], glyph_adv['"'])

    # 4. Assemble TrueType font
    glyph_order = [".notdef", "space"]
    cmap = {0x20: "space", 0xA0: "space"}
    tt_glyphs = {}
    metrics = {}

    notdef_g, notdef_adv = make_notdef()
    tt_glyphs[".notdef"] = notdef_g
    metrics[".notdef"] = (notdef_adv, 60)

    tt_glyphs["space"] = TTGlyphPen(None).glyph()
    metrics["space"] = (340, 0)

    all_items = [(ch, glyph_recs[ch], glyph_adv[ch]) for ch in sorted(glyph_recs, key=ord)]
    all_items.extend((ch, rec, adv) for ch, (rec, adv) in extras.items())

    for ch, rec, adv in all_items:
        cp = ord(ch)
        gname = f"uni{cp:04X}"
        glyph_order.append(gname)
        cmap[cp] = gname
        g_tt = recording_to_ttglyph(rec)
        g_tt.recalcBounds(None)
        lsb = g_tt.xMin if g_tt.numberOfContours > 0 else 0
        tt_glyphs[gname] = g_tt
        metrics[gname] = (adv, lsb)

    fb = FontBuilder(UPM, isTTF=True)
    fb.setupGlyphOrder(glyph_order)
    fb.setupCharacterMap(cmap)
    fb.setupGlyf(tt_glyphs)
    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=ASCENDER, descent=DESCENDER, lineGap=LINE_GAP)

    family_name = "L Handwriting"
    style_name = "Regular"
    ps_name = "LHandwriting-Regular"
    fb.setupNameTable(
        {
            "copyright": "Copyright (c) 2026 Lorenzo Zemp",
            "familyName": family_name,
            "styleName": style_name,
            "uniqueFontIdentifier": f"2.000;LSZ;{ps_name}",
            "fullName": f"{family_name} {style_name}",
            "version": "Version 2.000",
            "psName": ps_name,
            "designer": "Lorenzo Zemp",
            "description": "Personal handwritten TrueType font built from 100% authentic handwritten letter, digit, and symbol sheets.",
            "licenseDescription": "MIT License",
        }
    )

    fb.setupOS2(
        sTypoAscender=ASCENDER,
        sTypoDescender=DESCENDER,
        sTypoLineGap=LINE_GAP,
        usWinAscent=ASCENDER + 40,
        usWinDescent=abs(DESCENDER) + 40,
        sxHeight=int(round(x_height_units)),
        sCapHeight=int(round(TARGET_CAP)),
        fsType=0,
    )
    fb.setupPost(underlinePosition=-120, underlineThickness=55)
    fb.setupMaxp()

    out_ttf.parent.mkdir(parents=True, exist_ok=True)
    fb.save(str(out_ttf))
    print(f"Built {out_ttf} ({len(glyph_order)} glyphs, UPM={UPM}, cap={int(TARGET_CAP)}, x-height={int(round(x_height_units))})")

    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        render_specimen(out_ttf, preview_dir / "specimen_light.png", dark=False)
        render_specimen(out_ttf, preview_dir / "specimen_dark.png", dark=True)
        render_segmentation_preview(
            letters_path,
            g_let,
            b_let,
            symbols_path,
            g_sym,
            b_sym,
            preview_dir / "segmentation.png",
        )


def main():
    parser = argparse.ArgumentParser(description="Build L Handwriting TTF from glyph sheets.")
    parser.add_argument("--letters", type=Path, default=DEFAULT_LETTERS_SHEET)
    parser.add_argument("--symbols", type=Path, default=DEFAULT_SYMBOLS_SHEET)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_TTF)
    parser.add_argument("--previews", type=Path, default=DEFAULT_PREVIEW_DIR)
    parser.add_argument("--no-previews", action="store_true")
    args = parser.parse_args()

    build_font(
        letters_path=args.letters,
        symbols_path=args.symbols,
        out_ttf=args.out,
        preview_dir=None if args.no_previews else args.previews,
    )


if __name__ == "__main__":
    main()
