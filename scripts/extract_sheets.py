#!/usr/bin/env python3
"""Extract clean, stroke-matched canonical handwriting sheets (`letters_sheet.png`
and `symbols_sheet.png`) from ruled-notebook HEIC photos.

Usage:
    uv run scripts/extract_sheets.py --contact-sheets
    uv run scripts/extract_sheets.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pillow_heif
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps
from scipy import ndimage

pillow_heif.register_heif_opener()

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LETTERS_HEIC = Path("/home/lsz/Downloads/IMG_0833.HEIC")
DEFAULT_SYMBOLS_HEIC = Path("/home/lsz/Downloads/IMG_0834.HEIC")
DEFAULT_OUT_DIR = REPO_ROOT / "assets" / "sheets"

# Canonical output sheet rows (must match scripts/build_font.py)
CANONICAL_LETTERS_ROWS = [
    list("ABCDEFGHIJK"),
    list("LMNOPQRSTUV"),
    list("WXYZ"),
    list("abcdefghijk"),
    list("lmnopqrstuv"),
    list("wxyz"),
]

CANONICAL_SYMBOLS_ROWS = [
    list("0123456789"),
    list("!?:;&@#$"),
    list("()[]{}/\\"),
    list("+-=*<>%~"),
    list(",.'\"_|^`"),
    ["\u2013", "\u2014", "\u2026", "\u2022"],  # – — … •
]

# Photo row layouts
LETTERS_PHOTO_ROWS = [
    list("ABCDEFGHIJKLMNOPQR"),
    list("STUVWXYZ"),
    list("ABCDEFGHIJKLMNOPQR"),
    list("STUVWXYZ"),
    list("abcdefghijklmnopqr"),
    list("stuvwxyz"),
    list("abcdefghijklmnopqr"),
    list("stuvwxyz"),
]

# Per-glyph selection overrides (0-indexed take; curated after inspecting contact sheets).
LETTERS_SELECTION: dict[str, int] = {
    "A": 0, "B": 0, "C": 0, "D": 0, "E": 0, "F": 0, "G": 1, "H": 0, "I": 0, "J": 0, "K": 1,
    "L": 0, "M": 0, "N": 0, "O": 0, "P": 0, "Q": 0, "R": 0, "S": 0, "T": 0, "U": 0, "V": 0,
    "W": 0, "X": 0, "Y": 1, "Z": 1,
    "a": 0, "b": 0, "c": 1, "d": 0, "e": 0, "f": 1, "g": 0, "h": 0, "i": 0, "j": 0, "k": 1,
    "l": 0, "m": 0, "n": 0, "o": 1, "p": 0, "q": 0, "r": 0, "s": 0, "t": 1, "u": 0, "v": 1,
    "w": 0, "x": 0, "y": 1, "z": 0,
}

SYMBOLS_SELECTION: dict[str, int] = {
    "0": 0, "1": 1, "2": 0, "3": 0, "4": 0, "5": 0, "6": 0, "7": 0, "8": 0, "9": 0,
    "!": 1, "?": 1, ":": 0, ";": 2, "&": 2, "@": 1, "#": 1, "$": 0,
    "(": 0, ")": 0, "[": 1, "]": 0, "{": 2, "}": 1, "/": 0, "\\": 0,
    "+": 0, "-": 1, "=": 0, "*": 0, "<": 0, ">": 0, "%": 0, "~": 0,
    ",": 0, ".": 2, "'": 0, "\"": 0, "_": 0, "|": 1, "^": 1, "`": 0,
    "\u2013": 1, "\u2014": 0, "\u2026": 0, "\u2022": 1,
}


def load_and_clean_page(
    heic_path: Path,
    crop_frac: tuple[float, float, float, float],
    angle_range: tuple[float, float] = (-3.5, 3.5),
) -> np.ndarray:
    """Load HEIC, orient via EXIF, crop, auto-deskew ruled lines, and remove paper/lines."""
    im = ImageOps.exif_transpose(Image.open(heic_path)).convert("L")
    w, h = im.size
    x0, y0, x1, y1 = (
        int(w * crop_frac[0]),
        int(h * crop_frac[1]),
        int(w * crop_frac[2]),
        int(h * crop_frac[3]),
    )
    crop = im.crop((x0, y0, x1, y1))
    arr = np.array(crop, dtype=np.float32)

    # 1. Illumination normalization (estimate paper background at 8x downscale)
    s_w, s_h = max(1, arr.shape[1] // 8), max(1, arr.shape[0] // 8)
    small = np.array(
        Image.fromarray(arr.astype(np.uint8)).resize((s_w, s_h), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    bg_small = ndimage.percentile_filter(small, percentile=85, size=17)
    bg = np.array(
        Image.fromarray(bg_small.astype(np.uint8)).resize(
            (arr.shape[1], arr.shape[0]), Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    )
    norm = np.clip(arr / np.maximum(bg, 1.0) * 255.0, 0, 255)

    # 2. Auto-deskew by maximizing horizontal variance of ruled lines (downscaled 2x)
    dark_u8 = (255.0 - norm).astype(np.uint8)
    d2 = Image.fromarray(dark_u8).resize(
        (max(1, arr.shape[1] // 2), max(1, arr.shape[0] // 2)), Image.Resampling.BILINEAR
    )
    best_ang, best_var = 0.0, -1.0
    for ang in np.linspace(angle_range[0], angle_range[1], 57):
        rot = np.array(
            d2.rotate(float(ang), resample=Image.Resampling.BILINEAR, fillcolor=0),
            dtype=np.float32,
        )
        v = float(np.var(rot.mean(axis=1)))
        if v > best_var:
            best_var = v
            best_ang = float(ang)

    norm_img = Image.fromarray(norm.astype(np.uint8), mode="L").rotate(
        best_ang, resample=Image.Resampling.BICUBIC, fillcolor=255
    )
    norm = np.array(norm_img, dtype=np.float32)
    print(f"  {heic_path.name}: deskewed by {best_ang:+.2f}° (shape {norm.shape[1]}x{norm.shape[0]})")

    # 3. Hybrid vertical morphological closing to erase ruled lines & grid dots
    c7 = ndimage.grey_closing(norm, size=(7, 1))
    c5 = ndimage.grey_closing(norm, size=(5, 1))
    seed = (c7 < 175) | (c5 < 145)
    near_ink = ndimage.binary_dilation(seed, iterations=2)
    out = np.where(near_ink & (norm < 172), norm, 255.0)

    # 4. Drop tiny isolated dust specks (< 12 px) while preserving small punctuation dots
    mask = out < 175
    lbl, n = ndimage.label(mask)
    if n > 0:
        sizes = ndimage.sum(mask, lbl, range(1, n + 1))
        keep = np.zeros(n + 1, dtype=bool)
        keep[1:] = sizes >= 12
        out = np.where(keep[lbl], out, 255.0)

    # 5. Contrast-stretch to crisp black ink on pure white
    clean_u8 = np.clip((out - 35.0) / (180.0 - 35.0) * 255.0, 0, 255).astype(np.uint8)
    return clean_u8


def find_components(arr: np.ndarray, ink_thr: int = 190, min_area: int = 16) -> list[dict]:
    mask = arr < ink_thr
    lbl, n = ndimage.label(mask)
    if n == 0:
        return []
    sizes = ndimage.sum(mask, lbl, range(1, n + 1))
    slices = ndimage.find_objects(lbl)
    comps = []
    for i, (sl, sz) in enumerate(zip(slices, sizes), start=1):
        if sl is None or sz < min_area:
            continue
        ys, xs = sl
        y0, y1 = ys.start, ys.stop
        x0, x1 = xs.start, xs.stop
        comps.append(
            {
                "x0": int(x0),
                "y0": int(y0),
                "x1": int(x1),
                "y1": int(y1),
                "cx": (x0 + x1) / 2.0,
                "cy": (y0 + y1) / 2.0,
                "area": float(sz),
            }
        )
    return comps


def merge_row_components(comps: list[dict], merge_x_gap: int) -> list[dict]:
    comps = sorted(comps, key=lambda b: b["x0"])
    groups: list[dict] = []
    for b in comps:
        if not groups:
            groups.append(dict(b))
            continue
        prev = groups[-1]
        if b["x0"] <= prev["x1"] + merge_x_gap:
            prev["x0"] = min(prev["x0"], b["x0"])
            prev["y0"] = min(prev["y0"], b["y0"])
            prev["x1"] = max(prev["x1"], b["x1"])
            prev["y1"] = max(prev["y1"], b["y1"])
            prev["cx"] = (prev["x0"] + prev["x1"]) / 2.0
            prev["cy"] = (prev["y0"] + prev["y1"]) / 2.0
            prev["area"] += b["area"]
        else:
            groups.append(dict(b))
    return groups


def cluster_rows_by_y(comps: list[dict], y_gap: int = 45, use_cy: bool = False) -> list[list[dict]]:
    """Group components into horizontal rows using vertical gaps or center-Y clustering."""
    # Use larger components (height >= 18 or area >= 60) to anchor row bands so floating dots attach to their row
    anchors = sorted([c for c in comps if (c["y1"] - c["y0"] >= 18 or c["area"] >= 70)], key=lambda c: c["cy"])
    bands: list[list[float]] = []
    if use_cy:
        cur: list[dict] = []
        for c in anchors:
            if not cur or c["cy"] - float(np.median([x["cy"] for x in cur])) > y_gap:
                if cur:
                    bands.append([min(x["y0"] for x in cur), max(x["y1"] for x in cur), float(np.median([x["cy"] for x in cur]))])
                cur = [c]
            else:
                cur.append(c)
        if cur:
            bands.append([min(x["y0"] for x in cur), max(x["y1"] for x in cur), float(np.median([x["cy"] for x in cur]))])
    else:
        for c in anchors:
            if not bands or c["y0"] - bands[-1][1] > y_gap:
                bands.append([c["y0"], c["y1"], c["cy"]])
            else:
                bands[-1][0] = min(bands[-1][0], c["y0"])
                bands[-1][1] = max(bands[-1][1], c["y1"])
                bands[-1][2] = (bands[-1][0] + bands[-1][1]) / 2.0

    rows: list[list[dict]] = [[] for _ in bands]
    for c in comps:
        best_r = min(
            range(len(bands)),
            key=lambda r: max(0.0, bands[r][0] - c["cy"], c["cy"] - bands[r][1])
            + 0.25 * abs(c["cy"] - bands[r][2]),
        )
        rows[best_r].append(c)
    return rows


def fit_row_baseline(groups: list[dict], chars: list[str], descenders: set[str]) -> tuple[float, float]:
    pts = [(g["cx"], g["y1"]) for ch, g in zip(chars, groups) if ch not in descenders]
    if len(pts) >= 2:
        xs = np.array([p[0] for p in pts])
        ys = np.array([p[1] for p in pts])
        m, b = np.polyfit(xs, ys, 1)
        return float(m), float(b)
    return 0.0, float(np.median([g["y1"] for g in groups]))


def extract_letter_candidates(arr: np.ndarray) -> dict[str, list[dict]]:
    comps = find_components(arr, ink_thr=190, min_area=18)
    rows = cluster_rows_by_y(comps, y_gap=110, use_cy=True)
    print(f"  Letters photo: detected {len(rows)} rows (expected {len(LETTERS_PHOTO_ROWS)})")
    if len(rows) != len(LETTERS_PHOTO_ROWS):
        for idx, r in enumerate(rows):
            g = merge_row_components(r, merge_x_gap=26)
            print(f"    row {idx}: {len(g)} groups, y=[{min(c['y0'] for c in r)}..{max(c['y1'] for c in r)}]")
        raise RuntimeError(f"Letters photo row count mismatch: {len(rows)} != {len(LETTERS_PHOTO_ROWS)}")

    cands: dict[str, list[dict]] = {}
    descenders = set("gjpqyQ")
    for r_idx, (r_comps, expected) in enumerate(zip(rows, LETTERS_PHOTO_ROWS)):
        groups = merge_row_components(r_comps, merge_x_gap=26)
        if len(groups) != len(expected):
            print(f"    row {r_idx}: {[ (g['x0'], g['y0'], g['x1'], g['y1']) for g in groups ]}")
            raise RuntimeError(f"Letters row {r_idx}: got {len(groups)} glyphs, expected {len(expected)}")
        m, b = fit_row_baseline(groups, expected, descenders)
        for ch, g in zip(expected, groups):
            g["char"] = ch
            g["baseline_y"] = m * g["cx"] + b
            g["drop_px"] = g["y1"] - g["baseline_y"]
            cands.setdefault(ch, []).append(g)
    return cands


def extract_symbol_candidates(arr: np.ndarray) -> dict[str, list[dict]]:
    """Segment IMG_0834 into 4 takes of digits, punctuation/brackets, operators/symbols, and extras."""
    h, w = arr.shape
    comps = find_components(arr, ink_thr=190, min_area=16)
    # Filter out any residual page-edge border component touching edges
    comps = [c for c in comps if c["x1"] < w - 5 and c["y0"] > 5]

    # Use center-Y clustering with y_gap=80 so tightly spaced rows (digits ~140px apart, punct ~135px apart)
    # stay cleanly separated while sub-line bullets/ellipses form small sub-bands!
    anchors = sorted([c for c in comps if (c["y1"] - c["y0"] >= 16 or c["area"] >= 70)], key=lambda c: c["cy"])
    bands: list[list[float]] = []
    cur: list[dict] = []
    for c in anchors:
        if not cur or c["cy"] - float(np.median([x["cy"] for x in cur])) > 75:
            if cur:
                bands.append([min(x["y0"] for x in cur), max(x["y1"] for x in cur), float(np.median([x["cy"] for x in cur]))])
            cur = [c]
        else:
            cur.append(c)
    if cur:
        bands.append([min(x["y0"] for x in cur), max(x["y1"] for x in cur), float(np.median([x["cy"] for x in cur]))])

    print(f"  Symbols photo: detected {len(bands)} raw anchor bands:")
    for i, b in enumerate(bands):
        cnt = sum(1 for c in comps if b[0] - 25 <= c["cy"] <= b[1] + 25)
        print(f"    band {i}: y=[{int(b[0])}..{int(b[1])}] cy={b[2]:.1f}, comps~{cnt}")

    cands: dict[str, list[dict]] = {}

    # Primary rows have >= 8 components (10 digits, 16 puncts, 18 ops)
    primary_bands = []
    for b in bands:
        in_b = [c for c in comps if b[0] - 20 <= c["cy"] <= b[1] + 20]
        if len(in_b) >= 8:
            primary_bands.append(b)

    print(f"  Primary bands count: {len(primary_bands)}")
    if len(primary_bands) != 12:
        raise RuntimeError(f"Expected 12 primary rows in symbols photo, found {len(primary_bands)}")

    # Digit rows: 0..3 -> 0123456789
    dig_chars = list("0123456789")
    for r_idx in range(4):
        b = primary_bands[r_idx]
        r_comps = [c for c in comps if b[0] - 20 <= c["cy"] <= b[1] + 20]
        groups = merge_row_components(r_comps, merge_x_gap=22)
        if len(groups) != 10:
            raise RuntimeError(f"Digits take {r_idx}: got {len(groups)} glyphs, expected 10")
        m, b_int = fit_row_baseline(groups, dig_chars, set())
        for ch, g in zip(dig_chars, groups):
            g["char"] = ch
            g["baseline_y"] = m * g["cx"] + b_int
            g["drop_px"] = g["y1"] - g["baseline_y"]
            cands.setdefault(ch, []).append(g)

    # Punctuation & brackets rows: 4..7 -> ! ? : ; & @ # $ ( ) [ ] { } / \
    punct_chars = list("!?:;&@#$()[]{}/\\")
    for r_idx in range(4, 8):
        b = primary_bands[r_idx]
        r_comps = [c for c in comps if b[0] - 25 <= c["cy"] <= b[1] + 25]
        groups = merge_row_components(r_comps, merge_x_gap=32)
        if len(groups) != 16:
            print(f"    Punct take {r_idx-4} groups ({len(groups)}):", [(g["x0"], g["x1"], g["y0"], g["y1"]) for g in groups])
            raise RuntimeError(f"Punct take {r_idx-4}: got {len(groups)} glyphs, expected 16")
        m, b_int = fit_row_baseline(groups, punct_chars, set(";$"))
        for ch, g in zip(punct_chars, groups):
            g["char"] = ch
            g["baseline_y"] = m * g["cx"] + b_int
            g["drop_px"] = g["y1"] - g["baseline_y"]
            cands.setdefault(ch, []).append(g)

    # Operator & symbol rows: 8..11 -> + - = * < > % ~ , . ' " _ | ^ ` – —  (plus optional trailing ... and sub-line • / ...)
    op_chars = list("+-=*<>%~") + list(",.'\"_|^`") + ["\u2013", "\u2014"]
    for idx in range(4):
        b = primary_bands[8 + idx]
        # Main line components (within y band +- 55px)
        main_comps = [c for c in comps if b[0] - 55 <= c["cy"] <= b[1] + 55]
        # Group main line with merge_x_gap=34 so %, ", = stay unified; ellipsis at far right stays separate
        groups = merge_row_components(main_comps, merge_x_gap=34)
        ell_group = None
        if len(groups) == 19:
            ell_group = groups.pop()
        elif len(groups) != 18:
            print(f"    Op take {idx} groups ({len(groups)}):", [(g["x0"], g["x1"], g["y0"], g["y1"]) for g in groups])
            raise RuntimeError(f"Op take {idx}: got {len(groups)} main glyphs, expected 18 or 19")

        m, b_int = fit_row_baseline(groups, op_chars, set(","))
        for ch, g in zip(op_chars, groups):
            g["char"] = ch
            g["baseline_y"] = m * g["cx"] + b_int
            g["drop_px"] = g["y1"] - g["baseline_y"]
            cands.setdefault(ch, []).append(g)

        # Look below main line (between b[1]+60 and next band or +260) for sub-line bullet (•) and/or ellipsis (…)
        y_hi = primary_bands[8 + idx + 1][0] - 55 if idx < 3 else b[1] + 240
        sub_comps = [c for c in comps if b[1] + 55 < c["cy"] < y_hi]
        if ell_group is not None:
            ell_group["char"] = "\u2026"
            ell_group["baseline_y"] = m * ell_group["cx"] + b_int
            ell_group["drop_px"] = ell_group["y1"] - ell_group["baseline_y"]
            cands.setdefault("\u2026", []).append(ell_group)

        if sub_comps:
            sub_groups = merge_row_components(sub_comps, merge_x_gap=45)
            for sg in sub_groups:
                if sg["x1"] - sg["x0"] > 45:
                    sg["char"] = "\u2026"
                    sg["baseline_y"] = sg["y1"]
                    sg["drop_px"] = 0.0
                    cands.setdefault("\u2026", []).append(sg)
                else:
                    # For take 0, exclude stray dot far below bullet if height > 60
                    if sg["y1"] - sg["y0"] > 65:
                        top_comps = [c for c in sub_comps if sg["x0"] <= c["cx"] <= sg["x1"] and c["cy"] < sg["y0"] + 60]
                        if top_comps:
                            sg = merge_row_components(top_comps, merge_x_gap=45)[0]
                    sg["char"] = "\u2022"
                    sg["baseline_y"] = sg["cy"]
                    sg["drop_px"] = 0.0
                    cands.setdefault("\u2022", []).append(sg)

    return cands


def heal_pinholes(bin_mask: np.ndarray, max_hole_area: int = 18) -> np.ndarray:
    """Fill tiny enclosed white pinholes strictly smaller than max_hole_area inside ink strokes."""
    inv = ~bin_mask
    lbl, n = ndimage.label(inv)
    if n == 0:
        return bin_mask
    # Background touches image border
    border_labels = set(np.unique(lbl[0, :])) | set(np.unique(lbl[-1, :])) | set(np.unique(lbl[:, 0])) | set(np.unique(lbl[:, -1]))
    sizes = ndimage.sum(inv, lbl, range(1, n + 1))
    fill_mask = bin_mask.copy()
    for i, sz in enumerate(sizes, start=1):
        if i not in border_labels and sz < max_hole_area:
            fill_mask[lbl == i] = True
    return fill_mask


def process_glyph_crop(
    arr: np.ndarray,
    bbox: dict,
    dilate_radius: float,
    blur_sigma: float = 0.65,
    pad: int = 8,
) -> tuple[np.ndarray, int]:
    """Extract a single glyph crop, heal pinholes, normalize stroke weight, and return (u8_crop, pad)."""
    h, w = arr.shape
    x0 = max(0, bbox["x0"] - pad)
    y0 = max(0, bbox["y0"] - pad)
    x1 = min(w, bbox["x1"] + pad)
    y1 = min(h, bbox["y1"] + pad)
    crop = arr[y0:y1, x0:x1].copy()

    # Mask outside bbox (+2px margin) so neighboring strokes never leak in
    bx0, by0 = bbox["x0"] - x0, bbox["y0"] - y0
    bx1, by1 = bbox["x1"] - x0, bbox["y1"] - y0
    keep = np.zeros_like(crop, dtype=bool)
    keep[max(0, by0 - 2) : min(crop.shape[0], by1 + 2), max(0, bx0 - 2) : min(crop.shape[1], bx1 + 2)] = True
    crop[~keep] = 255

    # Binary ink mask + tiny pinhole healing
    ink = crop < 185
    ch = bbox.get("char", "")
    # Drop stray dust specks on single-stroke/non-dotted glyphs (never touch multi-part glyphs)
    if ch not in set("ij!?:;\u2026\"=%"):
        lbl, n = ndimage.label(ink)
        if n > 1:
            sizes = ndimage.sum(ink, lbl, range(1, n + 1))
            max_sz = float(np.max(sizes))
            keep = np.zeros(n + 1, dtype=bool)
            for idx_c, sz in enumerate(sizes, start=1):
                if ch == ".":
                    if sz == max_sz:
                        keep[idx_c] = True
                elif sz >= 40 and sz >= 0.10 * max_sz:
                    keep[idx_c] = True
            ink = keep[lbl]
    # Fill tiny enclosed white pinholes (slightly larger allowance for solid filled bullet)
    max_hole = 120 if ch == "\u2022" else 18
    ink = heal_pinholes(ink, max_hole_area=max_hole)

    if dilate_radius > 0.0:
        dist_out = ndimage.distance_transform_edt(~ink)
        ink = dist_out <= dilate_radius
        # Re-heal any tiny specks/pinholes formed after dilation, except protect real counters
        ink = heal_pinholes(ink, max_hole_area=max_hole)

    # Crisp antialiased white-bg / black-ink rendering
    f_img = np.where(ink, 0.0, 255.0).astype(np.uint8)
    pil = Image.fromarray(f_img, mode="L").filter(ImageFilter.GaussianBlur(radius=blur_sigma))
    arr_out = np.array(pil, dtype=np.float32)
    arr_out = np.clip((arr_out - 30.0) / (225.0 - 30.0) * 255.0, 0, 255).astype(np.uint8)
    return arr_out, bbox["y1"] - y0


def measure_sheet_stroke_ratio(sheet_path: Path, ref_chars_bbox_heights: list[int]) -> tuple[float, float]:
    arr = np.array(Image.open(sheet_path).convert("L"))
    mask = arr < 170
    edt = ndimage.distance_transform_edt(mask)
    sw = float(np.percentile(edt[mask], 85)) * 2.0
    med_h = float(np.median(ref_chars_bbox_heights))
    return sw, sw / med_h


def compose_canonical_sheet(
    arr: np.ndarray,
    cands: dict[str, list[dict]],
    selection: dict[str, int],
    rows_layout: list[list[str]],
    dilate_radius: float,
    out_path: Path,
    canvas_w: int = 2048,
    row_height: int = 280,
    top_margin: int = 90,
    baseline_offset: int = 195,
) -> list[int]:
    """Assemble selected glyphs into a lossless pure-B&W PNG sheet preserving relative scale and baseline drops."""
    total_h = top_margin * 2 + row_height * len(rows_layout)
    canvas = Image.new("L", (canvas_w, total_h), 255)
    cap_or_dig_heights: list[int] = []

    for r_idx, row_chars in enumerate(rows_layout):
        n = len(row_chars)
        row_top = top_margin + r_idx * row_height
        base_y = row_top + baseline_offset

        # Evenly distribute glyphs across canvas width with generous horizontal margins
        x_margin = 140
        usable_w = canvas_w - 2 * x_margin
        step_x = usable_w / max(1, n)

        for c_idx, ch in enumerate(row_chars):
            take_idx = selection.get(ch, 0)
            takes = cands[ch]
            g = takes[min(take_idx, len(takes) - 1)]
            crop_u8, y1_in_crop = process_glyph_crop(arr, g, dilate_radius=dilate_radius, pad=8)

            # Determine exact vertical placement relative to row baseline
            if ch in set("gjpqyQ,;"):
                target_y1 = base_y + g["drop_px"]
            elif ch in set("+-=*<>~") or ch in ("\u2013", "\u2014", "\u2022"):
                # Center operators / dashes / bullet around visual mid-height (~55px above baseline)
                target_y1 = (base_y - 45) + (crop_u8.shape[0] * 0.5) - (crop_u8.shape[0] - y1_in_crop)
            elif ch in set("'\"^`"):
                # Keep quotes & carets high so they never collide with baseline neighbors
                target_y1 = base_y - 68
            elif ch == "_":
                target_y1 = base_y + 18
            else:
                target_y1 = base_y

            paste_y = int(round(target_y1 - y1_in_crop))
            cx_slot = x_margin + (c_idx + 0.5) * step_x
            paste_x = int(round(cx_slot - crop_u8.shape[1] / 2.0))

            crop_pil = Image.fromarray(crop_u8, mode="L")
            # Composite using minimum (darkest ink) so white padding never erases anything
            existing = canvas.crop((paste_x, paste_y, paste_x + crop_u8.shape[1], paste_y + crop_u8.shape[0]))
            merged = Image.fromarray(np.minimum(np.array(existing), crop_u8), mode="L")
            canvas.paste(merged, (paste_x, paste_y))

            if ch.isupper() or ch.isdigit():
                ink_ys = np.where(crop_u8 < 180)[0]
                if len(ink_ys) > 0:
                    cap_or_dig_heights.append(int(ink_ys.max() - ink_ys.min() + 1))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, optimize=True)
    print(f"Saved canonical sheet {out_path} ({canvas.size[0]}x{canvas.size[1]})")
    return cap_or_dig_heights


def render_contact_sheet(arr: np.ndarray, cands: dict[str, list[dict]], order: list[str], out_path: Path, title: str):
    """Render a labeled contact sheet showing every take for visual selection."""
    cols = 8
    cell_w, cell_h = 220, 140
    rows_n = (len(order) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * cell_w + 40, rows_n * cell_h + 70), (248, 249, 251))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/noto/NotoSans-Regular.ttf", 16)
        font_sm = ImageFont.truetype("/usr/share/fonts/noto/NotoSans-Regular.ttf", 13)
    except OSError:
        font = font_sm = ImageFont.load_default()

    draw.text((20, 18), title, fill=(25, 28, 34), font=font)
    src_im = Image.fromarray(arr, mode="L").convert("RGB")

    for idx, ch in enumerate(order):
        r, c = divmod(idx, cols)
        x0 = 20 + c * cell_w
        y0 = 56 + r * cell_h
        draw.rectangle([x0, y0, x0 + cell_w - 8, y0 + cell_h - 8], outline=(215, 220, 226), fill=(255, 255, 255))
        disp = f"{ch} (U+{ord(ch):04X})" if ord(ch) > 127 else f"'{ch}'"
        draw.text((x0 + 6, y0 + 4), disp, fill=(25, 90, 200), font=font)

        takes = cands.get(ch, [])
        if not takes:
            draw.text((x0 + 10, y0 + 50), "MISSING", fill=(210, 40, 40), font=font_sm)
            continue
        slot_w = (cell_w - 20) // max(1, len(takes))
        for t_i, g in enumerate(takes):
            pad = 4
            gx0 = max(0, g["x0"] - pad)
            gy0 = max(0, g["y0"] - pad)
            gx1 = min(src_im.width, g["x1"] + pad)
            gy1 = min(src_im.height, g["y1"] + pad)
            crop = src_im.crop((gx0, gy0, gx1, gy1))
            max_w, max_h = slot_w - 6, cell_h - 46
            scale = min(max_w / max(1, crop.width), max_h / max(1, crop.height), 1.0)
            nw, nh = max(1, int(crop.width * scale)), max(1, int(crop.height * scale))
            crop = crop.resize((nw, nh), Image.Resampling.LANCZOS)
            px = x0 + 8 + t_i * slot_w + (slot_w - 6 - nw) // 2
            py = y0 + 30 + (max_h - nh) // 2
            canvas.paste(crop, (px, py))
            draw.rectangle([px - 1, py - 1, px + nw, py + nh], outline=(225, 90, 90), width=1)
            draw.text((x0 + 10 + t_i * slot_w, y0 + cell_h - 24), f"[{t_i}]", fill=(90, 96, 108), font=font_sm)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"Saved contact sheet to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Extract clean handwriting sheets from HEIC photos.")
    parser.add_argument("--letters-heic", type=Path, default=DEFAULT_LETTERS_HEIC)
    parser.add_argument("--symbols-heic", type=Path, default=DEFAULT_SYMBOLS_HEIC)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--contact-sheets", action="store_true")
    parser.add_argument("--contact-dir", type=Path, default=REPO_ROOT / "scratch_contacts")
    parser.add_argument("--dilate-letters", type=float, default=1.1)
    parser.add_argument("--dilate-symbols", type=float, default=2.2)
    args = parser.parse_args()

    print("Cleaning photos...")
    arr_let = load_and_clean_page(args.letters_heic, (0.06, 0.10, 0.98, 0.56))
    arr_sym = load_and_clean_page(args.symbols_heic, (0.14, 0.10, 0.93, 0.74))

    print("Segmenting candidates...")
    cands_let = extract_letter_candidates(arr_let)
    cands_sym = extract_symbol_candidates(arr_sym)

    if args.contact_sheets:
        let_order = [ch for row in CANONICAL_LETTERS_ROWS for ch in row]
        sym_order = [ch for row in CANONICAL_SYMBOLS_ROWS for ch in row]
        render_contact_sheet(
            arr_let, cands_let, let_order, args.contact_dir / "candidates_letters.png",
            "Letters Candidates (IMG_0833.HEIC)"
        )
        render_contact_sheet(
            arr_sym, cands_sym, sym_order, args.contact_dir / "candidates_symbols.png",
            "Digits & Symbols Candidates (IMG_0834.HEIC)"
        )
        return

    letters_out = args.out_dir / "letters_sheet.png"
    symbols_out = args.out_dir / "symbols_sheet.png"

    cap_heights = compose_canonical_sheet(
        arr_let,
        cands_let,
        LETTERS_SELECTION,
        CANONICAL_LETTERS_ROWS,
        dilate_radius=args.dilate_letters,
        out_path=letters_out,
    )
    dig_heights = compose_canonical_sheet(
        arr_sym,
        cands_sym,
        SYMBOLS_SELECTION,
        CANONICAL_SYMBOLS_ROWS,
        dilate_radius=args.dilate_symbols,
        out_path=symbols_out,
    )

    sw_let, r_let = measure_sheet_stroke_ratio(letters_out, cap_heights)
    sw_sym, r_sym = measure_sheet_stroke_ratio(symbols_out, dig_heights)
    diff_pct = abs(r_let - r_sym) / max(r_let, r_sym) * 100.0
    print(f"Stroke metrics:")
    print(f"  Letters: stroke_w={sw_let:.2f}px, med_cap={np.median(cap_heights):.1f}px, ratio={r_let:.4f}")
    print(f"  Symbols: stroke_w={sw_sym:.2f}px, med_dig={np.median(dig_heights):.1f}px, ratio={r_sym:.4f}")
    print(f"  Ratio variance: {diff_pct:.2f}%")


if __name__ == "__main__":
    main()
