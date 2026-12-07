#!/usr/bin/env python3
"""Robust lettuce (plant) detection for the greenhouse camera images.

This is a *fresh, standalone* plant detector.  It reads the same image layout
used elsewhere in the project (``selected_images/camera_XX/YYYY-MM-DD.jpg``) but
shares no segmentation logic with the older estimator; the method here was
designed directly from the pixel statistics of these photographs.

Why a new method?
-----------------
The previous color-threshold / GrabCut detector handled green lettuce but
largely *missed red / bronze lettuce* (whose color overlaps brown soil) and
sometimes painted soil, trays, fence, tape, or background flowers as plant.

How this detector works (per image, no training data required)
--------------------------------------------------------------
1.  Gray-world white balance stabilises color across days and lighting.
2.  Per-pixel features in a perceptual space: CIELAB (L*, a*, b*), chroma C*,
    and the Excess-Green / Excess-Red vegetation indices.
3.  The image's *own* neutral soil/tray baseline (dark, low-chroma, a*~0) is
    estimated so everything is judged relative to this image's background.
4.  GREEN lettuce: a reliable Excess-Green + negative-a* threshold with a small
    boundary refinement (its signal is strong, so no aggressive growth).
5.  RED / bronze lettuce: *strict* seeds that only true red foliage can satisfy
    (warm + chromatic well above the soil baseline AND above an absolute floor
    that soil never reaches), grown by a *bounded* geodesic dilation inside a
    warm-chromatic candidate.  Each kept red region must contain enough seeds,
    so stray reddish soil specks are discarded while real leaves fill in.
6.  Rejections: blue tape/structures, bright fence / perlite / sky, and
    flowers / colored tape (vivid magenta, or *bright* warm-magenta — geraniums
    are bright while burgundy lettuce stays dark).
7.  Background-plant rejection: lettuce rests in a pot of soil on a dark tray,
    so a real plant blob is surrounded by dark pixels; blobs floating against
    the bright fence/sky (background flowers, drifted-camera foliage) are
    dropped.  Disable with ``--keep-background-plants``.

Outputs (default under ``plant_detection_output/``)
---------------------------------------------------
* ``overlays/camera_XX/DATE.jpg``  side-by-side review image
* ``masks/camera_XX/DATE.png``     binary plant mask (if --save-masks)
* ``plant_detection_summary.csv``  one row per image (pixels, green/red split,
  coverage fraction, optional cm**2)

Run ``python detect_plants.py --help`` for options.
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class SegConfig:
    """Tunable parameters.  Defaults were set from this dataset's pixel stats."""

    white_balance: bool = False  # gray-world destabilises atypical bright frames

    # green lettuce
    green_seed_exg: float = 0.20
    green_seed_a: float = -5.0
    green_seed_b: float = 3.0
    green_seed_s: float = 25.0
    green_min_l: float = 20.0
    green_cand_exg: float = 0.13
    green_cand_a: float = -2.0
    green_cand_b: float = 1.0
    green_cand_s: float = 18.0
    green_hue_min: float = 25.0
    green_hue_max: float = 95.0
    green_bg_percentile: float = 55.0
    green_seed_exg_margin: float = 0.10
    green_cand_exg_margin: float = 0.12
    green_grow_px: int = 8
    green_min_area: int = 25
    green_min_seed_px: int = 3
    green_giant_px: int = 5000
    green_giant_min_seed_frac: float = 0.10
    green_flower_buffer_px: int = 31
    green_flower_near_frac: float = 0.08

    # red / bronze lettuce (relative to the image's soil baseline)
    red_seed_da: float = 8.0      # a* margin above soil
    red_seed_a_floor: float = 9.0  # absolute a* floor soil never reaches
    red_seed_dc: float = 11.0     # chroma margin above soil
    red_seed_c_floor: float = 15.0
    red_seed_dexr: float = 0.05
    red_cand_da: float = 3.0
    red_cand_dc: float = 5.0
    red_grow_px: int = 22
    red_min_area: int = 150       # red blob must be at least this big
    red_min_seeds: int = 8        # ...and contain at least this many seeds

    # background / distractor rejection
    blue_b: float = -8.0          # b* below this == blue tape/structure
    bright_l: float = 64.0        # L* above this (with low chroma) == fence/perlite
    bright_c: float = 14.0
    flower_vivid_a: float = 26.0  # vivid magenta (flowers / pink tape)
    flower_vivid_c: float = 32.0
    flower_bright_a: float = 8.0  # bright warm-magenta (geraniums)
    flower_bright_b: float = 4.0
    flower_bright_l: float = 48.0

    # cleanup
    min_component_px: int = 60
    close_iter: int = 2
    open_iter: int = 1
    hole_max_px: int = 1500       # fill only small interior leaf gaps, not background

    # background-plant rejection ("must rest on dark tray/soil")
    reject_background_plants: bool = True
    surround_ring_px: int = 21
    surround_dark_l: float = 58.0
    surround_dark_c: float = 20.0
    surround_bright_frac: float = 0.35

    # optional physical scale
    cm2_per_px: float | None = None


# --------------------------------------------------------------------------- #
# Core image operations
# --------------------------------------------------------------------------- #
def gray_world_white_balance(bgr: np.ndarray) -> np.ndarray:
    b, g, r = cv2.split(bgr.astype(np.float32))
    mgray = (b.mean() + g.mean() + r.mean()) / 3.0
    b *= mgray / (b.mean() + 1e-6)
    g *= mgray / (g.mean() + 1e-6)
    r *= mgray / (r.mean() + 1e-6)
    return np.clip(cv2.merge([b, g, r]), 0, 255).astype(np.uint8)


def compute_features(bgr: np.ndarray) -> dict[str, np.ndarray]:
    f = bgr.astype(np.float32)
    B, G, R = f[..., 0], f[..., 1], f[..., 2]
    s = B + G + R + 1e-6
    ExG = (2 * G - R - B) / s
    ExR = (1.4 * R - G) / s
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0] * 100.0 / 255.0
    A = lab[..., 1] - 128.0
    Bb = lab[..., 2] - 128.0
    C = np.sqrt(A * A + Bb * Bb)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    H = hsv[..., 0]
    S = hsv[..., 1] * 100.0 / 255.0
    V = hsv[..., 2] * 100.0 / 255.0
    return {"L": L, "A": A, "B": Bb, "C": C, "ExG": ExG, "ExR": ExR, "H": H, "S": S, "V": V}


def _bounded_grow(seed: np.ndarray, candidate: np.ndarray, iters: int) -> np.ndarray:
    """Geodesic dilation of ``seed`` confined to ``candidate``, limited to
    ``iters`` (~pixels) of growth so a single seed cannot claim a far region."""
    cand = candidate.astype(np.uint8)
    cur = (seed & candidate).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for _ in range(max(0, iters)):
        nxt = cv2.dilate(cur, k) & cand
        if np.array_equal(nxt, cur):
            break
        cur = nxt
    return cur.astype(bool)


def _fill_small_holes(mask: np.ndarray, max_px: int) -> np.ndarray:
    """Fill small interior holes in a binary mask without closing background."""
    out = mask.astype(np.uint8).copy()
    inv = (out == 0).astype(np.uint8)
    nh, labh, sth, _ = cv2.connectedComponentsWithStats(inv, 8)
    border = set(np.unique(np.concatenate([
        labh[0, :], labh[-1, :], labh[:, 0], labh[:, -1]])))
    for i in range(1, nh):
        if i in border:
            continue
        if sth[i, cv2.CC_STAT_AREA] <= max_px:
            out[labh == i] = 1
    return out.astype(bool)


@dataclass
class SegResult:
    mask: np.ndarray            # uint8 {0,255}
    green: np.ndarray           # bool
    red: np.ndarray             # bool
    plant_px: int
    green_px: int
    red_px: int
    n_components: int
    largest_px: int


def segment_plants(bgr: np.ndarray, cfg: SegConfig,
                   roi: np.ndarray | None = None) -> SegResult:
    """Return the plant mask and component statistics for one BGR image.

    If ``roi`` (uint8 {0,1}) is given, detection is restricted to it (the soil
    baseline is still estimated from the whole frame for stability).
    """
    work = gray_world_white_balance(bgr) if cfg.white_balance else bgr
    f = compute_features(work)
    L, A, B, C, ExG, ExR, H, S, V = (f[k] for k in ("L", "A", "B", "C", "ExG", "ExR", "H", "S", "V"))

    # --- this image's neutral soil/tray baseline (exclude chromatic leaf) ---
    soil = (C < 13) & (L < 62) & (np.abs(A) < 6) & (ExG < 0.05)
    if soil.sum() < 300:
        soil = (C < 18) & (L < 68) & (np.abs(A) < 8)
    soil_a = float(np.median(A[soil])) if soil.any() else 0.0
    soil_exr = float(np.median(ExR[soil])) if soil.any() else 0.0
    soil_c = float(np.median(C[soil])) if soil.any() else 4.0

    # --- distractors ---
    flower = (((A > cfg.flower_vivid_a) & (C > cfg.flower_vivid_c)) |
              ((A > cfg.flower_bright_a) & (B < cfg.flower_bright_b) & (L > cfg.flower_bright_l)))
    blue = B < cfg.blue_b
    bright = (L > cfg.bright_l) & (C < cfg.bright_c)
    dark_support = (L < cfg.surround_dark_l) & (C < cfg.surround_dark_c)

    # --- GREEN ---
    # Use a frame-relative Excess Green threshold. Several cameras have a
    # green/blue color cast on the trays and fence; absolute ExG alone then
    # turns background into a giant false leaf. Requiring the candidate to be
    # greener than the image's own low/mid-saturation baseline rejects most of
    # that cast while keeping true yellow-green leaf tissue.
    green_bg = (L < 70) & (S < 70) & ~flower & ~blue
    green_exg_base = float(np.percentile(ExG[green_bg], cfg.green_bg_percentile)) if green_bg.any() else 0.0
    green_hue = (H >= cfg.green_hue_min) & (H <= cfg.green_hue_max)
    green_seed = (
        (ExG > max(cfg.green_seed_exg, green_exg_base + cfg.green_seed_exg_margin)) &
        (A < cfg.green_seed_a) & (B > cfg.green_seed_b) &
        (S > cfg.green_seed_s) & (L > cfg.green_min_l) &
        green_hue & ~bright & ~blue & ~flower
    )
    green_cand = (
        (ExG > max(cfg.green_cand_exg, green_exg_base + cfg.green_cand_exg_margin)) &
        (A < cfg.green_cand_a) & (B > cfg.green_cand_b) &
        (S > cfg.green_cand_s) & (L > cfg.green_min_l) &
        green_hue & ~bright & ~blue & ~flower
    )
    green_raw = _bounded_grow(green_seed, green_cand, cfg.green_grow_px).astype(np.uint8)

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    green_raw = cv2.morphologyEx(green_raw, cv2.MORPH_CLOSE, k3, iterations=1)
    green_raw = cv2.morphologyEx(green_raw, cv2.MORPH_OPEN, k3, iterations=1)
    ng, labg, statg, _ = cv2.connectedComponentsWithStats(green_raw, 8)
    green_keep = np.zeros_like(green_raw)
    flower_near = cv2.dilate(
        flower.astype(np.uint8),
        cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (cfg.green_flower_buffer_px, cfg.green_flower_buffer_px),
        ),
    ).astype(bool)
    for i in range(1, ng):
        area = statg[i, cv2.CC_STAT_AREA]
        if area < cfg.green_min_area:
            continue
        comp = labg == i
        seed_px = int((green_seed & comp).sum())
        if seed_px < cfg.green_min_seed_px:
            continue
        if area >= cfg.green_giant_px and seed_px / max(1, area) < cfg.green_giant_min_seed_frac:
            continue
        if area >= 100 and float(flower_near[comp].mean()) > cfg.green_flower_near_frac:
            continue
        green_keep[comp] = 1
    green = _fill_small_holes(green_keep, cfg.hole_max_px)

    # --- RED / bronze ---
    red_seed = ((A > soil_a + cfg.red_seed_da) & (A > cfg.red_seed_a_floor) &
                (C > soil_c + cfg.red_seed_dc) & (C > cfg.red_seed_c_floor) &
                (ExR > soil_exr + cfg.red_seed_dexr) & (L > 18) & (L < 72) &
                ~flower & ~blue)
    red_cand = ((A > soil_a + cfg.red_cand_da) & (C > soil_c + cfg.red_cand_dc) &
                (ExR > soil_exr) & (L > 16) & (L < 78) &
                ~green & ~bright & ~blue & ~flower)
    red = _bounded_grow(red_seed, red_cand, cfg.red_grow_px)

    # red blobs must be sizable and seed-dense (drops stray soil/tape seeds)
    red_u = red.astype(np.uint8)
    nr, labr, statr, _ = cv2.connectedComponentsWithStats(red_u, 8)
    red_keep = np.zeros_like(red_u)
    for i in range(1, nr):
        comp = labr == i
        if statr[i, cv2.CC_STAT_AREA] >= cfg.red_min_area and (red_seed & comp).sum() >= cfg.red_min_seeds:
            red_keep[comp] = 1
    red = red_keep.astype(bool)

    if roi is not None:
        roi_b = roi.astype(bool)
        green &= roi_b
        red &= roi_b

    # --- combine + cleanup ---
    plant = (green | red).astype(np.uint8)
    plant = cv2.morphologyEx(plant, cv2.MORPH_CLOSE, k3, iterations=cfg.close_iter)
    plant = cv2.morphologyEx(plant, cv2.MORPH_OPEN, k3, iterations=cfg.open_iter)

    n, lab, stats, _ = cv2.connectedComponentsWithStats(plant, 8)
    ring_k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (cfg.surround_ring_px, cfg.surround_ring_px))
    out = np.zeros_like(plant)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < cfg.min_component_px:
            continue
        comp = (lab == i).astype(np.uint8)
        if cfg.reject_background_plants:
            ring = cv2.dilate(comp, ring_k) & (1 - comp)
            rpx = ring > 0
            if rpx.sum() > 0:
                dark_frac = float(dark_support[rpx].mean())
                bright_frac = float(bright[rpx].mean())
                # drop only blobs floating against a predominantly bright bg
                if bright_frac > cfg.surround_bright_frac and bright_frac > dark_frac:
                    continue
        out[comp.astype(bool)] = 1

    # fill ONLY small interior holes (leaf gaps); never large enclosed background
    out = _fill_small_holes(out, cfg.hole_max_px).astype(np.uint8)

    final = out.astype(bool)
    green_f = green & final
    red_f = final & ~green_f
    mask_u8 = (final * 255).astype(np.uint8)

    nn, _, st, _ = cv2.connectedComponentsWithStats(out, 8)
    largest = int(st[1:, cv2.CC_STAT_AREA].max()) if nn > 1 else 0
    return SegResult(
        mask=mask_u8, green=green_f, red=red_f,
        plant_px=int(final.sum()), green_px=int(green_f.sum()), red_px=int(red_f.sum()),
        n_components=int(nn - 1), largest_px=largest,
    )


# --------------------------------------------------------------------------- #
# Visualisation
# --------------------------------------------------------------------------- #
def make_overlay(bgr: np.ndarray, res: SegResult) -> np.ndarray:
    """Side-by-side: original | class overlay (green=green, red=red) | contour."""
    def label(im, text):
        im = im.copy()
        cv2.rectangle(im, (0, 0), (im.shape[1], 22), (0, 0, 0), -1)
        cv2.putText(im, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        return im

    cls = bgr.copy()
    a = 0.5
    cls[res.green] = (cls[res.green] * (1 - a) + np.array((0, 200, 0)) * a).astype(np.uint8)
    cls[res.red] = (cls[res.red] * (1 - a) + np.array((0, 0, 255)) * a).astype(np.uint8)

    cont = bgr.copy()
    cnts, _ = cv2.findContours(res.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(cont, cnts, -1, (0, 255, 255), 2)

    pct = 100.0 * res.plant_px / (bgr.shape[0] * bgr.shape[1])
    return np.hstack([
        label(bgr, "original"),
        label(cls, f"green={res.green_px}  red={res.red_px}"),
        label(cont, f"plant={res.plant_px}px ({pct:.1f}%)  blobs={res.n_components}"),
    ])


# --------------------------------------------------------------------------- #
# Batch driver
# --------------------------------------------------------------------------- #
def load_roi_config(path: Path) -> dict[str, list]:
    """Load an optional per-camera ROI config restricting detection to the
    growing area (reliably excludes background ivy / flowers / fence).

    YAML/JSON shape (rectangles and/or polygons), pixel coords::

        camera_09:
          rect: [[x0, y0, x1, y1], ...]      # one or more boxes
          poly: [[[x,y],[x,y],[x,y], ...]]   # one or more polygons
    """
    import json
    text = path.read_text()
    try:
        import yaml
        data = yaml.safe_load(text)
    except Exception:
        data = json.loads(text)
    return data or {}


def build_roi_mask(shape: tuple[int, int], spec: dict | None) -> np.ndarray | None:
    if not spec:
        return None
    h, w = shape
    roi = np.zeros((h, w), np.uint8)
    for x0, y0, x1, y1 in spec.get("rect", []) or []:
        cv2.rectangle(roi, (int(x0), int(y0)), (int(x1), int(y1)), 1, -1)
    for poly in spec.get("poly", []) or []:
        cv2.fillPoly(roi, [np.asarray(poly, np.int32)], 1)
    return roi if roi.any() else None


def parse_image_path(path: Path) -> tuple[str, str] | None:
    """Return (camera_id, date_str) from selected_images/camera_XX/DATE.ext."""
    date_str = path.stem
    camera = path.parent.name
    if not camera.lower().startswith("camera"):
        return None
    return camera, date_str


def discover_images(selected_dir: Path) -> list[Path]:
    if not selected_dir.exists():
        print(f"ERROR: input directory not found: {selected_dir}", file=sys.stderr)
        return []
    return sorted(p for p in selected_dir.rglob("*")
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def run(args: argparse.Namespace) -> int:
    cfg = SegConfig(
        white_balance=not args.no_white_balance,
        reject_background_plants=not args.keep_background_plants,
        cm2_per_px=args.cm2_per_px,
    )
    selected_dir = Path(args.selected_dir)
    out_dir = Path(args.output_dir)
    overlay_dir = out_dir / "overlays"
    mask_dir = out_dir / "masks"
    out_dir.mkdir(parents=True, exist_ok=True)

    roi_cfg: dict[str, list] = {}
    if args.roi_config:
        roi_cfg = load_roi_config(Path(args.roi_config))
        print(f"Loaded ROI config for cameras: {sorted(roi_cfg)}")

    images = discover_images(selected_dir)
    if args.cameras:
        wanted = {c.strip() for c in args.cameras.split(",")}
        images = [p for p in images if p.parent.name in wanted]
    if args.limit:
        images = images[: args.limit]
    if not images:
        print("No images found to process.", file=sys.stderr)
        return 1

    print(f"Processing {len(images)} image(s) from {selected_dir} ...")
    rows = []
    for idx, path in enumerate(images, 1):
        parsed = parse_image_path(path)
        if parsed is None:
            print(f"  skip (unrecognised path): {path}")
            continue
        camera, date_str = parsed
        bgr = cv2.imread(str(path))
        if bgr is None:
            print(f"  skip (unreadable): {path}")
            continue
        roi = build_roi_mask(bgr.shape[:2], roi_cfg.get(camera)) if roi_cfg else None
        res = segment_plants(bgr, cfg, roi=roi)
        h, w = bgr.shape[:2]
        total = h * w
        row = {
            "camera": camera,
            "date": date_str,
            "image_path": str(path),
            "width": w,
            "height": h,
            "plant_px": res.plant_px,
            "green_px": res.green_px,
            "red_px": res.red_px,
            "plant_fraction": round(res.plant_px / total, 6),
            "n_components": res.n_components,
            "largest_component_px": res.largest_px,
        }
        if cfg.cm2_per_px:
            row["plant_area_cm2"] = round(res.plant_px * cfg.cm2_per_px, 4)
        rows.append(row)

        if not args.no_overlays:
            d = overlay_dir / camera
            d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / f"{date_str}.jpg"), make_overlay(bgr, res))
        if args.save_masks:
            d = mask_dir / camera
            d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / f"{date_str}.png"), res.mask)

        if idx % 25 == 0 or idx == len(images):
            print(f"  [{idx}/{len(images)}] {camera}/{date_str}: "
                  f"plant={res.plant_px}px green={res.green_px} red={res.red_px}")

    if rows:
        csv_path = out_dir / "plant_detection_summary.csv"
        fields = list(rows[0].keys())
        with open(csv_path, "w", newline="") as fh:
            wtr = csv.DictWriter(fh, fieldnames=fields)
            wtr.writeheader()
            wtr.writerows(rows)
        print(f"\nWrote {len(rows)} rows -> {csv_path}")
        if not args.no_overlays:
            print(f"Review overlays    -> {overlay_dir}/")
        if args.save_masks:
            print(f"Binary masks       -> {mask_dir}/")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Detect lettuce (green + red/bronze) in greenhouse camera images.")
    p.add_argument("--selected-dir", default="selected_images",
                   help="Input image tree: camera_XX/DATE.jpg (default: selected_images)")
    p.add_argument("--output-dir", default="plant_detection_output",
                   help="Where to write overlays, masks and the summary CSV.")
    p.add_argument("--cameras", default="",
                   help="Comma-separated camera folders to limit to, e.g. camera_01,camera_09")
    p.add_argument("--limit", type=int, default=0, help="Process only the first N images.")
    p.add_argument("--save-masks", action="store_true", help="Also save binary PNG masks.")
    p.add_argument("--no-overlays", action="store_true", help="Do not write review overlays.")
    p.add_argument("--no-white-balance", action="store_true",
                   help="Disable gray-world white balance.")
    p.add_argument("--keep-background-plants", action="store_true",
                   help="Keep plant blobs that float against bright background "
                        "(by default they are dropped as flowers/weeds).")
    p.add_argument("--cm2-per-px", type=float, default=None,
                   help="Optional cm^2 per pixel to also report physical leaf area.")
    p.add_argument("--roi-config", default="",
                   help="Optional YAML/JSON of per-camera ROIs (rect/poly) to "
                        "restrict detection to the growing area.")
    return p


if __name__ == "__main__":
    sys.exit(run(build_parser().parse_args()))
