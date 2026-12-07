#!/usr/bin/env python3
"""Reviewed green-lettuce leaf-area export for the greenhouse camera images.

This is a separate reviewed-output generator for the current manuscript work.
It intentionally does not reuse the automatic basket discovery from
``measure_leaf_area.py``.  Instead, the target geometry is explicit: for each
camera and replicate period, the two green-cultivar black baskets were reviewed
visually and encoded below.  The brown/red Sungari basket is excluded.

The script still uses OpenCV as a mechanical export tool because the dataset has
hundreds of images.  The key difference from the older output is that every
reported pot belongs to one of the manually reviewed green baskets, with six
expected pots per cultivar under each camera and twelve pots per cultivar after
combining the two cameras assigned to a treatment/replicate.

Outputs are written under ``cloud_reviewed_leaf_area_output/`` by default:

* reviewed_green_leaf_area_by_pot.csv
* reviewed_green_mean_leaf_area_by_camera_day.csv
* reviewed_green_daily_summary_by_experiment.csv
* reviewed_green_detection_layout.csv
* reviewed_green_detection_qc_report.csv
* overlays/camera_XX/YYYY-MM-DD.jpg
* masks/camera_XX/YYYY-MM-DD.png
* qa_contact_sheet_*.jpg
* reviewed_growth_by_camera_cultivar.png
* reviewed_growth_by_experiment_cultivar.png
"""

from __future__ import annotations

import argparse
import math
import os
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import pandas as pd


POT_DIAMETER_INCHES = 4.0
IN2_TO_CM2 = 6.4516
BOUNDARY_DATE = "2026-03-20"

REPLICATE_RANGES: dict[int, tuple[str, str]] = {
    1: ("2026-02-20", "2026-03-19"),
    2: ("2026-03-20", "2026-04-15"),
}

TREATMENT_MAPS: dict[int, list[dict[str, object]]] = {
    1: [
        {"treatment_order": 1, "experiment": "Always on", "cameras": [1, 2]},
        {"treatment_order": 2, "experiment": "Peak start at 4:30 AM", "cameras": [3, 4]},
        {"treatment_order": 3, "experiment": "Prediction based", "cameras": [5, 6]},
        {"treatment_order": 4, "experiment": "Peak start at 11:00 AM", "cameras": [7, 8]},
        {"treatment_order": 5, "experiment": "Heuristic based", "cameras": [9, 10]},
        {"treatment_order": 6, "experiment": "Always off", "cameras": [11, 12]},
    ],
    2: [
        {"treatment_order": 1, "experiment": "Always off", "cameras": [1, 2]},
        {"treatment_order": 2, "experiment": "Peak start at 11:00 AM", "cameras": [3, 4]},
        {"treatment_order": 3, "experiment": "Heuristic based", "cameras": [5, 6]},
        {"treatment_order": 4, "experiment": "Peak start at 4:30 AM", "cameras": [7, 8]},
        {"treatment_order": 5, "experiment": "Prediction based", "cameras": [9, 10]},
        {"treatment_order": 6, "experiment": "Always on", "cameras": [11, 12]},
    ],
}

# Reviewed basket boxes: x0, y0, x1, y1 in full image pixels.
# Hydrolique is treated as the smoother/butterhead green type; Rabello as the
# frillier green type.  Sungari/brown baskets were photographed but excluded.
GREEN_BASKETS: dict[str, dict[str, list[dict[str, object]]]] = {
    "before_2026-03-20": {
        "camera_01": [
            {"cultivar": "Hydrolique", "basket_index": 2, "box": (220, 35, 425, 385)},
            {"cultivar": "Rabello", "basket_index": 3, "box": (390, 35, 640, 390)},
        ],
        "camera_02": [
            {"cultivar": "Rabello", "basket_index": 1, "box": (25, 20, 238, 390)},
            {"cultivar": "Hydrolique", "basket_index": 2, "box": (240, 20, 440, 390)},
        ],
        "camera_03": [
            {"cultivar": "Hydrolique", "basket_index": 2, "box": (185, 30, 400, 385)},
            {"cultivar": "Rabello", "basket_index": 3, "box": (410, 30, 625, 385)},
        ],
        "camera_04": [
            {"cultivar": "Rabello", "basket_index": 1, "box": (60, 70, 245, 430)},
            {"cultivar": "Hydrolique", "basket_index": 2, "box": (255, 65, 445, 430)},
        ],
        "camera_05": [
            {"cultivar": "Hydrolique", "basket_index": 2, "box": (215, 95, 410, 455)},
            {"cultivar": "Rabello", "basket_index": 3, "box": (420, 100, 620, 445)},
        ],
        "camera_06": [
            {"cultivar": "Rabello", "basket_index": 1, "box": (95, 85, 275, 415)},
            {"cultivar": "Hydrolique", "basket_index": 2, "box": (285, 85, 455, 425)},
        ],
        "camera_07": [
            {"cultivar": "Rabello", "basket_index": 1, "box": (50, 95, 230, 410)},
            {"cultivar": "Hydrolique", "basket_index": 2, "box": (240, 90, 450, 420)},
        ],
        "camera_08": [
            {"cultivar": "Hydrolique", "basket_index": 2, "box": (285, 95, 455, 405)},
            {"cultivar": "Rabello", "basket_index": 3, "box": (470, 105, 640, 415)},
        ],
        "camera_09": [
            {"cultivar": "Hydrolique", "basket_index": 1, "box": (45, 35, 220, 435)},
            {"cultivar": "Rabello", "basket_index": 3, "box": (405, 35, 610, 435)},
        ],
        "camera_10": [
            {"cultivar": "Rabello", "basket_index": 1, "box": (0, 70, 205, 420)},
            {"cultivar": "Hydrolique", "basket_index": 3, "box": (425, 60, 640, 420)},
        ],
        "camera_11": [
            {"cultivar": "Hydrolique", "basket_index": 2, "box": (235, 95, 410, 390)},
            {"cultivar": "Rabello", "basket_index": 3, "box": (410, 85, 585, 390)},
        ],
        "camera_12": [
            {"cultivar": "Rabello", "basket_index": 1, "box": (20, 150, 220, 480)},
            {"cultivar": "Hydrolique", "basket_index": 2, "box": (220, 165, 400, 480)},
        ],
    },
    "from_2026-03-20": {
        "camera_01": [
            {"cultivar": "Hydrolique", "basket_index": 1, "box": (60, 55, 275, 430)},
            {"cultivar": "Rabello", "basket_index": 2, "box": (280, 55, 495, 420)},
        ],
        "camera_02": [
            {"cultivar": "Hydrolique", "basket_index": 1, "box": (60, 10, 270, 385)},
            {"cultivar": "Rabello", "basket_index": 2, "box": (275, 10, 475, 390)},
        ],
        "camera_03": [
            {"cultivar": "Hydrolique", "basket_index": 1, "box": (0, 45, 195, 385)},
            {"cultivar": "Rabello", "basket_index": 2, "box": (205, 45, 405, 385)},
        ],
        "camera_04": [
            {"cultivar": "Rabello", "basket_index": 2, "box": (245, 145, 415, 450)},
            {"cultivar": "Hydrolique", "basket_index": 3, "box": (420, 140, 600, 450)},
        ],
        "camera_05": [
            {"cultivar": "Hydrolique", "basket_index": 1, "box": (0, 115, 200, 455)},
            {"cultivar": "Rabello", "basket_index": 2, "box": (205, 115, 425, 455)},
        ],
        "camera_06": [
            {"cultivar": "Hydrolique", "basket_index": 1, "box": (80, 65, 270, 455)},
            {"cultivar": "Rabello", "basket_index": 2, "box": (275, 70, 455, 430)},
        ],
        "camera_07": [
            {"cultivar": "Hydrolique", "basket_index": 1, "box": (20, 90, 195, 420)},
            {"cultivar": "Rabello", "basket_index": 2, "box": (200, 90, 380, 420)},
        ],
        "camera_08": [
            {"cultivar": "Hydrolique", "basket_index": 1, "box": (75, 110, 270, 445)},
            {"cultivar": "Rabello", "basket_index": 2, "box": (245, 115, 455, 445)},
        ],
        "camera_09": [
            {"cultivar": "Hydrolique", "basket_index": 1, "box": (60, 145, 245, 435)},
            {"cultivar": "Rabello", "basket_index": 3, "box": (435, 150, 625, 455)},
        ],
        "camera_10": [
            {"cultivar": "Hydrolique", "basket_index": 1, "box": (0, 60, 210, 425)},
            {"cultivar": "Rabello", "basket_index": 2, "box": (210, 50, 425, 410)},
        ],
        "camera_11": [
            {"cultivar": "Hydrolique", "basket_index": 1, "box": (92, 42, 260, 395)},
            {"cultivar": "Rabello", "basket_index": 2, "box": (270, 42, 443, 395)},
        ],
        "camera_12": [
            {"cultivar": "Rabello", "basket_index": 2, "box": (190, 145, 400, 480)},
            {"cultivar": "Hydrolique", "basket_index": 3, "box": (390, 130, 575, 470)},
        ],
    },
}


@dataclass(frozen=True)
class PotTarget:
    camera_id: str
    period_label: str
    cultivar: str
    basket_index: int
    pot_slot: int
    pot_id: str
    x: float
    y: float
    radius_px: float
    box: tuple[int, int, int, int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selected-dir", type=Path, default=Path("selected_images"))
    parser.add_argument("--output-dir", type=Path, default=Path("cloud_reviewed_leaf_area_output"))
    parser.add_argument("--save-masks", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-overlays", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-images", type=int, default=0, help="Debug limit; 0 means all images.")
    return parser.parse_args()


def discover_images(selected_dir: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    return sorted(p for p in selected_dir.glob("camera_*/*") if p.suffix.lower() in exts)


def parse_image_path(path: Path) -> tuple[str, str]:
    return path.parent.name, path.stem


def period_label_for_date(date_str: str) -> str:
    return "before_2026-03-20" if date_str < BOUNDARY_DATE else "from_2026-03-20"


def replicate_for_date(date_str: str) -> tuple[int | None, int | None, bool]:
    d = date.fromisoformat(date_str)
    for rep, (start_s, end_s) in REPLICATE_RANGES.items():
        start = date.fromisoformat(start_s)
        end = date.fromisoformat(end_s)
        if start <= d <= end:
            return rep, (d - start).days + 1, True
    return None, None, False


def treatment_for_camera(replicate: int | None, camera_id: str) -> tuple[str | None, int | None, str | None]:
    if replicate is None:
        return None, None, None
    cam_num = int(re.search(r"(\d+)$", camera_id).group(1))
    for row in TREATMENT_MAPS[replicate]:
        cameras = row["cameras"]
        if cam_num in cameras:
            pair = "-".join(f"camera_{int(c):02d}" for c in cameras)
            return str(row["experiment"]), int(row["treatment_order"]), pair
    return None, None, None


def clamp_box(box: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = box
    x0 = max(0, min(width - 2, int(x0)))
    y0 = max(0, min(height - 2, int(y0)))
    x1 = max(x0 + 1, min(width, int(x1)))
    y1 = max(y0 + 1, min(height, int(y1)))
    return x0, y0, x1, y1


def load_scale_by_camera() -> dict[str, float]:
    path = Path("leaf_area_green_output/scale_by_camera.csv")
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    return dict(zip(df["camera"].astype(str), df["scale_px_per_inch"].astype(float)))


def make_pot_targets(camera_id: str, date_str: str, image_shape: tuple[int, int], scale_ppi: float) -> list[PotTarget]:
    period = period_label_for_date(date_str)
    h, w = image_shape
    baskets = GREEN_BASKETS[period][camera_id]
    targets: list[PotTarget] = []
    radius_px = max(12.0, min(0.5 * scale_ppi * POT_DIAMETER_INCHES, 42.0))
    for basket in baskets:
        x0, y0, x1, y1 = clamp_box(tuple(basket["box"]), w, h)
        bw = x1 - x0
        bh = y1 - y0
        xs = [x0 + 0.28 * bw, x0 + 0.72 * bw]
        ys = [y0 + 0.18 * bh, y0 + 0.50 * bh, y0 + 0.82 * bh]
        slot = 1
        for yy in ys:
            for xx in xs:
                pot_id = f"{camera_id}_B{int(basket['basket_index'])}_P{slot:02d}_{basket['cultivar']}"
                targets.append(
                    PotTarget(
                        camera_id=camera_id,
                        period_label=period,
                        cultivar=str(basket["cultivar"]),
                        basket_index=int(basket["basket_index"]),
                        pot_slot=slot,
                        pot_id=pot_id,
                        x=float(xx),
                        y=float(yy),
                        radius_px=radius_px,
                        box=(x0, y0, x1, y1),
                    )
                )
                slot += 1
    return targets


def compute_green_mask(bgr: np.ndarray, basket_region: np.ndarray) -> np.ndarray:
    """Segment green lettuce inside reviewed basket regions.

    The thresholds are intentionally conservative outside green/yellow-green
    chromatic regions and reject blue rails, white mesh, black trays, red/brown
    Sungari leaves, and neutral potting media.
    """
    f = bgr.astype(np.float32)
    blue, green, red = f[..., 0], f[..., 1], f[..., 2]
    denom = red + green + blue + 1e-6
    exg = (2.0 * green - red - blue) / denom
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lstar = lab[..., 0] * 100.0 / 255.0
    astar = lab[..., 1] - 128.0
    bstar = lab[..., 2] - 128.0
    chroma = np.sqrt(astar * astar + bstar * bstar)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hue = hsv[..., 0]
    sat = hsv[..., 1] * 100.0 / 255.0
    val = hsv[..., 2] * 100.0 / 255.0

    region = basket_region.astype(bool)
    bg = region & (sat < 65) & (lstar < 82) & (astar < 8)
    exg_base = float(np.percentile(exg[bg], 62)) if np.count_nonzero(bg) > 200 else 0.02
    exg_thr = max(0.085, exg_base + 0.045)

    normal_green = (
        (exg > exg_thr)
        & (hue >= 23)
        & (hue <= 98)
        & (sat > 18)
        & (val > 17)
        & (astar < 3.0)
        & (bstar > -4.0)
    )
    sunlit_green = (
        (hue >= 18)
        & (hue <= 102)
        & (sat > 11)
        & (val > 50)
        & (green > red * 1.015)
        & (green > blue * 0.96)
        & (astar < 5.0)
        & (bstar > -6.0)
    )
    yellow_green = (
        (exg > max(0.055, exg_base + 0.02))
        & (hue >= 18)
        & (hue <= 112)
        & (sat > 22)
        & (val > 24)
        & (astar < 7.0)
        & (bstar > 0.0)
    )
    pale_sunlit_green = (
        (exg > max(0.030, exg_base + 0.006))
        & (hue >= 16)
        & (hue <= 115)
        & (val > 42)
        & (green > red * 1.004)
        & (green > blue * 0.985)
        & (astar < 2.5)
        & (bstar > -4.0)
    )
    reject = (
        ((sat < 7) & (val > 55) & (exg < 0.040) & (astar > -3.0))
        | ((hue >= 92) & (hue <= 135) & (sat > 18) & (bstar < -4))
        | (bstar < -10)
        | ((astar > 8) & (chroma > 14))
        | (lstar < 10)
    )
    mask = region & (normal_green | sunlit_green | yellow_green | pale_sunlit_green) & ~reject

    mask_u8 = mask.astype(np.uint8)
    mask_u8 = cv2.morphologyEx(
        mask_u8,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )
    mask_u8 = cv2.morphologyEx(
        mask_u8,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, 8)
    clean = np.zeros_like(mask_u8)
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= 20:
            clean[labels == i] = 1
    return clean.astype(bool)


def region_from_targets(shape: tuple[int, int], targets: list[PotTarget]) -> np.ndarray:
    h, w = shape
    region = np.zeros((h, w), np.uint8)
    seen = set()
    for t in targets:
        if t.box in seen:
            continue
        seen.add(t.box)
        x0, y0, x1, y1 = t.box
        cv2.rectangle(region, (x0, y0), (x1, y1), 1, -1)
    return region


def keep_supported_components(mask: np.ndarray, targets: list[PotTarget], support_factor: float = 1.28) -> np.ndarray:
    support = np.zeros(mask.shape, np.uint8)
    for t in targets:
        cv2.circle(
            support,
            (int(round(t.x)), int(round(t.y))),
            int(round(t.radius_px * support_factor)),
            1,
            -1,
        )
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    out = np.zeros_like(mask, dtype=np.uint8)
    sup = support > 0
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 20:
            continue
        comp = labels == i
        overlap = float(np.count_nonzero(comp & sup)) / float(area)
        if overlap >= 0.025:
            out[comp] = 1
    return out.astype(bool)


def assign_pixels(mask: np.ndarray, targets: list[PotTarget]) -> tuple[np.ndarray, np.ndarray]:
    centers = np.array([[t.x, t.y] for t in targets], dtype=np.float32)
    radii = np.array([t.radius_px for t in targets], dtype=np.float32)
    ys, xs = np.where(mask)
    counts = np.zeros(len(targets), dtype=int)
    assigned = np.zeros_like(mask, dtype=bool)
    if len(xs) == 0 or len(targets) == 0:
        return counts, assigned
    pts = np.column_stack([xs, ys]).astype(np.float32)
    # Twelve targets per image, so a dense distance matrix is simpler and stable.
    dist = np.sqrt(((pts[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2))
    idx = dist.argmin(axis=1)
    min_dist = dist[np.arange(len(pts)), idx]
    ok = min_dist <= (2.15 * radii[idx])
    if np.any(ok):
        counts = np.bincount(idx[ok], minlength=len(targets))
        assigned[ys[ok], xs[ok]] = True
    return counts, assigned


def draw_overlay(
    bgr: np.ndarray,
    targets: list[PotTarget],
    assigned_mask: np.ndarray,
    counts: np.ndarray,
    scale_ppi: float,
    title: str,
) -> np.ndarray:
    overlay = bgr.copy()
    tint = np.zeros_like(overlay)
    tint[..., 1] = 255
    if np.any(assigned_mask):
        overlay[assigned_mask] = (
            0.45 * overlay[assigned_mask].astype(np.float32)
            + 0.55 * tint[assigned_mask].astype(np.float32)
        ).astype(np.uint8)
    contour_mask = assigned_mask.astype(np.uint8)
    contours, _ = cv2.findContours(contour_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 255, 255), 2)
    cm2_per_px = IN2_TO_CM2 / (scale_ppi * scale_ppi)
    box_to_label = {}
    for t in targets:
        box_to_label.setdefault(t.box, f"B{t.basket_index} {t.cultivar}")
    for box, label in box_to_label.items():
        x0, y0, x1, y1 = box
        cv2.rectangle(overlay, (x0, y0), (x1, y1), (0, 165, 255), 2)
        cv2.putText(
            overlay,
            label,
            (x0 + 4, max(18, y0 + 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 165, 255),
            2,
            cv2.LINE_AA,
        )
    for i, t in enumerate(targets):
        area_cm2 = counts[i] * cm2_per_px
        center = (int(round(t.x)), int(round(t.y)))
        cv2.circle(overlay, center, int(round(t.radius_px)), (255, 0, 0), 1)
        cv2.putText(
            overlay,
            f"{t.pot_slot}:{area_cm2:.0f}",
            (center[0] - 18, center[1] + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            overlay,
            f"{t.pot_slot}:{area_cm2:.0f}",
            (center[0] - 18, center[1] + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
    cv2.rectangle(overlay, (0, 0), (overlay.shape[1], 27), (0, 0, 0), -1)
    cv2.putText(overlay, title, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return overlay


def make_contact_sheet(image_paths: Iterable[Path], out_path: Path, thumb_size: tuple[int, int] = (320, 240)) -> None:
    thumbs = []
    for p in image_paths:
        im = cv2.imread(str(p))
        if im is None:
            continue
        thumb = cv2.resize(im, thumb_size, interpolation=cv2.INTER_AREA)
        label = f"{p.parent.name} {p.stem}"
        cv2.rectangle(thumb, (0, 0), (thumb_size[0], 24), (0, 0, 0), -1)
        cv2.putText(thumb, label, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        thumbs.append(thumb)
    if not thumbs:
        return
    cols = 3
    rows = []
    blank = np.zeros_like(thumbs[0])
    for i in range(0, len(thumbs), cols):
        row = thumbs[i : i + cols]
        if len(row) < cols:
            row = row + [blank] * (cols - len(row))
        rows.append(np.hstack(row))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack(rows))


def plot_growth(
    camera_summary: pd.DataFrame,
    experiment_summary: pd.DataFrame,
    out_dir: Path,
    stem_prefix: str = "reviewed",
) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(Path("tmp/matplotlib")))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    valid = camera_summary[camera_summary["inside_replicate_period"]].copy()
    if valid.empty:
        return
    colors = {"Hydrolique": "#1b9e77", "Rabello": "#7570b3"}
    cameras = sorted(valid["camera_id"].unique())
    ncols = 4
    nrows = math.ceil(len(cameras) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 2.7 * nrows), sharex=False)
    axes = np.atleast_1d(axes).ravel()
    for ax, cam in zip(axes, cameras):
        sub_cam = valid[valid["camera_id"] == cam]
        for cultivar, part in sub_cam.groupby("lettuce_cultivar"):
            part = part.sort_values(["replicate", "replicate_day"])
            ax.plot(
                part["date"],
                part["mean_leaf_area_sq_cm"],
                "o-",
                ms=2.8,
                lw=1.2,
                label=cultivar,
                color=colors.get(cultivar),
            )
        ax.set_title(cam, fontsize=9)
        ax.tick_params(axis="x", rotation=60, labelsize=6)
        ax.grid(alpha=0.25)
    for ax in axes[len(cameras) :]:
        ax.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.supylabel("mean leaf area per pot (cm$^2$)")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / f"{stem_prefix}_growth_by_camera_cultivar.png", dpi=160)
    plt.close(fig)

    valid_exp = experiment_summary[experiment_summary["inside_replicate_period"]].copy()
    if valid_exp.empty:
        return
    experiments = sorted(valid_exp["experiment"].dropna().unique())
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=False, sharey=True)
    axes = axes.ravel()
    for ax, exp in zip(axes, experiments):
        sub_exp = valid_exp[valid_exp["experiment"] == exp]
        for rep, ls in [(1, "-"), (2, "--")]:
            for cultivar, part in sub_exp[sub_exp["replicate"] == rep].groupby("lettuce_cultivar"):
                part = part.sort_values("replicate_day")
                ax.plot(
                    part["replicate_day"],
                    part["mean_leaf_area_sq_cm"],
                    marker="o",
                    ms=2.8,
                    lw=1.3,
                    ls=ls,
                    color=colors.get(cultivar),
                    label=f"R{rep} {cultivar}",
                )
        ax.set_title(exp, fontsize=10)
        ax.set_xlabel("replicate day")
        ax.grid(alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
    fig.supylabel("mean leaf area per pot (cm$^2$)")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_dir / f"{stem_prefix}_growth_by_experiment_cultivar.png", dpi=160)
    plt.close(fig)


def write_cleaned_outputs(pot_df: pd.DataFrame, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Write cleaned reviewed data while preserving raw image measurements.

    Late images that no longer contain the target green baskets can produce
    artificial collapse to near zero.  Those rows are flagged by comparing the
    camera/cultivar daily mean against the previous running maximum.  Cleaned
    pot values are then interpolated or carried across short gaps and converted
    to a nondecreasing trajectory, because leaf area should not shrink in the
    analysis signal.
    """
    clean = pot_df.copy()
    clean["leaf_area_sq_cm_raw"] = clean["leaf_area_sq_cm"].astype(float)
    clean["leaf_area_sq_in_raw"] = clean["leaf_area_sq_in"].astype(float)
    clean["image_quality_flag"] = True
    clean["image_quality_reason"] = ""
    clean["cleaning_action"] = "accepted_raw"
    clean["cleaning_reason"] = ""

    cam_mean = (
        clean[clean["inside_replicate_period"]]
        .groupby(["replicate", "camera_id", "lettuce_cultivar", "date", "replicate_day"], as_index=False)
        ["leaf_area_sq_cm_raw"]
        .mean()
        .sort_values(["replicate", "camera_id", "lettuce_cultivar", "replicate_day"])
    )
    invalid_keys: set[tuple[float, str, str, str]] = set()
    for _, group in cam_mean.groupby(["replicate", "camera_id", "lettuce_cultivar"], dropna=True):
        group = group.sort_values("replicate_day").copy()
        running_prev = group["leaf_area_sq_cm_raw"].cummax().shift(1)
        invalid = (
            (group["replicate_day"] >= 20)
            & (running_prev >= 40.0)
            & (group["leaf_area_sq_cm_raw"] < 0.45 * running_prev)
        )
        for row in group[invalid].itertuples(index=False):
            invalid_keys.add((float(row.replicate), str(row.camera_id), str(row.lettuce_cultivar), str(row.date)))

    if invalid_keys:
        key_series = list(
            zip(
                clean["replicate"].astype(float),
                clean["camera_id"].astype(str),
                clean["lettuce_cultivar"].astype(str),
                clean["date"].astype(str),
            )
        )
        invalid_mask = pd.Series([key in invalid_keys for key in key_series], index=clean.index)
        clean.loc[invalid_mask, "image_quality_flag"] = False
        clean.loc[invalid_mask, "image_quality_reason"] = "late_frame_target_baskets_missing_or_misaligned"
        clean.loc[invalid_mask, "cleaning_action"] = "invalid_frame_removed_before_fill"
        clean.loc[invalid_mask, "cleaning_reason"] = "late camera/cultivar mean collapsed below 45% of previous running maximum"
    else:
        invalid_mask = pd.Series(False, index=clean.index)

    clean["leaf_area_sq_cm_clean"] = clean["leaf_area_sq_cm_raw"].where(~invalid_mask, np.nan)
    clean["leaf_area_sq_in_clean"] = clean["leaf_area_sq_in_raw"].where(~invalid_mask, np.nan)

    for _, idx in clean[clean["inside_replicate_period"]].groupby(
        ["replicate", "camera_id", "pot_id", "lettuce_cultivar"], dropna=True
    ).groups.items():
        idx = list(idx)
        sub = clean.loc[idx].sort_values("date")
        ordered_idx = sub.index
        raw_vals = sub["leaf_area_sq_cm_clean"].astype(float)
        filled = raw_vals.interpolate(limit=2, limit_direction="both")
        filled = filled.ffill(limit=2).bfill(limit=1)
        if filled.notna().any():
            mono = pd.Series(np.maximum.accumulate(filled.fillna(0.0).to_numpy()), index=ordered_idx)
        else:
            mono = filled

        for row_idx in ordered_idx:
            before = clean.at[row_idx, "leaf_area_sq_cm_clean"]
            after = mono.at[row_idx]
            if pd.isna(after):
                clean.at[row_idx, "is_reliable_clean"] = False
                continue
            if pd.isna(before):
                clean.at[row_idx, "cleaning_action"] = "filled_invalid_or_missing_frame"
                clean.at[row_idx, "cleaning_reason"] = append_reason(
                    str(clean.at[row_idx, "cleaning_reason"]),
                    "filled from adjacent valid days within same pot/camera/cultivar",
                )
            elif after > before + 1e-6:
                clean.at[row_idx, "cleaning_action"] = "monotonic_adjusted"
                clean.at[row_idx, "cleaning_reason"] = append_reason(
                    str(clean.at[row_idx, "cleaning_reason"]),
                    "raised to previous cleaned value to enforce nondecreasing growth",
                )
            clean.at[row_idx, "leaf_area_sq_cm_clean"] = round(float(after), 5)
            clean.at[row_idx, "leaf_area_sq_in_clean"] = round(float(after) / IN2_TO_CM2, 5)

    clean["is_reliable_clean"] = clean["leaf_area_sq_cm_clean"].notna()
    cleaned_pot_path = out_dir / "reviewed_green_leaf_area_by_pot_cleaned.csv"
    clean.to_csv(cleaned_pot_path, index=False)

    camera_clean = (
        clean[clean["inside_replicate_period"] & clean["is_reliable_clean"]]
        .groupby(
            [
                "date",
                "replicate",
                "replicate_day",
                "inside_replicate_period",
                "experiment",
                "treatment_order",
                "camera_id",
                "camera_pair",
                "lettuce_cultivar",
            ],
            as_index=False,
        )
        .agg(
            number_of_pots=("pot_id", "nunique"),
            mean_leaf_area_sq_in=("leaf_area_sq_in_clean", "mean"),
            std_leaf_area_sq_in=("leaf_area_sq_in_clean", "std"),
            mean_leaf_area_sq_cm=("leaf_area_sq_cm_clean", "mean"),
            std_leaf_area_sq_cm=("leaf_area_sq_cm_clean", "std"),
        )
        .sort_values(["replicate", "replicate_day", "camera_id", "lettuce_cultivar"])
    )
    experiment_clean = (
        clean[clean["inside_replicate_period"] & clean["is_reliable_clean"]]
        .groupby(
            [
                "date",
                "replicate",
                "replicate_day",
                "experiment",
                "treatment_order",
                "camera_pair",
                "lettuce_cultivar",
            ],
            as_index=False,
        )
        .agg(
            number_of_pots=("pot_id", "nunique"),
            number_of_camera_images=("camera_id", "nunique"),
            mean_leaf_area_sq_in=("leaf_area_sq_in_clean", "mean"),
            std_leaf_area_sq_in=("leaf_area_sq_in_clean", "std"),
            median_leaf_area_sq_in=("leaf_area_sq_in_clean", "median"),
            mean_leaf_area_sq_cm=("leaf_area_sq_cm_clean", "mean"),
            std_leaf_area_sq_cm=("leaf_area_sq_cm_clean", "std"),
            median_leaf_area_sq_cm=("leaf_area_sq_cm_clean", "median"),
        )
        .sort_values(["replicate", "replicate_day", "treatment_order", "lettuce_cultivar"])
    )
    experiment_clean["inside_replicate_period"] = True

    camera_clean.to_csv(out_dir / "reviewed_green_mean_leaf_area_by_camera_day_cleaned.csv", index=False)
    experiment_clean.to_csv(out_dir / "reviewed_green_daily_summary_by_experiment_cleaned.csv", index=False)
    report = pd.DataFrame(
        [
            {"metric": "cleaned_pot_rows", "value": int(clean.shape[0])},
            {"metric": "late_invalid_camera_cultivar_days", "value": int(len(invalid_keys))},
            {"metric": "rows_filled_or_interpolated", "value": int((clean["cleaning_action"] == "filled_invalid_or_missing_frame").sum())},
            {"metric": "rows_monotonic_adjusted", "value": int((clean["cleaning_action"] == "monotonic_adjusted").sum())},
            {"metric": "cleaning_rule", "value": "flag late camera/cultivar means below 45% of previous running maximum; short-gap fill; per-pot cumulative maximum"},
        ]
    )
    report.to_csv(out_dir / "reviewed_green_cleaning_report.csv", index=False)
    plot_growth(camera_clean, experiment_clean, out_dir, stem_prefix="reviewed_cleaned")
    return clean, camera_clean, experiment_clean


def append_reason(current: str, addition: str) -> str:
    current = current.strip("; ")
    if not current:
        return addition
    if addition in current:
        return current
    return f"{current}; {addition}"


def run() -> int:
    args = parse_args()
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir = out_dir / "overlays"
    mask_dir = out_dir / "masks"
    if args.save_overlays:
        overlay_dir.mkdir(parents=True, exist_ok=True)
    if args.save_masks:
        mask_dir.mkdir(parents=True, exist_ok=True)

    image_paths = discover_images(args.selected_dir)
    if args.max_images:
        image_paths = image_paths[: args.max_images]
    if not image_paths:
        raise SystemExit(f"No selected images found under {args.selected_dir}")

    scales = load_scale_by_camera()
    pot_rows: list[dict[str, object]] = []
    image_rows: list[dict[str, object]] = []
    missing_layouts: list[str] = []

    for idx, path in enumerate(image_paths, 1):
        camera_id, date_str = parse_image_path(path)
        bgr = cv2.imread(str(path))
        if bgr is None:
            print(f"[WARN] unreadable image skipped: {path}")
            continue
        if camera_id not in GREEN_BASKETS[period_label_for_date(date_str)]:
            missing_layouts.append(f"{camera_id}/{date_str}")
            continue
        scale_ppi = float(scales.get(camera_id, 18.0))
        targets = make_pot_targets(camera_id, date_str, bgr.shape[:2], scale_ppi)
        region = region_from_targets(bgr.shape[:2], targets)
        raw_green = compute_green_mask(bgr, region)
        supported = keep_supported_components(raw_green, targets)
        counts, assigned = assign_pixels(supported, targets)
        cm2_per_px = IN2_TO_CM2 / (scale_ppi * scale_ppi)
        sqin_per_px = 1.0 / (scale_ppi * scale_ppi)
        replicate, replicate_day, inside_period = replicate_for_date(date_str)
        experiment, treatment_order, camera_pair = treatment_for_camera(replicate, camera_id)

        for i, target in enumerate(targets):
            leaf_px = int(counts[i])
            pot_rows.append(
                {
                    "date": date_str,
                    "replicate": replicate,
                    "replicate_day": replicate_day,
                    "inside_replicate_period": inside_period,
                    "experiment": experiment,
                    "treatment_order": treatment_order,
                    "camera_id": camera_id,
                    "camera_pair": camera_pair,
                    "basket_index": target.basket_index,
                    "pot_slot": target.pot_slot,
                    "pot_id": target.pot_id,
                    "lettuce_cultivar": target.cultivar,
                    "selected_image_path": str(path),
                    "pot_center_x_px": round(target.x, 2),
                    "pot_center_y_px": round(target.y, 2),
                    "pot_radius_px": round(target.radius_px, 2),
                    "pot_diameter_px": round(2.0 * target.radius_px, 2),
                    "scale_px_per_inch": round(scale_ppi, 4),
                    "leaf_area_pixels": leaf_px,
                    "leaf_area_sq_in": round(leaf_px * sqin_per_px, 5),
                    "leaf_area_sq_cm": round(leaf_px * cm2_per_px, 5),
                    "detection_method": "reviewed_green_basket_grid_mask",
                    "cultivar_note": "Sungari/brown basket excluded from green-lettuce image analysis",
                }
            )

        by_cultivar = {}
        for cultivar in ["Hydrolique", "Rabello"]:
            areas = [r["leaf_area_sq_cm"] for r in pot_rows[-len(targets) :] if r["lettuce_cultivar"] == cultivar]
            by_cultivar[cultivar] = float(np.mean(areas)) if areas else 0.0
        image_rows.append(
            {
                "date": date_str,
                "replicate": replicate,
                "replicate_day": replicate_day,
                "inside_replicate_period": inside_period,
                "experiment": experiment,
                "treatment_order": treatment_order,
                "camera_id": camera_id,
                "camera_pair": camera_pair,
                "selected_image_path": str(path),
                "scale_px_per_inch": round(scale_ppi, 4),
                "reviewed_green_pots": len(targets),
                "assigned_green_leaf_pixels": int(assigned.sum()),
                "mean_leaf_area_hydrolique_sq_cm": round(by_cultivar.get("Hydrolique", 0.0), 5),
                "mean_leaf_area_rabello_sq_cm": round(by_cultivar.get("Rabello", 0.0), 5),
            }
        )

        if args.save_masks:
            mask_path = mask_dir / camera_id / f"{date_str}.png"
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(mask_path), assigned.astype(np.uint8) * 255)
        if args.save_overlays:
            title = f"{camera_id} {date_str} | reviewed green baskets | H={by_cultivar['Hydrolique']:.1f} cm2 R={by_cultivar['Rabello']:.1f} cm2"
            overlay = draw_overlay(bgr, targets, assigned, counts, scale_ppi, title)
            overlay_path = overlay_dir / camera_id / f"{date_str}.jpg"
            overlay_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(overlay_path), overlay, [cv2.IMWRITE_JPEG_QUALITY, 92])

        if idx % 50 == 0 or idx == len(image_paths):
            print(f"[{idx:4d}/{len(image_paths)}] {camera_id}/{date_str} processed")

    pot_df = pd.DataFrame(pot_rows)
    image_df = pd.DataFrame(image_rows)
    if pot_df.empty:
        raise SystemExit("No pot rows were generated.")

    camera_summary = (
        pot_df.groupby(
            [
                "date",
                "replicate",
                "replicate_day",
                "inside_replicate_period",
                "experiment",
                "treatment_order",
                "camera_id",
                "camera_pair",
                "lettuce_cultivar",
            ],
            dropna=False,
            as_index=False,
        )
        .agg(
            number_of_pots=("pot_id", "nunique"),
            total_leaf_area_pixels=("leaf_area_pixels", "sum"),
            mean_leaf_area_sq_in=("leaf_area_sq_in", "mean"),
            std_leaf_area_sq_in=("leaf_area_sq_in", "std"),
            mean_leaf_area_sq_cm=("leaf_area_sq_cm", "mean"),
            std_leaf_area_sq_cm=("leaf_area_sq_cm", "std"),
        )
        .sort_values(["date", "camera_id", "lettuce_cultivar"])
    )
    experiment_summary = (
        pot_df[pot_df["inside_replicate_period"]]
        .groupby(
            [
                "date",
                "replicate",
                "replicate_day",
                "experiment",
                "treatment_order",
                "camera_pair",
                "lettuce_cultivar",
            ],
            as_index=False,
        )
        .agg(
            number_of_pots=("pot_id", "nunique"),
            number_of_camera_images=("camera_id", "nunique"),
            total_leaf_area_pixels=("leaf_area_pixels", "sum"),
            mean_leaf_area_sq_in=("leaf_area_sq_in", "mean"),
            std_leaf_area_sq_in=("leaf_area_sq_in", "std"),
            median_leaf_area_sq_in=("leaf_area_sq_in", "median"),
            mean_leaf_area_sq_cm=("leaf_area_sq_cm", "mean"),
            std_leaf_area_sq_cm=("leaf_area_sq_cm", "std"),
            median_leaf_area_sq_cm=("leaf_area_sq_cm", "median"),
        )
        .sort_values(["replicate", "replicate_day", "treatment_order", "lettuce_cultivar"])
    )
    experiment_summary["inside_replicate_period"] = True

    qc_rows = [
        {"metric": "selected_images_processed", "value": int(image_df.shape[0])},
        {"metric": "pot_rows_generated", "value": int(pot_df.shape[0])},
        {"metric": "expected_pots_per_image", "value": 12},
        {"metric": "cultivars_included", "value": "Hydrolique,Rabello"},
        {"metric": "cultivar_excluded", "value": "Sungari/brown lettuce"},
        {"metric": "images_outside_valid_replicate_dates", "value": int((~image_df["inside_replicate_period"]).sum())},
        {"metric": "missing_layouts", "value": ";".join(missing_layouts) if missing_layouts else ""},
    ]

    pot_df.to_csv(out_dir / "reviewed_green_leaf_area_by_pot.csv", index=False)
    image_df.to_csv(out_dir / "reviewed_green_image_summary.csv", index=False)
    camera_summary.to_csv(out_dir / "reviewed_green_mean_leaf_area_by_camera_day.csv", index=False)
    experiment_summary.to_csv(out_dir / "reviewed_green_daily_summary_by_experiment.csv", index=False)
    pd.DataFrame(qc_rows).to_csv(out_dir / "reviewed_green_detection_qc_report.csv", index=False)

    layout_full = []
    for period, cameras in GREEN_BASKETS.items():
        for camera_id, baskets in cameras.items():
            scale = float(scales.get(camera_id, 18.0))
            # Use a nominal full-frame shape; boxes are already clamped during measurement.
            for basket in baskets:
                x0, y0, x1, y1 = tuple(basket["box"])
                bw = x1 - x0
                bh = y1 - y0
                slot = 1
                for fy in (0.18, 0.50, 0.82):
                    for fx in (0.28, 0.72):
                        layout_full.append(
                            {
                                "period_label": period,
                                "camera_id": camera_id,
                                "basket_index": int(basket["basket_index"]),
                                "lettuce_cultivar": str(basket["cultivar"]),
                                "box_x0": x0,
                                "box_y0": y0,
                                "box_x1": x1,
                                "box_y1": y1,
                                "pot_slot": slot,
                                "pot_center_x_px": round(x0 + fx * bw, 2),
                                "pot_center_y_px": round(y0 + fy * bh, 2),
                                "pot_radius_px": round(max(12.0, min(0.5 * scale * POT_DIAMETER_INCHES, 42.0)), 2),
                            }
                        )
                        slot += 1
    pd.DataFrame(layout_full).to_csv(out_dir / "reviewed_green_detection_layout.csv", index=False)

    cleaned_pot_df, cleaned_camera_summary, cleaned_experiment_summary = write_cleaned_outputs(pot_df, out_dir)

    if args.save_overlays:
        overlay_paths = []
        for d in ["2026-03-12", "2026-04-10", "2026-04-14"]:
            paths = sorted((overlay_dir / f"camera_{i:02d}" / f"{d}.jpg") for i in range(1, 13))
            paths = [p for p in paths if p.exists()]
            if paths:
                contact = out_dir / f"qa_contact_sheet_{d}.jpg"
                make_contact_sheet(paths, contact)
                overlay_paths.append(contact)
        if overlay_paths:
            print("QA contact sheets:")
            for p in overlay_paths:
                print(f"  {p}")

    plot_growth(camera_summary, experiment_summary, out_dir)
    print("\nWrote reviewed detection outputs:")
    for name in [
        "reviewed_green_leaf_area_by_pot.csv",
        "reviewed_green_leaf_area_by_pot_cleaned.csv",
        "reviewed_green_image_summary.csv",
        "reviewed_green_mean_leaf_area_by_camera_day.csv",
        "reviewed_green_mean_leaf_area_by_camera_day_cleaned.csv",
        "reviewed_green_daily_summary_by_experiment.csv",
        "reviewed_green_daily_summary_by_experiment_cleaned.csv",
        "reviewed_green_detection_layout.csv",
        "reviewed_green_detection_qc_report.csv",
        "reviewed_green_cleaning_report.csv",
        "reviewed_growth_by_camera_cultivar.png",
        "reviewed_growth_by_experiment_cultivar.png",
        "reviewed_cleaned_growth_by_camera_cultivar.png",
        "reviewed_cleaned_growth_by_experiment_cultivar.png",
    ]:
        p = out_dir / name
        if p.exists():
            print(f"  {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
