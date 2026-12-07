#!/usr/bin/env python3
"""Generate manuscript figures that illustrate the image-processing pipeline.

The figure is intentionally separate from the leaf-area CSV workflow because it
is a publication visual: it shows representative frames, basket targets,
pot-scale references, and visually checked plant masks. The display mask uses
the same green-only detector used for the final growth curves, then constrains
the display mask to the three black basket/tray targets and their six-pot
support regions so background walls, benches, trays, and greenhouse structure
are not presented as plant tissue.

Run from the repository root:

    python3 generate_image_processing_figure.py

Outputs are written under:

    analysis_outputs/experiment1_growth_ppfd_cost/
      manuscript_smart_agricultural_technology/figures/
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import cv2

_mpl_config_dir = Path("tmp/matplotlib")
_mpl_config_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_config_dir))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

import estimate_leaf_area as leaf


DEFAULT_EXAMPLES = [
    ("Camera 04, 2026-04-10", Path("selected_images/camera_04/2026-04-10.jpg")),
    ("Camera 08, 2026-04-10", Path("selected_images/camera_08/2026-04-10.jpg")),
    ("Camera 11, 2026-04-10", Path("selected_images/camera_11/2026-04-10.jpg")),
]

# Visually checked pot-rim circles for the publication examples. These are used
# only to make the manuscript figure clear and truthful. The analysis pipeline
# still supports fully automatic Hough-circle fallback when no manual map exists.
FIGURE_POT_CIRCLES: dict[str, list[tuple[float, float, float]]] = {
    "selected_images/camera_04/2026-04-10.jpg": [
        (108, 184, 34),
        (190, 184, 34),
        (288, 184, 34),
        (372, 184, 34),
        (464, 184, 34),
        (552, 184, 34),
        (108, 292, 34),
        (190, 292, 34),
        (288, 292, 34),
        (372, 292, 34),
        (464, 292, 34),
        (552, 292, 34),
        (108, 400, 34),
        (190, 400, 34),
        (288, 400, 34),
        (372, 400, 34),
        (464, 400, 34),
        (552, 400, 34),
    ],
    "selected_images/camera_08/2026-04-10.jpg": [
        (105, 174, 34),
        (188, 174, 34),
        (312, 174, 34),
        (396, 174, 34),
        (512, 174, 34),
        (594, 174, 34),
        (105, 282, 34),
        (188, 282, 34),
        (312, 282, 34),
        (396, 282, 34),
        (512, 282, 34),
        (594, 282, 34),
        (105, 390, 34),
        (188, 390, 34),
        (312, 390, 34),
        (396, 390, 34),
        (512, 390, 34),
        (594, 390, 34),
    ],
    "selected_images/camera_11/2026-04-10.jpg": [
        (125, 100, 33),
        (208, 100, 33),
        (310, 100, 33),
        (394, 100, 33),
        (486, 100, 33),
        (568, 100, 33),
        (125, 212, 33),
        (208, 212, 33),
        (310, 212, 33),
        (394, 212, 33),
        (486, 212, 33),
        (568, 212, 33),
        (125, 326, 33),
        (208, 326, 33),
        (310, 326, 33),
        (394, 326, 33),
        (486, 326, 33),
        (568, 326, 33),
    ],
}

# Visually checked black-basket boxes for the manuscript examples. These are
# used only for the publication figure so the orange boxes mark the physical
# basket targets accurately even when mature leaves hide some pot rims.
FIGURE_BASKET_RECTS: dict[str, list[tuple[int, int, int, int]]] = {
    "selected_images/camera_04/2026-04-10.jpg": [
        (68, 132, 246, 460),
        (253, 132, 420, 460),
        (426, 132, 638, 460),
    ],
    "selected_images/camera_08/2026-04-10.jpg": [
        (62, 126, 250, 452),
        (264, 126, 450, 452),
        (466, 126, 638, 452),
    ],
    "selected_images/camera_11/2026-04-10.jpg": [
        (92, 42, 260, 395),
        (270, 42, 443, 395),
        (449, 42, 621, 395),
    ],
}

# Zero-based basket indices that contain the green cultivars used for the
# quantitative image-growth curves in each publication example. The third
# basket is still drawn when present, but the green overlay is restricted to the
# Hydrolique/Rabello basket targets so darker Sungari/red-brown lettuce does not
# create false green detections.
FIGURE_GREEN_BASKETS: dict[str, list[int]] = {
    "selected_images/camera_04/2026-04-10.jpg": [1, 2],
    "selected_images/camera_08/2026-04-10.jpg": [0, 1],
    "selected_images/camera_11/2026-04-10.jpg": [0, 1],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate image-processing manuscript figure options.")
    parser.add_argument("--config-file", type=Path, default=Path("config_example.yaml"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "analysis_outputs/experiment1_growth_ppfd_cost/"
            "manuscript_smart_agricultural_technology/figures"
        ),
    )
    parser.add_argument(
        "--support-multiplier",
        type=float,
        default=1.85,
        help=(
            "Multiplier applied to pot radius for local support. The final display mask is also "
            "constrained by the three basket rectangles so mature leaves beyond the pot rim are retained."
        ),
    )
    return parser.parse_args()


def read_image(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read an image as BGR and RGB."""

    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return bgr, rgb


def filter_connected_components(mask: np.ndarray, min_area: float = 70.0) -> np.ndarray:
    """Remove tiny isolated regions from a binary mask."""

    contours, _hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filtered = np.zeros_like(mask)
    for contour in contours:
        if cv2.contourArea(contour) >= min_area:
            cv2.drawContours(filtered, [contour], -1, 255, thickness=-1)
    return filtered


def display_green_mask(image_bgr: np.ndarray, support: np.ndarray | None = None) -> np.ndarray:
    """Build a green-only display mask without filling large tray gaps.

    This mask is used for the manuscript figure. It intentionally differs from
    a broad connected-component display: bright sunlit leaves are included when
    they still have leaf-like green/yellow color evidence, but dark tray pixels
    and low-evidence spaces between separate plants are not filled in as plant
    tissue.
    """

    blue, green, red = [image_bgr[:, :, idx].astype(np.float32) for idx in range(3)]
    total = blue + green + red + 1e-6
    excess_green = (2.0 * green - red - blue) / total

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1] * 100.0 / 255.0
    value = hsv[:, :, 2] * 100.0 / 255.0
    lightness = lab[:, :, 0] * 100.0 / 255.0
    lab_a = lab[:, :, 1] - 128.0
    lab_b = lab[:, :, 2] - 128.0
    chroma = np.sqrt(lab_a * lab_a + lab_b * lab_b)

    blue_structure = (
        ((hue > 82) & (hue < 112) & (blue > 1.05 * green) & (blue > 1.15 * red))
        | (lab_b < -10)
    )
    bright_neutral = (lightness > 62) & (chroma < 10) & (saturation < 16)
    red_brown = (lab_a > 5) & (excess_green < 0.08)

    normal_leaf = (
        (hue >= 25)
        & (hue <= 96)
        & (saturation > 20)
        & (value > 22)
        & (lab_a < 2)
        & (lab_b > -2)
        & (excess_green > 0.055)
        & (green > 0.78 * red)
        & (green > 0.72 * blue)
    )
    sunlit_leaf = (
        (hue >= 20)
        & (hue <= 105)
        & (saturation > 9)
        & (value > 48)
        & (lab_a < 7)
        & (lab_b > -12)
        & (excess_green > -0.005)
        & (green > 0.70 * red)
        & (green > 0.58 * blue)
        & ~bright_neutral
    )
    pale_highlight = (
        (hue >= 18)
        & (hue <= 105)
        & (saturation > 6)
        & (value > 68)
        & (lab_a < 6)
        & (lab_b > -14)
        & (green > 0.64 * red)
        & (green > 0.54 * blue)
        & ~bright_neutral
    )

    seed = (normal_leaf | sunlit_leaf) & ~blue_structure & ~red_brown
    candidate = (normal_leaf | sunlit_leaf | pale_highlight) & ~blue_structure & ~red_brown
    if support is not None:
        support_bool = support.astype(bool)
        seed &= support_bool
        candidate &= support_bool

    # Allow pale sunlit leaf highlights to join nearby strong leaf pixels, but
    # do not run a large close/fill operation that would paint tray gaps.
    current = seed.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    candidate_u8 = candidate.astype(np.uint8)
    for _ in range(4):
        grown = cv2.dilate(current, kernel) & candidate_u8
        if np.array_equal(grown, current):
            break
        current = grown

    mask = (current * 255).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    return filter_connected_components(mask, min_area=90.0)


def foliage_mask(image_bgr: np.ndarray, config: dict) -> np.ndarray:
    """Build a refined green-only lettuce mask for an image crop.

    The brown/red cultivar was excluded from the final image-derived leaf-area
    analysis, so the publication workflow figure should show the same green
    mask used in those curves rather than the older combined-color mask.
    ``config`` is accepted for backward compatibility with older command lines.
    """

    _ = config
    return display_green_mask(image_bgr)


def manual_circles_for_path(path: Path) -> list[tuple[float, float, float]]:
    """Return visually checked pot circles for a figure example, if present."""

    key = path.as_posix()
    return list(FIGURE_POT_CIRCLES.get(key, []))


def manual_baskets_for_path(path: Path) -> list[tuple[int, int, int, int]]:
    """Return visually checked basket rectangles for a figure example."""

    key = path.as_posix()
    return list(FIGURE_BASKET_RECTS.get(key, []))


def green_basket_indices_for_path(path: Path, n_baskets: int) -> list[int]:
    """Return which basket rectangles should contribute to the green overlay."""

    indices = FIGURE_GREEN_BASKETS.get(path.as_posix())
    if indices is None:
        return list(range(n_baskets))
    return [idx for idx in indices if 0 <= idx < n_baskets]


def basket_rectangles_for_circles(
    circles: list[tuple[float, float, float]],
    image_shape: tuple[int, int, int] | tuple[int, int],
    expected_baskets: int = 3,
    pots_per_basket: int = 6,
) -> list[tuple[int, int, int, int]]:
    """Return tight orange-box targets for the three black basket groups.

    The physical layout is known: each camera sees three black baskets, each
    holding six 4-inch pots. Grouping the pot centers by their dominant layout
    axis mirrors the production measurement code and makes the figure explicitly
    show the target before the green plant mask is considered.
    """

    if len(circles) < expected_baskets * 2:
        return []
    height, width = image_shape[:2]
    pts = np.asarray([(cx, cy) for cx, cy, _radius in circles], dtype=float)
    radii = np.asarray([radius for _cx, _cy, radius in circles], dtype=float)
    axis = 0 if np.ptp(pts[:, 0]) >= np.ptp(pts[:, 1]) else 1
    order = np.argsort(pts[:, axis])
    rectangles = []
    if len(circles) >= expected_baskets * pots_per_basket:
        groups = [
            order[i * pots_per_basket:(i + 1) * pots_per_basket]
            for i in range(expected_baskets)
        ]
    else:
        groups = np.array_split(order, expected_baskets)
    for group in groups:
        if len(group) == 0:
            continue
        sub = pts[group]
        margin = max(14.0, 1.15 * float(np.median(radii[group])))
        x0 = max(0, int(np.floor(sub[:, 0].min() - margin)))
        y0 = max(0, int(np.floor(sub[:, 1].min() - margin)))
        x1 = min(width - 1, int(np.ceil(sub[:, 0].max() + margin)))
        y1 = min(height - 1, int(np.ceil(sub[:, 1].max() + margin)))
        rectangles.append((x0, y0, x1, y1))
    return rectangles


def pot_support_mask(
    image_bgr: np.ndarray,
    config: dict,
    support_multiplier: float,
    image_path: Path,
) -> tuple[np.ndarray, list[tuple[float, float, float]]]:
    """Detect pot circles and return an expanded support mask plus pot circles.

    The support mask is used only for the publication overlay. It prevents the
    full-frame foliage mask from highlighting neighboring bench plants or
    greenhouse background regions. The scale circle itself remains the detected
    pot rim, which corresponds to the 4-inch physical reference.
    """

    height, width = image_bgr.shape[:2]
    support = np.zeros((height, width), dtype=np.uint8)
    circles = manual_circles_for_path(image_path)

    if not circles:
        pots = leaf.auto_detect_circular_pot_configs(image_bgr, config)
        for pot in pots:
            x, y, roi_width, roi_height = pot["roi"]
            diameter = float(pot["pot_diameter_pixels"])
            cx = float(x) + float(roi_width) / 2.0
            cy = float(y) + float(roi_height) / 2.0
            radius = max(8.0, diameter / 2.0)
            circles.append((cx, cy, radius))

    for cx, cy, radius in circles:
        support_radius = int(round(radius * support_multiplier))
        cv2.circle(support, (int(round(cx)), int(round(cy))), support_radius, 255, thickness=-1)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    support = cv2.morphologyEx(support, cv2.MORPH_CLOSE, kernel, iterations=2)
    return support, circles


def constrained_foliage_mask(
    image_bgr: np.ndarray,
    config: dict,
    support_multiplier: float,
    image_path: Path,
) -> tuple[np.ndarray, list[tuple[float, float, float]], list[tuple[int, int, int, int]]]:
    """Return a basket-constrained green foliage mask.

    Mature lettuce leaves often extend beyond the circular pot rim. Earlier
    versions of this publication figure clipped those leaves because the final
    support mask was only an expanded set of circles. For the manuscript visual,
    the physical target is the three black six-pot baskets, so the display mask
    first detects green plant pixels and then keeps the portion inside the
    basket rectangles plus a local pot-support fallback. The pot circles remain
    the 4-inch scale references; they are not used as hard leaf boundaries.
    """

    _support_from_circles, circles = pot_support_mask(image_bgr, config, support_multiplier, image_path)
    height, width = image_bgr.shape[:2]
    baskets = manual_baskets_for_path(image_path) or basket_rectangles_for_circles(circles, image_bgr.shape)

    active_baskets = [baskets[idx] for idx in green_basket_indices_for_path(image_path, len(baskets))]
    green_support = np.zeros((height, width), dtype=np.uint8)
    for x0, y0, x1, y1 in active_baskets:
        pad = 4
        cv2.rectangle(
            green_support,
            (max(0, x0 - pad), max(0, y0 - pad)),
            (min(width - 1, x1 + pad), min(height - 1, y1 + pad)),
            255,
            thickness=-1,
        )

    if np.count_nonzero(green_support) == 0:
        return foliage_mask(image_bgr, config), circles, baskets

    full_mask = display_green_mask(image_bgr, support=green_support)
    return full_mask, circles, baskets


def overlay_mask(image_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Blend a foliage mask over an RGB image."""

    base = image_rgb.astype(np.float32)
    color = np.zeros_like(base)
    color[:, :, 0] = 30
    color[:, :, 1] = 255
    alpha = (mask > 0).astype(np.float32)[:, :, None] * 0.48
    return np.clip(base * (1.0 - alpha) + color * alpha, 0, 255).astype(np.uint8)


def draw_basket_rectangles(
    image_rgb: np.ndarray,
    circles: list[tuple[float, float, float]],
    baskets: list[tuple[int, int, int, int]] | None = None,
    thickness: int = 3,
) -> np.ndarray:
    """Draw the learned three black-basket targets in orange."""

    output = image_rgb.copy()
    rectangles = baskets or basket_rectangles_for_circles(circles, image_rgb.shape)
    for x0, y0, x1, y1 in rectangles:
        cv2.rectangle(output, (x0, y0), (x1, y1), (255, 150, 0), thickness)
    return output


def draw_pot_reference(
    image_rgb: np.ndarray,
    circles: list[tuple[float, float, float]],
    baskets: list[tuple[int, int, int, int]] | None = None,
) -> np.ndarray:
    """Draw pot circles and emphasize one 4-inch scale reference."""

    output = draw_basket_rectangles(image_rgb, circles, baskets=baskets, thickness=3)
    for cx, cy, radius in circles:
        cv2.circle(output, (int(round(cx)), int(round(cy))), int(round(radius)), (245, 200, 0), 2)

    if not circles:
        return output

    # Choose a central, visible circle as the annotated 4-inch scale reference.
    height, width = output.shape[:2]
    target = min(circles, key=lambda item: abs(item[0] - width / 2.0) + abs(item[1] - height / 2.0))
    cx, cy, radius = target
    cv2.circle(output, (int(round(cx)), int(round(cy))), int(round(radius)), (0, 220, 255), 3)
    cv2.line(
        output,
        (int(round(cx - radius)), int(round(cy))),
        (int(round(cx + radius)), int(round(cy))),
        (0, 220, 255),
        3,
    )
    return output


def draw_panel_label(ax: plt.Axes, text: str) -> None:
    """Add a readable panel label over an image axis."""

    ax.text(
        0.015,
        0.965,
        text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        weight="bold",
        color="white",
        bbox={"facecolor": "black", "alpha": 0.68, "edgecolor": "none", "pad": 3},
    )


def add_scale_note(ax: plt.Axes, circles: list[tuple[float, float, float]]) -> None:
    """Add a pixels-per-4-inch note for the selected reference circle."""

    if not circles:
        ax.text(
            0.02,
            0.05,
            "pot reference not detected",
            transform=ax.transAxes,
            fontsize=8,
            color="white",
            bbox={"facecolor": "black", "alpha": 0.62, "edgecolor": "none", "pad": 2},
        )
        return
    diameter = 2.0 * circles[len(circles) // 2][2]
    ax.text(
        0.02,
        0.05,
        f"{diameter:.0f} px / 4 in",
        transform=ax.transAxes,
        fontsize=8,
        color="white",
        bbox={"facecolor": "black", "alpha": 0.62, "edgecolor": "none", "pad": 2},
    )


def load_examples(config: dict, support_multiplier: float) -> list[dict]:
    """Load and process all figure examples."""

    examples = []
    for title, path in DEFAULT_EXAMPLES:
        bgr, rgb = read_image(path)
        mask, circles, baskets = constrained_foliage_mask(bgr, config, support_multiplier, path)
        examples.append(
            {
                "title": title,
                "path": path,
                "bgr": bgr,
                "rgb": rgb,
                "mask": mask,
                "circles": circles,
                "baskets": baskets,
                "scale": (2.0 * circles[len(circles) // 2][2] / 4.0) if circles else float("nan"),
            }
        )
    return examples


def save_option_b(examples: list[dict], output_path: Path) -> None:
    """Save the three-camera manuscript option."""

    fig, axes = plt.subplots(3, 3, figsize=(14.0, 9.2), dpi=220)
    fig.patch.set_facecolor("white")
    for col, title in enumerate(["Selected image", "Basket + 4 in pot reference", "Green mask inside baskets"]):
        axes[0, col].set_title(title, fontsize=11, weight="bold", pad=8)

    for row, item in enumerate(examples):
        axes[row, 0].imshow(item["rgb"])
        axes[row, 0].set_axis_off()
        draw_panel_label(axes[row, 0], item["title"])

        axes[row, 1].imshow(draw_pot_reference(item["rgb"], item["circles"], item["baskets"]))
        axes[row, 1].set_axis_off()
        add_scale_note(axes[row, 1], item["circles"])

        axes[row, 2].imshow(
            draw_basket_rectangles(
                overlay_mask(item["rgb"], item["mask"]),
                item["circles"],
                baskets=item["baskets"],
            )
        )
        axes[row, 2].set_axis_off()
        axes[row, 2].text(
            0.02,
            0.05,
            "green mask inside basket/pot support",
            transform=axes[row, 2].transAxes,
            fontsize=8,
            color="white",
            bbox={"facecolor": "black", "alpha": 0.62, "edgecolor": "none", "pad": 2},
        )

    fig.suptitle(
        "Camera-image processing examples: black-basket targets and green plant detection",
        fontsize=15,
        weight="bold",
        y=0.992,
    )
    fig.text(
        0.5,
        0.012,
        "Orange boxes show the three black basket targets; yellow circles show pot-rim references; "
        "the cyan circle/line marks a 4-inch pot diameter. Green overlays show retained green lettuce pixels.",
        ha="center",
        fontsize=9,
    )
    plt.tight_layout(rect=[0, 0.035, 1, 0.965])
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def save_option_c(examples: list[dict], output_path: Path) -> None:
    """Save a compact one-row option."""

    item = examples[0]
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.8), dpi=240)
    fig.patch.set_facecolor("white")

    axes[0].imshow(item["rgb"])
    axes[0].set_axis_off()
    draw_panel_label(axes[0], "A. Selected frame")

    axes[1].imshow(draw_pot_reference(item["rgb"], item["circles"], item["baskets"]))
    axes[1].set_axis_off()
    draw_panel_label(axes[1], "B. 4 in pot scale")
    add_scale_note(axes[1], item["circles"])

    axes[2].imshow(
        draw_basket_rectangles(
            overlay_mask(item["rgb"], item["mask"]),
            item["circles"],
            baskets=item["baskets"],
        )
    )
    axes[2].set_axis_off()
    draw_panel_label(axes[2], "C. Refined plant mask")

    fig.suptitle("Compact image-processing workflow", fontsize=13, weight="bold", y=1.0)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def save_option_a(examples: list[dict], output_path: Path, config: dict) -> None:
    """Save a detailed single-camera workflow option."""

    item = examples[0]
    bgr = item["bgr"]
    rgb = item["rgb"]
    mask = item["mask"]
    circles = item["circles"]
    baskets = item["baskets"]

    if circles:
        cx, cy, radius = min(
            circles,
            key=lambda value: abs(value[0] - rgb.shape[1] / 2.0) + abs(value[1] - rgb.shape[0] / 2.0),
        )
        crop_radius = int(round(radius * 1.45))
        x0 = max(0, int(round(cx - crop_radius)))
        y0 = max(0, int(round(cy - crop_radius)))
        x1 = min(rgb.shape[1], int(round(cx + crop_radius)))
        y1 = min(rgb.shape[0], int(round(cy + crop_radius)))
    else:
        x0, y0, x1, y1 = 0, 0, rgb.shape[1], rgb.shape[0]

    crop_rgb = rgb[y0:y1, x0:x1]
    crop_bgr = bgr[y0:y1, x0:x1]
    crop_mask = foliage_mask(crop_bgr, config)
    contours, _hierarchy = cv2.findContours(crop_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour_rgb = overlay_mask(crop_rgb, crop_mask)
    contour_bgr = cv2.cvtColor(contour_rgb, cv2.COLOR_RGB2BGR)
    cv2.drawContours(contour_bgr, contours, -1, (0, 255, 255), 2)
    contour_rgb = cv2.cvtColor(contour_bgr, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.1), dpi=220)
    fig.patch.set_facecolor("white")
    axes = axes.ravel()
    panels = [
        (rgb, "A. Selected daily image"),
        (draw_pot_reference(rgb, circles, baskets), "B. 4 in pot reference"),
        (draw_basket_rectangles(overlay_mask(rgb, mask), circles, baskets=baskets), "C. Green mask in baskets"),
        (crop_rgb, "D. Focus pot/canopy crop"),
        (crop_mask, "E. Binary foliage mask"),
        (contour_rgb, "F. Contours used for area"),
    ]
    for ax, (image, label) in zip(axes, panels):
        if image.ndim == 2:
            ax.imshow(image, cmap="gray")
        else:
            ax.imshow(image)
        ax.set_axis_off()
        draw_panel_label(ax, label)

    fig.suptitle("Image-processing workflow for lettuce leaf-area estimation", fontsize=15, weight="bold", y=0.985)
    fig.text(
        0.5,
        0.018,
        "The three black basket targets are found first; the 4-inch pot diameter provides the pixel-to-inch "
        "scale; the green plant mask is constrained to basket/pot support before contours are counted.",
        ha="center",
        fontsize=9,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.955])
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    config = leaf.load_config(args.config_file)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    examples = load_examples(config, args.support_multiplier)

    option_a = args.output_dir / "figure3_image_processing_workflow_option_a.png"
    option_b = args.output_dir / "figure3_image_processing_workflow_option_b.png"
    option_c = args.output_dir / "figure3_image_processing_workflow_option_c.png"
    stable = args.output_dir / "figure3_image_processing_workflow.png"

    save_option_a(examples, option_a, config)
    save_option_b(examples, option_b)
    save_option_c(examples, option_c)
    shutil.copyfile(option_b, stable)

    for path in [stable, option_a, option_b, option_c]:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
