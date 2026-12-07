#!/usr/bin/env python3
"""Measure physical leaf area from the camera images using a 4-inch pot scale.

Pipeline
--------
1.  Plant mask: the improved detector in ``detect_plants.py``.  By default the
    script measures the combined green + red/bronze lettuce mask, but
    ``--plant-class green`` measures only green foliage for analyses that
    exclude the brown/red cultivar.
2.  Target geometry: the real targets are the pots inside the three black
    basket/tray groups under each camera.  The script first learns a stable
    per-camera basket layout from repeated 4-inch pot detections, expecting
    three baskets with about six pots each.  Per-frame detections are used only
    as fallback when a stable camera layout cannot be learned.
3.  Scale: the round nursery pots are 4-inch (10.16 cm) diameter.  Pots are
    detected with a Hough transform (false circles over the bright fence are
    rejected by requiring a dark/vegetated interior).  The per-camera *median*
    target-pot diameter sets a stable pixels-per-inch scale:

        scale_px_per_inch = pot_diameter_px / 4.0
        leaf_area_in2     = leaf_pixels / scale_px_per_inch**2
        leaf_area_cm2     = leaf_area_in2 * 6.4516

4.  Per-plant split: each leaf pixel inside the target basket region is
    assigned to the nearest target pot centre (Voronoi), giving a leaf area per
    plant.  The mean over occupied pots is the **mean leaf area per plant** for
    that image.

Outputs (under ``leaf_area_output/`` by default)
------------------------------------------------
* ``leaf_area_by_pot.csv``         one row per detected pot per image
* ``mean_leaf_area_by_camera_day.csv`` per image: totals + mean per plant
* ``scale_by_camera.csv``          the calibrated scale used per camera
* ``overlays/camera_XX/DATE.jpg``  pots, per-plant areas, and the leaf mask

Run ``python measure_leaf_area.py --help`` for options.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

import detect_plants as dpl

POT_DIAMETER_INCHES = 4.0
IN2_TO_CM2 = 6.4516


# --------------------------------------------------------------------------- #
# Pot detection
# --------------------------------------------------------------------------- #
def detect_pots(bgr: np.ndarray, rmin=26, rmax=58, mindist=64, param2=36):
    """Detect 4-inch pot rims as circles and reject the many false circles
    produced over the fence, the canopy, and as overlapping duplicates.

    Pipeline: Hough -> interior validation (reject bright low-chroma fence;
    require dark soil and/or chromatic foliage) -> radius consistency ->
    greedy overlap dedup (one pot footprint) -> row/column grid snapping
    (one pot per lattice slot). Returns a list of (x, y, radius_px).
    """
    gray = cv2.medianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 5)
    circ = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, 1.2, mindist,
                            param1=100, param2=param2, minRadius=rmin, maxRadius=rmax)
    if circ is None:
        return []
    circ = np.around(circ[0]).astype(int)
    f = bgr.astype(np.float32)
    B_, G_, R_ = f[..., 0], f[..., 1], f[..., 2]
    s = B_ + G_ + R_ + 1e-6
    ExG = (2 * G_ - R_ - B_) / s
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0] * 100.0 / 255.0
    A = lab[..., 1] - 128.0
    B = lab[..., 2] - 128.0
    C = np.sqrt(A * A + B * B)
    h, w = L.shape
    cand = []
    for x, y, r in circ:
        if not (0 <= x < w and 0 <= y < h):
            continue
        m = np.zeros((h, w), np.uint8)
        cv2.circle(m, (x, y), max(3, int(r * 0.75)), 1, -1)
        mb = m > 0
        if mb.sum() < 25:
            continue
        li, ci, eg, ai = L[mb], C[mb], ExG[mb], A[mb]
        bright_frac = float(((li > 62) & (ci < 16)).mean())   # fence / perlite / sky
        dark_frac = float((li < 55).mean())                   # soil / tray
        veg_frac = float(((eg > 0.06) | ((ai > 8) & (ci > 14))).mean())  # green/red plant
        if bright_frac > 0.5:
            continue
        if dark_frac < 0.22 and veg_frac < 0.15:
            continue
        cand.append([int(x), int(y), int(r), dark_frac + veg_frac - bright_frac])
    if not cand:
        return []
    cand.sort(key=lambda c: -c[3])
    med = float(np.median([c[2] for c in cand]))
    cand = [c for c in cand if 0.6 * med <= c[2] <= 1.5 * med]
    if not cand:
        return []
    # greedy overlap dedup: keep highest-score, drop others within ~1 diameter
    excl = (2.0 * med) ** 2
    kept = []
    for c in cand:
        if all((c[0] - k[0]) ** 2 + (c[1] - k[1]) ** 2 > excl for k in kept):
            kept.append(c)
    # row/column grid snapping: cluster rows by y, keep one pot per x slot
    kept.sort(key=lambda c: c[1])
    rows, cur = [], [kept[0]]
    for c in kept[1:]:
        if c[1] - cur[-1][1] <= 0.6 * med:
            cur.append(c)
        else:
            rows.append(cur); cur = [c]
    rows.append(cur)
    final = []
    for row in rows:
        row.sort(key=lambda c: c[0])
        last = None
        for c in row:
            if last is None or (c[0] - last) > 0.8 * med:
                final.append(c); last = c[0]
    return [(c[0], c[1], c[2]) for c in final]


def keep_components_in_region(plant_bool, region, min_overlap_frac=0.10):
    """Keep whole plant connected components that overlap the growing region;
    drop components lying outside it (background flowers / ivy). Component-level
    (not pixel-level) so an edge lettuce plant whose pot was missed is kept
    whole rather than clipped."""
    if region is None:
        return plant_bool
    pm = plant_bool.astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(pm, 8)
    out = np.zeros_like(pm)
    reg = region > 0
    for i in range(1, n):
        comp = lab == i
        area = stats[i, cv2.CC_STAT_AREA]
        if area == 0:
            continue
        if (comp & reg).sum() / area >= min_overlap_frac:
            out[comp] = 1
    return out > 0


def pot_support_region(shape, pots, radius_factor=1.35):
    """Union of disks around detected pot centres.

    This is stricter than the convex-hull growing area. The hull is useful for
    removing distant background, but it can still include flowers, fence, or
    starter trays when a frame is shifted. A plant component must overlap these
    pot-support disks to be used for physical leaf-area measurement.
    """
    if not pots:
        return None
    h, w = shape
    support = np.zeros((h, w), np.uint8)
    for x, y, r in pots:
        cv2.circle(support, (int(x), int(y)), int(max(4, r * radius_factor)), 1, -1)
    return support


def keep_components_with_pot_support(plant_bool, pots, support_radius_factor=1.35,
                                     min_overlap_frac=0.08):
    """Keep leaf components with enough overlap with pot-support disks.

    Mature lettuce can extend past the pot rim, so the overlap requirement is
    intentionally low. It is still enough to reject most background foliage or
    green tray/fence artifacts that only slipped into the loose growing hull.
    """
    if not pots:
        return np.zeros_like(plant_bool, dtype=bool)
    support = pot_support_region(plant_bool.shape, pots, support_radius_factor)
    pm = plant_bool.astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(pm, 8)
    out = np.zeros_like(pm)
    sup = support > 0
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area == 0:
            continue
        comp = lab == i
        if (comp & sup).sum() / area >= min_overlap_frac:
            out[comp] = 1
    return out > 0


def growing_region(shape, pots, margin_factor=1.6):
    """Mask of the experiment growing area = convex hull of detected pot
    centres, dilated by ~margin_factor pot radii. Lettuce in pots falls inside;
    background flowers / ivy / fence outside the trays are excluded.

    Returns None if too few pots to define a region (caller keeps full frame).
    """
    if len(pots) < 4:
        return None
    h, w = shape
    med_r = float(np.median([r for _, _, r in pots]))
    pts = np.array([[x, y] for x, y, _ in pots], np.int32)
    hull = cv2.convexHull(pts)
    region = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(region, hull, 1)
    k = int(max(8, margin_factor * med_r))
    region = cv2.dilate(region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    return region


def assign_leaf_pixels_to_pots(mask, pots, max_assign_factor=2.2):
    """Assign leaf pixels to nearest detected pot and return counts + mask.

    Pixels farther than roughly one pot spacing from every detected centre are
    discarded. Returning an assigned mask keeps the overlay and CSV total
    consistent with the per-pot physical areas.
    """
    if not pots:
        return np.zeros(0, dtype=int), np.zeros_like(mask, dtype=bool)
    centers = np.array([[x, y] for x, y, _ in pots])
    med_r = float(np.median([r for _, _, r in pots]))
    max_assign = max_assign_factor * med_r
    ys, xs = np.where(mask)
    counts = np.zeros(len(pots), int)
    assigned = np.zeros_like(mask, dtype=bool)
    if len(xs):
        dist, idx = cKDTree(centers).query(np.c_[xs, ys])
        ok = dist <= max_assign
        if ok.any():
            counts = np.bincount(idx[ok], minlength=len(pots))
            assigned[ys[ok], xs[ok]] = True
    return counts, assigned


def _kmeans_1d(values: np.ndarray, k: int, iterations: int = 25) -> np.ndarray:
    """Small dependency-free 1D k-means used to split pot layouts into baskets."""
    values = np.asarray(values, dtype=float)
    if k <= 1 or len(values) <= 1:
        return np.zeros(len(values), dtype=int)
    k = min(k, len(values))
    centers = np.percentile(values, np.linspace(12, 88, k))
    labels = np.zeros(len(values), dtype=int)
    for _ in range(iterations):
        labels = np.argmin(np.abs(values[:, None] - centers[None, :]), axis=1)
        new_centers = np.array([
            values[labels == i].mean() if np.any(labels == i) else centers[i]
            for i in range(k)
        ])
        if np.allclose(new_centers, centers):
            break
        centers = new_centers
    order = np.argsort(centers)
    remap = {old: new for new, old in enumerate(order)}
    return np.array([remap[int(label)] for label in labels], dtype=int)


def split_layout_into_baskets(pots, shape, expected_baskets=3, pots_per_basket=6):
    """Split a stable pot layout into black basket/tray bounding boxes.

    Each basket normally contains six 4-inch pots.  The split is made along the
    dominant layout axis, so the same code handles side-by-side or stacked
    basket arrangements.
    """
    if not pots:
        return []
    h, w = shape
    pts = np.array([[x, y] for x, y, _ in pots], dtype=float)
    radii = np.array([r for _, _, r in pots], dtype=float)
    k = min(expected_baskets, max(1, int(round(len(pots) / float(pots_per_basket)))))
    if len(pots) < expected_baskets * 2:
        k = 1
    axis = 0 if np.ptp(pts[:, 0]) >= np.ptp(pts[:, 1]) else 1
    expected_pots = expected_baskets * pots_per_basket
    if k == expected_baskets and len(pots) >= expected_pots:
        # The physical target is known: three black baskets with six pots each.
        # When the layout has at least the expected 18 persistent pot centres,
        # split by ordered position so every basket ROI is based on exactly six
        # target pots. This avoids k-means assigning 5/7/8 pots when perspective
        # or occasional false circles blur the between-basket gaps.
        order = np.argsort(pts[:, axis])
        labels = np.full(len(pots), -1, dtype=int)
        for label in range(expected_baskets):
            start = label * pots_per_basket
            stop = min((label + 1) * pots_per_basket, len(order))
            labels[order[start:stop]] = label
        if (labels < 0).any():
            # Any extra persistent circles are usually duplicate rims or
            # non-target clutter. Attach them to the nearest six-pot basket so
            # they can only expand an existing ROI, not create a fourth target.
            centers = [
                pts[labels == label, axis].mean()
                for label in range(expected_baskets)
                if np.any(labels == label)
            ]
            centers = np.asarray(centers, dtype=float)
            for idx in np.where(labels < 0)[0]:
                labels[idx] = int(np.argmin(np.abs(pts[idx, axis] - centers)))
    else:
        labels = _kmeans_1d(pts[:, axis], k)
    baskets = []
    for label in range(k):
        inds = np.where(labels == label)[0]
        if len(inds) < 2:
            continue
        sub = pts[inds]
        # This ROI is used as support for deciding whether a plant component is
        # connected to the target black basket. Keep it tight around the known
        # six-pot basket so background flowers above the trays do not survive
        # simply because a broad bounding box touched them.
        margin = max(14.0, 1.15 * float(np.median(radii[inds])))
        x0 = max(0, int(np.floor(sub[:, 0].min() - margin)))
        x1 = min(w, int(np.ceil(sub[:, 0].max() + margin)))
        y0 = max(0, int(np.floor(sub[:, 1].min() - margin)))
        y1 = min(h, int(np.ceil(sub[:, 1].max() + margin)))
        # A target basket contains a small grid; avoid razor-thin boxes when
        # some pot circles are hidden by mature canopy.
        min_side = int(max(70, 4.4 * float(np.median(radii[inds]))))
        if x1 - x0 < min_side:
            cx = int(round(sub[:, 0].mean()))
            x0 = max(0, cx - min_side // 2)
            x1 = min(w, cx + min_side // 2)
        if y1 - y0 < min_side:
            cy = int(round(sub[:, 1].mean()))
            y0 = max(0, cy - min_side // 2)
            y1 = min(h, cy + min_side // 2)
        baskets.append({
            "x0": int(x0), "y0": int(y0), "x1": int(x1), "y1": int(y1),
            "n_pots": int(len(inds)), "axis": int(axis),
        })
    return baskets


def basket_region(shape, baskets, dilate_px=0):
    """Binary mask covering the learned target black basket/tray boxes."""
    if not baskets:
        return None
    h, w = shape
    region = np.zeros((h, w), np.uint8)
    for basket in baskets:
        cv2.rectangle(
            region,
            (int(basket["x0"]), int(basket["y0"])),
            (int(basket["x1"]), int(basket["y1"])),
            1,
            -1,
        )
    if dilate_px > 0:
        k = 2 * int(dilate_px) + 1
        region = cv2.dilate(region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return region


def learn_camera_layout(paths, expected_baskets=3, pots_per_basket=6,
                        cluster_px=36.0, min_persistence_frac=0.08):
    """Learn persistent target pot centres and black basket boxes for a camera.

    False circles from flowers, fence, or starter trays usually appear on only a
    few dates.  True target pots in the black baskets recur over many images, so
    clustering detections over time gives a cleaner camera layout than relying
    on a single frame.
    """
    clusters: list[dict] = []
    image_shape = None
    for path in paths:
        bgr = cv2.imread(str(path))
        if bgr is None:
            continue
        image_shape = bgr.shape[:2]
        for x, y, r in detect_pots(bgr):
            best_idx = None
            best_d2 = cluster_px ** 2
            for idx, cluster in enumerate(clusters):
                dx = x - cluster["x"]
                dy = y - cluster["y"]
                d2 = dx * dx + dy * dy
                if d2 < best_d2:
                    best_d2 = d2
                    best_idx = idx
            if best_idx is None:
                clusters.append({"xs": [x], "ys": [y], "rs": [r], "n": 1,
                                 "x": float(x), "y": float(y)})
            else:
                cluster = clusters[best_idx]
                cluster["xs"].append(x)
                cluster["ys"].append(y)
                cluster["rs"].append(r)
                cluster["n"] += 1
                cluster["x"] = float(np.median(cluster["xs"]))
                cluster["y"] = float(np.median(cluster["ys"]))
    if image_shape is None or not clusters:
        return None

    min_count = max(3, int(round(len(paths) * min_persistence_frac)))
    candidates = []
    for cluster in clusters:
        if cluster["n"] < min_count:
            continue
        candidates.append({
            "x": float(np.median(cluster["xs"])),
            "y": float(np.median(cluster["ys"])),
            "r": float(np.median(cluster["rs"])),
            "n": int(cluster["n"]),
        })
    if len(candidates) < 4:
        return None
    expected_pots = expected_baskets * pots_per_basket
    candidates.sort(key=lambda c: (-c["n"], c["y"], c["x"]))
    selected = candidates[:expected_pots] if len(candidates) > expected_pots else candidates
    pots = [(int(round(c["x"])), int(round(c["y"])), int(round(c["r"]))) for c in selected]
    pots.sort(key=lambda p: (p[1], p[0]))
    baskets = split_layout_into_baskets(
        pots,
        image_shape,
        expected_baskets=expected_baskets,
        pots_per_basket=pots_per_basket,
    )
    return {
        "pots": pots,
        "baskets": baskets,
        "image_shape": image_shape,
        "n_layout_pots": len(pots),
        "n_persistent_clusters": len(candidates),
        "n_layout_detections": int(sum(c["n"] for c in selected)),
    }


def learn_camera_layouts(images_by_camera, expected_baskets=3, pots_per_basket=6):
    """Learn target black basket layouts for every camera."""
    layouts = {}
    for camera, paths in sorted(images_by_camera.items()):
        layouts[camera] = learn_camera_layout(
            paths,
            expected_baskets=expected_baskets,
            pots_per_basket=pots_per_basket,
        )
    return layouts


# --------------------------------------------------------------------------- #
# Per-camera scale calibration
# --------------------------------------------------------------------------- #
def calibrate_camera_scales(images_by_camera: dict[str, list[Path]],
                            layouts: dict[str, dict | None] | None = None) -> dict[str, dict]:
    """Median detected pot diameter -> pixels-per-inch scale, per camera."""
    scales = {}
    for camera, paths in sorted(images_by_camera.items()):
        diameters = []
        layout = (layouts or {}).get(camera)
        if layout and layout.get("pots"):
            diameters.extend(2 * r for _, _, r in layout["pots"])
            n_detections = layout.get("n_layout_detections", len(diameters))
            source = "learned_black_basket_layout"
        else:
            n_detections = 0
            source = "per_image_pot_detections"
            for p in paths:
                bgr = cv2.imread(str(p))
                if bgr is None:
                    continue
                found = [2 * r for _, _, r in detect_pots(bgr)]
                diameters.extend(found)
                n_detections += len(found)
        if diameters:
            diam = float(np.median(diameters))
            scales[camera] = {
                "pot_diameter_px": round(diam, 2),
                "scale_px_per_inch": round(diam / POT_DIAMETER_INCHES, 4),
                "cm2_per_px": round(IN2_TO_CM2 / (diam / POT_DIAMETER_INCHES) ** 2, 6),
                "n_pot_detections": int(n_detections),
                "scale_source": source,
            }
        else:
            scales[camera] = None
    return scales


# --------------------------------------------------------------------------- #
# Per-image measurement
# --------------------------------------------------------------------------- #
def select_plant_mask(res: dpl.SegResult, plant_class: str) -> np.ndarray:
    """Return the requested detector class as a boolean mask.

    ``plant_class='green'`` is used for the revised manuscript analysis because
    the brown/red lettuce was planted and harvested but is not reliable enough
    for automated color-based image leaf-area estimation in these oblique
    greenhouse images.
    """
    if plant_class == "green":
        return res.green
    if plant_class == "red":
        return res.red
    return res.mask > 0


def measure_image(bgr, seg_cfg, scale_ppi, roi=None, min_plant_cm2=2.0,
                  restrict_to_pots=True, plant_class="all",
                  target_layout: dict | None = None):
    """Return (pot_rows, summary) for one image given the camera pixels-per-inch.

    With a learned ``target_layout`` (default in the driver), the leaf mask is
    confined to the three black basket/tray boxes under that camera and assigned
    to the stable target pot centres. Without a layout, the older per-frame pot
    region is used as a fallback.
    """
    res = dpl.segment_plants(bgr, seg_cfg, roi=roi)
    if target_layout and target_layout.get("pots"):
        pots = target_layout["pots"]
        baskets = target_layout.get("baskets", [])
        region = basket_region(bgr.shape[:2], baskets, dilate_px=0) if restrict_to_pots else None
        basket_mode = "learned_black_basket_layout"
        region_overlap = 0.03
        assign_factor = 3.0
    else:
        pots = detect_pots(bgr)
        baskets = []
        region = growing_region(bgr.shape[:2], pots) if restrict_to_pots else None
        basket_mode = "per_image_pot_region"
        region_overlap = 0.10
        assign_factor = 2.2
    raw_mask = select_plant_mask(res, plant_class)
    mask = keep_components_in_region(raw_mask, region, min_overlap_frac=region_overlap)
    mask = keep_components_with_pot_support(mask, pots)
    counts, assigned_mask = assign_leaf_pixels_to_pots(mask, pots, max_assign_factor=assign_factor)
    cm2_per_px = IN2_TO_CM2 / (scale_ppi ** 2)
    total_px = int(assigned_mask.sum())
    total_cm2 = total_px * cm2_per_px

    pot_rows = []
    per_pot_cm2 = []
    if pots:
        for i, (x, y, r) in enumerate(pots):
            px = int(counts[i])
            in2 = px / (scale_ppi ** 2)
            cm2 = in2 * IN2_TO_CM2
            pot_rows.append({"pot_x": x, "pot_y": y, "pot_radius_px": r,
                             "leaf_px": px, "leaf_area_in2": round(in2, 4),
                             "leaf_area_cm2": round(cm2, 4)})
            per_pot_cm2.append(cm2)

    per_pot_cm2 = np.array(per_pot_cm2)
    occupied = per_pot_cm2[per_pot_cm2 >= min_plant_cm2]
    summary = {
        "n_pots_detected": len(pots),
        "n_target_baskets": len(baskets),
        "basket_mode": basket_mode,
        "n_pots_with_plant": int(len(occupied)),
        "plant_class": plant_class,
        "detected_green_px": int(res.green_px),
        "detected_red_px": int(res.red_px),
        "detected_all_plant_px": int(res.plant_px),
        "pot_supported_leaf_px": int(mask.sum()),
        "total_leaf_px": total_px,
        "total_leaf_area_cm2": round(total_cm2, 3),
        "total_leaf_area_in2": round(total_cm2 / IN2_TO_CM2, 3),
        "mean_leaf_area_per_plant_cm2": round(float(occupied.mean()), 3) if len(occupied) else 0.0,
        "mean_leaf_area_per_plant_in2": round(float(occupied.mean()) / IN2_TO_CM2, 3) if len(occupied) else 0.0,
        "std_leaf_area_per_plant_cm2": round(float(occupied.std()), 3) if len(occupied) else 0.0,
    }
    return pot_rows, summary, res, pots, region, baskets


def make_overlay(bgr, res, pots, scale_ppi, summary, region=None, plant_class="all",
                 baskets=None):
    viz = bgr.copy()
    region_overlap = 0.03 if summary.get("basket_mode") == "learned_black_basket_layout" else 0.10
    disp_mask = keep_components_in_region(
        select_plant_mask(res, plant_class), region, min_overlap_frac=region_overlap
    )
    disp_mask = keep_components_with_pot_support(disp_mask, pots)
    assign_factor = 3.0 if summary.get("basket_mode") == "learned_black_basket_layout" else 2.2
    _, disp_mask = assign_leaf_pixels_to_pots(disp_mask, pots, max_assign_factor=assign_factor)
    if region is not None:
        # faintly shade the area outside the growing region
        viz[region == 0] = (viz[region == 0] * 0.55).astype(np.uint8)
    for basket in baskets or []:
        cv2.rectangle(
            viz,
            (int(basket["x0"]), int(basket["y0"])),
            (int(basket["x1"]), int(basket["y1"])),
            (0, 165, 255),
            2,
        )
    disp_mask_u8 = disp_mask.astype(np.uint8)
    cont, _ = cv2.findContours(disp_mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(viz, cont, -1, (0, 255, 255), 2)
    cm2_per_px = IN2_TO_CM2 / (scale_ppi ** 2)
    if pots:
        counts, _ = assign_leaf_pixels_to_pots(disp_mask, pots, max_assign_factor=assign_factor)
        per_pot = counts * cm2_per_px
        for (x, y, r), a in zip(pots, per_pot):
            cv2.circle(viz, (x, y), r, (255, 0, 0), 1)
            cv2.putText(viz, f"{a:.0f}", (x - 16, y + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(viz, f"{a:.0f}", (x - 16, y + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    banner = (f"class={plant_class}  mean/plant={summary['mean_leaf_area_per_plant_cm2']:.0f}cm2  "
              f"total={summary['total_leaf_area_cm2']:.0f}cm2  "
              f"plants={summary['n_pots_with_plant']}  scale={scale_ppi:.1f}px/in")
    cv2.rectangle(viz, (0, 0), (viz.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(viz, banner, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    return viz


def parse_plant_counts(spec: str) -> dict[str, int]:
    """Parse --plants-per-camera. Accepts a single number ("15", applied to all
    cameras as 'default') or per-camera "camera_01:15,camera_02:16"."""
    spec = (spec or "").strip()
    if not spec:
        return {}
    if ":" not in spec:
        return {"default": int(round(float(spec)))}
    out = {}
    for part in spec.split(","):
        cam, _, val = part.partition(":")
        out[cam.strip()] = int(round(float(val)))
    return out


def plot_growth_curves(summary_rows, out_path):
    """Small-multiples of the stabilised mean leaf area per plant per camera."""
    import datetime as dt
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from collections import defaultdict
    data = defaultdict(list)
    for r in summary_rows:
        data[r["camera"]].append((dt.date.fromisoformat(r["date"]),
                                  r["mean_leaf_area_per_plant_stable_cm2"]))
    cams = sorted(data)
    ncol = 4
    nrow = (len(cams) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.4 * ncol, 2.8 * nrow), sharex=True)
    for ax, cam in zip(axes.ravel(), cams):
        pts = sorted(data[cam])
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", ms=3, color="seagreen")
        ax.set_title(cam, fontsize=10)
        ax.grid(alpha=0.3)
        ax.tick_params(axis="x", rotation=45, labelsize=7)
    for ax in axes.ravel()[len(cams):]:
        ax.axis("off")
    fig.suptitle("Mean leaf area per plant (cm$^2$), 4-inch pot scale, fixed plant count",
                 fontsize=14)
    fig.supylabel("mean leaf area per plant (cm$^2$)")
    fig.tight_layout(rect=[0.01, 0, 1, 0.97])
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def run(args):
    selected_dir = Path(args.selected_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir = out_dir / "overlays"

    seg_cfg = dpl.SegConfig(reject_background_plants=not args.keep_background_plants)
    roi_cfg = dpl.load_roi_config(Path(args.roi_config)) if args.roi_config else {}

    all_images = dpl.discover_images(selected_dir)
    if args.cameras:
        wanted = {c.strip() for c in args.cameras.split(",")}
        all_images = [p for p in all_images if p.parent.name in wanted]
    if not all_images:
        print("No images found.", file=sys.stderr)
        return 1

    images_by_camera: dict[str, list[Path]] = {}
    for p in all_images:
        images_by_camera.setdefault(p.parent.name, []).append(p)

    def period_label_for_path(path: Path) -> str:
        boundary = (args.layout_period_boundary or "").strip()
        if not boundary:
            return "all"
        return f"before_{boundary}" if path.stem < boundary else f"from_{boundary}"

    if args.no_camera_layout:
        layouts_by_period: dict[tuple[str, str], dict | None] = {}
        scale_layouts = {}
        print("Using per-image pot regions (learned black-basket layout disabled).")
    else:
        print("Learning target black-basket layouts from repeated pot detections ...")
        layouts_by_period = {}
        scale_layouts = {}
        for cam, paths in sorted(images_by_camera.items()):
            grouped: dict[str, list[Path]] = {}
            for path in paths:
                grouped.setdefault(period_label_for_path(path), []).append(path)
            learned_for_camera = []
            for label, group_paths in sorted(grouped.items()):
                layout = learn_camera_layout(
                    group_paths,
                    expected_baskets=args.expected_baskets,
                    pots_per_basket=args.pots_per_basket,
                )
                layouts_by_period[(cam, label)] = layout
                if layout:
                    learned_for_camera.append(layout)
                    print(f"  {cam} [{label}]: {layout['n_layout_pots']} target pot centres, "
                          f"{len(layout.get('baskets', []))} basket ROI(s), "
                          f"{layout['n_layout_detections']} recurring detections")
                else:
                    print(f"  {cam} [{label}]: no stable basket layout learned -> per-image fallback")
            if learned_for_camera:
                pots = [pot for layout in learned_for_camera for pot in layout["pots"]]
                scale_layouts[cam] = {
                    "pots": pots,
                    "baskets": [],
                    "n_layout_pots": len(pots),
                    "n_layout_detections": int(sum(layout["n_layout_detections"] for layout in learned_for_camera)),
                }

    print("Calibrating per-camera scale from 4-inch pots ...")
    scales = calibrate_camera_scales(images_by_camera, layouts=scale_layouts)
    for cam, s in sorted(scales.items()):
        if s:
            print(f"  {cam}: pot~{s['pot_diameter_px']:.0f}px  "
                  f"{s['scale_px_per_inch']:.1f}px/in  ({s['n_pot_detections']} detections, "
                  f"{s['scale_source']})")
        else:
            print(f"  {cam}: NO pots detected -> skipped")

    with open(out_dir / "scale_by_camera.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["camera", "pot_diameter_px", "scale_px_per_inch", "cm2_per_px",
                    "n_pot_detections", "scale_source"])
        for cam, s in sorted(scales.items()):
            if s:
                w.writerow([cam, s["pot_diameter_px"], s["scale_px_per_inch"],
                            s["cm2_per_px"], s["n_pot_detections"], s["scale_source"]])

    with open(out_dir / "basket_layout_by_camera.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["camera", "layout_period", "basket_index", "x0", "y0", "x1", "y1",
                    "n_pots_in_basket", "n_layout_pots", "n_layout_detections"])
        for (cam, label), layout in sorted(layouts_by_period.items()):
            if not layout:
                continue
            for j, basket in enumerate(layout.get("baskets", []), 1):
                w.writerow([cam, label, j, basket["x0"], basket["y0"], basket["x1"], basket["y1"],
                            basket["n_pots"], layout["n_layout_pots"],
                            layout["n_layout_detections"]])

    pot_rows_all, summary_rows = [], []
    n = len(all_images)
    print(f"\nMeasuring {n} images ...")
    for i, p in enumerate(all_images, 1):
        camera, date_str = dpl.parse_image_path(p)
        s = scales.get(camera)
        if not s:
            continue
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        roi = dpl.build_roi_mask(bgr.shape[:2], roi_cfg.get(camera)) if roi_cfg else None
        scale_ppi = s["scale_px_per_inch"]
        target_layout = layouts_by_period.get((camera, period_label_for_path(p)))
        pot_rows, summary, res, pots, region, baskets = measure_image(
            bgr, seg_cfg, scale_ppi, roi=roi,
            restrict_to_pots=not args.no_pot_region,
            plant_class=args.plant_class,
            target_layout=target_layout)

        for j, pr in enumerate(pot_rows):
            pot_rows_all.append({"camera": camera, "date": date_str,
                                 "plant_class": args.plant_class, "pot_index": j, **pr})
        summary_rows.append({"camera": camera, "date": date_str,
                             "pot_diameter_px": s["pot_diameter_px"],
                             "scale_px_per_inch": scale_ppi, **summary})

        if not args.no_overlays:
            d = overlay_dir / camera
            d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / f"{date_str}.jpg"),
                        make_overlay(bgr, res, pots, scale_ppi, summary, region,
                                     plant_class=args.plant_class, baskets=baskets))
        if i % 50 == 0 or i == n:
            print(f"  [{i}/{n}] {camera}/{date_str}: "
                  f"mean/plant={summary['mean_leaf_area_per_plant_cm2']:.0f}cm2 "
                  f"plants={summary['n_pots_with_plant']}")

    # ---- stabilise the per-plant mean with a FIXED plant count per camera ----
    # The per-image detected pot count is noisy (occlusion, drift, false
    # circles), which makes the raw per-plant mean spike. A fixed N per camera
    # removes that: mean = total_leaf_area / N tracks only the robust total.
    overrides = parse_plant_counts(args.plants_per_camera)
    occ_by_cam: dict[str, list[int]] = {}
    for r in summary_rows:
        occ_by_cam.setdefault(r["camera"], []).append(r["n_pots_with_plant"])
    plant_counts = {}
    for cam, occ in occ_by_cam.items():
        if cam in overrides:
            plant_counts[cam] = overrides[cam]
        elif "default" in overrides:
            plant_counts[cam] = overrides["default"]
        else:
            nz = [v for v in occ if v > 0]
            plant_counts[cam] = max(1, int(round(float(np.median(nz)) if nz else 1)))
    print("\nFixed plant count per camera (for stabilised mean):")
    for cam in sorted(plant_counts):
        src = "override" if (cam in overrides or "default" in overrides) else "auto(median occupied)"
        print(f"  {cam}: N={plant_counts[cam]}  [{src}]")

    for r in summary_rows:
        N = plant_counts[r["camera"]]
        r["plants_per_camera_N"] = N
        r["mean_leaf_area_per_plant_stable_cm2"] = round(r["total_leaf_area_cm2"] / N, 3)
        r["mean_leaf_area_per_plant_stable_in2"] = round(r["total_leaf_area_in2"] / N, 3)

    if pot_rows_all:
        with open(out_dir / "leaf_area_by_pot.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(pot_rows_all[0].keys()))
            w.writeheader(); w.writerows(pot_rows_all)
    if summary_rows:
        with open(out_dir / "mean_leaf_area_by_camera_day.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
            w.writeheader(); w.writerows(summary_rows)
        with open(out_dir / "plant_counts_by_camera.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["camera", "plants_per_camera_N"])
            for cam in sorted(plant_counts):
                w.writerow([cam, plant_counts[cam]])
    print(f"\nWrote: {out_dir}/leaf_area_by_pot.csv")
    print(f"       {out_dir}/mean_leaf_area_by_camera_day.csv")
    print(f"       {out_dir}/plant_counts_by_camera.csv")
    print(f"       {out_dir}/scale_by_camera.csv")
    print(f"       {out_dir}/basket_layout_by_camera.csv")
    if not args.no_overlays:
        print(f"       {overlay_dir}/  (review overlays)")
    if not args.no_plot and summary_rows:
        plot_growth_curves(summary_rows, out_dir / "mean_leaf_area_growth_curves.png")
        print(f"       {out_dir}/mean_leaf_area_growth_curves.png")
    return 0


def build_parser():
    p = argparse.ArgumentParser(description="Measure mean leaf area (cm2/in2) using a 4-inch pot scale.")
    p.add_argument("--selected-dir", default="selected_images")
    p.add_argument("--output-dir", default="leaf_area_output")
    p.add_argument("--cameras", default="", help="Limit to e.g. camera_01,camera_09")
    p.add_argument("--roi-config", default="", help="Optional per-camera ROI YAML/JSON.")
    p.add_argument("--keep-background-plants", action="store_true")
    p.add_argument("--no-pot-region", action="store_true",
                   help="Do NOT restrict leaf area to the detected pot-grid "
                        "region (keeps background flowers/ivy outside the trays).")
    p.add_argument("--no-camera-layout", action="store_true",
                   help="Disable learned per-camera black-basket target layout "
                        "and use only per-image pot regions.")
    p.add_argument("--expected-baskets", type=int, default=3,
                   help="Expected black basket/tray groups under each camera (default: 3).")
    p.add_argument("--pots-per-basket", type=int, default=6,
                   help="Expected 4-inch pots per black basket/tray (default: 6).")
    p.add_argument("--layout-period-boundary", default="2026-03-20",
                   help="Date boundary for learning separate camera basket layouts before/after "
                        "the replicate transition. Use an empty string to learn one layout per camera.")
    p.add_argument("--no-overlays", action="store_true")
    p.add_argument("--no-plot", action="store_true", help="Skip the growth-curve PNG.")
    p.add_argument("--plants-per-camera", default="",
                   help="Fixed plant count for the stabilised mean. Either one "
                        "number for all cameras (e.g. 15) or per-camera "
                        "(e.g. camera_01:15,camera_02:16). Default: auto "
                        "(median occupied pots per camera).")
    p.add_argument("--plant-class", choices=["all", "green", "red"], default="all",
                   help="Detector class to convert to physical leaf area. "
                        "Use 'green' to exclude brown/red lettuce from the "
                        "image-derived leaf-area analysis.")
    return p


if __name__ == "__main__":
    sys.exit(run(build_parser().parse_args()))
