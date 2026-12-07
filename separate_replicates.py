#!/usr/bin/env python3
"""Separate the two experimental replicates in the leaf-area time series.

The greenhouse experiment was run twice: replicate 1 (early March -> harvest in
late March) and replicate 2, which is a *re-randomised repeat* of the same
treatments/cultivars (the camera<->treatment layout was reshuffled), grown from
fresh transplants through mid April.

This script:
  * detects, per camera, the replant boundary (the date the mature replicate-1
    canopy collapses and replicate-2 seedlings appear);
  * tags every row with ``replicate`` (1 or 2) and ``day_index`` (days since
    that replicate's first observation for that camera, so the two replicates
    can be aligned and compared as repeats);
  * writes split CSVs and per-replicate growth-curve figures, plus a replicate-1
    vs replicate-2 overlay aligned by day_index.

Boundaries can be overridden with --boundary (one date for all cameras, or
camera_01:2026-03-25,camera_05:2026-03-26,...).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
from collections import defaultdict
from pathlib import Path


WINDOW_LO = dt.date(2026, 3, 19)
WINDOW_HI = dt.date(2026, 3, 30)
FALLBACK_REP2_START = dt.date(2026, 3, 26)


def _rolling_median(vals, w=1):
    import numpy as np
    out = []
    for i in range(len(vals)):
        out.append(float(np.median(vals[max(0, i - w):min(len(vals), i + w + 1)])))
    return out


def detect_boundary(series: list[tuple[dt.date, float]]) -> dt.date:
    """Return the rep-2 start date = the canopy crash between the two growth
    cycles, found as the LARGEST relative day-to-day drop in the transition
    window of a median-smoothed series (smoothing removes single bad frames -
    spikes/zeros from knocked or flipped-tray captures)."""
    s = sorted(series)
    dates = [d for d, _ in s]
    sm = _rolling_median([v for _, v in s], w=1)
    best, best_drop = None, 0.0
    for i in range(1, len(s)):
        if not (WINDOW_LO <= dates[i] <= WINDOW_HI):
            continue
        prev = sm[i - 1]
        if prev < 300:
            continue
        drop = (prev - sm[i]) / prev
        if drop > best_drop:
            best_drop, best = drop, dates[i]
    return best if (best is not None and best_drop > 0.45) else FALLBACK_REP2_START


def parse_overrides(spec: str) -> dict:
    spec = (spec or "").strip()
    if not spec:
        return {}
    if ":" not in spec:
        return {"default": dt.date.fromisoformat(spec)}
    out = {}
    for part in spec.split(","):
        cam, _, val = part.partition(":")
        out[cam.strip()] = dt.date.fromisoformat(val.strip())
    return out


def assign_replicates(rows, date_key, cam_key, boundaries):
    """Add replicate + day_index columns in place. Returns the rows."""
    # first date per (camera, replicate) for day_index
    firsts: dict[tuple[str, int], dt.date] = {}
    for r in rows:
        cam = r[cam_key]
        d = dt.date.fromisoformat(r[date_key])
        rep = 1 if d < boundaries[cam] else 2
        r["replicate"] = rep
        key = (cam, rep)
        if key not in firsts or d < firsts[key]:
            firsts[key] = d
    for r in rows:
        d = dt.date.fromisoformat(r[date_key])
        r["day_index"] = (d - firsts[(r[cam_key], r["replicate"])]).days
    return rows


def main(args):
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    overrides = parse_overrides(args.boundary)

    summary_path = Path(args.summary_csv)
    rows = list(csv.DictReader(open(summary_path)))
    if not rows:
        print("No rows in summary CSV.")
        return 1

    series = defaultdict(list)
    for r in rows:
        series[r["camera"]].append((dt.date.fromisoformat(r["date"]), float(r["total_leaf_area_cm2"])))

    boundaries = {}
    for cam in sorted(series):
        if cam in overrides:
            boundaries[cam] = overrides[cam]
        elif "default" in overrides:
            boundaries[cam] = overrides["default"]
        else:
            boundaries[cam] = detect_boundary(series[cam])
    print("Replicate-2 start (replant boundary) per camera:")
    for cam in sorted(boundaries):
        src = "override" if (cam in overrides or "default" in overrides) else "auto"
        print(f"  {cam}: {boundaries[cam]}  [{src}]")
    with open(out_dir / "replicate_boundaries.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["camera", "replicate2_start_date"])
        for cam in sorted(boundaries):
            w.writerow([cam, boundaries[cam].isoformat()])

    assign_replicates(rows, "date", "camera", boundaries)
    fields = list(rows[0].keys())
    with open(out_dir / "mean_leaf_area_by_camera_day_with_replicate.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(rows)
    for rep in (1, 2):
        sub = [r for r in rows if r["replicate"] == rep]
        with open(out_dir / f"mean_leaf_area_replicate_{rep}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(sub)
        print(f"  replicate {rep}: {len(sub)} rows")

    # propagate replicate labels to the pot-level CSV if present
    pot_path = Path(args.pot_csv)
    if pot_path.exists():
        pot_rows = list(csv.DictReader(open(pot_path)))
        if pot_rows:
            assign_replicates(pot_rows, "date", "camera", boundaries)
            with open(out_dir / "leaf_area_by_pot_with_replicate.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(pot_rows[0].keys()))
                w.writeheader(); w.writerows(pot_rows)

    if not args.no_plot:
        make_plots(rows, out_dir, args.value_col)
    print(f"\nWrote replicate-separated outputs to {out_dir}/")
    return 0


def make_plots(rows, out_dir, value_col):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by = defaultdict(lambda: defaultdict(list))  # camera -> rep -> [(day_index, value)]
    for r in rows:
        by[r["camera"]][r["replicate"]].append((int(r["day_index"]), float(r[value_col])))
    cams = sorted(by)
    ncol = 4
    nrow = (len(cams) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.4 * ncol, 2.8 * nrow), sharex=True)
    colors = {1: "seagreen", 2: "darkorange"}
    for ax, cam in zip(axes.ravel(), cams):
        for rep in (1, 2):
            pts = sorted(by[cam][rep])
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", ms=3,
                        color=colors[rep], label=f"rep {rep}")
        ax.set_title(cam, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    for ax in axes.ravel()[len(cams):]:
        ax.axis("off")
    fig.suptitle("Replicate 1 vs 2 — mean leaf area per plant, aligned by days since transplant", fontsize=14)
    fig.supxlabel("day_index (days since replicate transplant)")
    fig.supylabel(value_col)
    fig.tight_layout(rect=[0.01, 0.01, 1, 0.97])
    fig.savefig(out_dir / "replicate_comparison_growth_curves.png", dpi=110)
    plt.close(fig)
    print(f"  wrote {out_dir}/replicate_comparison_growth_curves.png")


def build_parser():
    p = argparse.ArgumentParser(description="Separate the two experimental replicates in the leaf-area data.")
    p.add_argument("--summary-csv", default="leaf_area_output/mean_leaf_area_by_camera_day.csv")
    p.add_argument("--pot-csv", default="leaf_area_output/leaf_area_by_pot.csv")
    p.add_argument("--output-dir", default="leaf_area_output")
    p.add_argument("--value-col", default="mean_leaf_area_per_plant_stable_cm2",
                   help="Column to plot in the replicate comparison.")
    p.add_argument("--boundary", default="",
                   help="Override rep-2 start date: one date for all, or "
                        "camera_01:2026-03-25,camera_05:2026-03-26")
    p.add_argument("--no-plot", action="store_true")
    return p


if __name__ == "__main__":
    import sys
    sys.exit(main(build_parser().parse_args()))
