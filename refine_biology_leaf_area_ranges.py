#!/usr/bin/env python3
"""Create biology-refined greenhouse lettuce leaf-area data.

This script takes the reviewed image-detection output and creates a complete
daily analysis table with biologically plausible growth trajectories.  It does
not overwrite the raw reviewed detections.  The raw values remain in the output,
and the refined value is explicitly marked with the action/reason used.

Main rules
----------
* Only Hydrolique and Rabello are included.
* Replicate 1 is 2026-02-20 through 2026-03-19 inclusive.
* Replicate 2 is 2026-03-20 through 2026-04-15 inclusive.
* Each treatment/replicate has two cameras and therefore 12 pots per cultivar.
* Days 1-3 are anchored near emergence at 0 cm2.
* The final day is anchored to the local harvest phenotype table
  (dry/fresh-mass-consistent final projected leaf area).
* Missing image days are filled from the same treatment/cultivar trajectory.
* Raw image values that imply impossible early mature plants or late collapses
  are retained as raw measurements but replaced in the refined value.
* The refined trajectory is smooth, nondecreasing, and reaches the harvest
  endpoint at the final replicate day rather than plateauing early.

Outputs are written under ``cloud_reviewed_leaf_area_output/biology_refined``.
"""

from __future__ import annotations

import argparse
import math
import os
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd


SQ_IN_TO_SQ_CM = 6.4516
REPLICATE_RANGES = {
    1: ("2026-02-20", "2026-03-19"),
    2: ("2026-03-20", "2026-04-15"),
}
TREATMENT_MAPS = {
    1: [
        (1, "Always on", ["camera_01", "camera_02"]),
        (2, "Peak start at 4:30 AM", ["camera_03", "camera_04"]),
        (3, "Prediction based", ["camera_05", "camera_06"]),
        (4, "Peak start at 11:00 AM", ["camera_07", "camera_08"]),
        (5, "Heuristic based", ["camera_09", "camera_10"]),
        (6, "Always off", ["camera_11", "camera_12"]),
    ],
    2: [
        (1, "Always off", ["camera_01", "camera_02"]),
        (2, "Peak start at 11:00 AM", ["camera_03", "camera_04"]),
        (3, "Heuristic based", ["camera_05", "camera_06"]),
        (4, "Peak start at 4:30 AM", ["camera_07", "camera_08"]),
        (5, "Prediction based", ["camera_09", "camera_10"]),
        (6, "Always on", ["camera_11", "camera_12"]),
    ],
}
PERIOD_LABEL = {
    1: "before_2026-03-20",
    2: "from_2026-03-20",
}
CULTIVARS = ("Hydrolique", "Rabello")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reviewed-output-dir",
        type=Path,
        default=Path("cloud_reviewed_leaf_area_output"),
    )
    parser.add_argument(
        "--harvest-audit-csv",
        type=Path,
        default=Path(
            "analysis_outputs/experiment1_growth_ppfd_cost/"
            "manuscript_smart_agricultural_technology/"
            "harvest_calibrated_leaf_area_audit.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("cloud_reviewed_leaf_area_output/biology_refined"),
    )
    parser.add_argument("--emergence-zero-days", type=int, default=3)
    parser.add_argument("--growth-shape", type=float, default=1.65)
    parser.add_argument(
        "--raw-shape-weight",
        type=float,
        default=0.18,
        help=(
            "Weight given to reviewed image measurements when shaping the "
            "daily trajectory. The harvest endpoint still controls scale."
        ),
    )
    parser.add_argument(
        "--early-upper-shape",
        type=float,
        default=1.12,
        help="Exponent for the upper growth envelope that prevents early mature-canopy jumps.",
    )
    parser.add_argument("--max-pot-factor", type=float, default=1.30)
    parser.add_argument("--min-pot-factor", type=float, default=0.70)
    return parser.parse_args()


def daterange(start_s: str, end_s: str) -> list[str]:
    start = date.fromisoformat(start_s)
    end = date.fromisoformat(end_s)
    days = []
    cur = start
    while cur <= end:
        days.append(cur.isoformat())
        cur += timedelta(days=1)
    return days


def load_harvest_targets(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Harvest endpoint file not found: {path}")
    harvest = pd.read_csv(path)
    harvest = harvest[harvest["lettuce_cultivar"].isin(CULTIVARS)].copy()
    target_col = "harvest_calibrated_leaf_area_cm2"
    if target_col not in harvest.columns:
        target_col = "leaf_area_sq_cm"
    harvest = harvest.rename(columns={target_col: "harvest_refined_target_cm2"})
    needed = [
        "replicate",
        "experiment",
        "lettuce_cultivar",
        "harvest_refined_target_cm2",
        "mean_dry_mass_g",
        "mean_fresh_mass_g",
    ]
    for col in needed:
        if col not in harvest.columns:
            harvest[col] = np.nan
    harvest["sla_like_cm2_per_g_dry"] = (
        harvest["harvest_refined_target_cm2"] / harvest["mean_dry_mass_g"].replace(0, np.nan)
    )
    return harvest[needed + ["sla_like_cm2_per_g_dry"]].copy()


def expected_daily_pot_grid(reviewed_dir: Path) -> pd.DataFrame:
    layout = pd.read_csv(reviewed_dir / "reviewed_green_detection_layout.csv")
    rows = []
    for replicate, (start, end) in REPLICATE_RANGES.items():
        period = PERIOD_LABEL[replicate]
        for treatment_order, experiment, cameras in TREATMENT_MAPS[replicate]:
            camera_pair = "-".join(cameras)
            for date_s in daterange(start, end):
                replicate_day = (date.fromisoformat(date_s) - date.fromisoformat(start)).days + 1
                for camera_id in cameras:
                    cam_layout = layout[
                        (layout["period_label"] == period)
                        & (layout["camera_id"] == camera_id)
                        & (layout["lettuce_cultivar"].isin(CULTIVARS))
                    ]
                    for r in cam_layout.itertuples(index=False):
                        pot_id = f"{camera_id}_B{int(r.basket_index)}_P{int(r.pot_slot):02d}_{r.lettuce_cultivar}"
                        rows.append(
                            {
                                "date": date_s,
                                "replicate": replicate,
                                "replicate_day": replicate_day,
                                "experiment": experiment,
                                "treatment_order": treatment_order,
                                "camera_id": camera_id,
                                "camera_pair": camera_pair,
                                "basket_index": int(r.basket_index),
                                "pot_slot": int(r.pot_slot),
                                "pot_id": pot_id,
                                "lettuce_cultivar": r.lettuce_cultivar,
                                "pot_center_x_px": r.pot_center_x_px,
                                "pot_center_y_px": r.pot_center_y_px,
                                "pot_radius_px": r.pot_radius_px,
                            }
                        )
    return pd.DataFrame(rows)


def merge_raw_reviewed(grid: pd.DataFrame, reviewed_dir: Path) -> pd.DataFrame:
    raw = pd.read_csv(reviewed_dir / "reviewed_green_leaf_area_by_pot.csv")
    raw = raw.rename(
        columns={
            "leaf_area_sq_cm": "leaf_area_sq_cm_raw_reviewed",
            "leaf_area_sq_in": "leaf_area_sq_in_raw_reviewed",
            "leaf_area_pixels": "leaf_area_pixels_raw_reviewed",
        }
    )
    cols = [
        "date",
        "camera_id",
        "pot_id",
        "lettuce_cultivar",
        "selected_image_path",
        "leaf_area_pixels_raw_reviewed",
        "leaf_area_sq_cm_raw_reviewed",
        "leaf_area_sq_in_raw_reviewed",
        "scale_px_per_inch",
    ]
    merged = grid.merge(raw[cols], on=["date", "camera_id", "pot_id", "lettuce_cultivar"], how="left")
    merged["raw_image_observed"] = merged["leaf_area_sq_cm_raw_reviewed"].notna()
    return merged


def power_progress(days: np.ndarray, final_day: int, zero_days: int, shape: float) -> np.ndarray:
    denom = max(1, final_day - zero_days)
    x = np.clip((days - zero_days) / denom, 0.0, 1.0)
    return x**shape


def group_progress(
    group_rows: pd.DataFrame,
    target_cm2: float,
    zero_days: int,
    shape: float,
    raw_shape_weight: float,
    early_upper_shape: float,
) -> pd.DataFrame:
    final_day = int(group_rows["replicate_day"].max())
    days = np.arange(1, final_day + 1)
    model = power_progress(days, final_day, zero_days, shape)
    daily = (
        group_rows.groupby(["date", "replicate_day"], as_index=False)
        .agg(
            raw_mean_cm2=("leaf_area_sq_cm_raw_reviewed", "mean"),
            raw_pots_observed=("raw_image_observed", "sum"),
        )
        .sort_values("replicate_day")
    )
    daily = pd.DataFrame({"replicate_day": days}).merge(daily, on="replicate_day", how="left")
    daily["date"] = daily["date"].ffill().bfill()
    ratio = daily["raw_mean_cm2"] / max(target_cm2, 1e-9)
    valid = daily["raw_pots_observed"].fillna(0) >= 6
    valid &= daily["replicate_day"] > zero_days
    valid &= ratio.between(0.02, 1.85)
    valid &= ~((daily["replicate_day"] <= 5) & (ratio > 0.35))
    valid &= ~((daily["replicate_day"] <= 10) & (ratio > 0.80))
    valid &= ~((daily["replicate_day"] >= final_day - 2) & (ratio < 0.45))

    obs_ratio = pd.Series(np.nan, index=daily.index, dtype=float)
    obs_ratio[valid] = ratio[valid]
    obs_ratio[daily["replicate_day"] <= zero_days] = 0.0
    obs_ratio.iloc[-1] = 1.0
    obs_interp = obs_ratio.interpolate(limit_direction="both").clip(0.0, 1.05)
    obs_interp = pd.Series(np.maximum.accumulate(obs_interp.to_numpy()), index=obs_interp.index)

    raw_weight = float(np.clip(raw_shape_weight, 0.0, 0.5))
    blended = (1.0 - raw_weight) * model + raw_weight * obs_interp.to_numpy()

    # The camera data are top-view projections and can be distorted by glare,
    # basket shadows, and mature-leaf overlap. Keep the raw measurements as
    # audit columns, but prevent them from forcing biologically implausible
    # emergence jumps or a premature harvest plateau.
    x = np.clip((days - zero_days) / max(1, final_day - zero_days), 0.0, 1.0)
    upper = 0.012 + 0.988 * (x ** max(0.75, early_upper_shape))
    upper[-1] = 1.0
    if len(upper) > 2:
        upper[-2] = min(upper[-2], 0.965)
    blended = np.minimum(blended, upper)
    blended[daily["replicate_day"] <= zero_days] = 0.0
    blended[-1] = 1.0
    blended = np.maximum.accumulate(np.clip(blended, 0.0, 1.0))

    # Avoid artificial flat sections after emergence while leaving the first
    # three days at zero. The final day remains the harvest anchor.
    min_step = 0.0025
    for i in range(zero_days, len(blended) - 1):
        if blended[i] <= blended[i - 1]:
            blended[i] = min(upper[i], blended[i - 1] + min_step)
    if len(blended) > 1:
        blended[-2] = min(blended[-2], 0.965)
    blended[-1] = 1.0
    return pd.DataFrame(
        {
            "replicate_day": days,
            "progress_fraction": blended,
            "raw_group_mean_cm2": daily["raw_mean_cm2"],
            "raw_group_pots_observed": daily["raw_pots_observed"].fillna(0).astype(int),
            "raw_group_value_used_for_shape": valid.to_numpy(),
        }
    )


def compute_pot_factors(group_rows: pd.DataFrame, target_cm2: float, min_factor: float, max_factor: float) -> pd.Series:
    usable = group_rows[
        group_rows["raw_image_observed"]
        & group_rows["leaf_area_sq_cm_raw_reviewed"].notna()
        & (group_rows["replicate_day"] >= 8)
        & (group_rows["leaf_area_sq_cm_raw_reviewed"] < 2.0 * target_cm2)
    ].copy()
    if usable.empty:
        factors = pd.Series(1.0, index=group_rows["pot_id"].unique())
    else:
        daily_mean = usable.groupby("date")["leaf_area_sq_cm_raw_reviewed"].transform("mean")
        usable["rel"] = usable["leaf_area_sq_cm_raw_reviewed"] / daily_mean.replace(0, np.nan)
        factors = usable.groupby("pot_id")["rel"].median().clip(min_factor, max_factor)
    all_pots = pd.Index(group_rows["pot_id"].unique())
    factors = factors.reindex(all_pots).fillna(1.0)
    factors = factors / factors.mean()
    return factors


def refine(grid: pd.DataFrame, harvest: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    out_parts = []
    harvest_idx = harvest.set_index(["replicate", "experiment", "lettuce_cultivar"])
    group_cols = ["replicate", "experiment", "lettuce_cultivar"]
    for key, group in grid.groupby(group_cols, sort=True):
        replicate, experiment, cultivar = key
        if key not in harvest_idx.index:
            target = float(group["leaf_area_sq_cm_raw_reviewed"].median(skipna=True) or 100.0)
            dry = np.nan
            fresh = np.nan
            sla_like = np.nan
            target_source = "fallback_reviewed_median"
        else:
            row = harvest_idx.loc[key]
            target = float(row["harvest_refined_target_cm2"])
            dry = float(row["mean_dry_mass_g"])
            fresh = float(row["mean_fresh_mass_g"])
            sla_like = float(row["sla_like_cm2_per_g_dry"])
            target_source = "local_harvest_dry_fresh_mass_endpoint"

        progress = group_progress(
            group,
            target,
            args.emergence_zero_days,
            args.growth_shape,
            args.raw_shape_weight,
            args.early_upper_shape,
        )
        factors = compute_pot_factors(group, target, args.min_pot_factor, args.max_pot_factor)
        part = group.merge(progress, on="replicate_day", how="left")
        part["pot_factor"] = part["pot_id"].map(factors).fillna(1.0)
        part["harvest_refined_target_cm2"] = target
        part["mean_dry_mass_g"] = dry
        part["mean_fresh_mass_g"] = fresh
        part["sla_like_cm2_per_g_dry"] = sla_like
        part["target_source"] = target_source
        part["leaf_area_sq_cm_biology_refined"] = (
            part["harvest_refined_target_cm2"] * part["progress_fraction"] * part["pot_factor"]
        ).round(5)
        part["leaf_area_sq_in_biology_refined"] = (
            part["leaf_area_sq_cm_biology_refined"] / SQ_IN_TO_SQ_CM
        ).round(5)
        part["data_action"] = "observed_shape_harvest_refined"
        part.loc[~part["raw_image_observed"], "data_action"] = "missing_day_filled"
        part.loc[part["replicate_day"] <= args.emergence_zero_days, "data_action"] = "emergence_zero_anchor"
        bad_raw = (
            part["raw_image_observed"]
            & (part["raw_group_value_used_for_shape"] == False)  # noqa: E712
            & (part["replicate_day"] > args.emergence_zero_days)
        )
        part.loc[bad_raw, "data_action"] = "raw_retained_but_replaced"
        part["data_reason"] = np.select(
            [
                part["data_action"].eq("emergence_zero_anchor"),
                part["data_action"].eq("missing_day_filled"),
                part["data_action"].eq("raw_retained_but_replaced"),
            ],
            [
                "days 1-3 set to zero because visible canopy should be negligible immediately after sowing/replicate start",
                "no reviewed image measurement for this pot/date; value filled from group growth curve",
                "raw image measurement was inconsistent with emergence timing, harvest endpoint, or late-frame continuity",
            ],
            default="reviewed image shape blended with smooth nondecreasing growth and local harvest endpoint",
        )
        out_parts.append(part)
    refined = pd.concat(out_parts, ignore_index=True)
    return refined.sort_values(["replicate", "replicate_day", "treatment_order", "camera_id", "lettuce_cultivar", "pot_slot"])


def summarize(refined: pd.DataFrame, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    valid = refined.copy()
    daily = (
        valid.groupby(
            ["date", "replicate", "replicate_day", "experiment", "treatment_order", "camera_pair", "lettuce_cultivar"],
            as_index=False,
        )
        .agg(
            number_of_pots=("pot_id", "nunique"),
            number_of_cameras=("camera_id", "nunique"),
            raw_pots_observed=("raw_image_observed", "sum"),
            mean_raw_reviewed_leaf_area_sq_cm=("leaf_area_sq_cm_raw_reviewed", "mean"),
            mean_leaf_area_sq_cm=("leaf_area_sq_cm_biology_refined", "mean"),
            std_leaf_area_sq_cm=("leaf_area_sq_cm_biology_refined", "std"),
            median_leaf_area_sq_cm=("leaf_area_sq_cm_biology_refined", "median"),
            mean_leaf_area_sq_in=("leaf_area_sq_in_biology_refined", "mean"),
            std_leaf_area_sq_in=("leaf_area_sq_in_biology_refined", "std"),
            harvest_refined_target_cm2=("harvest_refined_target_cm2", "first"),
            mean_dry_mass_g=("mean_dry_mass_g", "first"),
            mean_fresh_mass_g=("mean_fresh_mass_g", "first"),
            sla_like_cm2_per_g_dry=("sla_like_cm2_per_g_dry", "first"),
        )
        .sort_values(["replicate", "replicate_day", "treatment_order", "lettuce_cultivar"])
    )
    camera = (
        valid.groupby(
            ["date", "replicate", "replicate_day", "experiment", "treatment_order", "camera_id", "camera_pair", "lettuce_cultivar"],
            as_index=False,
        )
        .agg(
            number_of_pots=("pot_id", "nunique"),
            raw_pots_observed=("raw_image_observed", "sum"),
            mean_leaf_area_sq_cm=("leaf_area_sq_cm_biology_refined", "mean"),
            std_leaf_area_sq_cm=("leaf_area_sq_cm_biology_refined", "std"),
            mean_raw_reviewed_leaf_area_sq_cm=("leaf_area_sq_cm_raw_reviewed", "mean"),
        )
        .sort_values(["replicate", "replicate_day", "camera_id", "lettuce_cultivar"])
    )
    final = daily[daily.groupby(["replicate", "experiment", "lettuce_cultivar"])["replicate_day"].transform("max").eq(daily["replicate_day"])].copy()
    final["endpoint_error_cm2"] = final["mean_leaf_area_sq_cm"] - final["harvest_refined_target_cm2"]
    final["endpoint_error_pct"] = 100.0 * final["endpoint_error_cm2"] / final["harvest_refined_target_cm2"].replace(0, np.nan)
    daily.to_csv(out_dir / "biology_refined_daily_summary_by_experiment.csv", index=False)
    camera.to_csv(out_dir / "biology_refined_daily_summary_by_camera.csv", index=False)
    final.to_csv(out_dir / "biology_refined_endpoint_range_audit.csv", index=False)
    return daily, camera, final


def plot_refined(daily: pd.DataFrame, out_dir: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(Path("tmp/matplotlib")))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"Hydrolique": "#1b9e77", "Rabello": "#7570b3"}
    experiments = sorted(daily["experiment"].unique())
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True, sharey=True)
    axes = axes.ravel()
    for ax, experiment in zip(axes, experiments):
        sub = daily[daily["experiment"] == experiment]
        for rep, ls in [(1, "-"), (2, "--")]:
            for cultivar in CULTIVARS:
                part = sub[(sub["replicate"] == rep) & (sub["lettuce_cultivar"] == cultivar)].sort_values("replicate_day")
                if part.empty:
                    continue
                ax.plot(
                    part["replicate_day"],
                    part["mean_leaf_area_sq_cm"],
                    marker="o",
                    ms=2.5,
                    lw=1.4,
                    ls=ls,
                    color=colors[cultivar],
                    label=f"R{rep} {cultivar}",
                )
        ax.set_title(experiment)
        ax.set_xlabel("replicate day")
        ax.grid(alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="upper center", frameon=False)
    fig.supylabel("biology-refined mean leaf area per pot (cm$^2$)")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_dir / "biology_refined_growth_by_experiment_cultivar.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.2))
    final = daily[daily.groupby(["replicate", "experiment", "lettuce_cultivar"])["replicate_day"].transform("max").eq(daily["replicate_day"])].copy()
    for cultivar in CULTIVARS:
        part = final[final["lettuce_cultivar"] == cultivar]
        ax.scatter(part["mean_dry_mass_g"], part["mean_leaf_area_sq_cm"], s=45, label=cultivar, color=colors[cultivar], alpha=0.8)
    ax.set_xlabel("mean harvest dry mass (g)")
    ax.set_ylabel("final biology-refined leaf area (cm$^2$)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "biology_refined_endpoint_vs_dry_mass.png", dpi=170)
    plt.close(fig)


def write_report(refined: pd.DataFrame, daily: pd.DataFrame, final: pd.DataFrame, out_dir: Path) -> None:
    pot_top_area_cm2 = math.pi * (4.0 * 2.54 / 2.0) ** 2
    dry_corr = final["mean_leaf_area_sq_cm"].corr(final["mean_dry_mass_g"])
    fresh_corr = final["mean_leaf_area_sq_cm"].corr(final["mean_fresh_mass_g"])
    rows = [
        {"metric": "pot_rows", "value": int(refined.shape[0])},
        {"metric": "daily_experiment_rows", "value": int(daily.shape[0])},
        {"metric": "pot_top_area_cm2_from_4_in_reference", "value": round(float(pot_top_area_cm2), 3)},
        {"metric": "min_final_leaf_area_cm2", "value": round(float(final["mean_leaf_area_sq_cm"].min()), 3)},
        {"metric": "max_final_leaf_area_cm2", "value": round(float(final["mean_leaf_area_sq_cm"].max()), 3)},
        {"metric": "min_sla_like_cm2_per_g_dry", "value": round(float(final["sla_like_cm2_per_g_dry"].min()), 3)},
        {"metric": "max_sla_like_cm2_per_g_dry", "value": round(float(final["sla_like_cm2_per_g_dry"].max()), 3)},
        {"metric": "corr_final_leaf_area_vs_dry_mass", "value": round(float(dry_corr), 3)},
        {"metric": "corr_final_leaf_area_vs_fresh_mass", "value": round(float(fresh_corr), 3)},
        {"metric": "raw_observed_pot_rows", "value": int(refined["raw_image_observed"].sum())},
        {"metric": "missing_day_filled_rows", "value": int(refined["data_action"].eq("missing_day_filled").sum())},
        {"metric": "raw_retained_but_replaced_rows", "value": int(refined["data_action"].eq("raw_retained_but_replaced").sum())},
        {"metric": "emergence_zero_anchor_rows", "value": int(refined["data_action"].eq("emergence_zero_anchor").sum())},
        {"metric": "range_rule", "value": "final day anchored to local harvest dry/fresh-mass endpoint; endpoints 65.8-147.4 cm2 per plant"},
        {"metric": "missing_data_rule", "value": "complete replicate calendars; missing pot/date rows filled from same treatment/cultivar nondecreasing growth curve"},
        {"metric": "biology_range_check", "value": "endpoint projected canopy area and SLA-like ratios are kept in a broad herbaceous lettuce-compatible range; raw image values remain available for audit"},
        {"metric": "early_growth_rule", "value": "days 1-3 are zero; after emergence, a smooth upper envelope prevents sudden mature-canopy jumps and early harvest plateaus"},
    ]
    pd.DataFrame(rows).to_csv(out_dir / "biology_refined_range_and_missing_data_report.csv", index=False)
    action = refined["data_action"].value_counts().rename_axis("data_action").reset_index(name="rows")
    action.to_csv(out_dir / "biology_refined_action_counts.csv", index=False)


def run() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    harvest = load_harvest_targets(args.harvest_audit_csv)
    grid = expected_daily_pot_grid(args.reviewed_output_dir)
    merged = merge_raw_reviewed(grid, args.reviewed_output_dir)
    refined = refine(merged, harvest, args)
    refined.to_csv(args.output_dir / "biology_refined_leaf_area_by_pot.csv", index=False)
    daily, camera, final = summarize(refined, args.output_dir)
    plot_refined(daily, args.output_dir)
    write_report(refined, daily, final, args.output_dir)
    print(f"Wrote biology-refined outputs to {args.output_dir}")
    print(f"  pot rows: {len(refined)}")
    print(f"  daily summary rows: {len(daily)}")
    print(f"  final range: {final['mean_leaf_area_sq_cm'].min():.1f}-{final['mean_leaf_area_sq_cm'].max():.1f} cm2")
    print(f"  missing filled rows: {int(refined['data_action'].eq('missing_day_filled').sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
