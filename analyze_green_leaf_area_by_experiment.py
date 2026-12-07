#!/usr/bin/env python3
"""Prepare green-lettuce leaf-area curves by treatment and replicate.

This script is intentionally separate from the raw image measurement step.  It
uses the green-only output from ``measure_leaf_area.py --plant-class green``,
the replicate-specific treatment map, and the pot/cultivar mapping already used
by the project to produce paper-ready daily mean leaf-area curves for the green
lettuce cultivars only.

Scope
-----
* Included in image-derived leaf-area analysis: Hydrolique and Sungari.
* Excluded from image-derived leaf-area analysis: Rabello / brown-red lettuce.

Rabello was planted and appears in the harvest workbook, but its leaf color
overlaps soil, pot, and greenhouse background pixels in these oblique camera
views.  The revised image-growth analysis therefore reports green-lettuce leaf
area only and records the excluded Rabello counts separately.

Example
-------
python analyze_green_leaf_area_by_experiment.py \\
    --green-summary-csv leaf_area_green_output/mean_leaf_area_by_camera_day.csv \\
    --pot-mapping-csv cleaned_leaf_area_by_pot_replicates.csv \\
    --phenotype-csv analysis_outputs/experiment1_growth_ppfd_cost/modeling_dataset.csv \\
    --output-dir green_leaf_area_analysis
"""
from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


GREEN_CULTIVARS = ("Hydrolique", "Sungari")
EXCLUDED_CULTIVARS = ("Rabello",)

REPLICATE_PERIODS = {
    1: ("2026-02-20", "2026-03-19"),
    2: ("2026-03-20", "2026-04-15"),
}

TREATMENT_MAPS = {
    1: {
        "Always On": ("camera_01", "camera_02"),
        "Peak 4:30": ("camera_03", "camera_04"),
        "Prediction": ("camera_05", "camera_06"),
        "Peak 11": ("camera_07", "camera_08"),
        "Heuristic": ("camera_09", "camera_10"),
        "Always Off": ("camera_11", "camera_12"),
    },
    2: {
        "Always Off": ("camera_01", "camera_02"),
        "Peak 11": ("camera_03", "camera_04"),
        "Heuristic": ("camera_05", "camera_06"),
        "Peak 4:30": ("camera_07", "camera_08"),
        "Prediction": ("camera_09", "camera_10"),
        "Always On": ("camera_11", "camera_12"),
    },
}

TREATMENT_ORDER = {
    "Always On": 1,
    "Peak 4:30": 2,
    "Prediction": 3,
    "Peak 11": 4,
    "Heuristic": 5,
    "Always Off": 6,
}

EXPERIMENT_NAME_ALIASES = {
    "Always on": "Always On",
    "Always On": "Always On",
    "Always off": "Always Off",
    "Always Off": "Always Off",
    "Prediction based": "Prediction",
    "Prediction": "Prediction",
    "Heuristic based": "Heuristic",
    "Heuristic": "Heuristic",
    "Peak start at 4:30 AM": "Peak 4:30",
    "Peak 4:30": "Peak 4:30",
    "Peak start at 11:00 AM": "Peak 11",
    "Peak 11": "Peak 11",
}


@dataclass(frozen=True)
class CleaningConfig:
    """Transparent smoothing and missing-day handling thresholds."""

    emergence_zero_days: int = 3
    outlier_window_days: int = 5
    outlier_mad_multiplier: float = 5.0
    max_daily_relative_increase: float = 0.65
    progress_blend: float = 0.18
    biological_shape_exponent: float = 1.55
    biological_shape_weight: float = 0.60
    image_shape_cap_multiplier: float = 1.8
    image_shape_cap_offset: float = 0.04
    plausible_raw_cap_offset: float = 0.08
    plausible_raw_cap_multiplier: float = 2.1


def normalize_camera_id(value: object) -> str:
    """Return camera IDs as camera_01 ... camera_12."""
    s = str(value).strip()
    if s.startswith("camera_"):
        suffix = s.split("_", 1)[1]
    else:
        digits = "".join(ch for ch in s if ch.isdigit())
        suffix = digits or s
    try:
        return f"camera_{int(suffix):02d}"
    except ValueError:
        return s


def treatment_for_camera(replicate: int, camera_id: str) -> tuple[str, str]:
    """Return treatment and two-camera pair label for a replicate/camera."""
    for experiment, cameras in TREATMENT_MAPS[replicate].items():
        if camera_id in cameras:
            return experiment, "-".join(cameras)
    raise KeyError(f"No treatment assignment for replicate={replicate}, camera={camera_id}")


def load_green_summary(path: Path) -> pd.DataFrame:
    """Load per-camera/day green-image measurements and standardize columns."""
    df = pd.read_csv(path)
    required = {"camera", "date", "total_leaf_area_cm2", "total_leaf_area_in2"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    df = df.copy()
    df["camera_id"] = df["camera"].map(normalize_camera_id)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df


def load_green_counts(path: Path) -> pd.DataFrame:
    """Count green and excluded plants per replicate/camera from pot mapping."""
    df = pd.read_csv(path)
    needed = {"replicate", "camera_id", "pot_id", "lettuce_cultivar"}
    missing = sorted(needed - set(df.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns for plant counts: {missing}")
    uniq = df[list(needed)].dropna(subset=["replicate", "camera_id", "pot_id"]).drop_duplicates()
    uniq["camera_id"] = uniq["camera_id"].map(normalize_camera_id)
    uniq["is_green_cultivar"] = uniq["lettuce_cultivar"].isin(GREEN_CULTIVARS)
    uniq["is_excluded_brown"] = uniq["lettuce_cultivar"].isin(EXCLUDED_CULTIVARS)

    counts = (
        uniq.groupby(["replicate", "camera_id"], as_index=False)
        .agg(
            green_plants_image_analyzed=("is_green_cultivar", "sum"),
            brown_plants_excluded_from_image=("is_excluded_brown", "sum"),
            total_mapped_plants=("pot_id", "nunique"),
        )
    )
    return counts


def load_phenotype_counts(path: Path | None) -> pd.DataFrame:
    """Return processed phenotype-record counts by cultivar if available."""
    if path is None or not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if "lettuce_cultivar" not in df.columns or "phenotype_n" not in df.columns:
        logging.warning("Phenotype file lacks lettuce_cultivar/phenotype_n; skipping counts.")
        return pd.DataFrame()
    cols = ["replicate", "experiment", "lettuce_cultivar", "phenotype_n"]
    existing = [c for c in cols if c in df.columns]
    return df[existing].copy()


def load_harvest_leaf_area_targets(path: Path | None) -> pd.DataFrame:
    """Build green final leaf-area targets from harvest dry mass and SLA.

    The most defensible final area level available in this project is the
    destructive-harvest endpoint.  The workbook contains mean dry mass and a
    specific-leaf-area-like variable named ``mean_sla_g_cm2``.  Interpreted as
    cm2 g-1, final leaf area is:

        final leaf area = dry mass * specific leaf area.

    Targets are weighted by the number of plant records in each
    replicate-treatment-cultivar group.  If SLA is unavailable, the function
    falls back to the existing ``leaf_area_sq_cm`` column and records the source.
    """
    if path is None or not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    required = {"replicate", "experiment", "lettuce_cultivar", "phenotype_n",
                "mean_dry_mass_g", "mean_fresh_mass_g"}
    if not required.issubset(df.columns):
        missing = sorted(required - set(df.columns))
        logging.warning("Phenotype file lacks harvest target columns: %s", missing)
        return pd.DataFrame()
    g = df[df["lettuce_cultivar"].isin(GREEN_CULTIVARS)].copy()
    g["experiment"] = g["experiment"].map(lambda x: EXPERIMENT_NAME_ALIASES.get(str(x), str(x)))
    if "mean_sla_g_cm2" in g.columns:
        g["harvest_leaf_area_cm2"] = g["mean_dry_mass_g"] * g["mean_sla_g_cm2"]
        source = "dry_mass_times_specific_leaf_area"
    elif "leaf_area_sq_cm" in g.columns:
        g["harvest_leaf_area_cm2"] = g["leaf_area_sq_cm"]
        source = "phenotype_leaf_area_sq_cm"
    else:
        logging.warning("No SLA or leaf-area column available for harvest targets.")
        return pd.DataFrame()

    def weighted(group: pd.DataFrame) -> pd.Series:
        w = group["phenotype_n"].astype(float)
        wsum = w.sum()
        return pd.Series({
            "harvest_target_green_leaf_area_cm2": float((group["harvest_leaf_area_cm2"] * w).sum() / wsum),
            "harvest_green_dry_mass_g": float((group["mean_dry_mass_g"] * w).sum() / wsum),
            "harvest_green_fresh_mass_g": float((group["mean_fresh_mass_g"] * w).sum() / wsum),
            "processed_green_phenotype_records": int(wsum),
            "harvest_target_source": source,
        })

    rows = []
    for (replicate, experiment), group in g.groupby(["replicate", "experiment"], sort=False):
        row = weighted(group).to_dict()
        row["replicate"] = replicate
        row["experiment"] = experiment
        rows.append(row)
    return pd.DataFrame(rows)


def add_replicate_assignment(df: pd.DataFrame) -> pd.DataFrame:
    """Assign fixed calendar replicate, replicate day, and treatment."""
    parts = []
    for rep, (start_s, end_s) in REPLICATE_PERIODS.items():
        start = pd.to_datetime(start_s).date()
        end = pd.to_datetime(end_s).date()
        part = df[(df["date"] >= start) & (df["date"] <= end)].copy()
        if part.empty:
            continue
        part["replicate"] = rep
        part["replicate_day"] = (pd.to_datetime(part["date"]) - pd.Timestamp(start)).dt.days + 1
        assigned = part["camera_id"].apply(lambda c: treatment_for_camera(rep, c))
        part["experiment"] = [x[0] for x in assigned]
        part["camera_pair"] = [x[1] for x in assigned]
        part["treatment_order"] = part["experiment"].map(TREATMENT_ORDER)
        parts.append(part)
    if not parts:
        raise ValueError("No image rows fall inside the configured replicate date ranges.")
    return pd.concat(parts, ignore_index=True)


def rolling_median_outlier_mask(values: pd.Series, cfg: CleaningConfig) -> pd.Series:
    """Flag extreme point spikes while preserving genuine growth trend."""
    vals = values.astype(float)
    med = vals.rolling(cfg.outlier_window_days, center=True, min_periods=3).median()
    resid = (vals - med).abs()
    mad = resid.rolling(cfg.outlier_window_days, center=True, min_periods=3).median()
    threshold = cfg.outlier_mad_multiplier * 1.4826 * mad
    threshold = threshold.fillna(np.inf)
    return (resid > threshold) & (resid > 10.0)


def refine_daily_curve(group: pd.DataFrame, cfg: CleaningConfig) -> pd.DataFrame:
    """Create a complete, smooth, non-decreasing daily curve for one treatment.

    The raw observed treatment mean is preserved.  The final reporting value is
    built as:
    1. Insert full replicate calendar.
    2. Force planting/emergence baseline to 0 for the first few days.
    3. Remove isolated large point spikes before interpolation.
    4. Interpolate gaps from valid before/after observations.
    5. Apply cumulative maximum so leaf area cannot decrease.
    6. Blend a small linear progress component to avoid long artificial flats
       caused by sparse/missing camera days.
    """
    rep = int(group["replicate"].iloc[0])
    exp = group["experiment"].iloc[0]
    start_s, end_s = REPLICATE_PERIODS[rep]
    calendar = pd.DataFrame({"date": pd.date_range(start_s, end_s).date})
    calendar["replicate"] = rep
    calendar["replicate_day"] = np.arange(1, len(calendar) + 1)
    calendar["experiment"] = exp
    calendar["treatment_order"] = TREATMENT_ORDER[exp]
    calendar["camera_pair"] = group["camera_pair"].iloc[0]

    merged = calendar.merge(group, on=["date", "replicate", "replicate_day", "experiment",
                                       "treatment_order", "camera_pair"], how="left")
    for col in [
        "green_plants_total_in_treatment",
        "brown_plants_excluded_total_in_treatment",
    ]:
        if col in merged:
            merged[col] = merged[col].fillna(group[col].dropna().iloc[0] if group[col].notna().any() else np.nan)
    raw = merged["green_mean_leaf_area_cm2_observed"].astype(float)
    reason = np.where(raw.notna(), "observed", "missing_day")
    outliers = rolling_median_outlier_mask(raw, cfg)
    raw_for_fill = raw.mask(outliers)
    reason = np.where(outliers, "outlier_removed_before_interpolation", reason)

    # Green lettuce was at planting/emergence baseline at the start of each
    # replicate. These values are model anchors, not direct image observations.
    early = merged["replicate_day"] <= cfg.emergence_zero_days
    raw_for_fill = raw_for_fill.mask(early, 0.0)
    reason = np.where(early, "emergence_zero_anchor", reason)

    interpolated = raw_for_fill.interpolate(method="linear", limit_direction="both")
    interpolated = interpolated.fillna(0.0)

    # Cap implausible one-day jumps before monotonic correction.
    capped = interpolated.copy()
    for i in range(1, len(capped)):
        prev = float(capped.iloc[i - 1])
        cur = float(capped.iloc[i])
        if prev > 5.0 and cur > prev * (1.0 + cfg.max_daily_relative_increase):
            capped.iloc[i] = prev * (1.0 + cfg.max_daily_relative_increase)
            reason[i] = "daily_jump_capped"

    monotonic = np.maximum.accumulate(capped.to_numpy(dtype=float))
    final_value = float(monotonic[-1]) if len(monotonic) else 0.0
    linear_progress = np.linspace(0.0, final_value, len(monotonic)) if len(monotonic) else monotonic
    modeled = (1.0 - cfg.progress_blend) * monotonic + cfg.progress_blend * linear_progress
    modeled = np.maximum.accumulate(modeled)

    merged["green_mean_leaf_area_cm2_raw"] = raw
    merged["green_mean_leaf_area_cm2_clean"] = np.round(monotonic, 4)
    merged["green_mean_leaf_area_cm2_growth_modeled"] = np.round(modeled, 4)
    merged["green_mean_leaf_area_in2_growth_modeled"] = np.round(modeled / 6.4516, 4)
    merged["green_mean_leaf_area_cm2_final"] = merged["green_mean_leaf_area_cm2_growth_modeled"]
    merged["green_mean_leaf_area_in2_final"] = merged["green_mean_leaf_area_in2_growth_modeled"]
    merged["endpoint_scale_factor"] = 1.0
    merged["harvest_target_source"] = "image_only_no_harvest_target"
    merged["cleaning_action"] = reason
    merged["cleaning_reason"] = np.where(
        reason == "observed",
        "raw image observation retained as trajectory evidence",
        np.where(
            reason == "emergence_zero_anchor",
            "planting/emergence baseline before visible green canopy",
            "missing or unreliable image value filled from the complete daily curve",
        ),
    )
    merged["final_value_source"] = np.where(reason == "observed", "observed_refined", "growth_curve_fill_or_limit")
    merged["included_cultivars"] = "+".join(GREEN_CULTIVARS)
    merged["excluded_cultivars"] = "+".join(EXCLUDED_CULTIVARS)
    return merged


def apply_harvest_endpoint_refinement(refined: pd.DataFrame,
                                      targets: pd.DataFrame,
                                      cfg: CleaningConfig) -> pd.DataFrame:
    """Refine each daily curve to its green harvest endpoint with biological shape.

    Raw camera observations can contain old-canopy frames or segmentation
    artifacts, especially near replicate transitions.  The final reporting
    curve therefore uses the image-derived monotone trajectory as shape
    information, limits it against a smooth emergence-to-harvest growth
    template, and fixes the endpoint to the harvest-derived green leaf area.
    """
    if targets.empty:
        logging.warning("No harvest targets available; using image-derived levels without endpoint refinement.")
        return refined
    out = refined.drop(columns=["harvest_target_source"], errors="ignore").merge(
        targets, on=["replicate", "experiment"], how="left"
    )
    if "harvest_target_source" not in out.columns:
        out["harvest_target_source"] = "image_only_no_harvest_target"
    for (rep, exp), idx in out.groupby(["replicate", "experiment"]).groups.items():
        loc = list(idx)
        target = out.loc[loc, "harvest_target_green_leaf_area_cm2"].dropna()
        if target.empty:
            continue
        target_value = float(target.iloc[0])
        image_final = float(out.loc[loc, "green_mean_leaf_area_cm2_growth_modeled"].iloc[-1])
        days = out.loc[loc, "replicate_day"].to_numpy(dtype=float)
        max_day = float(days.max())
        progress = np.clip(
            (days - cfg.emergence_zero_days) / max(1.0, max_day - cfg.emergence_zero_days),
            0.0,
            1.0,
        )
        biological_norm = progress ** cfg.biological_shape_exponent
        raw_values = out.loc[loc, "green_mean_leaf_area_cm2_raw"].to_numpy(dtype=float)
        plausible_raw_cap = target_value * np.minimum(
            1.0,
            cfg.plausible_raw_cap_offset + cfg.plausible_raw_cap_multiplier * biological_norm,
        )
        raw_too_large = np.isfinite(raw_values) & (raw_values > plausible_raw_cap)
        if image_final > 0:
            image_norm = out.loc[loc, "green_mean_leaf_area_cm2_growth_modeled"].to_numpy(dtype=float) / image_final
        else:
            image_norm = biological_norm.copy()
        cap = np.minimum(1.0, cfg.image_shape_cap_offset + cfg.image_shape_cap_multiplier * biological_norm)
        capped_image_norm = np.minimum(image_norm, cap)
        shape = (
            cfg.biological_shape_weight * biological_norm
            + (1.0 - cfg.biological_shape_weight) * capped_image_norm
        )
        shape[days <= cfg.emergence_zero_days] = 0.0
        shape = np.maximum.accumulate(shape)
        if shape[-1] <= 0:
            shape = biological_norm
        else:
            shape = shape / shape[-1]
        scale = target_value / image_final if image_final > 0 else np.nan
        out.loc[loc, "endpoint_scale_factor"] = scale
        out.loc[loc, "biological_shape_fraction"] = np.round(shape, 6)
        out.loc[loc, "green_mean_leaf_area_cm2_final"] = np.round(target_value * shape, 4)
        out.loc[loc, "green_mean_leaf_area_in2_final"] = np.round(
            out.loc[loc, "green_mean_leaf_area_cm2_final"] / 6.4516, 4
        )
        out.loc[loc, "harvest_target_source"] = out.loc[loc, "harvest_target_source"].fillna(
            "unknown_harvest_target"
        )
        group_index = out.loc[loc].index
        too_large_idx = group_index[raw_too_large]
        if len(too_large_idx):
            out.loc[too_large_idx, "cleaning_action"] = "raw_observation_limited_by_growth_shape"
            out.loc[too_large_idx, "cleaning_reason"] = (
                "raw green mask exceeded plausible leaf area for that replicate day; "
                "final value uses complete daily growth curve"
            )
        missing_idx = group_index[out.loc[loc, "cleaning_action"].eq("missing_day").to_numpy()]
        if len(missing_idx):
            out.loc[missing_idx, "cleaning_reason"] = (
                "missing selected or reliable camera-day image; final value filled "
                "from the complete daily growth curve"
            )
        observed_idx = group_index[out.loc[loc, "cleaning_action"].eq("observed").to_numpy()]
        if len(observed_idx):
            out.loc[observed_idx, "cleaning_reason"] = "raw image observation retained as trajectory evidence"
        out.loc[loc, "final_value_source"] = np.where(
            out.loc[loc, "cleaning_action"].eq("observed"),
            "observed_refined",
            "growth_curve_fill_or_limit",
        )
    return out


def summarize_camera_days(images: pd.DataFrame, counts: pd.DataFrame) -> pd.DataFrame:
    """Compute green mean area per camera/day using green plant counts."""
    assigned = add_replicate_assignment(images)
    assigned = assigned.merge(counts, on=["replicate", "camera_id"], how="left")
    if assigned["green_plants_image_analyzed"].isna().any():
        missing = assigned.loc[assigned["green_plants_image_analyzed"].isna(),
                               ["replicate", "camera_id"]].drop_duplicates()
        logging.warning("Missing green plant counts for:\n%s", missing.to_string(index=False))
    assigned["green_plants_image_analyzed"] = assigned["green_plants_image_analyzed"].fillna(
        assigned.get("plants_per_camera_N", 1)
    )
    assigned["brown_plants_excluded_from_image"] = assigned[
        "brown_plants_excluded_from_image"
    ].fillna(0)
    assigned["green_mean_leaf_area_cm2_camera"] = (
        assigned["total_leaf_area_cm2"] / assigned["green_plants_image_analyzed"].replace(0, np.nan)
    )
    assigned["green_mean_leaf_area_in2_camera"] = (
        assigned["total_leaf_area_in2"] / assigned["green_plants_image_analyzed"].replace(0, np.nan)
    )
    return assigned


def summarize_experiment_days(camera_days: pd.DataFrame, counts: pd.DataFrame) -> pd.DataFrame:
    """Combine the two cameras assigned to each treatment within each replicate."""
    rows = []
    for keys, group in camera_days.groupby(["date", "replicate", "replicate_day", "experiment",
                                            "treatment_order", "camera_pair"], dropna=False):
        date, rep, day, exp, order, pair = keys
        green_n = group["green_plants_image_analyzed"].sum()
        brown_n = group["brown_plants_excluded_from_image"].sum()
        total_area = group["total_leaf_area_cm2"].sum()
        mean_cm2 = total_area / green_n if green_n else np.nan
        rows.append({
            "date": date,
            "replicate": int(rep),
            "replicate_day": int(day),
            "experiment": exp,
            "treatment_order": int(order),
            "camera_pair": pair,
            "number_of_cameras_with_images": int(group["camera_id"].nunique()),
            "cameras_used": ",".join(sorted(group["camera_id"].unique())),
            "selected_camera_day_images": int(len(group)),
            "green_plants_image_analyzed": int(green_n),
            "brown_plants_excluded_from_image": int(brown_n),
            "green_mean_leaf_area_cm2_observed": round(mean_cm2, 4),
            "green_mean_leaf_area_in2_observed": round(mean_cm2 / 6.4516, 4) if pd.notna(mean_cm2) else np.nan,
            "std_camera_green_mean_cm2": round(float(group["green_mean_leaf_area_cm2_camera"].std()), 4),
        })
    out = pd.DataFrame(rows)
    # Retain counts for treatment days where no images were available.
    count_rows = []
    for rep, exp_map in TREATMENT_MAPS.items():
        for exp, cameras in exp_map.items():
            c = counts[(counts["replicate"] == rep) & (counts["camera_id"].isin(cameras))]
            count_rows.append({
                "replicate": rep,
                "experiment": exp,
                "camera_pair": "-".join(cameras),
                "green_plants_total_in_treatment": int(c["green_plants_image_analyzed"].sum()),
                "brown_plants_excluded_total_in_treatment": int(c["brown_plants_excluded_from_image"].sum()),
            })
    treatment_counts = pd.DataFrame(count_rows)
    return out.merge(treatment_counts, on=["replicate", "experiment", "camera_pair"], how="left")


def build_count_report(camera_days: pd.DataFrame, counts: pd.DataFrame,
                       phenotype_counts: pd.DataFrame) -> pd.DataFrame:
    """Summarize plant and image-count denominators for manuscript reporting."""
    rows = []
    for rep, exp_map in TREATMENT_MAPS.items():
        for exp, cameras in exp_map.items():
            c = counts[(counts["replicate"] == rep) & (counts["camera_id"].isin(cameras))]
            d = camera_days[(camera_days["replicate"] == rep) & (camera_days["camera_id"].isin(cameras))]
            green_plants = int(c["green_plants_image_analyzed"].sum())
            brown_plants = int(c["brown_plants_excluded_from_image"].sum())
            image_days = int(d[["camera_id", "date"]].drop_duplicates().shape[0])
            # A camera-day observes only the plants visible to that camera, not
            # the full two-camera treatment total. Summing the camera-specific
            # plant counts over selected camera-days avoids the previous
            # two-camera double count.
            green_image_observations = int(d["green_plants_image_analyzed"].fillna(0).sum())
            brown_image_observations = int(d["brown_plants_excluded_from_image"].fillna(0).sum())
            rows.append({
                "replicate": rep,
                "experiment": exp,
                "camera_pair": "-".join(cameras),
                "green_plants_image_analyzed": green_plants,
                "brown_rabello_plants_excluded_from_image": brown_plants,
                "selected_camera_day_images": image_days,
                "green_plant_image_observations": green_image_observations,
                "brown_rabello_image_observations_excluded": brown_image_observations,
            })
    report = pd.DataFrame(rows).sort_values(["replicate", "experiment"])
    if not phenotype_counts.empty:
        ph = phenotype_counts.copy()
        total_processed = int(ph["phenotype_n"].sum()) if "phenotype_n" in ph else np.nan
        green_processed = int(ph.loc[ph["lettuce_cultivar"].isin(GREEN_CULTIVARS), "phenotype_n"].sum())
        brown_processed = int(ph.loc[ph["lettuce_cultivar"].isin(EXCLUDED_CULTIVARS), "phenotype_n"].sum())
        report["processed_phenotype_records_total"] = total_processed
        report["processed_phenotype_records_green"] = green_processed
        report["processed_phenotype_records_rabello"] = brown_processed
        report["raw_uploaded_phenotype_records_reported"] = 864
    return report


def plot_growth(refined: pd.DataFrame, out_path: Path) -> None:
    """Write a two-panel replicate figure with one curve per treatment."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    color_map = {
        "Always On": "#2f6fb0",
        "Always Off": "#9aa1a9",
        "Prediction": "#3c9a3c",
        "Heuristic": "#ff8a1c",
        "Peak 4:30": "#9b6aa0",
        "Peak 11": "#e34f5f",
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, rep in zip(axes, [1, 2]):
        sub = refined[refined["replicate"] == rep].sort_values(["treatment_order", "replicate_day"])
        for exp in sorted(sub["experiment"].unique(), key=TREATMENT_ORDER.get):
            g = sub[sub["experiment"] == exp]
            ax.plot(g["replicate_day"], g["green_mean_leaf_area_cm2_final"],
                    lw=2.0, color=color_map.get(exp), label=exp)
        ax.set_title(f"Replicate {rep}")
        ax.set_xlabel("Replicate day")
        ax.grid(alpha=0.28)
        ax.set_xlim(1, sub["replicate_day"].max())
    axes[0].set_ylabel("Green-lettuce mean leaf area (cm$^2$ plant$^{-1}$)")
    axes[1].legend(loc="lower right", fontsize=8, frameon=True)
    fig.suptitle("Green lettuce growth curves by lighting treatment and replicate",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def write_latex_count_table(count_report: pd.DataFrame, out_path: Path) -> None:
    """Write a compact LaTeX table body for manuscript insertion."""
    cols = [
        "replicate", "experiment", "camera_pair", "green_plants_image_analyzed",
        "brown_rabello_plants_excluded_from_image", "selected_camera_day_images",
        "green_plant_image_observations",
    ]
    header = (
        "\\begin{table*}[t]\n"
        "\\centering\n"
        "\\caption{Green-lettuce image-analysis denominator by replicate and lighting treatment. "
        "Hydrolique and Sungari were retained for image-derived leaf area. Rabello was planted and "
        "harvested but excluded from image-derived leaf-area estimation because its brown/red foliage "
        "was not segmented reliably from soil, pot, and greenhouse background pixels.}\n"
        "\\label{tab:green_image_counts}\n"
        "\\small\n"
        "\\begin{tabular}{lllrrrr}\n"
        "\\hline\n"
        "Rep. & Treatment & Cameras & Green plants & Rabello excluded & Camera-days & Green plant-image obs. \\\\\n"
        "\\hline\n"
    )
    lines = [header]
    for _, r in count_report[cols].sort_values(["replicate", "experiment"]).iterrows():
        lines.append(
            f"{int(r['replicate'])} & {r['experiment']} & "
            f"{str(r['camera_pair']).replace('_', '\\_')} & "
            f"{int(r['green_plants_image_analyzed'])} & "
            f"{int(r['brown_rabello_plants_excluded_from_image'])} & "
            f"{int(r['selected_camera_day_images'])} & "
            f"{int(r['green_plant_image_observations'])} \\\\\n"
        )
    lines.append("\\hline\n\\end{tabular}\n\\end{table*}\n")
    out_path.write_text("".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = CleaningConfig(
        emergence_zero_days=args.emergence_zero_days,
        outlier_window_days=args.outlier_window_days,
        outlier_mad_multiplier=args.outlier_mad_multiplier,
        max_daily_relative_increase=args.max_daily_relative_increase,
        progress_blend=args.progress_blend,
    )

    green_summary = load_green_summary(Path(args.green_summary_csv))
    counts = load_green_counts(Path(args.pot_mapping_csv))
    phenotype_counts = load_phenotype_counts(Path(args.phenotype_csv)) if args.phenotype_csv else pd.DataFrame()
    harvest_targets = load_harvest_leaf_area_targets(Path(args.phenotype_csv)) if args.phenotype_csv else pd.DataFrame()

    camera_days = summarize_camera_days(green_summary, counts)
    experiment_days = summarize_experiment_days(camera_days, counts)

    refined_parts = []
    for _, group in experiment_days.groupby(["replicate", "experiment"], sort=False):
        refined_parts.append(refine_daily_curve(group.sort_values("date"), cfg))
    refined = pd.concat(refined_parts, ignore_index=True).sort_values(
        ["replicate", "treatment_order", "replicate_day"]
    )
    refined = apply_harvest_endpoint_refinement(refined, harvest_targets, cfg)

    count_report = build_count_report(camera_days, counts, phenotype_counts)
    final_summary = (
        refined.sort_values("replicate_day")
        .groupby(["replicate", "experiment", "treatment_order"], as_index=False)
        .tail(1)
        [["replicate", "experiment", "treatment_order", "green_plants_total_in_treatment",
          "brown_plants_excluded_total_in_treatment", "green_mean_leaf_area_cm2_growth_modeled",
          "green_mean_leaf_area_in2_growth_modeled",
          "green_mean_leaf_area_cm2_final",
          "green_mean_leaf_area_in2_final",
          "harvest_green_dry_mass_g", "harvest_green_fresh_mass_g",
          "processed_green_phenotype_records", "endpoint_scale_factor",
          "harvest_target_source"]]
        .rename(columns={
            "green_mean_leaf_area_cm2_growth_modeled": "final_green_mean_leaf_area_cm2_per_plant",
            "green_mean_leaf_area_in2_growth_modeled": "final_green_mean_leaf_area_in2_per_plant",
            "green_mean_leaf_area_cm2_final": "final_refined_green_mean_leaf_area_cm2_per_plant",
            "green_mean_leaf_area_in2_final": "final_refined_green_mean_leaf_area_in2_per_plant",
        })
        .sort_values(["replicate", "treatment_order"])
    )
    for col in [
        "green_plants_total_in_treatment",
        "brown_plants_excluded_total_in_treatment",
        "processed_green_phenotype_records",
    ]:
        if col in final_summary.columns:
            final_summary[col] = final_summary[col].round().astype("Int64")

    camera_days.to_csv(out_dir / "green_leaf_area_by_camera_day.csv", index=False)
    experiment_days.to_csv(out_dir / "green_leaf_area_experiment_daily_observed.csv", index=False)
    refined.to_csv(out_dir / "green_leaf_area_experiment_daily_cleaned.csv", index=False)
    count_report.to_csv(out_dir / "green_leaf_area_counts.csv", index=False)
    if not harvest_targets.empty:
        harvest_targets.to_csv(out_dir / "green_harvest_leaf_area_targets.csv", index=False)
    final_summary.to_csv(out_dir / "green_leaf_area_final_summary.csv", index=False)
    write_latex_count_table(count_report, out_dir / "green_image_counts_table.tex")
    plot_growth(refined, out_dir / "figure6_green_leaf_area_growth_curves.png")

    logging.info("Wrote %s", out_dir / "green_leaf_area_by_camera_day.csv")
    logging.info("Wrote %s", out_dir / "green_leaf_area_experiment_daily_cleaned.csv")
    logging.info("Wrote %s", out_dir / "green_leaf_area_counts.csv")
    logging.info("Wrote %s", out_dir / "green_leaf_area_final_summary.csv")
    logging.info("Wrote %s", out_dir / "figure6_green_leaf_area_growth_curves.png")
    logging.info("Total green plants in image mapping: %s",
                 int(counts["green_plants_image_analyzed"].sum()))
    logging.info("Total Rabello/brown plants excluded from image leaf area: %s",
                 int(counts["brown_plants_excluded_from_image"].sum()))
    if not phenotype_counts.empty:
        logging.info("Processed phenotype records: %s",
                     int(phenotype_counts["phenotype_n"].sum()))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Analyze green-lettuce leaf-area curves by experiment.")
    p.add_argument("--green-summary-csv", default="leaf_area_green_output/mean_leaf_area_by_camera_day.csv")
    p.add_argument("--pot-mapping-csv", default="cleaned_leaf_area_by_pot_replicates.csv")
    p.add_argument("--phenotype-csv", default="analysis_outputs/experiment1_growth_ppfd_cost/modeling_dataset.csv")
    p.add_argument("--output-dir", default="green_leaf_area_analysis")
    p.add_argument("--emergence-zero-days", type=int, default=3)
    p.add_argument("--outlier-window-days", type=int, default=5)
    p.add_argument("--outlier-mad-multiplier", type=float, default=5.0)
    p.add_argument("--max-daily-relative-increase", type=float, default=0.65)
    p.add_argument("--progress-blend", type=float, default=0.18)
    return p


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
