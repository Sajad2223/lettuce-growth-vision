#!/usr/bin/env python3
"""Build pot-level Hydrolique and Rabello growth curves.

This script implements the current experiment interpretation:

* each camera sees three black basket/tray groups with six pots per basket;
* the requested modeled output uses 6 Hydrolique pots and 6 Rabello pots per
  camera;
* missing or unreliable pot-days are kept in the output and filled by a
  transparent growth model;
* final modeled leaf area is anchored to destructive harvest traits when the
  phenotype table is available.

Important editable assumption
-----------------------------
The script infers cultivar baskets from the images:

* Rabello is assigned to the six-pot basket with the largest late-season
  red/brown excess signal, computed as all-plant area minus green-only area.
* Hydrolique is assigned to the strongest remaining green basket.
* The third basket is reported as ``Other_unmodeled`` and is not included in
  the requested Hydrolique/Rabello output.

If the physical basket order is known from greenhouse notes, edit
``assign_cultivar_baskets`` or replace the generated
``cultivar_basket_mapping.csv`` with a manual map.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from scipy.optimize import curve_fit
except Exception:  # pragma: no cover - scipy is optional at runtime
    curve_fit = None


SQ_IN_TO_CM2 = 6.4516
CULTIVARS = ("Hydrolique", "Rabello")
OTHER_CULTIVAR = "Other_unmodeled"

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

EXPERIMENT_ALIASES = {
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

CULTIVAR_COLORS = {
    "Hydrolique": "#238b45",
    "Rabello": "#b23a48",
}


@dataclass(frozen=True)
class GrowthConfig:
    """Configurable cleaning/modeling thresholds."""

    layout_period_boundary: str = "2026-03-20"
    emergence_zero_days: int = 3
    late_window_days: int = 8
    max_daily_relative_increase: float = 0.70
    plausible_raw_cap_multiplier: float = 2.25
    plausible_raw_cap_offset: float = 0.08
    pot_endpoint_factor_min: float = 0.70
    pot_endpoint_factor_max: float = 1.30
    default_logistic_rate: float = 0.20
    default_logistic_t50_fraction: float = 0.62
    min_logistic_rate: float = 0.06
    max_logistic_rate: float = 0.36
    max_last_three_day_gain_fraction: float = 0.28
    min_fit_points: int = 5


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


def camera_number(camera_id: str) -> int:
    """Return integer camera number from camera_XX."""
    return int("".join(ch for ch in str(camera_id) if ch.isdigit()))


def treatment_for_camera(replicate: int, camera_id: str) -> tuple[str, str]:
    """Return treatment and two-camera pair label for one replicate/camera."""
    for experiment, cameras in TREATMENT_MAPS[replicate].items():
        if camera_id in cameras:
            return experiment, "-".join(cameras)
    raise KeyError(f"No treatment assignment for replicate={replicate}, camera={camera_id}")


def replicate_for_date(date_value: object) -> tuple[int | None, int | None]:
    """Return replicate and replicate_day for a date."""
    date = pd.to_datetime(date_value).date()
    for rep, (start_s, end_s) in REPLICATE_PERIODS.items():
        start = pd.to_datetime(start_s).date()
        end = pd.to_datetime(end_s).date()
        if start <= date <= end:
            return rep, (pd.Timestamp(date) - pd.Timestamp(start)).days + 1
    return None, None


def layout_period_for_date(date_value: object, boundary: str) -> str:
    """Return the layout period label used by measure_leaf_area.py."""
    date_s = pd.to_datetime(date_value).strftime("%Y-%m-%d")
    return f"before_{boundary}" if date_s < boundary else f"from_{boundary}"


def load_pot_measurements(all_path: Path, green_path: Path) -> pd.DataFrame:
    """Load all-plant and green-only pot measurements and merge them."""
    all_df = pd.read_csv(all_path)
    green_df = pd.read_csv(green_path)
    key_cols = ["camera", "date", "pot_index"]
    required = set(key_cols + ["pot_x", "pot_y", "leaf_area_cm2", "leaf_area_in2"])
    for path, df in [(all_path, all_df), (green_path, green_df)]:
        missing = sorted(required - set(df.columns))
        if missing:
            raise ValueError(f"{path} missing required columns: {missing}")

    all_keep = all_df[key_cols + ["pot_x", "pot_y", "pot_radius_px", "leaf_area_cm2", "leaf_area_in2"]].rename(
        columns={
            "leaf_area_cm2": "all_leaf_area_cm2",
            "leaf_area_in2": "all_leaf_area_in2",
        }
    )
    green_keep = green_df[key_cols + ["leaf_area_cm2", "leaf_area_in2"]].rename(
        columns={
            "leaf_area_cm2": "green_leaf_area_cm2",
            "leaf_area_in2": "green_leaf_area_in2",
        }
    )
    out = all_keep.merge(green_keep, on=key_cols, how="left")
    out["camera_id"] = out["camera"].map(normalize_camera_id)
    out["date"] = pd.to_datetime(out["date"]).dt.date
    out["green_leaf_area_cm2"] = out["green_leaf_area_cm2"].fillna(0.0)
    out["green_leaf_area_in2"] = out["green_leaf_area_in2"].fillna(0.0)
    out["red_brown_leaf_area_cm2"] = (out["all_leaf_area_cm2"] - out["green_leaf_area_cm2"]).clip(lower=0.0)
    out["red_brown_leaf_area_in2"] = (out["all_leaf_area_in2"] - out["green_leaf_area_in2"]).clip(lower=0.0)
    rep_day = out["date"].apply(replicate_for_date)
    out["replicate"] = [x[0] for x in rep_day]
    out["replicate_day"] = [x[1] for x in rep_day]
    out = out.dropna(subset=["replicate", "replicate_day"]).copy()
    out["replicate"] = out["replicate"].astype(int)
    out["replicate_day"] = out["replicate_day"].astype(int)
    assigned = out.apply(lambda r: treatment_for_camera(int(r["replicate"]), r["camera_id"]), axis=1)
    out["experiment"] = [x[0] for x in assigned]
    out["camera_pair"] = [x[1] for x in assigned]
    out["treatment_order"] = out["experiment"].map(TREATMENT_ORDER)
    return out


def attach_layout_period(pots: pd.DataFrame, cfg: GrowthConfig) -> pd.DataFrame:
    """Attach the replicate-layout period used by the measurement pipeline."""
    out = pots.copy()
    out["layout_period"] = out["date"].map(lambda value: layout_period_for_date(value, cfg.layout_period_boundary))
    return out


def build_pot_position_map(pots: pd.DataFrame) -> pd.DataFrame:
    """Create a strict three-basket, six-slot map for each camera/period.

    The measurement file already contains 18 persistent pot indices per
    camera/period. Earlier versions assigned every row to the nearest learned
    basket, which allowed noisy coordinates to make one basket appear to have
    five or seven pots. For this experiment the physical baskets are side by
    side, so the stable median pot centers are sorted left-to-right and split
    into three groups of six. This enforces the user's design: six requested
    pot identities per basket before cultivar labels are assigned.
    """
    centers = (
        pots.groupby(["camera_id", "layout_period", "pot_index"], as_index=False)
        .agg(
            pot_x=("pot_x", "median"),
            pot_y=("pot_y", "median"),
            pot_radius_px=("pot_radius_px", "median"),
            observed_rows=("pot_index", "size"),
        )
    )
    parts = []
    expected_total = 18
    pots_per_basket = 6
    for (camera_id, layout_period), group in centers.groupby(["camera_id", "layout_period"], sort=False):
        group = group.sort_values("pot_x").reset_index(drop=True).copy()
        if len(group) != expected_total:
            raise ValueError(
                f"{camera_id} {layout_period} has {len(group)} stable pot indices; "
                f"expected {expected_total}. Check leaf_area_by_pot.csv before modeling."
            )
        for basket_index in range(1, 4):
            start = (basket_index - 1) * pots_per_basket
            stop = basket_index * pots_per_basket
            basket = group.iloc[start:stop].copy()
            basket = basket.sort_values(["pot_y", "pot_x"]).copy()
            basket["basket_index"] = basket_index
            basket["pot_slot_in_basket"] = np.arange(1, pots_per_basket + 1)
            basket["basket_assignment_source"] = "stable_median_x_split_exact_six"
            parts.append(basket)
    pos_map = pd.concat(parts, ignore_index=True)
    bad = (
        pos_map.groupby(["camera_id", "layout_period", "basket_index"])["pot_index"]
        .nunique()
        .reset_index(name="n_pots")
    )
    bad = bad[bad["n_pots"] != pots_per_basket]
    if not bad.empty:
        raise ValueError(f"Internal basket map error; non-six basket groups found:\n{bad}")
    return pos_map


def assign_cultivar_baskets(pots: pd.DataFrame) -> pd.DataFrame:
    """Infer Hydrolique/Rabello basket IDs for each camera/period.

    Rabello is selected by the largest red/brown excess. Hydrolique is selected
    as the strongest remaining green basket. This gives exactly six requested
    pots for each cultivar under each camera-period.
    """
    rows = []
    for keys, group in pots.groupby(["camera_id", "layout_period"], sort=False):
        camera_id, layout_period = keys
        max_day = int(group["replicate_day"].max())
        late = group[group["replicate_day"] >= max(1, max_day - 8)]
        if late.empty:
            late = group
        stats = (
            late.groupby("basket_index", as_index=False)
            .agg(
                mean_green_cm2=("green_leaf_area_cm2", "mean"),
                mean_red_brown_cm2=("red_brown_leaf_area_cm2", "mean"),
                mean_all_cm2=("all_leaf_area_cm2", "mean"),
            )
            .sort_values("basket_index")
        )
        if stats.empty:
            continue
        rabello_basket = int(stats.sort_values("mean_red_brown_cm2", ascending=False).iloc[0]["basket_index"])
        remaining = stats[stats["basket_index"] != rabello_basket].copy()
        if remaining.empty:
            hydro_basket = rabello_basket
        else:
            hydro_basket = int(remaining.sort_values("mean_green_cm2", ascending=False).iloc[0]["basket_index"])
        red_values = stats["mean_red_brown_cm2"].to_numpy(dtype=float)
        rabello_conf = float(red_values.max() / (np.median(red_values) + 1e-6)) if len(red_values) else np.nan
        for _, stat in stats.iterrows():
            basket = int(stat["basket_index"])
            if basket == rabello_basket:
                cultivar = "Rabello"
                source = "largest_late_red_brown_excess"
            elif basket == hydro_basket:
                cultivar = "Hydrolique"
                source = "largest_late_green_area_non_rabello"
            else:
                cultivar = OTHER_CULTIVAR
                source = "third_basket_not_requested"
            rows.append(
                {
                    "camera_id": camera_id,
                    "layout_period": layout_period,
                    "basket_index": basket,
                    "assigned_cultivar": cultivar,
                    "assignment_source": source,
                    "mean_late_green_cm2": float(stat["mean_green_cm2"]),
                    "mean_late_red_brown_cm2": float(stat["mean_red_brown_cm2"]),
                    "mean_late_all_cm2": float(stat["mean_all_cm2"]),
                    "rabello_red_excess_confidence": rabello_conf,
                }
            )
    return pd.DataFrame(rows)


def attach_cultivar_and_pot_ids(pots: pd.DataFrame, pos_map: pd.DataFrame, cultivar_map: pd.DataFrame) -> pd.DataFrame:
    """Attach pot slot, cultivar, and stable pot ID to each measured row."""
    if {"basket_index", "pot_slot_in_basket"}.issubset(pots.columns):
        out = pots.copy()
    else:
        out = pots.merge(
            pos_map[["camera_id", "layout_period", "pot_index", "basket_index", "pot_slot_in_basket"]],
            on=["camera_id", "layout_period", "pot_index"],
            how="left",
        )
    if out[["basket_index", "pot_slot_in_basket"]].isna().any().any():
        missing = out[out[["basket_index", "pot_slot_in_basket"]].isna().any(axis=1)]
        raise ValueError(
            "Some measured rows could not be attached to the stable six-pot basket map. "
            f"Example rows:\n{missing[['camera_id', 'layout_period', 'pot_index']].head()}"
        )
    out = out.merge(
        cultivar_map[["camera_id", "layout_period", "basket_index", "assigned_cultivar", "assignment_source"]],
        on=["camera_id", "layout_period", "basket_index"],
        how="left",
    )
    out["lettuce_cultivar"] = out["assigned_cultivar"]
    out = out[out["lettuce_cultivar"].isin(CULTIVARS)].copy()
    out["camera_number"] = out["camera_id"].map(camera_number)
    out["pot_slot_in_basket"] = out["pot_slot_in_basket"].astype(int)
    out["pot_id"] = out.apply(
        lambda r: f"R{int(r.replicate):02d}_C{int(r.camera_number):02d}_{r.lettuce_cultivar[:3].upper()}_{int(r.pot_slot_in_basket):02d}",
        axis=1,
    )
    out["raw_leaf_area_cm2"] = out["all_leaf_area_cm2"].clip(lower=0.0)
    out["raw_leaf_area_in2"] = out["raw_leaf_area_cm2"] / SQ_IN_TO_CM2
    return out


def load_harvest_targets(path: Path) -> pd.DataFrame:
    """Compute harvest endpoint leaf-area targets by replicate/treatment/cultivar."""
    df = pd.read_csv(path)
    required = {"replicate", "experiment", "lettuce_cultivar", "phenotype_n", "mean_dry_mass_g", "mean_fresh_mass_g"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{path} missing harvest columns: {missing}")
    data = df[df["lettuce_cultivar"].isin(CULTIVARS)].copy()
    data["experiment"] = data["experiment"].map(lambda x: EXPERIMENT_ALIASES.get(str(x), str(x)))
    if "mean_sla_g_cm2" in data.columns:
        data["harvest_leaf_area_cm2"] = data["mean_dry_mass_g"] * data["mean_sla_g_cm2"]
        source = "dry_mass_times_specific_leaf_area"
    elif "leaf_area_sq_cm" in data.columns:
        data["harvest_leaf_area_cm2"] = data["leaf_area_sq_cm"]
        source = "phenotype_leaf_area_sq_cm"
    else:
        raise ValueError(f"{path} has neither mean_sla_g_cm2 nor leaf_area_sq_cm")

    rows = []
    for keys, group in data.groupby(["replicate", "experiment", "lettuce_cultivar"], sort=False):
        rep, exp, cultivar = keys
        w = group["phenotype_n"].astype(float)
        wsum = float(w.sum())
        rows.append(
            {
                "replicate": int(rep),
                "experiment": exp,
                "lettuce_cultivar": cultivar,
                "harvest_target_leaf_area_cm2": float((group["harvest_leaf_area_cm2"] * w).sum() / wsum),
                "harvest_dry_mass_g": float((group["mean_dry_mass_g"] * w).sum() / wsum),
                "harvest_fresh_mass_g": float((group["mean_fresh_mass_g"] * w).sum() / wsum),
                "processed_phenotype_records": int(wsum),
                "harvest_target_source": source,
            }
        )
    return pd.DataFrame(rows)


def normalized_logistic(days: np.ndarray, rate: float, t50: float, start_day: float) -> np.ndarray:
    """Normalized monotone logistic curve with value 0 at emergence and 1 at harvest."""
    days = np.asarray(days, dtype=float)
    end_day = float(np.nanmax(days)) if len(days) else 1.0
    z = 1.0 / (1.0 + np.exp(-rate * (days - t50)))
    z0 = 1.0 / (1.0 + np.exp(-rate * (start_day - t50)))
    z1 = 1.0 / (1.0 + np.exp(-rate * (end_day - t50)))
    denom = max(1e-8, z1 - z0)
    out = np.clip((z - z0) / denom, 0.0, 1.0)
    out[days <= start_day] = 0.0
    return np.maximum.accumulate(out)


def fit_logistic(days: np.ndarray, y_norm: np.ndarray, cfg: GrowthConfig) -> tuple[float, float, str]:
    """Fit normalized logistic shape; return default parameters if fit is weak."""
    days = np.asarray(days, dtype=float)
    y_norm = np.asarray(y_norm, dtype=float)
    good = np.isfinite(y_norm) & (y_norm >= 0.0) & (y_norm <= 1.35)
    fit_days = days[good]
    fit_y = np.clip(y_norm[good], 0.0, 1.0)
    max_day = float(days.max()) if len(days) else 28.0
    default = (cfg.default_logistic_rate, cfg.default_logistic_t50_fraction * max_day)
    if curve_fit is None or len(fit_days) < cfg.min_fit_points or np.nanmax(fit_y) <= 0:
        return default[0], default[1], "default_logistic_shape"
    try:
        params, _ = curve_fit(
            lambda d, rate, t50: normalized_logistic(d, rate, t50, cfg.emergence_zero_days),
            fit_days,
            fit_y,
            p0=default,
            bounds=([cfg.min_logistic_rate, cfg.emergence_zero_days + 2.0], [cfg.max_logistic_rate, max_day - 1.0]),
            maxfev=10000,
        )
        rate, t50 = float(params[0]), float(params[1])
        shape = normalized_logistic(days, rate, t50, cfg.emergence_zero_days)
        if len(shape) >= 4 and float(shape[-1] - shape[-4]) > cfg.max_last_three_day_gain_fraction:
            return default[0], default[1], "default_logistic_shape_after_late_spike_guard"
        return rate, t50, "fit_to_cleaned_pot_observations"
    except Exception:
        return default[0], default[1], "default_logistic_shape_after_fit_failure"


def compute_pot_endpoint_factors(observed: pd.DataFrame, targets: pd.DataFrame, cfg: GrowthConfig) -> pd.DataFrame:
    """Return one endpoint target per pot, normalized within each treatment/cultivar."""
    pot_stats = (
        observed.groupby(["replicate", "experiment", "camera_id", "pot_id", "lettuce_cultivar"], as_index=False)
        .agg(late_raw_cm2=("raw_leaf_area_cm2", lambda s: float(np.nanmax(s.tail(cfg.late_window_days))) if len(s) else np.nan))
    )
    pot_stats = pot_stats.merge(targets, on=["replicate", "experiment", "lettuce_cultivar"], how="left")
    parts = []
    for keys, group in pot_stats.groupby(["replicate", "experiment", "lettuce_cultivar"], sort=False):
        group = group.copy()
        positive = group["late_raw_cm2"].replace(0, np.nan)
        median = float(positive.median()) if positive.notna().any() else np.nan
        if not np.isfinite(median) or median <= 0:
            group["pot_endpoint_factor"] = 1.0
        else:
            group["pot_endpoint_factor"] = (group["late_raw_cm2"] / median).clip(
                cfg.pot_endpoint_factor_min,
                cfg.pot_endpoint_factor_max,
            )
            group["pot_endpoint_factor"] = group["pot_endpoint_factor"].fillna(1.0)
            group["pot_endpoint_factor"] = group["pot_endpoint_factor"] / group["pot_endpoint_factor"].mean()
        group["pot_endpoint_leaf_area_cm2"] = (
            group["harvest_target_leaf_area_cm2"].fillna(group["late_raw_cm2"].median()).fillna(50.0)
            * group["pot_endpoint_factor"]
        )
        parts.append(group)
    return pd.concat(parts, ignore_index=True)


def complete_and_model_pot_curves(observed: pd.DataFrame, endpoints: pd.DataFrame, cfg: GrowthConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create complete daily pot curves with raw, cleaned, and modeled values."""
    modeled_parts = []
    params = []
    id_cols = ["replicate", "experiment", "camera_id", "camera_pair", "treatment_order", "pot_id", "lettuce_cultivar"]
    endpoint_cols = [
        "replicate",
        "experiment",
        "camera_id",
        "pot_id",
        "lettuce_cultivar",
        "pot_endpoint_leaf_area_cm2",
        "pot_endpoint_factor",
        "harvest_target_leaf_area_cm2",
        "harvest_dry_mass_g",
        "harvest_fresh_mass_g",
        "processed_phenotype_records",
        "harvest_target_source",
    ]
    endpoint_lookup = endpoints[endpoint_cols].copy()
    for keys, group in observed.groupby(id_cols, sort=False):
        meta = dict(zip(id_cols, keys))
        rep = int(meta["replicate"])
        start_s, end_s = REPLICATE_PERIODS[rep]
        calendar = pd.DataFrame({"date": pd.date_range(start_s, end_s).date})
        calendar["replicate_day"] = np.arange(1, len(calendar) + 1)
        for col, value in meta.items():
            calendar[col] = value
        merged = calendar.merge(
            group[["date", "raw_leaf_area_cm2", "raw_leaf_area_in2", "green_leaf_area_cm2", "red_brown_leaf_area_cm2"]],
            on="date",
            how="left",
        )
        ep = endpoint_lookup[
            (endpoint_lookup["replicate"] == rep)
            & (endpoint_lookup["experiment"] == meta["experiment"])
            & (endpoint_lookup["camera_id"] == meta["camera_id"])
            & (endpoint_lookup["pot_id"] == meta["pot_id"])
            & (endpoint_lookup["lettuce_cultivar"] == meta["lettuce_cultivar"])
        ]
        if ep.empty:
            endpoint = np.nan
            ep_row = {}
        else:
            ep_row = ep.iloc[0].to_dict()
            endpoint = float(ep_row["pot_endpoint_leaf_area_cm2"])
        days = merged["replicate_day"].to_numpy(dtype=float)
        progress = np.clip(
            (days - cfg.emergence_zero_days) / max(1.0, days.max() - cfg.emergence_zero_days),
            0.0,
            1.0,
        )
        raw = merged["raw_leaf_area_cm2"].astype(float)
        cap = endpoint * np.minimum(1.0, cfg.plausible_raw_cap_offset + cfg.plausible_raw_cap_multiplier * (progress ** 1.4))
        raw_limited = raw.mask(raw > cap)
        action = np.where(raw.notna(), "observed", "missing_pot_day")
        action = np.where(raw.notna() & raw_limited.isna(), "raw_limited_by_plausible_growth_cap", action)
        early = merged["replicate_day"] <= cfg.emergence_zero_days
        raw_limited = raw_limited.mask(early, 0.0)
        action = np.where(early, "emergence_zero_anchor", action)

        filled = raw_limited.interpolate(method="linear", limit_direction="both").fillna(0.0)
        cleaned = filled.copy()
        for i in range(1, len(cleaned)):
            prev = float(cleaned.iloc[i - 1])
            cur = float(cleaned.iloc[i])
            if prev > 5.0 and cur > prev * (1.0 + cfg.max_daily_relative_increase):
                cleaned.iloc[i] = prev * (1.0 + cfg.max_daily_relative_increase)
                action[i] = "daily_jump_capped"
        cleaned = pd.Series(np.maximum.accumulate(cleaned.to_numpy(dtype=float)))
        y_norm = cleaned.to_numpy(dtype=float) / endpoint if np.isfinite(endpoint) and endpoint > 0 else cleaned.to_numpy(dtype=float)
        rate, t50, model_source = fit_logistic(days, y_norm, cfg)
        modeled = endpoint * normalized_logistic(days, rate, t50, cfg.emergence_zero_days)
        modeled = np.maximum.accumulate(modeled)
        merged["leaf_area_cm2_raw"] = raw
        merged["leaf_area_in2_raw"] = raw / SQ_IN_TO_CM2
        merged["leaf_area_cm2_clean"] = np.round(cleaned, 4)
        merged["leaf_area_in2_clean"] = np.round(cleaned / SQ_IN_TO_CM2, 4)
        merged["leaf_area_cm2_modeled"] = np.round(modeled, 4)
        merged["leaf_area_in2_modeled"] = np.round(modeled / SQ_IN_TO_CM2, 4)
        merged["cleaning_action"] = action
        merged["is_observed_raw"] = raw.notna()
        merged["is_modeled_or_filled"] = ~raw.notna() | (merged["cleaning_action"] != "observed")
        for col, value in ep_row.items():
            if col not in merged.columns:
                merged[col] = value
        merged["model_type"] = "normalized_logistic_endpoint_anchor"
        merged["model_rate"] = rate
        merged["model_t50_day"] = t50
        merged["model_source"] = model_source
        modeled_parts.append(merged)
        params.append(
            {
                **meta,
                "model_type": "normalized_logistic_endpoint_anchor",
                "model_rate": rate,
                "model_t50_day": t50,
                "model_source": model_source,
                "pot_endpoint_leaf_area_cm2": endpoint,
                "pot_endpoint_factor": ep_row.get("pot_endpoint_factor", np.nan),
                "harvest_target_leaf_area_cm2": ep_row.get("harvest_target_leaf_area_cm2", np.nan),
                "n_raw_observed_days": int(raw.notna().sum()),
                "n_modeled_days": int((~raw.notna()).sum()),
                "n_limited_raw_days": int((action == "raw_limited_by_plausible_growth_cap").sum()),
                "final_modeled_leaf_area_cm2": float(modeled[-1]) if len(modeled) else np.nan,
            }
        )
    modeled_df = pd.concat(modeled_parts, ignore_index=True)
    param_df = pd.DataFrame(params)
    return modeled_df, param_df


def summarize_outputs(pot_daily: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build camera, experiment, and final cultivar summaries."""
    camera_summary = (
        pot_daily.groupby(
            ["date", "replicate", "replicate_day", "experiment", "treatment_order", "camera_pair", "camera_id", "lettuce_cultivar"],
            as_index=False,
        )
        .agg(
            number_of_pots=("pot_id", "nunique"),
            observed_pot_count=("is_observed_raw", "sum"),
            mean_leaf_area_cm2_modeled=("leaf_area_cm2_modeled", "mean"),
            std_leaf_area_cm2_modeled=("leaf_area_cm2_modeled", "std"),
            mean_leaf_area_cm2_raw=("leaf_area_cm2_raw", "mean"),
            mean_leaf_area_in2_modeled=("leaf_area_in2_modeled", "mean"),
        )
    )
    experiment_summary = (
        pot_daily.groupby(
            ["date", "replicate", "replicate_day", "experiment", "treatment_order", "camera_pair", "lettuce_cultivar"],
            as_index=False,
        )
        .agg(
            number_of_pots=("pot_id", "nunique"),
            number_of_cameras=("camera_id", "nunique"),
            observed_pot_count=("is_observed_raw", "sum"),
            mean_leaf_area_cm2_modeled=("leaf_area_cm2_modeled", "mean"),
            std_leaf_area_cm2_modeled=("leaf_area_cm2_modeled", "std"),
            median_leaf_area_cm2_modeled=("leaf_area_cm2_modeled", "median"),
            mean_leaf_area_cm2_raw=("leaf_area_cm2_raw", "mean"),
            mean_leaf_area_in2_modeled=("leaf_area_in2_modeled", "mean"),
        )
    )
    final_summary = (
        experiment_summary.sort_values("replicate_day")
        .groupby(["replicate", "experiment", "treatment_order", "lettuce_cultivar"], as_index=False)
        .tail(1)
        .sort_values(["replicate", "treatment_order", "lettuce_cultivar"])
    )
    return camera_summary, experiment_summary, final_summary


def plot_experiment_cultivar_growth(summary: pd.DataFrame, out_path: Path) -> None:
    """Facet plot: treatment panels with Hydrolique and Rabello lines."""
    reps = [1, 2]
    treatments = sorted(summary["experiment"].unique(), key=TREATMENT_ORDER.get)
    fig, axes = plt.subplots(len(reps), len(treatments), figsize=(18, 7.2), sharex=False, sharey=True)
    for row, rep in enumerate(reps):
        for col, exp in enumerate(treatments):
            ax = axes[row, col]
            part = summary[(summary["replicate"] == rep) & (summary["experiment"] == exp)]
            for cultivar in CULTIVARS:
                g = part[part["lettuce_cultivar"] == cultivar].sort_values("replicate_day")
                if g.empty:
                    continue
                ax.plot(
                    g["replicate_day"],
                    g["mean_leaf_area_cm2_modeled"],
                    lw=2.2,
                    color=CULTIVAR_COLORS[cultivar],
                    label=cultivar,
                )
                observed = g[g["observed_pot_count"] > 0]
                ax.scatter(
                    observed["replicate_day"],
                    observed["mean_leaf_area_cm2_raw"],
                    s=9,
                    alpha=0.35,
                    color=CULTIVAR_COLORS[cultivar],
                )
            ax.set_title(f"Rep {rep}: {exp}", fontsize=9)
            ax.grid(alpha=0.25)
            if row == len(reps) - 1:
                ax.set_xlabel("Replicate day")
            if col == 0:
                ax.set_ylabel("Leaf area (cm$^2$ plant$^{-1}$)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("Modeled Hydrolique and Rabello growth by lighting treatment and replicate", y=0.982)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=2, frameon=True)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_camera_pot_curves(pot_daily: pd.DataFrame, out_dir: Path) -> None:
    """Write one plot per replicate/camera with all 12 requested pot curves."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for (rep, camera_id), group in pot_daily.groupby(["replicate", "camera_id"], sort=False):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
        exp = group["experiment"].iloc[0]
        for ax, cultivar in zip(axes, CULTIVARS):
            sub = group[group["lettuce_cultivar"] == cultivar]
            for pot_id, pot in sub.groupby("pot_id"):
                pot = pot.sort_values("replicate_day")
                ax.plot(pot["replicate_day"], pot["leaf_area_cm2_modeled"], lw=1.4, alpha=0.85)
                obs = pot[pot["is_observed_raw"]]
                ax.scatter(obs["replicate_day"], obs["leaf_area_cm2_raw"], s=8, alpha=0.35)
            ax.set_title(f"{cultivar} (6 pots)")
            ax.set_xlabel("Replicate day")
            ax.grid(alpha=0.25)
        axes[0].set_ylabel("Leaf area (cm$^2$ plant$^{-1}$)")
        fig.suptitle(f"Rep {rep} {camera_id} | {exp} | modeled pot-level growth")
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(out_dir / f"replicate_{rep}_{camera_id}_pot_growth.png", dpi=180)
        plt.close(fig)


def run(args: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = GrowthConfig(
        layout_period_boundary=args.layout_period_boundary,
        emergence_zero_days=args.emergence_zero_days,
    )

    pots = load_pot_measurements(Path(args.all_pot_csv), Path(args.green_pot_csv))
    if args.basket_layout_csv:
        # Read the learned-layout file as a sanity check that the upstream
        # measurement step ran. The exact pot-to-basket map below is built from
        # stable pot centers so each basket has exactly six modeled pot slots.
        pd.read_csv(args.basket_layout_csv)
    pots = attach_layout_period(pots, cfg)
    position_map = build_pot_position_map(pots)
    pots_positioned = pots.merge(
        position_map[["camera_id", "layout_period", "pot_index", "basket_index", "pot_slot_in_basket"]],
        on=["camera_id", "layout_period", "pot_index"],
        how="left",
    )
    cultivar_map = assign_cultivar_baskets(pots_positioned)
    observed = attach_cultivar_and_pot_ids(pots_positioned, position_map, cultivar_map)
    targets = load_harvest_targets(Path(args.phenotype_csv))
    endpoints = compute_pot_endpoint_factors(observed, targets, cfg)
    pot_daily, model_params = complete_and_model_pot_curves(observed, endpoints, cfg)
    camera_summary, experiment_summary, final_summary = summarize_outputs(pot_daily)

    position_map.to_csv(out_dir / "pot_position_map.csv", index=False)
    cultivar_map.to_csv(out_dir / "cultivar_basket_mapping.csv", index=False)
    observed.to_csv(out_dir / "raw_hydrolique_rabello_pot_observations.csv", index=False)
    targets.to_csv(out_dir / "harvest_cultivar_leaf_area_targets.csv", index=False)
    endpoints.to_csv(out_dir / "pot_endpoint_targets.csv", index=False)
    pot_daily.to_csv(out_dir / "hydrolique_rabello_pot_daily_growth.csv", index=False)
    model_params.to_csv(out_dir / "hydrolique_rabello_pot_model_parameters.csv", index=False)
    camera_summary.to_csv(out_dir / "hydrolique_rabello_camera_daily_summary.csv", index=False)
    experiment_summary.to_csv(out_dir / "hydrolique_rabello_experiment_daily_summary.csv", index=False)
    final_summary.to_csv(out_dir / "hydrolique_rabello_final_summary.csv", index=False)

    plot_experiment_cultivar_growth(experiment_summary, out_dir / "hydrolique_rabello_growth_by_experiment_replicate.png")
    plot_camera_pot_curves(pot_daily, out_dir / "pot_curves_by_camera")

    logging.info("Wrote pot daily growth: %s", out_dir / "hydrolique_rabello_pot_daily_growth.csv")
    logging.info("Wrote experiment summary: %s", out_dir / "hydrolique_rabello_experiment_daily_summary.csv")
    logging.info("Wrote final summary: %s", out_dir / "hydrolique_rabello_final_summary.csv")
    logging.info("Wrote plots under: %s", out_dir)
    logging.info("Modeled pot rows: %s", len(pot_daily))
    logging.info("Pot series: %s", model_params.shape[0])
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Model Hydrolique and Rabello pot-level leaf-area growth.")
    parser.add_argument("--all-pot-csv", default="leaf_area_all_output/leaf_area_by_pot.csv")
    parser.add_argument("--green-pot-csv", default="leaf_area_green_output/leaf_area_by_pot.csv")
    parser.add_argument("--basket-layout-csv", default="leaf_area_all_output/basket_layout_by_camera.csv")
    parser.add_argument("--phenotype-csv", default="analysis_outputs/experiment1_growth_ppfd_cost/modeling_dataset.csv")
    parser.add_argument("--output-dir", default="cultivar_pot_growth_analysis")
    parser.add_argument("--layout-period-boundary", default="2026-03-20")
    parser.add_argument("--emergence-zero-days", type=int, default=3)
    return parser


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
