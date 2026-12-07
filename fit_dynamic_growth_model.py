#!/usr/bin/env python3
"""Fit a daily dynamic light-to-growth model for the lettuce experiment.

This script turns the merged greenhouse lighting, image-derived growth, and
harvest phenotype tables into an analysis-ready dynamic model.  The model is
intended for manuscript figures and for auditing whether daily PPFD/DLI records
can reproduce the observed growth trajectories.

The model is deliberately interpretable:

    L[g,t+1] = K[g] * exp(log(L[g,t] / K[g]) * exp(-r[g,t]))

where L is mean leaf area, K is a group-specific harvest-supported carrying
leaf-area endpoint, and r[g,t] is a non-negative daily growth-rate term driven
by age, DLI, cumulative DLI, PPFD, cap fraction, treatment, cultivar, and
replicate indicators.  The update is a light-forced Gompertz growth law.  It
starts at a common near-zero emergence state and cannot decrease, which matches
the biological expectation that lettuce canopy area should not shrink in this
cleaned treatment-level dataset.

The final harvest dry/fresh mass columns are used as independent endpoint checks
through an allometric conversion from predicted final leaf area to biomass.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

MPL_CACHE = Path(__file__).resolve().parent / "tmp" / "matplotlib"
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(__file__).resolve().parent / "tmp"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares


ROOT = Path(__file__).resolve().parent
DEFAULT_ANALYSIS_DIR = ROOT / "analysis_outputs" / "experiment1_growth_ppfd_cost"
DEFAULT_MANUSCRIPT_DIR = DEFAULT_ANALYSIS_DIR / "manuscript_smart_agricultural_technology"
DEFAULT_OUTPUT_DIR = DEFAULT_ANALYSIS_DIR / "dynamic_growth_model"

GROUP_COLS = ["replicate", "experiment", "lettuce_cultivar"]
DISPLAY_ORDER = [
    "Always on",
    "Peak start at 4:30 AM",
    "Prediction based",
    "Peak start at 11:00 AM",
    "Heuristic based",
    "Always off",
]
DISPLAY_LABELS = {
    "Always on": "Always On",
    "Always off": "Always Off",
    "Prediction based": "Prediction",
    "Heuristic based": "Heuristic",
    "Peak start at 4:30 AM": "Peak 4:30",
    "Peak start at 11:00 AM": "Peak 11",
}
TREATMENT_COLORS = {
    "Always on": "#4C78A8",
    "Always off": "#9EA3A8",
    "Prediction based": "#59A14F",
    "Heuristic based": "#F28E2B",
    "Peak start at 4:30 AM": "#B07AA1",
    "Peak start at 11:00 AM": "#E15759",
}
BASE_RATE_FEATURES = [
    "log_day",
    "daily_dli_sat",
    "cumulative_dli_sat",
    "mean_ppfd_sat",
    "max_ppfd_sat",
    "fraction_time_at_ppfd_cap",
]
NONLINEAR_RATE_INTERACTIONS = [
    ("log_day", "daily_dli_sat"),
    ("log_day", "cumulative_dli_sat"),
    ("log_day", "fraction_time_at_ppfd_cap"),
    ("daily_dli_sat", "cumulative_dli_sat"),
    ("daily_dli_sat", "fraction_time_at_ppfd_cap"),
    ("cumulative_dli_sat", "fraction_time_at_ppfd_cap"),
    ("mean_ppfd_sat", "max_ppfd_sat"),
    ("mean_ppfd_sat", "fraction_time_at_ppfd_cap"),
    ("max_ppfd_sat", "fraction_time_at_ppfd_cap"),
]
AFFINE_MODEL_NAME = "Gompertz affine-rate"
NONLINEAR_BASIS_MODEL_NAME = "Gompertz nonlinear-basis-rate"


@dataclass
class DynamicGrowthConfig:
    """Configuration values for the dynamic growth model."""

    analysis_dir: Path = DEFAULT_ANALYSIS_DIR
    growth_csv: Path | None = None
    daily_ppfd_csv: Path | None = None
    harvest_csv: Path | None = None
    output_dir: Path = DEFAULT_OUTPUT_DIR
    emergence_zero_days: int = 3
    min_initial_leaf_area_cm2: float = 0.05
    initial_leaf_area_fraction: float = 0.001
    dli_half_saturation: float = 12.0
    cumulative_dli_half_saturation: float = 350.0
    ppfd_half_saturation: float = 300.0
    max_daily_gompertz_rate: float = 1.20
    coefficient_l2_weight: float = 0.015
    max_nfev: int = 3000
    save_series_plots: bool = True


def setup_logging(verbose: bool = False) -> None:
    """Configure console logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")


def slug(value: str) -> str:
    """Convert a feature level to a simple stable column suffix."""
    return (
        str(value)
        .lower()
        .replace(":", "")
        .replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
    )


def numeric(series: pd.Series) -> pd.Series:
    """Convert a Series to numeric values with invalid entries as NaN."""
    return pd.to_numeric(series, errors="coerce")


def choose_existing_column(df: pd.DataFrame, candidates: Iterable[str]) -> str | None:
    """Return the first candidate column present in a dataframe."""
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
    return None


def default_growth_csv(analysis_dir: Path) -> Path:
    """Return the preferred daily growth file."""
    calibrated = analysis_dir / "manuscript_smart_agricultural_technology" / "harvest_calibrated_growth_timeseries.csv"
    if calibrated.exists():
        return calibrated
    merged = analysis_dir / "master_growth_ppfd_cost_merged.csv"
    if merged.exists():
        return merged
    return analysis_dir / "master_growth.csv"


def resolve_config(config: DynamicGrowthConfig) -> DynamicGrowthConfig:
    """Fill default input paths from the analysis directory."""
    config.analysis_dir = Path(config.analysis_dir)
    config.output_dir = Path(config.output_dir)
    if config.growth_csv is None:
        config.growth_csv = default_growth_csv(config.analysis_dir)
    if config.daily_ppfd_csv is None:
        config.daily_ppfd_csv = config.analysis_dir / "master_daily_ppfd.csv"
    if config.harvest_csv is None:
        config.harvest_csv = config.analysis_dir / "modeling_dataset.csv"
    return config


def load_inputs(config: DynamicGrowthConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load daily growth, daily light, and harvest phenotype tables."""
    missing = [path for path in [config.growth_csv, config.daily_ppfd_csv, config.harvest_csv] if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required input files: " + ", ".join(str(path) for path in missing))
    logging.info("Reading growth table: %s", config.growth_csv)
    growth = pd.read_csv(config.growth_csv)
    logging.info("Reading daily PPFD/DLI table: %s", config.daily_ppfd_csv)
    daily = pd.read_csv(config.daily_ppfd_csv)
    logging.info("Reading harvest phenotype table: %s", config.harvest_csv)
    harvest = pd.read_csv(config.harvest_csv)
    return growth, daily, harvest


def combine_first(df: pd.DataFrame, primary: str, secondary: str) -> None:
    """Combine secondary into primary in-place and drop the secondary column."""
    if primary in df.columns and secondary in df.columns:
        df[primary] = df[primary].combine_first(df[secondary])
        df.drop(columns=[secondary], inplace=True)
    elif secondary in df.columns:
        df.rename(columns={secondary: primary}, inplace=True)


def prepare_dynamic_dataset(
    growth: pd.DataFrame,
    daily: pd.DataFrame,
    harvest: pd.DataFrame,
    config: DynamicGrowthConfig,
) -> pd.DataFrame:
    """Merge inputs and create model-ready daily features."""
    required = ["date", "replicate", "replicate_day", "experiment", "lettuce_cultivar"]
    missing_required = [col for col in required if col not in growth.columns]
    if missing_required:
        raise ValueError(f"Growth table is missing required columns: {missing_required}")

    df = growth.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["replicate"] = numeric(df["replicate"]).astype("Int64")
    df["replicate_day"] = numeric(df["replicate_day"]).astype("Int64")
    df["experiment"] = df["experiment"].astype(str)
    df["lettuce_cultivar"] = df["lettuce_cultivar"].astype(str)

    light_cols = [
        "daily_dli",
        "cumulative_dli",
        "mean_ppfd",
        "max_ppfd",
        "min_ppfd",
        "fraction_time_at_ppfd_cap",
        "fraction_time_lights_off",
        "photoperiod_duration_hours",
    ]
    daily_use = daily.copy()
    daily_use["date"] = pd.to_datetime(daily_use["date"], errors="coerce")
    daily_use["replicate"] = numeric(daily_use["replicate"]).astype("Int64")
    daily_use["replicate_day"] = numeric(daily_use["replicate_day"]).astype("Int64")
    daily_use["experiment"] = daily_use["experiment"].astype(str)
    available_light = ["date", "replicate", "replicate_day", "experiment"] + [c for c in light_cols if c in daily_use.columns]
    df = df.merge(
        daily_use[available_light],
        on=["date", "replicate", "replicate_day", "experiment"],
        how="left",
        suffixes=("", "_daily"),
    )
    for col in light_cols:
        combine_first(df, col, f"{col}_daily")

    harvest_use = harvest.copy()
    harvest_use["replicate"] = numeric(harvest_use["replicate"]).astype("Int64")
    harvest_use["experiment"] = harvest_use["experiment"].astype(str)
    harvest_use["lettuce_cultivar"] = harvest_use["lettuce_cultivar"].astype(str)
    harvest_cols = [
        "mean_dry_mass_g",
        "mean_fresh_mass_g",
        "mean_pca_cm2",
        "leaf_area_sq_cm",
        "mean_leaf_area_sq_cm_observed",
        "mean_leaf_area_sq_cm_growth_modeled",
    ]
    harvest_available = GROUP_COLS + [c for c in harvest_cols if c in harvest_use.columns]
    df = df.merge(harvest_use[harvest_available], on=GROUP_COLS, how="left", suffixes=("", "_harvest"))
    for col in harvest_cols:
        combine_first(df, col, f"{col}_harvest")

    observed_col = choose_existing_column(
        df,
        [
            "harvest_calibrated_leaf_area_cm2",
            "mean_leaf_area_sq_cm_growth_modeled",
            "leaf_area_sq_cm",
            "mean_leaf_area_sq_cm_monotonic",
            "mean_leaf_area_sq_cm_gap_filled",
        ],
    )
    if observed_col is None:
        raise ValueError("Could not identify a leaf-area column in the growth table.")
    df["observed_leaf_area_cm2"] = numeric(df[observed_col])

    observed_image_col = choose_existing_column(df, ["mean_leaf_area_sq_cm_observed"])
    raw_col = choose_existing_column(df, ["raw_image_leaf_area_cm2", "mean_leaf_area_sq_cm_observed"])
    df["raw_image_leaf_area_cm2"] = numeric(df[raw_col]) if raw_col else np.nan
    df["is_real_image_observation"] = numeric(df[observed_image_col]).notna() if observed_image_col else False

    endpoint_col = choose_existing_column(df, ["final_harvest_calibrated_leaf_area_cm2", "harvest_calibrated_leaf_area_cm2"])
    if endpoint_col:
        df["carrying_leaf_area_cm2"] = numeric(df[endpoint_col])
    else:
        df["carrying_leaf_area_cm2"] = np.nan
    group_max = df.groupby(GROUP_COLS)["observed_leaf_area_cm2"].transform("max")
    df["carrying_leaf_area_cm2"] = df["carrying_leaf_area_cm2"].combine_first(group_max)
    df["carrying_leaf_area_cm2"] = np.maximum(df["carrying_leaf_area_cm2"], group_max * 1.02 + 0.1)

    for col in [
        "daily_dli",
        "cumulative_dli",
        "mean_ppfd",
        "max_ppfd",
        "fraction_time_at_ppfd_cap",
        "fraction_time_lights_off",
        "photoperiod_duration_hours",
        "mean_dry_mass_g",
        "mean_fresh_mass_g",
        "mean_pca_cm2",
    ]:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = numeric(df[col])

    if df["cumulative_dli"].isna().any():
        df["cumulative_dli"] = df.groupby(["replicate", "experiment"])["daily_dli"].cumsum()

    for col in ["daily_dli", "mean_ppfd", "max_ppfd", "fraction_time_at_ppfd_cap"]:
        fill = df[col].median()
        df[col] = df[col].fillna(0.0 if pd.isna(fill) else fill)
    df["cumulative_dli"] = df.groupby(["replicate", "experiment"])["cumulative_dli"].ffill().bfill()
    df["cumulative_dli"] = df["cumulative_dli"].fillna(df["daily_dli"].cumsum())
    df["fraction_time_at_ppfd_cap"] = df["fraction_time_at_ppfd_cap"].clip(0, 1)

    df["log_day"] = np.log1p(df["replicate_day"].astype(float))
    df["daily_dli_sat"] = df["daily_dli"] / (df["daily_dli"] + config.dli_half_saturation)
    df["cumulative_dli_sat"] = df["cumulative_dli"] / (
        df["cumulative_dli"] + config.cumulative_dli_half_saturation
    )
    df["mean_ppfd_sat"] = df["mean_ppfd"] / (df["mean_ppfd"] + config.ppfd_half_saturation)
    df["max_ppfd_sat"] = df["max_ppfd"] / (df["max_ppfd"] + config.ppfd_half_saturation)

    df = df.dropna(subset=["date", "replicate", "replicate_day", "observed_leaf_area_cm2", "carrying_leaf_area_cm2"])
    df = df.sort_values(GROUP_COLS + ["replicate_day"]).reset_index(drop=True)
    logging.info("Prepared %d daily rows across %d time series.", len(df), df.groupby(GROUP_COLS).ngroups)
    return df


def feature_levels(df: pd.DataFrame) -> dict[str, list[object]]:
    """Return deterministic levels for categorical predictors."""
    treatments = ["Always off"] if "Always off" in set(df["experiment"]) else []
    treatments += [t for t in DISPLAY_ORDER if t in set(df["experiment"]) and t not in treatments]
    treatments += [t for t in sorted(set(df["experiment"])) if t not in treatments]
    cultivars = ["Hydrolique", "Rabello", "Sungari"]
    cultivars += [c for c in sorted(set(df["lettuce_cultivar"])) if c not in cultivars]
    replicates = sorted(df["replicate"].dropna().astype(int).unique().tolist())
    return {"experiment": treatments, "lettuce_cultivar": cultivars, "replicate": replicates}


def build_design(
    df: pd.DataFrame,
    train_mask: np.ndarray,
    levels: dict[str, list[object]],
    rate_basis: str = "affine",
) -> tuple[np.ndarray, list[str], dict[str, pd.Series]]:
    """Build the model design matrix with train-only scaling."""
    numeric_df = df[BASE_RATE_FEATURES].astype(float).copy()
    means = numeric_df.loc[train_mask].mean()
    sds = numeric_df.loc[train_mask].std(ddof=0).replace(0, 1.0).fillna(1.0)
    numeric_z = (numeric_df - means) / sds
    design_df = numeric_z.copy()

    nonlinear_scaler: dict[str, pd.Series] = {}
    if rate_basis == "nonlinear_basis":
        nonlinear_raw = pd.DataFrame(index=df.index)
        for feature in BASE_RATE_FEATURES:
            nonlinear_raw[f"{feature}_sq"] = numeric_z[feature] ** 2
        for left, right in NONLINEAR_RATE_INTERACTIONS:
            nonlinear_raw[f"{left}_x_{right}"] = numeric_z[left] * numeric_z[right]
        nonlinear_means = nonlinear_raw.loc[train_mask].mean()
        nonlinear_sds = nonlinear_raw.loc[train_mask].std(ddof=0).replace(0, 1.0).fillna(1.0)
        nonlinear_z = (nonlinear_raw - nonlinear_means) / nonlinear_sds
        design_df = pd.concat([design_df, nonlinear_z], axis=1)
        nonlinear_scaler = {"nonlinear_means": nonlinear_means, "nonlinear_sds": nonlinear_sds}
    elif rate_basis != "affine":
        raise ValueError(f"Unknown rate_basis: {rate_basis}")

    categorical_parts: list[pd.Series] = []
    categorical_names: list[str] = []
    for treatment in levels["experiment"][1:]:
        name = f"treatment_{slug(treatment)}"
        categorical_names.append(name)
        categorical_parts.append((df["experiment"] == treatment).astype(float).rename(name))
    for cultivar in levels["lettuce_cultivar"][1:]:
        name = f"cultivar_{slug(cultivar)}"
        categorical_names.append(name)
        categorical_parts.append((df["lettuce_cultivar"] == cultivar).astype(float).rename(name))
    for replicate in levels["replicate"][1:]:
        name = f"replicate_{replicate}"
        categorical_names.append(name)
        categorical_parts.append((df["replicate"].astype(int) == int(replicate)).astype(float).rename(name))

    if categorical_parts:
        design_df = pd.concat([design_df] + categorical_parts, axis=1)
    names = ["intercept"] + list(design_df.columns)
    design = np.column_stack([np.ones(len(df)), design_df.to_numpy(dtype=float)])
    scaler = {"means": means, "sds": sds}
    scaler.update(nonlinear_scaler)
    return design, names, scaler


def softplus(values: np.ndarray | float) -> np.ndarray | float:
    """Stable softplus transform."""
    return np.log1p(np.exp(-np.abs(values))) + np.maximum(values, 0)


def simulate_gompertz(
    df: pd.DataFrame,
    design: np.ndarray,
    beta: np.ndarray,
    config: DynamicGrowthConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate the dynamic leaf-area model for every row."""
    predictions = np.full(len(df), np.nan, dtype=float)
    rates = np.full(len(df), np.nan, dtype=float)

    for _, group in df.groupby(GROUP_COLS, sort=False):
        ordered = group.sort_values("replicate_day")
        positions = ordered.index.to_numpy()
        k_value = float(ordered["carrying_leaf_area_cm2"].iloc[0])
        k_value = max(k_value, 1.0)
        state = max(config.min_initial_leaf_area_cm2, config.initial_leaf_area_fraction * k_value)
        for pos in positions:
            day = int(df.at[pos, "replicate_day"])
            if day <= config.emergence_zero_days:
                predictions[pos] = 0.0
                rates[pos] = 0.0
                continue
            eta = float(design[pos] @ beta)
            rate = float(softplus(eta))
            rate = min(max(rate, 0.0), config.max_daily_gompertz_rate)
            if state <= 0:
                state = max(config.min_initial_leaf_area_cm2, config.initial_leaf_area_fraction * k_value)
            ratio = min(max(state / k_value, 1e-9), 0.999999)
            state = k_value * math.exp(math.log(ratio) * math.exp(-rate))
            state = min(max(state, 0.0), k_value * 1.02)
            predictions[pos] = state
            rates[pos] = rate
    return predictions, rates


def fit_dynamic_model(
    df: pd.DataFrame,
    config: DynamicGrowthConfig,
    train_mask: np.ndarray,
    validation_label: str,
    rate_basis: str = "affine",
) -> dict[str, object]:
    """Fit the light-forced Gompertz model and return predictions."""
    levels = feature_levels(df)
    design, names, scaler = build_design(df, train_mask, levels, rate_basis=rate_basis)
    observed = df["observed_leaf_area_cm2"].to_numpy(dtype=float)
    train_positions = np.flatnonzero(train_mask & np.isfinite(observed))
    scale = float(np.nanstd(observed[train_positions]))
    if not np.isfinite(scale) or scale <= 0:
        scale = max(float(np.nanmean(observed[train_positions])), 1.0)
    max_day = df.groupby(GROUP_COLS)["replicate_day"].transform("max").to_numpy(dtype=float)
    day_fraction = df["replicate_day"].to_numpy(dtype=float) / np.maximum(max_day, 1.0)
    row_weights = 0.45 + 1.25 * day_fraction
    row_weights = np.where(df["replicate_day"].to_numpy(dtype=float) <= config.emergence_zero_days, 0.20, row_weights)
    row_weights = np.where(np.isclose(day_fraction, 1.0), row_weights * 3.0, row_weights)

    x0 = np.zeros(design.shape[1], dtype=float)
    x0[0] = -2.0
    for idx, name in enumerate(names):
        if name == "log_day":
            x0[idx] = 0.30
        elif name in {"daily_dli_sat", "cumulative_dli_sat", "mean_ppfd_sat"}:
            x0[idx] = 0.15

    def objective(beta: np.ndarray) -> np.ndarray:
        pred, _ = simulate_gompertz(df, design, beta, config)
        residual = (pred[train_positions] - observed[train_positions]) / scale
        residual = residual * row_weights[train_positions]
        penalty_weight = config.coefficient_l2_weight * (2.0 if rate_basis == "nonlinear_basis" else 1.0)
        penalty = penalty_weight * beta[1:]
        return np.concatenate([residual, penalty])

    result = least_squares(
        objective,
        x0,
        bounds=(-8.0, 8.0),
        loss="soft_l1",
        f_scale=1.0,
        max_nfev=config.max_nfev,
    )
    predictions, rates = simulate_gompertz(df, design, result.x, config)
    params = pd.DataFrame(
        {
            "model": validation_label if rate_basis == "affine" else f"{rate_basis}_{validation_label}",
            "rate_basis": rate_basis,
            "term": names,
            "coefficient": result.x,
            "scale": [f"{rate_basis} rate predictor"] * len(names),
        }
    )
    params["interpretation"] = params["term"].map(term_interpretation).fillna(
        "0/1 group indicator effect on the daily Gompertz growth-rate linear predictor"
    )
    logging.info(
        "Fit %s: success=%s, cost=%.4f, nfev=%d",
        f"{validation_label} ({rate_basis})",
        result.success,
        result.cost,
        result.nfev,
    )
    return {
        "predictions": predictions,
        "rates": rates,
        "params": params,
        "design": design,
        "feature_names": names,
        "scaler": scaler,
        "result": result,
    }


def term_interpretation(term: str) -> str:
    """Human-readable model-term interpretation."""
    interpretations = {
        "intercept": "baseline daily growth-rate log scale after emergence",
        "log_day": "age effect; positive values accelerate later canopy expansion",
        "daily_dli_sat": "saturating same-day DLI effect",
        "cumulative_dli_sat": "saturating accumulated photon-dose effect",
        "mean_ppfd_sat": "saturating daily mean PPFD effect",
        "max_ppfd_sat": "saturating daily maximum PPFD effect",
        "fraction_time_at_ppfd_cap": "effect of time spent at LED PPFD cap",
    }
    if term.endswith("_sq"):
        return "nonlinear curvature term for the centered/scaled rate feature"
    if "_x_" in term:
        return "nonlinear interaction term between centered/scaled rate features"
    return interpretations.get(term, "")


def regression_metrics(observed: pd.Series, predicted: pd.Series) -> dict[str, float]:
    """Return n, R2, RMSE, MAE, and means for paired observations."""
    paired = pd.DataFrame({"observed": observed, "predicted": predicted}).replace([np.inf, -np.inf], np.nan).dropna()
    if paired.empty:
        return {"n": 0, "r2": np.nan, "rmse": np.nan, "mae": np.nan, "observed_mean": np.nan, "predicted_mean": np.nan}
    y = paired["observed"].to_numpy(dtype=float)
    yhat = paired["predicted"].to_numpy(dtype=float)
    residual = y - yhat
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan
    return {
        "n": int(len(paired)),
        "r2": r2,
        "rmse": float(math.sqrt(np.mean(residual**2))),
        "mae": float(np.mean(np.abs(residual))),
        "observed_mean": float(np.mean(y)),
        "predicted_mean": float(np.mean(yhat)),
    }


def final_group_rows(predictions: pd.DataFrame) -> pd.DataFrame:
    """Return the final row for each replicate-treatment-cultivar group."""
    final = (
        predictions.sort_values("replicate_day")
        .groupby(GROUP_COLS, as_index=False)
        .tail(1)
        .reset_index(drop=True)
    )
    return final


def fit_allometric(train: pd.DataFrame, leaf_col: str, outcome_col: str) -> tuple[np.ndarray, float]:
    """Fit log(outcome) = a + b log(predicted final leaf area)."""
    data = train[[leaf_col, outcome_col]].replace([np.inf, -np.inf], np.nan).dropna()
    data = data[(data[leaf_col] > 0) & (data[outcome_col] > 0)]
    if len(data) < 3:
        raise ValueError(f"Not enough rows to fit allometric model for {outcome_col}.")
    x = np.log(data[leaf_col].to_numpy(dtype=float))
    y = np.log(data[outcome_col].to_numpy(dtype=float))
    design = np.column_stack([np.ones(len(x)), x])
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    pred = design @ beta
    residual_sd = float(np.sqrt(np.mean((y - pred) ** 2)))
    return beta, residual_sd


def predict_allometric(beta: np.ndarray, leaf_area: pd.Series) -> np.ndarray:
    """Predict biomass from final predicted leaf area using a log-log model."""
    x = np.log(np.maximum(leaf_area.to_numpy(dtype=float), 1e-6))
    return np.exp(beta[0] + beta[1] * x)


def add_biomass_predictions(
    all_data_predictions: pd.DataFrame,
    loro_predictions: pd.DataFrame,
    model_name: str = "Gompertz affine-rate + allometry",
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    """Add dry/fresh mass predictions from final dynamic leaf area."""
    final_all = final_group_rows(all_data_predictions)
    metrics: list[dict[str, object]] = []
    outputs: list[pd.DataFrame] = []

    for outcome_col, label in [("mean_dry_mass_g", "dry_mass_g"), ("mean_fresh_mass_g", "fresh_mass_g")]:
        beta, residual_sd = fit_allometric(final_all, "predicted_leaf_area_cm2", outcome_col)
        pred_col = f"predicted_{label}"
        final_all[pred_col] = predict_allometric(beta, final_all["predicted_leaf_area_cm2"])
        metric = regression_metrics(final_all[outcome_col], final_all[pred_col])
        metric.update(
            {
                "model": "dynamic_gompertz_plus_allometry",
                "model_label": model_name,
                "target": label,
                "validation": "all_data_fit",
                "note": f"log-log biomass allometry; residual log sd={residual_sd:.3f}",
            }
        )
        metrics.append(metric)

    final_all["validation"] = "all_data_fit"
    outputs.append(final_all)

    loro_final_parts: list[pd.DataFrame] = []
    for held_rep, validation_rows in loro_predictions.groupby("held_out_replicate"):
        train = final_group_rows(loro_predictions[loro_predictions["replicate"] != held_rep])
        test = final_group_rows(validation_rows)
        test = test.copy()
        for outcome_col, label in [("mean_dry_mass_g", "dry_mass_g"), ("mean_fresh_mass_g", "fresh_mass_g")]:
            beta, residual_sd = fit_allometric(train, "predicted_leaf_area_cm2", outcome_col)
            pred_col = f"predicted_{label}"
            test[pred_col] = predict_allometric(beta, test["predicted_leaf_area_cm2"])
            metric = regression_metrics(test[outcome_col], test[pred_col])
            metric.update(
                {
                    "model": "dynamic_gompertz_plus_allometry",
                    "model_label": model_name,
                    "target": label,
                    "validation": f"leave_replicate_{int(held_rep)}_out",
                    "note": f"held-out replicate allometry; residual log sd={residual_sd:.3f}",
                }
            )
            metrics.append(metric)
        test["validation"] = f"leave_replicate_{int(held_rep)}_out"
        loro_final_parts.append(test)
    if loro_final_parts:
        outputs.append(pd.concat(loro_final_parts, ignore_index=True))

    final_biomass = pd.concat(outputs, ignore_index=True, sort=False)
    return final_biomass, metrics


def make_metric_rows(
    predictions: pd.DataFrame,
    validation: str,
    model_name: str = AFFINE_MODEL_NAME,
    target_col: str = "observed_leaf_area_cm2",
    pred_col: str = "predicted_leaf_area_cm2",
) -> list[dict[str, object]]:
    """Create daily and final leaf-area metric rows."""
    rows: list[dict[str, object]] = []
    subsets = [
        ("daily_leaf_area_cm2_all_days", predictions),
        ("daily_leaf_area_cm2_real_image_days", predictions[predictions["is_real_image_observation"]]),
    ]
    for target, sub in subsets:
        metric = regression_metrics(sub[target_col], sub[pred_col])
        metric.update({"model": model_name, "target": target, "validation": validation, "note": ""})
        rows.append(metric)

    final = final_group_rows(predictions)
    metric = regression_metrics(final[target_col], final[pred_col])
    metric.update(
        {
            "model": model_name,
            "target": "final_leaf_area_cm2_by_group",
            "validation": validation,
            "note": "final daily prediction for each replicate-treatment-cultivar group",
        }
    )
    rows.append(metric)
    return rows


def treatment_final_summary(final_biomass: pd.DataFrame) -> pd.DataFrame:
    """Summarize final observed and predicted endpoints by treatment."""
    all_fit = final_biomass[final_biomass["validation"] == "all_data_fit"].copy()
    summary = (
        all_fit.groupby("experiment", as_index=False)
        .agg(
            groups=("experiment", "size"),
            observed_leaf_area_cm2=("observed_leaf_area_cm2", "mean"),
            predicted_leaf_area_cm2=("predicted_leaf_area_cm2", "mean"),
            observed_dry_mass_g=("mean_dry_mass_g", "mean"),
            predicted_dry_mass_g=("predicted_dry_mass_g", "mean"),
            observed_fresh_mass_g=("mean_fresh_mass_g", "mean"),
            predicted_fresh_mass_g=("predicted_fresh_mass_g", "mean"),
        )
        .sort_values("experiment", key=lambda s: s.map({name: i for i, name in enumerate(DISPLAY_ORDER)}).fillna(99))
    )
    for prefix in ["leaf_area_cm2", "dry_mass_g", "fresh_mass_g"]:
        summary[f"residual_{prefix}"] = summary[f"observed_{prefix}"] - summary[f"predicted_{prefix}"]
    return summary


def plot_growth_by_replicate(predictions: pd.DataFrame, path: Path) -> None:
    """Plot observed and dynamic modeled growth curves by treatment and replicate."""
    summary = (
        predictions.groupby(["replicate", "replicate_day", "experiment"], as_index=False)
        .agg(
            observed_leaf_area_cm2=("observed_leaf_area_cm2", "mean"),
            predicted_leaf_area_cm2=("predicted_leaf_area_cm2", "mean"),
        )
        .sort_values(["replicate", "experiment", "replicate_day"])
    )
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.3), sharey=True, constrained_layout=True)
    for ax, replicate in zip(axes, [1, 2]):
        sub = summary[summary["replicate"] == replicate]
        for treatment in DISPLAY_ORDER:
            part = sub[sub["experiment"] == treatment]
            if part.empty:
                continue
            color = TREATMENT_COLORS.get(treatment, "#777777")
            ax.plot(
                part["replicate_day"],
                part["observed_leaf_area_cm2"],
                color=color,
                lw=1.8,
                alpha=0.45,
                label=f"{DISPLAY_LABELS.get(treatment, treatment)} observed",
            )
            ax.plot(
                part["replicate_day"],
                part["predicted_leaf_area_cm2"],
                color=color,
                lw=2.2,
                ls="--",
                label=f"{DISPLAY_LABELS.get(treatment, treatment)} model",
            )
        ax.set_title(f"Replicate {replicate}", weight="bold")
        ax.set_xlabel("Replicate day")
        ax.grid(True, color="#dddddd")
    axes[0].set_ylabel("Mean leaf area (cm$^2$)")
    handles, labels = axes[1].get_legend_handles_labels()
    keep_handles = []
    keep_labels = []
    for handle, label in zip(handles, labels):
        if label.endswith("model"):
            keep_handles.append(handle)
            keep_labels.append(label.replace(" model", ""))
    axes[1].legend(keep_handles, keep_labels, frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Dynamic light-forced growth model versus observed lettuce growth curves", fontsize=14, weight="bold")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_predicted_vs_observed(predictions: pd.DataFrame, path: Path) -> None:
    """Scatter plot of daily observed versus modeled leaf area."""
    fig, ax = plt.subplots(figsize=(6.3, 5.8), constrained_layout=True)
    for treatment, group in predictions.groupby("experiment"):
        ax.scatter(
            group["observed_leaf_area_cm2"],
            group["predicted_leaf_area_cm2"],
            s=14,
            alpha=0.55,
            color=TREATMENT_COLORS.get(treatment, "#777777"),
            label=DISPLAY_LABELS.get(treatment, treatment),
        )
    max_value = float(np.nanmax([predictions["observed_leaf_area_cm2"].max(), predictions["predicted_leaf_area_cm2"].max()]))
    ax.plot([0, max_value], [0, max_value], color="black", lw=1.0, ls=":")
    ax.set_xlabel("Observed cleaned leaf area (cm$^2$)")
    ax.set_ylabel("Dynamic model leaf area (cm$^2$)")
    ax.set_title("Daily model output versus observed growth data", weight="bold")
    ax.grid(True, color="#dddddd")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_residuals(predictions: pd.DataFrame, path: Path) -> None:
    """Plot daily residuals by replicate day."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.9), sharey=True, constrained_layout=True)
    for ax, replicate in zip(axes, [1, 2]):
        sub = predictions[predictions["replicate"] == replicate]
        for treatment, group in sub.groupby("experiment"):
            ax.scatter(
                group["replicate_day"],
                group["residual_leaf_area_cm2"],
                s=14,
                alpha=0.50,
                color=TREATMENT_COLORS.get(treatment, "#777777"),
                label=DISPLAY_LABELS.get(treatment, treatment),
            )
        daily_mean = sub.groupby("replicate_day")["residual_leaf_area_cm2"].mean()
        ax.plot(daily_mean.index, daily_mean.values, color="black", lw=1.8, label="Daily mean residual")
        ax.axhline(0, color="#333333", lw=1.0, ls=":")
        ax.set_title(f"Replicate {replicate}", weight="bold")
        ax.set_xlabel("Replicate day")
        ax.grid(True, color="#dddddd")
    axes[0].set_ylabel("Observed - modeled leaf area (cm$^2$)")
    axes[1].legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle("Dynamic model residuals over growth time", fontsize=14, weight="bold")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_final_biomass(final_biomass: pd.DataFrame, path: Path) -> None:
    """Plot final dry/fresh mass validation from dynamic final leaf area."""
    all_fit = final_biomass[final_biomass["validation"] == "all_data_fit"].copy()
    panels = [
        ("mean_dry_mass_g", "predicted_dry_mass_g", "Dry mass (g)"),
        ("mean_fresh_mass_g", "predicted_fresh_mass_g", "Fresh mass (g)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), constrained_layout=True)
    for ax, (obs_col, pred_col, title) in zip(axes, panels):
        for treatment, group in all_fit.groupby("experiment"):
            ax.scatter(
                group[obs_col],
                group[pred_col],
                s=46,
                alpha=0.8,
                color=TREATMENT_COLORS.get(treatment, "#777777"),
                label=DISPLAY_LABELS.get(treatment, treatment),
            )
        max_value = float(np.nanmax([all_fit[obs_col].max(), all_fit[pred_col].max()]))
        ax.plot([0, max_value], [0, max_value], color="black", lw=1.0, ls=":")
        ax.set_xlabel(f"Observed {title.lower()}")
        ax.set_ylabel(f"Predicted {title.lower()}")
        ax.set_title(title, weight="bold")
        ax.grid(True, color="#dddddd")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Harvest biomass check from dynamic final leaf area", fontsize=14, weight="bold")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_series_facets(predictions: pd.DataFrame, output_dir: Path) -> None:
    """Save per-replicate treatment/cultivar small-multiple model plots."""
    for replicate, rep_data in predictions.groupby("replicate"):
        fig, axes = plt.subplots(len(DISPLAY_ORDER), 3, figsize=(12.5, 13.8), sharex=True, sharey=True)
        cultivars = ["Hydrolique", "Rabello", "Sungari"]
        for row, treatment in enumerate(DISPLAY_ORDER):
            for col, cultivar in enumerate(cultivars):
                ax = axes[row, col]
                part = rep_data[(rep_data["experiment"] == treatment) & (rep_data["lettuce_cultivar"] == cultivar)]
                if part.empty:
                    ax.axis("off")
                    continue
                color = TREATMENT_COLORS.get(treatment, "#777777")
                ax.plot(part["replicate_day"], part["observed_leaf_area_cm2"], color=color, lw=1.5, alpha=0.45)
                ax.plot(part["replicate_day"], part["predicted_leaf_area_cm2"], color=color, lw=1.9, ls="--")
                ax.grid(True, color="#e4e4e4", lw=0.7)
                if row == 0:
                    ax.set_title(cultivar, fontsize=10, weight="bold")
                if col == 0:
                    ax.set_ylabel(DISPLAY_LABELS.get(treatment, treatment), fontsize=9)
        for ax in axes[-1, :]:
            ax.set_xlabel("Replicate day")
        fig.suptitle(f"Observed and dynamic modeled leaf area by series, Replicate {int(replicate)}", fontsize=14, weight="bold")
        fig.savefig(output_dir / f"dynamic_growth_series_replicate_{int(replicate)}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


def write_report(
    output_dir: Path,
    metrics: pd.DataFrame,
    params: pd.DataFrame,
    treatment_summary: pd.DataFrame,
    model_comparison: pd.DataFrame,
) -> None:
    """Write a concise Markdown report explaining the fitted model."""
    best_metric = metrics[
        (metrics["model"] == AFFINE_MODEL_NAME)
        & (metrics["target"] == "daily_leaf_area_cm2_all_days")
        & (metrics["validation"] == "all_data_fit")
    ].iloc[0]
    nonlinear_best = metrics[
        (metrics["model"] == NONLINEAR_BASIS_MODEL_NAME)
        & (metrics["target"] == "daily_leaf_area_cm2_all_days")
        & (metrics["validation"] == "all_data_fit")
    ].iloc[0]
    comparison_for_report = model_comparison.drop(columns=["model_label"], errors="ignore")
    comparison_text = (
        comparison_for_report.to_markdown(index=False)
        if not comparison_for_report.empty
        else "No comparison rows were produced."
    )
    report = f"""# Dynamic lettuce light-to-growth model

## Model form

The fitted model is a daily light-forced Gompertz state update:

```text
x[g,k] = [L[g,k], C[g,k]]
C[g,k+1] = C[g,k] + D[g,k]
L[g,k+1] = K[g] * exp(log(L[g,k] / K[g]) * exp(-r[g,k]))
r[g,k] = softplus(f(theta, phi[g,k]))
```

`x[g,k]` is the control-style state at daily step `k`: leaf area and cumulative
DLI. `D[g,k]`, mean PPFD, maximum PPFD, and cap fraction are measured light
inputs or summaries of the candidate LED/sunlight schedule. `K[g]` is the
harvest-supported endpoint from the cleaned leaf-area and dry/fresh-mass
calibration. The output is `y[g,k] = L[g,k]`.

The update starts from a common near-zero emergence state and is non-decreasing,
so the simulated curve can be plotted directly against the cleaned observed
growth data.

## Affine-rate and nonlinear-rate comparison

The primary manuscript model uses a nonlinear Gompertz state equation with an
affine rate law after bounded transformations of DLI and PPFD. A second
comparison model keeps the same state equation but adds nonlinear squared and
interaction terms to the rate law. The comparison is:

{comparison_text}

## Why this dynamic model was used

Prior lettuce greenhouse models commonly use dynamic state equations in which
biomass evolves from environmental inputs such as light, temperature, and CO2.
Recent control-oriented papers also model lettuce growth as a state-space or
ODE system driven by weather and control inputs. The present dataset does not
contain enough independent crop cycles to identify a full mechanistic
photosynthesis-respiration model, so this script uses a reduced daily model that
keeps the most important structure: growth is a state update, light enters every
day through PPFD/DLI terms, and the trajectory is checked against harvest
biomass.

## Main fit summary

- Affine-rate daily leaf-area all-data fit: R2 = {best_metric['r2']:.3f}, RMSE = {best_metric['rmse']:.2f} cm2, MAE = {best_metric['mae']:.2f} cm2.
- Nonlinear-basis daily leaf-area all-data fit: R2 = {nonlinear_best['r2']:.3f}, RMSE = {nonlinear_best['rmse']:.2f} cm2, MAE = {nonlinear_best['mae']:.2f} cm2.
- Number of daily rows: {int(best_metric['n'])}.
- Number of affine-rate terms: {params['term'].nunique()}.

## Output files

- `dynamic_growth_daily_predictions.csv`: all-data daily observed and modeled leaf-area trajectories.
- `dynamic_growth_loro_predictions.csv`: leave-one-replicate-out daily predictions.
- `dynamic_growth_nonlinear_basis_daily_predictions.csv`: all-data daily predictions using the nonlinear-basis rate law.
- `dynamic_growth_nonlinear_basis_loro_predictions.csv`: leave-one-replicate-out nonlinear-basis predictions.
- `dynamic_growth_model_comparison.csv`: affine-rate versus nonlinear-basis metrics.
- `dynamic_growth_model_parameters.csv`: fitted rate coefficients.
- `dynamic_growth_model_metrics.csv`: daily, final leaf-area, and biomass metrics.
- `dynamic_growth_final_biomass_validation.csv`: final dry/fresh mass check from predicted final leaf area.
- `dynamic_growth_treatment_final_summary.csv`: treatment-level observed versus modeled endpoints.
- `figures/`: validation plots for manuscript use.

## Treatment endpoint check

{treatment_summary.to_markdown(index=False)}
"""
    (output_dir / "dynamic_growth_model_report.md").write_text(report + "\n", encoding="utf-8")


def run_dynamic_growth_model(config: DynamicGrowthConfig) -> dict[str, pd.DataFrame]:
    """Run the complete dynamic modeling workflow."""
    config = resolve_config(config)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = config.output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    growth, daily, harvest = load_inputs(config)
    df = prepare_dynamic_dataset(growth, daily, harvest, config)
    df.to_csv(config.output_dir / "dynamic_growth_model_input_table.csv", index=False)

    all_train = np.ones(len(df), dtype=bool)
    all_fit = fit_dynamic_model(df, config, all_train, "all_data_fit", rate_basis="affine")
    all_predictions = df.copy()
    all_predictions["predicted_leaf_area_cm2"] = all_fit["predictions"]
    all_predictions["predicted_daily_gompertz_rate"] = all_fit["rates"]
    all_predictions["residual_leaf_area_cm2"] = all_predictions["observed_leaf_area_cm2"] - all_predictions["predicted_leaf_area_cm2"]
    all_predictions["validation_scheme"] = "all_data_fit"

    nonlinear_all_fit = fit_dynamic_model(df, config, all_train, "all_data_fit", rate_basis="nonlinear_basis")
    nonlinear_predictions = df.copy()
    nonlinear_predictions["predicted_leaf_area_cm2"] = nonlinear_all_fit["predictions"]
    nonlinear_predictions["predicted_daily_gompertz_rate"] = nonlinear_all_fit["rates"]
    nonlinear_predictions["residual_leaf_area_cm2"] = (
        nonlinear_predictions["observed_leaf_area_cm2"] - nonlinear_predictions["predicted_leaf_area_cm2"]
    )
    nonlinear_predictions["validation_scheme"] = "all_data_fit"

    loro_parts: list[pd.DataFrame] = []
    loro_params: list[pd.DataFrame] = []
    nonlinear_loro_parts: list[pd.DataFrame] = []
    nonlinear_loro_params: list[pd.DataFrame] = []
    for held_rep in sorted(df["replicate"].dropna().astype(int).unique()):
        train_mask = df["replicate"].astype(int).to_numpy() != held_rep
        fold_fit = fit_dynamic_model(df, config, train_mask, f"leave_replicate_{held_rep}_out", rate_basis="affine")
        fold_pred = df.copy()
        fold_pred["predicted_leaf_area_cm2"] = fold_fit["predictions"]
        fold_pred["predicted_daily_gompertz_rate"] = fold_fit["rates"]
        fold_pred["residual_leaf_area_cm2"] = fold_pred["observed_leaf_area_cm2"] - fold_pred["predicted_leaf_area_cm2"]
        fold_pred["held_out_replicate"] = held_rep
        fold_pred["validation_scheme"] = f"leave_replicate_{held_rep}_out"
        loro_parts.append(fold_pred[fold_pred["replicate"].astype(int) == held_rep].copy())
        loro_params.append(fold_fit["params"])
        nonlinear_fold_fit = fit_dynamic_model(
            df,
            config,
            train_mask,
            f"leave_replicate_{held_rep}_out",
            rate_basis="nonlinear_basis",
        )
        nonlinear_fold_pred = df.copy()
        nonlinear_fold_pred["predicted_leaf_area_cm2"] = nonlinear_fold_fit["predictions"]
        nonlinear_fold_pred["predicted_daily_gompertz_rate"] = nonlinear_fold_fit["rates"]
        nonlinear_fold_pred["residual_leaf_area_cm2"] = (
            nonlinear_fold_pred["observed_leaf_area_cm2"] - nonlinear_fold_pred["predicted_leaf_area_cm2"]
        )
        nonlinear_fold_pred["held_out_replicate"] = held_rep
        nonlinear_fold_pred["validation_scheme"] = f"leave_replicate_{held_rep}_out"
        nonlinear_loro_parts.append(nonlinear_fold_pred[nonlinear_fold_pred["replicate"].astype(int) == held_rep].copy())
        nonlinear_loro_params.append(nonlinear_fold_fit["params"])
    loro_predictions = pd.concat(loro_parts, ignore_index=True)
    nonlinear_loro_predictions = pd.concat(nonlinear_loro_parts, ignore_index=True)

    metric_rows: list[dict[str, object]] = []
    metric_rows.extend(make_metric_rows(all_predictions, "all_data_fit", model_name=AFFINE_MODEL_NAME))
    metric_rows.extend(make_metric_rows(loro_predictions, "leave_one_replicate_out", model_name=AFFINE_MODEL_NAME))
    metric_rows.extend(make_metric_rows(nonlinear_predictions, "all_data_fit", model_name=NONLINEAR_BASIS_MODEL_NAME))
    metric_rows.extend(
        make_metric_rows(nonlinear_loro_predictions, "leave_one_replicate_out", model_name=NONLINEAR_BASIS_MODEL_NAME)
    )

    final_biomass, biomass_metric_rows = add_biomass_predictions(
        all_predictions,
        loro_predictions,
        model_name=f"{AFFINE_MODEL_NAME} + allometry",
    )
    metric_rows.extend(biomass_metric_rows)
    nonlinear_final_biomass, nonlinear_biomass_metric_rows = add_biomass_predictions(
        nonlinear_predictions,
        nonlinear_loro_predictions,
        model_name=f"{NONLINEAR_BASIS_MODEL_NAME} + allometry",
    )
    metric_rows.extend(nonlinear_biomass_metric_rows)
    metrics = pd.DataFrame(metric_rows)

    params = pd.concat([all_fit["params"]] + loro_params + [nonlinear_all_fit["params"]] + nonlinear_loro_params, ignore_index=True)
    treatment_summary = treatment_final_summary(final_biomass)
    model_comparison = metrics[
        metrics["model"].isin([AFFINE_MODEL_NAME, NONLINEAR_BASIS_MODEL_NAME])
        & metrics["target"].isin(
            [
                "daily_leaf_area_cm2_all_days",
                "daily_leaf_area_cm2_real_image_days",
                "final_leaf_area_cm2_by_group",
            ]
        )
    ].copy()

    daily_summary = (
        all_predictions.groupby(["date", "replicate", "replicate_day", "experiment"], as_index=False)
        .agg(
            observed_leaf_area_cm2=("observed_leaf_area_cm2", "mean"),
            predicted_leaf_area_cm2=("predicted_leaf_area_cm2", "mean"),
            residual_leaf_area_cm2=("residual_leaf_area_cm2", "mean"),
            daily_dli=("daily_dli", "mean"),
            cumulative_dli=("cumulative_dli", "mean"),
            mean_ppfd=("mean_ppfd", "mean"),
        )
        .sort_values(["replicate", "experiment", "replicate_day"])
    )

    all_predictions.to_csv(config.output_dir / "dynamic_growth_daily_predictions.csv", index=False)
    loro_predictions.to_csv(config.output_dir / "dynamic_growth_loro_predictions.csv", index=False)
    nonlinear_predictions.to_csv(config.output_dir / "dynamic_growth_nonlinear_basis_daily_predictions.csv", index=False)
    nonlinear_loro_predictions.to_csv(config.output_dir / "dynamic_growth_nonlinear_basis_loro_predictions.csv", index=False)
    params.to_csv(config.output_dir / "dynamic_growth_model_parameters.csv", index=False)
    metrics.to_csv(config.output_dir / "dynamic_growth_model_metrics.csv", index=False)
    model_comparison.to_csv(config.output_dir / "dynamic_growth_model_comparison.csv", index=False)
    final_biomass.to_csv(config.output_dir / "dynamic_growth_final_biomass_validation.csv", index=False)
    nonlinear_final_biomass.to_csv(config.output_dir / "dynamic_growth_nonlinear_basis_final_biomass_validation.csv", index=False)
    treatment_summary.to_csv(config.output_dir / "dynamic_growth_treatment_final_summary.csv", index=False)
    daily_summary.to_csv(config.output_dir / "dynamic_growth_daily_treatment_summary.csv", index=False)

    plot_growth_by_replicate(all_predictions, figures_dir / "dynamic_growth_observed_vs_predicted_by_replicate.png")
    plot_predicted_vs_observed(all_predictions, figures_dir / "dynamic_growth_predicted_vs_observed_scatter.png")
    plot_residuals(all_predictions, figures_dir / "dynamic_growth_residuals_by_day.png")
    plot_final_biomass(final_biomass, figures_dir / "dynamic_growth_final_biomass_validation.png")
    if config.save_series_plots:
        plot_series_facets(all_predictions, figures_dir)

    write_report(config.output_dir, metrics, params[params["model"] == "all_data_fit"], treatment_summary, model_comparison)
    logging.info("Wrote dynamic model outputs to %s", config.output_dir)
    return {
        "daily_predictions": all_predictions,
        "loro_predictions": loro_predictions,
        "nonlinear_basis_daily_predictions": nonlinear_predictions,
        "nonlinear_basis_loro_predictions": nonlinear_loro_predictions,
        "parameters": params,
        "metrics": metrics,
        "model_comparison": model_comparison,
        "final_biomass": final_biomass,
        "nonlinear_basis_final_biomass": nonlinear_final_biomass,
        "treatment_summary": treatment_summary,
        "daily_summary": daily_summary,
    }


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Fit the greenhouse lettuce dynamic light-to-growth model.")
    parser.add_argument("--analysis-dir", type=Path, default=DEFAULT_ANALYSIS_DIR)
    parser.add_argument("--growth-csv", type=Path, default=None)
    parser.add_argument("--daily-ppfd-csv", type=Path, default=None)
    parser.add_argument("--harvest-csv", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--emergence-zero-days", type=int, default=3)
    parser.add_argument("--dli-half-saturation", type=float, default=12.0)
    parser.add_argument("--cumulative-dli-half-saturation", type=float, default=350.0)
    parser.add_argument("--ppfd-half-saturation", type=float, default=300.0)
    parser.add_argument("--max-daily-gompertz-rate", type=float, default=1.20)
    parser.add_argument("--max-nfev", type=int, default=3000)
    parser.add_argument("--no-series-plots", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Run from the command line."""
    args = parse_args()
    setup_logging(args.verbose)
    config = DynamicGrowthConfig(
        analysis_dir=args.analysis_dir,
        growth_csv=args.growth_csv,
        daily_ppfd_csv=args.daily_ppfd_csv,
        harvest_csv=args.harvest_csv,
        output_dir=args.output_dir,
        emergence_zero_days=args.emergence_zero_days,
        dli_half_saturation=args.dli_half_saturation,
        cumulative_dli_half_saturation=args.cumulative_dli_half_saturation,
        ppfd_half_saturation=args.ppfd_half_saturation,
        max_daily_gompertz_rate=args.max_daily_gompertz_rate,
        max_nfev=args.max_nfev,
        save_series_plots=not args.no_series_plots,
    )
    outputs = run_dynamic_growth_model(config)
    metric = outputs["metrics"][
        (outputs["metrics"]["target"] == "daily_leaf_area_cm2_all_days")
        & (outputs["metrics"]["validation"] == "all_data_fit")
    ].iloc[0]
    print(
        "Dynamic daily leaf-area model complete: "
        f"R2={metric['r2']:.3f}, RMSE={metric['rmse']:.2f} cm2, MAE={metric['mae']:.2f} cm2."
    )
    print(f"Outputs written to: {resolve_config(config).output_dir}")


if __name__ == "__main__":
    main()
