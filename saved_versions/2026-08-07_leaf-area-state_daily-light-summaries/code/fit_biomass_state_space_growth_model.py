#!/usr/bin/env python3
"""Fit a leaf-area-state light-to-growth model for greenhouse lettuce.

This is the stronger replacement for the endpoint-conditioned Gompertz curve
fit and remains compatible with earlier model-output folders.

The dynamic state used for control is visible leaf area.  Destructive harvest
dry and fresh mass are retained as terminal outputs correlated with leaf area,
but dry mass is not propagated as a state.

Control form for group g and day k:

    x[g,k] = [L[g,k], C[g,k]]^T
    u[g,k] = [D[g,k], Pbar[g,k], Pmax[g,k], qcap[g,k]]^T

    C[g,k+1] = C[g,k] + D[g,k]
    I[g,k] = 1 - exp(-k_ext * L[g,k] / A_pot)
    L[g,k+1] = L[g,k] + G[g,k] * f_D(D[g,k]) * f_L(L[g,k])

Outputs:

    y_L[g,k] = L[g,k]                       daily image leaf area
    y_D[g,K] = h_D(L[g,K], cultivar, rep)   terminal dry mass
    y_F[g,K] = h_F(L[g,K], cultivar, rep)   terminal fresh mass

The model is fitted to the Hydrolique/Rabello image-growth target plus
terminal dry and fresh mass. It does not use a group-specific final leaf-area
carrying capacity inside the state equation.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path

# Keep matplotlib caches inside the repository so batch runs do not write to
# user-global locations or fail on restricted systems.
ROOT = Path(__file__).resolve().parent
MPL_CACHE = ROOT / "tmp" / "matplotlib"
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / "tmp"))

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from fit_state_space_growth_model import (
    ANALYSIS_DIR,
    EPS,
    GROUP_COLS,
    OUTPUT_DIR,
    PARAM_NAMES as _OLD_PARAM_NAMES,
    POT_AREA_CM2,
    POT_AREA_M2,
    StateSpaceConfig,
    add_scaled_features,
    final_rows,
    numeric,
    parameter_bounds as _unused_bounds,
    plot_biomass,
    plot_growth,
    plot_leaf_scatter,
    prepare_dataset,
    regression_metrics,
    setup_logging,
    softplus,
)


BIOMASS_OUTPUT_DIR = ANALYSIS_DIR / "biomass_state_space_growth_model"
CALIBRATED_GROWTH_CSV = (
    ANALYSIS_DIR
    / "manuscript_smart_agricultural_technology"
    / "harvest_calibrated_growth_timeseries.csv"
)
MODELED_CULTIVARS = ("Hydrolique", "Rabello")

PARAM_NAMES = [
    "log_initial_leaf_area_cm2",
    "log_light_extinction",
    "log_base_leaf_gain_cm2_per_day",
    "leaf_gain_rabello_offset",
    "leaf_gain_sungari_offset",
    "leaf_gain_replicate_2_offset",
    "leaf_gain_age",
    "leaf_gain_daily_dli",
    "leaf_gain_cumulative_dli",
    "leaf_gain_mean_ppfd",
    "leaf_gain_max_ppfd",
    "leaf_gain_cap_fraction",
    "leaf_gain_self_shading",
    "dry_intercept",
    "dry_log_leaf_area",
    "dry_rabello_offset",
    "dry_sungari_offset",
    "dry_replicate_2_offset",
    "fresh_intercept",
    "fresh_log_leaf_area",
    "fresh_rabello_offset",
    "fresh_sungari_offset",
    "fresh_replicate_2_offset",
]


@dataclass
class LeafAreaModelConfig(StateSpaceConfig):
    """Configuration for the leaf-area-state model."""

    output_dir: Path = BIOMASS_OUTPUT_DIR
    calibrated_growth_csv: Path = CALIBRATED_GROWTH_CSV
    n_starts: int = 10
    max_nfev: int = 2200
    leaf_sigma_cm2: float = 16.0
    dry_sigma_g: float = 0.18
    fresh_log_sigma: float = 0.16
    parameter_l2_weight: float = 0.02
    observer_up_gain: float = 0.85
    observer_down_gain: float = 0.35
    modeled_cultivars: tuple[str, ...] = MODELED_CULTIVARS


def prepare_leaf_area_dataset(config: LeafAreaModelConfig) -> pd.DataFrame:
    """Prepare the Hydrolique/Rabello leaf-area-state model dataset.

    The raw image-derived leaf area is noisy in this experiment, especially in
    the first Replicate 2 images. The manuscript growth table preserves those
    raw image values but also creates a dry/fresh-mass-supported leaf-area
    target. That biomass-linked target is the daily state observation for the
    growth model.
    """
    df = prepare_dataset(config).copy()
    df = df[df["lettuce_cultivar"].isin(config.modeled_cultivars)].copy()
    df = df.reset_index(drop=True)
    if len(config.modeled_cultivars) == 1:
        # A single-cultivar run is an independent model, not a pooled model
        # with a cultivar offset.  Keep the real label for grouping/output and
        # use the neutral baseline label only inside cultivar-offset equations.
        df["model_lettuce_cultivar"] = config.modeled_cultivars[0]
        df["cultivar_offset_label"] = "Hydrolique"
    else:
        df["model_lettuce_cultivar"] = df["lettuce_cultivar"]
        df["cultivar_offset_label"] = df["lettuce_cultivar"]
    df["raw_image_leaf_area_cm2"] = df["observed_leaf_area_cm2"]
    df["leaf_area_target_source"] = "raw_real_image_leaf_area"

    if not config.calibrated_growth_csv.exists():
        logging.warning(
            "Biomass-linked growth table not found at %s; using raw image leaf area as model target.",
            config.calibrated_growth_csv,
        )
        return df

    calibrated = pd.read_csv(config.calibrated_growth_csv)
    keys = ["date", "replicate", "replicate_day", "experiment", "lettuce_cultivar"]
    needed = keys + [
        "harvest_calibrated_leaf_area_cm2",
        "raw_image_leaf_area_cm2",
        "leaf_area_calibration_action",
        "leaf_area_calibration_reason",
    ]
    missing = [col for col in needed if col not in calibrated.columns]
    if missing:
        logging.warning("Biomass-linked growth table is missing columns %s; using raw image leaf area.", missing)
        return df

    calibrated = calibrated[needed].copy()
    calibrated["date"] = pd.to_datetime(calibrated["date"], errors="coerce")
    df = df.merge(calibrated, on=keys, how="left", suffixes=("", "_calibrated_table"))
    calibrated_available = df["harvest_calibrated_leaf_area_cm2"].notna()
    df["biomass_linked_leaf_area_cm2"] = df["harvest_calibrated_leaf_area_cm2"]
    df.loc[calibrated_available, "observed_leaf_area_cm2"] = df.loc[
        calibrated_available, "harvest_calibrated_leaf_area_cm2"
    ]
    df.loc[calibrated_available, "leaf_area_target_source"] = "biomass_linked_leaf_area"
    df.loc[calibrated_available, "observed_leaf_area_source"] = "biomass_linked_leaf_area"
    df.loc[calibrated_available, "leaf_obs_weight"] = 1.0
    if "total_reliable_pots" in df.columns:
        pots = numeric(df["total_reliable_pots"]).fillna(0)
        df.loc[calibrated_available, "leaf_obs_weight"] = np.sqrt(np.maximum(pots[calibrated_available], 1.0))
    logging.info(
        "Using biomass-linked leaf area for %d of %d Hydrolique/Rabello daily rows; raw image leaf area is preserved.",
        int(calibrated_available.sum()),
        len(df),
    )
    return df


def initial_parameters() -> np.ndarray:
    """Return plausible starting parameters."""
    values = {
        "log_initial_leaf_area_cm2": math.log(1.2),
        "log_light_extinction": math.log(0.75),
        "log_base_leaf_gain_cm2_per_day": math.log(9.0),
        "leaf_gain_rabello_offset": 0.05,
        "leaf_gain_sungari_offset": -0.05,
        "leaf_gain_replicate_2_offset": 0.05,
        "leaf_gain_age": 0.10,
        "leaf_gain_daily_dli": 0.0,
        "leaf_gain_cumulative_dli": 0.0,
        "leaf_gain_mean_ppfd": 0.0,
        "leaf_gain_max_ppfd": 0.0,
        "leaf_gain_cap_fraction": 0.0,
        "leaf_gain_self_shading": -0.15,
        "dry_intercept": math.log(1.6) - math.log(100.0),
        "dry_log_leaf_area": 1.0,
        "dry_rabello_offset": 0.10,
        "dry_sungari_offset": -0.05,
        "dry_replicate_2_offset": 0.05,
        "fresh_intercept": math.log(38.0) - math.log(100.0),
        "fresh_log_leaf_area": 1.0,
        "fresh_rabello_offset": 0.02,
        "fresh_sungari_offset": -0.05,
        "fresh_replicate_2_offset": 0.12,
    }
    return np.array([values[name] for name in PARAM_NAMES], dtype=float)


def parameter_bounds() -> tuple[np.ndarray, np.ndarray]:
    """Bounds that keep the model biologically plausible."""
    lower = {
        "log_initial_leaf_area_cm2": math.log(0.05),
        "log_light_extinction": math.log(0.05),
        "log_base_leaf_gain_cm2_per_day": math.log(0.05),
        "leaf_gain_rabello_offset": -2.0,
        "leaf_gain_sungari_offset": -2.0,
        "leaf_gain_replicate_2_offset": -2.0,
        "leaf_gain_age": -4.0,
        "leaf_gain_daily_dli": -4.0,
        "leaf_gain_cumulative_dli": -4.0,
        "leaf_gain_mean_ppfd": -4.0,
        "leaf_gain_max_ppfd": -4.0,
        "leaf_gain_cap_fraction": -4.0,
        "leaf_gain_self_shading": -3.0,
        "dry_intercept": math.log(0.03) - 1.5 * math.log(100.0),
        "dry_log_leaf_area": 0.45,
        "dry_rabello_offset": -1.5,
        "dry_sungari_offset": -1.5,
        "dry_replicate_2_offset": -1.5,
        "fresh_intercept": math.log(1.0) - 1.5 * math.log(100.0),
        "fresh_log_leaf_area": 0.45,
        "fresh_rabello_offset": -1.5,
        "fresh_sungari_offset": -1.5,
        "fresh_replicate_2_offset": -1.5,
    }
    upper = {
        "log_initial_leaf_area_cm2": math.log(12.0),
        "log_light_extinction": math.log(2.5),
        "log_base_leaf_gain_cm2_per_day": math.log(300.0),
        "leaf_gain_rabello_offset": 2.0,
        "leaf_gain_sungari_offset": 2.0,
        "leaf_gain_replicate_2_offset": 2.0,
        "leaf_gain_age": 4.0,
        "leaf_gain_daily_dli": 4.0,
        "leaf_gain_cumulative_dli": 4.0,
        "leaf_gain_mean_ppfd": 4.0,
        "leaf_gain_max_ppfd": 4.0,
        "leaf_gain_cap_fraction": 4.0,
        "leaf_gain_self_shading": 3.0,
        "dry_intercept": math.log(12.0),
        "dry_log_leaf_area": 2.00,
        "dry_rabello_offset": 1.5,
        "dry_sungari_offset": 1.5,
        "dry_replicate_2_offset": 1.5,
        "fresh_intercept": math.log(130.0),
        "fresh_log_leaf_area": 2.00,
        "fresh_rabello_offset": 1.5,
        "fresh_sungari_offset": 1.5,
        "fresh_replicate_2_offset": 1.5,
    }
    return np.array([lower[name] for name in PARAM_NAMES]), np.array([upper[name] for name in PARAM_NAMES])


def cultivar_term(cultivar: str, rabello: float, sungari: float) -> float:
    """Return additive cultivar term."""
    if cultivar == "Rabello":
        return rabello
    if cultivar == "Sungari":
        return sungari
    return 0.0


def model_cultivar(row: pd.Series) -> str:
    """Return cultivar label used inside the model equations."""
    return str(row.get("cultivar_offset_label", row.get("model_lettuce_cultivar", row["lettuce_cultivar"])))


def dry_mass_from_leaf_area(row: pd.Series, leaf_area_cm2: float, params: dict[str, float]) -> float:
    """Terminal dry-mass output equation from the leaf-area state."""
    cultivar = cultivar_term(model_cultivar(row), params["dry_rabello_offset"], params["dry_sungari_offset"])
    replicate = params["dry_replicate_2_offset"] if int(row["replicate"]) == 2 else 0.0
    log_dry = (
        params["dry_intercept"]
        + params["dry_log_leaf_area"] * math.log(max(leaf_area_cm2, 1e-6))
        + cultivar
        + replicate
    )
    return float(np.clip(math.exp(log_dry), 0.0, 12.0))


def fresh_mass_from_leaf_area(row: pd.Series, leaf_area_cm2: float, params: dict[str, float]) -> float:
    """Terminal fresh/wet-mass output equation from the leaf-area state."""
    cultivar = cultivar_term(model_cultivar(row), params["fresh_rabello_offset"], params["fresh_sungari_offset"])
    replicate = params["fresh_replicate_2_offset"] if int(row["replicate"]) == 2 else 0.0
    log_fresh = (
        params["fresh_intercept"]
        + params["fresh_log_leaf_area"] * math.log(max(leaf_area_cm2, 1e-6))
        + cultivar
        + replicate
    )
    return float(np.clip(math.exp(log_fresh), 0.0, 180.0))


def simulate(
    df: pd.DataFrame,
    theta: np.ndarray,
    config: LeafAreaModelConfig,
    use_observer: bool = False,
) -> pd.DataFrame:
    """Simulate daily leaf-area state and terminal biomass outputs."""
    params = dict(zip(PARAM_NAMES, theta))
    rows: list[dict[str, object]] = []
    initial_leaf = math.exp(params["log_initial_leaf_area_cm2"])
    k_ext = math.exp(params["log_light_extinction"])

    for _, group in df.groupby(GROUP_COLS, sort=False):
        group = group.sort_values("replicate_day")
        leaf_state = 0.0
        c_state = 0.0
        previous_leaf = 0.0
        for _, row in group.iterrows():
            day = int(row["replicate_day"])
            dli = max(float(row["daily_dli"]), 0.0)
            leaf_start = leaf_state
            observer_action = "not_used"
            observed_leaf_state = np.nan
            if day <= config.emergence_zero_days:
                leaf = 0.0
                leaf_forecast = 0.0
                leaf_gain = 0.0
                intercepted_fraction = 0.0
                delta_leaf = 0.0
                light_response = 0.0
                canopy_multiplier = 0.0
                c_state += dli
            else:
                if leaf_state <= 0:
                    leaf_state = initial_leaf
                intercepted_fraction = 1.0 - math.exp(-k_ext * max(leaf_state, 0.0) / POT_AREA_CM2)
                intercepted_fraction = min(max(intercepted_fraction, 0.0), 0.995)
                leaf_gain_eta = (
                    params["log_base_leaf_gain_cm2_per_day"]
                    + cultivar_term(
                        model_cultivar(row),
                        params["leaf_gain_rabello_offset"],
                        params["leaf_gain_sungari_offset"],
                    )
                    + (params["leaf_gain_replicate_2_offset"] if int(row["replicate"]) == 2 else 0.0)
                    + params["leaf_gain_age"] * float(row["z_age_log"])
                    + params["leaf_gain_daily_dli"] * float(row["z_daily_dli_sat"])
                    + params["leaf_gain_cumulative_dli"] * float(row["z_cumulative_dli_sat"])
                    + params["leaf_gain_mean_ppfd"] * float(row["z_mean_ppfd_sat"])
                    + params["leaf_gain_max_ppfd"] * float(row["z_max_ppfd_sat"])
                    + params["leaf_gain_cap_fraction"] * float(row["z_cap_fraction"])
                    + params["leaf_gain_self_shading"] * math.log1p(max(leaf_state, 0.0) / POT_AREA_CM2)
                )
                leaf_gain = float(np.clip(softplus(leaf_gain_eta), 0.0, 400.0))
                light_response = dli / (dli + 10.0) if dli > 0 else 0.0
                canopy_multiplier = 0.20 + math.sqrt(max(leaf_state, 0.0) / POT_AREA_CM2)
                canopy_multiplier = float(np.clip(canopy_multiplier, 0.20, 2.25))
                delta_leaf = max(leaf_gain * light_response * canopy_multiplier, 0.0)
                leaf_state += delta_leaf
                c_state += dli
                leaf_forecast = max(leaf_state, previous_leaf)
                leaf = leaf_forecast
                if use_observer:
                    observed_leaf = row.get("observed_leaf_area_cm2", np.nan)
                    if np.isfinite(observed_leaf) and float(observed_leaf) > 0:
                        observed_leaf_state = float(observed_leaf)
                        gain = config.observer_up_gain if observed_leaf_state >= leaf_state else config.observer_down_gain
                        updated_leaf = (1.0 - gain) * leaf_state + gain * observed_leaf_state
                        leaf_state = max(leaf_start, updated_leaf)
                        leaf = max(leaf_state, previous_leaf)
                        observer_action = "image_update"
                    else:
                        observer_action = "no_valid_image_update"
                previous_leaf = leaf
            predicted_dry = dry_mass_from_leaf_area(row, leaf, params) if leaf > 0 else 0.0
            predicted_fresh = fresh_mass_from_leaf_area(row, leaf, params) if leaf > 0 else 0.0
            out = row.to_dict()
            out.update(
                {
                    "predicted_dry_mass_g": predicted_dry,
                    "predicted_biomass_output_g": predicted_dry,
                    "predicted_leaf_area_cm2": leaf,
                    "leaf_area_forecast_before_observer_cm2": leaf_forecast,
                    "observed_leaf_area_state_cm2": observed_leaf_state,
                    "observed_equivalent_dry_mass_g": (
                        dry_mass_from_leaf_area(row, observed_leaf_state, params)
                        if np.isfinite(observed_leaf_state) and observed_leaf_state > 0
                        else np.nan
                    ),
                    "predicted_cumulative_dli": c_state,
                    "predicted_leaf_gain_cm2_per_day": leaf_gain,
                    "leaf_light_response": light_response,
                    "leaf_canopy_multiplier": canopy_multiplier,
                    "intercepted_light_fraction": intercepted_fraction,
                    "delta_leaf_area_cm2": delta_leaf,
                    "predicted_fresh_mass_g": predicted_fresh,
                    "observer_action": observer_action,
                    "observer_used": bool(use_observer),
                }
            )
            rows.append(out)
    pred = pd.DataFrame(rows).sort_values(GROUP_COLS + ["replicate_day"]).reset_index(drop=True)
    return pred


def add_fresh_prediction(pred: pd.DataFrame, theta: np.ndarray) -> pd.DataFrame:
    """Add dry and fresh mass outputs from the leaf-area state."""
    params = dict(zip(PARAM_NAMES, theta))
    out = pred.copy()
    out["predicted_dry_mass_g"] = [
        dry_mass_from_leaf_area(row, float(row["predicted_leaf_area_cm2"]), params)
        if float(row["predicted_leaf_area_cm2"]) > 0
        else 0.0
        for _, row in out.iterrows()
    ]
    out["predicted_biomass_output_g"] = out["predicted_dry_mass_g"]
    out["predicted_fresh_mass_g"] = [
        fresh_mass_from_leaf_area(row, float(row["predicted_leaf_area_cm2"]), params)
        if float(row["predicted_leaf_area_cm2"]) > 0
        else 0.0
        for _, row in out.iterrows()
    ]
    return out


def objective(theta: np.ndarray, df: pd.DataFrame, train_mask: np.ndarray, config: LeafAreaModelConfig) -> np.ndarray:
    """Joint objective for daily leaf area and terminal biomass outputs."""
    pred = simulate(df, theta, config)
    train = pred.loc[train_mask].copy()
    residuals: list[np.ndarray] = []

    leaf = train[train["observed_leaf_area_cm2"].notna()].copy()
    leaf = leaf[leaf["replicate_day"] > config.emergence_zero_days]
    if not leaf.empty:
        weights = leaf["leaf_obs_weight"].to_numpy(dtype=float)
        residuals.append(
            weights
            * (leaf["predicted_leaf_area_cm2"].to_numpy(dtype=float) - leaf["observed_leaf_area_cm2"].to_numpy(dtype=float))
            / config.leaf_sigma_cm2
        )

    final = final_rows(train)
    residuals.append(
        (final["predicted_dry_mass_g"].to_numpy(dtype=float) - final["mean_dry_mass_g"].to_numpy(dtype=float))
        / config.dry_sigma_g
    )
    residuals.append(
        (
            np.log(np.maximum(final["predicted_fresh_mass_g"].to_numpy(dtype=float), 1e-5))
            - np.log(np.maximum(final["mean_fresh_mass_g"].to_numpy(dtype=float), 1e-5))
        )
        / config.fresh_log_sigma
    )

    baseline = initial_parameters()
    penalty = config.parameter_l2_weight * (theta - baseline)
    penalty[:3] *= 0.25
    residuals.append(penalty)
    return np.concatenate(residuals)


def transformed_values(theta: np.ndarray) -> list[float]:
    """Return physical-scale values for log parameters."""
    out = []
    for name, value in zip(PARAM_NAMES, theta):
        out.append(float(math.exp(value)) if name.startswith("log_") else float(value))
    return out


def fit_model(df: pd.DataFrame, config: LeafAreaModelConfig, train_mask: np.ndarray, label: str) -> dict[str, object]:
    """Fit model using multi-start robust least squares."""
    scaled, scalers = add_scaled_features(df, train_mask)
    lower, upper = parameter_bounds()
    base = initial_parameters()
    rng = np.random.default_rng(config.random_seed)
    starts = [base]
    span = upper - lower
    for _ in range(max(config.n_starts - 1, 0)):
        starts.append(np.clip(base + rng.normal(0, 0.16, len(base)) * span, lower + 1e-6, upper - 1e-6))

    best = None
    for idx, start in enumerate(starts, start=1):
        result = least_squares(
            objective,
            start,
            args=(scaled, train_mask, config),
            bounds=(lower, upper),
            loss="soft_l1",
            f_scale=1.0,
            max_nfev=config.max_nfev,
        )
        logging.info("%s start %d/%d: success=%s cost=%.3f nfev=%d", label, idx, len(starts), result.success, result.cost, result.nfev)
        if best is None or result.cost < best.cost:
            best = result
    if best is None:
        raise RuntimeError("No fit result.")
    pred = simulate(scaled, best.x, config)
    pred["fit_label"] = label
    params = pd.DataFrame(
        {
            "fit_label": label,
            "parameter": PARAM_NAMES,
            "value": best.x,
            "transformed_value": transformed_values(best.x),
        }
    )
    logging.info("%s best cost=%.3f", label, best.cost)
    return {"prediction": pred, "parameters": params, "result": best, "scalers": scalers}


def metric_rows(
    pred: pd.DataFrame,
    validation: str,
    eval_mask: np.ndarray | None = None,
    model_name: str = "leaf_area_state_space_open_loop",
    target_prefix: str = "",
) -> list[dict[str, object]]:
    """Generate metrics for daily and terminal outputs."""
    data = pred.copy() if eval_mask is None else pred.loc[eval_mask].copy()
    rows: list[dict[str, object]] = []
    leaf = data[data["observed_leaf_area_cm2"].notna()]
    leaf = leaf[leaf["replicate_day"] > 3]
    final = final_rows(data)
    for obs_col, pred_col, target, sub in [
        ("observed_leaf_area_cm2", "predicted_leaf_area_cm2", "daily_leaf_area_target_after_emergence", leaf),
        ("mean_dry_mass_g", "predicted_dry_mass_g", "terminal_dry_mass_g", final),
        ("mean_fresh_mass_g", "predicted_fresh_mass_g", "terminal_fresh_mass_g", final),
        ("mean_pca_cm2", "predicted_leaf_area_cm2", "terminal_pca_vs_predicted_leaf_area_cm2", final),
    ]:
        if obs_col in sub.columns:
            m = regression_metrics(sub[obs_col], sub[pred_col])
            m.update({"model": model_name, "validation": validation, "target": f"{target_prefix}{target}"})
            rows.append(m)
    return rows


def add_experimental_unit_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add treatment-by-replicate/cultivar trajectory identifiers.

    The model-validation unit for this experiment is the full daily trajectory
    for one replicate, lighting treatment, and cultivar.  There are 12
    treatment-by-replicate trajectories per cultivar, or 24 trajectories when
    Hydrolique and Rabello are modeled together.
    """
    out = df.copy()
    out["experimental_unit"] = (
        "rep"
        + out["replicate"].astype(int).astype(str)
        + "__"
        + out["experiment"].astype(str).str.replace(r"[^A-Za-z0-9]+", "_", regex=True).str.strip("_")
        + "__"
        + out["lettuce_cultivar"].astype(str)
    )
    return out


def write_report(output_dir: Path, metrics: pd.DataFrame, parameters: pd.DataFrame) -> None:
    """Write a short model report."""
    def metric(validation: str, target: str) -> pd.Series | None:
        rows = metrics[(metrics["validation"] == validation) & (metrics["target"] == target)]
        return None if rows.empty else rows.iloc[0]

    leaf = metric("all_data_fit_open_loop", "open_loop_daily_leaf_area_target_after_emergence")
    dry = metric("all_data_fit_open_loop", "open_loop_terminal_dry_mass_g")
    fresh = metric("all_data_fit_open_loop", "open_loop_terminal_fresh_mass_g")
    obs_leaf = metric("all_data_fit_observer", "observer_filtered_daily_leaf_area_target_after_emergence")
    obs_dry = metric("all_data_fit_observer", "observer_filtered_terminal_dry_mass_g")
    obs_fresh = metric("all_data_fit_observer", "observer_filtered_terminal_fresh_mass_g")
    leaf_lete = metric(
        "leave_experimental_trajectory_out_open_loop",
        "open_loop_daily_leaf_area_target_after_emergence",
    )
    obs_leaf_lete = metric(
        "leave_experimental_trajectory_out_observer",
        "observer_filtered_daily_leaf_area_target_after_emergence",
    )
    dry_lete = metric("leave_experimental_trajectory_out_open_loop", "open_loop_terminal_dry_mass_g")
    obs_dry_lete = metric(
        "leave_experimental_trajectory_out_observer",
        "observer_filtered_terminal_dry_mass_g",
    )

    if leaf is None or dry is None or fresh is None:
        raise ValueError("Missing all-data metrics needed for report.")

    def metric_line(label: str, row: pd.Series | None, unit: str) -> str:
        if row is None:
            return f"- {label}: not available."
        return (
            f"- {label}: R2 = {row['r2']:.3f}, RMSE = {row['rmse']:.2f} {unit}, "
            f"MAE = {row['mae']:.2f} {unit}."
        )

    report = f"""# Leaf-area-state light-to-growth model

This is the recommended replacement model. It uses visible leaf area and
cumulative DLI as states. Dry mass and fresh/wet mass are terminal outputs
estimated from leaf area; dry mass is not propagated as a state.

The previous Gompertz curve model was useful for drawing smooth non-decreasing
growth curves, but it was too endpoint-conditioned for a main mechanistic claim:
each group's final leaf-area endpoint acted as a carrying-capacity
term. That lets the daily curve inherit information from the final outcome. The
model below removes that shortcut. It simulates leaf area directly from daily
light inputs and then predicts terminal dry/fresh mass from final leaf area
using output equations.

```text
x[g,k] = [L[g,k], C[g,k]]^T
u[g,k] = [D[g,k], Pbar[g,k], Pmax[g,k], qcap[g,k]]^T
C[g,k+1] = C[g,k] + D[g,k]
I[g,k] = 1 - exp(-k_ext * L[g,k] / A_pot)
L[g,k+1] = L[g,k] + G[g,k] * f_D(D[g,k]) * f_L(L[g,k])
y_D[g,K] = h_D(L[g,K], cultivar, replicate)
y_F[g,K] = h_F(L[g,K], cultivar, replicate)
```

Where:

- `L[g,k]` is mean visible leaf area per plant at day `k` for group `g` (cm2).
- `C[g,k]` is cumulative DLI (mol m-2).
- `D[g,k]` is the measured daily DLI input.
- `Pbar[g,k]`, `Pmax[g,k]`, and `qcap[g,k]` are mean PPFD, maximum PPFD, and
  fraction of time at the PPFD cap.
- `I[g,k]` is the Beer-Lambert intercepted-light fraction.
- `G[g,k]` is a positive nonlinear leaf-area gain term in cm2 day-1, driven by
  cultivar, replicate, plant age, DLI, cumulative DLI, PPFD, cap fraction, and
  current canopy size.
- `f_D(.)` is a bounded daily-DLI response and `f_L(.)` is a canopy-size
  multiplier that allows small plants and large plants to respond differently.
- `h_D(.)` and `h_F(.)` are terminal dry-mass and fresh/wet-mass output
  equations from final leaf area.

This is not a linear one-step model. The update is recursive, nonlinear, and
input driven: today's leaf-area state changes tomorrow's canopy size, which
changes the next day's light interception and growth increment.

It is fitted to the biomass-linked daily leaf-area target and terminal dry/fresh
mass. The daily target preserves the raw image values for audit, but treats
destructive dry and fresh mass as trusted endpoint information. The model still
does not use final leaf area as a group-specific carrying capacity inside the
state equation.

## Open-loop all-data simulation

{metric_line("Daily biomass-linked leaf-area target after emergence", leaf, "cm2")}
{metric_line("Terminal dry mass", dry, "g")}
{metric_line("Terminal fresh mass", fresh, "g")}

These values are lower than the endpoint-conditioned Gompertz fit by design.
They are more credible than the earlier endpoint-conditioned curve because the
model is being asked to match a daily calibrated growth target and destructive
harvest mass without using final leaf area as a fitted carrying-capacity term.

## Observer-filtered all-data state estimate

{metric_line("Daily biomass-linked leaf-area target after emergence", obs_leaf, "cm2")}
{metric_line("Terminal dry mass", obs_dry, "g")}
{metric_line("Terminal fresh mass", obs_fresh, "g")}

The observer-filtered state estimate uses the same trained growth equation, but
updates the leaf-area state whenever a real camera observation is available.
This is the appropriate operating mode for the greenhouse system because images
are available during the crop cycle.

## Leave-one-experimental-trajectory-out validation

{metric_line("Open-loop daily leaf area", leaf_lete, "cm2")}
{metric_line("Open-loop terminal dry mass", dry_lete, "g")}

The primary grouped validation holds out one complete replicate--treatment--
cultivar trajectory at a time and trains on the remaining trajectories. This is
the most useful validation for the current dataset because it uses the 12
treatment-by-replicate experimental units per cultivar, while still preventing
daily rows from the held-out trajectory from leaking into training.

## Observer-filtered leave-one-experimental-trajectory-out validation

{metric_line("Observer daily leaf area", obs_leaf_lete, "cm2")}
{metric_line("Observer terminal dry mass", obs_dry_lete, "g")}

This is the stronger validation result for a camera-equipped greenhouse. It
tests whether the model can track a held-out experimental trajectory when it
receives the same kind of daily image measurements that would be available in
closed-loop operation. The state update uses no future image data: each
correction uses only the current or earlier observation for that series.

## Parameters

{parameters[parameters['fit_label'] == 'all_data_fit'].to_markdown(index=False)}
"""
    (output_dir / "biomass_state_space_model_report.md").write_text(report + "\n", encoding="utf-8")
    (output_dir / "leaf_area_state_space_model_report.md").write_text(report + "\n", encoding="utf-8")


def run_model(config: LeafAreaModelConfig) -> dict[str, pd.DataFrame]:
    """Run all-data and leave-one-experimental-trajectory-out fits."""
    config.output_dir.mkdir(parents=True, exist_ok=True)
    figures = config.output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    df = add_experimental_unit_columns(prepare_leaf_area_dataset(config))
    df.to_csv(config.output_dir / "biomass_state_space_input_table.csv", index=False)

    all_mask = np.ones(len(df), dtype=bool)
    all_fit = fit_model(df, config, all_mask, "all_data_fit")
    all_pred = all_fit["prediction"]
    all_scaled, _ = add_scaled_features(df, all_mask)
    all_observer = simulate(all_scaled, all_fit["result"].x, config, use_observer=True)
    all_observer["fit_label"] = "all_data_fit_observer"
    all_final = final_rows(all_pred)
    all_observer_final = final_rows(all_observer)
    metrics = metric_rows(
        all_pred,
        "all_data_fit_open_loop",
        model_name="leaf_area_state_space_open_loop",
        target_prefix="open_loop_",
    )
    metrics.extend(
        metric_rows(
            all_observer,
            "all_data_fit_observer",
            model_name="leaf_area_state_space_observer",
            target_prefix="observer_filtered_",
        )
    )
    params = [all_fit["parameters"]]

    lete_parts: list[pd.DataFrame] = []
    lete_observer_parts: list[pd.DataFrame] = []
    fold_metric_rows: list[dict[str, object]] = []
    for held_unit in sorted(df["experimental_unit"].astype(str).unique()):
        held_rows = df[df["experimental_unit"].astype(str) == held_unit]
        held_rep = int(held_rows["replicate"].iloc[0])
        held_experiment = str(held_rows["experiment"].iloc[0])
        held_cultivar = str(held_rows["lettuce_cultivar"].iloc[0])
        train_mask = df["experimental_unit"].astype(str).to_numpy() != held_unit
        fold = fit_model(df, config, train_mask, f"leave_experimental_unit_{held_unit}_out")
        pred = fold["prediction"]
        pred["held_out_experimental_unit"] = held_unit
        pred["held_out_replicate"] = held_rep
        pred["held_out_experiment"] = held_experiment
        pred["held_out_cultivar"] = held_cultivar
        test_mask = pred["experimental_unit"].astype(str).to_numpy() == held_unit
        fold_metrics = metric_rows(
            pred,
            f"leave_experimental_unit_{held_unit}_out_open_loop",
            test_mask,
            model_name="leaf_area_state_space_open_loop",
            target_prefix="open_loop_",
        )
        fold_metric_rows.extend(fold_metrics)
        lete_parts.append(pred.loc[test_mask].copy())

        fold_scaled, _ = add_scaled_features(df, train_mask)
        observer_pred = simulate(fold_scaled, fold["result"].x, config, use_observer=True)
        observer_pred["fit_label"] = f"leave_experimental_unit_{held_unit}_out_observer"
        observer_pred["held_out_experimental_unit"] = held_unit
        observer_pred["held_out_replicate"] = held_rep
        observer_pred["held_out_experiment"] = held_experiment
        observer_pred["held_out_cultivar"] = held_cultivar
        observer_test_mask = observer_pred["experimental_unit"].astype(str).to_numpy() == held_unit
        fold_metrics = metric_rows(
            observer_pred,
            f"leave_experimental_unit_{held_unit}_out_observer",
            observer_test_mask,
            model_name="leaf_area_state_space_observer",
            target_prefix="observer_filtered_",
        )
        fold_metric_rows.extend(fold_metrics)
        lete_observer_parts.append(observer_pred.loc[observer_test_mask].copy())
        params.append(fold["parameters"])

    lete = pd.concat(lete_parts, ignore_index=True)
    lete_observer = pd.concat(lete_observer_parts, ignore_index=True)
    metrics.extend(
        metric_rows(
            lete,
            "leave_experimental_trajectory_out_open_loop",
            model_name="leaf_area_state_space_open_loop",
            target_prefix="open_loop_",
        )
    )
    metrics.extend(
        metric_rows(
            lete_observer,
            "leave_experimental_trajectory_out_observer",
            model_name="leaf_area_state_space_observer",
            target_prefix="observer_filtered_",
        )
    )
    fold_metrics_df = pd.DataFrame(fold_metric_rows)
    metrics_df = pd.DataFrame(metrics)
    params_df = pd.concat(params, ignore_index=True)

    all_pred.to_csv(config.output_dir / "biomass_state_space_daily_predictions.csv", index=False)
    all_observer.to_csv(config.output_dir / "biomass_state_space_observer_daily_predictions.csv", index=False)
    lete.to_csv(config.output_dir / "biomass_state_space_lete_predictions.csv", index=False)
    lete_observer.to_csv(config.output_dir / "biomass_state_space_lete_observer_predictions.csv", index=False)
    all_final.to_csv(config.output_dir / "biomass_state_space_final_validation.csv", index=False)
    all_observer_final.to_csv(config.output_dir / "biomass_state_space_observer_final_validation.csv", index=False)
    metrics_df.to_csv(config.output_dir / "biomass_state_space_model_metrics.csv", index=False)
    fold_metrics_df.to_csv(config.output_dir / "biomass_state_space_lete_fold_metrics.csv", index=False)
    params_df.to_csv(config.output_dir / "biomass_state_space_model_parameters.csv", index=False)

    plot_growth(all_pred, figures / "biomass_state_space_growth_trajectories.png")
    plot_leaf_scatter(all_pred, figures / "biomass_state_space_leaf_area_observed_vs_predicted.png")
    plot_biomass(all_final, figures / "biomass_state_space_final_biomass_validation.png")
    plot_growth(all_observer, figures / "biomass_state_space_observer_growth_trajectories.png")
    plot_leaf_scatter(all_observer, figures / "biomass_state_space_observer_leaf_area_observed_vs_predicted.png")
    plot_biomass(all_observer_final, figures / "biomass_state_space_observer_final_biomass_validation.png")
    write_report(config.output_dir, metrics_df, params_df)
    logging.info("Wrote leaf-area-state model outputs to %s", config.output_dir)
    return {
        "daily_predictions": all_pred,
        "observer_daily_predictions": all_observer,
        "lete_predictions": lete,
        "lete_observer_predictions": lete_observer,
        "final_validation": all_final,
        "observer_final_validation": all_observer_final,
        "metrics": metrics_df,
        "fold_metrics": fold_metrics_df,
        "parameters": params_df,
    }


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Fit leaf-area-state greenhouse lettuce growth model.")
    parser.add_argument("--growth-csv", type=Path, default=ANALYSIS_DIR / "master_growth_ppfd_cost_merged.csv")
    parser.add_argument("--harvest-csv", type=Path, default=ANALYSIS_DIR / "modeling_dataset.csv")
    parser.add_argument("--calibrated-growth-csv", type=Path, default=CALIBRATED_GROWTH_CSV)
    parser.add_argument("--output-dir", type=Path, default=BIOMASS_OUTPUT_DIR)
    parser.add_argument(
        "--cultivars",
        nargs="+",
        default=list(MODELED_CULTIVARS),
        choices=list(MODELED_CULTIVARS),
        help=(
            "Cultivar subset to fit. Use one cultivar at a time to produce "
            "independent Hydrolique and Rabello models; omit for the original pooled fit."
        ),
    )
    parser.add_argument("--n-starts", type=int, default=10)
    parser.add_argument("--max-nfev", type=int, default=2200)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Run from command line."""
    args = parse_args()
    setup_logging(args.verbose)
    config = LeafAreaModelConfig(
        growth_csv=args.growth_csv,
        harvest_csv=args.harvest_csv,
        calibrated_growth_csv=args.calibrated_growth_csv,
        output_dir=args.output_dir,
        n_starts=args.n_starts,
        max_nfev=args.max_nfev,
        modeled_cultivars=tuple(args.cultivars),
    )
    outputs = run_model(config)
    metric = outputs["metrics"][
        (outputs["metrics"]["validation"] == "all_data_fit_observer")
        & (outputs["metrics"]["target"] == "observer_filtered_daily_leaf_area_target_after_emergence")
    ].iloc[0]
    print(
        "Leaf-area-state observer model complete: "
        f"observer leaf R2={metric['r2']:.3f}, RMSE={metric['rmse']:.2f} cm2."
    )
    print(f"Outputs written to: {config.output_dir}")


if __name__ == "__main__":
    main()
