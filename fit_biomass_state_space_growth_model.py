#!/usr/bin/env python3
"""Fit an intraday-PPFD-vector two-state model for greenhouse lettuce.

This is the stronger replacement for the endpoint-conditioned Gompertz curve
fit and remains compatible with earlier model-output folders.

The dynamic states used for control are visible leaf area and a bounded
recent-light acclimation state. Destructive harvest dry and fresh mass are
retained as terminal outputs correlated with leaf area; neither biomass
measurement is propagated as a state.

Control form for group g and day k:

    x[g,k] = [L[g,k], q[g,k]]^T
    u[g,k] = p[g,k] = [P[g,k,0], ..., P[g,k,287]]^T

    R[g,k] = intraday_response(p[g,k])
    q[g,k+1] = q[g,k] + lambda_q * (R[g,k] - q[g,k])
    L[g,k+1] = L[g,k] + G[g,k] * R[g,k] * f_L(L[g,k]) * f_q(q[g,k], q[g,k+1])

Outputs:

    y_L[g,k] = L[g,k]                       daily image leaf area
    y_D[g,K] = h_D(L[g,K], cultivar, rep)   terminal dry mass
    y_F[g,K] = h_F(L[g,K], cultivar, rep)   terminal fresh mass

The model is fitted to the Hydrolique/Rabello image-growth target plus
terminal dry and fresh mass. It does not use a group-specific final leaf-area
carrying capacity, daily DLI, or summary PPFD statistics inside the state
equation.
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
    POT_AREA_CM2,
    StateSpaceConfig,
    final_rows,
    numeric,
    plot_biomass,
    plot_growth,
    plot_leaf_scatter,
    prepare_dataset,
    regression_metrics,
    setup_logging,
)


BIOMASS_OUTPUT_DIR = ANALYSIS_DIR / "biomass_state_space_growth_model"
CALIBRATED_GROWTH_CSV = (
    ANALYSIS_DIR
    / "manuscript_smart_agricultural_technology"
    / "harvest_calibrated_growth_timeseries.csv"
)
INTRADAY_PPFD_CSV = (
    ANALYSIS_DIR
    / "intraday_ppfd_vectors"
    / "intraday_ppfd_vectors_5min.csv"
)
PPFD_VECTOR_BINS = 288
PPFD_SAMPLE_MINUTES = 5.0
PPFD_REFERENCE_DAY_HOURS = 16.0
FIXED_INDUCTION_MINUTES = PPFD_SAMPLE_MINUTES
DEFAULT_ACCLIMATION_TIME_DAYS = 3.0
ACCLIMATION_REFERENCE = 0.5
PPFD_COLUMNS = [f"ppfd_{index:03d}" for index in range(PPFD_VECTOR_BINS)]
CLOCK_HOURS = ((4.5 + np.arange(PPFD_VECTOR_BINS) * PPFD_SAMPLE_MINUTES / 60.0) % 24.0)
MODELED_CULTIVARS = ("Hydrolique", "Rabello")

PARAM_NAMES = [
    "log_initial_leaf_area_cm2",
    "log_base_leaf_gain_cm2_per_day",
    "leaf_gain_replicate_2_offset",
    "leaf_gain_age",
    "leaf_gain_self_shading",
    "light_acclimation_sensitivity",
    "log_ppfd_response_scale",
    "dry_intercept",
    "dry_log_leaf_area",
    "dry_replicate_2_offset",
    "fresh_intercept",
    "fresh_log_leaf_area",
    "fresh_replicate_2_offset",
]


@dataclass
class LeafAreaModelConfig(StateSpaceConfig):
    """Configuration for the leaf-area-state model."""

    output_dir: Path = BIOMASS_OUTPUT_DIR
    calibrated_growth_csv: Path = CALIBRATED_GROWTH_CSV
    intraday_ppfd_csv: Path = INTRADAY_PPFD_CSV
    n_starts: int = 10
    max_nfev: int = 2200
    leaf_sigma_cm2: float = 16.0
    dry_sigma_g: float = 0.18
    fresh_sigma_g: float = 6.0
    parameter_l2_weight: float = 0.02
    observer_up_gain: float = 0.85
    observer_down_gain: float = 0.35
    acclimation_time_days: float = DEFAULT_ACCLIMATION_TIME_DAYS
    initial_parameters_csv: Path | None = None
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
        return merge_intraday_ppfd(df, config.intraday_ppfd_csv)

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
        return merge_intraday_ppfd(df, config.intraday_ppfd_csv)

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
    return merge_intraday_ppfd(df, config.intraday_ppfd_csv)


def merge_intraday_ppfd(df: pd.DataFrame, vector_csv: Path) -> pd.DataFrame:
    """Merge one complete 288-bin incident-PPFD vector into each daily row."""
    if not vector_csv.exists():
        raise FileNotFoundError(
            f"Intraday PPFD vectors not found at {vector_csv}. "
            "Run build_intraday_ppfd_vectors.py first."
        )
    vectors = pd.read_csv(vector_csv)
    required = [
        "date",
        "replicate",
        "replicate_day",
        "experiment",
        "vector_quality",
        "reconstructed_bins",
        *PPFD_COLUMNS,
    ]
    missing = [column for column in required if column not in vectors.columns]
    if missing:
        raise ValueError(f"Intraday PPFD table is missing columns: {missing}")
    vectors = vectors[required + [
        column
        for column in vectors.columns
        if column.startswith("diagnostic_")
    ]].copy()
    vectors["date"] = pd.to_datetime(vectors["date"], errors="coerce")
    keys = ["date", "replicate", "replicate_day", "experiment"]
    if vectors.duplicated(keys).any():
        raise ValueError("Intraday PPFD table contains duplicate treatment-day vectors")
    out = df.merge(vectors, on=keys, how="left", validate="many_to_one")
    absent = out[PPFD_COLUMNS].isna().any(axis=1)
    if absent.any():
        examples = out.loc[absent, keys].drop_duplicates().head(8).to_dict("records")
        raise ValueError(f"Missing intraday PPFD vectors after merge: {examples}")
    out[PPFD_COLUMNS] = out[PPFD_COLUMNS].apply(pd.to_numeric, errors="coerce")
    if out[PPFD_COLUMNS].isna().any().any():
        raise ValueError("Intraday PPFD vectors contain nonnumeric values")
    logging.info(
        "Merged %d daily rows with %d-bin PPFD vectors; %d rows use a partly reconstructed vector.",
        len(out),
        len(PPFD_COLUMNS),
        int((out["vector_quality"] != "complete").sum()),
    )
    return out


def add_model_features(
    df: pd.DataFrame,
    train_mask: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Scale plant age using training rows; PPFD remains an unscaled vector."""
    out = df.copy()
    age = np.log1p(out["replicate_day"].astype(float))
    train_age = age[np.asarray(train_mask)]
    mean = float(train_age.mean())
    standard_deviation = float(train_age.std(ddof=0))
    if not np.isfinite(standard_deviation) or standard_deviation <= 0:
        standard_deviation = 1.0
    out["age_log"] = age
    out["z_age_log"] = (age - mean) / standard_deviation
    return out, {"age_log_mean": mean, "age_log_sd": standard_deviation}


def initial_parameters() -> np.ndarray:
    """Return plausible starting parameters."""
    values = {
        "log_initial_leaf_area_cm2": math.log(1.2),
        "log_base_leaf_gain_cm2_per_day": math.log(12.0),
        "leaf_gain_replicate_2_offset": 0.05,
        "leaf_gain_age": 0.20,
        "leaf_gain_self_shading": -0.15,
        "light_acclimation_sensitivity": 0.0,
        "log_ppfd_response_scale": math.log(300.0),
        "dry_intercept": math.log(1.6),
        "dry_log_leaf_area": 1.0,
        "dry_replicate_2_offset": 0.05,
        "fresh_intercept": math.log(38.0),
        "fresh_log_leaf_area": 1.0,
        "fresh_replicate_2_offset": 0.12,
    }
    return np.array([values[name] for name in PARAM_NAMES], dtype=float)


def parameter_bounds() -> tuple[np.ndarray, np.ndarray]:
    """Bounds that keep the model biologically plausible."""
    lower = {
        "log_initial_leaf_area_cm2": math.log(0.05),
        "log_base_leaf_gain_cm2_per_day": math.log(0.05),
        "leaf_gain_replicate_2_offset": -2.0,
        "leaf_gain_age": -4.0,
        "leaf_gain_self_shading": -3.0,
        "light_acclimation_sensitivity": -2.0,
        "log_ppfd_response_scale": math.log(50.0),
        "dry_intercept": math.log(0.05),
        "dry_log_leaf_area": 0.30,
        "dry_replicate_2_offset": -1.5,
        "fresh_intercept": math.log(1.0),
        "fresh_log_leaf_area": 0.30,
        "fresh_replicate_2_offset": -1.5,
    }
    upper = {
        "log_initial_leaf_area_cm2": math.log(12.0),
        "log_base_leaf_gain_cm2_per_day": math.log(300.0),
        "leaf_gain_replicate_2_offset": 2.0,
        "leaf_gain_age": 4.0,
        "leaf_gain_self_shading": 3.0,
        "light_acclimation_sensitivity": 2.0,
        "log_ppfd_response_scale": math.log(1200.0),
        "dry_intercept": math.log(8.0),
        "dry_log_leaf_area": 3.00,
        "dry_replicate_2_offset": 1.5,
        "fresh_intercept": math.log(130.0),
        "fresh_log_leaf_area": 3.00,
        "fresh_replicate_2_offset": 1.5,
    }
    return np.array([lower[name] for name in PARAM_NAMES]), np.array([upper[name] for name in PARAM_NAMES])


def load_initial_parameters(path: Path | None, cultivar: str) -> np.ndarray:
    """Load a compatible all-data parameter vector, preserving new defaults.

    This supports warm-starting the augmented model from the saved one-state
    solution. Parameters absent from the source, including the new acclimation
    sensitivity, retain their current defaults.
    """
    values = initial_parameters()
    if path is None:
        return values
    if not path.exists():
        raise FileNotFoundError(f"Initial parameter CSV not found: {path}")
    table = pd.read_csv(path)
    if "fit_label" in table.columns:
        table = table[table["fit_label"].astype(str).eq("all_data_fit")]
    for cultivar_column in ("independent_model_cultivar", "cultivar"):
        if cultivar_column in table.columns:
            table = table[table[cultivar_column].astype(str).eq(cultivar)]
            break
    if "parameter" not in table.columns or "value" not in table.columns:
        raise ValueError("Initial parameter CSV must contain 'parameter' and 'value' columns")
    by_name = table.drop_duplicates("parameter").set_index("parameter")["value"]
    loaded = 0
    for index, name in enumerate(PARAM_NAMES):
        if name in by_name.index and np.isfinite(float(by_name.loc[name])):
            values[index] = float(by_name.loc[name])
            loaded += 1
    logging.info("Warm-started %d/%d parameters for %s from %s", loaded, len(PARAM_NAMES), cultivar, path)
    return values


def dry_mass_from_leaf_area(row: pd.Series, leaf_area_cm2: float, params: dict[str, float]) -> float:
    """Terminal dry-mass output equation from the leaf-area state."""
    replicate = params["dry_replicate_2_offset"] if int(row["replicate"]) == 2 else 0.0
    log_dry = (
        params["dry_intercept"]
        + params["dry_log_leaf_area"] * math.log(max(leaf_area_cm2, 1e-6) / 100.0)
        + replicate
    )
    return float(np.clip(math.exp(log_dry), 0.0, 12.0))


def fresh_mass_from_leaf_area(row: pd.Series, leaf_area_cm2: float, params: dict[str, float]) -> float:
    """Terminal fresh/wet-mass output equation from the leaf-area state."""
    replicate = params["fresh_replicate_2_offset"] if int(row["replicate"]) == 2 else 0.0
    log_fresh = (
        params["fresh_intercept"]
        + params["fresh_log_leaf_area"] * math.log(max(leaf_area_cm2, 1e-6) / 100.0)
        + replicate
    )
    return float(np.clip(math.exp(log_fresh), 0.0, 180.0))


def intraday_photoresponses(
    ppfd_matrix: np.ndarray,
    params: dict[str, float],
) -> dict[str, np.ndarray | float]:
    """Integrate all complete five-minute PPFD vectors into growth responses.

    Incident sunlight-plus-LED PPFD is not hard-clipped. A saturating response
    represents declining marginal photosynthetic return at high PPFD. A
    first-order induction state penalizes abrupt increases after low light, and
    each day's full sequence is retained, so LED timing matters through its
    overlap with sunlight, saturation, and short-term induction dynamics.
    """
    ppfd = np.maximum(np.asarray(ppfd_matrix, dtype=float), 0.0)
    if ppfd.ndim != 2 or ppfd.shape[1] != PPFD_VECTOR_BINS:
        raise ValueError(
            f"Expected an N x {PPFD_VECTOR_BINS} PPFD matrix, got {ppfd.shape}"
        )
    response_scale = math.exp(params["log_ppfd_response_scale"])
    induction_minutes = FIXED_INDUCTION_MINUTES
    target = 1.0 - np.exp(-ppfd / response_scale)
    induction_fraction = 1.0 - math.exp(-PPFD_SAMPLE_MINUTES / induction_minutes)
    induction_state = np.zeros(ppfd.shape[0], dtype=float)
    realized = np.zeros_like(target)
    for index in range(PPFD_VECTOR_BINS):
        target_value = target[:, index]
        induction_state += induction_fraction * (target_value - induction_state)
        realized[:, index] = np.minimum(target_value, np.maximum(induction_state, 0.0))

    weighted_response = realized
    step_hours = PPFD_SAMPLE_MINUTES / 60.0
    normalization = PPFD_REFERENCE_DAY_HOURS
    morning = (CLOCK_HOURS >= 4.5) & (CLOCK_HOURS < 11.0)
    afternoon = (CLOCK_HOURS >= 11.0) & (CLOCK_HOURS < 17.0)
    evening = ~(morning | afternoon)
    return {
        "total": weighted_response.sum(axis=1) * step_hours / normalization,
        "morning": weighted_response[:, morning].sum(axis=1) * step_hours / normalization,
        "afternoon": weighted_response[:, afternoon].sum(axis=1) * step_hours / normalization,
        "evening": weighted_response[:, evening].sum(axis=1) * step_hours / normalization,
        # Pre-induction integral retained only as a diagnostic/ML residual
        # feature; the state equation uses the induction-filtered total above.
        "unweighted": target.sum(axis=1) * step_hours / normalization,
        "ppfd_response_scale": response_scale,
        "induction_time_minutes": induction_minutes,
        "diurnal_peak_clock_hour": np.nan,
    }


def simulate(
    df: pd.DataFrame,
    theta: np.ndarray,
    config: LeafAreaModelConfig,
    use_observer: bool = False,
) -> pd.DataFrame:
    """Simulate leaf-area/acclimation states and terminal biomass outputs.

    The acclimation state is a first-order, multi-day memory of the bounded
    effective intraday light response. It is not an additional biomass pool.
    The camera observer corrects leaf area only; acclimation continues to evolve
    from the exogenous PPFD vector so image noise cannot directly reset it.
    """
    params = dict(zip(PARAM_NAMES, theta))
    if not np.isfinite(config.acclimation_time_days) or config.acclimation_time_days <= 0:
        raise ValueError("acclimation_time_days must be a positive finite value")
    acclimation_fraction = 1.0 - math.exp(-1.0 / config.acclimation_time_days)
    rows: list[dict[str, object]] = []
    initial_leaf = math.exp(params["log_initial_leaf_area_cm2"])
    response_arrays = intraday_photoresponses(
        df[PPFD_COLUMNS].to_numpy(dtype=float),
        params,
    )
    response_positions = pd.Series(np.arange(len(df)), index=df.index)
    output_source_columns = [column for column in df.columns if column not in PPFD_COLUMNS]

    for _, group in df.groupby(GROUP_COLS, sort=False):
        group = group.sort_values("replicate_day")
        leaf_state = 0.0
        acclimation_state = 0.0
        cumulative_effective_response = 0.0
        previous_leaf = 0.0
        for row_index, row in group.iterrows():
            day = int(row["replicate_day"])
            position = int(response_positions.loc[row_index])
            photoresponse = {
                key: (float(value[position]) if isinstance(value, np.ndarray) else float(value))
                for key, value in response_arrays.items()
            }
            cumulative_effective_response += photoresponse["total"]
            acclimation_start = acclimation_state
            acclimation_next = acclimation_start + acclimation_fraction * (
                photoresponse["total"] - acclimation_start
            )
            acclimation_next = float(np.clip(acclimation_next, 0.0, 1.0))
            acclimation_midpoint = 0.5 * (acclimation_start + acclimation_next)
            light_acclimation_multiplier = math.exp(
                params["light_acclimation_sensitivity"]
                * (acclimation_midpoint - ACCLIMATION_REFERENCE)
            )
            light_acclimation_multiplier = float(
                np.clip(light_acclimation_multiplier, 0.50, 2.00)
            )
            leaf_start = leaf_state
            observer_action = "not_used"
            observed_leaf_state = np.nan
            if day <= config.emergence_zero_days:
                leaf = 0.0
                leaf_forecast = 0.0
                leaf_gain = 0.0
                intercepted_fraction = 0.0
                delta_leaf = 0.0
                canopy_multiplier = 0.0
            else:
                if leaf_state <= 0:
                    leaf_state = initial_leaf
                intercepted_fraction = 1.0 - math.exp(
                    -0.75 * max(leaf_state, 0.0) / POT_AREA_CM2
                )
                intercepted_fraction = min(max(intercepted_fraction, 0.0), 0.995)
                leaf_gain_eta = (
                    params["log_base_leaf_gain_cm2_per_day"]
                    + (params["leaf_gain_replicate_2_offset"] if int(row["replicate"]) == 2 else 0.0)
                    + params["leaf_gain_age"] * float(row["z_age_log"])
                    + params["leaf_gain_self_shading"] * math.log1p(max(leaf_state, 0.0) / POT_AREA_CM2)
                )
                leaf_gain = float(np.clip(math.exp(leaf_gain_eta), 0.0, 400.0))
                canopy_multiplier = 0.20 + math.sqrt(max(leaf_state, 0.0) / POT_AREA_CM2)
                canopy_multiplier = float(np.clip(canopy_multiplier, 0.20, 2.25))
                delta_leaf = max(
                    leaf_gain
                    * photoresponse["total"]
                    * canopy_multiplier
                    * light_acclimation_multiplier,
                    0.0,
                )
                leaf_state += delta_leaf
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
            acclimation_state = acclimation_next
            predicted_dry = dry_mass_from_leaf_area(row, leaf, params) if leaf > 0 else 0.0
            predicted_fresh = fresh_mass_from_leaf_area(row, leaf, params) if leaf > 0 else 0.0
            out = row[output_source_columns].to_dict()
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
                    "cumulative_effective_ppfd_response": cumulative_effective_response,
                    "light_acclimation_state_start": acclimation_start,
                    "light_acclimation_state": acclimation_next,
                    "light_acclimation_state_midpoint": acclimation_midpoint,
                    "light_acclimation_multiplier": light_acclimation_multiplier,
                    "fixed_acclimation_time_days": config.acclimation_time_days,
                    "acclimation_update_fraction": acclimation_fraction,
                    "predicted_leaf_gain_cm2_per_day": leaf_gain,
                    "intraday_effective_ppfd_response": photoresponse["total"],
                    "intraday_unweighted_ppfd_response": photoresponse["unweighted"],
                    "intraday_morning_response": photoresponse["morning"],
                    "intraday_afternoon_response": photoresponse["afternoon"],
                    "intraday_evening_response": photoresponse["evening"],
                    "fitted_ppfd_response_scale": photoresponse["ppfd_response_scale"],
                    "fitted_induction_time_minutes": photoresponse["induction_time_minutes"],
                    "fitted_diurnal_peak_clock_hour": photoresponse["diurnal_peak_clock_hour"],
                    "leaf_canopy_multiplier": canopy_multiplier,
                    "diagnostic_intercepted_light_fraction": intercepted_fraction,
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
            final["predicted_fresh_mass_g"].to_numpy(dtype=float)
            - final["mean_fresh_mass_g"].to_numpy(dtype=float)
        )
        / config.fresh_sigma_g
    )

    baseline = initial_parameters()
    penalty = config.parameter_l2_weight * (theta - baseline)
    penalty[:2] *= 0.25
    for parameter_name in (
        "log_ppfd_response_scale",
        "light_acclimation_sensitivity",
    ):
        penalty[PARAM_NAMES.index(parameter_name)] *= 2.0
    residuals.append(penalty)
    return np.concatenate(residuals)


def transformed_values(theta: np.ndarray) -> list[float]:
    """Return physical-scale values for log parameters."""
    out = []
    for name, value in zip(PARAM_NAMES, theta):
        out.append(float(math.exp(value)) if name.startswith("log_") else float(value))
    return out


def fit_model(
    df: pd.DataFrame,
    config: LeafAreaModelConfig,
    train_mask: np.ndarray,
    label: str,
    initial_theta: np.ndarray | None = None,
    n_starts: int | None = None,
) -> dict[str, object]:
    """Fit model using multi-start robust least squares."""
    scaled, scalers = add_model_features(df, train_mask)
    lower, upper = parameter_bounds()
    base = initial_parameters() if initial_theta is None else np.asarray(initial_theta, dtype=float)
    base = np.clip(base, lower + 1e-6, upper - 1e-6)
    rng = np.random.default_rng(config.random_seed)
    starts = [base]
    span = upper - lower
    requested_starts = config.n_starts if n_starts is None else n_starts
    for _ in range(max(requested_starts - 1, 0)):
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


def write_report(
    output_dir: Path,
    metrics: pd.DataFrame,
    parameters: pd.DataFrame,
    config: LeafAreaModelConfig,
) -> None:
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

    report = f"""# Intraday-PPFD-vector leaf-area/acclimation state model

The propagated state vector contains visible leaf area and a bounded recent-
light acclimation state. Dry and fresh mass are terminal outputs correlated
with final leaf area; neither is propagated as a state. Each daily control
input is the complete 288-element five-minute PPFD vector, beginning at 04:30,
rather than daily DLI or mean PPFD.

```text
x[g,k] = [L[g,k], q[g,k]]^T
p[g,k] = [P[g,k,0], ..., P[g,k,287]]^T
s[g,k,j] = 1 - exp(-P[g,k,j] / P_s)
a[g,k,j+1] = a[g,k,j] + lambda * (s[g,k,j] - a[g,k,j])
R[g,k] = (Delta_t / 16 h) * sum_j min(s[g,k,j], a[g,k,j+1])
q[g,k+1] = q[g,k] + lambda_q * (R[g,k] - q[g,k])
f_q[g,k] = exp(theta_q * ((q[g,k] + q[g,k+1])/2 - q_ref))
L[g,k+1] = L[g,k] + G[g,k] * R[g,k] * f_L(L[g,k]) * f_q[g,k]
y_D[g,K] = h_D(L[g,K], replicate)
y_F[g,K] = h_F(L[g,K], replicate)
```

`P[g,k,j]` is un-clipped incident sunlight plus commanded LED PPFD. The smooth
saturation function represents declining marginal light response, while the
fixed five-minute induction state penalizes abrupt transitions after low-light
periods. Peak timing therefore matters through the actual sunlight--LED
overlap, saturation, and sequence, without a freely fitted clock-time weight.
Daily DLI and mean or maximum PPFD are retained only as descriptive diagnostics.
The multi-day state follows the effective response with a fixed
{config.acclimation_time_days:.1f}-day time constant. Its fitted sensitivity
allows sustained recent light to alter apparent leaf expansion without treating
dry mass as a hidden state. The reference value q_ref={ACCLIMATION_REFERENCE:.1f}
only centers this multiplier and has no physical unit.

The positive gain `G[g,k]` depends on plant age, replicate, and the current leaf
state. The canopy multiplier `f_L` changes the response as the visible canopy
expands. Separate parameter vectors are fitted for Hydrolique and Rabello. The
model is recursive and nonlinear: the current state changes the next increment,
and every five-minute light sample contributes through the intraday response.

The fitting target preserves the image-derived series and uses the destructive
harvest measurements to support the terminal scale. No treatment-specific final
leaf-area endpoint is used as a carrying-capacity input.

## Open-loop all-data simulation

{metric_line("Daily biomass-linked leaf-area target after emergence", leaf, "cm2")}
{metric_line("Terminal dry mass", dry, "g")}
{metric_line("Terminal fresh mass", fresh, "g")}

These values describe a genuine forward simulation from measured intraday light
rather than a curve forced through each treatment's final endpoint.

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
    initial_theta = load_initial_parameters(
        config.initial_parameters_csv,
        config.modeled_cultivars[0] if len(config.modeled_cultivars) == 1 else "Hydrolique",
    )
    all_fit = fit_model(df, config, all_mask, "all_data_fit", initial_theta=initial_theta)
    all_pred = all_fit["prediction"]
    all_scaled, _ = add_model_features(df, all_mask)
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
        fold = fit_model(
            df,
            config,
            train_mask,
            f"leave_experimental_unit_{held_unit}_out",
            initial_theta=all_fit["result"].x,
            n_starts=1,
        )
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

        fold_scaled, _ = add_model_features(df, train_mask)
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
    write_report(config.output_dir, metrics_df, params_df, config)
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
    parser.add_argument("--intraday-ppfd-csv", type=Path, default=INTRADAY_PPFD_CSV)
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
    parser.add_argument(
        "--acclimation-time-days",
        type=float,
        default=DEFAULT_ACCLIMATION_TIME_DAYS,
        help="Fixed time constant for the bounded recent-light state (default: 3 days).",
    )
    parser.add_argument(
        "--initial-parameters-csv",
        type=Path,
        default=None,
        help="Optional compatible parameter CSV used to warm-start the all-data fit.",
    )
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
        intraday_ppfd_csv=args.intraday_ppfd_csv,
        output_dir=args.output_dir,
        n_starts=args.n_starts,
        max_nfev=args.max_nfev,
        acclimation_time_days=args.acclimation_time_days,
        initial_parameters_csv=args.initial_parameters_csv,
        modeled_cultivars=tuple(args.cultivars),
    )
    outputs = run_model(config)
    metric = outputs["metrics"][
        (outputs["metrics"]["validation"] == "all_data_fit_observer")
        & (outputs["metrics"]["target"] == "observer_filtered_daily_leaf_area_target_after_emergence")
    ].iloc[0]
    print(
        "Leaf-area/acclimation-state observer model complete: "
        f"observer leaf R2={metric['r2']:.3f}, RMSE={metric['rmse']:.2f} cm2."
    )
    print(f"Outputs written to: {config.output_dir}")


if __name__ == "__main__":
    main()
