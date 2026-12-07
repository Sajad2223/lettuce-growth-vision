#!/usr/bin/env python3
"""Fit a control-oriented state-space growth model for the lettuce experiment.

This model is intentionally different from the earlier harvest-endpoint
Gompertz curve fit.  It does not use each group's final leaf area as a carrying
capacity inside the state equation.  Instead, it treats plant dry biomass and
leaf area as daily states driven by measured light inputs, then checks the
terminal state against destructive dry/fresh mass measurements.

State, input, and output definitions for group g on day k:

    x[g,k] = [B[g,k], L[g,k], C[g,k]]^T
    u[g,k] = [D[g,k], Pbar[g,k], Pmax[g,k], qcap[g,k]]^T
    y[g,k] = L[g,k]

where B is dry biomass per plant (g), L is leaf area (cm^2), C is cumulative
DLI (mol m^-2), D is daily DLI, Pbar is mean PPFD, Pmax is maximum PPFD, and
qcap is the fraction of the day at the LED PPFD cap.

The daily update is a reduced radiation-use-efficiency model:

    C[k+1] = C[k] + D[k]
    I[k] = 1 - exp(-k_ext * L[k] / A_pot)
    dB[k] = RUE[k] * D[k] * A_pot_m2 * I[k]
    B[k+1] = B[k] + dB[k]
    L[k+1] = L[k] + SLA_inc[k] * dB[k]

RUE and SLA_inc are positive nonlinear functions of cultivar, replicate, plant
age, DLI, cumulative DLI, PPFD, and cap fraction.  The model is fitted jointly
to real image leaf-area observations and terminal dry/fresh mass.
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
ANALYSIS_DIR = ROOT / "analysis_outputs" / "experiment1_growth_ppfd_cost"
OUTPUT_DIR = ANALYSIS_DIR / "state_space_growth_model"

GROUP_COLS = ["replicate", "experiment", "lettuce_cultivar"]
TREATMENT_ORDER = [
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

POT_DIAMETER_IN = 4.0
POT_AREA_CM2 = math.pi * (POT_DIAMETER_IN * 2.54 / 2.0) ** 2
POT_AREA_M2 = POT_AREA_CM2 / 10_000.0
EPS = 1e-9


@dataclass
class StateSpaceConfig:
    """Configuration for fitting the state-space crop-growth model."""

    growth_csv: Path = ANALYSIS_DIR / "master_growth_ppfd_cost_merged.csv"
    harvest_csv: Path = ANALYSIS_DIR / "modeling_dataset.csv"
    output_dir: Path = OUTPUT_DIR
    emergence_zero_days: int = 3
    n_starts: int = 10
    random_seed: int = 42
    max_nfev: int = 2500
    leaf_sigma_cm2: float = 18.0
    dry_sigma_g: float = 0.22
    fresh_log_sigma: float = 0.18
    parameter_l2_weight: float = 0.025


def setup_logging(verbose: bool = False) -> None:
    """Configure console logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")


def softplus(values: np.ndarray | float) -> np.ndarray | float:
    """Numerically stable softplus."""
    return np.log1p(np.exp(-np.abs(values))) + np.maximum(values, 0)


def numeric(series: pd.Series) -> pd.Series:
    """Convert a Series to numeric with invalid entries as NaN."""
    return pd.to_numeric(series, errors="coerce")


def zscore(series: pd.Series, train_mask: pd.Series | np.ndarray) -> tuple[pd.Series, float, float]:
    """Return z-scored values using train rows only."""
    train = series.loc[train_mask] if isinstance(train_mask, pd.Series) else series[np.asarray(train_mask)]
    mean = float(train.mean())
    sd = float(train.std(ddof=0))
    if not np.isfinite(sd) or sd <= 0:
        sd = 1.0
    return (series - mean) / sd, mean, sd


def prepare_dataset(config: StateSpaceConfig) -> pd.DataFrame:
    """Load daily light/growth rows and terminal harvest observations."""
    if not config.growth_csv.exists():
        raise FileNotFoundError(config.growth_csv)
    if not config.harvest_csv.exists():
        raise FileNotFoundError(config.harvest_csv)

    daily = pd.read_csv(config.growth_csv)
    harvest = pd.read_csv(config.harvest_csv)

    required_daily = [
        "date",
        "replicate",
        "replicate_day",
        "experiment",
        "lettuce_cultivar",
        "daily_dli",
        "mean_ppfd",
        "max_ppfd",
        "fraction_time_at_ppfd_cap",
    ]
    missing = [col for col in required_daily if col not in daily.columns]
    if missing:
        raise ValueError(f"Daily table is missing required columns: {missing}")

    daily = daily.copy()
    daily["date"] = pd.to_datetime(daily["date"], errors="coerce")
    daily["replicate"] = numeric(daily["replicate"]).astype(int)
    daily["replicate_day"] = numeric(daily["replicate_day"]).astype(int)
    daily["experiment"] = daily["experiment"].astype(str)
    daily["lettuce_cultivar"] = daily["lettuce_cultivar"].astype(str)

    daily["observed_leaf_area_cm2"] = numeric(daily.get("mean_leaf_area_sq_cm_observed", np.nan))
    daily["observed_leaf_area_source"] = np.where(daily["observed_leaf_area_cm2"].notna(), "real_image", "missing")
    daily["leaf_obs_weight"] = np.where(daily["observed_leaf_area_cm2"].notna(), 1.0, 0.0)
    if "total_reliable_pots" in daily.columns:
        pots = numeric(daily["total_reliable_pots"]).fillna(0)
        daily["leaf_obs_weight"] *= np.sqrt(np.maximum(pots, 1.0))
    daily.loc[daily["replicate_day"] <= config.emergence_zero_days, "leaf_obs_weight"] *= 0.20

    for col in ["daily_dli", "mean_ppfd", "max_ppfd", "fraction_time_at_ppfd_cap"]:
        daily[col] = numeric(daily[col])
        fill = daily[col].median()
        daily[col] = daily[col].fillna(0.0 if pd.isna(fill) else fill)
    daily["fraction_time_at_ppfd_cap"] = daily["fraction_time_at_ppfd_cap"].clip(0, 1)

    harvest_cols = GROUP_COLS + [
        "phenotype_n",
        "mean_dry_mass_g",
        "std_dry_mass_g",
        "mean_fresh_mass_g",
        "std_fresh_mass_g",
        "mean_pca_cm2",
    ]
    harvest_use = harvest[[col for col in harvest_cols if col in harvest.columns]].copy()
    harvest_use["replicate"] = numeric(harvest_use["replicate"]).astype(int)
    harvest_use["experiment"] = harvest_use["experiment"].astype(str)
    harvest_use["lettuce_cultivar"] = harvest_use["lettuce_cultivar"].astype(str)
    daily = daily.merge(harvest_use, on=GROUP_COLS, how="left")

    daily = daily.dropna(subset=["date", "replicate", "replicate_day", "mean_dry_mass_g", "mean_fresh_mass_g"])
    daily = daily.sort_values(GROUP_COLS + ["replicate_day"]).reset_index(drop=True)

    # Train-set scaling is all-data here; the script also performs replicate-held-out
    # stress tests with fresh scaling inside fit_model.
    logging.info(
        "Prepared %d daily rows, %d real leaf observations, %d time series.",
        len(daily),
        int(daily["observed_leaf_area_cm2"].notna().sum()),
        daily.groupby(GROUP_COLS).ngroups,
    )
    return daily


def add_scaled_features(df: pd.DataFrame, train_mask: np.ndarray) -> tuple[pd.DataFrame, dict[str, float]]:
    """Add bounded/scaled input features for RUE and leaf expansion."""
    out = df.copy()
    scalers: dict[str, float] = {}
    out["age_log"] = np.log1p(out["replicate_day"].astype(float))
    out["daily_dli_sat"] = out["daily_dli"] / (out["daily_dli"] + 12.0)
    out["mean_ppfd_sat"] = out["mean_ppfd"] / (out["mean_ppfd"] + 300.0)
    out["max_ppfd_sat"] = out["max_ppfd"] / (out["max_ppfd"] + 300.0)
    out["cap_fraction"] = out["fraction_time_at_ppfd_cap"].clip(0, 1)

    cumulative = []
    for _, group in out.groupby(["replicate", "experiment"], sort=False):
        cumulative.append(group["daily_dli"].cumsum())
    out["model_cumulative_dli_input"] = pd.concat(cumulative).sort_index()
    out["cumulative_dli_sat"] = out["model_cumulative_dli_input"] / (out["model_cumulative_dli_input"] + 350.0)

    for col in ["age_log", "daily_dli_sat", "cumulative_dli_sat", "mean_ppfd_sat", "max_ppfd_sat", "cap_fraction"]:
        z, mean, sd = zscore(out[col].astype(float), train_mask)
        out[f"z_{col}"] = z
        scalers[f"{col}_mean"] = mean
        scalers[f"{col}_sd"] = sd
    return out, scalers


PARAM_NAMES = [
    "log_initial_dry_mass_g",
    "log_initial_leaf_area_cm2",
    "log_light_extinction",
    "log_base_rue_g_per_mol",
    "rue_rabello_offset",
    "rue_sungari_offset",
    "rue_replicate_2_offset",
    "rue_age",
    "rue_daily_dli",
    "rue_cumulative_dli",
    "rue_mean_ppfd",
    "rue_max_ppfd",
    "rue_cap_fraction",
    "log_base_incremental_sla",
    "sla_rabello_offset",
    "sla_sungari_offset",
    "sla_age",
    "sla_self_shading",
    "fresh_intercept",
    "fresh_log_dry_mass",
    "fresh_rabello_offset",
    "fresh_sungari_offset",
    "fresh_replicate_2_offset",
]


def initial_parameters() -> np.ndarray:
    """Return a biologically plausible initial parameter vector."""
    values = {
        "log_initial_dry_mass_g": math.log(0.015),
        "log_initial_leaf_area_cm2": math.log(0.6),
        "log_light_extinction": math.log(0.65),
        "log_base_rue_g_per_mol": math.log(0.45),
        "rue_rabello_offset": 0.05,
        "rue_sungari_offset": -0.05,
        "rue_replicate_2_offset": 0.15,
        "rue_age": 0.0,
        "rue_daily_dli": 0.0,
        "rue_cumulative_dli": 0.0,
        "rue_mean_ppfd": 0.0,
        "rue_max_ppfd": 0.0,
        "rue_cap_fraction": 0.0,
        "log_base_incremental_sla": math.log(58.0),
        "sla_rabello_offset": 0.10,
        "sla_sungari_offset": -0.05,
        "sla_age": -0.25,
        "sla_self_shading": -0.20,
        "fresh_intercept": math.log(24.0),
        "fresh_log_dry_mass": 1.0,
        "fresh_rabello_offset": 0.02,
        "fresh_sungari_offset": -0.05,
        "fresh_replicate_2_offset": 0.15,
    }
    return np.array([values[name] for name in PARAM_NAMES], dtype=float)


def parameter_bounds() -> tuple[np.ndarray, np.ndarray]:
    """Return parameter bounds chosen to keep states biologically plausible."""
    lower = {
        "log_initial_dry_mass_g": math.log(0.001),
        "log_initial_leaf_area_cm2": math.log(0.02),
        "log_light_extinction": math.log(0.05),
        "log_base_rue_g_per_mol": math.log(0.02),
        "rue_rabello_offset": -2.0,
        "rue_sungari_offset": -2.0,
        "rue_replicate_2_offset": -2.0,
        "rue_age": -3.0,
        "rue_daily_dli": -3.0,
        "rue_cumulative_dli": -3.0,
        "rue_mean_ppfd": -3.0,
        "rue_max_ppfd": -3.0,
        "rue_cap_fraction": -3.0,
        "log_base_incremental_sla": math.log(5.0),
        "sla_rabello_offset": -2.0,
        "sla_sungari_offset": -2.0,
        "sla_age": -3.0,
        "sla_self_shading": -4.0,
        "fresh_intercept": math.log(2.0),
        "fresh_log_dry_mass": 0.45,
        "fresh_rabello_offset": -1.5,
        "fresh_sungari_offset": -1.5,
        "fresh_replicate_2_offset": -1.5,
    }
    upper = {
        "log_initial_dry_mass_g": math.log(0.25),
        "log_initial_leaf_area_cm2": math.log(8.0),
        "log_light_extinction": math.log(2.5),
        "log_base_rue_g_per_mol": math.log(2.0),
        "rue_rabello_offset": 2.0,
        "rue_sungari_offset": 2.0,
        "rue_replicate_2_offset": 2.0,
        "rue_age": 3.0,
        "rue_daily_dli": 3.0,
        "rue_cumulative_dli": 3.0,
        "rue_mean_ppfd": 3.0,
        "rue_max_ppfd": 3.0,
        "rue_cap_fraction": 3.0,
        "log_base_incremental_sla": math.log(260.0),
        "sla_rabello_offset": 2.0,
        "sla_sungari_offset": 2.0,
        "sla_age": 2.0,
        "sla_self_shading": 2.0,
        "fresh_intercept": math.log(90.0),
        "fresh_log_dry_mass": 1.60,
        "fresh_rabello_offset": 1.5,
        "fresh_sungari_offset": 1.5,
        "fresh_replicate_2_offset": 1.5,
    }
    return np.array([lower[name] for name in PARAM_NAMES]), np.array([upper[name] for name in PARAM_NAMES])


def cultivar_offset(row: pd.Series, rabello_term: float, sungari_term: float) -> float:
    """Return cultivar-specific additive term."""
    cultivar = row["lettuce_cultivar"]
    if cultivar == "Rabello":
        return rabello_term
    if cultivar == "Sungari":
        return sungari_term
    return 0.0


def simulate_states(df: pd.DataFrame, params: np.ndarray, config: StateSpaceConfig) -> pd.DataFrame:
    """Simulate daily dry biomass, leaf area, cumulative DLI, RUE, and SLA."""
    p = dict(zip(PARAM_NAMES, params))
    rows: list[dict[str, object]] = []
    initial_b = math.exp(p["log_initial_dry_mass_g"])
    initial_l = math.exp(p["log_initial_leaf_area_cm2"])
    k_ext = math.exp(p["log_light_extinction"])

    for keys, group in df.groupby(GROUP_COLS, sort=False):
        group = group.sort_values("replicate_day")
        b_state = 0.0
        l_state = 0.0
        c_state = 0.0
        for _, row in group.iterrows():
            day = int(row["replicate_day"])
            dli = max(float(row["daily_dli"]), 0.0)
            if day <= config.emergence_zero_days:
                c_state += dli
                predicted_l = 0.0
                predicted_b = 0.0
                rue = 0.0
                sla_inc = 0.0
                intercepted_fraction = 0.0
                delta_b = 0.0
                delta_l = 0.0
            else:
                if b_state <= 0 or l_state <= 0:
                    b_state = initial_b
                    l_state = initial_l
                intercepted_fraction = 1.0 - math.exp(-k_ext * max(l_state, 0.0) / POT_AREA_CM2)
                intercepted_fraction = min(max(intercepted_fraction, 0.0), 0.995)
                cultivar_rue = cultivar_offset(row, p["rue_rabello_offset"], p["rue_sungari_offset"])
                rep_rue = p["rue_replicate_2_offset"] if int(row["replicate"]) == 2 else 0.0
                rue_eta = (
                    p["log_base_rue_g_per_mol"]
                    + cultivar_rue
                    + rep_rue
                    + p["rue_age"] * float(row["z_age_log"])
                    + p["rue_daily_dli"] * float(row["z_daily_dli_sat"])
                    + p["rue_cumulative_dli"] * float(row["z_cumulative_dli_sat"])
                    + p["rue_mean_ppfd"] * float(row["z_mean_ppfd_sat"])
                    + p["rue_max_ppfd"] * float(row["z_max_ppfd_sat"])
                    + p["rue_cap_fraction"] * float(row["z_cap_fraction"])
                )
                rue = float(softplus(rue_eta))
                rue = min(max(rue, 0.0), 3.0)
                light_mol_per_plant = dli * POT_AREA_M2 * intercepted_fraction
                delta_b = max(rue * light_mol_per_plant, 0.0)

                cultivar_sla = cultivar_offset(row, p["sla_rabello_offset"], p["sla_sungari_offset"])
                sla_eta = (
                    p["log_base_incremental_sla"]
                    + cultivar_sla
                    + p["sla_age"] * float(row["z_age_log"])
                    + p["sla_self_shading"] * math.log1p(max(l_state, 0.0) / POT_AREA_CM2)
                )
                sla_inc = float(softplus(sla_eta))
                sla_inc = min(max(sla_inc, 1.0), 400.0)
                delta_l = max(sla_inc * delta_b, 0.0)
                b_state += delta_b
                l_state += delta_l
                c_state += dli
                predicted_b = b_state
                predicted_l = l_state

            out = row.to_dict()
            out.update(
                {
                    "predicted_dry_mass_g": predicted_b,
                    "predicted_leaf_area_cm2": predicted_l,
                    "predicted_cumulative_dli": c_state,
                    "predicted_rue_g_per_mol": rue,
                    "predicted_incremental_sla_cm2_g": sla_inc,
                    "intercepted_light_fraction": intercepted_fraction,
                    "delta_dry_mass_g": delta_b,
                    "delta_leaf_area_cm2": delta_l,
                }
            )
            rows.append(out)
    pred = pd.DataFrame(rows)
    return pred.sort_values(GROUP_COLS + ["replicate_day"]).reset_index(drop=True)


def add_fresh_prediction(pred: pd.DataFrame, params: np.ndarray) -> pd.DataFrame:
    """Add terminal fresh-mass prediction from terminal dry mass."""
    p = dict(zip(PARAM_NAMES, params))
    out = pred.copy()
    cultivar_term = np.select(
        [out["lettuce_cultivar"].eq("Rabello"), out["lettuce_cultivar"].eq("Sungari")],
        [p["fresh_rabello_offset"], p["fresh_sungari_offset"]],
        default=0.0,
    )
    replicate_term = np.where(out["replicate"].astype(int).eq(2), p["fresh_replicate_2_offset"], 0.0)
    out["predicted_fresh_mass_g"] = np.exp(
        p["fresh_intercept"]
        + p["fresh_log_dry_mass"] * np.log(np.maximum(out["predicted_dry_mass_g"], 1e-5))
        + cultivar_term
        + replicate_term
    )
    return out


def final_rows(pred: pd.DataFrame) -> pd.DataFrame:
    """Return terminal row for each replicate-treatment-cultivar group."""
    return pred.sort_values("replicate_day").groupby(GROUP_COLS, as_index=False).tail(1).reset_index(drop=True)


def residual_vector(
    params: np.ndarray,
    df: pd.DataFrame,
    train_mask: np.ndarray,
    config: StateSpaceConfig,
) -> np.ndarray:
    """Objective residuals for joint daily leaf-area and terminal biomass fit."""
    pred = add_fresh_prediction(simulate_states(df, params, config), params)
    train = pred.loc[train_mask].copy()
    residuals: list[np.ndarray] = []

    leaf = train[train["observed_leaf_area_cm2"].notna()].copy()
    if not leaf.empty:
        weights = leaf["leaf_obs_weight"].to_numpy(dtype=float)
        residuals.append(
            weights
            * (leaf["predicted_leaf_area_cm2"].to_numpy(dtype=float) - leaf["observed_leaf_area_cm2"].to_numpy(dtype=float))
            / config.leaf_sigma_cm2
        )

    final = final_rows(train)
    dry_sigma = np.maximum(config.dry_sigma_g, final.get("std_dry_mass_g", config.dry_sigma_g).fillna(config.dry_sigma_g) / np.sqrt(np.maximum(final.get("phenotype_n", 1), 1)))
    residuals.append(
        (final["predicted_dry_mass_g"].to_numpy(dtype=float) - final["mean_dry_mass_g"].to_numpy(dtype=float))
        / dry_sigma.to_numpy(dtype=float)
    )
    residuals.append(
        (
            np.log(np.maximum(final["predicted_fresh_mass_g"].to_numpy(dtype=float), 1e-4))
            - np.log(np.maximum(final["mean_fresh_mass_g"].to_numpy(dtype=float), 1e-4))
        )
        / config.fresh_log_sigma
    )

    x0 = initial_parameters()
    penalty = config.parameter_l2_weight * (params - x0)
    penalty[:4] *= 0.25
    residuals.append(penalty)
    return np.concatenate(residuals)


def fit_model(
    df: pd.DataFrame,
    config: StateSpaceConfig,
    train_mask: np.ndarray,
    label: str,
) -> dict[str, object]:
    """Fit the state-space model using multi-start robust least squares."""
    scaled, scalers = add_scaled_features(df, train_mask)
    lower, upper = parameter_bounds()
    base = initial_parameters()
    rng = np.random.default_rng(config.random_seed)

    starts = [base]
    span = upper - lower
    for _ in range(max(config.n_starts - 1, 0)):
        jitter = rng.normal(0, 0.18, size=len(base)) * span
        starts.append(np.clip(base + jitter, lower + 1e-6, upper - 1e-6))

    best = None
    for idx, start in enumerate(starts, start=1):
        result = least_squares(
            residual_vector,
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
        raise RuntimeError("No optimization result was produced.")

    pred = add_fresh_prediction(simulate_states(scaled, best.x, config), best.x)
    pred["fit_label"] = label
    params = pd.DataFrame(
        {
            "fit_label": label,
            "parameter": PARAM_NAMES,
            "value": best.x,
            "transformed_value": transformed_parameter_values(best.x),
            "interpretation": [parameter_interpretation(name) for name in PARAM_NAMES],
        }
    )
    logging.info("%s best cost=%.3f", label, best.cost)
    return {"prediction": pred, "params": params, "result": best, "scalers": scalers}


def transformed_parameter_values(params: np.ndarray) -> list[float]:
    """Return physical-scale values where useful."""
    values = dict(zip(PARAM_NAMES, params))
    transformed = []
    for name in PARAM_NAMES:
        if name.startswith("log_"):
            transformed.append(float(math.exp(values[name])))
        else:
            transformed.append(float(values[name]))
    return transformed


def parameter_interpretation(name: str) -> str:
    """Human-readable explanation for each parameter."""
    text = {
        "log_initial_dry_mass_g": "initial dry biomass at emergence",
        "log_initial_leaf_area_cm2": "initial visible leaf area at emergence",
        "log_light_extinction": "Beer-Lambert light interception coefficient",
        "log_base_rue_g_per_mol": "baseline radiation-use efficiency",
        "rue_rabello_offset": "Rabello multiplicative offset on RUE linear predictor",
        "rue_sungari_offset": "Sungari multiplicative offset on RUE linear predictor",
        "rue_replicate_2_offset": "Replicate 2 offset on RUE linear predictor",
        "rue_age": "age effect on RUE",
        "rue_daily_dli": "daily DLI saturation effect on RUE",
        "rue_cumulative_dli": "cumulative DLI/acclimation effect on RUE",
        "rue_mean_ppfd": "mean PPFD effect on RUE",
        "rue_max_ppfd": "maximum PPFD effect on RUE",
        "rue_cap_fraction": "PPFD-cap fraction effect on RUE",
        "log_base_incremental_sla": "baseline incremental leaf area per gram dry biomass gain",
        "sla_rabello_offset": "Rabello offset on incremental SLA",
        "sla_sungari_offset": "Sungari offset on incremental SLA",
        "sla_age": "age effect on incremental SLA",
        "sla_self_shading": "self-shading/canopy closure effect on incremental SLA",
        "fresh_intercept": "fresh-mass allometry intercept",
        "fresh_log_dry_mass": "fresh-mass allometry exponent for dry biomass",
        "fresh_rabello_offset": "Rabello fresh-mass allometry offset",
        "fresh_sungari_offset": "Sungari fresh-mass allometry offset",
        "fresh_replicate_2_offset": "Replicate 2 fresh-mass allometry offset",
    }
    return text.get(name, "")


def regression_metrics(observed: pd.Series, predicted: pd.Series) -> dict[str, float]:
    """Return n, R2, RMSE, MAE, and means."""
    data = pd.DataFrame({"observed": observed, "predicted": predicted}).replace([np.inf, -np.inf], np.nan).dropna()
    if data.empty:
        return {"n": 0, "r2": np.nan, "rmse": np.nan, "mae": np.nan, "observed_mean": np.nan, "predicted_mean": np.nan}
    y = data["observed"].to_numpy(dtype=float)
    yhat = data["predicted"].to_numpy(dtype=float)
    residual = y - yhat
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {
        "n": int(len(data)),
        "r2": float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan,
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "mae": float(np.mean(np.abs(residual))),
        "observed_mean": float(y.mean()),
        "predicted_mean": float(yhat.mean()),
    }


def metric_rows(pred: pd.DataFrame, label: str, validation: str, eval_mask: np.ndarray | None = None) -> list[dict[str, object]]:
    """Build model metric rows."""
    data = pred.copy() if eval_mask is None else pred.loc[eval_mask].copy()
    rows: list[dict[str, object]] = []
    leaf = data[data["observed_leaf_area_cm2"].notna()]
    leaf_after_emergence = leaf[leaf["replicate_day"] > 3]
    for target, sub in [
        ("daily_real_image_leaf_area_all_observed", leaf),
        ("daily_real_image_leaf_area_after_emergence", leaf_after_emergence),
    ]:
        m = regression_metrics(sub["observed_leaf_area_cm2"], sub["predicted_leaf_area_cm2"])
        m.update({"model": label, "validation": validation, "target": target})
        rows.append(m)
    final = final_rows(data)
    for obs_col, pred_col, target in [
        ("mean_dry_mass_g", "predicted_dry_mass_g", "terminal_dry_mass_g"),
        ("mean_fresh_mass_g", "predicted_fresh_mass_g", "terminal_fresh_mass_g"),
        ("mean_pca_cm2", "predicted_leaf_area_cm2", "terminal_pca_vs_predicted_leaf_area_cm2"),
    ]:
        if obs_col in final.columns:
            m = regression_metrics(final[obs_col], final[pred_col])
            m.update({"model": label, "validation": validation, "target": target})
            rows.append(m)
    return rows


def plot_growth(pred: pd.DataFrame, path: Path) -> None:
    """Plot observed/biomass-linked leaf area and state-space predictions by replicate."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.3), sharey=True, constrained_layout=True)
    summary = (
        pred.groupby(["replicate", "replicate_day", "experiment"], as_index=False)
        .agg(predicted_leaf_area_cm2=("predicted_leaf_area_cm2", "mean"))
        .sort_values(["replicate", "experiment", "replicate_day"])
    )
    obs = pred[pred["observed_leaf_area_cm2"].notna()]
    obs_summary = (
        obs.groupby(["replicate", "replicate_day", "experiment"], as_index=False)
        .agg(observed_leaf_area_cm2=("observed_leaf_area_cm2", "mean"))
        .sort_values(["replicate", "experiment", "replicate_day"])
    )
    for ax, replicate in zip(axes, [1, 2]):
        pred_rep = summary[summary["replicate"] == replicate]
        obs_rep = obs_summary[obs_summary["replicate"] == replicate]
        for treatment in TREATMENT_ORDER:
            color = TREATMENT_COLORS.get(treatment, "#777777")
            p = pred_rep[pred_rep["experiment"] == treatment]
            o = obs_rep[obs_rep["experiment"] == treatment]
            if not p.empty:
                ax.plot(p["replicate_day"], p["predicted_leaf_area_cm2"], color=color, lw=2.2, label=DISPLAY_LABELS.get(treatment, treatment))
            if not o.empty:
                ax.scatter(o["replicate_day"], o["observed_leaf_area_cm2"], color=color, s=18, alpha=0.45)
        ax.set_title(f"Replicate {replicate}", weight="bold")
        ax.set_xlabel("Replicate day")
        ax.grid(True, color="#dddddd")
    axes[0].set_ylabel("Mean leaf area (cm$^2$)")
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("State-space crop-growth model versus biomass-linked leaf-area target", weight="bold")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_leaf_scatter(pred: pd.DataFrame, path: Path) -> None:
    """Plot predicted versus observed/biomass-linked leaf area."""
    data = pred[pred["observed_leaf_area_cm2"].notna()].copy()
    fig, ax = plt.subplots(figsize=(6.3, 5.8), constrained_layout=True)
    for treatment, group in data.groupby("experiment"):
        ax.scatter(
            group["observed_leaf_area_cm2"],
            group["predicted_leaf_area_cm2"],
            s=14,
            alpha=0.55,
            color=TREATMENT_COLORS.get(treatment, "#777777"),
            label=DISPLAY_LABELS.get(treatment, treatment),
        )
    max_value = float(np.nanmax([data["observed_leaf_area_cm2"].max(), data["predicted_leaf_area_cm2"].max()]))
    ax.plot([0, max_value], [0, max_value], color="black", lw=1.0, ls=":")
    ax.set_xlabel("Observed/biomass-linked leaf area target (cm$^2$)")
    ax.set_ylabel("State-space model leaf area (cm$^2$)")
    ax.set_title("Daily leaf-area target validation", weight="bold")
    ax.grid(True, color="#dddddd")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_biomass(final: pd.DataFrame, path: Path) -> None:
    """Plot terminal dry/fresh validation."""
    panels = [
        ("mean_dry_mass_g", "predicted_dry_mass_g", "Dry mass (g)"),
        ("mean_fresh_mass_g", "predicted_fresh_mass_g", "Fresh mass (g)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), constrained_layout=True)
    for ax, (obs_col, pred_col, title) in zip(axes, panels):
        for treatment, group in final.groupby("experiment"):
            ax.scatter(group[obs_col], group[pred_col], s=46, alpha=0.8, color=TREATMENT_COLORS.get(treatment, "#777777"), label=DISPLAY_LABELS.get(treatment, treatment))
        max_value = float(np.nanmax([final[obs_col].max(), final[pred_col].max()]))
        ax.plot([0, max_value], [0, max_value], color="black", lw=1.0, ls=":")
        ax.set_xlabel(f"Observed {title.lower()}")
        ax.set_ylabel(f"Predicted {title.lower()}")
        ax.set_title(title, weight="bold")
        ax.grid(True, color="#dddddd")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Terminal harvest validation from state-space model", weight="bold")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_report(output_dir: Path, metrics: pd.DataFrame, params: pd.DataFrame) -> None:
    """Write a report explaining model structure and performance."""
    all_leaf = metrics[(metrics["validation"] == "all_data_fit") & (metrics["target"] == "daily_real_image_leaf_area_after_emergence")].iloc[0]
    dry = metrics[(metrics["validation"] == "all_data_fit") & (metrics["target"] == "terminal_dry_mass_g")].iloc[0]
    fresh = metrics[(metrics["validation"] == "all_data_fit") & (metrics["target"] == "terminal_fresh_mass_g")].iloc[0]
    report = f"""# State-space lettuce growth model

This model replaces the endpoint-conditioned Gompertz curve fit with a
control-oriented crop state model.

```text
x[g,k] = [B[g,k], L[g,k], C[g,k]]^T
u[g,k] = [D[g,k], Pbar[g,k], Pmax[g,k], qcap[g,k]]^T
y[g,k] = L[g,k]

C[g,k+1] = C[g,k] + D[g,k]
I[g,k] = 1 - exp(-k_ext * L[g,k] / A_pot)
dB[g,k] = RUE[g,k] * D[g,k] * A_pot_m2 * I[g,k]
B[g,k+1] = B[g,k] + dB[g,k]
L[g,k+1] = L[g,k] + SLA_inc[g,k] * dB[g,k]
```

The model is fitted to real image leaf-area observations and final dry/fresh
mass.  It does not use a group-specific final leaf-area carrying capacity.

## Main all-data fit

- Real image leaf area after emergence: R2 = {all_leaf['r2']:.3f}, RMSE = {all_leaf['rmse']:.2f} cm2, MAE = {all_leaf['mae']:.2f} cm2.
- Terminal dry mass: R2 = {dry['r2']:.3f}, RMSE = {dry['rmse']:.3f} g, MAE = {dry['mae']:.3f} g.
- Terminal fresh mass: R2 = {fresh['r2']:.3f}, RMSE = {fresh['rmse']:.2f} g, MAE = {fresh['mae']:.2f} g.

## Parameter estimates

{params[params['fit_label'] == 'all_data_fit'].to_markdown(index=False)}
"""
    (output_dir / "state_space_growth_model_report.md").write_text(report + "\n", encoding="utf-8")


def run_state_space_model(config: StateSpaceConfig) -> dict[str, pd.DataFrame]:
    """Run all-data and leave-one-replicate-out state-space model fits."""
    config.output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = config.output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    df = prepare_dataset(config)
    df.to_csv(config.output_dir / "state_space_model_input_table.csv", index=False)

    all_mask = np.ones(len(df), dtype=bool)
    all_fit = fit_model(df, config, all_mask, "all_data_fit")
    all_pred = all_fit["prediction"]
    all_final = final_rows(all_pred)
    metrics = metric_rows(all_pred, "state_space_rue_sla", "all_data_fit")
    params = [all_fit["params"]]

    loro_parts: list[pd.DataFrame] = []
    for held_rep in sorted(df["replicate"].astype(int).unique()):
        train_mask = df["replicate"].astype(int).to_numpy() != held_rep
        fold = fit_model(df, config, train_mask, f"leave_replicate_{held_rep}_out")
        pred = fold["prediction"]
        pred["held_out_replicate"] = held_rep
        test_mask = pred["replicate"].astype(int).to_numpy() == held_rep
        metrics.extend(metric_rows(pred, "state_space_rue_sla", f"leave_replicate_{held_rep}_out", test_mask))
        loro_parts.append(pred.loc[test_mask].copy())
        params.append(fold["params"])
    loro_pred = pd.concat(loro_parts, ignore_index=True)

    metrics_df = pd.DataFrame(metrics)
    params_df = pd.concat(params, ignore_index=True)

    all_pred.to_csv(config.output_dir / "state_space_daily_predictions.csv", index=False)
    loro_pred.to_csv(config.output_dir / "state_space_loro_predictions.csv", index=False)
    all_final.to_csv(config.output_dir / "state_space_final_group_validation.csv", index=False)
    metrics_df.to_csv(config.output_dir / "state_space_model_metrics.csv", index=False)
    params_df.to_csv(config.output_dir / "state_space_model_parameters.csv", index=False)

    plot_growth(all_pred, figures_dir / "state_space_growth_trajectories.png")
    plot_leaf_scatter(all_pred, figures_dir / "state_space_leaf_area_observed_vs_predicted.png")
    plot_biomass(all_final, figures_dir / "state_space_final_biomass_validation.png")
    write_report(config.output_dir, metrics_df, params_df)

    logging.info("Wrote state-space model outputs to %s", config.output_dir)
    return {
        "daily_predictions": all_pred,
        "loro_predictions": loro_pred,
        "final_validation": all_final,
        "metrics": metrics_df,
        "parameters": params_df,
    }


def parse_args() -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description="Fit the state-space greenhouse lettuce growth model.")
    parser.add_argument("--growth-csv", type=Path, default=ANALYSIS_DIR / "master_growth_ppfd_cost_merged.csv")
    parser.add_argument("--harvest-csv", type=Path, default=ANALYSIS_DIR / "modeling_dataset.csv")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--n-starts", type=int, default=10)
    parser.add_argument("--max-nfev", type=int, default=2500)
    parser.add_argument("--emergence-zero-days", type=int, default=3)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Run the model from the command line."""
    args = parse_args()
    setup_logging(args.verbose)
    config = StateSpaceConfig(
        growth_csv=args.growth_csv,
        harvest_csv=args.harvest_csv,
        output_dir=args.output_dir,
        n_starts=args.n_starts,
        max_nfev=args.max_nfev,
        emergence_zero_days=args.emergence_zero_days,
    )
    outputs = run_state_space_model(config)
    metric = outputs["metrics"][
        (outputs["metrics"]["validation"] == "all_data_fit")
        & (outputs["metrics"]["target"] == "daily_real_image_leaf_area_after_emergence")
    ].iloc[0]
    print(
        "State-space growth model complete: "
        f"leaf R2={metric['r2']:.3f}, RMSE={metric['rmse']:.2f} cm2."
    )
    print(f"Outputs written to: {config.output_dir}")


if __name__ == "__main__":
    main()
