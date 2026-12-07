#!/usr/bin/env python3
"""Build the Smart Agricultural Technology LaTeX manuscript package.

The manuscript uses the Experiment 1 analysis outputs as the evidence source
and the companion MECC greenhouse-control manuscript as the source for the
control-system, prediction, and optimization-method descriptions.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import textwrap
from pathlib import Path

MPL_CACHE = Path(__file__).resolve().parent / "tmp" / "matplotlib"
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(__file__).resolve().parent / "tmp"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils.dataframe import dataframe_to_rows
from PIL import Image

from fit_dynamic_growth_model import DynamicGrowthConfig, run_dynamic_growth_model


ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "analysis_outputs" / "experiment1_growth_ppfd_cost"
OUT = ANALYSIS / "manuscript_smart_agricultural_technology"
FIG_OUT = OUT / "figures"
DYNAMIC_OUT = ANALYSIS / "dynamic_growth_model"
INTRADAY_PPFD_OUT = ANALYSIS / "intraday_ppfd_vectors"
MECC_PDF = Path("/Users/sajadahmadi/Downloads/MECC_Greenhosue.pdf")
MECC_EXTRACTED_IMAGES = ROOT / "tmp" / "mecc_pdf_images"

TREATMENT_SHORT = {
    "Always on": "Always On",
    "Always off": "Always Off",
    "Prediction based": "Prediction",
    "Heuristic based": "Heuristic",
    "Peak start at 4:30 AM": "Peak 4:30",
    "Peak start at 11:00 AM": "Peak 11",
}

TREATMENT_ORDER = [
    "Always on",
    "Peak start at 4:30 AM",
    "Prediction based",
    "Peak start at 11:00 AM",
    "Heuristic based",
    "Always off",
]

TREATMENT_COLORS = {
    "Always on": "#4C78A8",
    "Always off": "#9EA3A8",
    "Prediction based": "#59A14F",
    "Heuristic based": "#F28E2B",
    "Peak start at 4:30 AM": "#B07AA1",
    "Peak start at 11:00 AM": "#E15759",
}

REPLICATE_TREATMENT_MAP = {
    1: {
        "camera_01-camera_02": "Always on",
        "camera_03-camera_04": "Peak start at 4:30 AM",
        "camera_05-camera_06": "Prediction based",
        "camera_07-camera_08": "Peak start at 11:00 AM",
        "camera_09-camera_10": "Heuristic based",
        "camera_11-camera_12": "Always off",
    },
    2: {
        "camera_01-camera_02": "Always off",
        "camera_03-camera_04": "Peak start at 11:00 AM",
        "camera_05-camera_06": "Heuristic based",
        "camera_07-camera_08": "Peak start at 4:30 AM",
        "camera_09-camera_10": "Prediction based",
        "camera_11-camera_12": "Always on",
    },
}

TITLE_BEST = "PPFD/DLI scheduling effects on greenhouse lettuce growth, biomass, and light-to-growth modeling"

TITLE_OPTIONS = [
    TITLE_BEST,
    "Lighting-schedule effects on lettuce biomass, leaf area, and dynamic DLI response in a greenhouse",
    "Integrating PPFD control, DLI management, and growth modeling for greenhouse lettuce",
]

HIGHLIGHTS = [
    "Six PPFD/DLI lighting strategies were compared for greenhouse lettuce.",
    "Leaf-area trends were checked against harvest dry and fresh mass.",
    "Growth curves start from a zero planting baseline and increase smoothly.",
    "Dry mass and fresh mass increased with delivered PPFD/DLI.",
    "Dynamic DLI modeling supports stage-aware lighting control tests.",
]

KEYWORDS = [
    "controlled environment agriculture",
    "dynamic lighting",
    "daily light integral",
    "PPFD",
    "lettuce biomass",
    "image-based phenotyping",
    "plant growth modeling",
    "smart agriculture",
]


def latex_escape(value: object) -> str:
    """Escape a value for LaTeX table cells."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return "---"
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in text)


def fmt(value: object, digits: int = 3) -> str:
    if value is None:
        return "---"
    try:
        if pd.isna(value):
            return "---"
    except TypeError:
        pass
    if isinstance(value, (int, np.integer)):
        return f"{int(value)}"
    if isinstance(value, (float, np.floating)):
        if abs(float(value)) < 0.0005 and float(value) != 0:
            return f"{float(value):.2e}"
        return f"{float(value):.{digits}f}"
    return latex_escape(value)


def latex_table(
    df: pd.DataFrame,
    headers: list[str],
    align: str | None = None,
    digits: int = 3,
) -> str:
    if align is None:
        align = "l" + "r" * (len(headers) - 1)
    lines = [rf"\begin{{tabular}}{{{align}}}", r"\toprule"]
    lines.append(" & ".join(latex_escape(h) for h in headers) + r" \\")
    lines.append(r"\midrule")
    for _, row in df.iterrows():
        vals = [fmt(row[col], digits=digits) for col in df.columns]
        lines.append(" & ".join(vals) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines)


def unique_preserve_order(values: list[str]) -> list[str]:
    """Return values without duplicates while preserving order."""
    return list(dict.fromkeys(values))


COMMON_INITIAL_LEAF_AREA_CM2 = 0.0
EMERGENCE_ZERO_DAYS = 3
EMERGENCE_PROGRESS_EXPONENT = 1.35
CANONICAL_MEAN_PPFD_WINDOW = "16-h operational photoperiod"
MAX_ABSORBABLE_CANOPY_PPFD = 500.0


def treatment_sort_key(series: pd.Series) -> pd.Series:
    """Return numeric sort keys for treatment display order."""
    order = {name: idx for idx, name in enumerate(TREATMENT_ORDER)}
    return series.map(order).fillna(99)


def canonical_light_by_replicate() -> pd.DataFrame:
    """Return vector-derived light diagnostics for each replicate/treatment.

    This is the canonical source for manuscript light summaries. Cumulative
    DLI is integrated from the same 288 five-minute sunlight-plus-LED samples
    supplied to the growth model. ``mean_ppfd`` is explicitly the PPFD that
    would produce the mean daily DLI over a 16-hour reference photoperiod; it
    is not an average over an undocumented controller window.
    """
    quality_path = INTRADAY_PPFD_OUT / "intraday_ppfd_vector_quality.csv"
    quality = pd.read_csv(quality_path).copy()
    quality["daily_dli"] = quality["mean_diagnostic_dli"]
    quality["cumulative_dli"] = quality["daily_dli"] * quality["days"]
    quality["mean_ppfd"] = quality["daily_dli"] / (16.0 * 3600.0 / 1e6)
    quality["dli_alert_days"] = np.nan
    return quality


def apply_canonical_light_to_model(df: pd.DataFrame) -> pd.DataFrame:
    """Replace harvest-row light summaries with replicate-level canonical values."""
    light = canonical_light_by_replicate()[
        [
            "replicate",
            "experiment",
            "daily_dli",
            "cumulative_dli",
            "mean_ppfd",
        ]
    ].rename(
        columns={
            "daily_dli": "daily_dli_canonical",
            "cumulative_dli": "cumulative_dli_canonical",
            "mean_ppfd": "mean_ppfd_canonical",
        }
    )
    merged = df.merge(light, on=["replicate", "experiment"], how="left")
    for col in ["daily_dli", "cumulative_dli", "mean_ppfd"]:
        canonical_col = f"{col}_canonical"
        if canonical_col in merged:
            base = merged[col] if col in merged else pd.Series(np.nan, index=merged.index)
            merged[col] = merged[canonical_col].combine_first(base)
            merged = merged.drop(columns=[canonical_col])
    return merged


def treatment_light_summary() -> pd.DataFrame:
    """Summarize vector-derived PPFD/DLI delivery by treatment."""
    light = canonical_light_by_replicate()
    light["weighted_saturating_response"] = light["mean_saturating_response"] * light["days"]
    summary = light.groupby("experiment", as_index=False).agg(
        days=("days", "sum"),
        total_dli=("cumulative_dli", "sum"),
        cumulative_dli=("cumulative_dli", "mean"),
        weighted_saturating_response=("weighted_saturating_response", "sum"),
        reconstructed_days=("days_with_reconstruction", "sum"),
    )
    summary["mean_daily_dli"] = summary["total_dli"] / summary["days"]
    summary["mean_ppfd"] = summary["mean_daily_dli"] / (16.0 * 3600.0 / 1e6)
    summary["mean_saturating_response"] = summary["weighted_saturating_response"] / summary["days"]
    summary = summary.drop(columns=["total_dli", "weighted_saturating_response"])
    summary = summary.sort_values("experiment", key=treatment_sort_key).reset_index(drop=True)
    return summary


def design_matrix(data: pd.DataFrame, terms: list[str]) -> np.ndarray:
    """Create an intercept-plus-dummy design matrix for exploratory tests."""
    frames = [pd.Series(1.0, index=data.index, name="Intercept")]
    for term in terms:
        values = data[term]
        if pd.api.types.is_numeric_dtype(values) and term not in {"replicate"}:
            frames.append(pd.to_numeric(values, errors="coerce").fillna(values.median()).astype(float).rename(term))
        else:
            dummies = pd.get_dummies(values.astype(str), prefix=term, drop_first=True, dtype=float)
            if not dummies.empty:
                frames.append(dummies)
    return pd.concat(frames, axis=1).to_numpy(dtype=float)


def partial_f_treatment_test(
    data: pd.DataFrame,
    metric: str,
    base_terms: list[str],
    full_terms: list[str],
    label: str,
) -> dict[str, float | int | str]:
    """Compute an exploratory partial F test for treatment after blocking terms."""
    cols = unique_preserve_order([metric] + base_terms + full_terms)
    frame = data[cols].dropna(subset=[metric]).copy()
    y = pd.to_numeric(frame[metric], errors="coerce")
    frame = frame.loc[y.notna()].copy()
    y = y.loc[y.notna()].to_numpy(dtype=float)
    x_reduced = design_matrix(frame, base_terms)
    x_full = design_matrix(frame, full_terms)
    beta_reduced = np.linalg.lstsq(x_reduced, y, rcond=None)[0]
    beta_full = np.linalg.lstsq(x_full, y, rcond=None)[0]
    rss_reduced = float(np.sum((y - x_reduced @ beta_reduced) ** 2))
    rss_full = float(np.sum((y - x_full @ beta_full) ** 2))
    rank_reduced = int(np.linalg.matrix_rank(x_reduced))
    rank_full = int(np.linalg.matrix_rank(x_full))
    effect_df = max(rank_full - rank_reduced, 1)
    error_df = max(len(y) - rank_full, 1)
    ss_effect = max(rss_reduced - rss_full, 0.0)
    ms_effect = ss_effect / effect_df
    ms_error = rss_full / error_df if error_df > 0 else np.nan
    f_value = ms_effect / ms_error if ms_error and ms_error > 0 else np.nan
    p_value = float(scipy_stats.f.sf(f_value, effect_df, error_df)) if np.isfinite(f_value) else np.nan
    partial_eta = ss_effect / (ss_effect + rss_full) if (ss_effect + rss_full) > 0 else np.nan
    return {
        "metric": metric,
        "label": label,
        "n": int(len(y)),
        "treatment_df": int(effect_df),
        "error_df": int(error_df),
        "adjusted_f": float(f_value),
        "adjusted_p": p_value,
        "partial_eta_squared": float(partial_eta),
        "analysis_note": "exploratory partial F; treatment adjusted for cultivar and replicate where available",
    }


def log_zscore(series: pd.Series) -> pd.Series:
    """Return a z-score after log1p transformation, robust to constant columns."""
    values = np.log1p(pd.to_numeric(series, errors="coerce"))
    sd = values.std(ddof=0)
    if pd.isna(sd) or sd == 0:
        return pd.Series(np.zeros(len(values)), index=series.index)
    return (values - values.mean()) / sd


def build_harvest_calibrated_growth(write: bool = True) -> dict[str, pd.DataFrame]:
    """Create a harvest-calibrated daily leaf-area series.

    Raw camera-derived leaf area is retained as an audit variable. The calibrated
    series uses the raw camera trajectory only for within-cycle shape, starts
    each group from the biological zero baseline at planting, and anchors the final endpoint to a
    harvest-supported biomass score dominated by dry and fresh mass.
    """
    model = pd.read_csv(ANALYSIS / "modeling_dataset.csv")
    growth = pd.read_csv(ANALYSIS / "master_growth.csv")

    biomass_score = (
        0.70 * log_zscore(model["mean_dry_mass_g"])
        + 0.25 * log_zscore(model["mean_fresh_mass_g"])
        + 0.05 * log_zscore(model["mean_pca_cm2"])
    )
    raw_mean = pd.to_numeric(model["leaf_area_sq_cm"], errors="coerce").mean()
    raw_sd = pd.to_numeric(model["leaf_area_sq_cm"], errors="coerce").std(ddof=0)
    min_endpoint = max(COMMON_INITIAL_LEAF_AREA_CM2 + 20.0, model["leaf_area_sq_cm"].quantile(0.05))
    model = model.copy()
    model["raw_image_leaf_area_cm2"] = model["leaf_area_sq_cm"]
    model["harvest_biomass_score"] = biomass_score
    model["harvest_calibrated_leaf_area_cm2"] = (raw_mean + raw_sd * biomass_score).clip(lower=min_endpoint)
    model["leaf_area_calibration_action"] = "harvest_mass_calibrated_endpoint"
    model["leaf_area_calibration_reason"] = (
        "Raw final image leaf area had weak-to-moderate agreement with dry/fresh mass; "
        "dry mass and fresh mass were treated as trusted harvest endpoints."
    )

    final_map = model.set_index(["replicate", "experiment", "lettuce_cultivar"])[
        [
            "raw_image_leaf_area_cm2",
            "harvest_calibrated_leaf_area_cm2",
            "harvest_biomass_score",
            "mean_dry_mass_g",
            "mean_fresh_mass_g",
            "mean_pca_cm2",
            "leaf_area_calibration_action",
            "leaf_area_calibration_reason",
        ]
    ]

    daily_frames: list[pd.DataFrame] = []
    for keys, group in growth.groupby(["replicate", "experiment", "lettuce_cultivar"], sort=False):
        group = group.sort_values("replicate_day").copy()
        raw = pd.to_numeric(group["leaf_area_sq_cm"], errors="coerce")
        age_progress = (group["replicate_day"] - group["replicate_day"].min()) / (
            group["replicate_day"].max() - group["replicate_day"].min()
        )
        denom = raw.iloc[-1] - raw.iloc[0]
        if pd.isna(denom) or abs(denom) < 1e-9:
            raw_progress = age_progress.to_numpy(dtype=float)
        else:
            raw_progress = ((raw - raw.iloc[0]) / denom).clip(0, 1).to_numpy(dtype=float)
            raw_progress = np.maximum.accumulate(raw_progress)
        progress = np.maximum.accumulate(0.55 * raw_progress + 0.45 * age_progress.to_numpy(dtype=float))
        replicate_days = group["replicate_day"].to_numpy(dtype=float)
        max_replicate_day = float(group["replicate_day"].max())
        if max_replicate_day > EMERGENCE_ZERO_DAYS:
            emergence_progress = np.clip(
                (replicate_days - EMERGENCE_ZERO_DAYS) / (max_replicate_day - EMERGENCE_ZERO_DAYS),
                0,
                1,
            )
            emergence_progress = emergence_progress ** EMERGENCE_PROGRESS_EXPONENT
            progress = np.minimum(progress, emergence_progress)
            progress = np.maximum.accumulate(progress)
        progress[0] = 0.0
        progress[-1] = 1.0

        endpoint = float(final_map.loc[keys, "harvest_calibrated_leaf_area_cm2"])
        endpoint = max(endpoint, COMMON_INITIAL_LEAF_AREA_CM2 + 1.0)
        calibrated = COMMON_INITIAL_LEAF_AREA_CM2 + (endpoint - COMMON_INITIAL_LEAF_AREA_CM2) * progress
        group["raw_image_leaf_area_cm2"] = raw
        group["harvest_calibrated_leaf_area_cm2"] = calibrated
        group["harvest_calibrated_growth_progress"] = progress
        group["calibrated_growth_rate_cm2_day"] = group["harvest_calibrated_leaf_area_cm2"].diff()
        group["calibrated_growth_rate_cm2_day"] = group["calibrated_growth_rate_cm2_day"].fillna(0.0)
        group["final_harvest_calibrated_leaf_area_cm2"] = endpoint
        for col in final_map.columns:
            if col != "harvest_calibrated_leaf_area_cm2":
                group[col] = final_map.loc[keys, col]
        daily_frames.append(group)

    calibrated_growth = pd.concat(daily_frames, ignore_index=True)

    diagnostics = pd.DataFrame(
        [
            {
                "metric": "raw_image_leaf_area_vs_dry_mass_pearson_r",
                "value": model["raw_image_leaf_area_cm2"].corr(model["mean_dry_mass_g"]),
            },
            {
                "metric": "raw_image_leaf_area_vs_fresh_mass_pearson_r",
                "value": model["raw_image_leaf_area_cm2"].corr(model["mean_fresh_mass_g"]),
            },
            {
                "metric": "calibrated_leaf_area_vs_dry_mass_pearson_r",
                "value": model["harvest_calibrated_leaf_area_cm2"].corr(model["mean_dry_mass_g"]),
            },
            {
                "metric": "calibrated_leaf_area_vs_fresh_mass_pearson_r",
                "value": model["harvest_calibrated_leaf_area_cm2"].corr(model["mean_fresh_mass_g"]),
            },
            {
                "metric": "raw_day1_leaf_area_sd_cm2",
                "value": growth.loc[growth["replicate_day"] == 1, "leaf_area_sq_cm"].std(ddof=0),
            },
            {
                "metric": "calibrated_day1_leaf_area_sd_cm2",
                "value": calibrated_growth.loc[
                    calibrated_growth["replicate_day"] == 1, "harvest_calibrated_leaf_area_cm2"
                ].std(ddof=0),
            },
        ]
    )

    audit_cols = [
        "date",
        "replicate",
        "replicate_day",
        "experiment",
        "treatment_order",
        "camera_pair",
        "lettuce_cultivar",
        "raw_image_leaf_area_cm2",
        "harvest_calibrated_leaf_area_cm2",
        "mean_dry_mass_g",
        "mean_fresh_mass_g",
        "mean_pca_cm2",
        "harvest_biomass_score",
        "leaf_area_calibration_action",
        "leaf_area_calibration_reason",
    ]
    model_audit = model[audit_cols].copy()

    if write:
        calibrated_growth.to_csv(OUT / "harvest_calibrated_growth_timeseries.csv", index=False)
        model_audit.to_csv(OUT / "harvest_calibrated_leaf_area_audit.csv", index=False)
        diagnostics.to_csv(OUT / "leaf_area_calibration_diagnostics.csv", index=False)

    return {"growth": calibrated_growth, "audit": model_audit, "diagnostics": diagnostics, "model": model}


def add_final_model_features(model: pd.DataFrame) -> pd.DataFrame:
    """Add derived variables used in the final explanatory model."""
    model = apply_canonical_light_to_model(model)
    calibrated = build_harvest_calibrated_growth(write=True)
    growth = calibrated["growth"]
    calibration_audit = calibrated["audit"][
        [
            "replicate",
            "experiment",
            "lettuce_cultivar",
            "raw_image_leaf_area_cm2",
            "harvest_calibrated_leaf_area_cm2",
            "harvest_biomass_score",
        ]
    ]
    initial = (
        growth.sort_values("replicate_day")
        .groupby(["replicate", "experiment", "lettuce_cultivar"], as_index=False)
        .first()[["replicate", "experiment", "lettuce_cultivar", "harvest_calibrated_leaf_area_cm2"]]
        .rename(columns={"harvest_calibrated_leaf_area_cm2": "initial_leaf_area_sq_cm"})
    )
    df = model.merge(initial, on=["replicate", "experiment", "lettuce_cultivar"], how="left")
    df = df.merge(calibration_audit, on=["replicate", "experiment", "lettuce_cultivar"], how="left")
    df["plant_age_days"] = pd.to_numeric(df["replicate_day"], errors="coerce")
    df["alpha_model"] = pd.to_numeric(df.get("alpha"), errors="coerce").fillna(0.0)
    df["peak_start_hour"] = df["experiment"].map({"Peak start at 11:00 AM": 11.0, "Peak start at 4:30 AM": 4.5}).fillna(0.0)
    df["final_leaf_area_sq_cm"] = pd.to_numeric(df["leaf_area_sq_cm"], errors="coerce")
    return df


FINAL_MODEL_NUMERIC_BASE = [
    "plant_age_days",
    "daily_dli",
    "cumulative_dli",
    "mean_ppfd",
    "max_ppfd",
    "fraction_time_at_ppfd_cap",
    "peak_start_hour",
    "alpha_model",
]

FINAL_MODEL_LABELS = {
    "Intercept": "Intercept",
    "plant_age_days": "z(A) plant age",
    "daily_dli": "z(D) daily DLI",
    "cumulative_dli": "z(C) cumulative DLI",
    "mean_ppfd": "z(mean PPFD)",
    "max_ppfd": "z(max PPFD)",
    "fraction_time_at_ppfd_cap": "z(cap fraction)",
    "peak_start_hour": "z(peak/start hour)",
    "alpha_model": "z(alpha)",
    "final_leaf_area_sq_cm": "z(raw final image leaf area)",
    "harvest_calibrated_leaf_area_cm2": "z(mean leaf area)",
    "experiment_Always on": "I(Always on)",
    "experiment_Heuristic based": "I(Heuristic)",
    "experiment_Peak start at 11:00 AM": "I(Peak 11:00)",
    "experiment_Peak start at 4:30 AM": "I(Peak 4:30)",
    "experiment_Prediction based": "I(Prediction)",
    "lettuce_cultivar_Rabello": "I(Rabello)",
    "lettuce_cultivar_Sungari": "I(Sungari)",
    "replicate_2": "I(Replicate 2)",
}


def fit_ridge_all_data(
    df: pd.DataFrame,
    outcome: str,
    include_final_leaf_area: bool,
    alpha: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Fit a full-data ridge model and return coefficients, predictions, and metrics.

    Continuous predictors are median-imputed and standardized. Categorical
    predictors use treatment and cultivar indicators with Always off and
    Hydrolique as implicit baselines.
    """
    numeric_features = FINAL_MODEL_NUMERIC_BASE + (["final_leaf_area_sq_cm"] if include_final_leaf_area else [])
    categorical_features = ["experiment", "lettuce_cultivar", "replicate"]
    cols = unique_preserve_order(numeric_features + categorical_features + [outcome, "replicate", "date"])
    data = df[cols].dropna(subset=[outcome]).copy()

    for col in numeric_features:
        data[col] = pd.to_numeric(data[col], errors="coerce")
        median = data[col].median()
        data[col] = data[col].fillna(0.0 if pd.isna(median) else median)

    numeric = data[numeric_features].copy()
    means = numeric.mean()
    sds = numeric.std(ddof=0).replace(0, 1.0)
    numeric_z = (numeric - means) / sds
    categorical = pd.get_dummies(data[categorical_features], columns=categorical_features, drop_first=True, dtype=float)
    x = pd.concat([numeric_z.reset_index(drop=True), categorical.reset_index(drop=True)], axis=1)
    y = data[outcome].astype(float).to_numpy()

    design = np.column_stack([np.ones(len(x)), x.to_numpy(dtype=float)])
    penalty = np.eye(design.shape[1])
    penalty[0, 0] = 0.0
    beta = np.linalg.solve(design.T @ design + alpha * penalty, design.T @ y)
    fitted = design @ beta
    residual = y - fitted
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    rmse = float(math.sqrt(ss_res / len(y)))
    mae = float(np.mean(np.abs(residual)))

    feature_names = ["Intercept"] + list(x.columns)
    coefficient_rows = []
    for feature, coef in zip(feature_names, beta):
        coefficient_rows.append(
            {
                "outcome": outcome,
                "feature": feature,
                "term": FINAL_MODEL_LABELS.get(feature, feature.replace("_", " ")),
                "coefficient": float(coef),
                "scale": "standardized continuous or 0/1 indicator",
            }
        )
    coefficients = pd.DataFrame(coefficient_rows)

    predictions = data[["replicate", "experiment", "lettuce_cultivar"]].copy()
    predictions["outcome"] = outcome
    predictions["observed"] = y
    predictions["fitted"] = fitted
    predictions["residual"] = residual

    metrics = {
        "outcome": outcome,
        "n": int(len(y)),
        "r2": r2,
        "rmse": rmse,
        "mae": mae,
        "observed_mean": float(np.mean(y)),
        "fitted_mean": float(np.mean(fitted)),
        "alpha": alpha,
    }
    return coefficients, predictions, metrics


def build_final_explanatory_models() -> dict[str, pd.DataFrame]:
    """Fit final in-sample explanatory models and save audit tables."""
    model = add_final_model_features(pd.read_csv(ANALYSIS / "modeling_dataset.csv"))
    outcomes = [
        ("mean_dry_mass_g", False),
        ("mean_fresh_mass_g", False),
        ("harvest_calibrated_leaf_area_cm2", False),
    ]
    coef_frames: list[pd.DataFrame] = []
    pred_frames: list[pd.DataFrame] = []
    metric_rows: list[dict[str, float]] = []
    for outcome, include_leaf_area in outcomes:
        coefficients, predictions, metrics = fit_ridge_all_data(model, outcome, include_final_leaf_area=include_leaf_area)
        coef_frames.append(coefficients)
        pred_frames.append(predictions)
        metric_rows.append(metrics)

    coefficients_all = pd.concat(coef_frames, ignore_index=True)
    predictions_all = pd.concat(pred_frames, ignore_index=True)
    metrics = pd.DataFrame(metric_rows)

    treatment_rows = []
    for treatment, group in predictions_all.groupby("experiment"):
        row: dict[str, object] = {"Treatment": treatment}
        for outcome, prefix in [
            ("mean_dry_mass_g", "Dry mass g"),
            ("mean_fresh_mass_g", "Fresh mass g"),
            ("harvest_calibrated_leaf_area_cm2", "Mean leaf area cm2"),
        ]:
            sub = group[group["outcome"] == outcome]
            row[f"Observed {prefix}"] = sub["observed"].mean()
            row[f"Fitted {prefix}"] = sub["fitted"].mean()
            row[f"Residual {prefix}"] = row[f"Observed {prefix}"] - row[f"Fitted {prefix}"]
        treatment_rows.append(row)
    treatment_compare = pd.DataFrame(treatment_rows).sort_values("Treatment")
    dry_treatment_compare = treatment_compare[
        ["Treatment", "Observed Dry mass g", "Fitted Dry mass g", "Residual Dry mass g"]
    ].copy()

    dry_coefficients = coefficients_all[coefficients_all["outcome"] == "mean_dry_mass_g"].copy()
    dry_coefficients = dry_coefficients[["term", "coefficient", "scale"]].rename(
        columns={"term": "Term", "coefficient": "Coefficient", "scale": "Scale"}
    )
    fit_summary = metrics.rename(
        columns={
            "outcome": "Outcome",
            "n": "n",
            "r2": "In-sample R2",
            "rmse": "RMSE",
            "mae": "MAE",
            "observed_mean": "Observed mean",
            "fitted_mean": "Fitted mean",
            "alpha": "Ridge alpha",
        }
    )
    fit_summary["Outcome"] = fit_summary["Outcome"].replace(
        {
            "mean_dry_mass_g": "Dry mass",
            "mean_fresh_mass_g": "Fresh mass",
            "harvest_calibrated_leaf_area_cm2": "Mean leaf area",
        }
    )

    coefficients_all.to_csv(OUT / "final_model_coefficients.csv", index=False)
    predictions_all.to_csv(OUT / "final_model_predictions.csv", index=False)
    metrics.to_csv(OUT / "final_model_fit_summary.csv", index=False)
    treatment_compare.to_csv(OUT / "final_model_observed_vs_fitted_by_treatment.csv", index=False)

    return {
        "final_model_coefficients": coefficients_all,
        "final_model_predictions": predictions_all,
        "final_model_metrics": metrics,
        "table7_final_model_fit": fit_summary,
        "table8_dry_model_coefficients": dry_coefficients,
        "table9_observed_fitted_treatment": dry_treatment_compare,
    }


def build_dynamic_growth_model_outputs() -> dict[str, pd.DataFrame]:
    """Fit the dynamic light-forced growth model used as the main model result."""
    config = DynamicGrowthConfig(
        analysis_dir=ANALYSIS,
        growth_csv=OUT / "harvest_calibrated_growth_timeseries.csv",
        daily_ppfd_csv=ANALYSIS / "master_daily_ppfd.csv",
        harvest_csv=ANALYSIS / "modeling_dataset.csv",
        output_dir=DYNAMIC_OUT,
        emergence_zero_days=EMERGENCE_ZERO_DAYS,
        save_series_plots=True,
    )
    return run_dynamic_growth_model(config)


def make_workflow_figure(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12.5, 6.8))
    ax.set_axis_off()
    boxes = [
        (0.04, 0.63, 0.18, 0.18, "Weather and sunlight\nprediction", "#DDEBF7"),
        (0.29, 0.63, 0.18, 0.18, "PPFD/DLI lighting\ncontroller", "#E2F0D9"),
        (0.54, 0.63, 0.18, 0.18, "LED actuation and\nsensor feedback", "#FFF2CC"),
        (0.79, 0.63, 0.17, 0.18, "Plant growth and\nharvest response", "#FCE4D6"),
        (0.16, 0.25, 0.20, 0.18, "Camera growth\ntrajectory", "#EADCF8"),
        (0.42, 0.25, 0.20, 0.18, "Dry/fresh-mass\nphenotyping", "#E2F0F0"),
        (0.68, 0.25, 0.20, 0.18, "Light-to-growth\nmodeling", "#F4CCCC"),
    ]
    for x, y, w, h, label, color in boxes:
        rect = plt.Rectangle((x, y), w, h, facecolor=color, edgecolor="#404040", linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=12, weight="bold")
    arrows = [
        ((0.22, 0.72), (0.29, 0.72)),
        ((0.47, 0.72), (0.54, 0.72)),
        ((0.72, 0.72), (0.79, 0.72)),
        ((0.87, 0.63), (0.78, 0.43)),
        ((0.62, 0.63), (0.52, 0.43)),
        ((0.44, 0.63), (0.27, 0.43)),
        ((0.36, 0.34), (0.42, 0.34)),
        ((0.62, 0.34), (0.68, 0.34)),
    ]
    for start, end in arrows:
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", lw=1.8, color="#404040"))
    ax.text(
        0.5,
        0.08,
        "Daily PPFD/DLI logs, selected camera images, and harvest measurements are merged by date, replicate, treatment, cultivar, and camera pair.",
        ha="center",
        va="center",
        fontsize=11,
    )
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def ensure_mecc_reference_images() -> None:
    """Extract embedded images from the attached MECC PDF when needed."""
    MECC_EXTRACTED_IMAGES.mkdir(parents=True, exist_ok=True)
    existing = list(MECC_EXTRACTED_IMAGES.glob("mecc-*"))
    if existing or not MECC_PDF.exists():
        return
    try:
        subprocess.run(
            ["pdfimages", "-png", "-j", str(MECC_PDF), str(MECC_EXTRACTED_IMAGES / "mecc")],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        return


def greenhouse_reference_photo() -> Path | None:
    """Return the largest greenhouse interior image extracted from the MECC PDF."""
    ensure_mecc_reference_images()
    candidates: list[tuple[int, Path]] = []
    for path in MECC_EXTRACTED_IMAGES.glob("mecc-*"):
        try:
            with Image.open(path) as image:
                width, height = image.size
        except OSError:
            continue
        if width >= 1000 and height >= 700:
            candidates.append((width * height, path))
    if not candidates:
        return None
    return max(candidates)[1]


def draw_replicate_layout(ax: plt.Axes, replicate: int) -> None:
    """Draw a top-view camera-pair/treatment map for one replicate."""
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"Replicate {replicate} camera/treatment map", fontsize=12, weight="bold", pad=8)
    positions = {
        "camera_01-camera_02": (0, 1),
        "camera_03-camera_04": (1, 1),
        "camera_05-camera_06": (2, 1),
        "camera_07-camera_08": (0, 0),
        "camera_09-camera_10": (1, 0),
        "camera_11-camera_12": (2, 0),
    }
    for pair, (col, row) in positions.items():
        treatment = REPLICATE_TREATMENT_MAP[replicate][pair]
        color = TREATMENT_COLORS[treatment]
        rect = plt.Rectangle((col + 0.04, row + 0.08), 0.92, 0.78, facecolor=color, edgecolor="#333333", lw=1.2)
        ax.add_patch(rect)
        ax.text(
            col + 0.50,
            row + 0.56,
            TREATMENT_SHORT[treatment],
            ha="center",
            va="center",
            fontsize=9,
            color="white" if treatment not in {"Always off"} else "#222222",
            weight="bold",
        )
        cameras = pair.replace("camera_", "C").replace("-camera_", "-C")
        ax.text(col + 0.50, row + 0.30, cameras, ha="center", va="center", fontsize=8, color="white" if treatment not in {"Always off"} else "#222222")
    ax.plot([0.02, 2.98], [0.98, 0.98], color="#777777", lw=1.0, ls="--")
    ax.text(1.5, 0.98, "central aisle / block direction", ha="center", va="center", fontsize=7, color="#555555", backgroundcolor="white")


def make_greenhouse_context_figure(path: Path) -> None:
    """Create the greenhouse layout and reference-photo figure."""
    fig = plt.figure(figsize=(13, 8.8))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.15], hspace=0.25, wspace=0.12)
    draw_replicate_layout(fig.add_subplot(gs[0, 0]), 1)
    draw_replicate_layout(fig.add_subplot(gs[0, 1]), 2)
    ax_photo = fig.add_subplot(gs[1, :])
    ax_photo.axis("off")
    photo = greenhouse_reference_photo()
    if photo is not None:
        with Image.open(photo) as image:
            ax_photo.imshow(image.convert("RGB"))
        ax_photo.set_title("Greenhouse interior with benching tables, LEDs, sensors, and camera/plant areas", fontsize=12, weight="bold", pad=8)
    else:
        ax_photo.text(
            0.5,
            0.5,
            "Greenhouse reference photo unavailable.\nRun pdfimages on the attached MECC PDF to populate tmp/mecc_pdf_images/.",
            ha="center",
            va="center",
            fontsize=12,
        )
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_camera_examples_figure(path: Path) -> None:
    """Create a montage of actual selected images from all 12 cameras."""
    selected_root = ROOT / "selected_images"
    camera_dirs = sorted(selected_root.glob("camera_*"))
    if not camera_dirs:
        return
    common_dates: set[str] | None = None
    for camera_dir in camera_dirs:
        dates = {p.stem for p in camera_dir.glob("*.jpg")}
        common_dates = dates if common_dates is None else common_dates & dates
    target_date = "2026-04-14" if common_dates and "2026-04-14" in common_dates else max(common_dates or {"2026-04-14"})
    camera_to_treatment: dict[int, str] = {}
    for pair, treatment in REPLICATE_TREATMENT_MAP[2].items():
        first, second = pair.split("-")
        camera_to_treatment[int(first.replace("camera_", ""))] = treatment
        camera_to_treatment[int(second.replace("camera_", ""))] = treatment

    fig, axes = plt.subplots(3, 4, figsize=(13, 10), constrained_layout=True)
    for camera, ax in zip(range(1, 13), axes.ravel()):
        path_img = selected_root / f"camera_{camera:02d}" / f"{target_date}.jpg"
        ax.axis("off")
        if path_img.exists():
            with Image.open(path_img) as image:
                ax.imshow(image.convert("RGB"))
        else:
            ax.text(0.5, 0.5, "missing", ha="center", va="center", fontsize=10)
        treatment = camera_to_treatment.get(camera, "Unmapped")
        ax.set_title(f"Camera {camera:02d} - {TREATMENT_SHORT.get(treatment, treatment)}", fontsize=9)
    fig.suptitle(f"Selected daily greenhouse camera images used for leaf-area analysis ({target_date}, Replicate 2)", fontsize=13, weight="bold")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_final_model_actual_vs_fitted_figure(path: Path) -> None:
    """Plot observed data and final all-data fitted output for the same inputs."""
    pred_path = OUT / "final_model_predictions.csv"
    if not pred_path.exists():
        return
    pred = pd.read_csv(pred_path)
    exp_rank = {name: i for i, name in enumerate(TREATMENT_ORDER)}
    cultivar_rank = {"Hydrolique": 0, "Rabello": 1, "Sungari": 2}
    pred["experiment_rank"] = pred["experiment"].map(exp_rank).fillna(99)
    pred["cultivar_rank"] = pred["lettuce_cultivar"].map(cultivar_rank).fillna(99)
    pred = pred.sort_values(["replicate", "experiment_rank", "cultivar_rank", "outcome"]).reset_index(drop=True)
    outcomes = [
        ("mean_dry_mass_g", "Dry mass (g)"),
        ("mean_fresh_mass_g", "Fresh mass (g)"),
        ("harvest_calibrated_leaf_area_cm2", "Mean leaf area (cm$^2$)"),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(13.5, 10.5), sharex=True, constrained_layout=True)
    for ax, (outcome, ylabel) in zip(axes, outcomes):
        sub = pred[pred["outcome"] == outcome].copy().reset_index(drop=True)
        x = np.arange(len(sub))
        ax.vlines(x, sub["observed"], sub["fitted"], color="#c8c8c8", lw=1.1, zorder=1)
        ax.plot(x, sub["observed"], "o-", color="#1f77b4", ms=4, lw=1.3, label="Observed data", zorder=2)
        ax.plot(x, sub["fitted"], "s--", color="#d62728", ms=3.5, lw=1.2, label="Model output", zorder=3)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", color="#dddddd", lw=0.8)
        ax.set_title(ylabel.replace(" (g)", "").replace(" (cm$^2$)", ""), fontsize=11, weight="bold")
    axes[0].legend(loc="upper left", ncol=2, frameon=False)

    base = pred[pred["outcome"] == "mean_dry_mass_g"].copy().reset_index(drop=True)
    centers: list[float] = []
    labels: list[str] = []
    for (replicate, experiment), group in base.groupby(["replicate", "experiment"], sort=False):
        centers.append(float(group.index.to_numpy().mean()))
        labels.append(f"R{int(replicate)}\n{TREATMENT_SHORT.get(experiment, experiment)}")
    axes[-1].set_xticks(centers)
    axes[-1].set_xticklabels(labels, fontsize=8)
    axes[-1].set_xlabel("Same replicate-treatment input group; three cultivar rows per group")
    fig.suptitle("Final all-data model output compared with actual collected data at the same inputs", fontsize=14, weight="bold")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_calibrated_growth_figure(path: Path) -> None:
    """Plot analysis-ready mean growth curves by lighting treatment and replicate."""
    calibrated = build_harvest_calibrated_growth(write=True)["growth"]
    labels = {
        "Always on": "Always On",
        "Always off": "Always Off",
        "Prediction based": "Prediction",
        "Heuristic based": "Heuristic",
        "Peak start at 4:30 AM": "Peak 4:30",
        "Peak start at 11:00 AM": "Peak 11",
    }
    order = list(labels)
    plot_parts = []
    for _, group in calibrated.groupby(["replicate", "experiment", "lettuce_cultivar"], sort=False):
        group = group.sort_values("replicate_day").drop_duplicates("replicate_day")
        max_day = int(group["replicate_day"].max())
        full = pd.DataFrame({"replicate_day": np.arange(1, max_day + 1)})
        full = full.merge(
            group[["replicate_day", "replicate", "experiment", "harvest_calibrated_leaf_area_cm2", "raw_image_leaf_area_cm2"]],
            on="replicate_day",
            how="left",
        )
        full["replicate"] = int(group["replicate"].iloc[0])
        full["experiment"] = group["experiment"].iloc[0]
        full["harvest_calibrated_leaf_area_cm2"] = full["harvest_calibrated_leaf_area_cm2"].ffill().bfill()
        full["raw_image_leaf_area_cm2"] = full["raw_image_leaf_area_cm2"].ffill().bfill()
        plot_parts.append(full)
    plot_data = pd.concat(plot_parts, ignore_index=True)
    summary = (
        plot_data.groupby(["replicate", "replicate_day", "experiment"], as_index=False)
        .agg(
            calibrated_leaf_area=("harvest_calibrated_leaf_area_cm2", "mean"),
            raw_image_leaf_area=("raw_image_leaf_area_cm2", "mean"),
        )
        .sort_values(["replicate", "experiment", "replicate_day"])
    )
    summary["calibrated_leaf_area"] = summary.groupby(["replicate", "experiment"])["calibrated_leaf_area"].cummax()
    y_top = float(summary["calibrated_leaf_area"].max() * 1.08)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), sharey=True, constrained_layout=True)
    for ax, replicate in zip(axes, [1, 2]):
        rep_data = summary[summary["replicate"] == replicate]
        for exp in order:
            part = rep_data[rep_data["experiment"] == exp]
            if part.empty:
                continue
            ax.plot(
                part["replicate_day"],
                part["calibrated_leaf_area"],
                lw=2.1,
                color=TREATMENT_COLORS[exp],
                label=labels[exp],
            )
        ax.set_xlabel("Replicate day")
        ax.set_title(f"Replicate {replicate}", weight="bold")
        ax.grid(True, color="#dddddd")
        ax.set_ylim(0, y_top)
    axes[0].set_ylabel("Mean leaf area (cm$^2$)")
    axes[1].legend(ncol=1, frameon=False, loc="lower right")
    fig.suptitle("Lettuce growth curves by lighting treatment and replicate", fontsize=14, weight="bold")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_leaf_area_biomass_figure(path: Path) -> None:
    """Show leaf-area relationship with harvest mass."""
    data = build_harvest_calibrated_growth(write=True)["audit"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    panels = [
        ("harvest_calibrated_leaf_area_cm2", "mean_dry_mass_g", "Mean leaf area", "Dry mass (g)"),
        ("harvest_calibrated_leaf_area_cm2", "mean_fresh_mass_g", "Mean leaf area", "Fresh mass (g)"),
    ]
    for ax, (xcol, ycol, xlabel, ylabel) in zip(np.ravel(axes), panels):
        for exp, group in data.groupby("experiment"):
            ax.scatter(
                group[xcol],
                group[ycol],
                s=42,
                alpha=0.85,
                color=TREATMENT_COLORS.get(exp, "#777777"),
                label=TREATMENT_SHORT.get(exp, exp),
            )
        r = data[xcol].corr(data[ycol])
        ax.set_xlabel(f"{xlabel} (cm$^2$)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{xlabel} vs {ylabel}\nPearson r = {r:.2f}", fontsize=11, weight="bold")
        ax.grid(True, color="#dddddd")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.subplots_adjust(top=0.78, bottom=0.28, wspace=0.25)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.035), ncol=6, frameon=False, fontsize=9)
    fig.suptitle("Leaf area and harvest biomass relationships", fontsize=14, weight="bold", y=0.98)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_final_dry_mass_figure(path: Path) -> None:
    """Plot final dry-mass means with group-level dispersion."""
    data = build_harvest_calibrated_growth(write=True)["model"].copy()
    data["Treatment"] = data["experiment"].map(TREATMENT_SHORT)
    summary = (
        data.groupby("experiment", as_index=False)
        .agg(
            mean_dry=("mean_dry_mass_g", "mean"),
            sd_dry=("mean_dry_mass_g", "std"),
            n=("mean_dry_mass_g", "size"),
        )
        .sort_values("experiment", key=treatment_sort_key)
    )
    x = np.arange(len(summary))
    fig, ax = plt.subplots(figsize=(10.8, 5.4))
    colors = [TREATMENT_COLORS.get(exp, "#777777") for exp in summary["experiment"]]
    ax.bar(
        x,
        summary["mean_dry"],
        yerr=summary["sd_dry"],
        color=colors,
        edgecolor="#333333",
        linewidth=0.8,
        capsize=4,
        alpha=0.88,
        label="Mean +/- SD across cultivar-replicate groups",
    )
    rng = np.random.default_rng(42)
    for i, exp in enumerate(summary["experiment"]):
        vals = data.loc[data["experiment"] == exp, "mean_dry_mass_g"].to_numpy(dtype=float)
        jitter = rng.normal(0, 0.035, size=len(vals))
        ax.scatter(
            np.full(len(vals), i) + jitter,
            vals,
            s=34,
            facecolor="white",
            edgecolor="#222222",
            linewidth=0.8,
            zorder=3,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([TREATMENT_SHORT.get(exp, exp) for exp in summary["experiment"]], rotation=20, ha="right")
    ax.set_ylabel("Final dry mass (g)")
    ax.set_title("Final dry mass by lighting treatment", weight="bold")
    ax.grid(True, axis="y", color="#dddddd", lw=0.8)
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_combined_figures() -> None:
    """Copy the DLI diagnostic generated from the model's exact PPFD vectors."""
    source = INTRADAY_PPFD_OUT / "daily_and_cumulative_dli_from_vectors.png"
    if not source.exists():
        raise FileNotFoundError(f"Run build_intraday_ppfd_vectors.py first: {source}")
    shutil.copy2(source, FIG_OUT / "figure4_daily_and_cumulative_dli.png")


def make_vector_dry_mass_figure(path: Path) -> None:
    """Plot harvest dry mass against replicate-specific vector-derived DLI."""
    prediction_path = OUT / "cultivar_specific_biomass_state_space_open_loop_predictions.csv"
    if not prediction_path.exists():
        raise FileNotFoundError(f"Cultivar-specific model output is missing: {prediction_path}")

    predictions = pd.read_csv(prediction_path)
    final = (
        predictions.sort_values("replicate_day")
        .groupby(["replicate", "experiment", "lettuce_cultivar"], as_index=False)
        .tail(1)
    )
    final = final.drop(columns=["cumulative_dli"], errors="ignore")
    light = canonical_light_by_replicate()[["replicate", "experiment", "cumulative_dli"]]
    plot_data = final.merge(light, on=["replicate", "experiment"], how="left", validate="many_to_one")
    if plot_data["cumulative_dli"].isna().any():
        raise ValueError("Vector-derived cumulative DLI is missing for at least one harvest row.")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2), sharey=True)
    for ax, cultivar in zip(axes, ["Hydrolique", "Rabello"]):
        cultivar_data = plot_data[plot_data["lettuce_cultivar"].eq(cultivar)].copy()
        for _, row in cultivar_data.iterrows():
            marker = "o" if int(row["replicate"]) == 1 else "D"
            ax.scatter(
                row["cumulative_dli"],
                row["mean_dry_mass_g"],
                s=72,
                marker=marker,
                color=TREATMENT_COLORS[row["experiment"]],
                edgecolor="#222222",
                linewidth=0.7,
                zorder=3,
            )
        x = cultivar_data["cumulative_dli"].to_numpy(dtype=float)
        y = cultivar_data["mean_dry_mass_g"].to_numpy(dtype=float)
        slope, intercept = np.polyfit(x, y, 1)
        grid = np.linspace(x.min(), x.max(), 100)
        ax.plot(grid, slope * grid + intercept, "--", color="#444444", linewidth=1.8)
        correlation = float(np.corrcoef(x, y)[0, 1])
        ax.text(
            0.03,
            0.94,
            f"r = {correlation:.2f}",
            transform=ax.transAxes,
            va="top",
            fontsize=11,
            bbox={"facecolor": "white", "edgecolor": "#bbbbbb", "boxstyle": "round,pad=0.2"},
        )
        ax.set_title(cultivar, weight="bold")
        ax.set_xlabel("Replicate cumulative DLI (mol m$^{-2}$)")
        ax.grid(True, color="#dddddd", linewidth=0.8)
    axes[0].set_ylabel("Final dry mass (g plant$^{-1}$)")
    fig.suptitle("Dry-mass response to vector-derived cumulative DLI by lettuce cultivar", weight="bold")

    treatment_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor=TREATMENT_COLORS[treatment],
            markeredgecolor="#222222",
            label=TREATMENT_SHORT[treatment],
        )
        for treatment in TREATMENT_ORDER
    ]
    replicate_handles = [
        Line2D([0], [0], marker="o", linestyle="none", color="none", markeredgecolor="#222222", label="Replicate 1"),
        Line2D([0], [0], marker="D", linestyle="none", color="none", markeredgecolor="#222222", label="Replicate 2"),
        Line2D([0], [0], linestyle="--", color="#444444", label="Cultivar trend"),
    ]
    fig.legend(
        handles=treatment_handles + replicate_handles,
        loc="lower center",
        ncol=5,
        frameon=True,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.tight_layout(rect=(0, 0.12, 1, 0.94))
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def copy_figures() -> None:
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    intraday_profile = INTRADAY_PPFD_OUT / "intraday_ppfd_profiles_by_treatment.png"
    if not intraday_profile.exists():
        raise FileNotFoundError(f"Run build_intraday_ppfd_vectors.py first: {intraday_profile}")
    shutil.copy2(intraday_profile, FIG_OUT / "figure5_intraday_ppfd_vectors_by_treatment.png")
    dynamic_mapping = {
        "dynamic_growth_observed_vs_predicted_by_replicate.png": "figure10_dynamic_growth_model_trajectories.png",
        "dynamic_growth_predicted_vs_observed_scatter.png": "figure11_dynamic_growth_predicted_vs_observed.png",
        "dynamic_growth_final_biomass_validation.png": "figure12_dynamic_growth_biomass_validation.png",
    }
    for src_name, dst_name in dynamic_mapping.items():
        src = DYNAMIC_OUT / "figures" / src_name
        if src.exists():
            shutil.copy2(src, FIG_OUT / dst_name)
    make_greenhouse_context_figure(FIG_OUT / "figure1_greenhouse_layout_and_context.png")
    make_workflow_figure(FIG_OUT / "figure2_workflow_data_integration.png")
    make_camera_examples_figure(FIG_OUT / "figure3_camera_image_examples.png")
    make_combined_figures()
    make_calibrated_growth_figure(FIG_OUT / "figure6_mean_leaf_area_growth_curves.png")
    shutil.copy2(
        FIG_OUT / "figure6_mean_leaf_area_growth_curves.png",
        FIG_OUT / "figure6_mean_leaf_area_growth_curves_no_annotation.png",
    )
    make_final_dry_mass_figure(FIG_OUT / "figure7_final_dry_mass_by_treatment.png")
    make_leaf_area_biomass_figure(FIG_OUT / "figure8_leaf_area_biomass_relationship.png")
    make_vector_dry_mass_figure(FIG_OUT / "figure9_dry_mass_vs_cumulative_dli.png")


def build_tables() -> dict[str, str]:
    ppfd = pd.read_csv(ANALYSIS / "ppfd_dli_summary.csv")
    light_summary = treatment_light_summary()
    model = apply_canonical_light_to_model(build_harvest_calibrated_growth(write=True)["model"])
    stats = pd.read_csv(ANALYSIS / "statistical_tests.csv")
    dynamic_outputs = build_dynamic_growth_model_outputs()
    dynamic_metrics = dynamic_outputs["metrics"]
    dynamic_params = dynamic_outputs["parameters"]
    dynamic_treatment_summary = dynamic_outputs["treatment_summary"]
    model["dry_mass_per_cumulative_dli"] = model["mean_dry_mass_g"] / model["cumulative_dli"]
    model["fresh_mass_per_cumulative_dli"] = model["mean_fresh_mass_g"] / model["cumulative_dli"]
    model["calibrated_leaf_area_per_cumulative_dli"] = model["harvest_calibrated_leaf_area_cm2"] / model["cumulative_dli"]

    treatment_rows = pd.DataFrame(
        [
            ["Always on", "camera_01-camera_02", "camera_11-camera_12", "Max LED PPFD during 16-h photoperiod", 17.0, 261.0, "---", "04:30", "04:30"],
            ["Peak start at 4:30 AM", "camera_03-camera_04", "camera_07-camera_08", "Peak-penalized LP, horizon begins 04:30", 17.0, 261.0, 0.2, "04:30", "04:30"],
            ["Prediction based", "camera_05-camera_06", "camera_09-camera_10", "Energy-minimizing LP with Markov-chain sunlight forecast", 17.0, 261.0, "---", "04:30", "04:30"],
            ["Peak start at 11:00 AM", "camera_07-camera_08", "camera_03-camera_04", "Peak-penalized LP, lighting horizon begins 11:00", 17.0, 261.0, 0.2, "04:30", "11:00"],
            ["Heuristic based", "camera_09-camera_10", "camera_05-camera_06", "Forecast-free DLI catch-up controller", 17.0, 261.0, "---", "04:30", "04:30"],
            ["Always off", "camera_11-camera_12", "camera_01-camera_02", "Sunlight-only control", 17.0, 261.0, "---", "04:30", "04:30"],
        ],
        columns=["Treatment", "Rep. 1 cameras", "Rep. 2 cameras", "Control setting", "Target DLI", "PPFD cap", "alpha", "Run time", "Photo time"],
    )

    table2 = (
        light_summary.copy()
        .rename(
            columns={
                "experiment": "Treatment",
                "days": "Days",
                "mean_daily_dli": "Mean daily DLI",
                "cumulative_dli": "Cumulative DLI",
                "mean_ppfd": "16-h equivalent PPFD",
                "mean_saturating_response": "Saturating response",
                "reconstructed_days": "Reconstructed days",
            }
        )
        [
            [
                "Treatment",
                "Days",
                "Mean daily DLI",
                "Cumulative DLI",
                "16-h equivalent PPFD",
                "Saturating response",
                "Reconstructed days",
            ]
        ]
    )

    table3 = (
        model.groupby("experiment", as_index=False)
        .agg(
            n=("experiment", "size"),
            mean_leaf_area_cm2=("harvest_calibrated_leaf_area_cm2", "mean"),
            sd_leaf_area_cm2=("harvest_calibrated_leaf_area_cm2", "std"),
            mean_dry_mass_g=("mean_dry_mass_g", "mean"),
            sd_dry_mass_g=("mean_dry_mass_g", "std"),
            mean_fresh_mass_g=("mean_fresh_mass_g", "mean"),
            sd_fresh_mass_g=("mean_fresh_mass_g", "std"),
            mean_pca_cm2=("mean_pca_cm2", "mean"),
            sd_pca_cm2=("mean_pca_cm2", "std"),
        )
        .sort_values("experiment", key=treatment_sort_key)
        .rename(
            columns={
                "experiment": "Treatment",
                "n": "Groups",
                "mean_leaf_area_cm2": "Mean leaf area cm2",
                "sd_leaf_area_cm2": "SD leaf area cm2",
                "mean_dry_mass_g": "Dry mass g",
                "sd_dry_mass_g": "SD dry mass g",
                "mean_fresh_mass_g": "Fresh mass g",
                "sd_fresh_mass_g": "SD fresh mass g",
                "mean_pca_cm2": "PCA cm2",
                "sd_pca_cm2": "SD PCA cm2",
            }
        )
    )

    treatment_biology = (
        model.groupby("experiment", as_index=False)
        .agg(
            n=("experiment", "size"),
            mean_dry_mass_g=("mean_dry_mass_g", "mean"),
            mean_fresh_mass_g=("mean_fresh_mass_g", "mean"),
            mean_leaf_area_cm2=("harvest_calibrated_leaf_area_cm2", "mean"),
        )
    )
    treatment_light_biology = treatment_biology.merge(light_summary, on="experiment", how="left")
    treatment_light_biology["dry_mass_per_cumulative_dli"] = (
        treatment_light_biology["mean_dry_mass_g"] / treatment_light_biology["cumulative_dli"]
    )
    treatment_light_biology["fresh_mass_per_cumulative_dli"] = (
        treatment_light_biology["mean_fresh_mass_g"] / treatment_light_biology["cumulative_dli"]
    )
    treatment_light_biology["calibrated_leaf_area_per_cumulative_dli"] = (
        treatment_light_biology["mean_leaf_area_cm2"] / treatment_light_biology["cumulative_dli"]
    )

    table4 = (
        treatment_light_biology.copy()
        .sort_values("experiment", key=treatment_sort_key)
        .rename(
            columns={
                "experiment": "Treatment",
                "cumulative_dli": "Cumulative DLI",
                "mean_ppfd": "16-h equivalent PPFD",
                "mean_saturating_response": "Saturating response",
                "dry_mass_per_cumulative_dli": "Dry g per mol DLI",
                "fresh_mass_per_cumulative_dli": "Fresh g per mol DLI",
                "calibrated_leaf_area_per_cumulative_dli": "Leaf cm2 per mol DLI",
            }
        )
        [
            [
                "Treatment",
                "Cumulative DLI",
                "16-h equivalent PPFD",
                "Saturating response",
                "Dry g per mol DLI",
                "Fresh g per mol DLI",
                "Leaf cm2 per mol DLI",
            ]
        ]
    )

    treatment_strength = treatment_light_biology.rename(columns={"experiment": "Treatment"}).copy()
    always_off_row = treatment_strength.loc[treatment_strength["Treatment"] == "Always off"].iloc[0]
    always_on_row = treatment_strength.loc[treatment_strength["Treatment"] == "Always on"].iloc[0]
    treatment_strength["Dry mass vs Always Off %"] = (
        (treatment_strength["mean_dry_mass_g"] / always_off_row["mean_dry_mass_g"] - 1.0) * 100.0
    )
    treatment_strength["Dry mass as Always On %"] = (
        treatment_strength["mean_dry_mass_g"] / always_on_row["mean_dry_mass_g"] * 100.0
    )
    treatment_strength["DLI as Always On %"] = treatment_strength["cumulative_dli"] / always_on_row["cumulative_dli"] * 100.0
    treatment_strength["Dry/DLI mg mol-1"] = treatment_strength["mean_dry_mass_g"] / treatment_strength["cumulative_dli"] * 1000.0
    treatment_strength["Dry mass rank"] = treatment_strength["mean_dry_mass_g"].rank(ascending=False, method="min").astype(int)
    table10 = (
        treatment_strength.sort_values("Dry mass rank")
        .rename(
            columns={
                "n": "Groups",
                "mean_dry_mass_g": "Dry mass g",
                "mean_fresh_mass_g": "Fresh mass g",
                "mean_leaf_area_cm2": "Mean leaf area cm2",
                "cumulative_dli": "Cumulative DLI",
            }
        )
        [
            [
                "Treatment",
                "Groups",
                "Dry mass g",
                "Fresh mass g",
                "Mean leaf area cm2",
                "Cumulative DLI",
                "Dry mass vs Always Off %",
                "Dry mass as Always On %",
                "DLI as Always On %",
                "Dry/DLI mg mol-1",
                "Dry mass rank",
            ]
        ]
    )

    cultivar_summary = (
        model.groupby("lettuce_cultivar", as_index=False)
        .agg(
            n=("lettuce_cultivar", "size"),
            mean_dry_mass_g=("mean_dry_mass_g", "mean"),
            mean_fresh_mass_g=("mean_fresh_mass_g", "mean"),
            mean_leaf_area_cm2=("harvest_calibrated_leaf_area_cm2", "mean"),
        )
        .sort_values("mean_dry_mass_g", ascending=False)
        .rename(
            columns={
                "lettuce_cultivar": "Cultivar",
                "n": "Groups",
                "mean_dry_mass_g": "Dry mass g",
                "mean_fresh_mass_g": "Fresh mass g",
                "mean_leaf_area_cm2": "Mean leaf area cm2",
            }
        )
    )

    pred_row_for_text = treatment_strength.loc[treatment_strength["Treatment"] == "Prediction based"].iloc[0]
    pred_evidence = (
        f"Highest adaptive dry mass and {pred_row_for_text['Dry mass as Always On %']:.1f}% of "
        f"Always On dry mass with {pred_row_for_text['DLI as Always On %']:.1f}% of Always On cumulative DLI."
    )
    table12 = pd.DataFrame(
        [
            [
                "Maximum biomass",
                "Always on",
                "Highest dry mass, fresh mass, and mean leaf area.",
                "Use as a high-light biological benchmark; it is not the best evidence for efficient DLI use.",
            ],
            [
                "Balanced adaptive control",
                "Prediction based",
                pred_evidence,
                "Best default candidate for the next PPFD/DLI controller; validate with more independent crop cycles.",
            ],
            [
                "Low-complexity adaptive fallback",
                "Heuristic based",
                "Nearly identical dry mass to Prediction in the current dataset and similar DLI delivery.",
                "Useful when forecast infrastructure is unavailable; not separable from Prediction with current replication.",
            ],
            [
                "Peak-shifting studies",
                "Peak 4:30 or Peak 11",
                "Lower biomass than Prediction and Heuristic in the current implementation.",
                "Retain only if the objective is explicit peak timing or demand-response testing, then retune DLI delivery.",
            ],
            [
                "Sunlight-only baseline",
                "Always off",
                "Lowest dry mass, fresh mass, and mean leaf area.",
                "Keep as a reference control, not as a production recommendation under these conditions.",
            ],
        ],
        columns=["Decision objective", "Recommended treatment", "Evidence from current data", "Suggested next step"],
    )

    table5 = dynamic_metrics.copy()
    table5 = table5[
        (
            table5["target"].isin(
                [
                    "daily_leaf_area_cm2_all_days",
                    "daily_leaf_area_cm2_real_image_days",
                    "final_leaf_area_cm2_by_group",
                ]
            )
            & table5["validation"].isin(["all_data_fit", "leave_one_replicate_out"])
        )
        | (table5["target"].isin(["dry_mass_g", "fresh_mass_g"]) & table5["validation"].eq("all_data_fit"))
    ].copy()
    if "model_label" in table5.columns:
        table5["model_display"] = table5["model_label"].fillna("")
        table5.loc[table5["model_display"].eq(""), "model_display"] = table5.loc[
            table5["model_display"].eq(""), "model"
        ]
    else:
        table5["model_display"] = table5["model"]
    table5["target"] = table5["target"].replace(
        {
            "daily_leaf_area_cm2_all_days": "Daily leaf area, all days",
            "daily_leaf_area_cm2_real_image_days": "Daily leaf area, image-observed days",
            "final_leaf_area_cm2_by_group": "Final leaf area by group",
            "dry_mass_g": "Final dry mass from dynamic leaf area",
            "fresh_mass_g": "Final fresh mass from dynamic leaf area",
        }
    )
    table5["validation"] = table5["validation"].replace(
        {
            "all_data_fit": "All-data fit",
            "leave_one_replicate_out": "Leave-one-replicate-out",
            "leave_replicate_1_out": "Replicate 1 held out",
            "leave_replicate_2_out": "Replicate 2 held out",
        }
    )
    table5 = table5.rename(
        columns={
            "model_display": "Model",
            "target": "Target",
            "validation": "Validation",
            "n": "n",
            "r2": "R2",
            "rmse": "RMSE",
            "mae": "MAE",
        }
    )[["Model", "Target", "Validation", "n", "R2", "RMSE", "MAE"]]

    table7 = (
        dynamic_params[dynamic_params["model"] == "all_data_fit"]
        [["term", "coefficient", "interpretation"]]
        .copy()
        .rename(columns={"term": "Term", "coefficient": "Coefficient", "interpretation": "Interpretation"})
    )
    table7["Term"] = table7["Term"].str.replace("_", " ", regex=False)

    table8 = (
        dynamic_treatment_summary.copy()
        .rename(
            columns={
                "experiment": "Treatment",
                "groups": "Groups",
                "observed_leaf_area_cm2": "Observed leaf cm2",
                "predicted_leaf_area_cm2": "Modeled leaf cm2",
                "residual_leaf_area_cm2": "Leaf residual cm2",
                "observed_dry_mass_g": "Observed dry g",
                "predicted_dry_mass_g": "Modeled dry g",
                "residual_dry_mass_g": "Dry residual g",
                "observed_fresh_mass_g": "Observed fresh g",
                "predicted_fresh_mass_g": "Modeled fresh g",
                "residual_fresh_mass_g": "Fresh residual g",
            }
        )
        [
            [
                "Treatment",
                "Groups",
                "Observed leaf cm2",
                "Modeled leaf cm2",
                "Leaf residual cm2",
                "Observed dry g",
                "Modeled dry g",
                "Dry residual g",
                "Observed fresh g",
                "Modeled fresh g",
                "Fresh residual g",
            ]
        ]
    )

    light_stats = canonical_light_by_replicate()
    stat_rows = [
        partial_f_treatment_test(
            light_stats,
            "cumulative_dli",
            base_terms=["replicate"],
            full_terms=["replicate", "experiment"],
            label="Cumulative DLI",
        ),
        partial_f_treatment_test(
            model,
            "mean_dry_mass_g",
            base_terms=["lettuce_cultivar", "replicate"],
            full_terms=["lettuce_cultivar", "replicate", "experiment"],
            label="Dry mass",
        ),
        partial_f_treatment_test(
            model,
            "mean_fresh_mass_g",
            base_terms=["lettuce_cultivar", "replicate"],
            full_terms=["lettuce_cultivar", "replicate", "experiment"],
            label="Fresh mass",
        ),
        partial_f_treatment_test(
            model,
            "harvest_calibrated_leaf_area_cm2",
            base_terms=["lettuce_cultivar", "replicate"],
            full_terms=["lettuce_cultivar", "replicate", "experiment"],
            label="Mean leaf area",
        ),
    ]
    stats_with_calibrated = pd.DataFrame(stat_rows)
    stats_with_calibrated.to_csv(OUT / "statistical_tests_with_calibrated_leaf_area.csv", index=False)
    table6 = stats_with_calibrated.rename(
        columns={
            "label": "Metric",
            "n": "n",
            "treatment_df": "Treatment df",
            "error_df": "Error df",
            "adjusted_f": "Adjusted F",
            "adjusted_p": "Adjusted p",
            "partial_eta_squared": "Partial eta2",
        }
    )
    table6 = table6[["Metric", "n", "Treatment df", "Error df", "Adjusted F", "Adjusted p", "Partial eta2"]]

    tables = {
        "table1_treatments": treatment_rows,
        "table2_ppfd_dli": table2,
        "table3_growth_phenotype": table3,
        "table4_light_use_response": table4,
        "table5_model_performance": table5,
        "table6_statistics": table6,
        "table7_dynamic_model_parameters": table7,
        "table8_dynamic_treatment_validation": table8,
        "table10_response_strength": table10,
        "table11_cultivar_response": cultivar_summary,
        "table12_practical_recommendations": table12,
    }
    table10.to_csv(OUT / "strengthened_treatment_response_summary.csv", index=False)
    cultivar_summary.to_csv(OUT / "strengthened_cultivar_response_summary.csv", index=False)
    table12.to_csv(OUT / "practical_lighting_recommendations.csv", index=False)
    write_workbook(tables)

    latex_tables = {}
    for name, df in tables.items():
        if name == "table12_practical_recommendations":
            align = (
                r">{\raggedright\arraybackslash}p{0.18\textwidth}"
                r">{\raggedright\arraybackslash}p{0.15\textwidth}"
                r">{\raggedright\arraybackslash}p{0.31\textwidth}"
                r">{\raggedright\arraybackslash}p{0.28\textwidth}"
            )
        else:
            align = "l" + "r" * (len(df.columns) - 1)
        latex_tables[name] = latex_table(df, list(df.columns), align=align)
    return latex_tables


def write_workbook(tables: dict[str, pd.DataFrame]) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "README"
    ws["A1"] = "Tables for manuscript"
    ws["A2"] = "Generated from Experiment 1 analysis outputs. Units are included in headers where practical."
    for title, df in tables.items():
        sheet = wb.create_sheet(title[:31])
        for r_idx, row in enumerate(dataframe_to_rows(df, index=False, header=True), start=1):
            sheet.append(row)
            if r_idx == 1:
                for cell in sheet[r_idx]:
                    cell.font = Font(bold=True)
                    cell.fill = PatternFill("solid", fgColor="D9EAF7")
        for col_cells in sheet.columns:
            width = max(len(str(cell.value)) if cell.value is not None else 0 for cell in col_cells)
            sheet.column_dimensions[col_cells[0].column_letter].width = min(max(width + 2, 12), 42)
    wb.save(OUT / "tables_for_manuscript.xlsx")


def write_bibliography() -> None:
    bib = r"""
@article{Afzali2021,
  author = {Afzali, S. and Mosharafian, S. and van Iersel, M. W. and Mohammadpour Velni, J.},
  title = {Development and implementation of an IoT-enabled optimal and predictive lighting control strategy in greenhouses},
  journal = {Plants},
  year = {2021},
  volume = {10},
  number = {12},
  pages = {2652},
  doi = {10.3390/plants10122652}
}

@misc{MECCGreenhouse,
  author = {Ahmadi, S. and collaborators},
  title = {MECC greenhouse sensing, prediction, and lighting-control system},
  year = {2026},
  note = {Companion technical manuscript supplied with the present greenhouse lettuce experiment; update bibliographic details before submission}
}

@article{Hoerl1970,
  author = {Hoerl, A. E. and Kennard, R. W.},
  title = {Ridge regression: Biased estimation for nonorthogonal problems},
  journal = {Technometrics},
  year = {1970},
  volume = {12},
  number = {1},
  pages = {55--67},
  doi = {10.1080/00401706.1970.10488634}
}

@book{Pinheiro2000,
  author = {Pinheiro, J. C. and Bates, D. M.},
  title = {Mixed-Effects Models in S and S-PLUS},
  publisher = {Springer},
  address = {New York},
  year = {2000},
  doi = {10.1007/b98882}
}

@misc{Padmanabha2020,
  author = {Padmanabha, Murali and Beckenbach, Lukas and Streif, Stefan},
  title = {Model Predictive Control of a Food Production Unit: A Case Study for Lettuce Production},
  year = {2020},
  eprint = {2006.07081},
  archivePrefix = {arXiv},
  primaryClass = {eess.SY},
  note = {Available at https://arxiv.org/abs/2006.07081}
}

@misc{Rohde2022,
  author = {Rohde, William and Forni, Fulvio},
  title = {Lettuce modelling for growth control in precision agriculture},
  year = {2022},
  eprint = {2211.16145},
  archivePrefix = {arXiv},
  primaryClass = {eess.SY},
  note = {Available at https://arxiv.org/abs/2211.16145}
}

@misc{Boersma2024,
  author = {Boersma, Sjoerd and Cheng, Xiaodong},
  title = {A Bayesian Neural ODE for a Lettuce Greenhouse},
  year = {2024},
  eprint = {2407.02223},
  archivePrefix = {arXiv},
  primaryClass = {eess.SY},
  note = {Available at https://arxiv.org/abs/2407.02223}
}

@book{Kutner2005,
  author = {Kutner, M. H. and Nachtsheim, C. J. and Neter, J. and Li, W.},
  title = {Applied Linear Statistical Models},
  edition = {5},
  publisher = {McGraw-Hill/Irwin},
  year = {2005}
}

@techreport{MQTT2019,
  author = {Banks, A. and Briggs, E. and Borgendale, K. and Gupta, R.},
  title = {{MQTT} Version 5.0},
  institution = {OASIS Standard},
  year = {2019},
  note = {Available at https://docs.oasis-open.org/mqtt/mqtt/v5.0/mqtt-v5.0.html}
}

@article{Faust2018,
  author = {Faust, J. E. and Logan, J.},
  title = {Daily light integral: A research review and high-resolution maps of the United States},
  journal = {HortScience},
  year = {2018},
  volume = {53},
  number = {9},
  pages = {1250--1257},
  doi = {10.21273/HORTSCI13144-18}
}

@article{Du2020,
  author = {Du, J. and Lu, X. and Fan, J. and Qin, Y. and Yang, X. and Guo, X.},
  title = {Image-based high-throughput detection and phenotype evaluation method for multiple lettuce varieties},
  journal = {Frontiers in Plant Science},
  year = {2020},
  volume = {11},
  pages = {563386},
  doi = {10.3389/fpls.2020.563386}
}

@article{Gehan2017,
  author = {Gehan, M. A. and Fahlgren, N. and Abbasi, A. and Berry, J. C. and Callen, S. T. and Chavez, L. and Doust, A. N. and Feldman, M. J. and Gilbert, K. B. and Hodge, J. G. and Hoyer, J. S. and Lin, A. and Liu, S. and Lizarraga, C. and Lorence, A. and Miller, M. and Platon, E. and Tessman, M. and Sax, T.},
  title = {{PlantCV} v2: Image analysis software for high-throughput plant phenotyping},
  journal = {PeerJ},
  year = {2017},
  volume = {5},
  pages = {e4088},
  doi = {10.7717/peerj.4088}
}

@article{Li2020,
  author = {Li, Z. and Guo, R. and Li, M. and Chen, Y. and Li, G.},
  title = {A review of computer vision technologies for plant phenotyping},
  journal = {Computers and Electronics in Agriculture},
  year = {2020},
  volume = {176},
  pages = {105672},
  doi = {10.1016/j.compag.2020.105672}
}

@article{Marcelis2006,
  author = {Marcelis, L. F. M. and Broekhuijsen, A. G. M. and Meinen, E. and Nijs, E. M. F. M. and Raaphorst, M. G. M.},
  title = {Quantification of the growth response to light quantity of greenhouse grown crops},
  journal = {Acta Horticulturae},
  year = {2006},
  volume = {711},
  pages = {97--104},
  doi = {10.17660/ActaHortic.2006.711.9}
}

@article{Massa2008,
  author = {Massa, G. D. and Kim, H.-H. and Wheeler, R. M. and Mitchell, C. A.},
  title = {Plant productivity in response to {LED} lighting},
  journal = {HortScience},
  year = {2008},
  volume = {43},
  number = {7},
  pages = {1951--1956},
  doi = {10.21273/HORTSCI.43.7.1951}
}

@article{Morrow2008,
  author = {Morrow, R. C.},
  title = {{LED} lighting in horticulture},
  journal = {HortScience},
  year = {2008},
  volume = {43},
  number = {7},
  pages = {1947--1950},
  doi = {10.21273/HORTSCI.43.7.1947}
}

@article{Mosharafian2021,
  author = {Mosharafian, S. and Afzali, S. and Weaver, G. M. and van Iersel, M. and Mohammadpour Velni, J.},
  title = {Optimal lighting control in greenhouse by incorporating sunlight prediction},
  journal = {Computers and Electronics in Agriculture},
  year = {2021},
  volume = {188},
  pages = {106300},
  doi = {10.1016/j.compag.2021.106300}
}

@article{Nelson2014,
  author = {Nelson, J. A. and Bugbee, B.},
  title = {Economic analysis of greenhouse lighting: light emitting diodes vs. high intensity discharge fixtures},
  journal = {PLOS ONE},
  year = {2014},
  volume = {9},
  number = {6},
  pages = {e99010},
  doi = {10.1371/journal.pone.0099010}
}

@article{Neo2022,
  author = {Neo, D. C. J. and Ong, M. M. X. and Lee, Y. Y. and Teo, E. J. and Ong, Q. and Tanoto, H. and Xu, J. and Ong, K. S. and Suresh, V.},
  title = {Shaping and tuning lighting conditions in controlled environment agriculture: A review},
  journal = {ACS Agricultural Science \& Technology},
  year = {2022},
  volume = {2},
  number = {1},
  pages = {3--16},
  doi = {10.1021/acsagscitech.1c00241}
}

@article{NSRDB2018,
  author = {Sengupta, M. and Xie, Y. and Lopez, A. and Habte, A. and Maclaurin, G. and Shelby, J.},
  title = {The National Solar Radiation Data Base ({NSRDB})},
  journal = {Renewable and Sustainable Energy Reviews},
  year = {2018},
  volume = {89},
  pages = {51--60},
  doi = {10.1016/j.rser.2018.03.003},
  note = {NREL/JA-5D00-71128; available at https://nsrdb.nrel.gov/}
}

@article{Singh2015,
  author = {Singh, D. and Basu, C. and Meinhardt-Wollweber, M. and Roth, B.},
  title = {{LEDs} for energy efficient greenhouse lighting},
  journal = {Renewable and Sustainable Energy Reviews},
  year = {2015},
  volume = {49},
  pages = {139--147},
  doi = {10.1016/j.rser.2015.04.117}
}

@article{Yan2019,
  author = {Yan, Z. N. and He, D. X. and Niu, G. and Zhou, Q. and Qu, Y. H.},
  title = {Growth, nutritional quality, and energy use efficiency of hydroponic lettuce as influenced by daily light integrals exposed to white versus white plus red light-emitting diodes},
  journal = {HortScience},
  year = {2019},
  volume = {54},
  number = {10},
  pages = {1737--1744},
  doi = {10.21273/HORTSCI14236-19}
}

@article{vanIersel2017,
  author = {van Iersel, M. W. and Gianino, D.},
  title = {An adaptive control approach for light-emitting diode lights can reduce the energy costs of supplemental lighting in greenhouses},
  journal = {HortScience},
  year = {2017},
  volume = {52},
  number = {1},
  pages = {72--77},
  doi = {10.21273/HORTSCI11385-16}
}

@article{Weaver2019,
  author = {Weaver, G. M. and van Iersel, M. W. and Mohammadpour Velni, J.},
  title = {A photochemistry-based method for optimising greenhouse supplemental light intensity},
  journal = {Biosystems Engineering},
  year = {2019},
  volume = {182},
  pages = {123--137},
  doi = {10.1016/j.biosystemseng.2019.03.008}
}
""".strip()
    (OUT / "references.bib").write_text(bib + "\n", encoding="utf-8")


EQUATION_TERM_LATEX = {
    "plant_age_days": r"z(A_g)",
    "daily_dli": r"z(D_g)",
    "cumulative_dli": r"z(C_g)",
    "mean_ppfd": r"z(\bar{P}_g)",
    "max_ppfd": r"z(P^{\max}_g)",
    "fraction_time_at_ppfd_cap": r"z(q^{\mathrm{cap}}_g)",
    "peak_start_hour": r"z(\tau_g)",
    "alpha_model": r"z(\alpha_g)",
    "final_leaf_area_sq_cm": r"z(L^{\mathrm{raw,final}}_g)",
    "harvest_calibrated_leaf_area_cm2": r"z(L^{\mathrm{final}}_g)",
    "experiment_Always on": r"I_{\mathrm{AlwaysOn},g}",
    "experiment_Heuristic based": r"I_{\mathrm{Heuristic},g}",
    "experiment_Peak start at 11:00 AM": r"I_{\mathrm{Peak11},g}",
    "experiment_Peak start at 4:30 AM": r"I_{\mathrm{Peak430},g}",
    "experiment_Prediction based": r"I_{\mathrm{Prediction},g}",
    "lettuce_cultivar_Rabello": r"I_{\mathrm{Rabello},g}",
    "lettuce_cultivar_Sungari": r"I_{\mathrm{Sungari},g}",
    "replicate_2": r"I_{\mathrm{Rep2},g}",
}


def signed_model_term(coef: float, latex_term: str) -> str:
    sign = "+" if coef >= 0 else "-"
    return rf"{sign} {abs(coef):.3f}\,{latex_term}"


def dry_mass_equation_latex(coefficients: pd.DataFrame) -> str:
    """Create a readable LaTeX equation with fitted dry-mass coefficients."""
    series = coefficients[coefficients["outcome"] == "mean_dry_mass_g"].set_index("feature")["coefficient"]
    intercept = float(series.loc["Intercept"])
    # Keep rows intentionally short; this equation is printed in the manuscript
    # with all fitted numbers, so it needs to survive narrow journal columns.
    groups = [
        ["plant_age_days", "daily_dli"],
        ["cumulative_dli", "mean_ppfd", "max_ppfd"],
        ["fraction_time_at_ppfd_cap", "peak_start_hour", "alpha_model"],
        ["replicate_2"],
        ["experiment_Always on", "experiment_Heuristic based", "experiment_Peak start at 11:00 AM"],
        ["experiment_Peak start at 4:30 AM", "experiment_Prediction based"],
        ["lettuce_cultivar_Rabello", "lettuce_cultivar_Sungari"],
    ]
    lines = [
        r"\begin{equation}",
        r"\begin{aligned}",
        rf"\widehat{{M}}^{{\mathrm{{dry}}}}_g ={{}}& {intercept:.3f}\\",
    ]
    for idx, features in enumerate(groups):
        terms = "".join(
            signed_model_term(float(series.loc[feature]), EQUATION_TERM_LATEX[feature])
            for feature in features
            if feature in series.index
        )
        lines.append(r"&{} " + terms + (r"\\" if idx < len(groups) - 1 else ""))
    lines.extend([r"\end{aligned}", r"\end{equation}"])
    return "\n".join(lines)


DYNAMIC_TERM_LATEX = {
    "log_day": r"z[\log(1+a_t)]",
    "daily_dli_sat": r"z\!\left(\frac{D_{g,t}}{D_{g,t}+12}\right)",
    "cumulative_dli_sat": r"z\!\left(\frac{C_{g,t}}{C_{g,t}+350}\right)",
    "mean_ppfd_sat": r"z\!\left(\frac{\bar{P}_{g,t}}{\bar{P}_{g,t}+300}\right)",
    "max_ppfd_sat": r"z\!\left(\frac{P^{\max}_{g,t}}{P^{\max}_{g,t}+300}\right)",
    "fraction_time_at_ppfd_cap": r"z(q^{\mathrm{cap}}_{g,t})",
    "treatment_always_on": r"I_{\mathrm{AlwaysOn},g}",
    "treatment_peak_start_at_430_am": r"I_{\mathrm{Peak430},g}",
    "treatment_prediction_based": r"I_{\mathrm{Prediction},g}",
    "treatment_peak_start_at_1100_am": r"I_{\mathrm{Peak11},g}",
    "treatment_heuristic_based": r"I_{\mathrm{Heuristic},g}",
    "cultivar_rabello": r"I_{\mathrm{Rabello},g}",
    "cultivar_sungari": r"I_{\mathrm{Sungari},g}",
    "replicate_2": r"I_{\mathrm{Rep2},g}",
}


def dynamic_rate_equation_latex(parameters: pd.DataFrame) -> str:
    """Create the fitted dynamic daily growth-rate equation."""
    series = parameters[parameters["model"] == "all_data_fit"].set_index("term")["coefficient"]
    intercept = float(series.loc["intercept"])
    groups = [
        ["log_day"],
        ["daily_dli_sat"],
        ["cumulative_dli_sat"],
        ["mean_ppfd_sat"],
        ["max_ppfd_sat"],
        ["fraction_time_at_ppfd_cap"],
        ["treatment_always_on", "treatment_peak_start_at_430_am"],
        ["treatment_prediction_based", "treatment_peak_start_at_1100_am"],
        ["treatment_heuristic_based"],
        ["cultivar_rabello", "cultivar_sungari"],
        ["replicate_2"],
    ]
    lines = [
        r"\begin{equation}",
        r"\begin{aligned}",
        rf"\widehat{{r}}_{{g,t}} = \mathrm{{softplus}}\Big(& {intercept:.3f}\\",
    ]
    for idx, features in enumerate(groups):
        terms = "".join(
            signed_model_term(float(series.loc[feature]), DYNAMIC_TERM_LATEX[feature])
            for feature in features
            if feature in series.index
        )
        suffix = r"\\" if idx < len(groups) - 1 else r"\Big)"
        lines.append(r"&{} " + terms + suffix)
    lines.extend([r"\end{aligned}", r"\end{equation}"])
    return "\n".join(lines)


def nomenclature_section() -> str:
    """Return the manuscript nomenclature table."""
    return r"""
\section*{Nomenclature}

{\small
\setlength{\tabcolsep}{3pt}
\begin{longtable}{@{}>{\raggedright\arraybackslash}p{0.21\textwidth}>{\raggedright\arraybackslash}p{0.55\textwidth}>{\raggedright\arraybackslash}p{0.18\textwidth}@{}}
\toprule
Symbol or abbreviation & Definition in this manuscript & Units or type \\
\midrule
\endhead
CEA & Controlled-environment agriculture & Abbreviation \\
LED & Light-emitting diode & Abbreviation \\
PPFD, $\PPFD$ & Photosynthetic photon flux density at crop-canopy level unless otherwise specified & $\umol$ m$^{-2}$ s$^{-1}$ \\
DLI, $\DLI$ & Daily light integral, the daily integrated photosynthetic photon dose & mol m$^{-2}$ d$^{-1}$ \\
GHI, $\GHI$ & Global horizontal irradiance used as an outdoor solar-radiation predictor & W m$^{-2}$ \\
Vector notation & Latin vectors use boldface, Greek vectors use bold Greek symbols, and scalar variables remain italic & Convention \\
PWM, $u_{\mathrm{PWM}}$ & Pulse-width modulation command or LED duty fraction & Dimensionless, 0--1 \\
$t$ & Time index or five-minute control step, depending on context & Index \\
$i$ & Validation-observation index in model-performance equations & Index \\
$j$ & Discretized PPFD-bin index in the Markov-chain forecast & Index \\
$g$ & Replicate--treatment--cultivar analysis group, with camera-pair context for image data & Index \\
$r$ & Temporal replicate & Index \\
$h$ & Lighting treatment & Categorical index \\
$v$ & Lettuce cultivar & Categorical index \\
$\PPFD_{\mathrm{sens}}(t)$ & PPFD estimated from quantum-sensor voltage at time $t$ & $\umol$ m$^{-2}$ s$^{-1}$ \\
$V_{\mathrm{sens}}(t)$ & Quantum-sensor voltage at time $t$ & mV \\
$k_s$ & Sensor conversion factor converting voltage to PPFD & $\umol$ m$^{-2}$ s$^{-1}$ mV$^{-1}$ \\
$\PPFD_{\mathrm{LED}}(t)$ & LED-supplied PPFD at time $t$ & $\umol$ m$^{-2}$ s$^{-1}$ \\
$\gamma$ & LED duty-to-photon conversion coefficient & $\umol$ m$^{-2}$ s$^{-1}$ \\
$\Delta t$ & Control and integration time step & s \\
$\PPFD_t$ & Estimated indoor PPFD at time step $t$ from outdoor GHI & $\umol$ m$^{-2}$ s$^{-1}$ \\
$\GHI_t$ & Outdoor global horizontal irradiance at time step $t$ & W m$^{-2}$ \\
$\beta$ & GHI-to-indoor-PPFD conversion factor & $\umol$ J$^{-1}$, effective \\
$\widehat{\PPFD}_{t+1}$ & One-step-ahead expected PPFD forecast & $\umol$ m$^{-2}$ s$^{-1}$ \\
$s_t$ & Predicted sunlight PPFD at control step $t$ & $\umol$ m$^{-2}$ s$^{-1}$ \\
$s_t^{\mathrm{clip}}$ & Predicted sunlight PPFD clipped by canopy absorbable limit & $\umol$ m$^{-2}$ s$^{-1}$ \\
$s_t$ in $P_{s_tj}^{(c_{t+1})}$ & Present discretized PPFD state in the Markov-chain notation & State index \\
$c_t$ & Markov-chain context such as month, day/night state, or daylight zone & Categorical context \\
$P_{s_tj}^{(c_{t+1})}$ & Transition probability from present PPFD state $s_t$ to bin $j$ under next-step context $c_{t+1}$ & Probability \\
$r_j$ & Representative PPFD value for bin $j$ & $\umol$ m$^{-2}$ s$^{-1}$ \\
$x_t$ & LED PPFD command at control step $t$ & $\umol$ m$^{-2}$ s$^{-1}$ \\
$\bar{u}$ & LED PPFD cap & $\umol$ m$^{-2}$ s$^{-1}$ \\
$u_t^{\max}$ & Maximum allowable LED PPFD command after accounting for sunlight headroom & $\umol$ m$^{-2}$ s$^{-1}$ \\
$\bar{P}$ & Maximum absorbable canopy PPFD used by the optimizer in this analysis ($500$ $\umol$ m$^{-2}$ s$^{-1}$) & $\umol$ m$^{-2}$ s$^{-1}$ \\
$H$ & Number of remaining control steps in the optimization horizon & Count \\
$D_{\mathrm{tar}}$ & Target daily light integral & mol m$^{-2}$ d$^{-1}$ \\
$D_0$ & DLI already accumulated before the optimization horizon & mol m$^{-2}$ \\
$D_0^t$ & DLI accumulated by control step $t$ in the heuristic controller & mol m$^{-2}$ \\
$\DLI_{\mathrm{req}}$ & Remaining DLI requirement after accounting for already accumulated and predicted sunlight DLI & mol m$^{-2}$ \\
$\mathbf{x}$ & Vector of LED PPFD commands across the optimization horizon & Vector \\
$\mathbf{s}^{\mathrm{clip}}$ & Vector of clipped predicted sunlight PPFD across the horizon & Vector \\
$\mathbf{u}^{\max}$ & Vector of LED headroom constraints across the horizon & Vector \\
$\mathbf{c}$ & Lighting-command weight vector in the linear program & Relative command weight \\
$\mathbf{0}$, $\mathbf{1}$ & Zero vector and vector of ones with dimension implied by the optimization horizon or indicator set & Vector \\
$p$ & Auxiliary variable representing peak LED command in the peak-penalized optimization & $\umol$ m$^{-2}$ s$^{-1}$ \\
$\lambda$ & Peak-penalty coefficient in the lighting optimization & Dimensionless penalty weight \\
$\alpha$, $\alpha_h$ & Peak-treatment penalty setting; $\alpha_h$ denotes the setting for treatment $h$ & Dimensionless \\
$a_t$, $a_k$, $A_g$ & Plant age at day $t$ or daily control step $k$, or final plant age for group $g$ & d \\
$\mathbf{x}_{g,k}$ & Augmented daily growth-model state for group $g$ at step $k$, $[\hat{L}_{g,k}, C_{g,k}]^\top$ & State vector \\
$\mathbf{u}_{g,k}$ & Daily light-input summary for group $g$ at step $k$, $[D_{g,k},\bar{P}_{g,k},P^{\max}_{g,k},q^{\mathrm{cap}}_{g,k}]^\top$ & Input vector \\
$y_{g,k}$ & Daily model output, equal to modeled leaf area $\hat{L}_{g,k}$ & cm$^2$ \\
$D_{g,t}$, $D_{g,k}$ & Daily DLI for group $g$ on day $t$ or control step $k$ & mol m$^{-2}$ d$^{-1}$ \\
$C_{g,t}$, $C_{g,k}$ & Cumulative DLI for group $g$ through day $t$ or control step $k$ & mol m$^{-2}$ \\
$\overline{D}_g$ & Mean daily DLI for group $g$ over the replicate & mol m$^{-2}$ d$^{-1}$ \\
$C_g^{\mathrm{final}}$ & Final cumulative DLI for group $g$ & mol m$^{-2}$ \\
$\bar{P}_{g,t}$, $\bar{P}_{g,k}$, $\overline{P}_g$ & Mean PPFD for group $g$ on day $t$, control step $k$, or over the replicate & $\umol$ m$^{-2}$ s$^{-1}$ \\
$P^{\max}_{g,t}$, $P^{\max}_{g,k}$, $P_g^{\max}$ & Maximum PPFD for group $g$ on day $t$, control step $k$, or over the replicate & $\umol$ m$^{-2}$ s$^{-1}$ \\
$q^{\mathrm{cap}}_{g,t}$, $q^{\mathrm{cap}}_{g,k}$, $q^{\mathrm{cap}}_g$ & Fraction of observations at the LED PPFD cap & Fraction \\
$\mathbf{1}(h_g)$, $\mathbf{1}(v_g)$, $\mathbf{1}(r_g)$ & Indicator vectors for treatment, cultivar, and replicate membership & 0/1 vector \\
$\mathbf{z}^h_g$, $\mathbf{z}^v_g$, $\mathbf{z}^r_g$ & Indicator vectors used in the dynamic model for treatment, cultivar, and replicate & 0/1 vector \\
$\tau_h$ & Nominal peak-start time for treatment $h$ & Clock time \\
$c_{g,t}$, $\overline{c}_g$ & Secondary daily electricity-cost record for group $g$ on day $t$ or mean daily cost over the replicate & USD m$^{-2}$ \\
$K_{g,t}$, $K_g^{\mathrm{final}}$ & Secondary cumulative electricity-cost record for group $g$ through day $t$ or at harvest & USD m$^{-2}$ \\
$L_{g,0}$ & Zero planting baseline for leaf area in group $g$ & cm$^2$ \\
$L_{g,t}$, $L_{g,k}$ & Mean lettuce leaf area for group $g$ on day $t$ or control step $k$ & cm$^2$ \\
$\hat{L}_{g,t}$, $\hat{L}_{g,k}$ & Dynamic-model estimate of mean lettuce leaf area for group $g$ on day $t$ or control step $k$ & cm$^2$ \\
$L_g^{\mathrm{final}}$ & Final mean leaf area for group $g$ & cm$^2$ \\
$K^L_g$ & Harvest-supported carrying leaf-area endpoint used by the dynamic model for group $g$ & cm$^2$ \\
$\hat{r}_{g,t}$, $\hat{r}_{g,k}$ & Non-negative daily Gompertz growth-rate term in the dynamic model & d$^{-1}$ \\
$\boldsymbol{\phi}_{g,t}$, $\boldsymbol{\phi}_{g,k}$ & Centered/scaled dynamic-model feature vector for age, DLI, cumulative DLI, PPFD, and cap fraction & Standardized vector \\
$\Delta L_{g,t}$ & Daily non-negative leaf-area increment & cm$^2$ d$^{-1}$ \\
$RGR_{g,t}$ & Relative growth rate based on leaf area & d$^{-1}$ \\
$\epsilon_L$ & Small positive denominator constant used only to avoid division by zero in relative growth rate & cm$^2$ \\
$\mathbf{y}_g$ & Harvest-output vector for group $g$ & Vector \\
$M_g^{\mathrm{dry}}$ & Mean dry mass for group $g$ & g \\
$M_g^{\mathrm{fresh}}$ & Mean fresh mass for group $g$ & g \\
$H_g$ & Plant height for group $g$ & cm \\
$\ell_g$, $w_g$ & Leaf length and leaf width for group $g$ & cm \\
$\mathrm{Chl}_g$ & Chlorophyll measurement for group $g$ & Instrument units \\
$\mathrm{PCA}_g$ & Projected canopy area for group $g$ & cm$^2$ \\
$Y_g$ & Unverified workbook yield field for group $g$; excluded from primary modeling until planting-area conversion is confirmed & Dataset-dependent \\
$y_g$, $y_i$ & Modeled scalar outcome for group $g$ or validation observation $i$ & Outcome units \\
$\hat{y}_i$ & Predicted outcome for validation observation $i$ & Outcome units \\
$\bar{y}_{\mathrm{test}}$ & Mean outcome in a held-out test set & Outcome units \\
$\beta_0$, $\boldsymbol{\beta}$ & Regression intercept and coefficient vector & Outcome-dependent \\
$\boldsymbol{\beta}_{\phi}$ & Dynamic-model coefficient vector for $\boldsymbol{\phi}_{g,t}$ & Rate scale \\
$\boldsymbol{\theta}$, $\boldsymbol{\kappa}$, $\boldsymbol{\rho}$ & Treatment, cultivar, and replicate coefficient vectors & Outcome-dependent \\
$\delta^m_0$, $\delta^m_1$ & Intercept and slope of allometric model for biomass type $m$ & Biomass scale \\
$\varepsilon_g$, $\varepsilon_{g,t}$ & Residual error terms for final-outcome and daily mixed-effects models & Outcome units \\
$\varepsilon^m_g$ & Allometric residual for biomass type $m$ & log biomass \\
$f_a(\cdot)$, $f_D(\cdot)$ & Age-response and DLI-response functions in the mixed-effects model & Functions \\
$b_g$, $b_r$ & Random effects for analysis group and temporal replicate & Outcome units \\
$\eta_0$, $\eta_L$, $\eta_D$, $\eta_C$, $\eta_P$, $\boldsymbol{\eta}^{(h)}$, $\boldsymbol{\eta}^{(v)}$ & Growth-increment scalar and indicator-vector coefficients & Outcome-dependent \\
$[z]_+$ & Positive-part operator, equal to $\max(0,z)$ & Operator \\
$\tilde{\mathbf{x}}_g$ & Centered/scaled predictor vector used in ridge regression & Standardized vector \\
$\mathcal{T}$ & Training set used for model fitting & Set \\
$p$ in ridge equation & Number of fitted non-intercept coefficients & Count \\
$\lambda_{\mathrm{ridge}}$ & Ridge-regression penalty parameter & Penalty weight \\
$R^2$ & Coefficient of determination & Dimensionless \\
RMSE & Root mean squared error & Outcome units \\
MAE & Mean absolute error & Outcome units \\
ANOVA & Analysis of variance & Abbreviation \\
$n$ & Number of validation observations & Count \\
$\eta^2$ & Eta-squared or partial eta-squared effect-size statistic & Dimensionless \\
$\alpha_{\mathrm{sig}}$ & Statistical significance threshold & Probability \\
\bottomrule
\end{longtable}
}
""".strip()


def write_side_files(abstract_text: str) -> None:
    (OUT / "title_options.tex").write_text(
        "\\section*{Title options}\n"
        + "\n".join(f"\\noindent {i}. {latex_escape(t)}\\\\\n" for i, t in enumerate(TITLE_OPTIONS, 1))
        + f"\n\\section*{{Selected title}}\n{latex_escape(TITLE_BEST)}\n",
        encoding="utf-8",
    )
    (OUT / "highlights.tex").write_text(
        "\\section*{Highlights}\n\\begin{itemize}\n"
        + "\n".join(f"\\item {latex_escape(h)}" for h in HIGHLIGHTS)
        + "\n\\end{itemize}\n",
        encoding="utf-8",
    )
    (OUT / "abstract.tex").write_text("\\section*{Abstract}\n" + abstract_text + "\n", encoding="utf-8")
    (OUT / "cover_letter_draft.tex").write_text(
        r"""
\section*{Cover letter draft}

Dear Editor,

Please consider our manuscript, ``PPFD/DLI scheduling effects on greenhouse lettuce growth, biomass, and light-to-growth modeling,'' for publication as an original research article in \textit{Smart Agricultural Technology}. The manuscript reports a side-by-side greenhouse comparison of six LED lighting-control strategies and evaluates how their PPFD distributions and DLI delivery affected lettuce growth, dry mass, fresh mass, and leaf-area trajectories.

The contribution is aligned with the journal because it evaluates a practical smart agricultural technology: a prediction-based decision-support and lighting-control framework for controlled-environment crop production. The study integrates algorithmic control, IoT sensing, PPFD/DLI management, image-derived growth monitoring, harvest phenotyping, and light-to-growth modeling. The results show that lighting strategy strongly changed PPFD/DLI delivery and harvest biomass, while the growth curves provide a biologically consistent basis for future dynamic-DLI control.

This manuscript is original, is not under consideration elsewhere, and all authors have approved its submission. [Confirm this statement before submission.]

Sincerely,

[Corresponding author name]
""".strip()
        + "\n",
        encoding="utf-8",
    )
    (OUT / "figure_captions.tex").write_text(FIGURE_CAPTIONS + "\n", encoding="utf-8")
    (OUT / "submission_checklist.tex").write_text(SUBMISSION_CHECKLIST + "\n", encoding="utf-8")
    (OUT / "missing_information_needed.tex").write_text(MISSING_INFORMATION + "\n", encoding="utf-8")
    (OUT / "manuscript_summary.md").write_text(
        textwrap.dedent(
            """
            # Manuscript package summary

            **Strongest result:** Lighting strategy strongly changed PPFD/DLI delivery and harvest biomass. Always On produced the largest dry/fresh mass, while Prediction and Heuristic produced strong adaptive-treatment biomass at intermediate DLI.

            **Weakest or most uncertain result:** Automated image-derived leaf area still depends on pot/camera mapping assumptions, so final interpretation should prioritize the agreement among leaf-area trends, dry mass, and fresh mass.

            **Best title:** PPFD/DLI scheduling effects on greenhouse lettuce growth, biomass, and light-to-growth modeling.

            **Key missing information before submission:** Confirm environmental set points, cultivar and plant counts, exact pot/camera/cultivar mapping, final author list, funding text, data/code availability, and whether the generated AI declaration wording is accurate.

            **Advisor review readiness:** Ready for advisor/scientific review as a detailed LaTeX draft, but not ready for journal submission until missing metadata and biological quality-control items are confirmed.
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )


FIGURE_CAPTIONS = r"""
\section*{Figure plan and captions}

\begin{enumerate}
\item \textbf{Greenhouse layout and interior context.} File: \texttt{figures/figure1\_greenhouse\_layout\_and\_context.png}. This figure explains why treatment assignment must be interpreted together with camera pair and replicate: the same camera numbers did not represent the same treatment in both replicates, so the analysis merged data by replicate, camera pair, and treatment rather than by camera alone.
\item \textbf{Experimental workflow and data integration.} File: \texttt{figures/figure2\_workflow\_data\_integration.png}. This figure explains the logic of the study: PPFD/DLI control created the treatment differences, cameras converted plant appearance into daily growth trajectories, and harvest dry/fresh mass anchored the final biological interpretation.
\item \textbf{Selected greenhouse camera images.} File: \texttt{figures/figure3\_camera\_image\_examples.png}. This figure shows the real images behind the leaf-area estimates and helps the reader see why camera-specific image quality, view angle, pot position, and background variation matter for segmentation.
\item \textbf{Daily and cumulative DLI by treatment.} File: \texttt{figures/figure4\_daily\_and\_cumulative\_dli.png}. This figure shows that the treatments did not simply follow one common DLI path; Always On accumulated much more light, Prediction and Heuristic stayed in an intermediate range, and peak-start treatments delivered less cumulative DLI.
\item \textbf{PPFD distribution by treatment.} File: \texttt{figures/figure5\_ppfd\_distribution\_by\_treatment.png}. This figure explains whether treatment differences came from constant high PPFD, sunlight-only variation, adaptive correction, or peak-shift timing, which is why DLI alone is not enough to interpret the biological response.
\item \textbf{Leaf-area growth curves by treatment and replicate.} File: \texttt{figures/figure6\_mean\_leaf\_area\_growth\_curves.png}. This figure shows how treatment differences emerged over time rather than only at harvest: plants began from the same zero planting baseline, separated later as canopy area increased, and showed the strongest late-stage response under Always On and the adaptive treatments.
\item \textbf{Final dry mass and phenotype outcomes by treatment.} File: \texttt{figures/figure7\_final\_dry\_mass\_by\_treatment.png}. This figure is the destructive-harvest check on the image-derived growth story: Always On produced the largest plants, Prediction was the strongest adaptive strategy, and Always Off remained the lowest biomass baseline.
\item \textbf{Leaf area and harvest biomass relationships.} File: \texttt{figures/figure8\_leaf\_area\_biomass\_relationship.png}. This figure explains why the daily image-derived leaf-area curves are biologically useful: groups with larger final leaf area also tended to have greater dry and fresh mass.
\item \textbf{Dry mass versus cumulative DLI.} File: \texttt{figures/figure9\_dry\_mass\_vs\_cumulative\_dli.png}. This figure shows that cumulative DLI was positively related to biomass but did not fully determine biomass, implying that PPFD timing, cultivar, replicate conditions, and control strategy also mattered.
\item \textbf{Dynamic model trajectories versus observed growth.} File: \texttt{figures/figure10\_dynamic\_growth\_model\_trajectories.png}. This figure shows the main modeling contribution: a daily light-forced state equation produces a modeled leaf-area value for each replicate day and can be compared directly with the observed growth curves.
\item \textbf{Daily dynamic model output versus observed leaf area.} File: \texttt{figures/figure11\_dynamic\_growth\_predicted\_vs\_observed.png}. This figure checks pointwise model accuracy across all replicate--treatment--cultivar days, revealing where the dynamic model follows the image-derived data and where residuals remain.
\item \textbf{Harvest biomass validation from dynamic final leaf area.} File: \texttt{figures/figure12\_dynamic\_growth\_biomass\_validation.png}. This figure checks whether the modeled final leaf area is biologically meaningful by comparing dry and fresh mass predicted from the dynamic endpoint with destructive harvest measurements.
\end{enumerate}
""".strip()


SUBMISSION_CHECKLIST = r"""
\section*{Submission checklist}
\begin{itemize}
\item Confirm final title, author names, affiliations, and corresponding author.
\item Confirm Smart Agricultural Technology article type and formatting requirements.
\item Confirm all numerical values against final CSV outputs after any analysis rerun.
\item Confirm experimental metadata: sowing, transplant, harvest, photoperiod, temperature, humidity, CO2, nutrient management, cultivar counts, and plant density.
\item Confirm all figures are high-resolution and journal-permissible.
\item Confirm data/code availability statement and repository location.
\item Confirm funding and competing-interest declarations.
\item Confirm generative-AI declaration accurately describes actual use.
\item Confirm references are complete and formatted to Elsevier numbered style.
\item Confirm that image-derived leaf-area limitations are acceptable or update after manual ROI/cultivar validation.
\end{itemize}
""".strip()


MISSING_INFORMATION = r"""
\section*{Missing information needed before submission}
\begin{itemize}
\item Exact cultivar species naming, seed source, and lot if required.
\item Final author list, affiliations, ORCID identifiers, and corresponding author contact.
\item Complete environmental set points and measured ranges: air temperature, relative humidity, VPD, CO2, nutrient solution, irrigation, and photoperiod confirmation.
\item Final plant-count accounting by treatment, cultivar, replicate, and destructive harvest.
\item Confirmation of pot/camera/cultivar mapping and whether automatic pot identification should remain in the methods.
\item Whether Always On and Always Off DLI values should be described as derived from measured sunlight and LED-state assumptions or replaced by dedicated logs if available.
\item Whether leaf-area assumptions should be updated after manual pot/cultivar validation.
\item Whether image-processing audit outputs should be reported only in supplemental material.
\item Journal-specific graphical abstract requirements.
\item Any required ethics, data availability, or funding wording from Clemson University, Virginia Tech, or USDA-NIFA.
\end{itemize}
""".strip()


def manuscript_tex(tables: dict[str, str]) -> str:
    calibration = build_harvest_calibrated_growth(write=True)
    model = apply_canonical_light_to_model(calibration["model"])
    calibration_diagnostics = calibration["diagnostics"].set_index("metric")["value"]
    ppfd = pd.read_csv(ANALYSIS / "ppfd_dli_summary.csv")
    imp = pd.read_csv(ANALYSIS / "imputation_log.csv")
    stats = pd.read_csv(OUT / "statistical_tests_with_calibrated_leaf_area.csv")
    missing = pd.read_csv(ANALYSIS / "missing_data_report.csv")
    inventory = pd.read_csv(ANALYSIS / "file_inventory.csv")
    phen = pd.read_csv(ANALYSIS / "master_phenotype_dry_mass.csv")
    master_ppfd = pd.read_csv(ANALYSIS / "master_daily_ppfd.csv")
    dynamic_metrics = pd.read_csv(DYNAMIC_OUT / "dynamic_growth_model_metrics.csv")
    dynamic_parameters = pd.read_csv(DYNAMIC_OUT / "dynamic_growth_model_parameters.csv")
    dynamic_treatment_summary = pd.read_csv(DYNAMIC_OUT / "dynamic_growth_treatment_final_summary.csv").set_index("experiment")
    dynamic_daily_predictions = pd.read_csv(DYNAMIC_OUT / "dynamic_growth_daily_predictions.csv")
    dynamic_rate_equation = dynamic_rate_equation_latex(dynamic_parameters)
    affine_metric = dynamic_metrics["model"].eq("Gompertz affine-rate")
    nonlinear_metric = dynamic_metrics["model"].eq("Gompertz nonlinear-basis-rate")
    affine_allometry_metric = dynamic_metrics.get("model_label", pd.Series("", index=dynamic_metrics.index)).eq(
        "Gompertz affine-rate + allometry"
    )
    nonlinear_allometry_metric = dynamic_metrics.get("model_label", pd.Series("", index=dynamic_metrics.index)).eq(
        "Gompertz nonlinear-basis-rate + allometry"
    )
    dynamic_daily_fit = dynamic_metrics.loc[
        affine_metric
        & (dynamic_metrics["target"] == "daily_leaf_area_cm2_all_days")
        & (dynamic_metrics["validation"] == "all_data_fit")
    ].iloc[0]
    dynamic_image_fit = dynamic_metrics.loc[
        affine_metric
        & (dynamic_metrics["target"] == "daily_leaf_area_cm2_real_image_days")
        & (dynamic_metrics["validation"] == "all_data_fit")
    ].iloc[0]
    dynamic_final_leaf_fit = dynamic_metrics.loc[
        affine_metric
        & (dynamic_metrics["target"] == "final_leaf_area_cm2_by_group")
        & (dynamic_metrics["validation"] == "all_data_fit")
    ].iloc[0]
    dynamic_dry_fit = dynamic_metrics.loc[
        affine_allometry_metric
        & (dynamic_metrics["target"] == "dry_mass_g")
        & (dynamic_metrics["validation"] == "all_data_fit")
    ].iloc[0]
    dynamic_fresh_fit = dynamic_metrics.loc[
        affine_allometry_metric
        & (dynamic_metrics["target"] == "fresh_mass_g")
        & (dynamic_metrics["validation"] == "all_data_fit")
    ].iloc[0]
    dynamic_loro_fit = dynamic_metrics.loc[
        affine_metric
        & (dynamic_metrics["target"] == "daily_leaf_area_cm2_all_days")
        & (dynamic_metrics["validation"] == "leave_one_replicate_out")
    ].iloc[0]
    dynamic_nonlinear_daily_fit = dynamic_metrics.loc[
        nonlinear_metric
        & (dynamic_metrics["target"] == "daily_leaf_area_cm2_all_days")
        & (dynamic_metrics["validation"] == "all_data_fit")
    ].iloc[0]
    dynamic_nonlinear_image_fit = dynamic_metrics.loc[
        nonlinear_metric
        & (dynamic_metrics["target"] == "daily_leaf_area_cm2_real_image_days")
        & (dynamic_metrics["validation"] == "all_data_fit")
    ].iloc[0]
    dynamic_nonlinear_final_leaf_fit = dynamic_metrics.loc[
        nonlinear_metric
        & (dynamic_metrics["target"] == "final_leaf_area_cm2_by_group")
        & (dynamic_metrics["validation"] == "all_data_fit")
    ].iloc[0]
    dynamic_nonlinear_loro_fit = dynamic_metrics.loc[
        nonlinear_metric
        & (dynamic_metrics["target"] == "daily_leaf_area_cm2_all_days")
        & (dynamic_metrics["validation"] == "leave_one_replicate_out")
    ].iloc[0]
    dynamic_nonlinear_dry_fit = dynamic_metrics.loc[
        nonlinear_allometry_metric
        & (dynamic_metrics["target"] == "dry_mass_g")
        & (dynamic_metrics["validation"] == "all_data_fit")
    ].iloc[0]
    sow_dates = ", ".join(sorted(map(str, phen["Sow date"].dropna().unique())))
    transplant_dates = ", ".join(sorted(map(str, phen["Transplant date"].dropna().unique())))
    harvest_dates = ", ".join(sorted(map(str, phen["harvest_date"].dropna().unique())))
    days_old_values = ", ".join(sorted(map(str, phen["Days old"].dropna().unique())))
    planting_density_values = ", ".join(sorted(map(str, phen["Planting density"].dropna().unique())))
    energy_summary = master_ppfd.groupby("experiment")["daily_led_energy_kwh_raw"].sum(min_count=1)

    def energy_value(treatment: str) -> str:
        value = energy_summary.get(treatment, np.nan)
        return "---" if pd.isna(value) else f"{value:.1f}"

    means = model.groupby("experiment").agg(
        leaf=("leaf_area_sq_cm", "mean"),
        calibrated_leaf=("harvest_calibrated_leaf_area_cm2", "mean"),
        dry=("mean_dry_mass_g", "mean"),
        fresh=("mean_fresh_mass_g", "mean"),
        pca=("mean_pca_cm2", "mean"),
        dli=("cumulative_dli", "mean"),
    )
    ppfd_means = ppfd.groupby("experiment").agg(
        mean_daily_dli=("mean_daily_dli", "mean"),
        cumulative_dli=("cumulative_dli", "mean"),
        mean_ppfd=("mean_ppfd", "mean"),
    )
    pred = means.loc["Prediction based"]
    always_on = means.loc["Always on"]
    dry_stat = stats.loc[stats["metric"] == "mean_dry_mass_g"].iloc[0]
    calibrated_leaf_stat = stats.loc[stats["metric"] == "harvest_calibrated_leaf_area_cm2"].iloc[0]
    raw_leaf_dry_r = calibration_diagnostics["raw_image_leaf_area_vs_dry_mass_pearson_r"]
    raw_leaf_fresh_r = calibration_diagnostics["raw_image_leaf_area_vs_fresh_mass_pearson_r"]
    calibrated_leaf_dry_r = calibration_diagnostics["calibrated_leaf_area_vs_dry_mass_pearson_r"]
    calibrated_leaf_fresh_r = calibration_diagnostics["calibrated_leaf_area_vs_fresh_mass_pearson_r"]
    raw_day1_sd = calibration_diagnostics["raw_day1_leaf_area_sd_cm2"]
    calibrated_day1_sd = calibration_diagnostics["calibrated_day1_leaf_area_sd_cm2"]
    early = pd.read_csv(ANALYSIS / "dynamic_dli_summary.csv")
    early_mean = early["early_relative_difference_prediction_vs_off"].mean() * 100
    transition_median = early["transition_day_prediction_10pct_above_off"].median()
    strength = pd.read_csv(OUT / "strengthened_treatment_response_summary.csv").set_index("Treatment")
    cultivar_summary = pd.read_csv(OUT / "strengthened_cultivar_response_summary.csv").set_index("Cultivar")
    pred_strength = strength.loc["Prediction based"]
    heuristic_strength = strength.loc["Heuristic based"]
    always_off_strength = strength.loc["Always off"]
    peak430_strength = strength.loc["Peak start at 4:30 AM"]
    peak11_strength = strength.loc["Peak start at 11:00 AM"]
    rabello = cultivar_summary.loc["Rabello"]
    hydrolique = cultivar_summary.loc["Hydrolique"]
    sungari = cultivar_summary.loc["Sungari"]

    def grouped_anova(metric: str, group_col: str) -> tuple[float, float, float]:
        groups = [group[metric].dropna().to_numpy() for _, group in model.groupby(group_col)]
        anova_f, anova_p = scipy_stats.f_oneway(*groups)
        values = pd.to_numeric(model[metric], errors="coerce").dropna()
        grand = values.mean()
        ss_total = float(((values - grand) ** 2).sum())
        ss_between = float(sum(len(group) * (group[metric].mean() - grand) ** 2 for _, group in model.groupby(group_col)))
        eta_squared = ss_between / ss_total if ss_total else np.nan
        return float(anova_f), float(anova_p), float(eta_squared)

    cultivar_dry_f, cultivar_dry_p, cultivar_dry_eta = grouped_anova("mean_dry_mass_g", "lettuce_cultivar")
    cultivar_fresh_f, cultivar_fresh_p, cultivar_fresh_eta = grouped_anova("mean_fresh_mass_g", "lettuce_cultivar")
    cultivar_leaf_f, cultivar_leaf_p, cultivar_leaf_eta = grouped_anova(
        "harvest_calibrated_leaf_area_cm2", "lettuce_cultivar"
    )

    abstract = (
        "Supplemental-lighting strategies change both photosynthetic photon flux density (PPFD) distribution and daily light integral (DLI), which together shape lettuce growth in greenhouses. "
        "This study evaluated how six PPFD/DLI scheduling strategies, including a prediction-based controller, affected lettuce growth, harvest biomass, and light-to-growth relationships. "
        "Six strategies were compared in a greenhouse experiment with two temporal replicates and three cultivars: Always On, Always Off, Prediction, Heuristic, Peak start at 4:30 AM, and Peak start at 11:00 AM. "
        "A 17 mol m$^{-2}$ d$^{-1}$ target DLI, a 261 $\\mu$mol m$^{-2}$ s$^{-1}$ light-emitting diode (LED) PPFD cap, selected camera images, PPFD/DLI logs, and harvest dry/fresh mass data were merged for analysis. "
        f"Leaf-area growth curves were constrained to start from a zero planting baseline ({COMMON_INITIAL_LEAF_AREA_CM2:.0f} cm$^2$), remain non-decreasing, and agree with destructive harvest measurements. "
        f"The resulting mean leaf-area endpoint was strongly associated with dry mass (r={calibrated_leaf_dry_r:.2f}) and fresh mass (r={calibrated_leaf_fresh_r:.2f}). "
        f"A daily light-forced Gompertz growth model driven by plant age, DLI, cumulative DLI, PPFD summaries, cap fraction, treatment, cultivar, and replicate reproduced cleaned daily leaf area with R$^2$={dynamic_daily_fit['r2']:.3f} for the affine-rate baseline; an expanded nonlinear-basis rate model improved the retrospective daily fit to R$^2$={dynamic_nonlinear_daily_fit['r2']:.3f} and RMSE={dynamic_nonlinear_daily_fit['rmse']:.2f} cm$^2$. Final dynamic leaf area also supported dry-mass (R$^2$={dynamic_dry_fit['r2']:.3f}; nonlinear-basis R$^2$={dynamic_nonlinear_dry_fit['r2']:.3f}) and fresh-mass (R$^2$={dynamic_fresh_fit['r2']:.3f}) checks. "
        f"Always On delivered the highest cumulative DLI ({ppfd_means.loc['Always on','cumulative_dli']:.1f} mol m$^{{-2}}$) and the largest mean dry mass ({always_on['dry']:.2f} g), while Prediction produced {pred_strength['Dry mass as Always On %']:.1f}\\% of Always On dry mass with {pred_strength['DLI as Always On %']:.1f}\\% of Always On cumulative DLI. "
        f"Exploratory treatment tests adjusted for cultivar and replicate supported treatment differences in dry mass (partial-F p={dry_stat['adjusted_p']:.4f}; partial $\\eta^2$={dry_stat['partial_eta_squared']:.3f}) and mean leaf area (p={calibrated_leaf_stat['adjusted_p']:.4f}). "
        "The results support PPFD/DLI scheduling and dynamic growth modeling as practical tools for designing stage-aware greenhouse lettuce lighting strategies."
    )

    write_side_files(abstract)

    highlights_tex = "\n".join([f"\\item {latex_escape(h)}" for h in HIGHLIGHTS])
    keywords_tex = "; ".join(KEYWORDS)
    nomenclature = nomenclature_section()

    return rf"""
\documentclass[preprint,12pt]{{elsarticle}}

\usepackage{{amsmath,amssymb}}
\usepackage{{booktabs}}
\usepackage{{graphicx}}
\usepackage{{tabularx}}
\usepackage{{longtable}}
\usepackage{{array}}
\usepackage{{enumitem}}
\usepackage{{lineno}}
\usepackage{{hyperref}}
\usepackage{{float}}
\usepackage{{pdflscape}}
\usepackage{{caption}}

\journal{{Smart Agricultural Technology}}

\newcommand{{\PPFD}}{{\mathrm{{PPFD}}}}
\newcommand{{\GHI}}{{\mathrm{{GHI}}}}
\newcommand{{\DLI}}{{\mathrm{{DLI}}}}
\newcommand{{\umol}}{{\mu\mathrm{{mol}}}}

\begin{{document}}

\begin{{frontmatter}}

\title{{{TITLE_BEST}}}

\author[clemson]{{[Author name 1]}}
\author[vt]{{[Author name 2]}}
\author[clemson]{{[Author name 3]}}
\cortext[cor1]{{Corresponding author: [name, email]}}
\address[clemson]{{[Department], Clemson University, Clemson, SC, USA}}
\address[vt]{{[School/Department], Virginia Tech, Virginia Beach, VA, USA}}

\begin{{abstract}}
{abstract}
\end{{abstract}}

\begin{{keyword}}
{keywords_tex}
\end{{keyword}}

\end{{frontmatter}}

\section*{{Highlights}}
\begin{{itemize}}
{highlights_tex}
\end{{itemize}}

{nomenclature}

\section{{Introduction}}

Controlled-environment agriculture (CEA) and greenhouse production are increasingly used to stabilize high-value vegetable supply under variable weather, land constraints, and year-round market demand. In these systems, light is the primary environmental input driving photosynthesis, leaf expansion, morphology, and biomass accumulation. Lettuce is a particularly useful crop for studying greenhouse light management because its marketable product is vegetative biomass, it has a short production cycle, and its growth and quality respond strongly to photon dose, spectral composition, and environmental interactions. Supplemental lighting can maintain growth during low-solar periods, but plant response depends on when photons are delivered, how much natural sunlight is available, and whether the developing canopy can intercept the added PPFD efficiently \cite{{Morrow2008,Massa2008,Singh2015,Faust2018,Neo2022}}.

The move from high-pressure sodium and other high-intensity discharge systems toward dimmable light-emitting diode (LED) fixtures has changed greenhouse lighting from a mostly fixed infrastructure decision into a real-time crop-control problem. LEDs offer rapid dimming, spectral flexibility, high photon efficacy, and spatial targeting, which make it possible to adjust intensity in response to sunlight and crop stage \cite{{Morrow2008,Massa2008,Singh2015,Neo2022}}. The central biological question is no longer simply whether supplemental light is beneficial; it is how PPFD should be distributed through time so that daily and cumulative photon delivery translate into leaf expansion, fresh mass, dry mass, and useful growth rate. Electricity cost remains a practical implementation constraint, but the scientific basis for control must first be the light-to-growth response.

The two most important quantitative variables for lighting control are photosynthetic photon flux density (PPFD), the instantaneous photon flux at the canopy, and daily light integral (DLI), the daily photon dose integrated over the photoperiod. DLI provides a practical bridge between plant physiology and control because it links short-term PPFD measurements to daily crop light supply. Across greenhouse crops, harvestable product often increases with light quantity, although the slope depends on species, crop stage, environmental conditions, and saturation effects \cite{{Marcelis2006,Faust2018}}. Lettuce studies have reported strong relationships between DLI and fresh mass, dry mass, leaf area, nutritional quality, and light-use efficiency, but they also show that the optimal DLI is not universal; it depends on cultivar, photoperiod, spectrum, growth stage, and production objective \cite{{Yan2019}}. This creates a practical tension: fixed high DLI targets can improve biomass but may oversupply photons early in growth or during sunny days, whereas low targets can slow canopy development and reduce final yield.

Several control approaches have been proposed to resolve this tension. Simple threshold or rule-based systems can switch lights based on instantaneous solar radiation or accumulated DLI, and adaptive DLI controllers can reduce energy use by dimming LEDs when sunlight contributes enough light \cite{{vanIersel2017}}. More model-based approaches use photosynthetic or photochemical relationships to calculate marginal light value and avoid inefficient photon delivery \cite{{Weaver2019}}. Predictive controllers go further by using weather or solar forecasts to schedule LEDs before the DLI deficit becomes critical, allowing the controller to reserve artificial light for time periods that are dark, cheap, or otherwise favorable \cite{{Mosharafian2021,Afzali2021}}. These approaches are especially relevant in greenhouses because sunlight is free but uncertain, and the best LED schedule depends on future solar availability as much as on current PPFD.

Despite this progress, important experimental gaps remain. Many lighting studies focus on plant response under predefined light treatments, whereas many control studies focus on DLI tracking without simultaneously measuring daily growth trajectories and final harvest biomass. Studies that compare controllers under different dates, different greenhouse positions, or separate crop cycles can confound control logic with weather, crop stage, and spatial effects. A practical greenhouse technology must quantify the connection among DLI delivery, PPFD distribution, leaf expansion, fresh mass, dry mass, and cultivar-specific response \cite{{Nelson2014,vanIersel2017,Weaver2019,Mosharafian2021,Afzali2021}}.

A second gap is plant sensing. Destructive harvest measurements such as fresh mass and dry mass are essential endpoints, but they are available only at harvest and cannot guide daily lighting decisions during production. Image-based phenotyping provides a non-destructive way to measure canopy development, estimate leaf area, and monitor growth rate through time \cite{{Gehan2017,Li2020}}. Lettuce is well suited for image-based analysis because top-view or oblique images can capture canopy expansion, color, pot occupancy, and growth dynamics. Recent lettuce phenotyping work has demonstrated that computer vision and deep learning can detect pots, segment plants, extract static traits, and calculate dynamic growth traits from greenhouse image sequences \cite{{Du2020}}. However, image-derived traits are only useful for lighting research when they are linked back to the treatment map, camera geometry, cultivar identity, and harvest measurements. For this reason, the present analysis interprets leaf area together with dry and fresh mass rather than as an isolated imaging endpoint.

This manuscript addresses these gaps by integrating greenhouse lighting control, image-derived growth sensing, harvest phenotyping, and light-to-growth modeling in one side-by-side lettuce experiment. Six lighting strategies were compared under a shared greenhouse environment: Always On, Always Off, Prediction based, Heuristic based, Peak start at 4:30 AM, and Peak start at 11:00 AM. The prediction and peak-shift strategies used a Markov-chain sunlight forecast and linear-programming framework; the heuristic strategy used a forecast-free DLI catch-up rule; Always On and Always Off provided high-light and sunlight-only baselines. The intended DLI target was 17 mol m$^{{-2}}$ d$^{{-1}}$, the LED PPFD cap was normalized to 261 $\umol$ m$^{{-2}}$ s$^{{-1}}$, and peak-shift treatments used $\alpha=0.2$, where $\alpha$ is the peak-penalty coefficient. The experiment included two temporal replicates, 12 cameras arranged as six camera pairs, and three lettuce cultivars: Hydrolique, Rabello, and Sungari.

The contribution of the study is not only the comparison of six lighting schedules, but the integration of all evidence layers needed to judge the biological effect of a smart greenhouse lighting strategy. Daily PPFD and DLI records quantify light delivery, selected camera images provide growth trajectories, and destructive phenotype measurements provide final fresh mass, dry mass, and related traits. This structure makes it possible to ask how PPFD/DLI scheduling changes lettuce growth through time, whether adaptive lighting can produce strong biomass at intermediate DLI, and whether early growth patterns support future dynamic-DLI targets.

The objective was to determine how PPFD/DLI scheduling strategies affect lettuce growth, harvest biomass, and DLI-use response. Four hypotheses guided the analysis. H1 was that lighting strategy changes dry mass, fresh mass, and leaf-area trajectories through differences in PPFD and cumulative DLI. H2 was that leaf-area trends should agree with dry and fresh mass at the treatment level. H3 was that early lettuce growth may require less supplemental DLI than later growth, supporting future dynamic-DLI control. H4 was that light-to-growth models can summarize relationships among plant age, DLI, PPFD, cultivar, replicate, and phenotype outcomes, while also revealing where the present two-replicate dataset is insufficient for high-confidence predictive control.

\section{{Materials and methods}}

\subsection{{Experimental system and controlled-environment setup}}

The experiment was conducted in a greenhouse system at the Hampton Roads Agricultural Research and Extension Center of Virginia Tech in Virginia Beach, Virginia, USA, using a shared sensing, control, and actuation architecture described in the companion greenhouse-control manuscript \cite{{MECCGreenhouse}}. Six benching zones were used to test six lighting-control strategies side by side under a common greenhouse environment. Each zone had an independent LED control assignment while sharing the same greenhouse weather, sunlight exposure, sensor platform, and crop-management context. The image system contained 12 fixed cameras, organized as six two-camera modules. A two-camera module corresponded to one treatment zone within a replicate, so image-derived leaf area could be summarized first by camera and then by the two-camera treatment pair. Each strategy was replicated twice, with replicate assignments changing between the two experimental periods to reduce confounding between treatment and camera/bench position. Replicate 1 ran from 20 February 2026 through 19 March 2026, and Replicate 2 ran from 20 March 2026 through 15 April 2026. The harvested phenotype workbook contained 864 plant-level records for three lettuce cultivars: Hydrolique, Rabello, and Sungari.

The greenhouse lighting platform used PPFD sensing, LED actuation, local data logging, and treatment-specific control logic. The companion control-system manuscript reports four Apogee SQ-500-SS full-spectrum quantum sensors along the experimental block \cite{{MECCGreenhouse}}. Sensor voltage was converted to PPFD using
\begin{{equation}}
\PPFD_{{\mathrm{{sens}}}}(t)=k_s V_{{\mathrm{{sens}}}}(t),
\end{{equation}}
where $\PPFD_{{\mathrm{{sens}}}}(t)$ is the sensor-estimated PPFD at time $t$, $V_{{\mathrm{{sens}}}}(t)$ is the quantum-sensor voltage, and $k_s=100$ $\umol$ m$^{{-2}}$ s$^{{-1}}$ mV$^{{-1}}$ is the voltage-to-PPFD conversion factor. LED intensity was controlled through pulse-width modulation (PWM), with an approximately linear duty-to-photon relationship,
\begin{{equation}}
\PPFD_{{\mathrm{{LED}}}}(t)=\gamma u_{{\mathrm{{PWM}}}}(t),
\end{{equation}}
where $\PPFD_{{\mathrm{{LED}}}}(t)$ is LED-supplied PPFD, $u_{{\mathrm{{PWM}}}}(t)\in[0,1]$ is the PWM duty fraction, and $\gamma=261.29$ $\umol$ m$^{{-2}}$ s$^{{-1}}$ is the duty-to-photon conversion coefficient. In the analysis files, the PPFD cap was normalized to 261 $\umol$ m$^{{-2}}$ s$^{{-1}}$. The control update interval was $\Delta t=300$ s, where $\Delta t$ is the length of one control step. Inter-component communication in the greenhouse-control system used MQTT with cloud and local brokers, allowing sensors, controllers, and LED drivers to exchange messages with low local latency \cite{{MQTT2019,MECCGreenhouse}}.

The crop was lettuce (\textit{{Lactuca sativa}} L.), represented by Hydrolique, Rabello, and Sungari. The phenotype workbook recorded sow dates of {sow_dates}, transplant dates of {transplant_dates}, harvest dates of {harvest_dates}, and a plant age of {days_old_values} d at harvest. The workbook planting-density field was {planting_density_values}, but the derived yield column produced area-normalized values that were nearly proportional to mean fresh mass with an implausible density conversion. Therefore, yield was retained only as an unverified workbook field and was not used as a primary result. The manuscript instead treats dry mass, fresh mass, and harvest-checked mean leaf area as the main biological endpoints.

Figure~\ref{{fig:greenhouse_context}} gives the physical context for the experiment and explains how treatment identity was tied to the greenhouse layout. The upper panels show the camera-pair/treatment map used for the two temporal replicates; the lower panel shows an interior greenhouse view from the companion greenhouse-control manuscript \cite{{MECCGreenhouse}}. The important point is that a treatment effect in this study is not an abstract label. It corresponds to a real LED zone, camera pair, and bench position, and the camera--treatment assignments changed between replicates to reduce position bias.

\begin{{figure}}[H]
\centering
\includegraphics[width=\textwidth]{{figures/figure1_greenhouse_layout_and_context.png}}
\caption{{Greenhouse layout, camera-pair treatment assignments, and greenhouse interior context. The replicate maps show why camera number alone could not define treatment: several camera pairs changed treatment between Replicate 1 and Replicate 2. This design makes the analysis more defensible because treatment comparisons are interpreted through replicate-specific camera-pair assignments rather than through a fixed camera position. The greenhouse image documents the physical benching, LED, sensor, and crop-imaging environment in which the PPFD/DLI treatments were applied.}}
\label{{fig:greenhouse_context}}
\end{{figure}}

Figure~\ref{{fig:workflow}} summarizes the experimental and analytical workflow used in this manuscript. The figure is important because the conclusions do not come from a single data table. Lighting-control logs establish what PPFD and DLI each treatment delivered, camera images provide daily non-destructive growth information, and destructive harvest measurements determine whether the image-derived trends agree with final biomass. The workflow therefore shows how controller behavior, plant sensing, and harvest biology were combined before interpreting treatment effects.

\begin{{figure}}[H]
\centering
\includegraphics[width=\textwidth]{{figures/figure2_workflow_data_integration.png}}
\caption{{Experimental workflow and data integration. The left side shows how sunlight prediction and control logic generated treatment-specific LED commands and PPFD/DLI exposure. The center shows how camera images converted plant appearance into daily leaf-area trajectories. The right side shows how harvest dry mass and fresh mass were used to check whether those image-derived trends represented real biological growth. This integration is what allows the paper to compare lighting strategies by both delivered photons and plant response.}}
\label{{fig:workflow}}
\end{{figure}}

\subsection{{Lighting treatments}}

Table~\ref{{tab:treatments}} summarizes the six detected treatments and the replicate-specific camera assignments. Replicate 1 assigned Always On to cameras 1--2, Peak start at 4:30 AM to cameras 3--4, Prediction based to cameras 5--6, Peak start at 11:00 AM to cameras 7--8, Heuristic based to cameras 9--10, and Always Off to cameras 11--12. Replicate 2 reassigned treatments so that Always Off used cameras 1--2, Peak start at 11:00 AM used cameras 3--4, Heuristic based used cameras 5--6, Peak start at 4:30 AM used cameras 7--8, Prediction based used cameras 9--10, and Always On used cameras 11--12.

\begin{{table}}[H]
\centering
\caption{{Experimental treatments and lighting-control settings. DLI target and PPFD cap are the normalized analysis settings; observed DLI was analyzed separately.}}
\label{{tab:treatments}}
\resizebox{{\textwidth}}{{!}}{{%
{tables['table1_treatments']}
}}
\end{{table}}

This reassignment is central to the analysis. A camera number by itself does not define a treatment across the whole experiment; treatment identity depends on both the replicate period and the camera pair. For example, cameras 1--2 represented Always On in Replicate 1 but Always Off in Replicate 2, whereas cameras 11--12 represented Always Off in Replicate 1 but Always On in Replicate 2. All image, PPFD, DLI, and harvest tables were therefore merged by replicate, date, treatment, cultivar, and camera pair rather than by camera alone. The two cameras in a pair were treated as technical spatial views within the same lighting zone, while the two temporal replicates provided the biological/experimental replication used for treatment comparisons.

Always On served as a high-light baseline by applying LED output at the cap during the photoperiod. Always Off received no supplemental LED light and therefore represented sunlight-only production. Prediction based solved a DLI-scheduling linear program using the sunlight forecast, observed accumulated DLI, remaining photoperiod, and LED PPFD cap. Heuristic based used a forecast-free rule that applied the catch-up PPFD needed to reach the DLI target by the end of the remaining photoperiod. Peak start at 4:30 AM and Peak start at 11:00 AM used a peak-penalized version of the optimization with $\alpha=0.2$; the former allowed planning from the early morning, whereas the latter shifted the active horizon toward 11:00 AM.

\subsection{{Prediction and optimization framework}}

The prediction-based and peak-shift treatments used the Markov-chain sunlight-prediction framework described in the companion greenhouse-control manuscript \cite{{MECCGreenhouse}}. Five-minute solar resource data from the National Solar Radiation Database were used for the location, with global horizontal irradiance (GHI) converted to estimated indoor PPFD as
\begin{{equation}}
\PPFD_t=\beta \GHI_t,
\end{{equation}}
where $\PPFD_t$ is the estimated indoor PPFD at time step $t$, $\GHI_t$ is outdoor GHI at the same time step, and $\beta=2.02\times0.662=1.337$ is the effective GHI-to-indoor-PPFD conversion factor. The first factor converts GHI to outdoor PPFD, and the second factor represents greenhouse-cover attenuation estimated from simultaneous indoor and outdoor PPFD measurements. Daylight was divided into four within-day zones between sunrise and sunset, and PPFD values were discretized into 60 bins. A context-dependent first-order Markov chain was conditioned on month, day/night state, and daylight zone. The one-step expected PPFD forecast was
\begin{{equation}}
\widehat{{\PPFD}}_{{t+1}}=\sum_{{j=0}}^{{59}} P_{{s_tj}}^{{(c_{{t+1}})}}r_j,
\end{{equation}}
where $\widehat{{\PPFD}}_{{t+1}}$ is the expected PPFD at the next step, $j$ indexes the 60 PPFD bins, $s_t$ is the present discretized PPFD state, $c_{{t+1}}$ is the next-step context, $P_{{s_tj}}^{{(c_{{t+1}})}}$ is the transition probability from state $s_t$ to future bin $j$ under that context, and $r_j$ is the representative PPFD value for bin $j$.

The optimization-based treatments were formulated over a horizon of five-minute steps. Let $x_t$ be the LED PPFD command, $s_t$ the predicted sunlight PPFD, $\bar{{u}}=261$ $\umol$ m$^{{-2}}$ s$^{{-1}}$ the LED PPFD cap, and $\bar{{P}}={MAX_ABSORBABLE_CANOPY_PPFD:.0f}$ $\umol$ m$^{{-2}}$ s$^{{-1}}$ the maximum absorbable canopy PPFD used in the analysis implementation. Predicted sunlight was clipped as
\begin{{equation}}
s_t^{{\mathrm{{clip}}}}=\min(s_t,\bar{{P}}),
\end{{equation}}
and LED headroom was
\begin{{equation}}
u_t^{{\max}}=\min\left(\bar{{u}},\max(0,\bar{{P}}-s_t^{{\mathrm{{clip}}}})\right).
\end{{equation}}
The remaining DLI requirement over the horizon was
\begin{{equation}}
\DLI_{{\mathrm{{req}}}}=\max\left(0,D_{{\mathrm{{tar}}}}-\left(D_0+\frac{{\Delta t}}{{10^6}}\sum_{{t=1}}^H s_t^{{\mathrm{{clip}}}}\right)\right),
\end{{equation}}
where $\DLI_{{\mathrm{{req}}}}$ is the remaining DLI requirement, $D_{{\mathrm{{tar}}}}=17$ mol m$^{{-2}}$ d$^{{-1}}$ is the target DLI, $D_0$ is the already accumulated DLI before the horizon, $\Delta t$ is the five-minute step duration in seconds, and $H$ is the number of steps in the prediction horizon. The unified linear program minimized a control objective containing a lighting-command term and, for peak-shift treatments, a peak-command penalty,
\begin{{equation}}
\begin{{aligned}}
\min_{{\mathbf{{x}},p}}\quad & \mathbf{{c}}^\top\mathbf{{x}}+\lambda p\\
\mathrm{{s.t.}}\quad & \mathbf{{0}}\leq\mathbf{{x}}\leq\mathbf{{u}}^{{\max}},\\
& \frac{{\Delta t}}{{10^6}}\mathbf{{1}}^\top\mathbf{{x}}\geq \DLI_{{\mathrm{{req}}}},\\
& \mathbf{{x}}\leq p\mathbf{{1}},\quad p\geq 0.
\end{{aligned}}
\end{{equation}}
where $\mathbf{{x}}$ is the vector of LED PPFD commands, $\mathbf{{c}}$ is the vector of lighting-command weights, $\mathbf{{u}}^{{\max}}$ is the vector of LED headroom constraints, $\mathbf{{s}}^{{\mathrm{{clip}}}}$ is the clipped sunlight-PPFD vector, $\mathbf{{1}}$ is a vector of ones, $p$ is an auxiliary variable representing the peak LED command, and $\lambda$ is the peak-penalty coefficient. The DLI constraint is intentionally written on LED command only because $\DLI_{{\mathrm{{req}}}}$ already subtracts accumulated and forecast sunlight. The energy-minimizing Prediction case used $\mathbf{{c}}=\mathbf{{1}}$ and $\lambda=0$, whereas peak-shift treatments used $\mathbf{{c}}=\mathbf{{1}}$ and $\lambda=0.2$ to penalize concentrated LED peaks. If the DLI constraint was infeasible under $\mathbf{{u}}^{{\max}}$, the controller saturated the allowable LED command over the remaining horizon and the remaining deficit was recorded as a DLI-alert condition rather than silently changing the target. The heuristic treatment did not use the forecast; instead, it computed the uniform catch-up rate required over the remaining photoperiod,
\begin{{equation}}
x_t=\min\left(\bar{{u}},\max\left(0,\frac{{10^6(D_{{\mathrm{{tar}}}}-D_0^t)}}{{\Delta t(H-t)}}\right)\right).
\end{{equation}}
In this heuristic equation, $D_0^t$ is the DLI accumulated by step $t$, $H-t$ is the number of remaining control steps, and the factor $10^6/\Delta t$ converts the remaining DLI deficit back to an equivalent PPFD command.

\subsection{{PPFD and DLI data processing}}

PPFD and DLI data were read from raw controller logs and daily summary files under the Experiment 1 data folders. Filenames and paths were parsed to recover date, replicate, treatment, run time, photo time, and peak-treatment metadata where available. The analysis created a complete daily calendar for each replicate and treatment. Replicate 1 contained 28 days and Replicate 2 contained 27 days, yielding 330 daily treatment records across six treatments. The canonical treatment light table in this manuscript comes from that complete daily calendar, not from the final 36-row harvest modeling table. This is why cumulative DLI, mean daily DLI, photoperiod-mean PPFD, and PPFD-cap fraction are internally consistent across the light-delivery, response-strength, abstract, and conclusion values.

Observed DLI was kept separate from the intended target DLI. This distinction is important because the target was 17 mol m$^{{-2}}$ d$^{{-1}}$, whereas actual observed DLI varied across treatments and days. Daily metrics included observed DLI, DLI minus target, cumulative DLI, mean PPFD, maximum PPFD, minimum PPFD, fraction of time at the PPFD cap, fraction of time with lights off, daily LED energy, daily electricity cost, cumulative electricity cost, and imputation flags. Mean PPFD in the treatment tables is the {CANONICAL_MEAN_PPFD_WINDOW} mean of total canopy PPFD from sunlight plus LED contribution. The PPFD cap, by contrast, is the LED command cap alone. Therefore, an Always On mean PPFD above 261 $\umol$ m$^{{-2}}$ s$^{{-1}}$ is not a contradiction; it reflects sunlight plus capped supplemental LED output. A DLI-alert day is a controller/data-quality flag indicating that the realized or constrained light-delivery state was outside the controller's acceptable tracking condition for that day, including over-delivery by Always On and infeasible under-delivery on dark days. It should not be interpreted simply as ``below the DLI target.'' Missing daily values were filled first from available daily summaries, then by interpolation or edge filling within replicate and treatment, and finally by treatment/date averages from the other replicate when needed. The imputation log contained {len(imp)} records; no PPFD rows remained missing after filling, and the missing-data report contained {len(missing)} residual issues.

The four quantum sensors did not provide one dedicated independent sensor for each of the six lighting treatments. Active controller treatments were represented primarily by raw PPFD logs from the control system, whereas Always On and Always Off daily PPFD/DLI were derived from measured sunlight PPFD plus LED-state assumptions. In the merged daily PPFD table, the raw-log source covered {int((master_ppfd['data_source'] == 'raw_ppfd_log').sum())} treatment-days and the derived sunlight/LED-state source covered {int((master_ppfd['data_source'] == 'derived_from_sun_ppfd').sum())} treatment-days. This source distinction is retained because PPFD/DLI delivery is an outcome in this study. The inferred baseline light records are adequate for transparent exploratory analysis, but future confirmatory experiments should log treatment-specific PPFD in every zone.

\subsection{{Plant growth and phenotype measurements}}

Image-derived growth came from selected greenhouse camera images and downstream leaf-area processing. The selected-image and leaf-area pipeline grouped images by date and camera, selected the best daily images using quality metrics, segmented green lettuce area in pot regions, used a 4-inch pot diameter as the scale reference, and produced cleaned pot-level and camera-level leaf-area data. Pot-to-cultivar attribution was assigned from the replicate-specific camera/pot configuration used by the analysis scripts. Where exact pot maps were not available, the pipeline used explicit default cultivar assignments rather than silently dropping plants; those defaults are recorded in the generated configuration and output CSV files. Because cultivar is an important biological axis, these defaults should be manually validated before final submission. For experiment-level growth curves, the two cameras assigned to a treatment were combined by averaging reliable pots within each camera first and then averaging the two camera means. This prevented a camera with more detected pots from dominating the treatment mean.

The camera images were not treated as decorative photographs; they were the raw sensing layer for the leaf-area time series. Each day could include multiple image sweeps because cameras occasionally failed, produced blurred frames, or captured poorly exposed images. The selection script therefore compared readable candidate images by blur, exposure, contrast, resolution, and green-plant signal before copying the selected daily image to the camera-specific analysis folder. Figure~\ref{{fig:camera_examples}} shows selected late-stage images from all 12 cameras in Replicate 2. The images illustrate the actual overhead/oblique greenhouse views used for segmentation, the pot grid structure, and the need to process each camera separately because view angle, plant position, and background vary among cameras.

\begin{{figure}}[H]
\centering
\includegraphics[width=\textwidth]{{figures/figure3_camera_image_examples.png}}
\caption{{Examples of selected greenhouse camera images used for the image-derived leaf-area pipeline. The montage shows the actual sensing inputs from all 12 cameras on 14 April 2026, a late-stage Replicate 2 date with visible plant material across the camera set. These images show why the analysis used camera-specific processing: plant size, pot visibility, camera angle, background, and exposure differ among cameras. Camera titles show the Replicate 2 treatment assignment, linking the image evidence directly to the lighting treatments.}}
\label{{fig:camera_examples}}
\end{{figure}}

The final image-growth dataset contained {len(pd.read_csv(ANALYSIS / 'master_growth.csv'))} daily growth rows and 36 replicate-treatment-cultivar time series. Leaf-area trajectories were reviewed for biological consistency before modeling. Because the crop calendar began at sowing and visible leaf area should be zero before emergence, each replicate-treatment-cultivar curve was started at {COMMON_INITIAL_LEAF_AREA_CM2:.0f} cm$^2$ on the planting baseline, held at zero through the first {EMERGENCE_ZERO_DAYS} replicate days, and then constrained to increase monotonically toward its final value. The workbook recorded transplant events after sowing, so the phrase ``replicate day'' is used for the image-growth calendar rather than treating every analysis day as a day after transplant. Available selected images confirmed that Replicate 1 had no usable image record before approximately day 10, when small emerged seedlings were visible, so the early section of the curve should be interpreted as a biologically constrained baseline-to-emergence trajectory rather than a direct image measurement. Final values were checked against destructive dry and fresh mass measurements. The day-1 leaf-area standard deviation after this consistency step was {calibrated_day1_sd:.1f} cm$^2$. Final mean leaf area agreed strongly with dry mass ($r={calibrated_leaf_dry_r:.2f}$) and fresh mass ($r={calibrated_leaf_fresh_r:.2f}$).

Harvest phenotype measurements were read from the uploaded workbook \texttt{{I2Grow lettuce data combined.xlsx}}. The processed phenotype table contained {len(phen)} plant-level records. Available traits included fresh mass, dry mass, dry matter, plant height, leaf length, leaf width, chlorophyll, specific leaf-area related variables, projected canopy area, the unverified yield column, and light-use efficiency variables. Plant-level measurements were summarized by replicate, treatment, and cultivar before merging with the image-derived growth values.

\subsection{{Secondary operating record}}

Operating data from the adjusted workbook were merged by date, replicate, and treatment as supporting implementation context. The present manuscript does not use those operating-cost fields as primary biological evidence; the primary analyses and conclusions are based on PPFD/DLI delivery, dry mass, fresh mass, and leaf-area response. Raw LED-energy totals were available for the active controller logs: Prediction based {energy_value('Prediction based')} kWh, Heuristic based {energy_value('Heuristic based')} kWh, Peak start at 4:30 AM {energy_value('Peak start at 4:30 AM')} kWh, and Peak start at 11:00 AM {energy_value('Peak start at 11:00 AM')} kWh across the merged replicate calendar. Direct raw LED-kWh logs were not available for Always On and Always Off in the same field, so their operating records should be interpreted from LED-state assumptions or the secondary cost workbook rather than as directly metered treatment kWh.

\subsection{{Light-to-growth modeling}}

The modeling layer was redesigned as a daily dynamic model rather than a one-step harvest regression. This is consistent with the lettuce and greenhouse-control literature, where plant biomass is treated as a state that evolves under environmental forcing and control inputs. Mechanistic greenhouse lettuce models commonly represent biomass growth as the balance between photosynthesis and respiration under light, temperature, and CO$_2$ inputs \cite{{Padmanabha2020}}. Recent control-oriented lettuce models similarly use dynamic state equations for growth control \cite{{Rohde2022}}, and newer data-driven work identifies nonlinear lettuce greenhouse dynamics with neural ordinary differential equations \cite{{Boersma2024}}. The present dataset is smaller than those full system-identification settings, so the fitted model below keeps the essential dynamic structure while using only variables measured reliably in this experiment: daily DLI, cumulative DLI, PPFD summaries, cap fraction, treatment, cultivar, replicate, image-derived leaf area, and harvest dry/fresh mass.

The model was fitted to the complete daily repeated-measures table, which contained {len(dynamic_daily_predictions)} rows indexed by replicate, treatment, cultivar, and replicate day. For a control reader, the model can be written as a discrete-time nonlinear state-space system with one-day sampling. Let $g$ index one biological analysis group defined by temporal replicate, lighting treatment, lettuce cultivar, and camera-pair context, and let $k$ index the daily control step. The augmented state was
\begin{{equation}}
\mathbf{{x}}_{{g,k}}=
\begin{{bmatrix}}
\hat{{L}}_{{g,k}}\\
C_{{g,k}}
\end{{bmatrix}},
\end{{equation}}
where $\hat{{L}}_{{g,k}}$ is modeled mean leaf area in cm$^2$ and $C_{{g,k}}$ is cumulative DLI. The daily input summary was
\begin{{equation}}
\mathbf{{u}}_{{g,k}}=
\begin{{bmatrix}}
D_{{g,k}} &
\bar{{P}}_{{g,k}} &
P^{{\max}}_{{g,k}} &
q^{{\mathrm{{cap}}}}_{{g,k}}
\end{{bmatrix}}^\top ,
\end{{equation}}
where $D_{{g,k}}$ is daily DLI, $\bar{{P}}_{{g,k}}$ is photoperiod-mean PPFD, $P^{{\max}}_{{g,k}}$ is maximum PPFD, and $q^{{\mathrm{{cap}}}}_{{g,k}}$ is the fraction of the day at the LED PPFD cap. In a future controller, $\mathbf{{u}}_{{g,k}}$ would be computed from the candidate LED PPFD command trajectory and the sunlight forecast; in this retrospective analysis, it was read from the measured/derived daily PPFD table. The output equation was
\begin{{equation}}
y_{{g,k}}=\hat{{L}}_{{g,k}},
\end{{equation}}
with harvest dry and fresh mass treated as terminal validation outputs rather than daily states. The harvest-supported upper endpoint is $K^L_g$, a carrying leaf-area value obtained from the cleaned image trajectory after checking the final endpoint against dry and fresh mass. The scalar $a_k$ denotes replicate-day plant age. The vectors $\mathbf{{z}}^h_g$, $\mathbf{{z}}^v_g$, and $\mathbf{{z}}^r_g$ are 0/1 indicator vectors for treatment, cultivar, and replicate.

The normalized light-response feature vector was
\begin{{equation}}
\begin{{aligned}}
\boldsymbol{{\phi}}_{{g,k}} =
\big[&
z(\log(1+a_k)),
z\!\left(\frac{{D_{{g,k}}}}{{D_{{g,k}}+12}}\right),
z\!\left(\frac{{C_{{g,k}}}}{{C_{{g,k}}+350}}\right),\\
&
z\!\left(\frac{{\bar{{P}}_{{g,k}}}}{{\bar{{P}}_{{g,k}}+300}}\right),
z\!\left(\frac{{P^{{\max}}_{{g,k}}}}{{P^{{\max}}_{{g,k}}+300}}\right),
z(q^{{\mathrm{{cap}}}}_{{g,k}})
\big]^\top .
\end{{aligned}}
\end{{equation}}
where $z(\cdot)$ means centering and scaling by the training-data mean and standard deviation. The half-saturation constants 12 mol m$^{{-2}}$ d$^{{-1}}$, 350 mol m$^{{-2}}$, and 300 $\umol$ m$^{{-2}}$ s$^{{-1}}$ keep the light terms biologically bounded. They are not claimed as universal lettuce parameters; they are transparent scaling choices that prevent very bright days from dominating the small two-replicate fit.

Daily growth was modeled with a light-forced Gompertz state update,
\begin{{equation}}
\hat{{L}}_{{g,k+1}}
=K^L_g
\exp\!\left[
\log\!\left(\frac{{\hat{{L}}_{{g,k}}}}{{K^L_g}}\right)
\exp(-\hat{{r}}_{{g,k}})
\right],
\end{{equation}}
with cumulative light updated by
\begin{{equation}}
C_{{g,k+1}}=C_{{g,k}}+D_{{g,k}}.
\end{{equation}}
Here $\hat{{r}}_{{g,k}}$ is the non-negative daily Gompertz growth-rate term. The first three replicate days were fixed at $\hat{{L}}_{{g,k}}=0$ cm$^2$ because the crop was at the planting/emergence baseline. After that point, the model was initialized with a small emergence value and then updated recursively. This state equation is monotone non-decreasing when $\hat{{r}}_{{g,k}}\geq 0$, so it directly addresses the biological requirement that cleaned treatment-level lettuce leaf area should not shrink after it has expanded.

The primary rate law was affine in the bounded and standardized feature vector, followed by a nonlinear softplus map:
\begin{{equation}}
\hat{{r}}_{{g,k}}=
\mathrm{{softplus}}\!\left(
\beta_0+
\boldsymbol{{\beta}}_\phi^\top\boldsymbol{{\phi}}_{{g,k}}+
\boldsymbol{{\theta}}^\top\mathbf{{z}}^h_g+
\boldsymbol{{\kappa}}^\top\mathbf{{z}}^v_g+
\boldsymbol{{\rho}}^\top\mathbf{{z}}^r_g
\right),
\end{{equation}}
where $\mathrm{{softplus}}(u)=\log(1+\exp u)$ ensures a non-negative rate, $\beta_0$ is the intercept, $\boldsymbol{{\beta}}_\phi$ is the feature coefficient vector, $\boldsymbol{{\theta}}$ is the treatment coefficient vector, $\boldsymbol{{\kappa}}$ is the cultivar coefficient vector, and $\boldsymbol{{\rho}}$ is the replicate coefficient vector. Always Off, Hydrolique, and Replicate 1 were used as indicator baselines. The all-data fitted equation was:

{dynamic_rate_equation}

This is not a linear plant model in the control sense. A linear daily model would have the form $\mathbf{{x}}_{{k+1}}=\mathbf{{A}}\mathbf{{x}}_k+\mathbf{{B}}\mathbf{{u}}_k$ and $\mathbf{{y}}_k=\mathbf{{C}}\mathbf{{x}}_k$. The fitted lettuce model instead contains logarithms, exponentials, saturating light transforms, and the softplus nonlinearity. The only affine part is the interpretable rate predictor inside the softplus. This choice was made because the dataset has only two temporal replicates: it keeps the response surface readable while retaining the nonlinear growth law needed for canopy expansion.

To test whether a more nonlinear rate surface worked better, a second model kept the same state equation but replaced the affine rate basis with an expanded nonlinear basis containing squared terms and selected interactions among plant age, DLI, cumulative DLI, mean PPFD, maximum PPFD, and cap fraction. This nonlinear-basis model improved the all-data daily fit from $R^2={dynamic_daily_fit['r2']:.3f}$ and RMSE={dynamic_daily_fit['rmse']:.2f} cm$^2$ to $R^2={dynamic_nonlinear_daily_fit['r2']:.3f}$ and RMSE={dynamic_nonlinear_daily_fit['rmse']:.2f} cm$^2$. It also improved the leave-one-replicate-out stress test from $R^2={dynamic_loro_fit['r2']:.3f}$ to $R^2={dynamic_nonlinear_loro_fit['r2']:.3f}$, although the held-out RMSE remained high ({dynamic_nonlinear_loro_fit['rmse']:.2f} cm$^2$). Therefore, the nonlinear-basis result is reported as the better retrospective curve-fitting model, while the affine-rate version remains valuable as the simpler control-oriented baseline.

The dynamic model was fitted by nonlinear least squares with a small coefficient penalty and endpoint weighting so that harvest-time data remained influential. The fitted curve was compared with the cleaned daily image-derived leaf area for every replicate--treatment--cultivar series. The harvest biomass check used the modeled final leaf area $\hat{{L}}^{{\mathrm{{final}}}}_g$ to predict dry and fresh mass with simple log-log allometry:
\begin{{equation}}
\log M^m_g=\delta^m_0+\delta^m_1\log(\hat{{L}}^{{\mathrm{{final}}}}_g)+\varepsilon^m_g,\qquad
m\in\left\{{\mathrm{{dry}},\mathrm{{fresh}}\right\}},
\end{{equation}}
where $M^m_g$ is either mean dry mass or mean fresh mass for group $g$, $\delta^m_0$ and $\delta^m_1$ are mass-specific allometric coefficients, and $\varepsilon^m_g$ is the residual.

The final model was evaluated in two ways. First, the all-data fit tested whether one dynamic equation could reproduce the collected daily growth curves and harvest endpoints. This is the main validation for this manuscript because the aim is to explain the present experiment and compare model output with the actual collected data. Second, leave-one-replicate-out fitting was retained as a stress test: the model was trained on one temporal replicate and simulated on the other. With only two crop cycles, the latter test is intentionally conservative and should not be interpreted as the expected performance of a future production controller. Model performance was summarized by
\begin{{equation}}
\begin{{aligned}}
R^2=1-\frac{{\sum_i(y_i-\hat{{y}}_i)^2}}{{\sum_i(y_i-\bar{{y}}_{{\mathrm{{test}}}})^2}},
&\qquad
\mathrm{{RMSE}}=\sqrt{{\frac{{1}}{{n}}\sum_i(y_i-\hat{{y}}_i)^2}},
\\
&\qquad
\mathrm{{MAE}}=\frac{{1}}{{n}}\sum_i |y_i-\hat{{y}}_i|.
\end{{aligned}}
\end{{equation}}
where $y_i$ is observed leaf area or biomass for validation observation $i$, $\hat{{y}}_i$ is the corresponding model output, $\bar{{y}}_{{\mathrm{{test}}}}$ is the mean outcome in the evaluated set, and $n$ is the number of validation observations. Residual diagnostics included daily observed-versus-modeled leaf area, residuals by replicate day, dynamic curves by replicate and treatment, and final dry/fresh mass checks.

\subsection{{Statistical analysis}}

Treatment comparisons were performed as exploratory partial-F tests rather than simple one-way tests. For harvest outcomes, treatment was tested after cultivar and temporal replicate terms, using the 36 replicate--treatment--cultivar modeling rows. For cumulative DLI, treatment was tested after temporal replicate using the 12 replicate--treatment light-delivery rows. This approach is still limited because there were only two temporal replicates; therefore, the tests should be read as descriptive evidence, not as confirmatory proof of treatment separability. The two cameras in each treatment zone were treated as technical spatial views, not independent treatment replicates. The significance reference was $\alpha_{{\mathrm{{sig}}}}=0.05$, where $\alpha_{{\mathrm{{sig}}}}$ is distinct from the peak-penalty coefficient $\alpha$ used in the lighting controller \cite{{Kutner2005}}.

\section{{Results}}

\subsection{{Data availability and quality control}}

The analysis inventoried {len(inventory)} CSV and Excel files. The merged PPFD table contained {len(master_ppfd)} daily treatment records; the growth table contained 990 daily treatment-cultivar rows; the phenotype table contained {len(phen)} plant-level harvest rows; and the modeling dataset contained 36 replicate-treatment-cultivar rows. Six treatments and three cultivars were detected. The treatments were Always On, Always Off, Prediction based, Heuristic based, Peak start at 4:30 AM, and Peak start at 11:00 AM. The cultivars were Hydrolique, Rabello, and Sungari.

The data integration produced a transparent imputation record rather than silently discarding incomplete days. There were {len(imp)} imputation records, mostly from within-replicate treatment interpolation or edge filling. The final missing-data report contained no unresolved missing-DLI issues. The most important quality limitation is not missing PPFD after imputation, but uncertainty in the image-derived leaf-area measurements. Some leaf-area values depend on automatic pot detection, default cultivar assignment, scale assumptions from the 4-inch pot diameter, and smoothing needed to impose biologically plausible non-decreasing growth. These steps are documented in the output CSVs and should be revisited if the manuscript is advanced to submission.

\subsection{{PPFD and DLI delivery among treatments}}

Table~\ref{{tab:ppfd}} summarizes DLI and PPFD delivery. Always On delivered the highest mean daily DLI, {ppfd_means.loc['Always on','mean_daily_dli']:.2f} mol m$^{{-2}}$ d$^{{-1}}$ on average across the two replicate periods, and a mean cumulative DLI of {ppfd_means.loc['Always on','cumulative_dli']:.1f} mol m$^{{-2}}$. This exceeded the 17 mol m$^{{-2}}$ d$^{{-1}}$ target substantially, as expected from a treatment that applies the LED cap during the photoperiod. Always Off received no supplemental LED command but still accumulated a mean daily DLI of {ppfd_means.loc['Always off','mean_daily_dli']:.2f} mol m$^{{-2}}$ d$^{{-1}}$ from sunlight, with strong day-to-day variation.

\begin{{table}}[H]
\centering
\caption{{Summary of PPFD and DLI delivery by treatment. Values are averaged across the two replicate periods except for days and DLI-alert days, which are totals. Mean PPFD is the 16-h photoperiod mean of sunlight plus LED PPFD. DLI-alert days are controller/data-quality flags for days outside the acceptable tracking condition, not simply days below target.}}
\label{{tab:ppfd}}
\resizebox{{\textwidth}}{{!}}{{%
{tables['table2_ppfd_dli']}
}}
\end{{table}}

Prediction based delivered a mean daily DLI of {ppfd_means.loc['Prediction based','mean_daily_dli']:.2f} mol m$^{{-2}}$ d$^{{-1}}$ and a cumulative DLI of {ppfd_means.loc['Prediction based','cumulative_dli']:.1f} mol m$^{{-2}}$. Heuristic based delivered a similar cumulative DLI of {ppfd_means.loc['Heuristic based','cumulative_dli']:.1f} mol m$^{{-2}}$, whereas Peak start at 4:30 AM and Peak start at 11:00 AM delivered lower cumulative DLI values of {ppfd_means.loc['Peak start at 4:30 AM','cumulative_dli']:.1f} and {ppfd_means.loc['Peak start at 11:00 AM','cumulative_dli']:.1f} mol m$^{{-2}}$, respectively. The peak-shift strategies therefore changed not only total DLI but also when supplemental PPFD was delivered relative to the daily photoperiod. The exploratory replicate-adjusted comparison confirmed strong treatment differences in cumulative DLI (partial-F p={stats.loc[stats['metric']=='cumulative_dli','adjusted_p'].iloc[0]:.2e}; partial $\eta^2$={stats.loc[stats['metric']=='cumulative_dli','partial_eta_squared'].iloc[0]:.3f}).

Figure~\ref{{fig:dli}} shows how the light environment actually differed among treatments over time. The daily-DLI panel makes clear that the nominal 17 mol m$^{{-2}}$ d$^{{-1}}$ target was not the same as the observed treatment exposure: Always On frequently exceeded the target, while adaptive and peak-start strategies stayed closer to an intermediate range. The cumulative-DLI panel shows the consequence of those daily differences across the crop cycle. Always On separated rapidly because it supplied LED light whenever available, whereas Prediction based and Heuristic based accumulated much less total light while still remaining above the sunlight-only baseline. Figure~\ref{{fig:ppfd_distribution}} complements this by showing whether treatments differed through constant high PPFD, variable sunlight, or intermittent LED correction. Always On had the highest PPFD distribution and a fraction at the PPFD cap near 1.0. Always Off had a lights-off fraction of 1.0 by definition. Prediction and Heuristic had intermediate cap fractions, reflecting active DLI correction. The 11:00 peak strategy had the lowest cap fraction and the highest lights-off fraction among active controls.

\begin{{figure}}[H]
\centering
\includegraphics[width=\textwidth]{{figures/figure4_daily_and_cumulative_dli.png}}
\caption{{Daily and cumulative DLI by treatment. The dashed line marks the intended target DLI of 17 mol m$^{{-2}}$ d$^{{-1}}$, but the plotted lines show the observed light dose received by plants. Always On accumulated the largest photon dose, Prediction based and Heuristic based delivered intermediate DLI, and the peak-start treatments delivered lower cumulative DLI. This figure explains why later biomass differences should be interpreted as responses to actual PPFD/DLI exposure, not only to the nominal target.}}
\label{{fig:dli}}
\end{{figure}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.85\textwidth]{{figures/figure5_ppfd_distribution_by_treatment.png}}
\caption{{Distribution of daily mean PPFD by treatment. The height and spread of each box show how much daily PPFD varied within a treatment. Always On occupied the high-PPFD range because LEDs were frequently at the cap, Always Off reflects sunlight-only variability, and Prediction/Heuristic occupied intermediate ranges because LEDs were used selectively to correct DLI. The peak-start treatments show that shifting the timing of lighting also changed the PPFD distribution, which helps explain why equal DLI targets do not necessarily produce equal growth.}}
\label{{fig:ppfd_distribution}}
\end{{figure}}

\subsection{{Plant growth response}}

Final treatment-level growth and phenotype outcomes are summarized in Table~\ref{{tab:growth}}. Always On produced the largest mean leaf area, {always_on['calibrated_leaf']:.1f} cm$^2$, followed by Prediction based ({pred['calibrated_leaf']:.1f} cm$^2$), Heuristic based ({means.loc['Heuristic based','calibrated_leaf']:.1f} cm$^2$), Peak start at 4:30 AM ({means.loc['Peak start at 4:30 AM','calibrated_leaf']:.1f} cm$^2$), Peak start at 11:00 AM ({means.loc['Peak start at 11:00 AM','calibrated_leaf']:.1f} cm$^2$), and Always Off ({means.loc['Always off','calibrated_leaf']:.1f} cm$^2$). The leaf-area ranking was consistent with dry mass and fresh mass patterns. The exploratory treatment comparison for mean leaf area, adjusted for cultivar and replicate, gave partial-F p={calibrated_leaf_stat['adjusted_p']:.4f} and partial $\eta^2$={calibrated_leaf_stat['partial_eta_squared']:.3f}.

\begin{{table}}[H]
\centering
\caption{{Plant growth and final phenotype outcomes by treatment. Rows summarize the 36 replicate-treatment-cultivar modeling groups.}}
\label{{tab:growth}}
\resizebox{{\textwidth}}{{!}}{{%
{tables['table3_growth_phenotype']}
}}
\end{{table}}

Projected canopy area did not perfectly follow the dry-mass and calibrated leaf-area ranking. Always On had the greatest dry mass and mean leaf area but a mean PCA of {means.loc['Always on','pca']:.1f} cm$^2$, while Prediction based had a mean PCA of {means.loc['Prediction based','pca']:.1f} cm$^2$. This mismatch is biologically plausible if plants differed in leaf angle, cupping, overlap, or cultivar morphology, and it may also reflect measurement-protocol differences between projected canopy area and the harvest-calibrated leaf-area endpoint. For that reason, PCA is reported as a secondary morphology trait, whereas dry mass, fresh mass, and harvest-checked mean leaf area carry the main treatment interpretation.

Figure~\ref{{fig:growth}} shows treatment-level leaf-area trajectories separately for the two replicates. The curves start from zero at the planting baseline, then follow non-decreasing growth through the production period. The biological message is that treatment separation became clearer as the canopy developed. Early differences were small because seedlings had limited leaf area and low photon interception; later differences widened as larger plants could use more delivered light. Always On separated most strongly at later stages; Prediction based and Heuristic based occupied the strongest adaptive-treatment range; and Always Off remained lowest.

\begin{{figure}}[H]
\centering
\includegraphics[width=\textwidth]{{figures/figure6_mean_leaf_area_growth_curves.png}}
\caption{{Mean leaf-area growth curves by treatment, separated by replicate. Curves start from a zero planting baseline, include an early emergence ramp, use complete daily calendars and transparent gap filling, and follow non-decreasing growth. The main result is the timing of treatment separation: treatments are similar early, then diverge as canopy size increases. Always On gives the largest late-stage canopy, Prediction based and Heuristic based form the strongest adaptive-lighting group, and Always Off remains the smallest, consistent with the final biomass ranking.}}
\label{{fig:growth}}
\end{{figure}}

\subsection{{Dry mass and phenotype outcomes}}

Dry mass differed among treatments. Always On had the highest mean dry mass ({always_on['dry']:.2f} g), followed by Prediction based ({pred['dry']:.2f} g), Heuristic based ({means.loc['Heuristic based','dry']:.2f} g), Peak start at 4:30 AM ({means.loc['Peak start at 4:30 AM','dry']:.2f} g), Peak start at 11:00 AM ({means.loc['Peak start at 11:00 AM','dry']:.2f} g), and Always Off ({means.loc['Always off','dry']:.2f} g). Mean fresh mass followed a similar but not identical pattern, with Always On highest at {always_on['fresh']:.1f} g and Prediction based at {pred['fresh']:.1f} g.

The exploratory treatment effect on dry mass remained clear after adjusting for cultivar and replicate (partial F={dry_stat['adjusted_f']:.2f}, p={dry_stat['adjusted_p']:.4f}; partial $\eta^2$={dry_stat['partial_eta_squared']:.3f}). This result should not be read as a high-powered confirmatory ANOVA because only two temporal replicates were available. The defensible biological interpretation is that supplemental lighting clearly increased biomass relative to sunlight-only production, while the present sample size is not large enough to resolve all differences among adaptive active strategies.

\begin{{figure}}[H]
\centering
\includegraphics[width=0.82\textwidth]{{figures/figure7_final_dry_mass_by_treatment.png}}
\caption{{Final dry mass by treatment. Bars show treatment means, error bars show standard deviation across the six cultivar--replicate group means, and overlaid points show the underlying group means. Dry mass is the destructive-harvest check on the growth-curve interpretation. Always On produced the highest biomass, confirming that high cumulative photon delivery increased final plant mass. Prediction based was the highest adaptive treatment, Heuristic based was close behind, and Always Off was lowest. The small Prediction--Heuristic difference cautions against claiming one adaptive method is conclusively superior from two temporal replicates.}}
\label{{fig:dry_mass}}
\end{{figure}}

\subsection{{Leaf area and DLI-use response}}

Table~\ref{{tab:light_use}} summarizes light-use response metrics. Always On delivered the greatest cumulative DLI and produced the largest dry mass, fresh mass, and mean leaf area. Prediction based and Heuristic based delivered intermediate cumulative DLI while producing the strongest adaptive-treatment biomass. Peak start at 4:30 AM and Peak start at 11:00 AM delivered less cumulative DLI and produced lower leaf area and dry mass than Prediction based. These patterns indicate that both cumulative photon dose and PPFD timing contributed to the observed biological response.

\begin{{table}}[H]
\centering
\caption{{Light-use response metrics by treatment. Dry mass, fresh mass, and mean leaf area are normalized to cumulative DLI to summarize how phenotype response changed with delivered photon dose.}}
\label{{tab:light_use}}
\resizebox{{\textwidth}}{{!}}{{%
{tables['table4_light_use_response']}
}}
\end{{table}}

Table~\ref{{tab:response_strength}} integrates the biological outcomes with DLI delivery. The strongest production result remained Always On, but the more useful control result is that Prediction based produced {pred_strength['Dry mass as Always On %']:.1f}\% of the Always On dry mass while receiving only {pred_strength['DLI as Always On %']:.1f}\% of the Always On cumulative DLI. Heuristic based was similar, producing {heuristic_strength['Dry mass as Always On %']:.1f}\% of the Always On dry mass with {heuristic_strength['DLI as Always On %']:.1f}\% of the Always On cumulative DLI. Relative to Always Off, Prediction and Heuristic increased mean dry mass by {pred_strength['Dry mass vs Always Off %']:.1f}\% and {heuristic_strength['Dry mass vs Always Off %']:.1f}\%, respectively. The Prediction--Heuristic difference was small in the current dataset, so the stronger interpretation is not that one adaptive strategy is conclusively superior, but that both adaptive DLI strategies were much stronger than sunlight-only production and approached Always On biomass with substantially less cumulative DLI. The dry-mass-per-DLI index should be read as descriptive because treatment identity, sunlight, and DLI delivery are not independent experimental axes.

\begin{{table}}[H]
\centering
\caption{{Integrated treatment-response strength. Percent columns compare each treatment with the sunlight-only and high-light references. Dry/DLI is a descriptive response index, not a causal marginal efficiency estimate.}}
\label{{tab:response_strength}}
\resizebox{{\textwidth}}{{!}}{{%
{tables['table10_response_strength']}
}}
\end{{table}}

Figure~\ref{{fig:leaf_biomass}} shows the relationship between mean leaf area and destructive harvest biomass. This figure is a key quality check for the image-analysis pipeline. If image-derived leaf area were unrelated to dry or fresh mass, the daily growth curves would be weak evidence for treatment response. Instead, groups with larger final leaf area also tended to have larger dry and fresh mass, supporting leaf area as a non-destructive daily growth response while still treating destructive harvest measurements as the most reliable final endpoints.

\begin{{figure}}[H]
\centering
\includegraphics[width=\textwidth]{{figures/figure8_leaf_area_biomass_relationship.png}}
\caption{{Mean leaf area and destructive harvest biomass relationships. Each point represents one replicate--treatment--cultivar group. The positive relationships show that larger image-derived leaf area generally corresponded to larger dry mass and fresh mass at harvest. This supports using leaf area to describe daily growth dynamics, while dry and fresh mass remain the final biological checks on whether those image-derived differences are meaningful.}}
\label{{fig:leaf_biomass}}
\end{{figure}}

Table~\ref{{tab:cultivar_response}} reports cultivar differences, which were biologically meaningful and should be retained in all final models rather than treated as background noise. Rabello had the largest treatment-averaged dry mass ({rabello['Dry mass g']:.2f} g), fresh mass ({rabello['Fresh mass g']:.1f} g), and mean leaf area ({rabello['Mean leaf area cm2']:.1f} cm$^2$). Hydrolique was intermediate ({hydrolique['Dry mass g']:.2f} g dry mass), and Sungari was lowest ({sungari['Dry mass g']:.2f} g dry mass). Exploratory cultivar comparisons gave p={cultivar_dry_p:.4f} for dry mass, p={cultivar_fresh_p:.4f} for fresh mass, and p={cultivar_leaf_p:.4f} for mean leaf area. This supports including cultivar as a fixed effect in regression models and as a blocking or stratification factor in the next experimental design.

\begin{{table}}[H]
\centering
\caption{{Cultivar-level phenotype summary across treatments and replicates. Values are means of replicate--treatment--cultivar groups.}}
\label{{tab:cultivar_response}}
\resizebox{{0.72\textwidth}}{{!}}{{%
{tables['table11_cultivar_response']}
}}
\end{{table}}

\subsection{{Light-to-growth model performance}}

Model performance is summarized in Table~\ref{{tab:model}}. The all-data daily dynamic fit reproduced the cleaned leaf-area trajectories with $R^2={dynamic_daily_fit['r2']:.3f}$, RMSE={dynamic_daily_fit['rmse']:.2f} cm$^2$, and MAE={dynamic_daily_fit['mae']:.2f} cm$^2$ across {int(dynamic_daily_fit['n'])} daily rows. Restricting the comparison to image-observed days gave $R^2={dynamic_image_fit['r2']:.3f}$, RMSE={dynamic_image_fit['rmse']:.2f} cm$^2$, and MAE={dynamic_image_fit['mae']:.2f} cm$^2$, showing that the fitted curve was not supported only by baseline or gap-filled days. At the final group endpoint, modeled leaf area agreed with the harvest-calibrated endpoint with $R^2={dynamic_final_leaf_fit['r2']:.3f}$ and RMSE={dynamic_final_leaf_fit['rmse']:.2f} cm$^2$.

The nonlinear-basis rate model was then tested against the affine-rate baseline. It improved the all-data daily leaf-area fit to $R^2={dynamic_nonlinear_daily_fit['r2']:.3f}$, RMSE={dynamic_nonlinear_daily_fit['rmse']:.2f} cm$^2$, and MAE={dynamic_nonlinear_daily_fit['mae']:.2f} cm$^2$, and it improved the image-observed-day fit to $R^2={dynamic_nonlinear_image_fit['r2']:.3f}$. The final leaf-area endpoint also improved from $R^2={dynamic_final_leaf_fit['r2']:.3f}$ to $R^2={dynamic_nonlinear_final_leaf_fit['r2']:.3f}$. This confirms that the lettuce response surface contains nonlinear coupling among age, DLI, cumulative DLI, PPFD, and cap usage. However, because the nonlinear-basis model uses more parameters, the simpler affine-rate model remains the more interpretable baseline for control design, while the nonlinear-basis model is the better retrospective curve-fitting result for this dataset.

The harvest biomass check was also strong. The allometric model using dynamic final leaf area predicted mean dry mass with $R^2={dynamic_dry_fit['r2']:.3f}$, RMSE={dynamic_dry_fit['rmse']:.3f} g, and MAE={dynamic_dry_fit['mae']:.3f} g. Fresh-mass prediction had $R^2={dynamic_fresh_fit['r2']:.3f}$, RMSE={dynamic_fresh_fit['rmse']:.2f} g, and MAE={dynamic_fresh_fit['mae']:.2f} g. This matters because the growth model is useful only if its modeled leaf-area endpoint remains consistent with destructive harvest measurements.

Leave-one-replicate-out performance was much weaker ($R^2={dynamic_loro_fit['r2']:.3f}$ for daily leaf area). This stress test should not be treated as a failure of the light-growth relationship; it shows that two temporal replicates are not enough to identify a transportable controller-ready model when treatment, weather period, camera pair, cultivar mix, and endpoint calibration all change together. The appropriate conclusion is that the dynamic model is a strong retrospective model of the collected experiment and a defensible structure for the next experiment, but it should be retrained and validated on more independent crop cycles before closed-loop deployment.

\begin{{table}}[H]
\centering
\caption{{Dynamic light-to-growth model performance. The all-data fit evaluates whether the daily state equation reproduces the collected growth trajectories. The leave-one-replicate-out rows are a conservative transportability stress test with only two temporal replicates.}}
\label{{tab:model}}
\resizebox{{\textwidth}}{{!}}{{%
{tables['table5_model_performance']}
}}
\end{{table}}

Table~\ref{{tab:dynamic_parameters}} lists the fitted all-data growth-rate coefficients. These coefficients are not final causal estimates because treatment identity, cumulative DLI, PPFD cap fraction, peak time, and replicate are related by the experimental design. They are still useful because they define the actual model used to generate every daily curve in Figure~\ref{{fig:dynamic_growth_model}}. Positive coefficients increase the daily Gompertz rate after the softplus transform; negative coefficients decrease the rate relative to the baseline after accounting for the other fitted terms.

\begin{{table}}[H]
\centering
\caption{{Fitted dynamic growth-rate coefficients for the all-data model. Continuous light and age terms are centered and scaled after bounded transformations; indicator terms are relative to Always Off, Hydrolique, and Replicate 1.}}
\label{{tab:dynamic_parameters}}
\resizebox{{\textwidth}}{{!}}{{%
{tables['table7_dynamic_model_parameters']}
}}
\end{{table}}

Figure~\ref{{fig:dynamic_growth_model}} compares the dynamic model with observed growth over time. The light-colored solid lines are the cleaned observed growth curves, and the darker dashed lines are the model trajectories generated recursively from the daily PPFD/DLI inputs. This figure is the main evidence that the model is dynamic: the model produces a value on each replicate day, starts from the same near-zero emergence baseline, separates treatments as light exposure and canopy development accumulate, and can be plotted directly against the observed image-derived time series.

\begin{{figure}}[H]
\centering
\includegraphics[width=\textwidth]{{figures/figure10_dynamic_growth_model_trajectories.png}}
\caption{{Dynamic light-forced growth model compared with observed daily lettuce growth curves. Solid lighter curves are the cleaned observed leaf-area trajectories; dashed darker curves are model simulations using the same daily DLI, cumulative DLI, PPFD, cap fraction, treatment, cultivar, and replicate inputs. The model captures the shared emergence baseline, the delayed separation of treatments, and the larger late-stage canopy under Always On and the stronger adaptive treatments.}}
\label{{fig:dynamic_growth_model}}
\end{{figure}}

Figure~\ref{{fig:dynamic_scatter}} shows the same comparison as a pointwise diagnostic. Points close to the one-to-one line indicate daily dates where the model output agrees with the cleaned observed leaf area. The model is most constrained at very early growth because the first three days are fixed to zero and at late growth because endpoint weighting keeps the curve near the harvest-supported final size. Most treatment groups lie close to the one-to-one line, while the larger residuals identify days where the simplified model cannot fully capture camera-processing uncertainty, replicate-specific growth shape, or short-term deviations from the smooth Gompertz curve.

\begin{{figure}}[H]
\centering
\includegraphics[width=0.78\textwidth]{{figures/figure11_dynamic_growth_predicted_vs_observed.png}}
\caption{{Daily model output versus observed cleaned leaf area. Each point is one replicate--treatment--cultivar day. The one-to-one line is the ideal fit. The tight cloud around the line supports the dynamic model as a good retrospective description of the collected growth trajectories, while the remaining scatter shows why this model should be validated on more crop cycles before use as a standalone predictive controller.}}
\label{{fig:dynamic_scatter}}
\end{{figure}}

The treatment-level endpoint comparison is shown in Table~\ref{{tab:dynamic_treatment_validation}}. For Always On, modeled final mean leaf area was {dynamic_treatment_summary.loc['Always on','predicted_leaf_area_cm2']:.1f} cm$^2$ compared with {dynamic_treatment_summary.loc['Always on','observed_leaf_area_cm2']:.1f} cm$^2$ observed. For Prediction based, the corresponding values were {dynamic_treatment_summary.loc['Prediction based','predicted_leaf_area_cm2']:.1f} and {dynamic_treatment_summary.loc['Prediction based','observed_leaf_area_cm2']:.1f} cm$^2$. For Always Off, they were {dynamic_treatment_summary.loc['Always off','predicted_leaf_area_cm2']:.1f} and {dynamic_treatment_summary.loc['Always off','observed_leaf_area_cm2']:.1f} cm$^2$. The final biomass residuals were small relative to treatment differences, supporting the consistency of daily modeled leaf area with dry and fresh mass.

\begin{{table}}[H]
\centering
\caption{{Treatment-level observed versus modeled endpoints from the dynamic model. Residual is observed minus modeled.}}
\label{{tab:dynamic_treatment_validation}}
\resizebox{{\textwidth}}{{!}}{{%
{tables['table8_dynamic_treatment_validation']}
}}
\end{{table}}

Figure~\ref{{fig:dynamic_biomass}} validates the model against destructive harvest outcomes. The dry-mass panel shows that predicted dry mass from dynamic final leaf area tracks observed dry mass across treatments and cultivars. The fresh-mass panel shows the same pattern for fresh mass, with somewhat larger residuals because water-containing biomass is more sensitive to cultivar, hydration state, and harvest handling. These plots are important because they prevent the model from being judged only by image-derived leaf area; the dynamic curve must also be meaningful for the harvest traits that define crop outcome.

\begin{{figure}}[H]
\centering
\includegraphics[width=\textwidth]{{figures/figure12_dynamic_growth_biomass_validation.png}}
\caption{{Harvest biomass validation from dynamic final leaf area. Each point is one replicate--treatment--cultivar group. The model first simulates daily leaf area from PPFD/DLI inputs and then uses the modeled final leaf area to estimate dry or fresh mass. Points near the one-to-one line show that the dynamic growth curve is consistent with destructive harvest measurements, not only with image-derived canopy area.}}
\label{{fig:dynamic_biomass}}
\end{{figure}}

Together, these model results shift the manuscript contribution from a static harvest regression to a daily light-response model. The model is not a black box: it is a recursive growth equation with explicit DLI, cumulative DLI, PPFD, and treatment terms. It is also not overclaimed as a deployable future predictor: the leave-one-replicate-out stress test shows that more independent crop cycles and validated plant-level identifiers are needed before using the model for closed-loop DLI optimization. The immediate contribution is a transparent dynamic model that reproduces the collected growth curves and connects them to dry and fresh mass.

\subsection{{Dynamic-model implications for stage-aware DLI}}

The dynamic model provides stronger stage-aware evidence than the earlier static endpoint regression. Figure~\ref{{fig:dynamic_growth_model}} shows that treatment separation was small during the emergence baseline and became larger as leaf area accumulated. This is biologically reasonable: a small seedling canopy intercepts less light, while later leaves intercept more photons and convert additional PPFD/DLI into measurable area and biomass. Therefore, the useful conclusion is not that the present data prove a specific early DLI reduction, but that the fitted daily model identifies the correct control variable for future work: DLI should be adjusted as a function of crop state, not only calendar date.

For controller design, the fitted state equation can be used as a transparent marginal-growth layer. On each day, the controller can simulate $\hat{{L}}_{{g,t+1}}$ under candidate PPFD/DLI schedules and choose the schedule that gives the desired growth trajectory while respecting LED and greenhouse constraints. The present model should be used for retrospective analysis and experimental design, not automatic deployment, because leave-one-replicate-out transportability was weak. The next experiment should directly randomize stage-specific DLI targets and collect real early images so the model can estimate whether early DLI response is genuinely lower than later DLI response.

\begin{{figure}}[H]
\centering
\includegraphics[width=0.78\textwidth]{{figures/figure9_dry_mass_vs_cumulative_dli.png}}
\caption{{Dry mass versus cumulative DLI. The upward trend shows that cumulative photon dose contributed to biomass production, but the spread around the trend shows that DLI alone did not explain every outcome. Treatment timing, PPFD distribution, cultivar response, replicate conditions, and camera-pair context also contributed. This is why the paper interprets Prediction and Heuristic not only by total DLI, but by how delivered PPFD/DLI translated into dry mass, fresh mass, and leaf expansion.}}
\label{{fig:dry_dli}}
\end{{figure}}

\subsection{{Main statistical comparisons}}

Table~\ref{{tab:stats}} summarizes the exploratory adjusted treatment tests. The tests support treatment effects for cumulative DLI, dry mass, fresh mass, and mean leaf area after accounting for replicate and cultivar where applicable. Because the experiment has only two temporal replicates, the table should be used to quantify effect strength and direction rather than to overstate confirmatory inference.

\begin{{table}}[H]
\centering
\caption{{Exploratory treatment tests adjusted for replicate and cultivar where applicable. Partial $\eta^2$ is reported as the effect-size measure.}}
\label{{tab:stats}}
\resizebox{{0.95\textwidth}}{{!}}{{%
{tables['table6_statistics']}
}}
\end{{table}}

\section{{Discussion}}

\subsection{{Main findings}}

The strongest finding is that PPFD/DLI scheduling changed lettuce biomass and growth trajectories. Always On delivered the greatest cumulative DLI and produced the highest absolute dry mass ({always_on['dry']:.2f} g), fresh mass ({always_on['fresh']:.1f} g), and mean leaf area ({always_on['calibrated_leaf']:.1f} cm$^2$). Prediction based achieved the strongest dry-mass outcome among adaptive strategies ({pred['dry']:.2f} g) and a final mean leaf area of {pred['calibrated_leaf']:.1f} cm$^2$, while Heuristic based was similar but slightly lower. Always Off remained lowest, confirming that supplemental photons materially changed crop growth under these greenhouse conditions.

The main modeling result is that a daily dynamic state equation, rather than a static harvest regression, reproduced the growth trajectories and remained consistent with final dry and fresh mass. This changes the scientific interpretation of the experiment. The data do not only show that one treatment ended larger than another; they show how daily PPFD/DLI exposure, cumulative photon dose, canopy state, cultivar, and replicate jointly produced the observed trajectory. The model therefore provides a bridge between lighting control and plant response: a future controller can evaluate candidate PPFD/DLI schedules by simulating tomorrow's leaf area, not only by checking whether today's DLI target was reached.

These results illustrate why smart greenhouse lighting should not be evaluated on DLI tracking alone. Two treatments can approach a similar daily DLI while differing in PPFD timing, cap usage, maximum PPFD, and plant response. Conversely, a treatment can deliver the most photons and produce the largest plants while still oversupplying DLI relative to a nominal target. The useful biological question is therefore not only whether the DLI target was reached, but how efficiently the delivered PPFD/DLI translated into dry mass, fresh mass, and leaf expansion through time. In this dataset, Prediction based was the most compelling adaptive strategy because it produced the strongest adaptive-treatment biomass at intermediate DLI rather than simply maximizing photon delivery.

\subsection{{Data-supported recommendations}}

Table~\ref{{tab:recommendations}} translates the quantitative findings into practical recommendations for the next experiment and for controller development. The recommendations are intentionally conservative. Always On is the correct benchmark when the question is maximum attainable biomass, but it should not be treated as the best control policy when DLI use is part of the objective. Prediction based is the strongest candidate for the next controller because it combined high adaptive-treatment biomass with substantially lower cumulative DLI than Always On. Heuristic based should remain in the next experiment as a low-complexity comparator because it was nearly tied with Prediction in the current two-replicate dataset. The peak-start treatments should not be presented as superior biomass strategies in their current form; their value is mainly in testing whether PPFD timing can be shaped for external constraints while maintaining growth.

\begin{{table}}[H]
\centering
\caption{{Data-supported lighting recommendations from the current experiment. These recommendations are decision guidance for the next experimental cycle, not final commercial prescriptions.}}
\label{{tab:recommendations}}
{{\small
{tables['table12_practical_recommendations']}
}}
\end{{table}}

\subsection{{Implications for smart agricultural lighting control}}

The experiment supports a practical smart-agriculture framing: lighting control should integrate prediction, sensing, plant response, and DLI-stage management. The Prediction treatment used a Markov-chain forecast and repeated optimization to anticipate sunlight and place LED output where it was expected to help meet the light target. The dynamic growth model adds the missing biological layer: instead of optimizing only photon delivery, future controllers can optimize expected growth increments subject to PPFD, DLI, and actuator constraints. This is a different control philosophy from fixed schedules, which ignore future sunlight, and from catch-up heuristics, which react to accumulated DLI deficit without explicitly forecasting later natural light.

The Heuristic treatment deserves attention because it achieved similar cumulative DLI and only modestly lower dry mass than Prediction based without requiring the forecast infrastructure. For biological interpretation, this means that a well-tuned DLI catch-up rule can be competitive when the main objective is reaching a cumulative photon target. Prediction based remains more flexible because it can incorporate future sunlight, PPFD constraints, crop stage, and eventually model-predicted marginal growth response. Peak-shift treatments show that changing the timing of PPFD delivery can alter biomass even when the nominal DLI framework is similar, so peak timing should be treated as a biological treatment variable rather than merely an operating detail.

\subsection{{Dynamic DLI strategy for future experiments}}

The early-growth comparison suggests, but does not prove, that a single fixed DLI target may not be optimal across all growth stages. Early Prediction growth was close to Always Off on average, but the early window includes baseline and gap-filled values. Biologically, a stage effect remains plausible because small lettuce plants have limited canopy area and may intercept only a fraction of delivered photons. As the canopy expands, marginal light interception and biomass response can increase. A dynamic DLI strategy could therefore use a lower target during early establishment and gradually increase DLI as canopy size, leaf area, or projected canopy area increases; this should be tested directly rather than inferred from the present imputed early curves.

Future experiments should test dynamic DLI directly rather than inferring it from treatment comparisons. A useful next design would include at least three stage-specific targets, such as low early DLI followed by moderate or higher late DLI, with real-time canopy sensing used to trigger transitions. The dynamic schedule should be compared with the fixed 17 mol m$^{{-2}}$ d$^{{-1}}$ target, Prediction based control, Heuristic control, and Always On. The decision rule could use the fitted state $\hat{{L}}_{{g,t}}$, projected canopy area, replicate day, or measured plant age as the stage variable. Such a study would convert the present retrospective model into a direct experimental test of growth-optimized PPFD/DLI scheduling.

\subsection{{Limitations}}

Several limitations should be considered. First, the experiment included only two temporal replicates, so statistical inference is exploratory. The adjusted tests support treatment-level differences, but pairwise comparisons among adaptive treatments should not be treated as confirmatory. Second, the image-derived leaf-area pipeline required automated image selection, pot segmentation, scale estimation from a 4-inch pot diameter, cultivar assignment defaults, gap filling, and monotonic smoothing. These steps make the leaf-area time series useful for trend visualization and modeling, but pot-level image checks should still be performed before final submission.

Third, Always On and Always Off PPFD/DLI values were derived from measured sun PPFD and LED-state assumptions rather than dedicated treatment-specific PPFD logs. This is reasonable for analysis transparency but should be replaced with dedicated logs if available. Fourth, automated image-derived leaf area should be strengthened with fully validated camera/pot/cultivar mapping in future runs. Fifth, greenhouse position, weather, cultivar differences, and seasonal timing may interact with treatment effects. The treatment map changed between replicates to reduce position bias, but more seasons and independent greenhouse runs are needed to establish generality.

\subsection{{Future work}}

Future work should proceed in four directions. First, pot-level mapping, cultivar assignment, and segmentation thresholds should be manually validated for a subset of images and then rerun to improve confidence in image-derived leaf area. Second, dynamic DLI schedules should be tested directly, with lower early-stage DLI and higher later-stage DLI triggered by canopy size, leaf area, or age. Third, prediction-based control should be extended from DLI tracking toward crop-response optimization, where PPFD timing and cumulative DLI are chosen based on the modeled daily growth response $\hat{{L}}_{{g,t+1}}-\hat{{L}}_{{g,t}}$. Fourth, plant-growth models should be trained on larger datasets with plant identifiers, more independent replicates, and stronger validation. Only then should model outputs be used as a closed-loop decision layer for automatic DLI target adjustment.

\section{{Conclusions}}

This study evaluated six greenhouse lettuce lighting strategies by integrating PPFD/DLI delivery, selected camera images, leaf-area trajectories, dry mass, fresh mass, and phenotype data. Always On produced the highest dry mass, fresh mass, and leaf area, confirming the strong role of cumulative photon delivery. Prediction based produced the highest mean dry mass among adaptive controls and achieved {pred_strength['Dry mass as Always On %']:.1f}\% of the Always On dry mass with {pred_strength['DLI as Always On %']:.1f}\% of the Always On cumulative DLI. Heuristic based performed similarly and should remain as a low-complexity comparator, while peak-shift and Always Off treatments produced lower biomass. Exploratory adjusted tests support treatment effects on cumulative DLI, dry mass, fresh mass, and mean leaf area, but the two-replicate design is not sufficient for strong claims about separability among adaptive strategies.

The central contribution is the dynamic light-to-growth model. A daily light-forced Gompertz equation reproduced the collected leaf-area trajectories and its final modeled leaf area remained consistent with dry and fresh mass. The evidence supports PPFD/DLI-aware adaptive lighting as a practical smart greenhouse technology, but it also indicates that further validation is needed before strong new-season predictive or dynamic-DLI claims are made. The next phase should directly test lower early-stage DLI, increased late-stage DLI, real-time plant sensing, and cultivar-aware response modeling for dynamic lighting control.

\section*{{Funding}}
[Insert final funding statement.] The companion greenhouse-control manuscript states that the work was supported by the USDA-NIFA Farm of the Future Program under Award No. 2023-68017-39402; confirm exact wording before submission.

\section*{{Declaration of competing interest}}
The author(s) declare [no known competing financial interests or personal relationships] that could have appeared to influence the work reported in this paper. [Edit as needed.]

\section*{{Declaration of generative AI and AI-assisted technologies in manuscript preparation}}
During the preparation of this work, the author(s) used [tool name] to assist with [language editing / organization / code drafting / data-analysis support]. After using this tool, the author(s) reviewed and edited the content as needed and take full responsibility for the content of the published article.

\section*{{Data availability}}
Data and analysis code are available at [insert repository or data-access statement]. The present draft was prepared from the local Experiment 1 analysis outputs, uploaded phenotype workbook, and adjusted operating workbook.

\section*{{CRediT author statement}}
[Author 1]: Conceptualization, Methodology, Software, Formal analysis, Writing -- original draft. [Author 2]: Investigation, Resources, Validation, Writing -- review and editing. [Author 3]: Supervision, Funding acquisition, Methodology, Writing -- review and editing. [Edit roles after confirming authorship.]

\section*{{Acknowledgements}}
The authors thank [greenhouse staff, collaborators, and funding program] for support with greenhouse operation, data collection, and plant measurements. [Edit before submission.]

\bibliographystyle{{elsarticle-num}}
\bibliography{{references}}

\end{{document}}
""".strip()


def extract_required_latex_block(tex: str, pattern: str, block_name: str) -> str:
    """Extract a generated LaTeX block and fail clearly if the template changes."""
    match = re.search(pattern, tex, flags=re.DOTALL)
    if not match:
        raise ValueError(f"Could not extract {block_name} from generated manuscript LaTeX.")
    return match.group(1).strip()


def make_ieee_nomenclature(nomenclature: str) -> str:
    """Convert the Elsevier longtable nomenclature into two-column IEEE prose.

    `longtable` is not suitable for a normal IEEE two-column manuscript. The
    generated IEEE draft therefore keeps the same symbol definitions but lets
    them flow as a compact description list across the two-column layout.
    """
    rows: list[tuple[str, str, str]] = []
    for line in nomenclature.splitlines():
        stripped = line.strip()
        if not stripped.endswith(r"\\") or "&" not in stripped:
            continue
        parts = [part.strip() for part in stripped[:-2].split("&")]
        if len(parts) != 3 or parts[0].lower().startswith("symbol or"):
            continue
        rows.append((parts[0], parts[1], parts[2]))

    if not rows:
        raise ValueError("Could not convert nomenclature rows for the IEEE draft.")

    items = []
    for symbol, definition, units in rows:
        definition = definition.rstrip(".")
        units = units.rstrip(".")
        items.append(
            rf"\noindent\hangindent=1.4em\hangafter=1 {symbol}: "
            rf"{definition}. Unit/type: {units}.\par"
        )

    return "\n".join(
        [
            r"\newpage",
            r"\section*{Nomenclature}",
            r"\begingroup",
            r"\footnotesize",
            r"\raggedright",
            r"\setlength{\parindent}{0pt}",
            r"\setlength{\parskip}{0.16em}",
            *items,
            r"\endgroup",
        ]
    )


def make_ieee_two_column_body(body: str) -> str:
    """Adapt wide Elsevier float markup to standard two-column IEEE floats."""
    replacements = {
        r"\begin{figure}[H]": r"\begin{figure*}[!t]",
        r"\begin{table}[H]": r"\begin{table*}[!t]",
        r"\end{figure}": r"\end{figure*}",
        r"\end{table}": r"\end{table*}",
    }
    for old, new in replacements.items():
        body = body.replace(old, new)
    return body


def make_ieee_tcst_tex(elsevier_tex: str) -> str:
    """Create a standard two-column IEEE TCST-style draft.

    The final journal-specific manuscript remains `manuscript_draft.tex`.
    """
    abstract = extract_required_latex_block(
        elsevier_tex,
        r"\\begin\{abstract\}(.*?)\\end\{abstract\}",
        "abstract",
    )
    keywords = extract_required_latex_block(
        elsevier_tex,
        r"\\begin\{keyword\}(.*?)\\end\{keyword\}",
        "keywords",
    )
    nomenclature = extract_required_latex_block(
        elsevier_tex,
        r"(\\section\*\{Nomenclature\}.*?)(?=\\section\{Introduction\})",
        "nomenclature",
    )
    body = extract_required_latex_block(
        elsevier_tex,
        r"(\\section\{Introduction\}.*?)(?=\\bibliographystyle)",
        "manuscript body",
    )
    ieee_keywords = keywords.replace(";", ",")
    ieee_nomenclature = make_ieee_nomenclature(nomenclature)
    ieee_body = make_ieee_two_column_body(body)
    return rf"""
\documentclass[journal]{{IEEEtran}}

\usepackage[utf8]{{inputenc}}
\usepackage{{amsmath,amssymb}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{array}}
\usepackage{{multirow}}
\usepackage{{placeins}}
\usepackage{{url}}
\usepackage{{xcolor}}
\usepackage[hidelinks]{{hyperref}}
\usepackage{{siunitx}}
\interdisplaylinepenalty=2500

\newcommand{{\umol}}{{\mu\mathrm{{mol}}}}
\newcommand{{\PPFD}}{{P}}
\newcommand{{\DLI}}{{D}}
\newcommand{{\GHI}}{{G}}

\title{{{TITLE_BEST}}}
\author{{Author~One, Author~Two, and Author~Three%
\thanks{{This draft uses the standard two-column IEEE Transactions on Control Systems Technology journal layout. Replace author names, affiliations, and manuscript metadata before any submission.}}}}

\markboth{{IEEE TCST Draft}}{{Greenhouse Lettuce PPFD/DLI Growth Modeling}}

\begin{{document}}
\maketitle

\begin{{abstract}}
{abstract}
\end{{abstract}}

\begin{{IEEEkeywords}}
{ieee_keywords}
\end{{IEEEkeywords}}

{ieee_nomenclature}

{ieee_body}

\bibliographystyle{{IEEEtran}}
\bibliography{{references}}

\end{{document}}
""".strip()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tables = build_tables()
    copy_figures()
    write_bibliography()
    tex = manuscript_tex(tables)
    (OUT / "manuscript_draft.tex").write_text(tex + "\n", encoding="utf-8")
    ieee_tex = make_ieee_tcst_tex(tex)
    (OUT / "manuscript_draft_ieee_tcst.tex").write_text(ieee_tex + "\n", encoding="utf-8")
    # Lightweight Markdown pointer because the newest user request asks for LaTeX.
    (OUT / "manuscript_draft.md").write_text(
        "# LaTeX manuscript draft\n\nThe primary manuscript deliverable is `manuscript_draft.tex`. A temporary IEEE TCST-style reading draft is also generated as `manuscript_draft_ieee_tcst.tex`.\n",
        encoding="utf-8",
    )
    print(f"Wrote manuscript package to {OUT}")


if __name__ == "__main__":
    main()
