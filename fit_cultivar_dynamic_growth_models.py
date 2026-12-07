#!/usr/bin/env python3
"""Fit cultivar-specific daily lettuce growth models.

This script is intentionally narrow: it fits two dynamic models, one for
Hydrolique and one for Rabello, using the final Hydrolique/Rabello daily growth
table already produced by the image-processing pipeline. The fitted output is
used by the manuscript section that compares daily modeled growth with the
refined image/harvest trajectory.

The model is a control-readable nonlinear state equation. For cultivar c,
treatment/replicate group g, and replicate day k,

    L_{c,g,k+1} = L_{c,g,k} + softplus(beta_c^T phi_{g,k})
                  * max(0, 1 - L_{c,g,k} / K_{c,g})

where L is leaf area in cm^2 plant^-1, K is the harvest-refined terminal leaf
area for that cultivar/treatment/replicate group, and phi contains plant age,
daily DLI, and a replicate indicator. Cumulative DLI and photoperiod-mean PPFD
are retained in the prediction table as state/input diagnostics, but the final
fitted equation avoids using them as independent coefficients because the fixed
16-h photoperiod makes photoperiod-mean PPFD nearly redundant with daily DLI,
and cumulative DLI is strongly collinear with plant age in this short crop
cycle. The terminal capacity K is treated as a destructive-harvest anchor, not a
blind prediction target.

Outputs are written under:

    analysis_outputs/experiment1_growth_ppfd_cost/
        manuscript_smart_agricultural_technology/cultivar_dynamic_models/

and the manuscript figure is copied to the manuscript figures folder.
"""

from __future__ import annotations

import argparse
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from scipy.optimize import least_squares
except ImportError as exc:  # pragma: no cover - dependency check
    raise SystemExit(
        "scipy is required for nonlinear least-squares fitting. "
        "Install it with `python3 -m pip install scipy`."
    ) from exc


ROOT = Path(__file__).resolve().parent
DEFAULT_GROWTH_CSV = ROOT / "cultivar_pot_growth_analysis" / "hydrolique_rabello_experiment_daily_summary.csv"
DEFAULT_OUT_DIR = (
    ROOT
    / "analysis_outputs"
    / "experiment1_growth_ppfd_cost"
    / "manuscript_smart_agricultural_technology"
    / "cultivar_dynamic_models"
)
DEFAULT_FIGURE_DIR = (
    ROOT
    / "analysis_outputs"
    / "experiment1_growth_ppfd_cost"
    / "manuscript_smart_agricultural_technology"
    / "figures"
)


TREATMENT_ORDER = [
    "Always On",
    "Peak 4:30",
    "Prediction",
    "Peak 11",
    "Heuristic",
    "Always Off",
]

# Canonical physical-light values used in the manuscript tables. The daily DLI
# term is the mean per replicate day, because the two replicate calendars had
# 28 and 27 days. Mean PPFD is the 16-h photoperiod-equivalent total canopy PPFD.
# Mean replicate cumulative DLI and 16-h-equivalent PPFD integrated from the
# same 288-bin sunlight-plus-LED vectors used by the current growth model.
CANONICAL_LIGHT = {
    "Always On": {"cumulative_dli": 918.279, "mean_ppfd": 579.721},
    "Peak 4:30": {"cumulative_dli": 625.774, "mean_ppfd": 395.060},
    "Prediction": {"cumulative_dli": 671.566, "mean_ppfd": 423.968},
    "Peak 11": {"cumulative_dli": 646.630, "mean_ppfd": 408.226},
    "Heuristic": {"cumulative_dli": 682.367, "mean_ppfd": 430.787},
    "Always Off": {"cumulative_dli": 504.395, "mean_ppfd": 318.431},
}
MEAN_REPLICATE_DAYS = 27.5


@dataclass
class FeatureScaler:
    """Column-wise mean and scale used to standardize model features."""

    names: list[str]
    center: np.ndarray
    scale: np.ndarray

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        values = frame[self.names].to_numpy(dtype=float)
        return (values - self.center) / self.scale


def softplus(x: np.ndarray) -> np.ndarray:
    """Stable softplus transform."""

    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)


def standard_metrics(y: np.ndarray, yhat: np.ndarray) -> dict[str, float]:
    """Return R2, RMSE, and MAE."""

    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    residual = y - yhat
    denom = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float("nan") if denom <= 0 else 1.0 - float(np.sum(residual**2)) / denom
    return {
        "r2": r2,
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "mae": float(np.mean(np.abs(residual))),
    }


def add_light_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Attach canonical daily DLI, cumulative DLI, and mean PPFD to each row."""

    out = df.copy()
    out["experiment"] = out["experiment"].replace({"Prediction based": "Prediction", "Heuristic based": "Heuristic"})
    out["daily_dli"] = out["experiment"].map(
        {name: vals["cumulative_dli"] / MEAN_REPLICATE_DAYS for name, vals in CANONICAL_LIGHT.items()}
    )
    out["mean_ppfd"] = out["experiment"].map({name: vals["mean_ppfd"] for name, vals in CANONICAL_LIGHT.items()})
    out["cumulative_dli"] = out["daily_dli"] * out["replicate_day"]
    missing = out[out[["daily_dli", "mean_ppfd"]].isna().any(axis=1)]["experiment"].unique()
    if len(missing):
        raise ValueError(f"Missing canonical light values for treatments: {missing}")
    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create bounded/log-transformed features for the daily growth equation."""

    out = df.copy()
    out["log_age"] = np.log1p(out["replicate_day"].astype(float))
    out["daily_dli_sat"] = out["daily_dli"] / (out["daily_dli"] + 17.0)
    out["replicate2"] = (out["replicate"].astype(int) == 2).astype(float)
    return out


def make_scaler(df: pd.DataFrame, names: list[str]) -> FeatureScaler:
    """Fit a simple z-score scaler, guarding against zero variance."""

    values = df[names].to_numpy(dtype=float)
    center = values.mean(axis=0)
    scale = values.std(axis=0)
    scale[scale < 1e-9] = 1.0
    return FeatureScaler(names=names, center=center, scale=scale)


def simulate_group(
    group: pd.DataFrame,
    params: np.ndarray,
    scaler: FeatureScaler,
    capacity_cm2: float,
) -> np.ndarray:
    """Simulate one treatment/replicate/cultivar trajectory."""

    group = group.sort_values("replicate_day")
    z_features = scaler.transform(group)
    leaf_area = 0.0
    predictions: list[float] = []
    for row_idx, (_, row) in enumerate(group.iterrows()):
        day = int(row["replicate_day"])
        if day <= 3:
            leaf_area = 0.0
        predictions.append(float(leaf_area))

        linear = params[0] + float(np.dot(params[1:], z_features[row_idx]))
        gain = float(softplus(np.array([linear]))[0])
        headroom = max(0.0, 1.0 - leaf_area / max(capacity_cm2, 1e-6))
        leaf_area = min(capacity_cm2, leaf_area + gain * headroom)

    return np.asarray(predictions, dtype=float)


def fit_one_cultivar(df: pd.DataFrame, cultivar: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit and return predictions, parameters, and summary metrics for one cultivar."""

    cultivar_df = df[df["lettuce_cultivar"] == cultivar].copy()
    feature_names = ["log_age", "daily_dli_sat", "replicate2"]
    scaler = make_scaler(cultivar_df, feature_names)

    group_cols = ["replicate", "experiment", "lettuce_cultivar"]
    groups = [(key, frame.sort_values("replicate_day").copy()) for key, frame in cultivar_df.groupby(group_cols)]
    capacities = {
        key: float(frame.sort_values("replicate_day")["mean_leaf_area_cm2_modeled"].iloc[-1])
        for key, frame in groups
    }

    def residuals(params: np.ndarray) -> np.ndarray:
        pieces = []
        for key, frame in groups:
            pred = simulate_group(frame, params, scaler, capacities[key])
            target = frame["mean_leaf_area_cm2_modeled"].to_numpy(dtype=float)
            days = frame["replicate_day"].to_numpy(dtype=float)
            # Day 1-3 are fixed emergence anchors and should not dominate the fit.
            weights = np.where(days <= 3, 0.25, 1.0)
            weights = np.where(days == days.max(), 2.0, weights)
            pieces.append((pred - target) * weights)
        # Small ridge penalty keeps the light-response equation readable.
        penalty = 0.02 * params
        return np.concatenate(pieces + [penalty])

    initial = np.array([3.0, 0.8, 0.4, 0.0], dtype=float)
    result = least_squares(residuals, initial, loss="soft_l1", f_scale=8.0, max_nfev=5000)
    params = result.x

    prediction_frames = []
    for key, frame in groups:
        capacity = capacities[key]
        pred = simulate_group(frame, params, scaler, capacity)
        item = frame.copy()
        item["dynamic_model_leaf_area_cm2"] = pred
        item["dynamic_model_residual_cm2"] = item["mean_leaf_area_cm2_modeled"] - item["dynamic_model_leaf_area_cm2"]
        item["terminal_capacity_cm2"] = capacity
        prediction_frames.append(item)
    predictions = pd.concat(prediction_frames, ignore_index=True)

    all_metrics = standard_metrics(
        predictions["mean_leaf_area_cm2_modeled"].to_numpy(),
        predictions["dynamic_model_leaf_area_cm2"].to_numpy(),
    )
    post_emergence = predictions[predictions["replicate_day"] > 3]
    post_metrics = standard_metrics(
        post_emergence["mean_leaf_area_cm2_modeled"].to_numpy(),
        post_emergence["dynamic_model_leaf_area_cm2"].to_numpy(),
    )
    final = predictions.sort_values("replicate_day").groupby(group_cols).tail(1)
    final_metrics = standard_metrics(
        final["mean_leaf_area_cm2_modeled"].to_numpy(),
        final["dynamic_model_leaf_area_cm2"].to_numpy(),
    )

    metrics = pd.DataFrame(
        [
            {
                "lettuce_cultivar": cultivar,
                "target": "daily refined leaf area",
                "n": len(predictions),
                **all_metrics,
            },
            {
                "lettuce_cultivar": cultivar,
                "target": "post-emergence refined leaf area",
                "n": len(post_emergence),
                **post_metrics,
            },
            {
                "lettuce_cultivar": cultivar,
                "target": "terminal refined leaf area",
                "n": len(final),
                **final_metrics,
            },
        ]
    )

    parameter_rows = [
        {
            "lettuce_cultivar": cultivar,
            "parameter": "intercept",
            "value": params[0],
            "feature_center": np.nan,
            "feature_scale": np.nan,
            "interpretation": "Baseline daily leaf-area gain before the softplus transform.",
        }
    ]
    interpretations = {
        "log_age": "Effect of plant age on daily expansion rate.",
        "daily_dli_sat": "Effect of daily photon dose on daily expansion rate.",
        "replicate2": "Replicate 2 offset after accounting for light and age inputs.",
    }
    for idx, name in enumerate(feature_names, start=1):
        parameter_rows.append(
            {
                "lettuce_cultivar": cultivar,
                "parameter": name,
                "value": params[idx],
                "feature_center": scaler.center[idx - 1],
                "feature_scale": scaler.scale[idx - 1],
                "interpretation": interpretations[name],
            }
        )
    parameters = pd.DataFrame(parameter_rows)
    return predictions, parameters, metrics


def make_growth_figure(predictions: pd.DataFrame, path: Path) -> None:
    """Save a two-cultivar dynamic-model figure."""

    fig, axes = plt.subplots(
        nrows=2,
        ncols=6,
        figsize=(17.0, 6.8),
        sharex=True,
        sharey="row",
        constrained_layout=True,
    )
    colors = {1: "#1f77b4", 2: "#ff7f0e"}
    for row_idx, cultivar in enumerate(["Hydrolique", "Rabello"]):
        cultivar_df = predictions[predictions["lettuce_cultivar"] == cultivar]
        for col_idx, treatment in enumerate(TREATMENT_ORDER):
            ax = axes[row_idx, col_idx]
            panel = cultivar_df[cultivar_df["experiment"] == treatment]
            for rep, rep_df in panel.groupby("replicate"):
                rep_df = rep_df.sort_values("replicate_day")
                color = colors[int(rep)]
                ax.plot(
                    rep_df["replicate_day"],
                    rep_df["mean_leaf_area_cm2_modeled"],
                    color=color,
                    linewidth=1.6,
                    label=f"Rep. {rep} target" if col_idx == 0 else None,
                )
                ax.plot(
                    rep_df["replicate_day"],
                    rep_df["dynamic_model_leaf_area_cm2"],
                    color=color,
                    linewidth=1.4,
                    linestyle="--",
                    label=f"Rep. {rep} model" if col_idx == 0 else None,
                )
            ax.set_title(treatment, fontsize=9)
            ax.grid(True, color="#d9d9d9", linewidth=0.6, alpha=0.8)
            if col_idx == 0:
                ax.set_ylabel(f"{cultivar}\nLeaf area (cm$^2$)")
            if row_idx == 1:
                ax.set_xlabel("Replicate day")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=4, frameon=False, fontsize=9)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--growth-csv", type=Path, default=DEFAULT_GROWTH_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURE_DIR)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    logging.info("Reading %s", args.growth_csv)
    df = pd.read_csv(args.growth_csv)
    required = {
        "date",
        "replicate",
        "replicate_day",
        "experiment",
        "lettuce_cultivar",
        "mean_leaf_area_cm2_modeled",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required growth columns: {sorted(missing)}")

    df = add_light_inputs(df)
    df = build_features(df)
    df = df[df["lettuce_cultivar"].isin(["Hydrolique", "Rabello"])].copy()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")

    all_predictions = []
    all_parameters = []
    all_metrics = []
    for cultivar in ["Hydrolique", "Rabello"]:
        logging.info("Fitting %s dynamic model", cultivar)
        predictions, parameters, metrics = fit_one_cultivar(df, cultivar)
        all_predictions.append(predictions)
        all_parameters.append(parameters)
        all_metrics.append(metrics)

    prediction_df = pd.concat(all_predictions, ignore_index=True)
    parameter_df = pd.concat(all_parameters, ignore_index=True)
    metric_df = pd.concat(all_metrics, ignore_index=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = args.output_dir / "cultivar_dynamic_model_predictions.csv"
    parameter_path = args.output_dir / "cultivar_dynamic_model_parameters.csv"
    metric_path = args.output_dir / "cultivar_dynamic_model_metrics.csv"
    prediction_df.to_csv(prediction_path, index=False)
    parameter_df.to_csv(parameter_path, index=False)
    metric_df.to_csv(metric_path, index=False)

    figure_path = args.output_dir / "figure10_cultivar_specific_dynamic_growth_model.png"
    make_growth_figure(prediction_df, figure_path)
    manuscript_figure_path = args.figure_dir / "figure10_cultivar_specific_dynamic_growth_model.png"
    make_growth_figure(prediction_df, manuscript_figure_path)

    logging.info("Wrote %s", prediction_path)
    logging.info("Wrote %s", parameter_path)
    logging.info("Wrote %s", metric_path)
    logging.info("Wrote %s", manuscript_figure_path)
    logging.info("\n%s", metric_df.to_string(index=False))


if __name__ == "__main__":
    main()
