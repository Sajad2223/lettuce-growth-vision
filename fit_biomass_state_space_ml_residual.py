#!/usr/bin/env python3
"""Fit a secondary ML residual model around the two-state growth baseline.

The primary model remains the nonlinear leaf-area/light-history model fitted
by ``fit_biomass_state_space_growth_model.py``. This script adds only a
secondary residual correction:

    leaf_area_target = leaf_area_state_space_leaf_area + ML_residual

The residual model is deliberately evaluated separately from the mechanistic
state equation. It is useful when it removes systematic errors, but it should
not replace the state-space model in the manuscript.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MPL_CACHE = ROOT / "tmp" / "matplotlib"
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / "tmp"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ANALYSIS_DIR = ROOT / "analysis_outputs" / "experiment1_growth_ppfd_cost"
BIOMASS_DIR = ANALYSIS_DIR / "biomass_state_space_growth_model"
MANUSCRIPT_DIR = ANALYSIS_DIR / "manuscript_smart_agricultural_technology"
DEFAULT_OUT_DIR = BIOMASS_DIR / "ml_residual"
DEFAULT_FIGURE_DIR = MANUSCRIPT_DIR / "figures"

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
NUMERIC_FEATURES = [
    "replicate_day",
    "predicted_leaf_area_cm2",
    "predicted_leaf_gain_cm2_per_day",
    "intraday_effective_ppfd_response",
    "intraday_unweighted_ppfd_response",
    "intraday_morning_response",
    "intraday_afternoon_response",
    "intraday_evening_response",
    "cumulative_effective_ppfd_response",
    "light_acclimation_state_start",
    "light_acclimation_state",
    "light_acclimation_state_midpoint",
    "light_acclimation_multiplier",
    "diagnostic_lit_time_cv",
    "diagnostic_light_centroid_hours_after_0430",
    "diagnostic_saturating_response",
    "diagnostic_morning_response_fraction",
    "diagnostic_afternoon_response_fraction",
    "reconstructed_bins",
    "leaf_canopy_multiplier",
    "diagnostic_intercepted_light_fraction",
    "delta_leaf_area_cm2",
    "leaf_obs_weight",
]
CATEGORICAL_FEATURES = ["experiment", "lettuce_cultivar", "replicate"]


def setup_logging(verbose: bool = False) -> None:
    """Configure console logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")


def regression_metrics(observed: pd.Series, predicted: pd.Series) -> dict[str, float]:
    """Return n, R2, RMSE, MAE, and mean values."""
    data = pd.DataFrame({"observed": observed, "predicted": predicted}).replace([np.inf, -np.inf], np.nan).dropna()
    if data.empty:
        return {"n": 0, "r2": np.nan, "rmse": np.nan, "mae": np.nan, "observed_mean": np.nan, "predicted_mean": np.nan}
    y = data["observed"].to_numpy(float)
    yhat = data["predicted"].to_numpy(float)
    return {
        "n": int(len(data)),
        "r2": float(r2_score(y, yhat)) if len(np.unique(y)) > 1 else np.nan,
        "rmse": float(math.sqrt(mean_squared_error(y, yhat))),
        "mae": float(mean_absolute_error(y, yhat)),
        "observed_mean": float(np.mean(y)),
        "predicted_mean": float(np.mean(yhat)),
    }


def make_pipeline() -> Pipeline:
    """Create the gradient-boosted residual pipeline."""
    preprocessor = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    model = GradientBoostingRegressor(
        n_estimators=180,
        learning_rate=0.045,
        max_depth=2,
        min_samples_leaf=10,
        random_state=42,
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def clean_treatment(series: pd.Series) -> pd.Series:
    """Normalize treatment capitalization for stable labels."""
    return series.astype(str).replace({"Always On": "Always on", "Always Off": "Always off"})


def prepare_rows(prediction_csv: Path) -> pd.DataFrame:
    """Read leaf-area-state predictions and prepare residual-model rows."""
    if not prediction_csv.exists():
        raise FileNotFoundError(prediction_csv)
    df = pd.read_csv(prediction_csv)
    df = df[df["lettuce_cultivar"].isin(["Hydrolique", "Rabello"])].copy()
    df = df[df["replicate_day"] > 3].copy()
    df = df[df["observed_leaf_area_cm2"].notna()].copy()
    df["experiment"] = clean_treatment(df["experiment"])
    df["residual_target_cm2"] = df["observed_leaf_area_cm2"] - df["predicted_leaf_area_cm2"]
    for col in NUMERIC_FEATURES:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce")
        fill = df[col].median()
        df[col] = df[col].fillna(0.0 if pd.isna(fill) else fill)
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype(str)
    df["trajectory_group"] = (
        df["replicate"].astype(str) + "_" + df["experiment"].astype(str) + "_" + df["lettuce_cultivar"].astype(str)
    )
    return df.reset_index(drop=True)


def add_predictions(df: pd.DataFrame, residual_prediction: np.ndarray, column_name: str) -> pd.DataFrame:
    """Add residual and hybrid predictions with physical clipping."""
    out = df.copy()
    out[f"{column_name}_residual_cm2"] = residual_prediction
    out[column_name] = (out["predicted_leaf_area_cm2"] + residual_prediction).clip(lower=0.0, upper=450.0)
    return out


def grouped_cv_predictions(df: pd.DataFrame) -> tuple[pd.DataFrame, Pipeline]:
    """Fit trajectory-grouped CV residual predictions and a final full-data model."""
    pipe = make_pipeline()
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["residual_target_cm2"]
    groups = df["trajectory_group"]
    n_splits = min(6, groups.nunique())
    cv = GroupKFold(n_splits=n_splits)
    residual_cv = cross_val_predict(pipe, X, y, groups=groups, cv=cv)
    out = add_predictions(df, residual_cv, "ml_grouped_cv_leaf_area_cm2")
    final_model = make_pipeline()
    final_model.fit(X, y)
    residual_fit = final_model.predict(X)
    out = add_predictions(out, residual_fit, "ml_all_data_leaf_area_cm2")
    return out, final_model


def lete_predictions(train_source: pd.DataFrame, lete_source: pd.DataFrame) -> pd.DataFrame:
    """Leave one replicate-treatment-cultivar trajectory out.

    ``train_source`` contains the all-data state-space predictions used to
    learn residual patterns. ``lete_source`` contains state-space predictions
    for each held-out trajectory from a model that was trained without that
    trajectory.  For each held-out trajectory, the residual model is trained on
    the remaining trajectories and evaluated on the corresponding held-out
    state-space predictions.
    """
    parts: list[pd.DataFrame] = []
    for held_group in sorted(lete_source["trajectory_group"].astype(str).unique()):
        train = train_source[train_source["trajectory_group"].astype(str) != held_group].copy()
        test = lete_source[lete_source["trajectory_group"].astype(str) == held_group].copy()
        pipe = make_pipeline()
        pipe.fit(train[NUMERIC_FEATURES + CATEGORICAL_FEATURES], train["residual_target_cm2"])
        residual = pipe.predict(test[NUMERIC_FEATURES + CATEGORICAL_FEATURES])
        pred = add_predictions(test, residual, "ml_lete_leaf_area_cm2")
        pred["held_out_trajectory_group"] = held_group
        parts.append(pred)
    return pd.concat(parts, ignore_index=True)


def final_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Return terminal row for each replicate-treatment-cultivar trajectory."""
    return df.sort_values("replicate_day").groupby(GROUP_COLS, as_index=False).tail(1).reset_index(drop=True)


def build_metrics(grouped: pd.DataFrame, lete: pd.DataFrame) -> pd.DataFrame:
    """Create baseline and residual-model metric rows."""
    rows: list[dict[str, object]] = []
    comparisons = [
        (grouped, "all_data_state_space_baseline", "daily_biomass_linked_leaf_area", "predicted_leaf_area_cm2"),
        (grouped, "ml_residual_grouped_cv", "daily_biomass_linked_leaf_area", "ml_grouped_cv_leaf_area_cm2"),
        (lete, "lete_state_space_baseline", "daily_biomass_linked_leaf_area", "predicted_leaf_area_cm2"),
        (lete, "ml_residual_lete", "daily_biomass_linked_leaf_area", "ml_lete_leaf_area_cm2"),
        (final_rows(grouped), "all_data_state_space_baseline", "terminal_biomass_linked_leaf_area", "predicted_leaf_area_cm2"),
        (final_rows(grouped), "ml_residual_grouped_cv", "terminal_biomass_linked_leaf_area", "ml_grouped_cv_leaf_area_cm2"),
        (final_rows(lete), "lete_state_space_baseline", "terminal_biomass_linked_leaf_area", "predicted_leaf_area_cm2"),
        (final_rows(lete), "ml_residual_lete", "terminal_biomass_linked_leaf_area", "ml_lete_leaf_area_cm2"),
    ]
    for data, model, target, pred_col in comparisons:
        m = regression_metrics(data["observed_leaf_area_cm2"], data[pred_col])
        m.update({"model": model, "target": target})
        rows.append(m)
    return pd.DataFrame(rows)


def feature_importance(model: Pipeline) -> pd.DataFrame:
    """Return grouped feature importances from the fitted residual model."""
    preprocessor: ColumnTransformer = model.named_steps["preprocessor"]
    regressor: GradientBoostingRegressor = model.named_steps["model"]
    names = [name.replace("num__", "").replace("cat__", "") for name in preprocessor.get_feature_names_out()]
    raw = pd.DataFrame({"feature": names, "importance": regressor.feature_importances_})

    def group_feature(name: str) -> str:
        for cat in CATEGORICAL_FEATURES:
            if name.startswith(f"{cat}_"):
                return cat
        return name

    return (
        raw.assign(feature_group=raw["feature"].map(group_feature))
        .groupby("feature_group", as_index=False)["importance"]
        .sum()
        .sort_values("importance", ascending=False)
    )


def plot_residual_model(grouped: pd.DataFrame, metrics: pd.DataFrame, output_path: Path) -> None:
    """Plot target, baseline state-space prediction, and ML residual prediction."""
    summary = (
        grouped.groupby(["replicate", "replicate_day", "experiment"], as_index=False)
        .agg(
            target=("observed_leaf_area_cm2", "mean"),
            baseline=("predicted_leaf_area_cm2", "mean"),
            ml=("ml_grouped_cv_leaf_area_cm2", "mean"),
        )
        .sort_values(["replicate", "experiment", "replicate_day"])
    )
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), sharey=True, constrained_layout=True)
    for ax, replicate in zip(axes, [1, 2]):
        rep = summary[summary["replicate"].astype(int) == replicate]
        for treatment in TREATMENT_ORDER:
            color = TREATMENT_COLORS.get(treatment, "#777777")
            sub = rep[rep["experiment"] == treatment]
            if sub.empty:
                continue
            label = DISPLAY_LABELS.get(treatment, treatment)
            ax.plot(sub["replicate_day"], sub["target"], color=color, lw=2.0, label=label)
            ax.plot(sub["replicate_day"], sub["baseline"], color=color, lw=1.4, ls="--", alpha=0.85)
            ax.plot(sub["replicate_day"], sub["ml"], color=color, lw=1.6, ls=":", alpha=0.95)
        ax.set_title(f"Replicate {replicate}", weight="bold")
        ax.set_xlabel("Replicate day")
        ax.grid(True, color="#dddddd")
    axes[0].set_ylabel("Mean leaf area (cm$^2$)")
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    base = metrics[(metrics["model"] == "all_data_state_space_baseline") & (metrics["target"] == "daily_biomass_linked_leaf_area")].iloc[0]
    ml = metrics[(metrics["model"] == "ml_residual_grouped_cv") & (metrics["target"] == "daily_biomass_linked_leaf_area")].iloc[0]
    fig.suptitle(
        f"Secondary ML residual around two-state growth model "
        f"(RMSE {base['rmse']:.2f} to {ml['rmse']:.2f} cm$^2$)",
        weight="bold",
    )
    fig.text(0.5, 0.01, "Solid: target; dashed: two-state baseline; dotted: grouped-CV ML residual correction.", ha="center")
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_scatter(grouped: pd.DataFrame, output_path: Path) -> None:
    """Plot target-versus-predicted scatter for baseline and ML residual."""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.2), constrained_layout=True)
    panels = [
        ("predicted_leaf_area_cm2", "Two-state growth baseline"),
        ("ml_grouped_cv_leaf_area_cm2", "State-space + ML residual"),
    ]
    for ax, (pred_col, title) in zip(axes, panels):
        for cultivar, marker in [("Hydrolique", "o"), ("Rabello", "s")]:
            sub = grouped[grouped["lettuce_cultivar"] == cultivar]
            ax.scatter(sub["observed_leaf_area_cm2"], sub[pred_col], s=18, alpha=0.55, marker=marker, label=cultivar)
        max_value = float(np.nanmax([grouped["observed_leaf_area_cm2"].max(), grouped[pred_col].max()]))
        ax.plot([0, max_value], [0, max_value], color="black", lw=1.0, ls=":")
        ax.set_xlabel("Target leaf area (cm$^2$)")
        ax.set_ylabel("Predicted leaf area (cm$^2$)")
        ax.set_title(title, weight="bold")
        ax.grid(True, color="#dddddd")
    axes[1].legend(frameon=False, fontsize=8)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run(args: argparse.Namespace) -> None:
    """Run the residual-model analysis."""
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    grouped_source = prepare_rows(args.baseline_csv)
    lete_source = prepare_rows(args.lete_csv)
    grouped, final_model = grouped_cv_predictions(grouped_source)
    lete = lete_predictions(grouped_source, lete_source)
    metrics = build_metrics(grouped, lete)
    importance = feature_importance(final_model)

    grouped.to_csv(args.output_dir / "biomass_state_space_ml_residual_predictions.csv", index=False)
    lete.to_csv(args.output_dir / "biomass_state_space_ml_residual_lete_predictions.csv", index=False)
    metrics.to_csv(args.output_dir / "biomass_state_space_ml_residual_metrics.csv", index=False)
    importance.to_csv(args.output_dir / "biomass_state_space_ml_residual_feature_importance.csv", index=False)

    plot_path = args.output_dir / "biomass_state_space_ml_residual_model.png"
    scatter_path = args.output_dir / "biomass_state_space_ml_residual_scatter.png"
    plot_residual_model(grouped, metrics, plot_path)
    plot_scatter(grouped, scatter_path)
    manuscript_plot = args.figure_dir / "figure11_biomass_state_space_ml_residual_model.png"
    manuscript_scatter = args.figure_dir / "figure12_biomass_state_space_ml_residual_scatter.png"
    plot_residual_model(grouped, metrics, manuscript_plot)
    plot_scatter(grouped, manuscript_scatter)

    logging.info("Wrote ML residual outputs to %s", args.output_dir)
    daily = metrics[(metrics["model"] == "ml_residual_grouped_cv") & (metrics["target"] == "daily_biomass_linked_leaf_area")].iloc[0]
    print(f"ML residual complete: grouped-CV daily R2={daily['r2']:.3f}, RMSE={daily['rmse']:.2f} cm2.")
    print(f"Outputs written to: {args.output_dir}")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Fit ML residual around the two-state growth model.")
    parser.add_argument("--baseline-csv", type=Path, default=BIOMASS_DIR / "biomass_state_space_daily_predictions.csv")
    parser.add_argument("--lete-csv", type=Path, default=BIOMASS_DIR / "biomass_state_space_lete_predictions.csv")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURE_DIR)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Run from the command line."""
    args = parse_args()
    setup_logging(args.verbose)
    run(args)


if __name__ == "__main__":
    main()
