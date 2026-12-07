#!/usr/bin/env python3
"""Machine-learning extension for the greenhouse lettuce manuscript.

This script preserves the cultivar-specific dynamic state-space model as the
interpretable baseline and adds two machine-learning layers:

1. A hybrid residual model:

       target leaf area = dynamic state-space model + ML residual correction

   The target is the harvest-refined Hydrolique/Rabello daily leaf-area
   trajectory already used in the manuscript. The residual model is validated by
   grouped trajectory cross-validation and leave-one-replicate-out validation.

2. An ML-assisted segmentation/QC model:

   A classifier predicts whether a raw pot-level image measurement should be
   retained after cleaning. This is not a fully supervised pixel segmentation
   model, because the current dataset does not include manual pixel masks.
   Instead, it is a practical QC layer that can help screen unreliable raw masks
   and prioritize manual review.

Outputs are written under:

    analysis_outputs/experiment1_growth_ppfd_cost/
        manuscript_smart_agricultural_technology/ml_extension/

and manuscript figures are copied to:

    analysis_outputs/experiment1_growth_ppfd_cost/
        manuscript_smart_agricultural_technology/figures/
"""

from __future__ import annotations

import argparse
import logging
import math
import re
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parent
DEFAULT_DYNAMIC_CSV = (
    ROOT
    / "analysis_outputs"
    / "experiment1_growth_ppfd_cost"
    / "manuscript_smart_agricultural_technology"
    / "cultivar_dynamic_models"
    / "cultivar_dynamic_model_predictions.csv"
)
DEFAULT_POT_CSV = ROOT / "cleaned_leaf_area_by_pot_replicates.csv"
DEFAULT_OUT_DIR = (
    ROOT
    / "analysis_outputs"
    / "experiment1_growth_ppfd_cost"
    / "manuscript_smart_agricultural_technology"
    / "ml_extension"
)
DEFAULT_FIGURE_DIR = (
    ROOT
    / "analysis_outputs"
    / "experiment1_growth_ppfd_cost"
    / "manuscript_smart_agricultural_technology"
    / "figures"
)

TREATMENTS = ["Always On", "Peak 4:30", "Prediction", "Peak 11", "Heuristic", "Always Off"]
CULTIVARS = ["Hydrolique", "Rabello"]


def regression_metrics(y_true: Iterable[float], y_pred: Iterable[float]) -> dict[str, float]:
    """Return standard regression metrics."""

    y = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    denom = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float("nan") if denom <= 0 else r2_score(y, pred)
    return {
        "r2": float(r2),
        "rmse_cm2": float(math.sqrt(mean_squared_error(y, pred))),
        "mae_cm2": float(mean_absolute_error(y, pred)),
    }


def classification_metrics(y_true: Iterable[bool], prob: Iterable[float]) -> dict[str, float]:
    """Return standard binary-classification metrics."""

    y = np.asarray(y_true, dtype=bool)
    p = np.asarray(prob, dtype=float)
    pred = p >= 0.5
    out = {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
    }
    out["roc_auc"] = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")
    return out


def make_regression_pipeline() -> tuple[Pipeline, list[str], list[str]]:
    """Create the primary gradient-boosted residual-regression pipeline."""

    numeric_features = [
        "replicate_day",
        "daily_dli",
        "mean_ppfd",
        "cumulative_dli",
        "log_age",
        "daily_dli_sat",
        "replicate2",
        "terminal_capacity_cm2",
        "dynamic_model_leaf_area_cm2",
        "number_of_pots",
        "observed_pot_count",
    ]
    categorical_features = ["experiment", "lettuce_cultivar"]
    preprocessor = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )
    model = GradientBoostingRegressor(
        n_estimators=140,
        learning_rate=0.05,
        max_depth=2,
        min_samples_leaf=8,
        random_state=42,
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)]), numeric_features, categorical_features


def make_classifier_pipeline() -> tuple[Pipeline, list[str], list[str]]:
    """Create the ML-assisted segmentation/QC classifier."""

    numeric_features = [
        "replicate_day",
        "treatment_order",
        "leaf_area_sq_cm_raw",
        "raw_area_log1p",
        "segmentation_confidence",
        "confidence_x_log_area",
        "has_selected_image",
    ]
    categorical_features = ["replicate", "experiment", "camera_id", "lettuce_cultivar"]
    preprocessor = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )
    model = GradientBoostingClassifier(
        n_estimators=160,
        learning_rate=0.05,
        max_depth=2,
        min_samples_leaf=12,
        random_state=42,
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)]), numeric_features, categorical_features


def clean_feature_name(name: str) -> str:
    """Make sklearn feature names readable for plots and CSVs."""

    name = name.replace("num__", "").replace("cat__", "")
    name = name.replace("lettuce_cultivar_", "cultivar=")
    name = name.replace("experiment_", "experiment=")
    name = name.replace("camera_id_", "camera=")
    if re.fullmatch(r"replicate_[0-9]+", name):
        name = name.replace("replicate_", "replicate=")
    return name


def aggregate_importances(pipe: Pipeline, numeric: list[str], categorical: list[str]) -> pd.DataFrame:
    """Return raw and grouped feature importances from a fitted tree pipeline."""

    preprocessor: ColumnTransformer = pipe.named_steps["preprocessor"]
    model = pipe.named_steps["model"]
    raw_names = [clean_feature_name(x) for x in preprocessor.get_feature_names_out()]
    raw = pd.DataFrame({"feature": raw_names, "importance": model.feature_importances_})

    def group_name(feature: str) -> str:
        for cat in categorical:
            if feature.startswith(f"{cat}="):
                return cat
        if feature.startswith("experiment="):
            return "experiment"
        if feature.startswith("cultivar="):
            return "lettuce_cultivar"
        if feature.startswith("camera="):
            return "camera_id"
        if feature.startswith("replicate="):
            return "replicate"
        return feature

    grouped = (
        raw.assign(feature_group=raw["feature"].map(group_name))
        .groupby("feature_group", as_index=False)["importance"]
        .sum()
        .sort_values("importance", ascending=False)
    )
    return raw.sort_values("importance", ascending=False), grouped


def add_residual_predictions(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit and validate the hybrid residual model."""

    data = df.copy()
    data["target_leaf_area_cm2"] = data["mean_leaf_area_cm2_modeled"].astype(float)
    data["version1_dynamic_leaf_area_cm2"] = data["dynamic_model_leaf_area_cm2"].astype(float)
    data["version1_residual_cm2"] = data["target_leaf_area_cm2"] - data["version1_dynamic_leaf_area_cm2"]
    data["trajectory_group"] = (
        data["replicate"].astype(str) + "_" + data["experiment"].astype(str) + "_" + data["lettuce_cultivar"].astype(str)
    )

    pipe, numeric, categorical = make_regression_pipeline()
    feature_cols = numeric + categorical
    x = data[feature_cols]
    y = data["version1_residual_cm2"]

    trajectory_groups = data["trajectory_group"]
    group_cv = GroupKFold(n_splits=min(6, trajectory_groups.nunique()))
    data["ml_residual_groupcv_cm2"] = cross_val_predict(pipe, x, y, groups=trajectory_groups, cv=group_cv)

    replicate_cv = LeaveOneGroupOut()
    data["ml_residual_loro_cm2"] = cross_val_predict(pipe, x, y, groups=data["replicate"], cv=replicate_cv)

    full_pipe, _, _ = make_regression_pipeline()
    full_pipe.fit(x, y)
    data["ml_residual_fullfit_cm2"] = full_pipe.predict(x)

    for prefix in ["groupcv", "loro", "fullfit"]:
        corrected = data["version1_dynamic_leaf_area_cm2"] + data[f"ml_residual_{prefix}_cm2"]
        data[f"ml_hybrid_{prefix}_leaf_area_cm2"] = corrected.clip(lower=0, upper=data["terminal_capacity_cm2"])
        data[f"ml_hybrid_{prefix}_residual_cm2"] = (
            data["target_leaf_area_cm2"] - data[f"ml_hybrid_{prefix}_leaf_area_cm2"]
        )

    metrics_rows: list[dict[str, object]] = []
    masks = {
        "daily refined leaf area": np.ones(len(data), dtype=bool),
        "post-emergence refined leaf area": data["replicate_day"].to_numpy() > 3,
        "terminal refined leaf area": data.groupby(["replicate", "experiment", "lettuce_cultivar"])[
            "replicate_day"
        ].transform("max").eq(data["replicate_day"]).to_numpy(),
    }
    prediction_sets = {
        "State-space dynamic baseline": "version1_dynamic_leaf_area_cm2",
        "Hybrid ML residual - trajectory grouped CV": "ml_hybrid_groupcv_leaf_area_cm2",
        "Hybrid ML residual - leave-one-replicate-out": "ml_hybrid_loro_leaf_area_cm2",
        "Hybrid ML residual - fit-all descriptive": "ml_hybrid_fullfit_leaf_area_cm2",
    }
    for target_name, mask in masks.items():
        y_true = data.loc[mask, "target_leaf_area_cm2"]
        baseline = regression_metrics(y_true, data.loc[mask, "version1_dynamic_leaf_area_cm2"])
        for model_name, col in prediction_sets.items():
            scores = regression_metrics(y_true, data.loc[mask, col])
            row = {
                "model": model_name,
                "target": target_name,
                "n": int(mask.sum()),
                **scores,
                "baseline_r2": baseline["r2"],
                "baseline_rmse_cm2": baseline["rmse_cm2"],
                "baseline_mae_cm2": baseline["mae_cm2"],
                "rmse_improvement_cm2": baseline["rmse_cm2"] - scores["rmse_cm2"],
                "mae_improvement_cm2": baseline["mae_cm2"] - scores["mae_cm2"],
            }
            metrics_rows.append(row)

    raw_importance, grouped_importance = aggregate_importances(full_pipe, numeric, categorical)
    raw_importance["importance_type"] = "raw_encoded_feature"
    grouped_importance = grouped_importance.rename(columns={"feature_group": "feature"})
    grouped_importance["importance_type"] = "grouped_feature"
    feature_importance = pd.concat([grouped_importance, raw_importance], ignore_index=True)

    return data, pd.DataFrame(metrics_rows), feature_importance


def add_segmentation_qc_predictions(pot_csv: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit and validate a raw-mask reliability classifier."""

    pot = pd.read_csv(pot_csv)
    data = pot[pot["leaf_area_sq_cm_raw"].notna()].copy()
    data["segmentation_confidence"] = data["segmentation_confidence"].fillna(0.0)
    data["raw_area_log1p"] = np.log1p(data["leaf_area_sq_cm_raw"].clip(lower=0))
    data["confidence_x_log_area"] = data["segmentation_confidence"] * data["raw_area_log1p"]
    data["has_selected_image"] = data["selected_image_path"].notna().astype(int)
    data["target_raw_mask_reliable"] = data["is_reliable_clean"].astype(bool)

    pipe, numeric, categorical = make_classifier_pipeline()
    feature_cols = numeric + categorical
    x = data[feature_cols]
    y = data["target_raw_mask_reliable"]
    groups = data["pot_id"].fillna(data["camera_id"].astype(str) + "_" + data.index.astype(str))
    group_cv = GroupKFold(n_splits=min(5, groups.nunique()))

    prob = cross_val_predict(pipe, x, y, groups=groups, cv=group_cv, method="predict_proba")[:, 1]
    data["ml_qc_reliable_probability"] = prob
    data["ml_qc_predicted_reliable"] = prob >= 0.5

    full_pipe, _, _ = make_classifier_pipeline()
    full_pipe.fit(x, y)
    data["ml_qc_fullfit_reliable_probability"] = full_pipe.predict_proba(x)[:, 1]

    metrics = classification_metrics(y, prob)
    metrics_df = pd.DataFrame(
        [
            {
                "model": "GradientBoostingClassifier",
                "validation": "pot-grouped cross-validation",
                "n": len(data),
                "positive_reliable_fraction": float(np.mean(y)),
                **metrics,
            }
        ]
    )

    raw_importance, grouped_importance = aggregate_importances(full_pipe, numeric, categorical)
    raw_importance["importance_type"] = "raw_encoded_feature"
    grouped_importance = grouped_importance.rename(columns={"feature_group": "feature"})
    grouped_importance["importance_type"] = "grouped_feature"
    importance = pd.concat([grouped_importance, raw_importance], ignore_index=True)

    return data, metrics_df, importance


def plot_residual_trajectories(predictions: pd.DataFrame, output: Path) -> None:
    """Plot target, state-space baseline, and grouped-CV hybrid ML trajectories."""

    fig, axes = plt.subplots(2, 6, figsize=(18, 6.5), sharex=True)
    colors = {1: "#1f77b4", 2: "#ff7f0e"}

    for row, cultivar in enumerate(CULTIVARS):
        for col, treatment in enumerate(TREATMENTS):
            ax = axes[row, col]
            sub = predictions[
                (predictions["lettuce_cultivar"] == cultivar) & (predictions["experiment"] == treatment)
            ].copy()
            for replicate, rep_df in sub.groupby("replicate"):
                rep_df = rep_df.sort_values("replicate_day")
                color = colors.get(int(replicate), "black")
                ax.plot(
                    rep_df["replicate_day"],
                    rep_df["target_leaf_area_cm2"],
                    color=color,
                    linewidth=1.8,
                    label=f"Rep. {replicate} target" if row == 0 and col == 0 else None,
                )
                ax.plot(
                    rep_df["replicate_day"],
                    rep_df["version1_dynamic_leaf_area_cm2"],
                    color=color,
                    linestyle="--",
                    linewidth=1.2,
                    alpha=0.75,
                    label=f"Rep. {replicate} state-space" if row == 0 and col == 0 else None,
                )
                ax.plot(
                    rep_df["replicate_day"],
                    rep_df["ml_hybrid_groupcv_leaf_area_cm2"],
                    color=color,
                    linestyle=":",
                    linewidth=2.0,
                    label=f"Rep. {replicate} ML hybrid" if row == 0 and col == 0 else None,
                )

            ax.set_title(treatment, fontsize=9)
            ax.grid(True, alpha=0.25)
            if col == 0:
                ax.set_ylabel(f"{cultivar}\nleaf area (cm$^2$)")
            if row == 1:
                ax.set_xlabel("Replicate day")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.01), ncol=6, frameon=False, fontsize=8)
    fig.suptitle("Hybrid ML residual correction versus dynamic state-space model", y=0.985, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.055, 1, 0.94))
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_ml_diagnostics(
    residual_importance: pd.DataFrame,
    qc_predictions: pd.DataFrame,
    output: Path,
) -> None:
    """Plot residual-model importances and segmentation/QC classifier behavior."""

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    pretty = {
        "dynamic_model_leaf_area_cm2": "state-space leaf-area state",
        "terminal_capacity_cm2": "harvest terminal capacity",
        "experiment": "lighting schedule",
        "replicate_day": "replicate day",
        "log_age": "log plant age",
        "replicate2": "replicate-2 indicator",
        "cumulative_dli": "cumulative DLI",
        "mean_ppfd": "mean PPFD",
        "daily_dli_sat": "saturated daily DLI",
        "daily_dli": "daily DLI",
    }
    grouped = residual_importance[residual_importance["importance_type"] == "grouped_feature"].copy()
    grouped = grouped.sort_values("importance", ascending=False).head(10).iloc[::-1]
    axes[0].barh(grouped["feature"].map(lambda x: pretty.get(x, x)), grouped["importance"], color="#4C78A8")
    axes[0].set_title("Residual-model feature importance")
    axes[0].set_xlabel("Gradient-boosted importance")

    reliable = qc_predictions[qc_predictions["target_raw_mask_reliable"]]
    rejected = qc_predictions[~qc_predictions["target_raw_mask_reliable"]]
    axes[1].hist(
        rejected["ml_qc_reliable_probability"],
        bins=np.linspace(0, 1, 21),
        color="#E45756",
        alpha=0.65,
        label="Rejected raw masks",
        density=True,
    )
    axes[1].hist(
        reliable["ml_qc_reliable_probability"],
        bins=np.linspace(0, 1, 21),
        color="#54A24B",
        alpha=0.65,
        label="Retained raw masks",
        density=True,
    )
    axes[1].set_title("ML segmentation/QC probability")
    axes[1].set_xlabel("Predicted probability raw mask is reliable")
    axes[1].set_ylabel("Density")
    axes[1].legend(frameon=False, fontsize=8)

    y = qc_predictions["target_raw_mask_reliable"].astype(bool)
    p = qc_predictions["ml_qc_reliable_probability"].astype(float)
    if len(np.unique(y)) == 2:
        fpr, tpr, _ = roc_curve(y, p)
        auc = roc_auc_score(y, p)
        axes[2].plot(fpr, tpr, color="#F58518", linewidth=2, label=f"AUC = {auc:.3f}")
        axes[2].plot([0, 1], [0, 1], color="0.5", linestyle="--", linewidth=1)
    axes[2].set_title("Raw-mask reliability ROC")
    axes[2].set_xlabel("False positive rate")
    axes[2].set_ylabel("True positive rate")
    axes[2].legend(frameon=False, fontsize=8)
    axes[2].grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dynamic-csv", type=Path, default=DEFAULT_DYNAMIC_CSV)
    parser.add_argument("--pot-csv", type=Path, default=DEFAULT_POT_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURE_DIR)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO), format="%(levelname)s: %(message)s")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.figure_dir.mkdir(parents=True, exist_ok=True)

    logging.info("Reading dynamic baseline predictions: %s", args.dynamic_csv)
    dynamic = pd.read_csv(args.dynamic_csv)
    predictions, residual_metrics, residual_importance = add_residual_predictions(dynamic)

    logging.info("Reading pot-level cleaned image measurements: %s", args.pot_csv)
    qc_predictions, qc_metrics, qc_importance = add_segmentation_qc_predictions(args.pot_csv)

    predictions_path = args.output_dir / "ml_residual_predictions.csv"
    metrics_path = args.output_dir / "ml_residual_model_metrics.csv"
    importance_path = args.output_dir / "ml_residual_feature_importance.csv"
    qc_predictions_path = args.output_dir / "ml_segmentation_qc_predictions.csv"
    qc_metrics_path = args.output_dir / "ml_segmentation_qc_metrics.csv"
    qc_importance_path = args.output_dir / "ml_segmentation_qc_feature_importance.csv"

    predictions.to_csv(predictions_path, index=False)
    residual_metrics.to_csv(metrics_path, index=False)
    residual_importance.to_csv(importance_path, index=False)
    qc_predictions.to_csv(qc_predictions_path, index=False)
    qc_metrics.to_csv(qc_metrics_path, index=False)
    qc_importance.to_csv(qc_importance_path, index=False)

    trajectory_figure = args.output_dir / "figure11_ml_hybrid_residual_model.png"
    diagnostics_figure = args.output_dir / "figure12_ml_diagnostics.png"
    plot_residual_trajectories(predictions, trajectory_figure)
    plot_ml_diagnostics(residual_importance, qc_predictions, diagnostics_figure)

    manuscript_trajectory = args.figure_dir / "figure11_ml_hybrid_residual_model.png"
    manuscript_diagnostics = args.figure_dir / "figure12_ml_diagnostics.png"
    manuscript_trajectory.write_bytes(trajectory_figure.read_bytes())
    manuscript_diagnostics.write_bytes(diagnostics_figure.read_bytes())

    logging.info("Wrote %s", predictions_path)
    logging.info("Wrote %s", metrics_path)
    logging.info("Wrote %s", importance_path)
    logging.info("Wrote %s", qc_predictions_path)
    logging.info("Wrote %s", qc_metrics_path)
    logging.info("Wrote %s", qc_importance_path)
    logging.info("Wrote figures to %s and copied them to %s", args.output_dir, args.figure_dir)

    key = residual_metrics[
        residual_metrics["model"].isin(
            [
                "State-space dynamic baseline",
                "Hybrid ML residual - trajectory grouped CV",
                "Hybrid ML residual - leave-one-replicate-out",
            ]
        )
        & (residual_metrics["target"] == "daily refined leaf area")
    ]
    logging.info("Daily residual-model comparison:\n%s", key.to_string(index=False))
    logging.info("Segmentation/QC metrics:\n%s", qc_metrics.to_string(index=False))


if __name__ == "__main__":
    main()
