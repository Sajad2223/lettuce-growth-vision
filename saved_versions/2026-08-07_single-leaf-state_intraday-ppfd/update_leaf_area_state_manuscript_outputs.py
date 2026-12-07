"""Build manuscript-facing CSVs from cultivar-specific leaf-area-state outputs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = ROOT / "analysis_outputs" / "experiment1_growth_ppfd_cost"
BY_CULTIVAR_DIR = ANALYSIS_DIR / "biomass_state_space_growth_model_by_cultivar"
MANUSCRIPT_DIR = ANALYSIS_DIR / "manuscript_smart_agricultural_technology"
CULTIVARS = ["Hydrolique", "Rabello"]
SAVED_BASELINE_DIR = (
    ROOT
    / "saved_versions"
    / "2026-08-07_leaf-area-state_daily-light-summaries"
    / "model_outputs"
    / "biomass_state_space_growth_model_by_cultivar"
)


MODEL_OUTPUTS = {
    "metrics": "biomass_state_space_model_metrics.csv",
    "parameters": "biomass_state_space_model_parameters.csv",
    "observer_predictions": "biomass_state_space_observer_daily_predictions.csv",
    "open_loop_predictions": "biomass_state_space_daily_predictions.csv",
    "lete_predictions": "biomass_state_space_lete_predictions.csv",
    "lete_observer_predictions": "biomass_state_space_lete_observer_predictions.csv",
}
ML_METRICS = "ml_residual/biomass_state_space_ml_residual_metrics.csv"


def read_cultivar_csv(cultivar: str, relative: str) -> pd.DataFrame:
    """Read one cultivar output and add its independent-model label."""
    path = BY_CULTIVAR_DIR / cultivar / relative
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    df.insert(0, "independent_model_cultivar", cultivar)
    return df


def write_combined_outputs() -> dict[str, pd.DataFrame]:
    """Write combined prediction, metric, and parameter CSVs."""
    MANUSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    combined: dict[str, pd.DataFrame] = {}
    for key, relative in MODEL_OUTPUTS.items():
        df = pd.concat([read_cultivar_csv(c, relative) for c in CULTIVARS], ignore_index=True)
        out_name = f"cultivar_specific_biomass_state_space_{key}.csv"
        if key == "metrics":
            out_name = "cultivar_specific_biomass_state_space_model_metrics.csv"
        elif key == "parameters":
            out_name = "cultivar_specific_biomass_state_space_model_parameters.csv"
        df.to_csv(MANUSCRIPT_DIR / out_name, index=False)
        combined[key] = df

    ml = pd.concat(
        [pd.read_csv(BY_CULTIVAR_DIR / c / ML_METRICS).assign(cultivar=c) for c in CULTIVARS],
        ignore_index=True,
    )
    # Put cultivar first for compatibility with the existing manuscript table.
    ordered = ["cultivar"] + [col for col in ml.columns if col != "cultivar"]
    ml = ml[ordered]
    ml.to_csv(MANUSCRIPT_DIR / "cultivar_specific_ml_residual_metrics.csv", index=False)
    combined["ml_metrics"] = ml
    return combined


def compact_model_table(metrics: pd.DataFrame) -> pd.DataFrame:
    """Create the compact model table used in the LaTeX manuscript."""
    rows: list[dict[str, object]] = []
    target_map = {
        "open_loop_daily_leaf_area_target_after_emergence": ("Open-loop all data", "Daily leaf area", "cm$^2$"),
        "open_loop_terminal_dry_mass_g": ("Open-loop all data", "Terminal dry mass", "g"),
        "open_loop_terminal_fresh_mass_g": ("Open-loop all data", "Terminal fresh/wet mass", "g"),
        "observer_filtered_daily_leaf_area_target_after_emergence": ("Observer all data", "Daily leaf area", "cm$^2$"),
        "observer_filtered_terminal_dry_mass_g": ("Observer all data", "Terminal dry mass", "g"),
        "observer_filtered_terminal_fresh_mass_g": ("Observer all data", "Terminal fresh/wet mass", "g"),
    }
    for cultivar in CULTIVARS:
        sub = metrics[metrics["independent_model_cultivar"].eq(cultivar)].copy()
        for target, (mode, label, unit) in target_map.items():
            match = sub[sub["target"].eq(target)]
            if match.empty:
                continue
            row = match.iloc[0]
            rows.append(
                {
                    "Model": cultivar,
                    "Mode": mode,
                    "Target": label,
                    "n": int(row["n"]),
                    "r2": row["r2"],
                    "rmse": row["rmse"],
                    "mae": row["mae"],
                    "Unit": unit,
                }
            )
        for validation, mode in [
            ("leave_experimental_trajectory_out_open_loop", "Open-loop leave-one-experimental-trajectory-out"),
            ("leave_experimental_trajectory_out_observer", "Observer leave-one-experimental-trajectory-out"),
        ]:
            match = sub[
                sub["validation"].eq(validation)
                & sub["target"].str.contains("daily_leaf_area_target_after_emergence", regex=False)
            ]
            if match.empty:
                continue
            row = match.iloc[0]
            rows.append(
                {
                    "Model": cultivar,
                    "Mode": mode,
                    "Target": "Daily leaf area",
                    "n": int(row["n"]),
                    "r2": row["r2"],
                    "rmse": row["rmse"],
                    "mae": row["mae"],
                    "Unit": "cm$^2$",
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(MANUSCRIPT_DIR / "cultivar_specific_model_table_compact.csv", index=False)
    return table


def compact_parameter_table(parameters: pd.DataFrame) -> pd.DataFrame:
    """Create the compact parameter table used in the LaTeX manuscript."""
    selected = [
        (
            "log_initial_leaf_area_cm2",
            "$L_{v,0}$",
            "Initial visible leaf area after emergence baseline, cm$^2$ plant$^{-1}$",
        ),
        (
            "log_base_leaf_gain_cm2_per_day",
            "$G_{v,0}$",
            "Baseline apparent leaf-area gain, cm$^2$ d$^{-1}$",
        ),
        ("leaf_gain_replicate_2_offset", "$\\theta_{G,v,r=2}$", "Replicate 2 offset on leaf-area gain"),
        ("leaf_gain_age", "$\\theta_{G,v,a}$", "Plant-age effect on leaf-area gain"),
        ("leaf_gain_self_shading", "$\\theta_{G,v,L}$", "Current-canopy-size effect on leaf-area gain"),
        (
            "log_ppfd_response_scale",
            "$P_{s,v}$",
            "PPFD scale of the saturating five-minute response, $\\mu$mol m$^{-2}$ s$^{-1}$",
        ),
        (
            "fixed_induction_time_minutes",
            "$\\tau_a$",
            "Fixed light-response induction time, min",
        ),
        ("dry_log_leaf_area", "$\\theta_{D,v,L}$", "Dry-mass output exponent for final leaf area"),
        ("fresh_log_leaf_area", "$\\theta_{F,v,L}$", "Fresh/wet-mass output exponent for final leaf area"),
    ]
    all_data = parameters[parameters["fit_label"].eq("all_data_fit")].copy()
    rows: list[dict[str, object]] = []
    for parameter, symbol, interpretation in selected:
        row = {"parameter": parameter, "symbol": symbol, "interpretation": interpretation}
        for cultivar in CULTIVARS:
            if parameter == "fixed_induction_time_minutes":
                row[cultivar] = 5.0
                continue
            match = all_data[
                all_data["independent_model_cultivar"].eq(cultivar)
                & all_data["parameter"].eq(parameter)
            ]
            row[cultivar] = float(match.iloc[0]["transformed_value"]) if not match.empty else float("nan")
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(MANUSCRIPT_DIR / "cultivar_specific_parameter_table_compact.csv", index=False)
    return table


def write_model_comparison(metrics: pd.DataFrame) -> pd.DataFrame:
    """Compare the saved daily-summary model with the intraday-vector model."""
    rows: list[dict[str, object]] = []
    requested = [
        (
            "all_data_fit_open_loop",
            "open_loop_daily_leaf_area_target_after_emergence",
            "Open-loop all data",
        ),
        (
            "leave_experimental_trajectory_out_open_loop",
            "open_loop_daily_leaf_area_target_after_emergence",
            "Open-loop held-out trajectory",
        ),
        (
            "leave_experimental_trajectory_out_observer",
            "observer_filtered_daily_leaf_area_target_after_emergence",
            "Observer held-out trajectory",
        ),
    ]
    for cultivar in CULTIVARS:
        saved = pd.read_csv(SAVED_BASELINE_DIR / cultivar / MODEL_OUTPUTS["metrics"])
        current = metrics[metrics["independent_model_cultivar"].eq(cultivar)]
        for validation, target, label in requested:
            old = saved[(saved["validation"] == validation) & (saved["target"] == target)].iloc[0]
            new = current[(current["validation"] == validation) & (current["target"] == target)].iloc[0]
            rows.append(
                {
                    "cultivar": cultivar,
                    "validation": label,
                    "daily_summary_rmse_cm2": float(old["rmse"]),
                    "intraday_vector_rmse_cm2": float(new["rmse"]),
                    "rmse_change_cm2": float(new["rmse"] - old["rmse"]),
                    "intraday_vector_r2": float(new["r2"]),
                }
            )
    comparison = pd.DataFrame(rows)
    comparison.to_csv(MANUSCRIPT_DIR / "intraday_ppfd_model_comparison.csv", index=False)
    return comparison


def main() -> None:
    outputs = write_combined_outputs()
    model_table = compact_model_table(outputs["metrics"])
    parameter_table = compact_parameter_table(outputs["parameters"])
    comparison = write_model_comparison(outputs["metrics"])
    print(MANUSCRIPT_DIR / "cultivar_specific_biomass_state_space_model_metrics.csv")
    print(MANUSCRIPT_DIR / "cultivar_specific_ml_residual_metrics.csv")
    print(model_table.to_string(index=False))
    print(parameter_table.to_string(index=False))
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
