#!/usr/bin/env python3
"""Experiment 1 growth, light, cost, and phenotype analysis pipeline.

The script discovers and merges PPFD/DLI logs, electricity cost data, modeled
image-based growth, and harvest phenotype/dry-mass measurements. It writes
paper-ready tables, figures, modeling outputs, and data-quality reports under
``analysis_outputs/experiment1_growth_ppfd_cost/``.

Key assumptions are intentionally explicit:
- Target DLI metadata is normalized to 17 for all PPFD rows.
- PPFD cap metadata is normalized to 261.
- Peak treatments use alpha 0.2, represented by ``alpha_other`` in the raw logs.
- Always Off DLI is derived from measured sun PPFD in available controller logs.
- Always On DLI is derived from measured sun PPFD plus the 261 PPFD LED cap
  during the photoperiod; cost comes from the attached cost workbook.
"""

from __future__ import annotations

import argparse
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils.dataframe import dataframe_to_rows

try:
    from scipy import stats
except Exception:  # pragma: no cover - optional runtime dependency
    stats = None

try:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    from statsmodels.stats.multicomp import pairwise_tukeyhsd
except Exception:  # pragma: no cover - optional runtime dependency
    sm = None
    smf = None
    pairwise_tukeyhsd = None

try:
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import LeaveOneGroupOut
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
except Exception:  # pragma: no cover - optional runtime dependency
    ColumnTransformer = None
    RandomForestRegressor = None
    SimpleImputer = None
    Ridge = None
    mean_absolute_error = None
    mean_squared_error = None
    r2_score = None
    LeaveOneGroupOut = None
    Pipeline = None
    OneHotEncoder = None
    StandardScaler = None


TARGET_DLI = 17.0
PPFD_CAP = 261.0
SQ_IN_TO_SQ_CM = 6.4516

IMPUTATION_LOG_COLUMNS = [
    "date",
    "replicate",
    "experiment",
    "variable",
    "method",
    "source_file_or_date",
]

QUALITY_REPORT_COLUMNS = [
    "issue_type",
    "date",
    "replicate",
    "experiment",
    "details",
]

REPLICATE_RANGES: dict[int, tuple[str, str]] = {
    1: ("2026-02-20", "2026-03-19"),
    2: ("2026-03-20", "2026-04-15"),
}

EXPERIMENTS = [
    "Always on",
    "Peak start at 4:30 AM",
    "Prediction based",
    "Peak start at 11:00 AM",
    "Heuristic based",
    "Always off",
]

EXPERIMENT_LABELS_SHORT = {
    "Always on": "Always On",
    "Always off": "Always Off",
    "Prediction based": "Prediction",
    "Heuristic based": "Heuristic",
    "Peak start at 4:30 AM": "Peak 4:30",
    "Peak start at 11:00 AM": "Peak 11",
}

TREATMENT_ALIASES = {
    "prediction": "Prediction based",
    "prediction based": "Prediction based",
    "heuristic": "Heuristic based",
    "heuristic based": "Heuristic based",
    "always on": "Always on",
    "always_on": "Always on",
    "always off": "Always off",
    "always_off": "Always off",
    "peak 4:30": "Peak start at 4:30 AM",
    "peak 430": "Peak start at 4:30 AM",
    "peak_alpha02_430": "Peak start at 4:30 AM",
    "peak start at 4:30 am": "Peak start at 4:30 AM",
    "peak 11": "Peak start at 11:00 AM",
    "peak_alpha02_11": "Peak start at 11:00 AM",
    "peak start at 11:00 am": "Peak start at 11:00 AM",
}

PHENOTYPE_METRICS = {
    "Fresh Mass (g)": "fresh_mass_g",
    "Dry mass (g)": "dry_mass_g",
    "Dry matter": "dry_matter",
    "Plant Height (cm)": "plant_height_cm",
    "Leaf Length (cm)": "leaf_length_cm",
    "Leaf Width (cm)": "leaf_width_cm",
    "Chlorophyll": "chlorophyll",
    "SLA Leaf area (cm2)": "sla_leaf_area_cm2",
    "SLA Dry Mass": "sla_dry_mass",
    "SLA (g/cm2)": "sla_g_cm2",
    "PCA (cm2)": "pca_cm2",
    "Yield (kg/m2)": "yield_kg_m2",
    "LUE.FM (g/mol)": "lue_fm_g_mol",
    "LUE.DM (g/mol)": "lue_dm_g_mol",
    "Cost efficiency (kg/$)": "cost_efficiency_kg_per_dollar",
    "DLI_real": "phenotype_dli_real",
    "DLI": "phenotype_dli",
    "TLI_real": "phenotype_tli_real",
}


@dataclass(frozen=True)
class Config:
    root: Path
    output_dir: Path
    cost_file: Path | None
    phenotype_file: Path | None
    growth_file: Path | None
    dli_alert_threshold: float


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Run Experiment 1 merged analysis.")
    parser.add_argument("--root", type=Path, default=Path("."), help="Experiment analysis root.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis_outputs/experiment1_growth_ppfd_cost"),
        help="Output folder for merged data, reports, and figures.",
    )
    parser.add_argument(
        "--cost-file",
        type=Path,
        default=None,
        help="Cost workbook/CSV. If omitted, discovered from nearby Cost folders.",
    )
    parser.add_argument(
        "--phenotype-file",
        type=Path,
        default=None,
        help="Harvest phenotype/dry-mass workbook. If omitted, discovered automatically.",
    )
    parser.add_argument(
        "--growth-file",
        type=Path,
        default=None,
        help="Experiment growth modeled CSV. If omitted, discovered automatically.",
    )
    parser.add_argument(
        "--dli-alert-threshold",
        type=float,
        default=2.0,
        help="Flag daily observed DLI more than this far from target DLI 17.",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    return Config(
        root=root,
        output_dir=(root / args.output_dir).resolve() if not args.output_dir.is_absolute() else args.output_dir,
        cost_file=args.cost_file.resolve() if args.cost_file else None,
        phenotype_file=args.phenotype_file.resolve() if args.phenotype_file else None,
        growth_file=args.growth_file.resolve() if args.growth_file else None,
        dli_alert_threshold=args.dli_alert_threshold,
    )


def normalize_key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def normalize_experiment(value: Any) -> str:
    text = str(value).strip()
    key = normalize_key(text).replace("_", " ")
    if key in TREATMENT_ALIASES:
        return TREATMENT_ALIASES[key]
    if "prediction" in key:
        return "Prediction based"
    if "heuristic" in key:
        return "Heuristic based"
    if "always" in key and "off" in key:
        return "Always off"
    if "always" in key and "on" in key:
        return "Always on"
    if "peak" in key and ("430" in key or "4 30" in key):
        return "Peak start at 4:30 AM"
    if "peak" in key and "11" in key:
        return "Peak start at 11:00 AM"
    return text


def assign_replicate(day: Any) -> int | None:
    if pd.isna(day):
        return None
    timestamp = pd.Timestamp(day).normalize()
    for replicate, (start, end) in REPLICATE_RANGES.items():
        if pd.Timestamp(start) <= timestamp <= pd.Timestamp(end):
            return replicate
    return None


def replicate_day(day: Any, replicate: int | None = None) -> int | None:
    if pd.isna(day):
        return None
    if replicate is None:
        replicate = assign_replicate(day)
    if replicate is None:
        return None
    return int((pd.Timestamp(day).normalize() - pd.Timestamp(REPLICATE_RANGES[replicate][0])).days + 1)


def date_from_path(path: Path) -> pd.Timestamp | pd.NaT:
    for part in [path.name, *[p.name for p in path.parents]]:
        match = re.search(r"(20\d{2})[-_]?(\d{2})[-_]?(\d{2})", part)
        if match:
            return pd.Timestamp(f"{match.group(1)}-{match.group(2)}-{match.group(3)}")
    return pd.NaT


def parse_metadata(path: Path, root: Path) -> dict[str, Any]:
    rel = path.relative_to(root) if path.is_relative_to(root) else path
    name = path.name
    text = str(rel)
    date = date_from_path(path)
    run_match = re.search(r"run(\d{4})", name)
    photo_match = re.search(r"photo(\d{4})", name)
    dur_match = re.search(r"dur(\d+)h", name)
    alpha_match = re.search(r"alpha0_vs_([0-9]+(?:\.[0-9]+)?)", name)
    is_peak_folder = "_peak" in text

    file_type = "other"
    experiment_hint = ""
    if "daily_summary" in name.lower():
        file_type = "daily_summary"
    elif name.lower().endswith((".csv", ".xlsx", ".xls")) and "log_" in name.lower():
        file_type = "raw_ppfd_log"

    if "Experiment1_Peak11" in text:
        experiment_hint = "Peak start at 11:00 AM"
    elif "Experiment1_Prediction_Peak430" in text and is_peak_folder:
        experiment_hint = "Peak start at 4:30 AM"
    elif "Experiment1_Prediction_Peak430" in text:
        experiment_hint = "Prediction/Heuristic"

    return {
        "path": str(path),
        "relative_path": str(rel),
        "file_name": name,
        "extension": path.suffix.lower(),
        "file_type": file_type,
        "date": date.date().isoformat() if pd.notna(date) else "",
        "replicate": assign_replicate(date),
        "run_time": run_match.group(1) if run_match else "",
        "photo_time": photo_match.group(1) if photo_match else "",
        "duration_hours_from_name": int(dur_match.group(1)) if dur_match else np.nan,
        "alpha": float(alpha_match.group(1)) if alpha_match else np.nan,
        "peak_folder": bool(is_peak_folder),
        "experiment_hint": experiment_hint,
    }


def discover_files(config: Config) -> tuple[pd.DataFrame, dict[str, Path | None]]:
    search_roots = [
        config.root / "Experiment1_Prediction_Peak430",
        config.root / "Experiment1_Peak11",
        config.root / "experiment_growth_plots",
        config.root,
        config.root.parent / "Cost",
        config.root.parent / "Plots",
    ]
    inventory_rows: list[dict[str, Any]] = []
    for search_root in search_roots:
        if not search_root.exists():
            continue
        for path in search_root.rglob("*"):
            if path.is_file() and path.suffix.lower() in {".csv", ".xlsx", ".xls"}:
                inventory_rows.append(parse_metadata(path.resolve(), config.root))

    inventory = pd.DataFrame(inventory_rows).drop_duplicates("path")

    cost_file = config.cost_file
    if cost_file is None:
        cost_candidates = sorted((config.root.parent / "Cost").glob("*Cost*.xlsx"))
        cost_file = next((p.resolve() for p in cost_candidates if "Adjusted" in p.name), None)
        if cost_file is None and cost_candidates:
            cost_file = cost_candidates[0].resolve()

    phenotype_file = config.phenotype_file
    if phenotype_file is None:
        phenotype_candidates: list[Path] = []
        for folder in [config.root, config.root.parent, Path.home() / "Downloads"]:
            if folder.exists():
                phenotype_candidates.extend(folder.glob("*lettuce*data*combined*.xlsx"))
                phenotype_candidates.extend(folder.glob("*Mature*lettuce*.xlsx"))
        phenotype_candidates = [p for p in phenotype_candidates if not p.name.startswith("~$")]
        phenotype_file = next(
            (p.resolve() for p in phenotype_candidates if "combined" in p.name.lower()),
            phenotype_candidates[0].resolve() if phenotype_candidates else None,
        )

    growth_file = config.growth_file
    if growth_file is None:
        candidates = [
            config.root / "experiment_growth_plots" / "experiment_growth_modeled_data.csv",
            config.root / "camera_growth_plots_monotonic" / "camera_growth_plot_data.csv",
            config.root / "cleaned_leaf_area_daily_summary.csv",
        ]
        growth_file = next((p.resolve() for p in candidates if p.exists()), None)

    selected = {
        "cost_file": cost_file,
        "phenotype_file": phenotype_file,
        "growth_file": growth_file,
    }
    return inventory, selected


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    return pd.read_excel(path)


def median_step_seconds(timestamps: pd.Series) -> float:
    parsed = pd.to_datetime(timestamps, errors="coerce").dropna().sort_values()
    diffs = parsed.diff().dropna().dt.total_seconds()
    if diffs.empty:
        return 300.0
    return float(diffs.median())


def summarize_ppfd_timeseries(
    df: pd.DataFrame,
    *,
    ppfd_col: str,
    led_col: str | None,
    dli_cum_col: str | None,
    cost_col: str | None,
    energy_col: str | None,
    date: pd.Timestamp,
    experiment: str,
    source_file: Path,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    ppfd = pd.to_numeric(df.get(ppfd_col), errors="coerce")
    timestamps = pd.to_datetime(df.get("timestamp"), errors="coerce")
    step_seconds = median_step_seconds(timestamps)
    dli_from_ppfd = float((ppfd.fillna(0) * step_seconds / 1_000_000).sum())
    if dli_cum_col and dli_cum_col in df.columns:
        dli_cum = pd.to_numeric(df[dli_cum_col], errors="coerce").dropna()
        observed_dli = float(dli_cum.iloc[-1]) if not dli_cum.empty else dli_from_ppfd
    else:
        observed_dli = dli_from_ppfd

    led = pd.to_numeric(df[led_col], errors="coerce") if led_col and led_col in df.columns else pd.Series(np.nan, index=df.index)
    cost = pd.to_numeric(df[cost_col], errors="coerce").sum() if cost_col and cost_col in df.columns else np.nan
    energy = pd.to_numeric(df[energy_col], errors="coerce").sum() if energy_col and energy_col in df.columns else np.nan
    active_col = "in_photoperiod" if "in_photoperiod" in df.columns else "photoperiod_active"
    active = df[active_col].astype(bool) if active_col in df.columns else ppfd.notna()

    replicate = assign_replicate(date)
    return {
        "date": date.date().isoformat(),
        "replicate": replicate,
        "replicate_day": replicate_day(date, replicate),
        "experiment": experiment,
        "treatment_label_short": EXPERIMENT_LABELS_SHORT.get(experiment, experiment),
        "target_dli": TARGET_DLI,
        "ppfd_cap": PPFD_CAP,
        "alpha": 0.2 if "Peak" in experiment else np.nan,
        "run_time": metadata.get("run_time", ""),
        "photo_time": metadata.get("photo_time", ""),
        "photoperiod_duration_hours": metadata.get("duration_hours_from_name", np.nan),
        "daily_dli": observed_dli,
        "dli_minus_target": observed_dli - TARGET_DLI,
        "mean_ppfd": float(ppfd.mean()) if ppfd.notna().any() else np.nan,
        "max_ppfd": float(ppfd.max()) if ppfd.notna().any() else np.nan,
        "min_ppfd": float(ppfd.min()) if ppfd.notna().any() else np.nan,
        "cumulative_ppfd_umol_m2": float((ppfd.fillna(0) * step_seconds).sum()),
        "n_measurements": int(ppfd.notna().sum()),
        "missing_data_pct": float(ppfd.isna().mean() * 100),
        "fraction_time_at_ppfd_cap": float((led >= PPFD_CAP * 0.98).mean()) if led.notna().any() else np.nan,
        "fraction_time_lights_off": float((led.fillna(0) <= 1).mean()) if led.notna().any() else np.nan,
        "daily_led_energy_kwh_raw": float(energy) if pd.notna(energy) else np.nan,
        "daily_electricity_cost_raw": float(cost) if pd.notna(cost) else np.nan,
        "data_source": "raw_ppfd_log",
        "source_file": str(source_file),
        "dli_alert_flag": abs(observed_dli - TARGET_DLI) > 2.0,
    }


def summarize_always_from_sun(
    df: pd.DataFrame,
    *,
    date: pd.Timestamp,
    experiment: str,
    source_file: Path,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    sun_col = "ppfd_sun_real" if "ppfd_sun_real" in df.columns else "ppfd_sun_measured"
    sun = pd.to_numeric(df.get(sun_col), errors="coerce").fillna(0)
    active_col = "in_photoperiod" if "in_photoperiod" in df.columns else "photoperiod_active"
    active = df[active_col].astype(bool) if active_col in df.columns else pd.Series(True, index=df.index)
    led = pd.Series(0.0, index=df.index)
    if experiment == "Always on":
        led.loc[active] = PPFD_CAP
    ppfd_total = sun + led
    temp = df.copy()
    temp["_derived_ppfd_total"] = ppfd_total
    temp["_derived_led"] = led
    return summarize_ppfd_timeseries(
        temp,
        ppfd_col="_derived_ppfd_total",
        led_col="_derived_led",
        dli_cum_col=None,
        cost_col=None,
        energy_col=None,
        date=date,
        experiment=experiment,
        source_file=source_file,
        metadata=metadata,
    ) | {"data_source": "derived_from_sun_ppfd"}


def process_raw_ppfd(inventory: pd.DataFrame, root: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    raw_files = inventory[inventory["file_type"] == "raw_ppfd_log"].copy()
    for file_row in raw_files.itertuples(index=False):
        path = Path(file_row.path)
        metadata = parse_metadata(path, root)
        date = pd.Timestamp(metadata["date"]) if metadata["date"] else pd.NaT
        if pd.isna(date):
            continue
        try:
            df = read_table(path)
        except Exception as exc:
            rows.append({"date": date.date().isoformat(), "experiment": "", "source_file": str(path), "data_source": f"read_error:{exc}"})
            continue

        cols = set(df.columns)
        rel = metadata["relative_path"]
        if "compare_sunrise" in path.name and {"ppfd_total_prediction", "ppfd_total_heuristic"}.issubset(cols):
            rows.append(
                summarize_ppfd_timeseries(
                    df,
                    ppfd_col="ppfd_total_prediction",
                    led_col="led_ppfd_prediction",
                    dli_cum_col="dli_cum_prediction",
                    cost_col="led_cost_prediction",
                    energy_col="led_energy_kwh_prediction",
                    date=date,
                    experiment="Prediction based",
                    source_file=path,
                    metadata=metadata,
                )
            )
            rows.append(
                summarize_ppfd_timeseries(
                    df,
                    ppfd_col="ppfd_total_heuristic",
                    led_col="led_ppfd_heuristic",
                    dli_cum_col="dli_cum_heuristic",
                    cost_col="led_cost_heuristic",
                    energy_col="led_energy_kwh_heuristic",
                    date=date,
                    experiment="Heuristic based",
                    source_file=path,
                    metadata=metadata,
                )
            )
            rows.append(summarize_always_from_sun(df, date=date, experiment="Always off", source_file=path, metadata=metadata))
            rows.append(summarize_always_from_sun(df, date=date, experiment="Always on", source_file=path, metadata=metadata))
        elif "pred_alpha0_vs" in path.name and "ppfd_total_alpha_other" in cols:
            experiment = "Peak start at 11:00 AM" if "Experiment1_Peak11" in rel else "Peak start at 4:30 AM"
            rows.append(
                summarize_ppfd_timeseries(
                    df,
                    ppfd_col="ppfd_total_alpha_other",
                    led_col="led_ppfd_alpha_other",
                    dli_cum_col="dli_cum_alpha_other",
                    cost_col="led_cost_step_alpha_other",
                    energy_col="led_energy_kwh_step_alpha_other",
                    date=date,
                    experiment=experiment,
                    source_file=path,
                    metadata=metadata,
                )
            )
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result = result.dropna(subset=["date", "experiment"])
    result = result[result["experiment"].isin(EXPERIMENTS)]
    result = result.sort_values(["date", "experiment", "source_file"])
    return result.drop_duplicates(["date", "experiment"], keep="last")


def process_daily_summaries(inventory: pd.DataFrame, root: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for file_row in inventory[inventory["file_type"] == "daily_summary"].itertuples(index=False):
        path = Path(file_row.path)
        metadata = parse_metadata(path, root)
        try:
            df = read_table(path)
        except Exception:
            continue
        if df.empty:
            continue
        row = df.iloc[0].to_dict()
        date = pd.to_datetime(row.get("date", metadata.get("date")), errors="coerce")
        if pd.isna(date):
            continue
        common = {
            "date": date.date().isoformat(),
            "replicate": assign_replicate(date),
            "replicate_day": replicate_day(date),
            "target_dli": TARGET_DLI,
            "ppfd_cap": PPFD_CAP,
            "source_file": str(path),
            "data_source": "daily_summary",
        }
        if "prediction_DLI_achieved" in df.columns:
            for experiment, prefix in [("Prediction based", "prediction"), ("Heuristic based", "heuristic")]:
                rows.append(
                    common
                    | {
                        "experiment": experiment,
                        "daily_dli_summary": pd.to_numeric(pd.Series([row.get(f"{prefix}_DLI_achieved")]), errors="coerce").iloc[0],
                        "daily_led_energy_kwh_summary": pd.to_numeric(pd.Series([row.get(f"{prefix}_total_LED_energy_kWh")]), errors="coerce").iloc[0],
                        "daily_electricity_cost_summary": pd.to_numeric(pd.Series([row.get(f"{prefix}_total_electricity_cost_$")]), errors="coerce").iloc[0],
                        "photoperiod_duration_hours_summary": pd.to_numeric(pd.Series([row.get("photoperiod_duration_hours")]), errors="coerce").iloc[0],
                    }
                )
        if "dli_achieved_alpha_other" in df.columns:
            experiment = "Peak start at 11:00 AM" if "Experiment1_Peak11" in metadata["relative_path"] else "Peak start at 4:30 AM"
            rows.append(
                common
                | {
                    "experiment": experiment,
                    "alpha": 0.2,
                    "daily_dli_summary": pd.to_numeric(pd.Series([row.get("dli_achieved_alpha_other")]), errors="coerce").iloc[0],
                    "daily_led_energy_kwh_summary": pd.to_numeric(pd.Series([row.get("led_energy_kwh_alpha_other")]), errors="coerce").iloc[0],
                    "daily_electricity_cost_summary": pd.to_numeric(pd.Series([row.get("led_cost_alpha_other")]), errors="coerce").iloc[0],
                    "photoperiod_duration_hours_summary": pd.to_numeric(pd.Series([row.get("photoperiod_duration_hours")]), errors="coerce").iloc[0],
                }
            )
    return pd.DataFrame(rows)


def build_complete_calendar() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for replicate, (start, end) in REPLICATE_RANGES.items():
        for date in pd.date_range(start, end, freq="D"):
            for experiment in EXPERIMENTS:
                rows.append(
                    {
                        "date": date.date().isoformat(),
                        "replicate": replicate,
                        "replicate_day": replicate_day(date, replicate),
                        "experiment": experiment,
                        "treatment_label_short": EXPERIMENT_LABELS_SHORT[experiment],
                    }
                )
    return pd.DataFrame(rows)


def fill_ppfd_missing(raw: pd.DataFrame, summary: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    calendar = build_complete_calendar()
    merged = calendar.merge(raw, on=["date", "replicate", "replicate_day", "experiment", "treatment_label_short"], how="left", suffixes=("", "_raw"))
    imputation_rows: list[dict[str, Any]] = []
    if not summary.empty:
        merged = merged.merge(
            summary.drop(columns=["data_source"], errors="ignore"),
            on=["date", "replicate", "replicate_day", "experiment"],
            how="left",
            suffixes=("", "_summary"),
        )
        for target, source in [
            ("daily_dli", "daily_dli_summary"),
            ("daily_led_energy_kwh_raw", "daily_led_energy_kwh_summary"),
            ("daily_electricity_cost_raw", "daily_electricity_cost_summary"),
            ("photoperiod_duration_hours", "photoperiod_duration_hours_summary"),
        ]:
            if source in merged.columns:
                mask = merged[target].isna() & merged[source].notna() if target in merged.columns else pd.Series(False, index=merged.index)
                if mask.any():
                    merged.loc[mask, target] = merged.loc[mask, source]
                    for row in merged.loc[mask].itertuples(index=False):
                        imputation_rows.append(
                            {
                                "date": row.date,
                                "replicate": row.replicate,
                                "experiment": row.experiment,
                                "variable": target,
                                "method": "daily_summary_backup",
                                "source_file_or_date": getattr(row, "source_file_summary", ""),
                            }
                        )

    numeric_fill_cols = [
        "daily_dli",
        "mean_ppfd",
        "max_ppfd",
        "min_ppfd",
        "cumulative_ppfd_umol_m2",
        "daily_led_energy_kwh_raw",
        "daily_electricity_cost_raw",
        "fraction_time_at_ppfd_cap",
        "fraction_time_lights_off",
        "photoperiod_duration_hours",
    ]
    for col in numeric_fill_cols:
        if col not in merged.columns:
            merged[col] = np.nan
        merged[f"{col}_imputed"] = merged[col].isna()

    merged["imputation_method"] = np.where(merged["daily_dli"].notna(), "observed_or_summary", "missing")
    merged["date_dt"] = pd.to_datetime(merged["date"])

    for col in numeric_fill_cols:
        before = merged[col].copy()
        merged[col] = (
            merged.sort_values("date_dt")
            .groupby(["replicate", "experiment"], group_keys=False)[col]
            .apply(lambda s: s.interpolate(limit_direction="both"))
        )
        filled_mask = before.isna() & merged[col].notna()
        for row in merged.loc[filled_mask].itertuples(index=False):
            imputation_rows.append(
                {
                    "date": row.date,
                    "replicate": row.replicate,
                    "experiment": row.experiment,
                    "variable": col,
                    "method": "within_replicate_treatment_interpolation_or_edge_fill",
                    "source_file_or_date": "same replicate/treatment nearby dates",
                }
            )

    for col in numeric_fill_cols:
        remaining = merged[col].isna()
        if remaining.any():
            treatment_date_mean = merged.groupby(["date", "experiment"])[col].transform("mean")
            mask = remaining & treatment_date_mean.notna()
            merged.loc[mask, col] = treatment_date_mean.loc[mask]
            for row in merged.loc[mask].itertuples(index=False):
                imputation_rows.append(
                    {
                        "date": row.date,
                        "replicate": row.replicate,
                        "experiment": row.experiment,
                        "variable": col,
                        "method": "same_treatment_date_other_replicate_average",
                        "source_file_or_date": row.date,
                    }
                )

    merged["target_dli"] = TARGET_DLI
    merged["ppfd_cap"] = PPFD_CAP
    merged["dli_minus_target"] = merged["daily_dli"] - TARGET_DLI
    merged["dli_alert_flag"] = merged["dli_minus_target"].abs() > threshold
    merged["cumulative_dli"] = merged.sort_values("date_dt").groupby(["replicate", "experiment"])["daily_dli"].cumsum()
    merged["cumulative_electricity_cost_raw"] = (
        merged.sort_values("date_dt").groupby(["replicate", "experiment"])["daily_electricity_cost_raw"].cumsum()
    )
    merged = merged.drop(columns=["date_dt"])

    q_rows: list[dict[str, Any]] = []
    if not summary.empty and not raw.empty:
        merge_cols = ["date", "experiment"]
        if "replicate" in raw.columns and "replicate" in summary.columns:
            merge_cols.append("replicate")
        raw_summary = raw.merge(
            summary[[*merge_cols, "daily_dli_summary", "daily_electricity_cost_summary"]],
            on=merge_cols,
            how="inner",
        )
        if not raw_summary.empty:
            raw_summary["dli_raw_summary_diff"] = raw_summary["daily_dli"] - raw_summary["daily_dli_summary"]
            discrepancies = raw_summary[raw_summary["dli_raw_summary_diff"].abs() > 0.15]
            for row in discrepancies.itertuples(index=False):
                q_rows.append(
                    {
                        "issue_type": "raw_daily_summary_dli_discrepancy",
                        "date": row.date,
                        "replicate": getattr(row, "replicate", ""),
                        "experiment": row.experiment,
                        "details": f"raw={row.daily_dli:.3f}; summary={row.daily_dli_summary:.3f}",
                    }
                )
    missing_rows = merged[merged["daily_dli"].isna()]
    for row in missing_rows.itertuples(index=False):
        q_rows.append(
            {
                "issue_type": "missing_ppfd_after_fill",
                "date": row.date,
                "replicate": row.replicate,
                "experiment": row.experiment,
                "details": "daily_dli remains missing",
            }
        )
    return (
        merged,
        pd.DataFrame(imputation_rows, columns=IMPUTATION_LOG_COLUMNS),
        pd.DataFrame(q_rows, columns=QUALITY_REPORT_COLUMNS),
    )


def parse_cost_workbook(path: Path | None) -> pd.DataFrame:
    if path is None or not path.exists():
        return pd.DataFrame()
    if path.suffix.lower() == ".csv":
        wide = pd.read_csv(path)
    else:
        wide = pd.read_excel(path, sheet_name=0, header=1, usecols="A:J")
    if "date" not in wide.columns:
        return pd.DataFrame()
    wide["date"] = pd.to_datetime(wide["date"], errors="coerce")
    wide = wide[wide["date"].notna()].copy()
    mapping = {
        "prediction_cost": "Prediction based",
        "heuristic_cost": "Heuristic based",
        "always_on_cost": "Always on",
        "always off": "Always off",
        "peak_alpha02_430": "Peak start at 4:30 AM",
        "peak_alpha02_11": "Peak start at 11:00 AM",
    }
    rows: list[dict[str, Any]] = []
    for col, experiment in mapping.items():
        if col not in wide.columns:
            continue
        for row in wide[["date", col]].to_dict("records"):
            date = pd.Timestamp(row["date"])
            replicate = assign_replicate(date)
            if replicate is None:
                continue
            rows.append(
                {
                    "date": date.date().isoformat(),
                    "replicate": replicate,
                    "replicate_day": replicate_day(date, replicate),
                    "experiment": experiment,
                    "daily_electricity_cost": pd.to_numeric(pd.Series([row[col]]), errors="coerce").iloc[0],
                    "cost_units": "USD_per_m2",
                    "cost_source_file": str(path),
                }
            )
    cost = pd.DataFrame(rows)
    if cost.empty:
        return cost
    cost = cost.sort_values(["replicate", "experiment", "date"])
    cost["cumulative_electricity_cost"] = cost.groupby(["replicate", "experiment"])["daily_electricity_cost"].cumsum()
    return cost


def load_growth(path: Path | None) -> pd.DataFrame:
    if path is None or not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date.astype(str)
    df["experiment"] = df["experiment"].map(normalize_experiment)
    df["leaf_area_sq_in"] = pd.to_numeric(df.get("mean_leaf_area_sq_in_growth_modeled", df.get("mean_leaf_area_sq_in_plot")), errors="coerce")
    df["leaf_area_sq_cm"] = pd.to_numeric(df.get("mean_leaf_area_sq_cm_growth_modeled", df.get("mean_leaf_area_sq_cm_plot")), errors="coerce")
    df = df.sort_values(["replicate", "experiment", "lettuce_cultivar", "replicate_day"])
    df["growth_rate_sq_in_per_day"] = df.groupby(["replicate", "experiment", "lettuce_cultivar"])["leaf_area_sq_in"].diff()
    df["relative_growth_rate_per_day"] = df["growth_rate_sq_in_per_day"] / df.groupby(["replicate", "experiment", "lettuce_cultivar"])["leaf_area_sq_in"].shift(1)
    df["growth_rate_sq_cm_per_day"] = df.groupby(["replicate", "experiment", "lettuce_cultivar"])["leaf_area_sq_cm"].diff()
    return df


def find_phenotype_sheet(path: Path) -> tuple[str, pd.DataFrame] | None:
    try:
        xls = pd.ExcelFile(path)
    except Exception:
        return None
    best: tuple[str, pd.DataFrame] | None = None
    best_score = -1
    for sheet in xls.sheet_names:
        try:
            df = pd.read_excel(path, sheet_name=sheet)
        except Exception:
            continue
        norm = {normalize_key(c): c for c in df.columns}
        score = sum(key in norm for key in ["rep", "treatment", "cultivar", "dry_mass_g"])
        if score > best_score:
            best = (sheet, df)
            best_score = score
    return best if best_score >= 3 else None


def load_phenotype(path: Path | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    if path is None or not path.exists():
        return pd.DataFrame(), pd.DataFrame()
    found = find_phenotype_sheet(path)
    if found is None:
        return pd.DataFrame(), pd.DataFrame()
    sheet, raw = found
    rename: dict[Any, str] = {}
    for col in raw.columns:
        key = normalize_key(col)
        if key == "rep":
            rename[col] = "rep_raw"
        elif key == "treatment":
            rename[col] = "treatment_raw"
        elif key == "cultivar":
            rename[col] = "lettuce_cultivar"
        elif key == "plant":
            rename[col] = "plant_number"
        elif key == "plant_#":
            rename[col] = "plant_number"
        elif key == "harvest_data":
            rename[col] = "harvest_date"
        elif col in PHENOTYPE_METRICS:
            rename[col] = PHENOTYPE_METRICS[col]
    df = raw.rename(columns=rename).copy()
    if not {"rep_raw", "treatment_raw", "lettuce_cultivar"}.issubset(df.columns):
        return pd.DataFrame(), pd.DataFrame()
    df["replicate"] = df["rep_raw"].astype(str).str.extract(r"(\d+)").astype(float).astype("Int64")
    df["experiment"] = df["treatment_raw"].map(normalize_experiment)
    df["lettuce_cultivar"] = df["lettuce_cultivar"].astype(str).str.strip()
    if "harvest_date" in df.columns:
        df["harvest_date"] = pd.to_datetime(df["harvest_date"], errors="coerce").dt.date.astype(str)
    df["phenotype_source_file"] = str(path)
    df["phenotype_source_sheet"] = sheet
    metric_cols = [v for v in PHENOTYPE_METRICS.values() if v in df.columns]
    for col in metric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[df["replicate"].notna() & df["experiment"].isin(EXPERIMENTS)].copy()
    summary = (
        df.groupby(["replicate", "experiment", "lettuce_cultivar"], dropna=False)
        .agg(
            phenotype_n=("dry_mass_g", "count") if "dry_mass_g" in df.columns else ("experiment", "size"),
            harvest_date=("harvest_date", "max") if "harvest_date" in df.columns else ("experiment", "size"),
            **{f"mean_{col}": (col, "mean") for col in metric_cols},
            **{f"std_{col}": (col, "std") for col in metric_cols},
        )
        .reset_index()
    )
    return df, summary


def merge_master(
    ppfd: pd.DataFrame,
    growth: pd.DataFrame,
    cost: pd.DataFrame,
) -> pd.DataFrame:
    merged = growth.merge(
        ppfd,
        on=["date", "replicate", "replicate_day", "experiment"],
        how="left",
        suffixes=("", "_ppfd"),
    )
    if "daily_electricity_cost" in merged.columns and "cumulative_electricity_cost" in merged.columns:
        return merged
    if not cost.empty:
        merged = merged.merge(
            cost,
            on=["date", "replicate", "replicate_day", "experiment"],
            how="left",
        )
    else:
        merged["daily_electricity_cost"] = np.nan
        merged["cumulative_electricity_cost"] = np.nan
    return merged


def build_modeling_dataset(master: pd.DataFrame, phenotype_summary: pd.DataFrame) -> pd.DataFrame:
    if master.empty or phenotype_summary.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    master_dt = master.copy()
    master_dt["date_dt"] = pd.to_datetime(master_dt["date"], errors="coerce")
    for pheno in phenotype_summary.itertuples(index=False):
        subset = master_dt[
            (master_dt["replicate"] == int(pheno.replicate))
            & (master_dt["experiment"] == str(pheno.experiment))
            & (master_dt["lettuce_cultivar"] == str(pheno.lettuce_cultivar))
        ].copy()
        if subset.empty:
            continue
        harvest_date = pd.to_datetime(getattr(pheno, "harvest_date", pd.NaT), errors="coerce")
        if pd.isna(harvest_date):
            chosen = subset.sort_values("date_dt").iloc[-1]
            offset = np.nan
        else:
            subset["days_from_harvest_date"] = (subset["date_dt"] - harvest_date).abs().dt.days
            chosen = subset.sort_values(["days_from_harvest_date", "date_dt"]).iloc[0]
            offset = int(chosen["days_from_harvest_date"])
        row = chosen.to_dict()
        for col in phenotype_summary.columns:
            row[col] = getattr(pheno, col)
        row["image_growth_date"] = chosen["date"]
        row["days_from_harvest_date"] = offset
        row["cost_per_g_dry_mass"] = safe_div(row.get("cumulative_electricity_cost"), row.get("mean_dry_mass_g"))
        row["dry_mass_per_dollar"] = safe_div(row.get("mean_dry_mass_g"), row.get("cumulative_electricity_cost"))
        row["leaf_area_per_dollar"] = safe_div(row.get("leaf_area_sq_cm"), row.get("cumulative_electricity_cost"))
        row["dli_per_dollar"] = safe_div(row.get("cumulative_dli"), row.get("cumulative_electricity_cost"))
        row["biomass_per_cumulative_dli"] = safe_div(row.get("mean_dry_mass_g"), row.get("cumulative_dli"))
        row["biomass_per_kwh"] = safe_div(row.get("mean_dry_mass_g"), row.get("daily_led_energy_kwh_raw"))
        rows.append(row)
    return pd.DataFrame(rows)


def safe_div(a: Any, b: Any) -> float:
    try:
        if pd.isna(a) or pd.isna(b) or float(b) == 0:
            return np.nan
        return float(a) / float(b)
    except Exception:
        return np.nan


def mean_ci(series: pd.Series) -> tuple[float, float, float]:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return np.nan, np.nan, np.nan
    mean = float(values.mean())
    if len(values) < 2:
        return mean, np.nan, np.nan
    se = values.std(ddof=1) / math.sqrt(len(values))
    tcrit = stats.t.ppf(0.975, len(values) - 1) if stats is not None else 1.96
    return mean, mean - tcrit * se, mean + tcrit * se


def summarize_outputs(master: pd.DataFrame, modeling: pd.DataFrame, ppfd: pd.DataFrame, growth: pd.DataFrame) -> dict[str, pd.DataFrame]:
    summaries: dict[str, pd.DataFrame] = {}
    if not modeling.empty:
        agg = (
            modeling.groupby(["experiment", "lettuce_cultivar"], dropna=False)
            .agg(
                n=("mean_dry_mass_g", "count"),
                mean_final_leaf_area_cm2=("leaf_area_sq_cm", "mean"),
                std_final_leaf_area_cm2=("leaf_area_sq_cm", "std"),
                mean_dry_mass_g=("mean_dry_mass_g", "mean"),
                std_dry_mass_g=("mean_dry_mass_g", "std"),
                mean_fresh_mass_g=("mean_fresh_mass_g", "mean") if "mean_fresh_mass_g" in modeling.columns else ("experiment", "size"),
                mean_cumulative_dli=("cumulative_dli", "mean"),
                mean_total_cost=("cumulative_electricity_cost", "mean"),
                mean_cost_per_g_dry=("cost_per_g_dry_mass", "mean"),
                mean_dry_mass_per_dollar=("dry_mass_per_dollar", "mean"),
            )
            .reset_index()
        )
        summaries["treatment_summary"] = agg
        summaries["dry_mass_summary"] = modeling[
            [
                "replicate",
                "experiment",
                "lettuce_cultivar",
                "mean_dry_mass_g",
                "mean_fresh_mass_g",
                "leaf_area_sq_cm",
                "cumulative_dli",
                "cumulative_electricity_cost",
            ]
        ].copy()
        summaries["cost_efficiency_summary"] = modeling[
            [
                "replicate",
                "experiment",
                "lettuce_cultivar",
                "cost_per_g_dry_mass",
                "dry_mass_per_dollar",
                "leaf_area_per_dollar",
                "dli_per_dollar",
                "biomass_per_cumulative_dli",
                "biomass_per_kwh",
            ]
        ].copy()
        summaries["replicate_summary"] = (
            modeling.groupby(["replicate", "experiment"], dropna=False)
            .agg(
                mean_dry_mass_g=("mean_dry_mass_g", "mean"),
                mean_leaf_area_cm2=("leaf_area_sq_cm", "mean"),
                cumulative_dli=("cumulative_dli", "mean"),
                cumulative_cost=("cumulative_electricity_cost", "mean"),
                dry_mass_per_dollar=("dry_mass_per_dollar", "mean"),
            )
            .reset_index()
        )
    summaries["ppfd_dli_summary"] = (
        ppfd.groupby(["replicate", "experiment"], dropna=False)
        .agg(
            days=("date", "count"),
            mean_daily_dli=("daily_dli", "mean"),
            std_daily_dli=("daily_dli", "std"),
            mean_ppfd=("mean_ppfd", "mean"),
            cumulative_dli=("daily_dli", "sum"),
            mean_fraction_cap=("fraction_time_at_ppfd_cap", "mean"),
            mean_lights_off_fraction=("fraction_time_lights_off", "mean"),
            dli_alert_days=("dli_alert_flag", "sum"),
        )
        .reset_index()
    )
    summaries["growth_summary"] = (
        growth.groupby(["replicate", "experiment", "lettuce_cultivar"], dropna=False)
        .agg(
            initial_leaf_area_cm2=("leaf_area_sq_cm", "first"),
            final_leaf_area_cm2=("leaf_area_sq_cm", "last"),
            mean_growth_rate_cm2_day=("growth_rate_sq_cm_per_day", "mean"),
            max_leaf_area_cm2=("leaf_area_sq_cm", "max"),
        )
        .reset_index()
    )
    return summaries


def run_statistical_tests(modeling: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics = [
        "mean_dry_mass_g",
        "leaf_area_sq_cm",
        "cumulative_dli",
        "cumulative_electricity_cost",
        "dry_mass_per_dollar",
        "cost_per_g_dry_mass",
    ]
    test_rows: list[dict[str, Any]] = []
    tukey_rows: list[dict[str, Any]] = []
    if modeling.empty:
        return pd.DataFrame(), pd.DataFrame()
    for metric in metrics:
        if metric not in modeling.columns:
            continue
        data = modeling[["experiment", metric]].dropna()
        groups = [g[metric].to_numpy() for _, g in data.groupby("experiment") if len(g) >= 2]
        if len(groups) >= 2 and stats is not None:
            f_stat, f_p = stats.f_oneway(*groups)
            h_stat, h_p = stats.kruskal(*groups)
            grand_mean = data[metric].mean()
            ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
            ss_total = ((data[metric] - grand_mean) ** 2).sum()
            eta_sq = ss_between / ss_total if ss_total else np.nan
        else:
            f_stat = f_p = h_stat = h_p = eta_sq = np.nan
        test_rows.append(
            {
                "metric": metric,
                "n": len(data),
                "anova_f": f_stat,
                "anova_p": f_p,
                "kruskal_h": h_stat,
                "kruskal_p": h_p,
                "eta_squared": eta_sq,
            }
        )
        if pairwise_tukeyhsd is not None and data["experiment"].nunique() >= 2:
            try:
                tukey = pairwise_tukeyhsd(data[metric], data["experiment"])
                table = pd.DataFrame(tukey.summary().data[1:], columns=tukey.summary().data[0])
                table["metric"] = metric
                tukey_rows.extend(table.to_dict("records"))
            except Exception:
                pass
    return pd.DataFrame(test_rows), pd.DataFrame(tukey_rows)


def run_models(modeling: pd.DataFrame, output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if modeling.empty or Ridge is None:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    feature_cols = [
        "replicate_day",
        "cumulative_dli",
        "daily_dli",
        "mean_ppfd",
        "max_ppfd",
        "fraction_time_at_ppfd_cap",
        "photoperiod_duration_hours",
        "cumulative_electricity_cost",
        "experiment",
        "lettuce_cultivar",
    ]
    feature_cols = [c for c in feature_cols if c in modeling.columns]
    numeric_features = [c for c in feature_cols if pd.api.types.is_numeric_dtype(modeling[c])]
    categorical_features = [c for c in feature_cols if c not in numeric_features]
    outcomes = [c for c in ["mean_dry_mass_g", "mean_fresh_mass_g", "leaf_area_sq_cm"] if c in modeling.columns]
    results: list[dict[str, Any]] = []
    preds: list[pd.DataFrame] = []
    coefs: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    for outcome in outcomes:
        selected_cols = list(dict.fromkeys(feature_cols + [outcome, "replicate", "experiment", "lettuce_cultivar"]))
        data = modeling[selected_cols].dropna(subset=[outcome]).copy()
        if len(data) < 6:
            continue
        x = data[feature_cols]
        y = data[outcome]
        groups = data["replicate"]
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_features),
                ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical_features),
            ]
        )
        model = Pipeline([("preprocess", preprocessor), ("model", Ridge(alpha=1.0))])
        logo = LeaveOneGroupOut()
        observed: list[float] = []
        predicted: list[float] = []
        fold_labels: list[int] = []
        for train_idx, test_idx in logo.split(x, y, groups):
            model.fit(x.iloc[train_idx], y.iloc[train_idx])
            y_pred = model.predict(x.iloc[test_idx])
            observed.extend(y.iloc[test_idx].to_list())
            predicted.extend(y_pred.tolist())
            fold_labels.extend(groups.iloc[test_idx].astype(int).to_list())
        rmse = math.sqrt(mean_squared_error(observed, predicted))
        mae = mean_absolute_error(observed, predicted)
        r2 = r2_score(observed, predicted) if len(set(observed)) > 1 else np.nan
        results.append({"model": "ridge_leave_one_replicate_out", "outcome": outcome, "n": len(data), "r2": r2, "rmse": rmse, "mae": mae})
        pred_df = data[["replicate", "experiment", "lettuce_cultivar"]].copy()
        pred_df["outcome"] = outcome
        pred_df["observed"] = observed
        pred_df["predicted"] = predicted
        pred_df["residual"] = pred_df["observed"] - pred_df["predicted"]
        pred_df["test_replicate"] = fold_labels
        preds.append(pred_df)

        model.fit(x, y)
        feature_names: list[str] = []
        if numeric_features:
            feature_names.extend(numeric_features)
        if categorical_features:
            ohe = model.named_steps["preprocess"].named_transformers_["cat"].named_steps["onehot"]
            feature_names.extend(ohe.get_feature_names_out(categorical_features).tolist())
        coef_values = model.named_steps["model"].coef_
        for name, value in zip(feature_names, coef_values):
            coefs.append({"model": "ridge", "outcome": outcome, "feature": name, "coefficient": value})
        diagnostics.append({"outcome": outcome, "mean_residual": float(np.mean(np.array(observed) - np.array(predicted))), "std_residual": float(np.std(np.array(observed) - np.array(predicted), ddof=1))})

        if RandomForestRegressor is not None and len(data) >= 12:
            rf = Pipeline(
                [
                    ("preprocess", preprocessor),
                    ("model", RandomForestRegressor(n_estimators=200, random_state=7, min_samples_leaf=2)),
                ]
            )
            rf.fit(x, y)
            importances = rf.named_steps["model"].feature_importances_
            for name, value in zip(feature_names, importances):
                coefs.append({"model": "random_forest", "outcome": outcome, "feature": name, "feature_importance": value})

    pred_all = pd.concat(preds, ignore_index=True) if preds else pd.DataFrame()
    return pd.DataFrame(results), pd.DataFrame(coefs), pd.DataFrame(diagnostics), pred_all


def dynamic_dli_analysis(master: pd.DataFrame, modeling: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for replicate in sorted(master["replicate"].dropna().unique()):
        for cultivar in sorted(master["lettuce_cultivar"].dropna().unique()):
            pred = master[(master["replicate"] == replicate) & (master["lettuce_cultivar"] == cultivar) & (master["experiment"] == "Prediction based")]
            off = master[(master["replicate"] == replicate) & (master["lettuce_cultivar"] == cultivar) & (master["experiment"] == "Always off")]
            pair = pred.merge(off, on=["date", "replicate", "replicate_day", "lettuce_cultivar"], suffixes=("_prediction", "_always_off"))
            if pair.empty:
                continue
            early = pair[pair["replicate_day"] <= 10]
            transition = pair[pair["leaf_area_sq_cm_prediction"] > pair["leaf_area_sq_cm_always_off"] * 1.1]
            rows.append(
                {
                    "replicate": replicate,
                    "lettuce_cultivar": cultivar,
                    "early_days_compared": len(early),
                    "early_prediction_leaf_area_cm2": early["leaf_area_sq_cm_prediction"].mean(),
                    "early_always_off_leaf_area_cm2": early["leaf_area_sq_cm_always_off"].mean(),
                    "early_relative_difference_prediction_vs_off": safe_div(
                        early["leaf_area_sq_cm_prediction"].mean() - early["leaf_area_sq_cm_always_off"].mean(),
                        early["leaf_area_sq_cm_always_off"].mean(),
                    ),
                    "transition_day_prediction_10pct_above_off": int(transition["replicate_day"].iloc[0]) if not transition.empty else np.nan,
                    "prediction_cumulative_cost_final": pred["cumulative_electricity_cost"].dropna().iloc[-1] if pred["cumulative_electricity_cost"].notna().any() else np.nan,
                    "always_off_cumulative_cost_final": off["cumulative_electricity_cost"].dropna().iloc[-1] if off["cumulative_electricity_cost"].notna().any() else np.nan,
                }
            )
    return pd.DataFrame(rows)


def save_df(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def save_figure(fig: plt.Figure, path_base: Path) -> None:
    path_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path_base.with_suffix(".png"), dpi=220)
    fig.savefig(path_base.with_suffix(".svg"))
    plt.close(fig)


def plot_line(df: pd.DataFrame, x: str, y: str, group: str, title: str, ylabel: str, path: Path, hue_order: Iterable[str] = EXPERIMENTS) -> None:
    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    for key in hue_order:
        part = df[df[group] == key].sort_values(x)
        if part.empty:
            continue
        ax.plot(part[x], part[y], marker="o", linewidth=2, label=EXPERIMENT_LABELS_SHORT.get(key, key))
    ax.set_title(title)
    ax.set_xlabel(x.replace("_", " ").title())
    ax.set_ylabel(ylabel)
    ax.grid(True, color="#dddddd")
    ax.legend(loc="best", frameon=True)
    save_figure(fig, path)


def create_figures(master: pd.DataFrame, ppfd: pd.DataFrame, modeling: pd.DataFrame, model_predictions: pd.DataFrame, dynamic: pd.DataFrame, output_dir: Path) -> None:
    fig_dir = output_dir / "figures"
    # Replicate 1 has one more day than replicate 2. For the cross-replicate
    # treatment growth figure, keep only replicate days that are represented in
    # every replicate so the plotted line does not show an artificial final-day
    # composition change.
    expected_replicates = master["replicate"].nunique()
    growth_mean = (
        master.groupby(["replicate_day", "experiment"], as_index=False)
        .agg(leaf_area_sq_cm=("leaf_area_sq_cm", "mean"), replicate_count=("replicate", "nunique"))
        .query("replicate_count == @expected_replicates")
        .drop(columns=["replicate_count"])
    )
    plot_line(growth_mean, "replicate_day", "leaf_area_sq_cm", "experiment", "Growth curves by treatment", "Mean leaf area (cm2)", fig_dir / "growth_curves_by_treatment")
    plot_line(growth_mean, "replicate_day", "leaf_area_sq_cm", "experiment", "Mean leaf area over time by treatment", "Mean leaf area (cm2)", fig_dir / "mean_leaf_area_over_time_by_treatment")

    ppfd_mean = ppfd.groupby(["replicate_day", "experiment"], as_index=False).agg(daily_dli=("daily_dli", "mean"), cumulative_dli=("cumulative_dli", "mean"), mean_ppfd=("mean_ppfd", "mean"), daily_electricity_cost=("daily_electricity_cost", "mean"))
    plot_line(ppfd_mean, "replicate_day", "daily_dli", "experiment", "Daily DLI by treatment", "Daily DLI", fig_dir / "daily_dli_by_treatment")
    plot_line(ppfd_mean, "replicate_day", "cumulative_dli", "experiment", "Cumulative DLI by treatment", "Cumulative DLI", fig_dir / "cumulative_dli_by_treatment")
    plot_line(ppfd_mean, "replicate_day", "mean_ppfd", "experiment", "Daily mean PPFD by treatment", "Mean PPFD", fig_dir / "daily_mean_ppfd_by_treatment")
    plot_line(ppfd_mean, "replicate_day", "daily_electricity_cost", "experiment", "Electricity cost by treatment", "Daily electricity cost (USD/m2)", fig_dir / "electricity_cost_by_treatment")

    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    data = [ppfd.loc[ppfd["experiment"] == exp, "mean_ppfd"].dropna() for exp in EXPERIMENTS]
    ax.boxplot(data, tick_labels=[EXPERIMENT_LABELS_SHORT[e] for e in EXPERIMENTS], showfliers=False)
    ax.set_title("PPFD distribution by treatment")
    ax.set_ylabel("Daily mean PPFD")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(True, axis="y", color="#dddddd")
    save_figure(fig, fig_dir / "ppfd_distribution_by_treatment")

    if not modeling.empty:
        final_metric = modeling.groupby("experiment", as_index=False).agg(mean_dry_mass_g=("mean_dry_mass_g", "mean"), dry_mass_per_dollar=("dry_mass_per_dollar", "mean"))
        fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
        ax.bar(final_metric["experiment"].map(EXPERIMENT_LABELS_SHORT), final_metric["dry_mass_per_dollar"])
        ax.set_title("Cost efficiency by treatment")
        ax.set_ylabel("Dry mass per dollar")
        ax.tick_params(axis="x", rotation=30)
        save_figure(fig, fig_dir / "cost_efficiency_by_treatment")

        fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
        ax.bar(final_metric["experiment"].map(EXPERIMENT_LABELS_SHORT), final_metric["mean_dry_mass_g"])
        ax.set_title("Final dry mass by treatment")
        ax.set_ylabel("Dry mass (g)")
        ax.tick_params(axis="x", rotation=30)
        save_figure(fig, fig_dir / "final_dry_mass_by_treatment")

        for xcol, ycol, name, xlabel, ylabel in [
            ("cumulative_dli", "mean_dry_mass_g", "dry_mass_vs_cumulative_dli", "Cumulative DLI", "Dry mass (g)"),
            ("cumulative_dli", "leaf_area_sq_cm", "mean_leaf_area_vs_cumulative_dli", "Cumulative DLI", "Mean leaf area (cm2)"),
            ("cumulative_electricity_cost", "mean_dry_mass_g", "dry_mass_vs_electricity_cost", "Electricity cost (USD/m2)", "Dry mass (g)"),
        ]:
            fig, ax = plt.subplots(figsize=(7.5, 5.5), constrained_layout=True)
            for exp in EXPERIMENTS:
                part = modeling[modeling["experiment"] == exp]
                if not part.empty:
                    ax.scatter(part[xcol], part[ycol], label=EXPERIMENT_LABELS_SHORT[exp], alpha=0.8)
            ax.set_title(name.replace("_", " ").title())
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.grid(True, color="#dddddd")
            ax.legend(loc="best", frameon=True)
            save_figure(fig, fig_dir / name)

    if not model_predictions.empty:
        dry = model_predictions[model_predictions["outcome"] == "mean_dry_mass_g"]
        if not dry.empty:
            fig, ax = plt.subplots(figsize=(6.5, 6), constrained_layout=True)
            ax.scatter(dry["observed"], dry["predicted"], alpha=0.8)
            lo = min(dry["observed"].min(), dry["predicted"].min())
            hi = max(dry["observed"].max(), dry["predicted"].max())
            ax.plot([lo, hi], [lo, hi], color="black", linestyle="--")
            ax.set_title("Predicted vs observed dry mass")
            ax.set_xlabel("Observed dry mass (g)")
            ax.set_ylabel("Predicted dry mass (g)")
            ax.grid(True, color="#dddddd")
            save_figure(fig, fig_dir / "predicted_vs_observed_growth_model")

    if not dynamic.empty:
        fig, ax = plt.subplots(figsize=(8, 5.5), constrained_layout=True)
        ax.scatter(dynamic["transition_day_prediction_10pct_above_off"], dynamic["early_relative_difference_prediction_vs_off"], alpha=0.8)
        ax.axhline(0, color="black", linewidth=1)
        ax.set_title("Dynamic DLI hypothesis: early Prediction vs Always Off")
        ax.set_xlabel("Transition day: Prediction > Always Off by 10%")
        ax.set_ylabel("Early relative leaf-area difference")
        ax.grid(True, color="#dddddd")
        save_figure(fig, fig_dir / "dynamic_dli_hypothesis")


def write_excel_tables(output_path: Path, tables: dict[str, pd.DataFrame]) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "README"
    ws.append(["Experiment 1 paper-ready key tables"])
    ws.append(["Generated by run_experiment1_growth_ppfd_cost_analysis.py"])
    for name, df in tables.items():
        sheet_name = re.sub(r"[^A-Za-z0-9_]+", "_", name)[:31]
        ws = wb.create_sheet(sheet_name)
        for row in dataframe_to_rows(df, index=False, header=True):
            ws.append(row)
        for cell in ws[1]:
            cell.font = Font(bold=True)
            cell.fill = PatternFill("solid", fgColor="D9EAD3")
        ws.freeze_panes = "A2"
        for col in ws.columns:
            max_len = max(len(str(cell.value)) if cell.value is not None else 0 for cell in col)
            ws.column_dimensions[col[0].column_letter].width = min(max(max_len + 2, 10), 36)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(output_path)


def write_reports(
    output_dir: Path,
    *,
    inventory: pd.DataFrame,
    quality: pd.DataFrame,
    imputation: pd.DataFrame,
    summaries: dict[str, pd.DataFrame],
    stats_tests: pd.DataFrame,
    model_results: pd.DataFrame,
    dynamic: pd.DataFrame,
) -> None:
    dli_summary = summaries.get("ppfd_dli_summary", pd.DataFrame())
    treatment_summary = summaries.get("treatment_summary", pd.DataFrame())
    quality_lines = [
        "# Data Quality Report",
        "",
        f"Files inventoried: {len(inventory)}",
        f"Imputation records: {len(imputation)}",
        f"Quality issues recorded: {len(quality)}",
        "",
        "## Assumptions",
        "",
        f"- Target DLI normalized to {TARGET_DLI}.",
        f"- PPFD cap normalized to {PPFD_CAP}.",
        "- Peak alpha interpreted as 0.2.",
        "- Cost workbook values interpreted as USD per square meter.",
        "- Always Off DLI derived from measured sun PPFD; Always On DLI derived from sun PPFD plus LED cap during photoperiod.",
    ]
    if not quality.empty:
        quality_lines.extend(["", "## Issues", ""])
        for row in quality.head(80).itertuples(index=False):
            quality_lines.append(f"- {row.issue_type}: {getattr(row, 'date', '')} {getattr(row, 'experiment', '')} {getattr(row, 'details', '')}")
    (output_dir / "data_quality_report.md").write_text("\n".join(quality_lines) + "\n", encoding="utf-8")

    model_lines = ["# Model Summary", ""]
    if model_results.empty:
        model_lines.append("Modeling was not run because the modeling dataset or optional dependencies were unavailable.")
    else:
        model_lines.append(model_results.to_markdown(index=False))
        model_lines.extend(["", "Models used leave-one-replicate-out validation to reduce replicate leakage."])
    (output_dir / "model_summary.md").write_text("\n".join(model_lines) + "\n", encoding="utf-8")

    paper_lines = [
        "# Paper-Ready Experiment 1 Results",
        "",
        "## Data Found And Merged",
        "",
        f"- Inventoried {len(inventory)} CSV/Excel files.",
        "- Merged PPFD/DLI logs, daily summaries, cost workbook, image-derived growth data, and harvest phenotype/dry-mass data.",
        "- Created complete daily calendars by replicate and treatment with imputation flags.",
        "",
        "## PPFD/DLI And Cost",
        "",
    ]
    if not dli_summary.empty:
        paper_lines.append(dli_summary.groupby("experiment").agg(mean_daily_dli=("mean_daily_dli", "mean"), cumulative_dli=("cumulative_dli", "mean"), dli_alert_days=("dli_alert_days", "sum")).round(3).to_markdown())
    paper_lines.extend(["", "## Plant Growth, Dry Mass, And Efficiency", ""])
    if not treatment_summary.empty:
        paper_lines.append(treatment_summary.round(3).to_markdown(index=False))
    paper_lines.extend(["", "## Statistical Comparisons", ""])
    if not stats_tests.empty:
        paper_lines.append(stats_tests.round(4).to_markdown(index=False))
    paper_lines.extend(["", "## Dynamic DLI Hypothesis", ""])
    if not dynamic.empty:
        early_mean = dynamic["early_relative_difference_prediction_vs_off"].mean()
        paper_lines.append(
            f"Across cultivar/replicate comparisons, early Prediction leaf area differed from Always Off by {early_mean:.2%} on average."
        )
        paper_lines.append(
            "The current data support exploring dynamic DLI because early growth differences can be small while cumulative cost differs by treatment; later transition days should be refined after manual ROI/cultivar mapping improves."
        )
    paper_lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- Image-derived leaf area still depends on automatic pot detection and default cultivar assignments.",
            "- Some PPFD/DLI values for Always On/Off are derived from sun PPFD and assumptions about LED state rather than direct dedicated logs.",
            "- There are only two biological experiment replicates, so statistical inference should be treated as exploratory.",
        ]
    )
    (output_dir / "paper_ready_results.md").write_text("\n".join(paper_lines) + "\n", encoding="utf-8")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    config = parse_args()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = config.output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    inventory, selected = discover_files(config)
    inventory.to_csv(config.output_dir / "file_inventory.csv", index=False)
    logging.info("Inventoried %s files.", len(inventory))

    raw_ppfd = process_raw_ppfd(inventory, config.root)
    daily_summaries = process_daily_summaries(inventory, config.root)
    master_ppfd, imputation_log, quality_report = fill_ppfd_missing(raw_ppfd, daily_summaries, config.dli_alert_threshold)

    cost = parse_cost_workbook(selected["cost_file"])
    if not cost.empty:
        master_ppfd = master_ppfd.merge(cost[["date", "replicate", "replicate_day", "experiment", "daily_electricity_cost", "cumulative_electricity_cost", "cost_units", "cost_source_file"]], on=["date", "replicate", "replicate_day", "experiment"], how="left")
    else:
        master_ppfd["daily_electricity_cost"] = master_ppfd["daily_electricity_cost_raw"]
        master_ppfd["cumulative_electricity_cost"] = master_ppfd["cumulative_electricity_cost_raw"]
        master_ppfd["cost_units"] = ""

    growth = load_growth(selected["growth_file"])
    phenotype, phenotype_summary = load_phenotype(selected["phenotype_file"])
    master = merge_master(master_ppfd, growth, cost)
    modeling = build_modeling_dataset(master, phenotype_summary)
    summaries = summarize_outputs(master, modeling, master_ppfd, growth)
    stats_tests, tukey = run_statistical_tests(modeling)
    model_results, model_coefficients, model_diagnostics, model_predictions = run_models(modeling, config.output_dir)
    dynamic = dynamic_dli_analysis(master, modeling)

    outputs = {
        "master_daily_ppfd.csv": master_ppfd,
        "master_growth.csv": growth,
        "master_phenotype_dry_mass.csv": phenotype,
        "master_cost.csv": cost,
        "master_growth_ppfd_cost_merged.csv": master,
        "modeling_dataset.csv": modeling,
        "imputation_log.csv": imputation_log,
        "missing_data_report.csv": quality_report,
        "model_results.csv": model_results,
        "model_coefficients_or_feature_importance.csv": model_coefficients,
        "model_diagnostics.csv": model_diagnostics,
        "model_predictions.csv": model_predictions,
        "statistical_tests.csv": stats_tests,
        "tukey_results.csv": tukey,
        "dynamic_dli_summary.csv": dynamic,
    }
    for name, df in outputs.items():
        save_df(df, config.output_dir / name)
    for name, df in summaries.items():
        save_df(df, config.output_dir / f"{name}.csv")

    create_figures(master, master_ppfd, modeling, model_predictions, dynamic, config.output_dir)
    excel_tables = {**summaries, "statistical_tests": stats_tests, "model_results": model_results, "dynamic_dli": dynamic}
    write_excel_tables(config.output_dir / "paper_ready_key_tables.xlsx", excel_tables)
    write_reports(
        config.output_dir,
        inventory=inventory,
        quality=quality_report,
        imputation=imputation_log,
        summaries=summaries,
        stats_tests=stats_tests,
        model_results=model_results,
        dynamic=dynamic,
    )

    print("Experiment 1 analysis complete.")
    print(f"Output directory: {config.output_dir}")
    print(f"Rows: PPFD={len(master_ppfd)}, growth={len(growth)}, phenotype={len(phenotype)}, modeling={len(modeling)}")
    if not model_results.empty:
        print(model_results.to_string(index=False))


if __name__ == "__main__":
    main()
