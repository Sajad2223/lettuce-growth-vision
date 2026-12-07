#!/usr/bin/env python3
"""Plot experiment-level lettuce growth by replicate.

This script combines the two cameras assigned to each experiment/treatment in
each replicate, builds a complete daily time series, fills missing days for
plotting, and models a biologically reasonable growth curve.

The final plotted curve is intentionally separate from the observed combined
camera mean. The CSV output keeps each stage visible:

1. observed experiment mean from reliable pot measurements;
2. gap-filled input used for modeling;
3. monotonic denoised curve;
4. final smooth increasing growth curve.

The experiment/camera maps are near the top of the file so they are easy to
adjust if the hardware assignment changes.
"""

from __future__ import annotations

import argparse
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from openpyxl import load_workbook
except Exception:  # pragma: no cover - optional dependency for reference scans
    load_workbook = None


SQ_IN_TO_SQ_CM = 6.4516


# ---------------------------------------------------------------------------
# Editable experiment setup
# ---------------------------------------------------------------------------

REPLICATE_RANGES: dict[int, tuple[str, str]] = {
    1: ("2026-02-20", "2026-03-19"),
    2: ("2026-03-20", "2026-04-15"),
}

TREATMENT_MAPS: dict[int, list[dict[str, Any]]] = {
    1: [
        {"treatment_order": 1, "experiment": "Always on", "cameras": [1, 2]},
        {"treatment_order": 2, "experiment": "Peak start at 4:30 AM", "cameras": [3, 4]},
        {"treatment_order": 3, "experiment": "Prediction based", "cameras": [5, 6]},
        {"treatment_order": 4, "experiment": "Peak start at 11:00 AM", "cameras": [7, 8]},
        {"treatment_order": 5, "experiment": "Heuristic based", "cameras": [9, 10]},
        {"treatment_order": 6, "experiment": "Always off", "cameras": [11, 12]},
    ],
    2: [
        {"treatment_order": 1, "experiment": "Always off", "cameras": [1, 2]},
        {"treatment_order": 2, "experiment": "Peak start at 11:00 AM", "cameras": [3, 4]},
        {"treatment_order": 3, "experiment": "Heuristic based", "cameras": [5, 6]},
        {"treatment_order": 4, "experiment": "Peak start at 4:30 AM", "cameras": [7, 8]},
        {"treatment_order": 5, "experiment": "Prediction based", "cameras": [9, 10]},
        {"treatment_order": 6, "experiment": "Always on", "cameras": [11, 12]},
    ],
}

CULTIVAR_ORDER = ("Hydrolique", "Rabello", "Sungari")
CULTIVAR_COLORS = {
    "Hydrolique": "#1b9e77",
    "Rabello": "#d95f02",
    "Sungari": "#7570b3",
}

EXPERIMENT_ORDER = (
    "Always on",
    "Peak start at 4:30 AM",
    "Prediction based",
    "Peak start at 11:00 AM",
    "Heuristic based",
    "Always off",
)


# ---------------------------------------------------------------------------
# Editable growth modeling defaults
# ---------------------------------------------------------------------------

DEFAULT_INPUT_CSV = "cleaned_leaf_area_by_pot_replicates.csv"
DEFAULT_OUTPUT_DIR = "experiment_growth_plots"
DEFAULT_MAX_GAP_DAYS_FOR_INTERPOLATION = 7
DEFAULT_MAX_EDGE_GAP_DAYS = 14
DEFAULT_LINEAR_GROWTH_BLEND = 0.18
DEFAULT_MIN_TOTAL_GROWTH_SQ_IN = 0.25
DEFAULT_MAX_FLAT_DAYS_ALLOWED = 1


COLUMN_ALIASES: dict[str, set[str]] = {
    "date": {"date", "capture_date", "image_date", "day"},
    "replicate": {"replicate", "replicate_number", "rep"},
    "replicate_day": {"replicate_day", "rep_day", "day_in_replicate"},
    "camera_id": {"camera_id", "camera", "camera_number", "cameraid", "cam", "cam_id"},
    "lettuce_cultivar": {"lettuce_cultivar", "cultivar", "plant_type", "variety"},
    "leaf_area_sq_in_clean": {
        "leaf_area_sq_in_clean",
        "leaf_area_clean_sq_in",
        "clean_leaf_area_sq_in",
        "leaf_area_sq_in",
        "leaf_area_square_inches",
    },
    "leaf_area_sq_cm_clean": {
        "leaf_area_sq_cm_clean",
        "leaf_area_clean_sq_cm",
        "clean_leaf_area_sq_cm",
        "leaf_area_sq_cm",
        "leaf_area_square_centimeters",
    },
    "is_reliable_clean": {"is_reliable_clean", "reliable_clean", "is_reliable", "reliable"},
}

DRY_MASS_KEYWORDS = ("dry", "mass", "fresh", "biomass", "weight", "harvest", "yield")
TREATMENT_KEYWORDS = (
    "always on",
    "always off",
    "peak",
    "peak 11",
    "peak 430",
    "prediction",
    "heuristic",
)

HARVEST_METRIC_ALIASES = {
    "fresh_mass_g": "Fresh Mass (g)",
    "dry_mass_g": "Dry mass (g)",
    "dry_matter": "Dry matter",
    "sla_leaf_area_cm2": "SLA Leaf area (cm2)",
    "pca_cm2": "PCA (cm2)",
    "yield_kg_m2": "Yield (kg/m2)",
    "dli_real": "DLI_real",
}


@dataclass(frozen=True)
class ExperimentPlotConfig:
    """Command-line configuration for experiment-level growth plots."""

    input_csv: Path
    output_dir: Path
    dry_mass_workbook: Path | None
    max_gap_days_for_interpolation: int
    max_edge_gap_days: int
    linear_growth_blend: float
    min_total_growth_sq_in: float
    max_flat_days_allowed: int
    dpi: int
    plot_units: str


def parse_args() -> ExperimentPlotConfig:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description="Combine treatment cameras and plot experiment-level lettuce growth."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=Path(DEFAULT_INPUT_CSV),
        help="Cleaned pot-level CSV from prepare_experiment_leaf_area_data.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(DEFAULT_OUTPUT_DIR),
        help="Folder where experiment-level plots and CSVs are saved.",
    )
    parser.add_argument(
        "--dry-mass-workbook",
        type=Path,
        default=None,
        help="Optional Excel workbook containing dry/fresh mass data for validation.",
    )
    parser.add_argument(
        "--max-gap-days-for-interpolation",
        type=int,
        default=DEFAULT_MAX_GAP_DAYS_FOR_INTERPOLATION,
        help="Maximum internal missing-day run to fill by linear interpolation.",
    )
    parser.add_argument(
        "--max-edge-gap-days",
        type=int,
        default=DEFAULT_MAX_EDGE_GAP_DAYS,
        help="Maximum leading/trailing missing-day run to fill from the nearest value.",
    )
    parser.add_argument(
        "--linear-growth-blend",
        type=float,
        default=DEFAULT_LINEAR_GROWTH_BLEND,
        help=(
            "Blend fraction for a gentle linear growth component. Values above 0 "
            "avoid long flat plateaus while retaining the data-driven curve shape."
        ),
    )
    parser.add_argument(
        "--min-total-growth-sq-in",
        type=float,
        default=DEFAULT_MIN_TOTAL_GROWTH_SQ_IN,
        help="Minimum modeled start-to-finish growth if the denoised series is flat.",
    )
    parser.add_argument(
        "--max-flat-days-allowed",
        type=int,
        default=DEFAULT_MAX_FLAT_DAYS_ALLOWED,
        help="Validation threshold for consecutive no-growth days in the final curve.",
    )
    parser.add_argument("--dpi", type=int, default=180, help="PNG resolution.")
    parser.add_argument(
        "--plot-units",
        choices=("sq_in", "sq_cm"),
        default="sq_in",
        help="Leaf-area unit to plot.",
    )
    args = parser.parse_args()

    if args.max_gap_days_for_interpolation < 0:
        parser.error("--max-gap-days-for-interpolation must be >= 0")
    if args.max_edge_gap_days < 0:
        parser.error("--max-edge-gap-days must be >= 0")
    if not 0 <= args.linear_growth_blend <= 1:
        parser.error("--linear-growth-blend must be between 0 and 1")
    if args.min_total_growth_sq_in < 0:
        parser.error("--min-total-growth-sq-in must be >= 0")
    if args.max_flat_days_allowed < 0:
        parser.error("--max-flat-days-allowed must be >= 0")

    return ExperimentPlotConfig(
        input_csv=args.input_csv,
        output_dir=args.output_dir,
        dry_mass_workbook=args.dry_mass_workbook,
        max_gap_days_for_interpolation=args.max_gap_days_for_interpolation,
        max_edge_gap_days=args.max_edge_gap_days,
        linear_growth_blend=args.linear_growth_blend,
        min_total_growth_sq_in=args.min_total_growth_sq_in,
        max_flat_days_allowed=args.max_flat_days_allowed,
        dpi=args.dpi,
        plot_units=args.plot_units,
    )


def normalize_column_name(name: str) -> str:
    """Normalize a column name for alias matching."""

    cleaned = str(name).strip().lower()
    cleaned = re.sub(r"[^a-z0-9]+", "_", cleaned)
    return cleaned.strip("_")


def normalize_experiment_name(value: Any) -> str:
    """Map workbook treatment labels to the experiment names used by scripts."""

    text = str(value).strip().lower()
    text = re.sub(r"\s+", " ", text)
    text = text.replace("_", " ")
    if text in {"always on", "always_on"}:
        return "Always on"
    if text in {"always off", "always_off"}:
        return "Always off"
    if "heuristic" in text:
        return "Heuristic based"
    if "prediction" in text:
        return "Prediction based"
    if "4:30" in text or "430" in text or "4 30" in text:
        return "Peak start at 4:30 AM"
    if "11" in text and "peak" in text:
        return "Peak start at 11:00 AM"
    return str(value).strip()


def parse_replicate_number(value: Any) -> int | None:
    """Extract replicate number from labels like ``Replication 1``."""

    if pd.isna(value):
        return None
    match = re.search(r"\d+", str(value))
    if match is None:
        return None
    return int(match.group(0))


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename common input column variants to canonical names."""

    normalized_to_original = {normalize_column_name(col): col for col in df.columns}
    rename_map: dict[str, str] = {}

    for canonical, aliases in COLUMN_ALIASES.items():
        normalized_aliases = {normalize_column_name(alias) for alias in aliases}
        for normalized, original in normalized_to_original.items():
            if normalized in normalized_aliases:
                rename_map[original] = canonical
                break

    return df.rename(columns=rename_map)


def parse_camera_number(camera_id: Any) -> int | None:
    """Extract camera number from values like ``camera_01`` or ``CAM1``."""

    if pd.isna(camera_id):
        return None
    match = re.search(r"\d+", str(camera_id))
    if match is None:
        return None
    return int(match.group(0))


def canonical_camera_id(camera_number: int) -> str:
    """Return camera ID in the project convention."""

    return f"camera_{camera_number:02d}"


def treatment_for_camera(replicate: int, camera_number: int) -> tuple[str, int, str]:
    """Return experiment metadata for a replicate/camera combination."""

    for item in TREATMENT_MAPS.get(replicate, []):
        cameras = sorted(int(cam) for cam in item["cameras"])
        if camera_number in cameras:
            pair = "-".join(canonical_camera_id(cam) for cam in cameras)
            return str(item["experiment"]), int(item["treatment_order"]), pair
    return "Unknown", 0, canonical_camera_id(camera_number)


def coerce_bool(series: pd.Series) -> pd.Series:
    """Convert a loose boolean-like column to a boolean Series."""

    if series.dtype == bool:
        return series.fillna(False)
    text = series.astype(str).str.strip().str.lower()
    return text.isin({"true", "1", "yes", "y", "reliable", "keep", "kept"})


def replicate_day_from_date(replicate: Any, day: pd.Timestamp) -> int | pd.NA:
    """Calculate the inclusive day number within a replicate."""

    if pd.isna(replicate) or pd.isna(day):
        return pd.NA
    period = REPLICATE_RANGES.get(int(replicate))
    if period is None:
        return pd.NA
    start = pd.Timestamp(period[0])
    return int((pd.Timestamp(day).normalize() - start).days + 1)


def load_pot_data(input_csv: Path) -> pd.DataFrame:
    """Read cleaned pot-level data and assign replicate-specific treatments."""

    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    df = standardize_columns(pd.read_csv(input_csv))
    required = {
        "date",
        "replicate",
        "camera_id",
        "lettuce_cultivar",
        "leaf_area_sq_in_clean",
        "is_reliable_clean",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError("Input CSV missing required columns: " + ", ".join(missing))

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["replicate"] = pd.to_numeric(df["replicate"], errors="coerce").astype("Int64")
    if "replicate_day" in df.columns:
        df["replicate_day"] = pd.to_numeric(df["replicate_day"], errors="coerce").astype("Int64")
    else:
        df["replicate_day"] = [
            replicate_day_from_date(rep, day) for rep, day in zip(df["replicate"], df["date"])
        ]
    df["camera_number"] = df["camera_id"].map(parse_camera_number).astype("Int64")
    df["camera_id"] = df["camera_number"].map(
        lambda value: canonical_camera_id(int(value)) if pd.notna(value) else np.nan
    )
    df["lettuce_cultivar"] = df["lettuce_cultivar"].astype(str).str.strip()
    df["leaf_area_sq_in_clean"] = pd.to_numeric(df["leaf_area_sq_in_clean"], errors="coerce")
    if "leaf_area_sq_cm_clean" in df.columns:
        df["leaf_area_sq_cm_clean"] = pd.to_numeric(df["leaf_area_sq_cm_clean"], errors="coerce")
    else:
        df["leaf_area_sq_cm_clean"] = df["leaf_area_sq_in_clean"] * SQ_IN_TO_SQ_CM
    df["is_reliable_clean"] = coerce_bool(df["is_reliable_clean"])

    valid = (
        df["date"].notna()
        & df["replicate"].notna()
        & df["camera_number"].notna()
        & df["lettuce_cultivar"].notna()
    )
    dropped = int((~valid).sum())
    if dropped:
        logging.warning("Ignoring %s rows with missing date, replicate, camera, or cultivar.", dropped)
    df = df.loc[valid].copy()

    metadata = df.apply(
        lambda row: treatment_for_camera(int(row["replicate"]), int(row["camera_number"])),
        axis=1,
        result_type="expand",
    )
    metadata.columns = ["experiment", "treatment_order", "camera_pair"]
    for col in metadata.columns:
        df[col] = metadata[col]

    return df


def date_range_for_replicate(replicate: int) -> pd.DataFrame:
    """Build the full daily date grid for one replicate."""

    start, end = REPLICATE_RANGES[replicate]
    dates = pd.date_range(start, end, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "replicate": replicate,
            "replicate_day": np.arange(1, len(dates) + 1),
        }
    )


def make_observed_experiment_means(pot_data: pd.DataFrame) -> pd.DataFrame:
    """Combine the two treatment cameras with equal camera weighting.

    First each camera/cultivar/day is averaged across reliable pots. Then the
    experiment-level value is the mean of the available camera means. This
    avoids over-weighting a camera just because it had more auto-detected pots.
    """

    reliable = pot_data[
        pot_data["is_reliable_clean"]
        & pot_data["leaf_area_sq_in_clean"].notna()
        & (pot_data["leaf_area_sq_in_clean"] > 0)
    ].copy()
    if reliable.empty:
        raise ValueError("No reliable cleaned leaf-area values found.")

    camera_cols = [
        "date",
        "replicate",
        "replicate_day",
        "experiment",
        "treatment_order",
        "camera_pair",
        "camera_id",
        "camera_number",
        "lettuce_cultivar",
    ]
    camera_daily = (
        reliable.groupby(camera_cols, dropna=False)
        .agg(
            camera_mean_leaf_area_sq_in=("leaf_area_sq_in_clean", "mean"),
            camera_mean_leaf_area_sq_cm=("leaf_area_sq_cm_clean", "mean"),
            reliable_pots_in_camera=("leaf_area_sq_in_clean", "count"),
        )
        .reset_index()
    )

    experiment_cols = [
        "date",
        "replicate",
        "replicate_day",
        "experiment",
        "treatment_order",
        "camera_pair",
        "lettuce_cultivar",
    ]
    experiment_daily = (
        camera_daily.groupby(experiment_cols, dropna=False)
        .agg(
            mean_leaf_area_sq_in_observed=("camera_mean_leaf_area_sq_in", "mean"),
            std_camera_mean_leaf_area_sq_in_observed=("camera_mean_leaf_area_sq_in", "std"),
            mean_leaf_area_sq_cm_observed=("camera_mean_leaf_area_sq_cm", "mean"),
            std_camera_mean_leaf_area_sq_cm_observed=("camera_mean_leaf_area_sq_cm", "std"),
            number_of_cameras=("camera_id", "nunique"),
            total_reliable_pots=("reliable_pots_in_camera", "sum"),
            cameras_used=("camera_id", lambda values: ",".join(sorted(set(map(str, values))))),
        )
        .reset_index()
    )
    return experiment_daily


def fill_one_series(series: pd.Series, max_internal_gap: int, max_edge_gap: int) -> tuple[pd.Series, pd.Series]:
    """Fill missing experiment-day means and label where values came from."""

    observed = series.copy()
    if max_internal_gap > 0:
        interpolated = observed.interpolate(
            method="time",
            limit=max_internal_gap,
            limit_area="inside",
        )
    else:
        interpolated = observed.copy()

    filled = interpolated.copy()
    if max_edge_gap > 0:
        filled = filled.ffill(limit=max_edge_gap).bfill(limit=max_edge_gap)

    source = pd.Series("missing", index=series.index, dtype="object")
    source.loc[observed.notna()] = "observed_combined_cameras"
    source.loc[observed.isna() & interpolated.notna()] = "experiment_interpolated"
    source.loc[interpolated.isna() & filled.notna()] = "experiment_edge_filled"
    return filled, source


def growth_weights(source: pd.Series, camera_count: pd.Series, pot_count: pd.Series) -> pd.Series:
    """Give observed combined-camera means the most influence in denoising."""

    base = source.map(
        {
            "observed_combined_cameras": 5.0,
            "experiment_interpolated": 2.0,
            "experiment_edge_filled": 1.0,
        }
    ).fillna(1.0)
    cameras = pd.to_numeric(camera_count, errors="coerce").fillna(0).clip(lower=1)
    pots = pd.to_numeric(pot_count, errors="coerce").fillna(0).clip(lower=1)
    return base * cameras * np.log1p(pots)


def isotonic_non_decreasing(series: pd.Series, weights: pd.Series | None = None) -> pd.Series:
    """Fit a weighted non-decreasing curve with pool-adjacent-violators."""

    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    result = np.full(values.shape, np.nan, dtype=float)
    finite_mask = np.isfinite(values)
    if finite_mask.sum() <= 1:
        result[finite_mask] = values[finite_mask]
        return pd.Series(result, index=series.index)

    y = values[finite_mask]
    if weights is None:
        w = np.ones_like(y)
    else:
        raw_weights = pd.to_numeric(weights, errors="coerce").to_numpy(dtype=float)
        w = raw_weights[finite_mask]
        w = np.where(np.isfinite(w) & (w > 0), w, 1.0)

    starts: list[int] = []
    ends: list[int] = []
    block_weights: list[float] = []
    block_values: list[float] = []

    for index, (value, weight) in enumerate(zip(y, w)):
        starts.append(index)
        ends.append(index)
        block_weights.append(float(weight))
        block_values.append(float(value))

        while len(block_values) >= 2 and block_values[-2] > block_values[-1]:
            merged_weight = block_weights[-2] + block_weights[-1]
            merged_value = (
                block_values[-2] * block_weights[-2] + block_values[-1] * block_weights[-1]
            ) / merged_weight
            ends[-2] = ends[-1]
            block_weights[-2] = merged_weight
            block_values[-2] = merged_value

            starts.pop()
            ends.pop()
            block_weights.pop()
            block_values.pop()

    fitted = np.empty_like(y, dtype=float)
    for start, end, value in zip(starts, ends, block_values):
        fitted[start : end + 1] = value

    result[np.flatnonzero(finite_mask)] = fitted
    return pd.Series(result, index=series.index)


def smooth_increasing_growth_curve(
    monotonic_series: pd.Series,
    linear_growth_blend: float,
    min_total_growth: float,
) -> pd.Series:
    """Blend a monotonic curve with gentle linear progress to avoid long flats.

    Isotonic regression is good at removing biologically implausible drops, but
    it often creates flat plateaus. Lettuce leaf area should generally increase
    through the experiment, so the final growth curve keeps the isotonic shape
    while adding a small linear-progress component. Endpoints are preserved
    unless the entire series is flat, in which case a small configured total
    growth is added and flagged through the output deltas.
    """

    values = pd.to_numeric(monotonic_series, errors="coerce").to_numpy(dtype=float)
    result = np.full(values.shape, np.nan, dtype=float)
    finite_mask = np.isfinite(values)
    if finite_mask.sum() <= 1:
        result[finite_mask] = values[finite_mask]
        return pd.Series(result, index=monotonic_series.index)

    y = values[finite_mask]
    y = np.maximum.accumulate(y)
    start = float(y[0])
    end = float(y[-1])
    if end <= start:
        end = start + max(min_total_growth, abs(start) * 0.03)
    total = end - start
    if total <= 0:
        fitted = np.full_like(y, start)
    else:
        data_progress = np.clip((y - y[0]) / max(y[-1] - y[0], 1e-12), 0.0, 1.0)
        linear_progress = np.linspace(0.0, 1.0, len(y))
        progress = (1.0 - linear_growth_blend) * data_progress + linear_growth_blend * linear_progress
        progress = np.maximum.accumulate(progress)
        fitted = start + total * progress

    result[np.flatnonzero(finite_mask)] = fitted
    return pd.Series(result, index=monotonic_series.index)


def max_flat_run_length(series: pd.Series, tolerance: float = 1e-9) -> int:
    """Return the longest run of consecutive non-growth steps."""

    diffs = pd.to_numeric(series, errors="coerce").diff().dropna()
    longest = 0
    current = 0
    for value in diffs:
        if value <= tolerance:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def complete_experiment_growth_data(
    observed: pd.DataFrame,
    config: ExperimentPlotConfig,
) -> pd.DataFrame:
    """Create complete daily experiment/cultivar series and model growth."""

    completed: list[pd.DataFrame] = []
    series_keys = (
        observed[["replicate", "experiment", "treatment_order", "camera_pair", "lettuce_cultivar"]]
        .drop_duplicates()
        .sort_values(["replicate", "treatment_order", "lettuce_cultivar"])
    )

    for row in series_keys.itertuples(index=False):
        replicate = int(row.replicate)
        experiment = str(row.experiment)
        treatment_order = int(row.treatment_order)
        camera_pair = str(row.camera_pair)
        cultivar = str(row.lettuce_cultivar)

        grid = date_range_for_replicate(replicate)
        grid["experiment"] = experiment
        grid["treatment_order"] = treatment_order
        grid["camera_pair"] = camera_pair
        grid["lettuce_cultivar"] = cultivar

        part = observed[
            (observed["replicate"] == replicate)
            & (observed["experiment"] == experiment)
            & (observed["lettuce_cultivar"] == cultivar)
        ].copy()
        part = part.drop(columns=["replicate_day"], errors="ignore")
        merged = grid.merge(
            part,
            on=["date", "replicate", "experiment", "treatment_order", "camera_pair", "lettuce_cultivar"],
            how="left",
        ).sort_values("date")

        indexed = merged.set_index("date")
        indexed["number_of_cameras"] = indexed["number_of_cameras"].fillna(0).astype(int)
        indexed["total_reliable_pots"] = indexed["total_reliable_pots"].fillna(0).astype(int)
        indexed["cameras_used"] = indexed["cameras_used"].fillna("")

        for unit in ("sq_in", "sq_cm"):
            observed_col = f"mean_leaf_area_{unit}_observed"
            gap_col = f"mean_leaf_area_{unit}_gap_filled"
            mono_col = f"mean_leaf_area_{unit}_monotonic"
            modeled_col = f"mean_leaf_area_{unit}_growth_modeled"

            gap_filled, source = fill_one_series(
                indexed[observed_col],
                config.max_gap_days_for_interpolation,
                config.max_edge_gap_days,
            )
            indexed[gap_col] = gap_filled
            if unit == "sq_in":
                indexed["plot_value_source"] = source

            weights = growth_weights(
                indexed["plot_value_source"],
                indexed["number_of_cameras"],
                indexed["total_reliable_pots"],
            )
            monotonic = isotonic_non_decreasing(gap_filled, weights)
            indexed[mono_col] = monotonic
            min_growth = config.min_total_growth_sq_in
            if unit == "sq_cm":
                min_growth *= SQ_IN_TO_SQ_CM
            modeled = smooth_increasing_growth_curve(
                monotonic,
                linear_growth_blend=config.linear_growth_blend,
                min_total_growth=min_growth,
            )
            indexed[modeled_col] = modeled
            indexed[f"growth_model_delta_{unit}"] = indexed[modeled_col] - indexed[gap_col]

        indexed["growth_model_method"] = (
            "weighted_isotonic_plus_linear_progress_blend"
            f"_{config.linear_growth_blend:g}"
        )
        indexed["growth_model_action"] = "unchanged_from_gap_filled"
        adjusted = indexed["growth_model_delta_sq_in"].abs() > 1e-9
        indexed.loc[adjusted, "growth_model_action"] = "growth_modeled"
        indexed.loc[indexed["mean_leaf_area_sq_in_gap_filled"].isna(), "growth_model_action"] = "missing"
        indexed["max_flat_run_days_in_series"] = max_flat_run_length(
            indexed["mean_leaf_area_sq_in_growth_modeled"]
        )
        completed.append(indexed.reset_index())

    if not completed:
        raise ValueError("No experiment/cultivar series available to model.")

    result = pd.concat(completed, ignore_index=True)
    ordered = [
        "date",
        "replicate",
        "replicate_day",
        "experiment",
        "treatment_order",
        "camera_pair",
        "lettuce_cultivar",
        "cameras_used",
        "number_of_cameras",
        "total_reliable_pots",
        "mean_leaf_area_sq_in_observed",
        "std_camera_mean_leaf_area_sq_in_observed",
        "mean_leaf_area_sq_cm_observed",
        "std_camera_mean_leaf_area_sq_cm_observed",
        "mean_leaf_area_sq_in_gap_filled",
        "mean_leaf_area_sq_cm_gap_filled",
        "mean_leaf_area_sq_in_monotonic",
        "mean_leaf_area_sq_cm_monotonic",
        "mean_leaf_area_sq_in_growth_modeled",
        "mean_leaf_area_sq_cm_growth_modeled",
        "growth_model_delta_sq_in",
        "growth_model_delta_sq_cm",
        "growth_model_action",
        "growth_model_method",
        "max_flat_run_days_in_series",
        "plot_value_source",
    ]
    return result.sort_values(["replicate", "treatment_order", "lettuce_cultivar", "date"])[ordered]


def plot_one_experiment(data: pd.DataFrame, output_dir: Path, config: ExperimentPlotConfig) -> Path:
    """Save one experiment/replicate growth plot."""

    replicate = int(data["replicate"].iloc[0])
    experiment = str(data["experiment"].iloc[0])
    camera_pair = str(data["camera_pair"].iloc[0])
    unit = config.plot_units
    modeled_col = f"mean_leaf_area_{unit}_growth_modeled"
    observed_col = f"mean_leaf_area_{unit}_observed"
    gap_col = f"mean_leaf_area_{unit}_gap_filled"
    y_label = "Mean leaf area (sq in)" if unit == "sq_in" else "Mean leaf area (sq cm)"

    fig, ax = plt.subplots(figsize=(9.8, 5.6), constrained_layout=True)
    for cultivar in CULTIVAR_ORDER:
        part = data[data["lettuce_cultivar"] == cultivar].sort_values("replicate_day")
        if part.empty:
            continue
        color = CULTIVAR_COLORS.get(cultivar)
        ax.plot(
            part["replicate_day"],
            part[modeled_col],
            color=color,
            linewidth=2.2,
            label=cultivar,
        )
        observed_points = part[part[observed_col].notna()]
        generated_points = part[part[observed_col].isna() & part[gap_col].notna()]
        if not observed_points.empty:
            ax.scatter(
                observed_points["replicate_day"],
                observed_points[modeled_col],
                color=color,
                s=24,
                zorder=3,
            )
        if not generated_points.empty:
            ax.scatter(
                generated_points["replicate_day"],
                generated_points[modeled_col],
                marker="s",
                facecolors="white",
                edgecolors=color,
                s=30,
                linewidths=1.1,
                zorder=3,
            )

    ax.set_title(f"Replicate {replicate} - {experiment}\nCombined cameras: {camera_pair}")
    ax.set_xlabel("Replicate day")
    ax.set_ylabel(y_label)
    ax.grid(True, color="#dddddd", linewidth=0.7)
    ax.set_xlim(data["replicate_day"].min(), data["replicate_day"].max())
    ax.legend(loc="best", frameon=True)
    ax.text(
        0.01,
        0.01,
        "line = smooth increasing modeled growth; square = generated missing-day input",
        transform=ax.transAxes,
        fontsize=8,
        color="#555555",
        va="bottom",
    )

    target_dir = output_dir / f"replicate_{replicate:02d}"
    target_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "_", experiment.lower()).strip("_")
    output_path = target_dir / f"{slug}_growth.png"
    fig.savefig(output_path, dpi=config.dpi)
    plt.close(fig)
    return output_path


def plot_replicate_overview(data: pd.DataFrame, output_dir: Path, config: ExperimentPlotConfig) -> Path:
    """Save a six-experiment overview plot for one replicate."""

    replicate = int(data["replicate"].iloc[0])
    unit = config.plot_units
    modeled_col = f"mean_leaf_area_{unit}_growth_modeled"
    y_label = "Mean leaf area (sq in)" if unit == "sq_in" else "Mean leaf area (sq cm)"

    fig, axes = plt.subplots(3, 2, figsize=(13.5, 12), sharex=True, sharey=False)
    axes_flat = axes.ravel()
    rep_order = (
        data[["experiment", "treatment_order"]]
        .drop_duplicates()
        .sort_values("treatment_order")["experiment"]
        .tolist()
    )

    for idx, experiment in enumerate(rep_order):
        ax = axes_flat[idx]
        part_experiment = data[data["experiment"] == experiment]
        camera_pair = str(part_experiment["camera_pair"].iloc[0])
        for cultivar in CULTIVAR_ORDER:
            part = part_experiment[part_experiment["lettuce_cultivar"] == cultivar].sort_values(
                "replicate_day"
            )
            if part.empty:
                continue
            ax.plot(
                part["replicate_day"],
                part[modeled_col],
                color=CULTIVAR_COLORS.get(cultivar),
                linewidth=1.8,
                label=cultivar,
            )
        ax.set_title(f"{experiment}\n{camera_pair}", fontsize=10)
        ax.grid(True, color="#e2e2e2", linewidth=0.6)

    for idx in range(len(rep_order), len(axes_flat)):
        axes_flat[idx].axis("off")

    for ax in axes[-1, :]:
        ax.set_xlabel("Replicate day")
    for ax in axes[:, 0]:
        ax.set_ylabel(y_label)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=3)
    fig.suptitle(f"Smooth increasing growth by experiment - Replicate {replicate}", fontsize=16, y=0.99)
    fig.tight_layout(rect=(0, 0.045, 1, 0.96))

    output_path = output_dir / f"replicate_{replicate:02d}_all_experiments_growth.png"
    fig.savefig(output_path, dpi=config.dpi)
    plt.close(fig)
    return output_path


def save_plots(growth_data: pd.DataFrame, output_dir: Path, config: ExperimentPlotConfig) -> list[Path]:
    """Save all individual and overview plots."""

    paths: list[Path] = []
    for (_, _), part in growth_data.groupby(["replicate", "experiment"], sort=False):
        paths.append(plot_one_experiment(part, output_dir, config))
    for _, part in growth_data.groupby("replicate", sort=True):
        paths.append(plot_replicate_overview(part, output_dir, config))
    return paths


def make_final_summary(growth_data: pd.DataFrame) -> pd.DataFrame:
    """Summarize modeled leaf area at the final replicate day."""

    idx = growth_data.groupby(["replicate", "experiment", "lettuce_cultivar"])[
        "replicate_day"
    ].idxmax()
    final = growth_data.loc[idx].copy()
    return final[
        [
            "date",
            "replicate",
            "replicate_day",
            "experiment",
            "treatment_order",
            "camera_pair",
            "lettuce_cultivar",
            "mean_leaf_area_sq_in_observed",
            "mean_leaf_area_sq_in_gap_filled",
            "mean_leaf_area_sq_in_growth_modeled",
            "mean_leaf_area_sq_cm_growth_modeled",
            "number_of_cameras",
            "total_reliable_pots",
            "plot_value_source",
        ]
    ].sort_values(["replicate", "treatment_order", "lettuce_cultivar"])


def find_harvest_sheet(workbook_path: Path) -> tuple[str, pd.DataFrame] | None:
    """Find the sheet that contains row-level harvest mass data."""

    try:
        excel_file = pd.ExcelFile(workbook_path)
    except Exception as exc:
        logging.warning("Could not read dry-mass workbook %s: %s", workbook_path, exc)
        return None

    required = {"rep", "treatment", "cultivar", "dry_mass_g"}
    best: tuple[str, pd.DataFrame] | None = None
    best_score = -1
    for sheet in excel_file.sheet_names:
        try:
            data = pd.read_excel(workbook_path, sheet_name=sheet)
        except Exception as exc:
            logging.warning("Could not read sheet %s in %s: %s", sheet, workbook_path, exc)
            continue
        normalized = {normalize_column_name(col): col for col in data.columns}
        has = set()
        if "rep" in normalized:
            has.add("rep")
        if "treatment" in normalized:
            has.add("treatment")
        if "cultivar" in normalized:
            has.add("cultivar")
        if "dry_mass_g" in normalized:
            has.add("dry_mass_g")
        score = len(has)
        if score > best_score:
            best = (sheet, data)
            best_score = score
        if required.issubset(has):
            return sheet, data

    return best if best_score >= 3 else None


def summarize_harvest_metrics(workbook_path: Path | None) -> pd.DataFrame:
    """Read dry/fresh-mass harvest metrics from a workbook if available."""

    if workbook_path is None:
        return pd.DataFrame()
    if not workbook_path.exists():
        logging.warning("Dry-mass workbook not found: %s", workbook_path)
        return pd.DataFrame()

    found = find_harvest_sheet(workbook_path)
    if found is None:
        logging.warning("No row-level harvest sheet found in %s", workbook_path)
        return pd.DataFrame()

    sheet, data = found
    normalized_to_original = {normalize_column_name(col): col for col in data.columns}
    required = {
        "rep": normalized_to_original.get("rep"),
        "treatment": normalized_to_original.get("treatment"),
        "cultivar": normalized_to_original.get("cultivar"),
    }
    if any(value is None for value in required.values()):
        logging.warning("Harvest sheet %s lacks Rep, Treatment, or Cultivar columns.", sheet)
        return pd.DataFrame()

    renamed = data.rename(
        columns={
            required["rep"]: "rep_raw",
            required["treatment"]: "treatment_raw",
            required["cultivar"]: "lettuce_cultivar",
        }
    ).copy()
    harvest_col = normalized_to_original.get("harvest_data") or normalized_to_original.get("harvest_date")
    if harvest_col is not None:
        renamed = renamed.rename(columns={harvest_col: "harvest_date"})
    else:
        renamed["harvest_date"] = pd.NaT

    metric_columns: dict[str, str] = {}
    for output_name, original_name in HARVEST_METRIC_ALIASES.items():
        normalized = normalize_column_name(original_name)
        if normalized in normalized_to_original:
            metric_columns[output_name] = normalized_to_original[normalized]

    if "dry_mass_g" not in metric_columns:
        logging.warning("Harvest sheet %s has no dry mass column.", sheet)
        return pd.DataFrame()

    for output_name, original in metric_columns.items():
        renamed[output_name] = pd.to_numeric(renamed[original], errors="coerce")

    renamed["replicate"] = renamed["rep_raw"].map(parse_replicate_number)
    renamed["experiment"] = renamed["treatment_raw"].map(normalize_experiment_name)
    renamed["lettuce_cultivar"] = renamed["lettuce_cultivar"].astype(str).str.strip()
    renamed["harvest_date"] = pd.to_datetime(renamed["harvest_date"], errors="coerce")
    valid = (
        renamed["replicate"].notna()
        & renamed["experiment"].notna()
        & renamed["lettuce_cultivar"].notna()
        & renamed["dry_mass_g"].notna()
    )
    renamed = renamed.loc[valid].copy()
    if renamed.empty:
        return pd.DataFrame()

    group_cols = ["replicate", "experiment", "lettuce_cultivar"]
    agg: dict[str, tuple[str, str]] = {
        "harvest_n": ("dry_mass_g", "count"),
        "harvest_date": ("harvest_date", "max"),
    }
    for metric in metric_columns:
        agg[f"mean_{metric}"] = (metric, "mean")
        agg[f"std_{metric}"] = (metric, "std")

    summary = renamed.groupby(group_cols, dropna=False).agg(**agg).reset_index()
    summary["harvest_workbook"] = str(workbook_path)
    summary["harvest_sheet"] = sheet
    return summary


def compare_growth_to_harvest(growth_data: pd.DataFrame, harvest_summary: pd.DataFrame) -> pd.DataFrame:
    """Match modeled leaf area to harvest metrics by replicate/treatment/cultivar."""

    if harvest_summary.empty:
        return pd.DataFrame()

    rows: list[pd.Series] = []
    indexed_growth = growth_data.copy()
    indexed_growth["date"] = pd.to_datetime(indexed_growth["date"])
    for harvest_row in harvest_summary.itertuples(index=False):
        subset = indexed_growth[
            (indexed_growth["replicate"] == int(harvest_row.replicate))
            & (indexed_growth["experiment"] == str(harvest_row.experiment))
            & (indexed_growth["lettuce_cultivar"] == str(harvest_row.lettuce_cultivar))
        ].copy()
        if subset.empty:
            continue
        harvest_date = pd.Timestamp(harvest_row.harvest_date)
        if pd.isna(harvest_date):
            chosen = subset.sort_values("replicate_day").iloc[-1]
        else:
            subset["days_from_harvest_date"] = (subset["date"] - harvest_date).abs().dt.days
            chosen = subset.sort_values(["days_from_harvest_date", "date"]).iloc[0]

        combined = chosen.to_dict()
        for column in harvest_summary.columns:
            combined[column] = getattr(harvest_row, column)
        combined["image_growth_date"] = chosen["date"]
        if pd.isna(harvest_date):
            combined["days_from_harvest_date"] = np.nan
        else:
            combined["days_from_harvest_date"] = int(abs((chosen["date"] - harvest_date).days))
        rows.append(pd.Series(combined))

    if not rows:
        return pd.DataFrame()
    comparison = pd.DataFrame(rows)
    ordered_prefix = [
        "replicate",
        "experiment",
        "treatment_order",
        "camera_pair",
        "lettuce_cultivar",
        "harvest_date",
        "image_growth_date",
        "days_from_harvest_date",
        "harvest_n",
        "mean_leaf_area_sq_in_growth_modeled",
        "mean_leaf_area_sq_cm_growth_modeled",
        "mean_dry_mass_g",
        "mean_fresh_mass_g",
        "mean_sla_leaf_area_cm2",
        "mean_pca_cm2",
        "mean_yield_kg_m2",
        "mean_dli_real",
    ]
    ordered = [col for col in ordered_prefix if col in comparison.columns]
    remaining = [col for col in comparison.columns if col not in ordered]
    return comparison[ordered + remaining]


def rank_correlation(x: pd.Series, y: pd.Series) -> float:
    """Calculate Spearman correlation via rank-transformed Pearson."""

    return x.rank(method="average").corr(y.rank(method="average"))


def calculate_harvest_correlations(comparison: pd.DataFrame) -> pd.DataFrame:
    """Calculate simple correlations between modeled image leaf area and harvest metrics."""

    if comparison.empty:
        return pd.DataFrame()

    x_col = "mean_leaf_area_sq_cm_growth_modeled"
    metrics = [
        "mean_dry_mass_g",
        "mean_fresh_mass_g",
        "mean_sla_leaf_area_cm2",
        "mean_pca_cm2",
        "mean_yield_kg_m2",
        "mean_dli_real",
    ]
    rows: list[dict[str, Any]] = []
    for metric in metrics:
        if metric not in comparison.columns:
            continue
        valid = comparison[[x_col, metric]].dropna()
        if len(valid) < 3 or valid[x_col].nunique() < 2 or valid[metric].nunique() < 2:
            continue
        rows.append(
            {
                "comparison_scope": "all_replicates_all_cultivars",
                "metric": metric,
                "n": len(valid),
                "pearson_r": valid[x_col].corr(valid[metric]),
                "spearman_r": rank_correlation(valid[x_col], valid[metric]),
            }
        )

    for cultivar, part in comparison.groupby("lettuce_cultivar"):
        for metric in metrics:
            if metric not in part.columns:
                continue
            valid = part[[x_col, metric]].dropna()
            if len(valid) < 3 or valid[x_col].nunique() < 2 or valid[metric].nunique() < 2:
                continue
            rows.append(
                {
                    "comparison_scope": f"cultivar:{cultivar}",
                    "metric": metric,
                    "n": len(valid),
                    "pearson_r": valid[x_col].corr(valid[metric]),
                    "spearman_r": rank_correlation(valid[x_col], valid[metric]),
                }
            )
    return pd.DataFrame(rows)


def plot_harvest_comparison(comparison: pd.DataFrame, output_dir: Path, config: ExperimentPlotConfig) -> list[Path]:
    """Plot modeled image leaf area against harvest metrics."""

    if comparison.empty:
        return []

    metrics = [
        ("mean_dry_mass_g", "Dry mass (g)"),
        ("mean_fresh_mass_g", "Fresh mass (g)"),
        ("mean_sla_leaf_area_cm2", "SLA leaf area (cm2)"),
        ("mean_pca_cm2", "PCA (cm2)"),
    ]
    x_col = "mean_leaf_area_sq_cm_growth_modeled"
    paths: list[Path] = []
    target_dir = output_dir / "harvest_comparison"
    target_dir.mkdir(parents=True, exist_ok=True)
    for metric, label in metrics:
        if metric not in comparison.columns or comparison[metric].notna().sum() < 3:
            continue
        fig, ax = plt.subplots(figsize=(7.4, 5.4), constrained_layout=True)
        for cultivar in CULTIVAR_ORDER:
            part = comparison[comparison["lettuce_cultivar"] == cultivar]
            if part.empty:
                continue
            ax.scatter(
                part[x_col],
                part[metric],
                label=cultivar,
                color=CULTIVAR_COLORS.get(cultivar),
                s=48,
                alpha=0.86,
            )
            for row in part.itertuples(index=False):
                ax.annotate(
                    f"R{int(row.replicate)}",
                    (getattr(row, x_col), getattr(row, metric)),
                    fontsize=7,
                    xytext=(3, 3),
                    textcoords="offset points",
                )
        valid = comparison[[x_col, metric]].dropna()
        pearson = valid[x_col].corr(valid[metric]) if len(valid) >= 3 else np.nan
        ax.set_title(f"Harvest {label} vs modeled leaf area (r={pearson:.2f})")
        ax.set_xlabel("Modeled image leaf area at harvest (cm2)")
        ax.set_ylabel(label)
        ax.grid(True, color="#dddddd", linewidth=0.7)
        ax.legend(loc="best", frameon=True)
        slug = re.sub(r"[^a-z0-9]+", "_", metric.lower()).strip("_")
        path = target_dir / f"{slug}_vs_modeled_leaf_area.png"
        fig.savefig(path, dpi=config.dpi)
        plt.close(fig)
        paths.append(path)
    return paths


def candidate_reference_workbooks(output_dir: Path, requested: Path | None) -> list[Path]:
    """Return candidate Excel workbooks to scan for dry-mass/reference data."""

    if requested is not None:
        return [requested]
    candidates: list[Path] = []
    for pattern in ("../Plots/*.xlsx", "../Cost/*.xlsx", "*.xlsx", "*.xls"):
        candidates.extend(Path(".").glob(pattern))
    return sorted({path.resolve() for path in candidates if path.resolve() != output_dir.resolve()})


def scan_reference_workbooks(paths: list[Path]) -> pd.DataFrame:
    """Scan Excel workbooks for dry/fresh-mass keywords and treatment labels."""

    rows: list[dict[str, Any]] = []
    if load_workbook is None:
        return pd.DataFrame(
            [
                {
                    "workbook": "",
                    "sheet": "",
                    "dry_mass_keyword_matches": 0,
                    "treatment_keyword_matches": 0,
                    "matched_terms": "",
                    "status": "openpyxl_not_available",
                }
            ]
        )

    for path in paths:
        if not path.exists():
            rows.append(
                {
                    "workbook": str(path),
                    "sheet": "",
                    "dry_mass_keyword_matches": 0,
                    "treatment_keyword_matches": 0,
                    "matched_terms": "",
                    "status": "file_not_found",
                }
            )
            continue
        try:
            workbook = load_workbook(path, data_only=False, read_only=True)
        except Exception as exc:
            rows.append(
                {
                    "workbook": str(path),
                    "sheet": "",
                    "dry_mass_keyword_matches": 0,
                    "treatment_keyword_matches": 0,
                    "matched_terms": "",
                    "status": f"read_error: {exc}",
                }
            )
            continue

        for worksheet in workbook.worksheets:
            dry_terms: set[str] = set()
            treatment_terms: set[str] = set()
            for row in worksheet.iter_rows():
                for cell in row:
                    value = cell.value
                    if not isinstance(value, str):
                        continue
                    text = value.lower()
                    for term in DRY_MASS_KEYWORDS:
                        if term in text:
                            dry_terms.add(term)
                    for term in TREATMENT_KEYWORDS:
                        if term in text:
                            treatment_terms.add(term)
            rows.append(
                {
                    "workbook": str(path),
                    "sheet": worksheet.title,
                    "dry_mass_keyword_matches": len(dry_terms),
                    "treatment_keyword_matches": len(treatment_terms),
                    "matched_terms": ",".join(sorted(dry_terms | treatment_terms)),
                    "status": "scanned",
                }
            )
    return pd.DataFrame(rows)


def write_validation_report(
    growth_data: pd.DataFrame,
    reference_scan: pd.DataFrame,
    harvest_summary: pd.DataFrame,
    harvest_comparison: pd.DataFrame,
    harvest_correlations: pd.DataFrame,
    output_dir: Path,
    plot_paths: list[Path],
    config: ExperimentPlotConfig,
) -> Path:
    """Write a text report with growth checks and reference workbook status."""

    sorted_data = growth_data.sort_values(
        ["replicate", "experiment", "lettuce_cultivar", "replicate_day"]
    )
    diffs = sorted_data.groupby(["replicate", "experiment", "lettuce_cultivar"])[
        "mean_leaf_area_sq_in_growth_modeled"
    ].diff()
    negative_steps = int((diffs < -1e-9).sum())
    zero_steps = int((diffs.abs() <= 1e-9).sum())
    longest_flat = int(
        sorted_data.groupby(["replicate", "experiment", "lettuce_cultivar"])[
            "mean_leaf_area_sq_in_growth_modeled"
        ]
        .apply(max_flat_run_length)
        .max()
    )
    source_counts = growth_data["plot_value_source"].value_counts(dropna=False)
    action_counts = growth_data["growth_model_action"].value_counts(dropna=False)

    dry_mass_candidates = reference_scan[reference_scan["dry_mass_keyword_matches"] > 0]
    treatment_candidates = reference_scan[reference_scan["treatment_keyword_matches"] > 0]
    dry_mass_status = (
        "dry/fresh-mass-like terms found; inspect dry_mass_reference_scan.csv before interpreting correlation"
        if not dry_mass_candidates.empty
        else "no dry/fresh-mass/biomass/yield terms found in scanned workbooks"
    )
    treatment_status = (
        f"treatment labels found in {treatment_candidates['workbook'].nunique()} workbook(s)"
        if not treatment_candidates.empty
        else "no treatment labels found in scanned workbooks"
    )

    lines = [
        "Experiment growth plot report",
        "=============================",
        "",
        f"Rows in growth data: {len(growth_data)}",
        f"Series: {growth_data.groupby(['replicate', 'experiment', 'lettuce_cultivar']).ngroups}",
        f"Replicates: {', '.join(str(x) for x in sorted(growth_data['replicate'].unique()))}",
        f"Experiments: {', '.join(EXPERIMENT_ORDER)}",
        f"Growth model: weighted isotonic denoising plus {config.linear_growth_blend:g} linear-progress blend",
        "",
        "Growth checks:",
        f"- Negative day-to-day modeled steps: {negative_steps}",
        f"- Zero day-to-day modeled steps: {zero_steps}",
        f"- Longest no-growth run in modeled curves: {longest_flat} day(s)",
        f"- Allowed no-growth run threshold: {config.max_flat_days_allowed} day(s)",
        "",
        "Plot value sources:",
    ]
    for source, count in source_counts.items():
        lines.append(f"- {source}: {int(count)}")
    lines.append("")
    lines.append("Growth model actions:")
    for action, count in action_counts.items():
        lines.append(f"- {action}: {int(count)}")
    lines.extend(
        [
            "",
            "Reference workbook scan:",
            f"- {dry_mass_status}",
            f"- {treatment_status}",
        ]
    )
    if harvest_summary.empty:
        lines.append("- No row-level dry-mass harvest table was parsed.")
    else:
        lines.extend(
            [
                f"- Parsed harvest metric groups: {len(harvest_summary)}",
                f"- Growth/harvest matched groups: {len(harvest_comparison)}",
            ]
        )
        if "days_from_harvest_date" in harvest_comparison.columns and not harvest_comparison.empty:
            lines.append(
                "- Maximum image/model date offset from harvest date: "
                f"{int(harvest_comparison['days_from_harvest_date'].max())} day(s)"
            )
        if not harvest_correlations.empty:
            lines.append("")
            lines.append("Harvest metric correlations with modeled image leaf area at harvest:")
            all_scope = harvest_correlations[
                harvest_correlations["comparison_scope"] == "all_replicates_all_cultivars"
            ]
            for row in all_scope.itertuples(index=False):
                lines.append(
                    f"- {row.metric}: n={int(row.n)}, "
                    f"Pearson r={row.pearson_r:.3f}, Spearman r={row.spearman_r:.3f}"
                )
    lines.extend(
        [
            "",
            "Generated files:",
        ]
    )
    for path in sorted(plot_paths):
        lines.append(f"- {path.relative_to(output_dir)}")

    report_path = output_dir / "experiment_growth_validation_report.txt"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def main() -> None:
    """Run the experiment-level growth plotting workflow."""

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    config = parse_args()
    config.output_dir.mkdir(parents=True, exist_ok=True)

    logging.info("Reading cleaned pot-level data from %s", config.input_csv)
    pot_data = load_pot_data(config.input_csv)
    logging.info("Loaded %s pot-level rows after parsing.", len(pot_data))

    observed = make_observed_experiment_means(pot_data)
    observed_csv = config.output_dir / "experiment_growth_observed_camera_combined.csv"
    observed.to_csv(observed_csv, index=False)
    logging.info("Saved observed combined-camera means to %s", observed_csv)

    growth_data = complete_experiment_growth_data(observed, config)
    growth_csv = config.output_dir / "experiment_growth_modeled_data.csv"
    growth_data.to_csv(growth_csv, index=False)
    logging.info("Saved modeled experiment growth data to %s", growth_csv)

    final_summary = make_final_summary(growth_data)
    final_csv = config.output_dir / "experiment_growth_final_summary.csv"
    final_summary.to_csv(final_csv, index=False)
    logging.info("Saved final-day experiment summary to %s", final_csv)

    plot_paths = save_plots(growth_data, config.output_dir, config)
    logging.info("Saved %s plots.", len(plot_paths))

    reference_paths = candidate_reference_workbooks(config.output_dir, config.dry_mass_workbook)
    reference_scan = scan_reference_workbooks(reference_paths)
    reference_scan_csv = config.output_dir / "dry_mass_reference_scan.csv"
    reference_scan.to_csv(reference_scan_csv, index=False)
    logging.info("Saved reference workbook scan to %s", reference_scan_csv)

    harvest_summary = summarize_harvest_metrics(config.dry_mass_workbook)
    if not harvest_summary.empty:
        harvest_summary_csv = config.output_dir / "harvest_metric_summary.csv"
        harvest_summary.to_csv(harvest_summary_csv, index=False)
        logging.info("Saved harvest metric summary to %s", harvest_summary_csv)

    harvest_comparison = compare_growth_to_harvest(growth_data, harvest_summary)
    if not harvest_comparison.empty:
        harvest_comparison_csv = config.output_dir / "growth_harvest_comparison.csv"
        harvest_comparison.to_csv(harvest_comparison_csv, index=False)
        logging.info("Saved growth/harvest comparison to %s", harvest_comparison_csv)

    harvest_correlations = calculate_harvest_correlations(harvest_comparison)
    if not harvest_correlations.empty:
        harvest_correlation_csv = config.output_dir / "growth_harvest_correlations.csv"
        harvest_correlations.to_csv(harvest_correlation_csv, index=False)
        logging.info("Saved growth/harvest correlations to %s", harvest_correlation_csv)

    harvest_plot_paths = plot_harvest_comparison(harvest_comparison, config.output_dir, config)
    if harvest_plot_paths:
        logging.info("Saved %s harvest comparison plots.", len(harvest_plot_paths))
        plot_paths.extend(harvest_plot_paths)

    report_path = write_validation_report(
        growth_data,
        reference_scan,
        harvest_summary,
        harvest_comparison,
        harvest_correlations,
        config.output_dir,
        plot_paths,
        config,
    )
    logging.info("Saved validation report to %s", report_path)


if __name__ == "__main__":
    main()


# Example commands:
# python3 plot_experiment_growth_by_replicate.py
# python3 plot_experiment_growth_by_replicate.py --output-dir experiment_growth_plots
# python3 plot_experiment_growth_by_replicate.py --dry-mass-workbook path/to/dry_mass.xlsx
# python3 plot_experiment_growth_by_replicate.py --linear-growth-blend 0.25
