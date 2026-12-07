#!/usr/bin/env python3
"""Plot camera-level lettuce growth by replicate.

This script reads the cleaned pot-level output from
``prepare_experiment_leaf_area_data.py`` and creates growth plots for each
camera within each replicate. Each plot shows the daily mean leaf area for each
lettuce cultivar in that camera.

Missing camera-day averages are filled for plotting only. By default, the
filled series is then converted to a non-decreasing growth curve with monotonic
regression. The output CSV keeps observed/cleaned means, gap-filled means, and
the final plotted growth curve in separate columns so generated and adjusted
values are transparent.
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

DEFAULT_INPUT_CSV = "cleaned_leaf_area_by_pot_replicates.csv"
DEFAULT_OUTPUT_DIR = "camera_growth_plots"
DEFAULT_MAX_GAP_DAYS_FOR_INTERPOLATION = 5
DEFAULT_MAX_EDGE_GAP_DAYS = 10
DEFAULT_MONOTONIC_METHOD = "isotonic"


COLUMN_ALIASES: dict[str, set[str]] = {
    "date": {"date", "capture_date", "image_date", "day"},
    "replicate": {"replicate", "replicate_number", "rep"},
    "replicate_day": {"replicate_day", "rep_day", "day_in_replicate"},
    "experiment": {"experiment", "treatment", "treatment_name"},
    "treatment_order": {"treatment_order", "treatment_number", "order"},
    "camera_id": {"camera_id", "camera", "camera_number", "cameraid", "cam", "cam_id"},
    "camera_pair": {"camera_pair", "pair"},
    "pot_id": {"pot_id", "pot", "potid", "plant_id", "plant"},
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
    "cleaning_action": {"cleaning_action", "action"},
}


@dataclass(frozen=True)
class PlotConfig:
    """User-adjustable plotting and gap-fill settings."""

    input_csv: Path
    output_dir: Path
    max_gap_days_for_interpolation: int
    max_edge_gap_days: int
    plot_units: str
    dpi: int
    min_reliable_pots_for_observed_mean: int
    enforce_monotonic_growth: bool
    monotonic_method: str


def parse_args() -> PlotConfig:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description="Plot average lettuce growth for each camera and replicate."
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
        help="Folder where plots and plot-ready CSV files are saved.",
    )
    parser.add_argument(
        "--max-gap-days-for-interpolation",
        type=int,
        default=DEFAULT_MAX_GAP_DAYS_FOR_INTERPOLATION,
        help=(
            "Maximum internal missing-day run to fill by linear interpolation "
            "at the camera/cultivar mean level."
        ),
    )
    parser.add_argument(
        "--max-edge-gap-days",
        type=int,
        default=DEFAULT_MAX_EDGE_GAP_DAYS,
        help=(
            "Maximum leading/trailing missing-day run to fill with the nearest "
            "available camera/cultivar mean for plotting."
        ),
    )
    parser.add_argument(
        "--plot-units",
        choices=("sq_in", "sq_cm"),
        default="sq_in",
        help="Leaf-area unit to plot.",
    )
    parser.add_argument("--dpi", type=int, default=180, help="PNG resolution.")
    parser.add_argument(
        "--min-reliable-pots-for-observed-mean",
        type=int,
        default=1,
        help=(
            "Minimum reliable pot count required to treat a camera/cultivar/day "
            "mean as available before plot-level gap filling."
        ),
    )
    parser.add_argument(
        "--disable-monotonic-growth",
        action="store_true",
        help=(
            "Plot gap-filled means directly. By default, each camera/cultivar/"
            "replicate curve is adjusted to be non-decreasing."
        ),
    )
    parser.add_argument(
        "--monotonic-method",
        choices=("isotonic", "cumulative_max"),
        default=DEFAULT_MONOTONIC_METHOD,
        help=(
            "Method used when monotonic growth is enabled. Isotonic regression "
            "smooths both high and low noise; cumulative_max only raises later dips."
        ),
    )
    args = parser.parse_args()

    if args.max_gap_days_for_interpolation < 0:
        parser.error("--max-gap-days-for-interpolation must be >= 0")
    if args.max_edge_gap_days < 0:
        parser.error("--max-edge-gap-days must be >= 0")
    if args.min_reliable_pots_for_observed_mean < 1:
        parser.error("--min-reliable-pots-for-observed-mean must be >= 1")

    return PlotConfig(
        input_csv=args.input_csv,
        output_dir=args.output_dir,
        max_gap_days_for_interpolation=args.max_gap_days_for_interpolation,
        max_edge_gap_days=args.max_edge_gap_days,
        plot_units=args.plot_units,
        dpi=args.dpi,
        min_reliable_pots_for_observed_mean=args.min_reliable_pots_for_observed_mean,
        enforce_monotonic_growth=not args.disable_monotonic_growth,
        monotonic_method=args.monotonic_method,
    )


def normalize_column_name(name: str) -> str:
    """Normalize a column name for alias matching."""

    cleaned = name.strip().lower()
    cleaned = re.sub(r"[^a-z0-9]+", "_", cleaned)
    return cleaned.strip("_")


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
    """Extract a numeric camera ID from values like ``camera_01`` or ``1``."""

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
    """Return experiment, treatment order, and camera pair for a camera."""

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


def load_cleaned_data(input_csv: Path) -> pd.DataFrame:
    """Read and validate the cleaned pot-level leaf-area CSV."""

    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    df = pd.read_csv(input_csv)
    df = standardize_columns(df)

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
        raise ValueError(
            "Input CSV is missing required columns after alias matching: "
            + ", ".join(missing)
        )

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
    df["lettuce_cultivar"] = (
        df["lettuce_cultivar"].astype(str).str.strip().replace({"": np.nan, "nan": np.nan})
    )
    df["leaf_area_sq_in_clean"] = pd.to_numeric(df["leaf_area_sq_in_clean"], errors="coerce")

    if "leaf_area_sq_cm_clean" in df.columns:
        df["leaf_area_sq_cm_clean"] = pd.to_numeric(df["leaf_area_sq_cm_clean"], errors="coerce")
    else:
        df["leaf_area_sq_cm_clean"] = df["leaf_area_sq_in_clean"] * 6.4516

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

    return df.loc[valid].copy()


def replicate_day_from_date(replicate: Any, day: pd.Timestamp) -> int | pd.NA:
    """Calculate the inclusive day number within a replicate."""

    if pd.isna(replicate) or pd.isna(day):
        return pd.NA
    period = REPLICATE_RANGES.get(int(replicate))
    if period is None:
        return pd.NA
    start = pd.Timestamp(period[0])
    return int((pd.Timestamp(day).normalize() - start).days + 1)


def make_daily_camera_means(df: pd.DataFrame, min_reliable_pots: int) -> pd.DataFrame:
    """Average reliable cleaned pot values by day, camera, and cultivar."""

    reliable = df[
        df["is_reliable_clean"]
        & df["leaf_area_sq_in_clean"].notna()
        & (df["leaf_area_sq_in_clean"] > 0)
    ].copy()

    if reliable.empty:
        raise ValueError("No reliable cleaned leaf-area values were found in the input CSV.")

    metadata = reliable.apply(
        lambda row: treatment_for_camera(int(row["replicate"]), int(row["camera_number"])),
        axis=1,
        result_type="expand",
    )
    metadata.columns = ["experiment", "treatment_order", "camera_pair"]
    for col in metadata.columns:
        reliable[col] = metadata[col]

    group_cols = [
        "date",
        "replicate",
        "replicate_day",
        "experiment",
        "treatment_order",
        "camera_id",
        "camera_number",
        "camera_pair",
        "lettuce_cultivar",
    ]
    summary = (
        reliable.groupby(group_cols, dropna=False)
        .agg(
            mean_leaf_area_sq_in_observed=("leaf_area_sq_in_clean", "mean"),
            std_leaf_area_sq_in_observed=("leaf_area_sq_in_clean", "std"),
            mean_leaf_area_sq_cm_observed=("leaf_area_sq_cm_clean", "mean"),
            std_leaf_area_sq_cm_observed=("leaf_area_sq_cm_clean", "std"),
            number_of_reliable_pots=("leaf_area_sq_in_clean", "count"),
        )
        .reset_index()
    )

    too_sparse = summary["number_of_reliable_pots"] < min_reliable_pots
    if too_sparse.any():
        for col in [
            "mean_leaf_area_sq_in_observed",
            "std_leaf_area_sq_in_observed",
            "mean_leaf_area_sq_cm_observed",
            "std_leaf_area_sq_cm_observed",
        ]:
            summary.loc[too_sparse, col] = np.nan
        logging.info(
            "Marked %s camera/cultivar/day means as unavailable because reliable pot count was below %s.",
            int(too_sparse.sum()),
            min_reliable_pots,
        )

    return summary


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


def fill_one_series(series: pd.Series, max_internal_gap: int, max_edge_gap: int) -> tuple[pd.Series, pd.Series]:
    """Fill one daily series for plotting and label where each value came from."""

    observed = series.copy()
    interpolated = observed.interpolate(
        method="time",
        limit=max_internal_gap if max_internal_gap > 0 else None,
        limit_area="inside",
    )
    if max_internal_gap == 0:
        interpolated = observed.copy()

    filled = interpolated.copy()
    if max_edge_gap > 0:
        filled = filled.ffill(limit=max_edge_gap).bfill(limit=max_edge_gap)

    source = pd.Series("missing", index=series.index, dtype="object")
    source.loc[observed.notna()] = "observed_cleaned"
    source.loc[observed.isna() & interpolated.notna()] = "plot_interpolated"
    source.loc[interpolated.isna() & filled.notna()] = "plot_edge_filled"

    return filled, source


def monotonic_weights(source: pd.Series, reliable_counts: pd.Series) -> pd.Series:
    """Weight observed values more than generated values for monotonic fitting."""

    base = source.map(
        {
            "observed_cleaned": 4.0,
            "plot_interpolated": 2.0,
            "plot_edge_filled": 1.0,
        }
    ).fillna(1.0)
    counts = pd.to_numeric(reliable_counts, errors="coerce").fillna(0).clip(lower=1)
    observed_bonus = source.eq("observed_cleaned").map({True: 1.0, False: 0.0})
    return base * (1.0 + observed_bonus * np.log1p(counts))


def isotonic_non_decreasing(series: pd.Series, weights: pd.Series | None = None) -> pd.Series:
    """Fit a non-decreasing least-squares curve with the pool-adjacent-violators algorithm.

    This is preferable to a simple cumulative maximum when image segmentation
    creates both false high and false low points. It finds the closest
    non-decreasing curve while respecting stronger weights on observed data.
    """

    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    result = np.full(values.shape, np.nan, dtype=float)
    finite_mask = np.isfinite(values)
    if finite_mask.sum() <= 1:
        result[finite_mask] = values[finite_mask]
        return pd.Series(result, index=series.index)

    y = values[finite_mask]
    if weights is None:
        w = np.ones_like(y, dtype=float)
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


def enforce_growth_curve(series: pd.Series, weights: pd.Series, method: str) -> pd.Series:
    """Return a non-decreasing version of a gap-filled growth series."""

    if method == "cumulative_max":
        return pd.to_numeric(series, errors="coerce").cummax()
    if method == "isotonic":
        return isotonic_non_decreasing(series, weights)
    raise ValueError(f"Unsupported monotonic method: {method}")


def complete_daily_plot_data(summary: pd.DataFrame, config: PlotConfig) -> pd.DataFrame:
    """Add missing replicate days and fill gaps for plotting."""

    completed: list[pd.DataFrame] = []
    series_keys = (
        summary[["replicate", "camera_number", "lettuce_cultivar"]]
        .drop_duplicates()
        .sort_values(["replicate", "camera_number", "lettuce_cultivar"])
    )

    for row in series_keys.itertuples(index=False):
        replicate = int(row.replicate)
        camera_number = int(row.camera_number)
        cultivar = str(row.lettuce_cultivar)
        experiment, treatment_order, camera_pair = treatment_for_camera(replicate, camera_number)

        grid = date_range_for_replicate(replicate)
        grid["camera_number"] = camera_number
        grid["camera_id"] = canonical_camera_id(camera_number)
        grid["camera_pair"] = camera_pair
        grid["experiment"] = experiment
        grid["treatment_order"] = treatment_order
        grid["lettuce_cultivar"] = cultivar

        part = summary[
            (summary["replicate"] == replicate)
            & (summary["camera_number"] == camera_number)
            & (summary["lettuce_cultivar"] == cultivar)
        ].copy()
        part = part.drop(columns=["replicate_day"], errors="ignore")
        merged = grid.merge(
            part,
            on=[
                "date",
                "replicate",
                "camera_number",
                "camera_id",
                "camera_pair",
                "experiment",
                "treatment_order",
                "lettuce_cultivar",
            ],
            how="left",
        )
        merged = merged.sort_values("date")

        indexed = merged.set_index("date")
        indexed["number_of_reliable_pots"] = indexed["number_of_reliable_pots"].fillna(0).astype(int)
        for unit in ("sq_in", "sq_cm"):
            observed_col = f"mean_leaf_area_{unit}_observed"
            gap_filled_col = f"mean_leaf_area_{unit}_gap_filled"
            plot_col = f"mean_leaf_area_{unit}_plot"
            filled, source = fill_one_series(
                indexed[observed_col],
                config.max_gap_days_for_interpolation,
                config.max_edge_gap_days,
            )
            indexed[gap_filled_col] = filled
            if unit == "sq_in":
                indexed["plot_value_source"] = source
            if config.enforce_monotonic_growth:
                weights = monotonic_weights(indexed["plot_value_source"], indexed["number_of_reliable_pots"])
                indexed[plot_col] = enforce_growth_curve(filled, weights, config.monotonic_method)
            else:
                indexed[plot_col] = filled

            delta_col = f"growth_curve_delta_{unit}"
            indexed[delta_col] = indexed[plot_col] - indexed[gap_filled_col]

        adjusted = indexed["growth_curve_delta_sq_in"].abs() > 1e-9
        indexed["growth_curve_action"] = "unchanged"
        indexed.loc[indexed["mean_leaf_area_sq_in_gap_filled"].isna(), "growth_curve_action"] = "missing"
        if config.enforce_monotonic_growth:
            indexed.loc[adjusted, "growth_curve_action"] = "monotonic_adjusted"
        indexed["growth_curve_method"] = (
            config.monotonic_method if config.enforce_monotonic_growth else "none"
        )
        completed.append(indexed.reset_index())

    if not completed:
        raise ValueError("No camera/cultivar series were available to plot.")

    result = pd.concat(completed, ignore_index=True)
    sort_cols = ["replicate", "camera_number", "lettuce_cultivar", "date"]
    result = result.sort_values(sort_cols).reset_index(drop=True)

    ordered_columns = [
        "date",
        "replicate",
        "replicate_day",
        "experiment",
        "treatment_order",
        "camera_id",
        "camera_number",
        "camera_pair",
        "lettuce_cultivar",
        "mean_leaf_area_sq_in_observed",
        "std_leaf_area_sq_in_observed",
        "mean_leaf_area_sq_cm_observed",
        "std_leaf_area_sq_cm_observed",
        "mean_leaf_area_sq_in_gap_filled",
        "mean_leaf_area_sq_cm_gap_filled",
        "mean_leaf_area_sq_in_plot",
        "mean_leaf_area_sq_cm_plot",
        "growth_curve_delta_sq_in",
        "growth_curve_delta_sq_cm",
        "growth_curve_action",
        "growth_curve_method",
        "number_of_reliable_pots",
        "plot_value_source",
    ]
    return result[ordered_columns]


def plot_single_camera(data: pd.DataFrame, output_dir: Path, config: PlotConfig) -> Path:
    """Create one camera growth plot for one replicate."""

    replicate = int(data["replicate"].iloc[0])
    camera_id = str(data["camera_id"].iloc[0])
    experiment = str(data["experiment"].iloc[0])
    unit_col = f"mean_leaf_area_{config.plot_units}_plot"
    observed_col = f"mean_leaf_area_{config.plot_units}_observed"
    y_label = "Mean leaf area (sq in)" if config.plot_units == "sq_in" else "Mean leaf area (sq cm)"
    line_note = (
        "line = monotonic growth curve; square = generated missing-day input"
        if config.enforce_monotonic_growth
        else "line = gap-filled daily mean; square = generated missing-day input"
    )

    fig, ax = plt.subplots(figsize=(9.5, 5.4), constrained_layout=True)

    for cultivar in CULTIVAR_ORDER:
        part = data[data["lettuce_cultivar"] == cultivar].sort_values("replicate_day")
        if part.empty:
            continue
        color = CULTIVAR_COLORS.get(cultivar)
        ax.plot(
            part["replicate_day"],
            part[unit_col],
            color=color,
            linewidth=2.0,
            label=cultivar,
        )
        observed = part[part[observed_col].notna()]
        filled = part[part[observed_col].isna() & part[unit_col].notna()]
        if not observed.empty:
            ax.scatter(
                observed["replicate_day"],
                observed[unit_col],
                color=color,
                s=22,
                zorder=3,
            )
        if not filled.empty:
            ax.scatter(
                filled["replicate_day"],
                filled[unit_col],
                facecolors="white",
                edgecolors=color,
                marker="s",
                s=28,
                linewidths=1.1,
                zorder=3,
            )

    ax.set_title(f"Replicate {replicate} - {camera_id} - {experiment}")
    ax.set_xlabel("Replicate day")
    ax.set_ylabel(y_label)
    ax.grid(True, color="#dddddd", linewidth=0.7)
    ax.set_xlim(data["replicate_day"].min(), data["replicate_day"].max())
    ax.legend(loc="best", frameon=True)
    ax.text(
        0.01,
        0.01,
        line_note,
        transform=ax.transAxes,
        fontsize=8,
        color="#555555",
        va="bottom",
    )

    target_dir = output_dir / f"replicate_{replicate:02d}"
    target_dir.mkdir(parents=True, exist_ok=True)
    output_path = target_dir / f"{camera_id}_growth.png"
    fig.savefig(output_path, dpi=config.dpi)
    plt.close(fig)
    return output_path


def plot_replicate_grid(data: pd.DataFrame, output_dir: Path, config: PlotConfig) -> Path:
    """Create a compact 12-camera overview plot for one replicate."""

    replicate = int(data["replicate"].iloc[0])
    unit_col = f"mean_leaf_area_{config.plot_units}_plot"
    y_label = "Mean leaf area (sq in)" if config.plot_units == "sq_in" else "Mean leaf area (sq cm)"

    fig, axes = plt.subplots(4, 3, figsize=(15, 13), sharex=True, sharey=False)
    axes_flat = axes.ravel()

    for idx, camera_number in enumerate(range(1, 13)):
        ax = axes_flat[idx]
        camera_id = canonical_camera_id(camera_number)
        camera_data = data[data["camera_number"] == camera_number]
        if camera_data.empty:
            ax.set_title(camera_id)
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            continue

        experiment = str(camera_data["experiment"].iloc[0])
        for cultivar in CULTIVAR_ORDER:
            part = camera_data[camera_data["lettuce_cultivar"] == cultivar].sort_values("replicate_day")
            if part.empty:
                continue
            ax.plot(
                part["replicate_day"],
                part[unit_col],
                color=CULTIVAR_COLORS.get(cultivar),
                linewidth=1.6,
                label=cultivar,
            )
        ax.set_title(f"{camera_id}\n{experiment}", fontsize=10)
        ax.grid(True, color="#e2e2e2", linewidth=0.6)

    for ax in axes[-1, :]:
        ax.set_xlabel("Replicate day")
    for ax in axes[:, 0]:
        ax.set_ylabel(y_label)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.01),
            ncol=len(handles),
            frameon=True,
        )
    title_prefix = "Monotonic average lettuce growth" if config.enforce_monotonic_growth else "Average lettuce growth"
    fig.suptitle(f"{title_prefix} by camera - Replicate {replicate}", fontsize=16, y=0.99)
    fig.tight_layout(rect=(0, 0.045, 1, 0.96))

    output_path = output_dir / f"replicate_{replicate:02d}_all_cameras_growth.png"
    fig.savefig(output_path, dpi=config.dpi)
    plt.close(fig)
    return output_path


def write_report(plot_data: pd.DataFrame, output_dir: Path, plot_paths: list[Path]) -> Path:
    """Write a small text report describing plot generation and gap filling."""

    source_counts = plot_data["plot_value_source"].value_counts(dropna=False)
    action_counts = plot_data["growth_curve_action"].value_counts(dropna=False)
    unit_col = "mean_leaf_area_sq_in_plot"
    drops = (
        plot_data.sort_values(["replicate", "camera_number", "lettuce_cultivar", "replicate_day"])
        .groupby(["replicate", "camera_number", "lettuce_cultivar"])[unit_col]
        .diff()
    )
    remaining_drops = int((drops < -1e-9).sum())
    max_drop = float(drops.min()) if drops.notna().any() else 0.0
    report_path = output_dir / "camera_growth_plot_report.txt"
    lines = [
        "Camera growth plot report",
        "=========================",
        "",
        f"Rows in plot data: {len(plot_data)}",
        f"Replicates: {', '.join(str(x) for x in sorted(plot_data['replicate'].unique()))}",
        f"Cameras: {plot_data['camera_id'].nunique()}",
        f"Cultivars: {', '.join(sorted(plot_data['lettuce_cultivar'].dropna().unique()))}",
        "",
        "Plot value sources:",
    ]
    for source, count in source_counts.items():
        lines.append(f"- {source}: {int(count)}")
    lines.extend(
        [
            "",
            "Growth curve actions:",
        ]
    )
    for action, count in action_counts.items():
        lines.append(f"- {action}: {int(count)}")
    lines.extend(
        [
            "",
            f"Remaining negative day-to-day steps in plotted sq-in curves: {remaining_drops}",
            f"Most negative plotted sq-in step: {max_drop:.12g}",
        ]
    )
    lines.extend(
        [
            "",
            "Generated files:",
        ]
    )
    for path in sorted(plot_paths):
        lines.append(f"- {path.relative_to(output_dir)}")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def save_plots(plot_data: pd.DataFrame, output_dir: Path, config: PlotConfig) -> list[Path]:
    """Save individual camera plots and replicate overview plots."""

    paths: list[Path] = []
    for (replicate, camera_number), part in plot_data.groupby(["replicate", "camera_number"]):
        if part[f"mean_leaf_area_{config.plot_units}_plot"].notna().any():
            paths.append(plot_single_camera(part, output_dir, config))
        else:
            logging.warning("No plottable values for replicate %s camera %s.", replicate, camera_number)

    for replicate, part in plot_data.groupby("replicate"):
        paths.append(plot_replicate_grid(part, output_dir, config))

    return paths


def main() -> None:
    """Run the plot-generation workflow."""

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    config = parse_args()
    config.output_dir.mkdir(parents=True, exist_ok=True)

    logging.info("Reading cleaned leaf-area data from %s", config.input_csv)
    cleaned = load_cleaned_data(config.input_csv)
    logging.info("Loaded %s cleaned pot-level rows.", len(cleaned))

    daily_means = make_daily_camera_means(
        cleaned,
        min_reliable_pots=config.min_reliable_pots_for_observed_mean,
    )
    logging.info("Calculated %s observed camera/cultivar/day means.", len(daily_means))

    plot_data = complete_daily_plot_data(daily_means, config)
    plot_csv = config.output_dir / "camera_growth_plot_data.csv"
    plot_data.to_csv(plot_csv, index=False)
    logging.info("Saved plot-ready data to %s", plot_csv)

    plot_paths = save_plots(plot_data, config.output_dir, config)
    report_path = write_report(plot_data, config.output_dir, plot_paths)
    logging.info("Saved %s plots and report %s", len(plot_paths), report_path)


if __name__ == "__main__":
    main()


# Example commands:
# python3 plot_camera_growth_by_replicate.py
# python3 plot_camera_growth_by_replicate.py --output-dir camera_growth_plots --plot-units sq_cm
# python3 plot_camera_growth_by_replicate.py --max-gap-days-for-interpolation 7 --max-edge-gap-days 14
