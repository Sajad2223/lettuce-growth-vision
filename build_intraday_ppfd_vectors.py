#!/usr/bin/env python3
"""Build complete 5-minute sunlight-plus-LED PPFD vectors for growth modeling.

The greenhouse controller logs use a common 04:30 run start. This script maps
each treatment day to a 24-hour vector with 288 five-minute bins. Recorded
sunlight and recorded LED commands are kept as separate columns in the long
output and summed to form the total incident PPFD used by the growth model.

Missing log days or missing bins are reconstructed independently at each clock
time from adjacent days. Every reconstructed bin is flagged in the long table
and summarized in the wide table; no missing value is silently replaced.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
from dataclasses import dataclass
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


SAMPLE_MINUTES = 5
VECTOR_BINS = 24 * 60 // SAMPLE_MINUTES
DAY_START_MINUTES = 4 * 60 + 30
LED_PPFD_CAP = 261.29
DIAGNOSTIC_RESPONSE_SCALE = 300.0
REPLICATE_RANGES = {
    1: (pd.Timestamp("2026-02-20"), pd.Timestamp("2026-03-19")),
    2: (pd.Timestamp("2026-03-20"), pd.Timestamp("2026-04-15")),
}
TREATMENTS = (
    "Always on",
    "Peak start at 4:30 AM",
    "Prediction based",
    "Peak start at 11:00 AM",
    "Heuristic based",
    "Always off",
)
TREATMENT_COLORS = {
    "Always on": "#4C78A8",
    "Always off": "#9EA3A8",
    "Prediction based": "#59A14F",
    "Heuristic based": "#F28E2B",
    "Peak start at 4:30 AM": "#B07AA1",
    "Peak start at 11:00 AM": "#E15759",
}
TREATMENT_LABELS = {
    "Always on": "Always On",
    "Always off": "Always Off",
    "Prediction based": "Prediction",
    "Heuristic based": "Heuristic",
    "Peak start at 4:30 AM": "Peak 4:30",
    "Peak start at 11:00 AM": "Peak 11",
}


@dataclass(frozen=True)
class VectorConfig:
    """Paths and constants used to construct intraday PPFD vectors."""

    root: Path = ROOT
    output_dir: Path = (
        ROOT
        / "analysis_outputs"
        / "experiment1_growth_ppfd_cost"
        / "intraday_ppfd_vectors"
    )
    led_ppfd_cap: float = LED_PPFD_CAP


def setup_logging(verbose: bool = False) -> None:
    """Configure console logging."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )


def experiment_dates() -> pd.DataFrame:
    """Return the complete inclusive date grid for both experiment replicates."""
    rows: list[dict[str, object]] = []
    for replicate, (start, end) in REPLICATE_RANGES.items():
        for day_number, date in enumerate(pd.date_range(start, end, freq="D"), start=1):
            rows.append(
                {
                    "date": date.normalize(),
                    "replicate": replicate,
                    "replicate_day": day_number,
                }
            )
    return pd.DataFrame(rows)


def discover_one_log(folder: Path, pattern: str) -> Path | None:
    """Return the unique matching log, warning if a folder has duplicates."""
    matches = sorted(folder.glob(pattern))
    if not matches:
        return None
    if len(matches) > 1:
        logging.warning("Multiple logs found in %s; using %s", folder, matches[-1].name)
    return matches[-1]


def vector_bin(timestamp: pd.Series, day: pd.Timestamp) -> pd.Series:
    """Map timestamps to five-minute bins after 04:30 on the treatment date."""
    start = day.normalize() + pd.Timedelta(minutes=DAY_START_MINUTES)
    elapsed = (timestamp - start).dt.total_seconds().div(60)
    return elapsed.div(SAMPLE_MINUTES).round().astype("Int64")


def read_component(
    path: Path,
    date: pd.Timestamp,
    column: str,
    expected_bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Read one PPFD component and return values plus per-bin status."""
    values = np.full(VECTOR_BINS, np.nan, dtype=float)
    status = np.full(VECTOR_BINS, "outside_logged_window", dtype=object)
    if path is None or not path.exists():
        status[:expected_bins] = "missing_log"
        values[expected_bins:] = 0.0
        status[expected_bins:] = "structural_dark"
        return values, status

    frame = pd.read_csv(path)
    if "timestamp" not in frame.columns or column not in frame.columns:
        raise ValueError(f"{path} is missing timestamp or {column}")
    timestamps = pd.to_datetime(frame["timestamp"], errors="coerce")
    bins = vector_bin(timestamps, date)
    component = pd.to_numeric(frame[column], errors="coerce")
    valid = bins.notna() & component.notna() & bins.between(0, VECTOR_BINS - 1)
    if bins[valid].duplicated().any():
        raise ValueError(f"{path} contains duplicate five-minute bins")
    valid_bins = bins[valid].astype(int).to_numpy()
    values[valid_bins] = component[valid].clip(lower=0).to_numpy(dtype=float)
    status[valid_bins] = "observed_log"
    missing_expected_bins = np.flatnonzero(np.isnan(values[:expected_bins]))
    status[missing_expected_bins] = "missing_log_bin"
    values[expected_bins:] = 0.0
    status[expected_bins:] = "structural_dark"
    return values, status


def interpolate_component(
    values: np.ndarray,
    status: np.ndarray,
    dates: pd.DatetimeIndex,
    label: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate missing bins across adjacent dates at the same clock time."""
    frame = pd.DataFrame(values, index=dates)
    missing_before = frame.isna()
    frame = frame.interpolate(method="linear", axis=0, limit_direction="both")
    still_missing = frame.isna()
    if still_missing.any().any():
        logging.warning("%s retains %d missing cells; replacing them with zero", label, int(still_missing.sum().sum()))
        frame = frame.fillna(0.0)

    filled = missing_before.to_numpy() & ~still_missing.to_numpy()
    updated = status.copy()
    missing_log = np.char.find(updated.astype(str), "missing_log") >= 0
    updated[filled & missing_log] = "interpolated_across_days"
    updated[filled & ~missing_log] = "interpolated_bin"
    updated[still_missing.to_numpy()] = "zero_fallback"
    return frame.to_numpy(dtype=float), updated


def load_compare_sunlight(
    config: VectorConfig,
    dates: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load measured sunlight from the compare-controller logs."""
    values: list[np.ndarray] = []
    statuses: list[np.ndarray] = []
    sources: list[str] = []
    base = config.root / "Experiment1_Prediction_Peak430"
    for date in dates["date"]:
        folder = base / date.strftime("%Y-%m-%d")
        path = discover_one_log(folder, "log_*compare_sunrise.csv")
        component, status = read_component(path, date, "ppfd_sun_real", expected_bins=192)
        values.append(component)
        statuses.append(status)
        sources.append("" if path is None else str(path.relative_to(config.root)))
    values_array, status_array = interpolate_component(
        np.vstack(values),
        np.vstack(statuses),
        pd.DatetimeIndex(dates["date"]),
        "sunlight",
    )
    return values_array, status_array, sources


def load_logged_led(
    config: VectorConfig,
    dates: pd.DataFrame,
    folder_root: str,
    folder_suffix: str,
    pattern: str,
    led_column: str,
    expected_bins: int,
    label: str,
    fallback_values: np.ndarray | None = None,
    fallback_sources: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load and complete one logged PPFD component.

    Fallback values are used only where the requested component is absent.
    This is intended for sunlight, where another controller log from the same
    greenhouse and date is preferable to interpolation across dates.
    """
    values: list[np.ndarray] = []
    statuses: list[np.ndarray] = []
    sources: list[str] = []
    base = config.root / folder_root
    for date in dates["date"]:
        folder = base / f"{date:%Y-%m-%d}{folder_suffix}"
        path = discover_one_log(folder, pattern)
        component, status = read_component(path, date, led_column, expected_bins)
        values.append(component)
        statuses.append(status)
        sources.append("" if path is None else str(path.relative_to(config.root)))
    values_input = np.vstack(values)
    status_input = np.vstack(statuses)
    if fallback_values is not None:
        fallback_mask = np.isnan(values_input) & np.isfinite(fallback_values)
        values_input[fallback_mask] = fallback_values[fallback_mask]
        status_input[fallback_mask] = "borrowed_compare_sun"
        if fallback_sources is not None:
            for day_index in range(len(sources)):
                if not sources[day_index] and fallback_mask[day_index].any():
                    sources[day_index] = f"compare_fallback:{fallback_sources[day_index]}"
    values_array, status_array = interpolate_component(
        values_input,
        status_input,
        pd.DatetimeIndex(dates["date"]),
        label,
    )
    return values_array, status_array, sources


def fixed_led(
    number_of_days: int,
    value: float,
    active_bins: int,
    status_label: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return a deterministic LED vector for an Always treatment."""
    values = np.zeros((number_of_days, VECTOR_BINS), dtype=float)
    values[:, :active_bins] = value
    status = np.full((number_of_days, VECTOR_BINS), "structural_dark", dtype=object)
    status[:, :active_bins] = status_label
    return values, status, ["controller_state_assumption"] * number_of_days


def treatment_led_components(
    config: VectorConfig,
    dates: pd.DataFrame,
) -> dict[str, tuple[np.ndarray, np.ndarray, list[str]]]:
    """Load LED command matrices for all six lighting treatments."""
    number_of_days = len(dates)
    components = {
        "Always on": fixed_led(number_of_days, config.led_ppfd_cap, 192, "always_on_assumption"),
        "Always off": fixed_led(
            number_of_days,
            0.0,
            VECTOR_BINS,
            "always_off_assumption",
        ),
        "Prediction based": load_logged_led(
            config,
            dates,
            "Experiment1_Prediction_Peak430",
            "",
            "log_*compare_sunrise.csv",
            "led_ppfd_prediction",
            192,
            "Prediction LED",
        ),
        "Heuristic based": load_logged_led(
            config,
            dates,
            "Experiment1_Prediction_Peak430",
            "",
            "log_*compare_sunrise.csv",
            "led_ppfd_heuristic",
            192,
            "Heuristic LED",
        ),
        "Peak start at 4:30 AM": load_logged_led(
            config,
            dates,
            "Experiment1_Prediction_Peak430",
            "_peak",
            "log_*pred_alpha0_vs_*.csv",
            "led_ppfd_alpha_other",
            192,
            "Peak 4:30 LED",
        ),
        "Peak start at 11:00 AM": load_logged_led(
            config,
            dates,
            "Experiment1_Peak11",
            "_peak",
            "log_*pred_alpha0_vs_*.csv",
            "led_ppfd_alpha_other",
            270,
            "Peak 11 LED",
        ),
    }
    return components


def treatment_sun_components(
    config: VectorConfig,
    dates: pd.DataFrame,
) -> dict[str, tuple[np.ndarray, np.ndarray, list[str]]]:
    """Load sunlight from the log family paired with each treatment command."""
    compare = load_compare_sunlight(config, dates)
    compare_values, _, compare_sources = compare
    peak430 = load_logged_led(
        config,
        dates,
        "Experiment1_Prediction_Peak430",
        "_peak",
        "log_*pred_alpha0_vs_*.csv",
        "ppfd_sun_real",
        192,
        "Peak 4:30 sunlight",
        fallback_values=compare_values,
        fallback_sources=compare_sources,
    )
    peak11 = load_logged_led(
        config,
        dates,
        "Experiment1_Peak11",
        "_peak",
        "log_*pred_alpha0_vs_*.csv",
        "ppfd_sun_real",
        270,
        "Peak 11 sunlight",
        fallback_values=compare_values,
        fallback_sources=compare_sources,
    )
    return {
        "Always on": compare,
        "Always off": compare,
        "Prediction based": compare,
        "Heuristic based": compare,
        "Peak start at 4:30 AM": peak430,
        "Peak start at 11:00 AM": peak11,
    }


def clock_hours() -> np.ndarray:
    """Return clock time in hours for every vector bin."""
    return ((DAY_START_MINUTES + np.arange(VECTOR_BINS) * SAMPLE_MINUTES) % (24 * 60)) / 60


def diagnostic_metrics(ppfd: np.ndarray) -> dict[str, float]:
    """Return descriptive metrics; these are not primary model inputs."""
    step_seconds = SAMPLE_MINUTES * 60
    response = 1.0 - np.exp(-np.maximum(ppfd, 0.0) / DIAGNOSTIC_RESPONSE_SCALE)
    hours_after_start = np.arange(VECTOR_BINS) * SAMPLE_MINUTES / 60
    total_ppfd = float(ppfd.sum())
    lit = ppfd > 1.0
    relative_centroid = (
        float(np.dot(hours_after_start, ppfd) / total_ppfd) if total_ppfd > 0 else np.nan
    )
    mean_lit = float(ppfd[lit].mean()) if lit.any() else 0.0
    cv_lit = (
        float(ppfd[lit].std(ddof=0) / mean_lit)
        if lit.any() and mean_lit > 0
        else 0.0
    )
    morning = (clock_hours() >= 4.5) & (clock_hours() < 11.0)
    afternoon = (clock_hours() >= 11.0) & (clock_hours() < 17.0)
    response_sum = float(response.sum())
    return {
        "diagnostic_dli_mol_m2": total_ppfd * step_seconds / 1_000_000,
        "diagnostic_24h_mean_ppfd": float(ppfd.mean()),
        "diagnostic_max_ppfd": float(ppfd.max()),
        "diagnostic_lit_time_cv": cv_lit,
        "diagnostic_light_centroid_hours_after_0430": relative_centroid,
        "diagnostic_lit_minutes": float(lit.sum() * SAMPLE_MINUTES),
        "diagnostic_saturating_response": float(
            response.sum() * SAMPLE_MINUTES / 60 / 16.0
        ),
        "diagnostic_morning_response_fraction": (
            float(response[morning].sum() / response_sum) if response_sum > 0 else 0.0
        ),
        "diagnostic_afternoon_response_fraction": (
            float(response[afternoon].sum() / response_sum) if response_sum > 0 else 0.0
        ),
    }


def combined_status(sun_status: str, led_status: str) -> str:
    """Combine sunlight and LED provenance for one five-minute bin."""
    if sun_status == "structural_dark" and led_status == "structural_dark":
        return "structural_dark"
    reconstructed = {
        "borrowed_compare_sun",
        "interpolated_across_days",
        "interpolated_bin",
        "zero_fallback",
    }
    if sun_status in reconstructed or led_status in reconstructed:
        return "reconstructed"
    if "assumption" in led_status:
        return led_status
    return "observed_log"


def build_vectors(config: VectorConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build wide vectors, auditable long data, and a quality summary."""
    dates = experiment_dates()
    sun_components = treatment_sun_components(config, dates)
    led_components = treatment_led_components(config, dates)
    vector_columns = [f"ppfd_{index:03d}" for index in range(VECTOR_BINS)]
    wide_rows: list[dict[str, object]] = []
    long_parts: list[pd.DataFrame] = []

    for treatment in TREATMENTS:
        sun_values, sun_status, sun_sources = sun_components[treatment]
        led_values, led_status, led_sources = led_components[treatment]
        total = np.maximum(sun_values + led_values, 0.0)
        for day_index, date_row in dates.iterrows():
            status = np.array(
                [
                    combined_status(sun_status[day_index, bin_index], led_status[day_index, bin_index])
                    for bin_index in range(VECTOR_BINS)
                ],
                dtype=object,
            )
            reconstructed_bins = int(np.isin(status, ["reconstructed"]).sum())
            metrics = diagnostic_metrics(total[day_index])
            row: dict[str, object] = {
                "date": date_row["date"].date().isoformat(),
                "replicate": int(date_row["replicate"]),
                "replicate_day": int(date_row["replicate_day"]),
                "experiment": treatment,
                "sample_minutes": SAMPLE_MINUTES,
                "vector_bins": VECTOR_BINS,
                "vector_start_clock": "04:30",
                "sun_source_file": sun_sources[day_index],
                "led_source_file": led_sources[day_index],
                "reconstructed_bins": reconstructed_bins,
                "vector_quality": "partly_reconstructed" if reconstructed_bins else "complete",
                **metrics,
            }
            row.update(dict(zip(vector_columns, total[day_index], strict=True)))
            wide_rows.append(row)

            long_parts.append(
                pd.DataFrame(
                    {
                        "date": row["date"],
                        "replicate": row["replicate"],
                        "replicate_day": row["replicate_day"],
                        "experiment": treatment,
                        "bin_index": np.arange(VECTOR_BINS),
                        "minutes_after_0430": np.arange(VECTOR_BINS) * SAMPLE_MINUTES,
                        "clock_hour": clock_hours(),
                        "ppfd_sun_real": sun_values[day_index],
                        "led_ppfd_command": led_values[day_index],
                        "ppfd_total_sun_plus_led": total[day_index],
                        "sun_status": sun_status[day_index],
                        "led_status": led_status[day_index],
                        "bin_status": status,
                        "sun_source_file": sun_sources[day_index],
                        "led_source_file": led_sources[day_index],
                    }
                )
            )

    wide = pd.DataFrame(wide_rows).sort_values(
        ["replicate", "experiment", "replicate_day"]
    )
    long = pd.concat(long_parts, ignore_index=True).sort_values(
        ["replicate", "experiment", "replicate_day", "bin_index"]
    )
    quality = (
        wide.groupby(["replicate", "experiment"], as_index=False)
        .agg(
            days=("date", "count"),
            days_with_reconstruction=("vector_quality", lambda s: int((s != "complete").sum())),
            reconstructed_bins=("reconstructed_bins", "sum"),
            mean_diagnostic_dli=("diagnostic_dli_mol_m2", "mean"),
            mean_saturating_response=("diagnostic_saturating_response", "mean"),
            mean_light_centroid_hours_after_0430=(
                "diagnostic_light_centroid_hours_after_0430",
                "mean",
            ),
            mean_lit_time_cv=("diagnostic_lit_time_cv", "mean"),
        )
        .sort_values(["replicate", "experiment"])
    )
    return wide.reset_index(drop=True), long.reset_index(drop=True), quality


def plot_intraday_profiles(long: pd.DataFrame, output_path: Path) -> None:
    """Plot replicate-specific mean intraday PPFD profiles by treatment."""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), sharey=True)
    x = np.arange(VECTOR_BINS) * SAMPLE_MINUTES / 60
    for replicate, axis in zip((1, 2), axes, strict=True):
        subset = long[long["replicate"] == replicate]
        for treatment in TREATMENTS:
            profile = (
                subset[subset["experiment"] == treatment]
                .groupby("bin_index")["ppfd_total_sun_plus_led"]
                .mean()
                .reindex(range(VECTOR_BINS), fill_value=0)
            )
            axis.plot(
                x,
                profile.to_numpy(),
                color=TREATMENT_COLORS[treatment],
                linewidth=2.1,
                label=TREATMENT_LABELS[treatment],
            )
        axis.set_title(f"Replicate {replicate}", fontweight="bold")
        axis.set_xlabel("Clock time")
        axis.set_xlim(0, 24)
        axis.set_xticks(np.arange(0, 25, 4))
        axis.set_xticklabels(["04:30", "08:30", "12:30", "16:30", "20:30", "00:30", "04:30"])
        axis.grid(True, alpha=0.28)
    axes[0].set_ylabel(r"Sunlight + LED PPFD ($\mu$mol m$^{-2}$ s$^{-1}$)")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(
        "Mean 5-minute incident PPFD vectors used by the growth model",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0.09, 1, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_daily_and_cumulative_dli(wide: pd.DataFrame, output_path: Path) -> None:
    """Plot DLI diagnostics integrated from the exact model input vectors."""
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.0), sharex="col")
    for row, replicate in enumerate((1, 2)):
        subset = wide[wide["replicate"] == replicate]
        for treatment in TREATMENTS:
            treatment_rows = subset[subset["experiment"] == treatment].sort_values(
                "replicate_day"
            )
            days = treatment_rows["replicate_day"].to_numpy()
            daily_dli = treatment_rows["diagnostic_dli_mol_m2"].to_numpy()
            color = TREATMENT_COLORS[treatment]
            label = TREATMENT_LABELS[treatment]
            axes[row, 0].plot(days, daily_dli, color=color, linewidth=1.8, label=label)
            axes[row, 1].plot(
                days,
                np.cumsum(daily_dli),
                color=color,
                linewidth=1.8,
                label=label,
            )
        axes[row, 0].axhline(17.0, color="#333333", linestyle="--", linewidth=1.0)
        axes[row, 0].set_ylabel(
            f"Replicate {replicate}\nDaily DLI (mol m$^{{-2}}$ d$^{{-1}}$)"
        )
        axes[row, 1].set_ylabel("Cumulative DLI (mol m$^{-2}$)")
        for axis in axes[row]:
            axis.grid(True, alpha=0.28)
            axis.set_xlim(1, int(subset["replicate_day"].max()))
    axes[0, 0].set_title("Daily incident-light integral", fontweight="bold")
    axes[0, 1].set_title("Cumulative incident-light integral", fontweight="bold")
    axes[1, 0].set_xlabel("Replicate day")
    axes[1, 1].set_xlabel("Replicate day")
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False)
    fig.suptitle(
        "DLI diagnostics integrated from the 5-minute model input vectors",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Build complete 5-minute PPFD vectors from greenhouse controller logs."
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=VectorConfig().output_dir,
    )
    parser.add_argument("--led-ppfd-cap", type=float, default=LED_PPFD_CAP)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Build and save intraday PPFD inputs and their provenance."""
    args = parse_args()
    setup_logging(args.verbose)
    config = VectorConfig(
        root=args.root.resolve(),
        output_dir=args.output_dir.resolve(),
        led_ppfd_cap=args.led_ppfd_cap,
    )
    config.output_dir.mkdir(parents=True, exist_ok=True)
    wide, long, quality = build_vectors(config)
    wide_path = config.output_dir / "intraday_ppfd_vectors_5min.csv"
    long_path = config.output_dir / "intraday_ppfd_long_5min.csv"
    quality_path = config.output_dir / "intraday_ppfd_vector_quality.csv"
    figure_path = config.output_dir / "intraday_ppfd_profiles_by_treatment.png"
    dli_figure_path = config.output_dir / "daily_and_cumulative_dli_from_vectors.png"
    wide.to_csv(wide_path, index=False)
    long.to_csv(long_path, index=False)
    quality.to_csv(quality_path, index=False)
    plot_intraday_profiles(long, figure_path)
    plot_daily_and_cumulative_dli(wide, dli_figure_path)
    print(
        f"Created {len(wide)} daily vectors with {VECTOR_BINS} five-minute bins; "
        f"{int((wide['vector_quality'] != 'complete').sum())} vectors contain flagged reconstruction."
    )
    print(f"Wide vectors: {wide_path}")
    print(f"Auditable long table: {long_path}")
    print(f"Quality summary: {quality_path}")
    print(f"Profile figure: {figure_path}")
    print(f"DLI diagnostic figure: {dli_figure_path}")


if __name__ == "__main__":
    main()
