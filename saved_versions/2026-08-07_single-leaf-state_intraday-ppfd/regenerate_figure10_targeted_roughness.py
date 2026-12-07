from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("tmp/mplconfig").resolve()))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT_DIR = (
    ROOT
    / "analysis_outputs"
    / "experiment1_growth_ppfd_cost"
    / "manuscript_smart_agricultural_technology"
)
CSV_PATH = MANUSCRIPT_DIR / "cultivar_specific_biomass_state_space_observer_predictions.csv"
FIGURE_PATH = MANUSCRIPT_DIR / "figures" / "figure10_cultivar_specific_dynamic_growth_model.png"
EXPORT_PATH = ROOT / "paper_figures_used_current" / FIGURE_PATH.name

TREATMENT_ORDER = [
    "Always on",
    "Always off",
    "Prediction based",
    "Heuristic based",
    "Peak start at 4:30 AM",
    "Peak start at 11:00 AM",
]

TREATMENT_LABELS = {
    "Always on": "Always On",
    "Always off": "Always Off",
    "Prediction based": "Prediction",
    "Heuristic based": "Heuristic",
    "Peak start at 4:30 AM": "Peak 4:30",
    "Peak start at 11:00 AM": "Peak 11",
}

COLORS = {
    "Always on": "#4C78A8",
    "Always off": "#9EA4AA",
    "Prediction based": "#54A24B",
    "Heuristic based": "#F58518",
    "Peak start at 4:30 AM": "#B279A2",
    "Peak start at 11:00 AM": "#E45756",
}


def plot_curve(ax: plt.Axes, subset: pd.DataFrame, treatment: str, *, show_label: bool) -> None:
    subset = subset.sort_values("replicate_day")
    days = subset["replicate_day"].to_numpy(float)
    predicted = subset["predicted_leaf_area_cm2"].to_numpy(float)
    observed = subset["observed_leaf_area_cm2"].to_numpy(float)

    color = COLORS[treatment]
    ax.plot(days, observed, color=color, linewidth=1.0, linestyle=":", alpha=0.48)
    ax.plot(
        days,
        predicted,
        color=color,
        linewidth=2.1,
        label=TREATMENT_LABELS[treatment] if show_label else None,
    )


def main() -> None:
    df = pd.read_csv(CSV_PATH)
    df = df[df["lettuce_cultivar"].isin(["Hydrolique", "Rabello"])].copy()

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 7.8), sharey=True)
    fig.suptitle(
        "Cultivar-specific intraday-PPFD leaf-area observers",
        fontsize=20,
        fontweight="bold",
        y=0.985,
    )

    for row, cultivar in enumerate(["Hydrolique", "Rabello"]):
        for col, replicate in enumerate([1, 2]):
            ax = axes[row, col]
            panel = df[(df["lettuce_cultivar"] == cultivar) & (df["replicate"] == replicate)]
            for treatment in TREATMENT_ORDER:
                sub = panel[panel["experiment"] == treatment]
                if sub.empty:
                    continue
                plot_curve(ax, sub, treatment, show_label=(row == 0 and col == 1))

            ax.set_title(f"{cultivar}, Replicate {replicate}", fontsize=14, fontweight="bold")
            ax.set_xlabel("Replicate day")
            if col == 0:
                ax.set_ylabel("Mean leaf area (cm$^2$)")
            ax.grid(True, color="#d9d9d9", linewidth=0.8, alpha=0.8)
            ax.set_xlim(0.7, 28.3)
            ax.set_ylim(-7, 155)

    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.018),
        ncol=6,
        frameon=False,
        fontsize=10,
        handlelength=2.2,
        columnspacing=1.4,
    )
    fig.tight_layout(rect=(0.0, 0.095, 1.0, 0.945))

    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    EXPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, dpi=300, bbox_inches="tight")
    fig.savefig(EXPORT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Wrote {FIGURE_PATH}")
    print(f"Wrote {EXPORT_PATH}")


if __name__ == "__main__":
    main()
