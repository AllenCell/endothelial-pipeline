"""Methods for plotting DiffAE PC sensitivity to small crop shifts."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from endo_pipeline.io import save_plot_to_path
from endo_pipeline.library.model.crop_shift_sensitivity import (
    CROP_KIND_SHIFT,
    get_ordered_conditions,
)
from endo_pipeline.library.visualize.columns import get_label_for_column
from endo_pipeline.settings.figures import FONTSIZE_MEDIUM, FONTSIZE_SMALL, FONTSIZE_XSMALL


def plot_crop_shift_sensitivity(
    deltas: pd.DataFrame,
    pc_columns: list[str],
    output_path: Path,
    file_name: str = "crop_shift_sensitivity",
    figure_size: tuple[float, float] = (4.5, 2.5),
) -> None:
    """
    Plot PC changes from crop shifts next to next-frame and adjacent-crop changes.

    Bars show the median change as a percent of the PC standard deviation, and
    error bars show the interquartile range. A dashed line separates the crop
    shift conditions from the reference conditions.

    Parameters
    ----------
    deltas
        PC changes from `calculate_crop_shift_deltas`.
    pc_columns
        PC column names to plot.
    output_path
        Directory where the plot is saved.
    file_name
        Name of the saved plot, without extension.
    figure_size
        Size of the figure as (width, height) in inches.
    """

    conditions = get_ordered_conditions(deltas)
    num_shift_conditions = deltas.loc[deltas["kind"] == CROP_KIND_SHIFT, "condition"].nunique()

    fig, ax = plt.subplots(figsize=figure_size)
    positions = np.arange(len(conditions))
    width = 0.8 / len(pc_columns)

    for i, pc in enumerate(pc_columns):
        values = [deltas.loc[deltas["condition"] == c, f"pct_sd_{pc}"] for c in conditions]
        median = np.array([v.median() for v in values])
        lower = median - np.array([v.quantile(0.25) for v in values])
        upper = np.array([v.quantile(0.75) for v in values]) - median
        offset = (i - (len(pc_columns) - 1) / 2) * width
        ax.bar(positions + offset, median, width * 0.9, label=get_label_for_column(pc))
        ax.errorbar(
            positions + offset,
            median,
            yerr=[lower, upper],
            fmt="none",
            ecolor="k",
            elinewidth=0.5,
            capsize=1.5,
        )

    ax.axvline(num_shift_conditions - 0.5, color="0.5", linestyle="--", linewidth=0.75)
    # Wrap reference labels (e.g. "adjacent crop (128 px)") so they do not overlap
    labels = [
        c if i < num_shift_conditions else c.replace(" (", "\n(").replace(" ", "\n", 1)
        for i, c in enumerate(conditions)
    ]
    ax.set_xticks(positions, labels, fontsize=FONTSIZE_SMALL)
    ax.tick_params(axis="y", labelsize=FONTSIZE_SMALL)
    ax.set_ylabel("|ΔPC| (% of PC s.d.)", fontsize=FONTSIZE_MEDIUM)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=FONTSIZE_XSMALL)

    save_plot_to_path(fig, output_path, file_name, file_format=".png", show_and_close=False)
    save_plot_to_path(fig, output_path, file_name, file_format=".pdf")
