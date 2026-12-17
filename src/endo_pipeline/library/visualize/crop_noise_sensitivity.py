"""Methods for plotting DiffAE PC sensitivity to pixel noise in crops."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from endo_pipeline.io import save_plot_to_path
from endo_pipeline.library.model.crop_noise_sensitivity import (
    CROP_KIND_NOISE,
    REFERENCE_NEXT_FRAME,
    REFERENCE_UNNOISED,
    get_noise_condition_label,
)
from endo_pipeline.library.model.crop_shift_sensitivity import CROP_KIND_BASE
from endo_pipeline.library.visualize.crop_shift_sensitivity import plot_pc_delta_bars
from endo_pipeline.library.visualize.figure_utils import make_contact_sheet
from endo_pipeline.settings.column_names import ColumnName as Column
from endo_pipeline.settings.figures import FONTSIZE_SMALL, FONTSIZE_XSMALL


def plot_crop_noise_examples(
    crops: np.ndarray,
    crop_metadata: pd.DataFrame,
    output_path: Path,
    file_name: str = "crop_noise_examples",
    title: str | None = None,
    num_examples: int = 3,
    panel_size: float = 0.5,
) -> None:
    """
    Plot example crops at every noise percent next to the unnoised and next-frame crops.

    Each row is one grid crop and each column is one crop variant, in the order of
    `build_noised_crops` (unnoised, each noise percent, next frame). Example grid crops are evenly
    spaced through the grid crops of the frame. Only the first channel is shown. All panels in a
    row use the same contrast, set from the 1st and 99th percentiles of the unnoised crop.

    Parameters
    ----------
    crops
        Stacked crops from `build_noised_crops` with shape (crop, channel, y, x).
    crop_metadata
        Crop metadata from `build_noised_crops`, in the same order as `crops`.
    output_path
        Directory where the plot is saved.
    file_name
        Name of the saved plot, without extension.
    title
        Figure title, for example the dataset, position, and timepoint of the crops.
    num_examples
        Number of grid crops to show.
    panel_size
        Width and height of each crop panel in inches.
    """

    start_columns = [Column.DiffAEData.START_Y, Column.DiffAEData.START_X]
    starts = crop_metadata.loc[crop_metadata["kind"] == CROP_KIND_BASE, start_columns]
    num_examples = min(num_examples, len(starts))
    examples = starts.iloc[np.linspace(0, len(starts) - 1, num_examples).astype(int)]

    variants = crop_metadata[["kind", "noise_percent"]].drop_duplicates()
    col_titles = [
        get_noise_condition_label(kind, percent)
        for kind, percent in zip(variants["kind"], variants["noise_percent"], strict=True)
    ]
    num_columns = len(col_titles)

    panels: list[np.ndarray] = []
    for start_y, start_x in zip(
        examples[Column.DiffAEData.START_Y], examples[Column.DiffAEData.START_X], strict=True
    ):
        is_example = (crop_metadata[Column.DiffAEData.START_Y] == start_y) & (
            crop_metadata[Column.DiffAEData.START_X] == start_x
        )
        panels.extend(crops[i, 0] for i in np.flatnonzero(is_example))

    fig = make_contact_sheet(
        panels,
        max_rows=num_examples,
        max_cols=num_columns,
        col_titles=col_titles,
        row_titles=[
            f"y={y}\nx={x}"
            for y, x in zip(
                examples[Column.DiffAEData.START_Y],
                examples[Column.DiffAEData.START_X],
                strict=True,
            )
        ],
        font_size=FONTSIZE_XSMALL,
        gridspec_kwargs={"wspace": 0.05, "hspace": 0.05},
        fig_kwargs={"figsize": (panel_size * num_columns + 0.3, panel_size * num_examples + 0.5)},
    )

    # Use the same contrast for every panel in a row, so noise does not rescale the image
    for row in range(num_examples):
        vmin, vmax = np.percentile(panels[row * num_columns], (1, 99))
        for ax in fig.axes[row * num_columns : (row + 1) * num_columns]:
            ax.images[0].set_clim(vmin, vmax)

    if title is not None:
        fig.suptitle(title, fontsize=FONTSIZE_SMALL)

    save_plot_to_path(
        fig,
        output_path,
        file_name,
        file_format=".png",
        show_and_close=False,
        bbox_inches="tight",
    )
    save_plot_to_path(fig, output_path, file_name, file_format=".pdf", bbox_inches="tight")


def plot_crop_noise_sensitivity(
    deltas: pd.DataFrame,
    pc_columns: list[str],
    output_path: Path,
    file_name: str = "crop_noise_sensitivity",
    figure_size: tuple[float, float] = (8.0, 2.5),
) -> None:
    """
    Plot PC changes from pixel noise relative to the next frame and to the unnoised crop.

    The left panel compares noised crops to the same crop in the next frame, and a dashed line
    separates the unnoised (0%) condition from the noised conditions. The right panel compares
    noised crops to the unnoised crop, and a dashed line separates the noised conditions from the
    next-frame reference. Bars show the median change as a percent of the PC standard deviation,
    and error bars show the interquartile range.

    Parameters
    ----------
    deltas
        PC changes from `calculate_crop_noise_deltas`.
    pc_columns
        PC column names to plot.
    output_path
        Directory where the plot is saved.
    file_name
        Name of the saved plot, without extension.
    figure_size
        Size of the figure as (width, height) in inches.
    """

    fig, axes = plt.subplots(1, 2, figsize=figure_size, sharey=True)

    to_next_frame = deltas[deltas["reference"] == REFERENCE_NEXT_FRAME]
    plot_pc_delta_bars(axes[0], to_next_frame, pc_columns, separator_index=1)
    axes[0].set_title("Relative to next frame")
    axes[0].set_xlabel("Pixels noised")

    to_unnoised = deltas[deltas["reference"] == REFERENCE_UNNOISED]
    num_noise_conditions = to_unnoised.loc[
        to_unnoised["kind"] == CROP_KIND_NOISE, "condition"
    ].nunique()
    plot_pc_delta_bars(axes[1], to_unnoised, pc_columns, separator_index=num_noise_conditions)
    axes[1].set_title("Relative to unnoised crop")
    axes[1].set_xlabel("Pixels noised")
    axes[1].set_ylabel("")
    axes[1].legend()

    save_plot_to_path(fig, output_path, file_name, file_format=".png", show_and_close=False)
    save_plot_to_path(fig, output_path, file_name, file_format=".pdf")
