"""Methods for plotting DiffAE PC sensitivity to pixel noise in crops."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from endo_pipeline.io import save_plot_to_path
from endo_pipeline.library.model.crop_noise_sensitivity import CROP_KIND_NOISE
from endo_pipeline.library.visualize.crop_shift_sensitivity import plot_pc_delta_bars
from endo_pipeline.library.visualize.figure_utils import make_contact_sheet
from endo_pipeline.settings.figures import FONTSIZE_XSMALL


def plot_crop_noise_examples(
    example_crops: np.ndarray,
    column_titles: list[str],
    row_titles: list[str],
    output_path: Path,
    file_name: str = "crop_noise_examples",
    panel_size: float = 0.5,
) -> None:
    """
    Plot rows of example crops with every crop variant side by side.

    Only the first channel is shown. All panels in a row use the same contrast, set from the 1st
    and 99th percentiles of the first panel in the row (the unnoised crop), so that noise does not
    change the contrast.

    Parameters
    ----------
    example_crops
        Example crops with shape (row, variant, channel, y, x), for example one row per dataset
        from `get_example_crops`.
    column_titles
        Title of each variant column.
    row_titles
        Title of each row.
    output_path
        Directory where the plot is saved.
    file_name
        Name of the saved plot, without extension.
    panel_size
        Width and height of each crop panel in inches.
    """

    num_rows, num_columns = example_crops.shape[:2]
    panels = list(example_crops[:, :, 0].reshape(-1, *example_crops.shape[-2:]))

    fig = make_contact_sheet(
        panels,
        max_rows=num_rows,
        max_cols=num_columns,
        col_titles=column_titles,
        row_titles=row_titles,
        font_size=FONTSIZE_XSMALL,
        gridspec_kwargs={"wspace": 0.05, "hspace": 0.05},
        fig_kwargs={"figsize": (panel_size * num_columns + 0.5, panel_size * num_rows + 0.3)},
    )

    for row in range(num_rows):
        vmin, vmax = np.percentile(panels[row * num_columns], (1, 99))
        for ax in fig.axes[row * num_columns : (row + 1) * num_columns]:
            ax.images[0].set_clim(vmin, vmax)
        # Horizontal row titles, since rotated titles are longer than a row is tall
        fig.axes[row * num_columns].yaxis.label.set(rotation=0, ha="right", va="center")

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
    figure_size: tuple[float, float] = (4.5, 2.5),
) -> None:
    """
    Plot PC changes from pixel noise next to the next-frame change.

    All changes are relative to the unnoised crop. Bars show the median change as a percent of the
    PC standard deviation, and error bars show the interquartile range. A dashed line separates the
    noise conditions from the next-frame reference.

    Parameters
    ----------
    deltas
        PC changes of the noised and next-frame crops from `calculate_crop_noise_deltas`.
    pc_columns
        PC column names to plot.
    output_path
        Directory where the plot is saved.
    file_name
        Name of the saved plot, without extension.
    figure_size
        Size of the figure as (width, height) in inches.
    """

    num_noise_conditions = deltas.loc[deltas["kind"] == CROP_KIND_NOISE, "condition"].nunique()

    fig, ax = plt.subplots(figsize=figure_size)
    plot_pc_delta_bars(ax, deltas, pc_columns, separator_index=num_noise_conditions)
    ax.set_xlabel("Pixels noised")
    ax.legend()

    save_plot_to_path(fig, output_path, file_name, file_format=".png", show_and_close=False)
    save_plot_to_path(fig, output_path, file_name, file_format=".pdf")
