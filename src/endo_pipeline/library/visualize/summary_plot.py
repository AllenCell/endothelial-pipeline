"""Methods for plotting summaries of values across datasets."""

import logging
from itertools import groupby
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.transforms import blended_transform_factory

from endo_pipeline.configs import DatasetConfig, load_dataset_config
from endo_pipeline.io import join_sorted_strings, load_dataframe, save_plot_to_path
from endo_pipeline.library.analyze.dataframe_filtering import (
    filter_dataframe_by_shear_stress,
    filter_dataframe_by_stability,
    filter_dataframe_to_flow_condition_by_timepoint,
    filter_dataframe_to_steady_state,
)
from endo_pipeline.library.analyze.migration_coherence.optical_flow_feature import (
    add_binned_mean_to_fixed_points,
    add_optical_flow_features,
)
from endo_pipeline.library.visualize.diffae_features.dynamics import (
    make_legend_handles_for_fixed_pts,
)
from endo_pipeline.library.visualize.figures import figure_panel
from endo_pipeline.manifests import DataframeManifest
from endo_pipeline.settings import plot_defaults
from endo_pipeline.settings.bootstrap_fixed_points import BOOTSTRAP_THRESHOLD
from endo_pipeline.settings.column_metadata import COLUMN_METADATA, ColumnMetadata
from endo_pipeline.settings.column_names import ColumnName
from endo_pipeline.settings.column_names import ColumnNameTemplate as ColumnTemplate
from endo_pipeline.settings.dynamics_workflows import (
    DYNAMICS_COLUMN_NAMES,
    METADATA_COLUMNS_TO_KEEP,
    POLAR_ANGLE_PERIOD,
)
from endo_pipeline.settings.figures import (
    FONTSIZE_MEDIUM,
    FONTSIZE_SMALL,
    FONTSIZE_XSMALL,
    MAX_FIGURE_WIDTH,
)
from endo_pipeline.settings.flow_field_dataframes import StabilityLabel
from endo_pipeline.settings.summary_plot import (
    CELL_LINE_BRACKET_LABEL_MAP,
    COLOR_PALETTE,
    DATASET_COLOR_MAP,
)
from endo_pipeline.settings.unicode import UnicodeCharacters as Unicode

if TYPE_CHECKING:
    from endo_pipeline.settings.column_names import ColumnNameType


logger = logging.getLogger(__name__)

SummaryPlotAxisMode = Literal["dataset", "shear_stress", "cell_line", "replicate"]
"""Type hint for summary plot axis modes."""

SummaryPlotStyleMode = Literal["dataset", "stability"]
"""Type hint for summary plot style modes."""

DEFAULT_SUMMARY_COLUMN_NAMES: list["ColumnNameType"] = [
    ColumnName.DiffAEData.POLAR_ANGLE,
    ColumnName.DiffAEData.POLAR_RADIUS,
    ColumnName.DiffAEData.PC3_FLIPPED,
    ColumnName.OpticalFlow.UNIT_VECTOR_MEAN,
    ColumnName.OpticalFlow.SPEED_MEAN,
]
"""List of default summary plot column names."""

BINNED_MEAN_FEATURES = [
    ColumnName.OpticalFlow.UNIT_VECTOR_MEAN,
    ColumnName.OpticalFlow.SPEED_MEAN,
]
"""List of columns where mean is calculated for bin around the fixed point."""

SUMMARY_MODE_X_AXIS_SUP_LABELS: dict[SummaryPlotAxisMode, str] = {
    "dataset": f"Dataset date (shear stress dyn/cm{Unicode.SQUARED})",
    "shear_stress": f"Shear stress (dyn/cm{Unicode.SQUARED})",
    "cell_line": "",
    "replicate": f"Shear stress (dyn/cm{Unicode.SQUARED})",
}
"""Mapping of summary plot axis mode to X axis super labels."""

SUMMARY_MODE_COLUMN_NAME: dict[SummaryPlotAxisMode, str] = {
    "dataset": ColumnName.DATASET,
    "shear_stress": "_shear_stress_category",
    "cell_line": ColumnName.DATASET,
    "replicate": ColumnName.DATASET,
}
"""Mapping of summary plot axis mode to column names."""


def _convert_polar_angle_to_nematic_order(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert polar angle to nematic order in the given dataframe.

    Converts polar angle columns (e.g. `"polar_angle"`,
    `"polar_angle_cluster_mean"`) to nematic order using the transformation:

    ..math::
        S = cos(2*theta)

    Also applies the chain rule for error propagation to approximate confidence
    intervals for the nematic order based on the polar angle confidence
    intervals. For example, the upper CI for the nematic order is approximated
    as:

    ..math::
        CI_{upper}^S = S_{mean} + |f'(theta_{mean})| * (theta_{CI_{upper}} -
        theta_{mean})
    """
    for column_template in [
        ColumnTemplate.BASELINE_FIXED_POINT,
        ColumnTemplate.BOOTSTRAP_CLUSTER_MEAN,
    ]:
        df[column_template % ColumnName.DiffAEData.NEMATIC_ORDER] = df[
            column_template % ColumnName.DiffAEData.POLAR_ANGLE
        ].apply(lambda theta: (np.cos(2 * theta)))

    # Use chain rule to approximate transformed confidence intervals for nematic
    # order based on polar angle CIs:
    #    S_CI_upper = S_mean + |f'(theta_mean)| * (theta_CI_upper - theta_mean)
    #    S_CI_lower = S_mean + |f'(theta_mean)| * (theta_CI_lower - theta_mean)
    # where S_mean = cos(2*theta_mean) is the nematic order at the mean angle, and
    # f'(theta) = -2*sin(2*theta) is the derivative of the nematic order function.
    for ci_type in [ColumnTemplate.BOOTSTRAP_CI_LOWER, ColumnTemplate.BOOTSTRAP_CI_UPPER]:
        angle_mean_col = ColumnTemplate.BOOTSTRAP_CLUSTER_MEAN % ColumnName.DiffAEData.POLAR_ANGLE
        angle_ci_col = ci_type % ColumnName.DiffAEData.POLAR_ANGLE
        nematic_mean_col = (
            ColumnTemplate.BOOTSTRAP_CLUSTER_MEAN % ColumnName.DiffAEData.NEMATIC_ORDER
        )
        nematic_ci_col = ci_type % ColumnName.DiffAEData.NEMATIC_ORDER

        for idx, row in df.iterrows():
            theta_mean = row[angle_mean_col]
            theta_ci = row[angle_ci_col]
            nematic_mean = row[nematic_mean_col]
            # Compute the derivative f'(theta) at the mean angle
            f_prime = np.abs(-2 * np.sin(2 * theta_mean))
            # Compute the circular/unwrapped difference between the CI angle and
            # the mean angle to avoid issues with angle wrapping around the periodic boundary.
            circ_diff = np.diff(np.unwrap([theta_mean, theta_ci], period=POLAR_ANGLE_PERIOD))[-1]
            # Approximate the nematic order CI using the chain rule
            nematic_bound = nematic_mean + f_prime * circ_diff
            # clip the nematic CI to the valid range of [-1, 1]
            if ci_type == ColumnTemplate.BOOTSTRAP_CI_LOWER:
                df.at[idx, nematic_ci_col] = max(nematic_bound, -1)
            else:
                df.at[idx, nematic_ci_col] = min(nematic_bound, 1)

    return df


def build_color_by_column_mappable(
    df: pd.DataFrame,
    color_by_column: "ColumnNameType",
) -> tuple[cm.ScalarMappable | None, str, ColumnMetadata | None]:
    """
    Build a ScalarMappable for continuous coloring by a dataframe column.

    Returns the scalar mappable (or None if the column isn't in df), the
    resolved column name (with ``mean_`` prefix if needed), and the column
    metadata object for labeling the colorbar.
    """
    color_column_metadata = COLUMN_METADATA.get(color_by_column)
    plotting_column: str = (
        f"mean_{color_by_column}"
        if color_by_column in BINNED_MEAN_FEATURES
        else str(color_by_column)
    )
    if plotting_column in df.columns:
        # Use viridis for speed, cyan-to-magenta for everything else
        if color_by_column == ColumnName.OpticalFlow.SPEED_MEAN:
            cmap = plt.get_cmap("viridis")
        else:
            cmap = mcolors.LinearSegmentedColormap.from_list("cyan_magenta", ["cyan", "magenta"])
        # Use column metadata min/max if available, else fall back to data range
        vmin = (
            float(color_column_metadata.min)
            if color_column_metadata and isinstance(color_column_metadata.min, (int, float))
            else float(df[plotting_column].min())
        )
        vmax = (
            float(color_column_metadata.max)
            if color_column_metadata and isinstance(color_column_metadata.max, (int, float))
            else float(df[plotting_column].max())
        )
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
        scalar_mappable = cm.ScalarMappable(norm=norm, cmap=cmap)
        scalar_mappable.set_array([])
    else:
        scalar_mappable = None
    return scalar_mappable, plotting_column, color_column_metadata


def _get_tick_labels(
    axis_mode: SummaryPlotAxisMode,
    unique_categories: list[str],
    dataset_configs: dict,
) -> list[str]:
    """Get tick labels for the x axis based on the selected axis mode."""
    if axis_mode == "dataset":
        return [
            f"{dataset_configs[cat].date} ({dataset_configs[cat].flow_conditions[-1].shear_stress_bin})"
            for cat in unique_categories
        ]
    elif axis_mode == "cell_line":
        return [str(dataset_configs[cat].replicate_number or "") for cat in unique_categories]
    elif axis_mode == "replicate":
        return [str(dataset_configs[cat].replicate_number or "") for cat in unique_categories]
    return unique_categories


def _compute_replicate_positions(
    unique_categories: list[str],
    dataset_configs: dict,
    gap: float = 0.25,
    group_by: Literal["shear_stress", "cell_line"] = "shear_stress",
) -> dict[str, float]:
    """Compute x-positions for replicate mode with gaps between groups.

    Parameters
    ----------
    unique_categories
        Ordered list of dataset names as they appear on the x-axis.
    dataset_configs
        Mapping of dataset name to its ``DatasetConfig``.
    gap
        Extra space inserted between consecutive groups.
    group_by
        What to group by when inserting gaps: "shear_stress" groups by
        (bin, stability), "cell_line" groups by cell line name.

    Returns
    -------
    dict
        Mapping of dataset name to its x-position.
    """

    if group_by == "cell_line":
        group_keys = [dataset_configs[cat].cell_lines[0] for cat in unique_categories]
    else:
        group_keys = [
            (
                dataset_configs[cat].flow_conditions[-1].shear_stress_bin,
                dataset_configs[cat].stability_category or "monostable",
            )
            for cat in unique_categories
        ]

    return compute_positions_from_group_keys(unique_categories, group_keys, gap)


def compute_positions_from_group_keys(
    categories: list[str],
    group_keys: list,
    gap: float = 0.25,
) -> dict[str, float]:
    """Compute x-positions with an extra gap between consecutive groups.

    Parameters
    ----------
    categories
        Ordered list of categories as they appear on the x-axis.
    group_keys
        Group key for each category (same length and order as ``categories``).
    gap
        Extra space inserted between consecutive groups.

    Returns
    -------
    dict
        Mapping of category to its x-position.
    """

    positions: dict[str, float] = {}
    x = 0.0
    prev_key = None
    for cat, key in zip(categories, group_keys, strict=False):
        if prev_key is not None and key != prev_key:
            x += gap
        positions[cat] = x
        x += 0.6
        prev_key = key
    return positions


def _draw_bracket(
    ax: Axes,
    x_start: float,
    x_end: float,
    label: str,
    fontsize: float = FONTSIZE_SMALL,
    sub_label: str | None = None,
    rotation: float = 0,
) -> None:
    """Draw a U-shaped bracket below the x-axis with a centered label.

    Parameters
    ----------
    ax
        Axes to draw on.
    x_start
        Left-most data x-position of the group.
    x_end
        Right-most data x-position of the group.
    label
        Primary text label centered below the bracket.
    fontsize
        Font size for the primary label.
    sub_label
        Optional secondary label drawn below the primary in a smaller font.
    rotation
        Rotation angle in degrees for the primary label.
    """
    trans = blended_transform_factory(ax.transData, ax.transAxes)
    fig = ax.get_figure()
    fig_height = fig.get_figheight() if isinstance(fig, plt.Figure) else 3.0
    ax_height_inches = ax.get_position().height * fig_height
    bracket_y = -0.25 / ax_height_inches
    cap_height = 0.02
    bracket_left = x_start - 0.2
    bracket_right = x_end + 0.2
    center = (x_start + x_end) / 2.0

    ax.plot(
        [bracket_left, bracket_left, bracket_right, bracket_right],
        [bracket_y + cap_height, bracket_y, bracket_y, bracket_y + cap_height],
        transform=trans,
        color="black",
        lw=0.8,
        clip_on=False,
        solid_capstyle="round",
    )

    label_y = bracket_y - 0.04
    ax.text(
        center,
        label_y,
        label,
        transform=trans,
        ha="right" if rotation else "center",
        va="top",
        fontsize=fontsize,
        rotation=rotation,
        rotation_mode="anchor",
        clip_on=False,
    )
    if sub_label is not None:
        ax.text(
            center,
            label_y - 0.15,
            sub_label,
            transform=trans,
            ha="center",
            va="top",
            fontsize=FONTSIZE_XSMALL,
            clip_on=False,
        )


def _add_shear_stress_brackets(
    ax: Axes,
    unique_categories: list[str],
    dataset_configs: dict,
    positions: dict[str, float],
) -> None:
    """Draw brackets below the x-axis grouping replicates by shear stress bin and stability.

    Parameters
    ----------
    ax
        Axes to annotate.
    unique_categories
        Ordered list of dataset names as they appear on the x-axis.
    dataset_configs
        Mapping of dataset name to its ``DatasetConfig``.
    positions
        Mapping of dataset name to its x-position (with gaps).
    """
    group_keys = [
        (
            dataset_configs[cat].flow_conditions[-1].shear_stress_bin,
            dataset_configs[cat].stability_category or "monostable",
        )
        for cat in unique_categories
    ]
    draw_shear_stress_brackets(ax, unique_categories, group_keys, positions)


def draw_shear_stress_brackets(
    ax: Axes,
    unique_categories: list[str],
    group_keys: list[tuple[int, str]],
    positions: dict[str, float],
) -> None:
    """Draw brackets below the x-axis for consecutive groups of (bin, stability) keys.

    Parameters
    ----------
    ax
        Axes to annotate.
    unique_categories
        Ordered list of categories as they appear on the x-axis.
    group_keys
        ``(shear_stress_bin, stability)`` for each category (same length and
        order as ``unique_categories``).
    positions
        Mapping of category to its x-position (with gaps).
    """

    idx = 0
    for (ss_bin, stability), group in groupby(group_keys):
        group_size = sum(1 for _ in group)
        group_cats = unique_categories[idx : idx + group_size]
        x_start = positions[group_cats[0]]
        x_end = positions[group_cats[-1]]

        # If this shear stress bin has both mono and bistable groups, add a sub-label
        bin_has_both = any(gk[0] == ss_bin and gk[1] != stability for gk in group_keys)
        sub_label = f" ({'bi' if stability == 'bistable' else 'mono'})" if bin_has_both else None
        _draw_bracket(ax, x_start, x_end, label=f"{ss_bin}", sub_label=sub_label)
        idx += group_size


def _add_cell_line_brackets(
    ax: Axes,
    unique_categories: list[str],
    dataset_configs: dict,
    positions: dict[str, float],
) -> None:
    """Draw brackets below the x-axis grouping replicates by cell line."""
    group_keys = [dataset_configs[cat].cell_lines[0] for cat in unique_categories]

    idx = 0
    for cell_line, group in groupby(group_keys):
        group_size = sum(1 for _ in group)
        group_cats = unique_categories[idx : idx + group_size]
        x_start = positions[group_cats[0]]
        x_end = positions[group_cats[-1]]

        label = CELL_LINE_BRACKET_LABEL_MAP.get(cell_line, cell_line)
        _draw_bracket(ax, x_start, x_end, label=label, fontsize=FONTSIZE_XSMALL, rotation=45)
        idx += group_size


def sort_and_categorize_datasets(
    df: pd.DataFrame,
    axis_mode: SummaryPlotAxisMode,
    category_column: str,
    category_order: list[str] | None,
    dataset_configs: dict,
    unique_datasets,
) -> tuple[pd.DataFrame, list[str], dict[str, float]]:
    """Sort datasets and compute positions based on axis mode.

    Returns the modified dataframe, unique_categories list, and positions dict.
    """
    # Order datasets within each shear stress bin by fixed point count:
    # 15 dyn: bistable (2 FPs) first; all others: monostable (1 FP) first
    fp_counts = df.groupby(ColumnName.DATASET, observed=False).size()
    shear_bins = {
        cfg.name: cfg.flow_conditions[-1].shear_stress_bin for cfg in dataset_configs.values()
    }
    bistable_first = {15}  # shear bins where bistable datasets come first
    dataset_sort_key = {
        ds: (
            shear_bins.get(str(ds), 0),
            -count if shear_bins.get(str(ds)) in bistable_first else count,
        )
        for ds, count in fp_counts.items()
    }
    sorted_datasets = sorted(dataset_sort_key, key=lambda d: dataset_sort_key[d])

    # For "replicate" axis mode, order by shear_stress_bin, stability, then replicate_number
    # Within 12 dyn: monostable first; within 15 dyn: bistable first
    if axis_mode == "replicate":
        sorted_datasets = sorted(
            [str(ds) for ds in unique_datasets],
            key=lambda ds: (
                dataset_configs[ds].flow_conditions[-1].shear_stress_bin,
                # 15 dyn: bistable first; all others: monostable first
                (dataset_configs[ds].stability_category or "monostable")
                != (
                    "bistable"
                    if dataset_configs[ds].flow_conditions[-1].shear_stress_bin == 15
                    else "monostable"
                ),
                dataset_configs[ds].replicate_number or 0,
            ),
        )
        dataset_category = pd.CategoricalDtype(categories=sorted_datasets, ordered=True)
        df[category_column] = df[category_column].astype(dataset_category)
    elif axis_mode == "cell_line":
        sorted_datasets = sorted(
            unique_datasets,
            key=lambda ds: (
                dataset_configs[ds].cell_lines[0],
                dataset_configs[ds].replicate_number or 0,
            ),
        )
        dataset_category = pd.CategoricalDtype(categories=sorted_datasets, ordered=True)
        df[category_column] = df[category_column].astype(dataset_category)
    elif axis_mode == "dataset":
        dataset_category = pd.CategoricalDtype(categories=sorted_datasets, ordered=True)
        df[category_column] = df[category_column].astype(dataset_category)
    elif category_order is not None:
        dataset_category = pd.CategoricalDtype(categories=category_order, ordered=True)
        df[category_column] = df[category_column].astype(dataset_category)

    # Sort: category first, then dataset order within each category
    ds_dtype = pd.CategoricalDtype(categories=sorted_datasets, ordered=True)
    df[ColumnName.DATASET] = df[ColumnName.DATASET].astype(ds_dtype)
    df = df.sort_values([category_column, ColumnName.DATASET])
    unique_categories = list(dict.fromkeys(df[category_column]))

    # Compute x-positions: add gaps between groups in replicate/cell_line mode
    if axis_mode == "replicate":
        positions = _compute_replicate_positions(
            unique_categories, dataset_configs, group_by="shear_stress"
        )
    elif axis_mode == "cell_line":
        positions = _compute_replicate_positions(
            unique_categories, dataset_configs, group_by="cell_line"
        )
    else:
        positions = {cat: float(i) for i, cat in enumerate(unique_categories)}

    return df, unique_categories, positions


def _configure_replicate_axis(
    ax: Axes,
    unique_categories: list[str],
    dataset_configs: dict[str, DatasetConfig],
    positions: dict[str, float],
    scalar_mappable,
    marker_size_legend: int,
    show_legend: bool = True,
    highlight_bistable: bool = True,
) -> None:
    """Add legend, grey background, and brackets for replicate axis mode."""
    from matplotlib.lines import Line2D

    if scalar_mappable is None and show_legend:
        legend_handles: list = [
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor="steelblue",
                markeredgecolor="black",
                markeredgewidth=0.6,
                markersize=marker_size_legend,
                label="Monostable",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor="coral",
                markeredgecolor="black",
                markeredgewidth=0.6,
                markersize=marker_size_legend,
                label="Bistable",
            ),
        ]
        ax.legend(handles=legend_handles, fontsize=FONTSIZE_SMALL)

    if highlight_bistable:
        # Add transparent grey background spanning all bistable datasets
        _bistable_positions = [
            positions[cat]
            for cat in unique_categories
            if (dataset_configs[cat].stability_category or "monostable") == "bistable"
        ]
        if _bistable_positions:
            _x_left = min(_bistable_positions) - 0.4
            _x_right = max(_bistable_positions) + 0.4
            ax.axvspan(_x_left, _x_right, color="lightgrey", alpha=0.4, zorder=0)

    # Add brackets and reduce tick size
    ax.tick_params(axis="x", labelsize=FONTSIZE_XSMALL)
    _add_shear_stress_brackets(ax, unique_categories, dataset_configs, positions)


def add_error_bar_bounds(df: pd.DataFrame, column_name: "ColumnNameType | str") -> float:
    """
    Add ``_lower_bound`` and ``_upper_bound`` error bar columns to the dataframe.

    Bounds are computed from the bootstrap confidence interval columns for
    ``column_name`` if both exist, otherwise they are set to zero.

    Returns
    -------
    :
        Scale factor for error bar caps (zero if no confidence intervals).
    """

    ci_lower_col = ColumnTemplate.BOOTSTRAP_CI_LOWER % column_name
    ci_upper_col = ColumnTemplate.BOOTSTRAP_CI_UPPER % column_name

    if ci_lower_col in df and ci_upper_col in df:
        df["_lower_bound"] = (df[column_name] - df[ci_lower_col]).clip(lower=0)
        df["_upper_bound"] = (df[ci_upper_col] - df[column_name]).clip(lower=0)
        return 0.75

    df["_lower_bound"] = 0
    df["_upper_bound"] = 0
    return 0.0


def draw_error_bar_markers(
    ax: Axes,
    x_values: pd.Series | list[float],
    y_values: pd.Series,
    colors: list,
    markers: list,
    lower_bounds: pd.Series,
    upper_bounds: pd.Series,
    marker_size_plot: float,
    capsize_scale: float,
    alpha: float | None = None,
    zorder: float = 3,
) -> None:
    """
    Draw one marker with error bars for each point.

    This function handles the fact that the `errorbar` function in Matplotlib
    does not handle multiple colors or marker styles for individual points, so
    this function iterates over each point individually and calls `errorbar` with
    the appropriate color and marker style for that point.

    Parameters
    ----------
    ax
        Axes instance for plotting.
    x_values
        X-coordinates of points to plot.
    y_values
        Y-coordinates of points to plot.
    colors
        List of colors for the markers.
    markers
        List of marker styles for the points.
    lower_bounds
        Lower bounds for the error bars on each point.
    upper_bounds
        Upper bounds for the error bars on each point.
    marker_size_plot
        Size of the markers in the plot.
    capsize_scale
        Scale factor for the error bar caps.
    alpha
        Transparency level for the markers and error bars.
    zorder
        Z-order for the markers and error bars.
    """

    for x, y, color, marker, lower, upper in zip(
        x_values, y_values, colors, markers, lower_bounds, upper_bounds, strict=True
    ):
        ax.errorbar(
            x,
            y,
            yerr=[[lower], [upper]],
            fmt=marker,
            color=color,
            markeredgecolor="black",
            markeredgewidth=0.6,
            markersize=marker_size_plot,
            capsize=marker_size_plot * capsize_scale,
            elinewidth=0.8,
            ecolor="black",
            alpha=alpha,
            zorder=zorder,
        )


def _plot_cross_dataset_summary_for_column(
    df: pd.DataFrame,
    ax: Axes,
    column_name: "ColumnNameType",
    category_order: list[str] | None = None,
    axis_mode: SummaryPlotAxisMode = "dataset",
    style_mode: SummaryPlotStyleMode = "dataset",
    marker_size_plot: float = 4.2,
    marker_size_legend: int = 4,
    jitter_width: float = 0.05,
    color_by_column: "ColumnNameType | None" = None,
    point_color: str | None = None,
    ylabel_rotation: float = 0,
    ylabel_horizontal_alignment: Literal["left", "center", "right"] = "left",
    ylabel_vertical_alignment: Literal["top", "center", "bottom"] = "center",
    yaxis_for_fixed_points: bool = True,
    highlight_bistable: bool = True,
) -> None:
    """
    Plot cross dataset summary for given column name and summary mode.

    Parameters
    ----------
    df
        Dataframe containing features for summary plot.
    ax
        Axes instance for plotting summary.
    column_name
        Feature column name.
    category_order
        Optional order for the categories in the plot.
    axis_mode
        Select the axis mode for the summary plot.
    style_mode
        Select the style mode for the summary plot.
    marker_size_plot
        Size of the markers in the plot.
    marker_size_legend
        Size of the markers in the legend.
    jitter_width
        Width of the jitter applied to points in the same category bin.
    color_by_column
        Optional column name whose values are mapped to a continuous
        cyan-to-magenta colormap. When provided, overrides the discrete
        coloring from ``style_mode`` while preserving all other behavior
        (axis mode, markers, error bars, etc.).
    ylabel_rotation
        Rotation angle for y axis label.
    ylabel_horizontal_alignment
        Horizontal alignment for y axis label.
    ylabel_vertical_alignment
        Vertical alignment for y axis label.
    yaxis_for_fixed_points
        If True then add a * to the y axis label to denote it is for fixed points.
    highlight_bistable
        True to add a transparent grey background spanning all bistable datasets.
    """

    # Load dataset configs for all unique datasets in summary data
    unique_datasets = df[ColumnName.DATASET].unique()
    dataset_configs = {dataset: load_dataset_config(dataset) for dataset in unique_datasets}

    # Create color and marker mapping based on selected style mode
    if axis_mode == "replicate":
        # Use dataset-level stability_category for styling in replicate mode
        style_column = "_dataset_stability"
        stability_map = {
            ds: cfg.stability_category or "monostable" for ds, cfg in dataset_configs.items()
        }
        df[style_column] = df[ColumnName.DATASET].map(stability_map)
        color_map = {"monostable": "steelblue", "bistable": "coral"}
        marker_map = {"monostable": "o", "bistable": "o"}
    elif style_mode == "dataset":
        style_column = ColumnName.DATASET
        color_map = {
            dataset: DATASET_COLOR_MAP.get(dataset, COLOR_PALETTE[i % len(COLOR_PALETTE)])
            for i, dataset in enumerate(unique_datasets)
        }
        marker_map = dict.fromkeys(unique_datasets, "o")
    elif style_mode == "stability":
        style_column = ColumnName.FIXED_POINT_STABILITY
        color_map = {
            key: style.color for key, style in plot_defaults.FIXED_POINT_PLOT_STYLE.items()
        }
        marker_map = {
            key: style.marker for key, style in plot_defaults.FIXED_POINT_PLOT_STYLE.items()
        }
    else:
        raise ValueError(f"Summary plot style mode '{style_mode}' is not supported")

    # Build continuous colormap if color_by_column is provided (overrides style_mode colors)
    plotting_column: str | None = None
    if color_by_column is not None:
        scalar_mappable, plotting_column, _ = build_color_by_column_mappable(df, color_by_column)
    else:
        scalar_mappable = None

    # Get the category column name for the selected axis mode
    category_column = SUMMARY_MODE_COLUMN_NAME.get(axis_mode)
    if category_column is None:
        raise ValueError(f"Summary plot axis mode '{axis_mode}' is not supported")

    # Add category column for selected axis mode based on dataset (if needed)
    if axis_mode == "shear_stress":
        shear_stress_map = {
            dataset_config.name: dataset_config.flow_conditions[-1].shear_stress_bin
            for dataset_config in dataset_configs.values()
        }
        df[category_column] = df[ColumnName.DATASET].map(shear_stress_map)

    # Sort datasets, apply category ordering, compute x-positions
    df, unique_categories, _positions = sort_and_categorize_datasets(
        df,
        axis_mode,
        category_column,
        category_order,
        dataset_configs,
        unique_datasets,
    )

    # Get category labels for the selected axis mode
    tick_labels = _get_tick_labels(axis_mode, unique_categories, dataset_configs)

    # Get column metadata from base name and then adjust column name if the
    # column is a binned mean feature
    column_metadata = COLUMN_METADATA[column_name]
    column_name = f"mean_{column_name}" if column_name in BINNED_MEAN_FEATURES else column_name

    # Add error bar bounds (if confidence intervals are available)
    capsize_scale = add_error_bar_bounds(df, column_name)

    # Iterate through each category to plot points and (if available) error
    # bars. Points are colored based on selected style mode while position on
    # the x axis is determined by the selected axis mode
    for category, category_df in df.groupby(category_column, observed=True):
        # Get position for the dataset based on position map
        index = _positions[str(category)]

        # Assign jitter offsets per-dataset so points from the same dataset
        # share the same horizontal position within a category bin
        unique_datasets_in_category = category_df[ColumnName.DATASET].unique()
        num_datasets = len(unique_datasets_in_category)
        dataset_offsets = (
            {unique_datasets_in_category[0]: 0}
            if num_datasets == 1
            else dict(
                zip(
                    unique_datasets_in_category,
                    np.linspace(-jitter_width, jitter_width, num_datasets),
                    strict=True,
                )
            )
        )
        x_values = [index + dataset_offsets[ds] for ds in category_df[ColumnName.DATASET]]

        # Get y values based on feature column
        y_values = category_df[column_name]

        # Get marker and color based on style column or color_by_column
        colors: list = (
            [point_color] * len(category_df)
            if point_color is not None
            else (
                [scalar_mappable.to_rgba(val) for val in category_df[plotting_column]]
                if scalar_mappable is not None and plotting_column is not None
                else category_df[style_column].map(color_map).tolist()
            )
        )
        markers = [marker_map[col] for col in category_df[style_column]]

        # Get lower and upper bounds for points in the category
        lower_bounds = category_df["_lower_bound"]
        upper_bounds = category_df["_upper_bound"]

        draw_error_bar_markers(
            ax,
            x_values,
            y_values,
            colors,
            markers,
            lower_bounds,
            upper_bounds,
            marker_size_plot=marker_size_plot,
            capsize_scale=capsize_scale,
        )

    # Include legend if using stability style mode (only when not overridden)
    if style_mode == "stability" and scalar_mappable is None and point_color is None:
        legend_handles = make_legend_handles_for_fixed_pts(
            fpt_stabilities=df[ColumnName.FIXED_POINT_STABILITY].unique().tolist(),
            marker_size=marker_size_legend,
        )
        ax.legend(handles=legend_handles, fontsize=FONTSIZE_SMALL)

    # Add replicate mode decorations (legend, grey background, brackets)
    if axis_mode == "replicate":
        _configure_replicate_axis(
            ax,
            unique_categories,
            dataset_configs,
            _positions,
            scalar_mappable,
            marker_size_legend,
            show_legend=point_color is None,
            highlight_bistable=highlight_bistable,
        )

    # Add cell line brackets below x-axis
    if axis_mode == "cell_line":
        ax.tick_params(axis="x", labelsize=FONTSIZE_XSMALL)
        _add_cell_line_brackets(ax, unique_categories, dataset_configs, _positions)

    # Set x axis ticks to category positions
    category_positions = [_positions[cat] for cat in unique_categories]
    ax.set_xticks(category_positions)

    # Rotate x axis category labels if the label is more than 10 characters
    if len(str(tick_labels[0])) > 5:
        ax.set_xticklabels(tick_labels, rotation=45, ha="right")
    else:
        ax.set_xticklabels(tick_labels)

    # Set the x axis limits with padding to avoid cutting of jittered points
    x_padding = 0.5
    ax.set_xlim(category_positions[0] - x_padding, category_positions[-1] + x_padding)

    format_value_axis(
        ax,
        column_name,
        column_metadata,
        ylabel_rotation=ylabel_rotation,
        ylabel_horizontal_alignment=ylabel_horizontal_alignment,
        ylabel_vertical_alignment=ylabel_vertical_alignment,
        yaxis_for_fixed_points=yaxis_for_fixed_points,
    )


def format_value_axis(
    ax: Axes,
    column_name: "ColumnNameType | str",
    column_metadata: ColumnMetadata,
    ylabel_rotation: float = 0,
    ylabel_horizontal_alignment: Literal["left", "center", "right"] = "left",
    ylabel_vertical_alignment: Literal["top", "center", "bottom"] = "center",
    yaxis_for_fixed_points: bool = True,
) -> None:
    """
    Format the y axis (ticks, limits, label, grid) of a summary plot panel.

    Parameters
    ----------
    ax
        Axes to format.
    column_name
        Plotted column name (including any ``mean_`` prefix).
    column_metadata
        Column metadata for the plotted feature.
    ylabel_rotation
        Rotation angle for y axis label.
    ylabel_horizontal_alignment
        Horizontal alignment for y axis label.
    ylabel_vertical_alignment
        Vertical alignment for y axis label.
    yaxis_for_fixed_points
        If True then add a * to the y axis label to denote it is for fixed points.
    """

    # Set y ticks if they are available for the given column
    if column_metadata.ticks is not None:
        ax.set_yticks(column_metadata.ticks)

    # Set y labels if they are available for the given column
    if column_metadata.tick_labels is not None:
        ax.set_yticklabels(column_metadata.tick_labels)

    # Set y limits: use POLAR_THETA_RANGE for polar angle, else column metadata min/max
    if column_name == ColumnName.DiffAEData.POLAR_ANGLE:
        ax.set_ylim(plot_defaults.SUMMARY_PLOT_THETA_RANGE)
    else:
        y_min = (
            float(column_metadata.min) if isinstance(column_metadata.min, (int, float)) else None
        )
        y_max = (
            float(column_metadata.max) if isinstance(column_metadata.max, (int, float)) else None
        )
        if y_min is not None or y_max is not None:
            ax.set_ylim(y_min, y_max)
    ax.autoscale_view(scaley=False)

    # Add y axis label and grid lines
    y_axis_label = column_metadata.label or str(column_name)

    ax.set_ylabel(
        f"{y_axis_label}$^*$" if yaxis_for_fixed_points else y_axis_label,
        rotation=ylabel_rotation,
        ha=ylabel_horizontal_alignment,
        va=ylabel_vertical_alignment,
    )
    ax.grid(axis="y", alpha=0.3)


@figure_panel("Plot cross-replicate summary of fixed point locations.")
def plot_cross_dataset_summaries(
    df: pd.DataFrame,
    output_path: Path,
    column_names: list["ColumnNameType"] | None = None,
    axis_mode: SummaryPlotAxisMode = "dataset",
    style_mode: SummaryPlotStyleMode = "dataset",
    category_order: list[str] | None = None,
    subplot_layout: Literal["horizontal", "vertical"] = "horizontal",
    figure_size: tuple[float, float] = (MAX_FIGURE_WIDTH, 3),
    jitter_width: float = 0.05,
    convert_angle_to_nematic: bool = False,
    color_by_column: "ColumnNameType | None" = None,
    point_color: str | None = None,
    colorbar_multiline_label: bool = False,
    colorbar_location: Literal["right", "bottom"] = "right",
    ylabel_rotation: float = 0,
    ylabel_horizontal_alignment: Literal["left", "center", "right"] = "left",
    ylabel_vertical_alignment: Literal["top", "center", "bottom"] = "center",
    yaxis_for_fixed_points: bool = True,
    highlight_bistable: bool = True,
) -> Path:
    """
    Plot cross dataset summaries for given columns in selected plot mode.

    **Summary plot axis modes**

    The `axis_mode` parameter controls the categories used on the x axis of the
    summary plot. The options are:

    - `dataset` = each dataset is a separate category
    - `shear_stress` = each shear stress bin is a separate category (multiple
      datasets may fall into the same shear stress bin)
    - `cell_line` = each cell line is a separate category (multiple datasets may
      fall into the same cell line bin)

    **Summary plot style modes**

    The `style_mode` parameter controls how the points in the summary plot are
    styled. The options are:

    - `dataset` = each point is uniquely colored by dataset
    - `stability` = each point is assigned a color and marker shape based on
      stability (dataframe must a `ColumnName.FIXED_POINT_STABILITY` column)

    **Subplot layout specification**

    The `subplot_layout` parameter controls the arrangement of multiple panels
    when plotting multiple columns. The options are:

    - `horizontal` = panels stacked horizontally in a single row (1 x n)
    - `vertical` = panels stacked vertically with a shared x-axis (n x 1) where
      only the bottom panel shows x-axis tick labels

    Parameters
    ----------
    df
        Dataframe containing features for summary plot.
    output_path
        Output path to save plot.
    column_names
        List of feature column names.
    axis_mode
        Select the axis mode for the summary plot.
    style_mode
        Select the style mode for the summary plot.
    category_order
        Optional order for the categories in the plot.
    subplot_layout
        Layout direction for summary plots of multiple columns.
    figure_size
        Size of output figure.
    jitter_width
        Width of the jitter applied to points in the same category bin.
    convert_angle_to_nematic
        True to swap polar angle column to nematic order column.
    color_by_column
        Optional column name whose values are mapped to a continuous
        cyan-to-magenta colormap. When provided, overrides the discrete coloring
        from ``style_mode``.
    colorbar_location
        Where to place the colorbar when ``color_by_column`` is active.
        ``"right"`` (default) attaches it to the right of the last panel;
        ``"bottom"`` places a horizontal colorbar below the x axis with the
        label on top and ticks on the bottom.
    ylabel_rotation
        Rotation angle for y axis label.
    ylabel_horizontal_alignment
        Horizontal alignment for y axis label.
    ylabel_vertical_alignment
        Vertical alignment for y axis label.
    yaxis_for_fixed_points
        If True then add a * to the y axis label to denote it is for fixed
        points.
    highlight_bistable
        True to add a transparent grey background spanning all bistable datasets.

    Returns
    -------
    :
        Path to saved summary plot.
    """

    # If specific column names are not provided, use defaults
    if column_names is None:
        column_names = DEFAULT_SUMMARY_COLUMN_NAMES

    # If converting polar angle to nematic order, swap the column name
    if convert_angle_to_nematic:
        column_names = [
            ColumnName.DiffAEData.NEMATIC_ORDER if col == ColumnName.DiffAEData.POLAR_ANGLE else col
            for col in column_names
        ]

    # Build figure layout with one subplot for each column name
    n_panels = len(column_names)
    _CBAR_SUBFIG_HEIGHT = 0.3  # inches reserved for the bottom colorbar subfigure
    _use_bottom_colorbar = colorbar_location == "bottom" and color_by_column is not None

    if subplot_layout == "vertical":
        _data_figsize = (figure_size[0], figure_size[1] * n_panels)
    elif subplot_layout == "horizontal":
        _data_figsize = figure_size
    else:
        raise ValueError(f"Subplot layout '{subplot_layout}' is not supported")

    if _use_bottom_colorbar:
        # Split the figure into a main subfigure (data + supxlabel) above a thin
        # colorbar subfigure so the supxlabel is visually above the colorbar.
        fig = plt.figure(
            figsize=(_data_figsize[0], _data_figsize[1] + _CBAR_SUBFIG_HEIGHT),
            layout="constrained",
        )
        _sfig_main, _sfig_cbar = fig.subfigures(
            2, 1, height_ratios=[_data_figsize[1], _CBAR_SUBFIG_HEIGHT]
        )
        _label_fig = _sfig_main
        if subplot_layout == "vertical":
            axes_ = _sfig_main.subplots(n_panels, 1, squeeze=False)
        else:
            axes_ = _sfig_main.subplots(1, n_panels, sharex=True, squeeze=False)
    else:
        _sfig_cbar = None
        if subplot_layout == "vertical":
            fig, axes_ = plt.subplots(
                n_panels,
                1,
                figsize=_data_figsize,
                layout="constrained",
                squeeze=False,
            )
        else:
            fig, axes_ = plt.subplots(
                1,
                n_panels,
                figsize=figure_size,
                sharex=True,
                layout="constrained",
                squeeze=False,
            )
        _label_fig = fig

    if subplot_layout == "vertical":
        axes = [axes_[i][0] for i in range(n_panels)]
    else:
        axes = list(axes_[0])

    # Iterate through each column and plot dataset summary
    for ax, column_name in zip(axes, column_names, strict=True):
        _plot_cross_dataset_summary_for_column(
            df=df,
            ax=ax,
            category_order=category_order,
            column_name=column_name,
            axis_mode=axis_mode,
            style_mode=style_mode,
            jitter_width=jitter_width,
            color_by_column=color_by_column,
            point_color=point_color,
            ylabel_rotation=ylabel_rotation,
            ylabel_horizontal_alignment=ylabel_horizontal_alignment,
            ylabel_vertical_alignment=ylabel_vertical_alignment,
            yaxis_for_fixed_points=yaxis_for_fixed_points,
            highlight_bistable=highlight_bistable,
        )

    # Add super x axis label on the main figure (or main subfigure)
    x_axis_label = SUMMARY_MODE_X_AXIS_SUP_LABELS[axis_mode]
    suplabel_x = 0.55 if colorbar_location == "bottom" else 0.5
    _label_fig.supxlabel(
        x_axis_label, fontsize=FONTSIZE_MEDIUM, fontweight="bold", x=suplabel_x, ha="center"
    )

    # Set spacing between axis labels and tick labels
    for ax in axes:
        ax.xaxis.labelpad = 2
        ax.yaxis.labelpad = 8
        ax.tick_params(axis="x", pad=2)
        ax.tick_params(axis="y", pad=2)

    # For vertical layout, match the x limits across all panels and hide the
    # x tick labels for all but the bottom panel.
    if subplot_layout == "vertical":
        all_xlims = [ax.get_xlim() for ax in axes]
        shared_xlim = (min(lo for lo, _ in all_xlims), max(hi for _, hi in all_xlims))
        for ax in axes:
            ax.set_xlim(shared_xlim)
        for ax in axes[:-1]:
            if axis_mode != "replicate":
                ax.tick_params(axis="x", labelbottom=False)
        # Align y labels across all subplots so they share the same x position
        fig.align_ylabels(axes)

    # Add a single shared colorbar if color_by_column is active
    if color_by_column is not None:
        scalar_mappable, _, color_column_metadata = build_color_by_column_mappable(
            df, color_by_column
        )
        if scalar_mappable is not None:
            raw_label = (
                color_column_metadata.label
                if color_column_metadata and color_column_metadata.label
                else str(color_by_column)
            )
            cbar_label = raw_label if colorbar_multiline_label else raw_label.replace("\n", " ")
            if _use_bottom_colorbar:
                # Place a horizontal colorbar in the dedicated bottom subfigure
                cbar_ax = _sfig_cbar.add_axes([0.3, 0.0, 0.5, 0.4])
                cbar_kwargs: dict = {"orientation": "horizontal"}
                cbar = fig.colorbar(scalar_mappable, cax=cbar_ax, **cbar_kwargs)
                cbar.ax.xaxis.set_label_position("top")
                cbar.ax.xaxis.set_ticks_position("bottom")
            else:
                # Attach colorbar to last panel only so it spans one panel height
                cbar = fig.colorbar(scalar_mappable, ax=axes[-1], pad=0.02)
            cbar.set_label(cbar_label, fontsize=FONTSIZE_SMALL)
            # Apply ticks from column metadata if available
            if color_column_metadata and color_column_metadata.ticks is not None:
                cbar.set_ticks(list(color_column_metadata.ticks))

    # Save figure with name including all column names
    column_name_str = [str(column_name) for column_name in column_names]
    figure_name = f"summary_{axis_mode}_{join_sorted_strings(column_name_str)}"
    save_plot_to_path(fig, output_path, figure_name, file_format=".svg", tight_layout=False)

    return output_path / f"{figure_name}.svg"


def build_dataframe_for_fixed_point_dataset_summary(
    dataset_names: list[str],
    feature_dataframe_manifest: DataframeManifest,
    bootstrap_dataframe_manifest: DataframeManifest,
    column_names: list["ColumnNameType"] | None = None,
    bootstrap_threshold: float = BOOTSTRAP_THRESHOLD,
    convert_angle_to_nematic: bool = False,
    unwrap_angle: bool = True,
    stable_only: bool = True,
    all_flow_conditions: bool = False,
) -> pd.DataFrame:
    """
    Build dataframe for plotting fixed point dataset summary.

    Parameters
    ----------
    dataset_names
        List of dataset names to include in summary.
    feature_dataframe_manifest
        Dataframe manifest for feature values.
    bootstrap_dataframe_manifest
        Dataframe manifest for bootstrapped fixed points.
    column_names
        List of feature column names to include in summary.
    bootstrap_threshold
        Threshold for high confidence fixed points.
    convert_angle_to_nematic
        True to convert polar angle to nematic order.
    unwrap_angle
        True to unwrap polar angle values to avoid discontinuities around the
        periodic boundary.
    stable_only
        True to only include stable fixed points.
    all_flow_conditions
        True to include fixed points for every flow condition of datasets with
        multiple flow conditions (distinguished by the shear stress column),
        False to only include the final flow condition.

    Returns
    -------
    :
        Dataframe to use for making cross dataset summary plots. Empty if no
        fixed points were found.
    """

    if column_names is None:
        column_names = DEFAULT_SUMMARY_COLUMN_NAMES

    columns_to_compute = [*METADATA_COLUMNS_TO_KEEP["grid_based"], *DYNAMICS_COLUMN_NAMES]
    columns_to_bin = {
        "fp_x_col": ColumnTemplate.BOOTSTRAP_CLUSTER_MEAN % ColumnName.DiffAEData.POLAR_ANGLE,
        "fp_y_col": ColumnTemplate.BOOTSTRAP_CLUSTER_MEAN % ColumnName.DiffAEData.POLAR_RADIUS,
        "fp_z_col": ColumnTemplate.BOOTSTRAP_CLUSTER_MEAN % ColumnName.DiffAEData.PC3_FLIPPED,
        "of_x_col": ColumnName.DiffAEData.POLAR_ANGLE,
        "of_y_col": ColumnName.DiffAEData.POLAR_RADIUS,
        "of_z_col": ColumnName.DiffAEData.PC3_FLIPPED,
    }

    df_fixed_points_list: list[pd.DataFrame] = []

    for dataset_name in dataset_names:
        # Skip including dataset if no feature dataframe is found
        if dataset_name not in feature_dataframe_manifest.locations:
            logger.warning(
                "No feature dataframe found for dataset [ %s ]. Skipping.",
                dataset_name,
            )
            continue

        # Skip including dataset if no fixed point bootstrap dataframe is found
        if dataset_name not in bootstrap_dataframe_manifest.locations:
            logger.warning(
                "No fixed point bootstrap dataframe found for dataset [ %s ]. Skipping.",
                dataset_name,
            )
            continue

        # Load dataset config for dataset
        dataset_config = load_dataset_config(dataset_name)

        # Load selected columns from feature dataframe
        df_delay = load_dataframe(feature_dataframe_manifest.locations[dataset_name], delay=True)
        df_features = df_delay[columns_to_compute].compute()
        df_features = filter_dataframe_to_steady_state(df_features, dataset_config)
        df_features = add_optical_flow_features(df_features, datasets=[dataset_name])

        # Load bootstrap results dataframe
        df_bootstrap = load_dataframe(
            bootstrap_dataframe_manifest.locations[dataset_name], delay=False
        )

        # By default, only use the final flow condition for datasets with
        # multiple flow conditions
        flow_conditions = (
            dataset_config.flow_conditions
            if all_flow_conditions
            else dataset_config.flow_conditions[-1:]
        )

        for flow_condition in flow_conditions:
            df_features_flow = filter_dataframe_to_flow_condition_by_timepoint(
                df_features, dataset_config, flow_condition
            )
            df_bootstrap_flow = filter_dataframe_by_shear_stress(
                df_bootstrap, flow_condition.shear_stress
            )

            # Filter bootstrap dataframe to only include high confidence values
            df_fixed_points = df_bootstrap_flow[
                df_bootstrap_flow[ColumnName.FIXED_POINT_DETECTION_RATE] >= bootstrap_threshold
            ].copy()

            if df_fixed_points.empty:
                logger.warning(
                    "No fixed points with bootstrap_detection_rate >= %.2f for dataset "
                    "[ %s ] with shear stress [ %.2f ] (%d fixed points in total). "
                    "Skipping this dataset and shear stress.",
                    bootstrap_threshold,
                    dataset_name,
                    flow_condition.shear_stress,
                    len(df_bootstrap_flow),
                )
                continue

            for feature_key in BINNED_MEAN_FEATURES:
                df_features_flow_no_nan = df_features_flow.dropna(subset=[feature_key])
                df_fixed_points = add_binned_mean_to_fixed_points(
                    df_fixed_points,
                    df_features_flow_no_nan,
                    binned_col=feature_key,
                    **columns_to_bin,  # type: ignore[arg-type]
                )

            if ColumnName.DiffAEData.POLAR_ANGLE in column_names:
                if convert_angle_to_nematic:
                    df_fixed_points = _convert_polar_angle_to_nematic_order(df_fixed_points)
                if unwrap_angle:
                    # unwrap baseline, bootstrapped cluster mean angle, and CI bounds
                    for template in [
                        ColumnTemplate.BASELINE_FIXED_POINT,
                        ColumnTemplate.BOOTSTRAP_CLUSTER_MEAN,
                        ColumnTemplate.BOOTSTRAP_CI_LOWER,
                        ColumnTemplate.BOOTSTRAP_CI_UPPER,
                    ]:
                        angle_column = template % ColumnName.DiffAEData.POLAR_ANGLE
                        df_fixed_points[angle_column] = df_fixed_points[angle_column].apply(
                            lambda angle: (
                                angle - POLAR_ANGLE_PERIOD if angle > (5 * np.pi / 6) else angle
                            )
                        )

            if stable_only:
                df_fixed_points = filter_dataframe_by_stability(
                    df_fixed_points, stability_label=StabilityLabel.STABLE
                )

            if df_fixed_points.empty:
                continue

            df_fixed_points_list.append(df_fixed_points)

    if not df_fixed_points_list:
        return pd.DataFrame()

    # Combine and rename baseline suffix columns so they don't need to be added downstream
    drop_suffix = {ColumnTemplate.BASELINE_FIXED_POINT % col: col for col in column_names}
    return pd.concat(df_fixed_points_list, ignore_index=True).rename(columns=drop_suffix)
