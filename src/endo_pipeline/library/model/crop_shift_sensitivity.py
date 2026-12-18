"""Methods for measuring how sensitive DiffAE PCs are to small crop shifts."""

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from endo_pipeline.library.model.diffae.eval_diffae import get_latent_vector_from_crop
from endo_pipeline.library.visualize.model_inputs.image_preprocessing_steps import (
    apply_img_transforms,
    create_data_dict_loaded_image,
    get_image_transforms,
    get_target_image_from_sample,
)
from endo_pipeline.settings.column_names import ColumnName as Column
from endo_pipeline.settings.column_names import ColumnNameTemplate as ColumnTemplate

if TYPE_CHECKING:
    from omegaconf import DictConfig
    from sklearn.decomposition import PCA

    from endo_pipeline.library.model.diffae.diffusion_autoencoder import DiffusionAutoEncoder

logger = logging.getLogger(__name__)

CROP_KIND_BASE = "base"
"""Crop kind for the unshifted grid crop."""

CROP_KIND_SHIFT = "shift"
"""Crop kind for a grid crop shifted by a few pixels in the same frame."""

CROP_KIND_NEXT_FRAME = "next_frame"
"""Crop kind for the same grid crop in the next frame."""

CROP_KIND_NEIGHBOR = "neighbor"
"""Crop kind for the adjacent grid crop (shifted by one crop width in +x)."""

SHIFT_DIRECTIONS: dict[str, tuple[int, int]] = {
    "+x": (0, 1),
    "-x": (0, -1),
    "+y": (1, 0),
    "-y": (-1, 0),
}
"""Map of shift direction name to unit (y, x) step."""

CROP_KEY_COLUMNS: list[str] = [
    Column.DATASET,
    Column.POSITION,
    Column.TIMEPOINT,
    Column.DiffAEData.START_Y,
    Column.DiffAEData.START_X,
]
"""Columns that identify one unshifted grid crop."""


def select_crop_shift_timepoints(
    feature_dataframe: pd.DataFrame,
    num_positions: int,
    timepoint_quantiles: tuple[float, ...],
) -> dict[int, list[int]]:
    """
    Select positions and timepoints to use for the crop shift analysis.

    Only timepoints whose next timepoint is also in the dataframe are kept, so that every selected
    crop has a next-frame reference. From these, one timepoint is taken at each quantile, for
    example (0.15, 0.5, 0.85) gives an early, a middle, and a late timepoint.

    Parameters
    ----------
    feature_dataframe
        Grid-based feature dataframe for one dataset, after timepoint filtering.
    num_positions
        Number of positions to use (lowest position indices first).
    timepoint_quantiles
        Fractions of the way through each position's timepoints, from 0 (first) to 1 (last), at
        which to select a timepoint.

    Returns
    -------
    :
        Map of position to the selected timepoints.
    """

    positions = sorted(feature_dataframe[Column.POSITION].unique())[:num_positions]

    selected = {}
    for position in positions:
        timepoints = set(
            feature_dataframe.loc[
                feature_dataframe[Column.POSITION] == position, Column.TIMEPOINT
            ].unique()
        )
        valid = sorted(t for t in timepoints if t + 1 in timepoints)
        if not valid:
            logger.warning("No consecutive timepoints for position %d. Skipping.", position)
            continue
        indices = sorted({int(q * (len(valid) - 1)) for q in timepoint_quantiles})
        selected[int(position)] = [int(valid[i]) for i in indices]

    return selected


def transform_conditioning_image(
    image: np.ndarray, z_planes: list[int], model_config: "DictConfig"
) -> np.ndarray:
    """
    Apply the model's FOV preprocessing steps and return the conditioning image.

    Parameters
    ----------
    image
        Full field-of-view image for one timepoint with dimensions (C, Z, Y, X), as loaded from the
        zarr.
    z_planes
        Z plane indices to keep, for example from `get_plane_indices`.
    model_config
        Model configuration with the training transforms and condition key.

    Returns
    -------
    :
        Preprocessed conditioning image with shape (channel, y, x).
    """

    sample = apply_img_transforms(
        get_image_transforms(model_config), create_data_dict_loaded_image(image[:, z_planes])
    )
    return get_target_image_from_sample(sample, model_config.model.condition_key)


def get_crop_offsets(shift_distances: list[int], crop_size: int) -> pd.DataFrame:
    """
    Get the offset of every crop variant relative to its unshifted grid crop.

    The variants are the unshifted crop, the crop shifted by each shift distance in every direction
    in `SHIFT_DIRECTIONS`, the same crop in the next frame, and the adjacent crop. Rows are in this
    order, which is also the plot order.

    The adjacent crop is only taken in +x (one crop width to the right). This is a choice for the
    comparison: one neighbor per crop is enough as a reference for how much the PCs change between
    different crops.

    Parameters
    ----------
    shift_distances
        Shift distances in pixels.
    crop_size
        Crop width and height in pixels.

    Returns
    -------
    :
        One row per variant with its kind, direction, shift distance, offset in y and x, and frame
        (0 for the selected frame, 1 for the next frame).
    """

    rows = [(CROP_KIND_BASE, "", 0, 0, 0, 0)]
    for distance in sorted(shift_distances):
        for direction, (step_y, step_x) in SHIFT_DIRECTIONS.items():
            rows.append(
                (CROP_KIND_SHIFT, direction, distance, step_y * distance, step_x * distance, 0)
            )
    rows.append((CROP_KIND_NEXT_FRAME, "", 0, 0, 0, 1))
    rows.append((CROP_KIND_NEIGHBOR, "+x", crop_size, 0, crop_size, 0))

    return pd.DataFrame(
        rows, columns=["kind", "direction", "shift", "offset_y", "offset_x", "frame"]
    )


def build_shifted_crops(
    image: np.ndarray,
    next_image: np.ndarray,
    crop_starts: pd.DataFrame,
    crop_size: int,
    shift_distances: list[int],
) -> tuple[np.ndarray, pd.DataFrame]:
    """
    Build all crop variants from `get_crop_offsets` for each grid crop.

    Grid crops are dropped if they are too close to the image edge for every variant to fit inside
    the image, or if their adjacent crop is not one of the given grid crops.

    Parameters
    ----------
    image
        Preprocessed conditioning image at the selected timepoint.
    next_image
        Preprocessed conditioning image at the next timepoint.
    crop_starts
        Start coordinates of the grid crops in this frame, one row per grid crop.
    crop_size
        Crop width and height in pixels.
    shift_distances
        Shift distances in pixels.

    Returns
    -------
    :
        Stacked crops with shape (crop, channel, y, x) and one row of crop metadata per crop.
    """

    # Keep grid crops with room for the largest offset on every side
    margin = max(*shift_distances, crop_size)
    height, width = image.shape[-2:]
    start_y = crop_starts[Column.DiffAEData.START_Y]
    start_x = crop_starts[Column.DiffAEData.START_X]
    fits = (
        (start_y >= margin)
        & (start_x >= margin)
        & (start_y + crop_size + margin <= height)
        & (start_x + crop_size + margin <= width)
    )

    # Keep grid crops whose adjacent crop (+x) is also a grid crop in this frame
    grid = set(zip(start_y, start_x, strict=True))
    fits &= np.array([(y, x + crop_size) in grid for y, x in zip(start_y, start_x, strict=True)])
    logger.debug("Keeping %d of %d grid crops", fits.sum(), len(fits))

    metadata = crop_starts.loc[fits, [Column.DiffAEData.START_Y, Column.DiffAEData.START_X]].merge(
        get_crop_offsets(shift_distances, crop_size), how="cross"
    )
    crops = extract_crops(
        np.stack([image, next_image]),
        metadata["frame"].to_numpy(),
        (metadata[Column.DiffAEData.START_Y] + metadata["offset_y"]).to_numpy(),
        (metadata[Column.DiffAEData.START_X] + metadata["offset_x"]).to_numpy(),
        crop_size,
    )

    return crops, metadata.drop(columns=["offset_y", "offset_x", "frame"])


def extract_crops(
    frames: np.ndarray,
    frame_index: np.ndarray,
    start_y: np.ndarray,
    start_x: np.ndarray,
    crop_size: int,
) -> np.ndarray:
    """
    Extract square crops from a stack of frames.

    Parameters
    ----------
    frames
        Stacked images with shape (frame, channel, y, x).
    frame_index
        Frame index of each crop.
    start_y
        Start y coordinate of each crop.
    start_x
        Start x coordinate of each crop.
    crop_size
        Crop width and height in pixels.

    Returns
    -------
    :
        Stacked crops with shape (crop, channel, y, x).
    """

    # View of every crop_size x crop_size window, indexed by (frame, channel, y, x).
    # The numpy stub only allows a single axis, but a tuple works at runtime.
    windows = sliding_window_view(
        frames,
        (crop_size, crop_size),
        axis=(-2, -1),  # type: ignore[call-overload]
    )
    return windows[frame_index, :, start_y, start_x]


def encode_and_project_crops(
    model: "DiffusionAutoEncoder",
    pca: "PCA",
    crops: np.ndarray,
    num_pcs: int,
    num_gpus: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Encode crops with the DiffAE semantic encoder and project them onto the PCs.

    Parameters
    ----------
    model
        DiffAE model with a semantic encoder.
    pca
        PCA fit on the reference DiffAE latent features.
    crops
        Stacked crops with shape (crop, channel, y, x).
    num_pcs
        Number of leading PCs to return.
    num_gpus
        Number of GPUs available. If `None`, the encoder runs on the CPU.

    Returns
    -------
    :
        Latent vectors with shape (crop, latent) and PC values with shape (crop, num_pcs).
    """

    model.eval()
    latents = get_latent_vector_from_crop(model, crops, num_gpus=num_gpus)
    pcs = pca.transform(latents)[:, :num_pcs]
    return latents, pcs


def calculate_similarity_to_stored_latents(
    latents: np.ndarray,
    crop_metadata: pd.DataFrame,
    stored_features: pd.DataFrame,
) -> np.ndarray:
    """
    Calculate the cosine similarity of re-encoded unshifted crops to stored latents.

    Parameters
    ----------
    latents
        Latent vectors for all crops, in the same order as `crop_metadata`.
    crop_metadata
        Crop metadata with crop start coordinates and crop kind.
    stored_features
        Stored grid-based latent features for the same position and timepoint.

    Returns
    -------
    :
        Cosine similarity for each unshifted crop.
    """

    start_columns = [Column.DiffAEData.START_Y, Column.DiffAEData.START_X]
    latent_columns = [ColumnTemplate.LATENT_FEATURE % i for i in range(latents.shape[1])]

    is_base = (crop_metadata["kind"] == CROP_KIND_BASE).to_numpy()
    keys = pd.MultiIndex.from_frame(crop_metadata.loc[is_base, start_columns])
    stored = stored_features.set_index(start_columns).loc[keys, latent_columns].to_numpy(float)
    encoded = latents[is_base]

    return np.sum(encoded * stored, axis=1) / (
        np.linalg.norm(encoded, axis=1) * np.linalg.norm(stored, axis=1)
    )


def get_crop_condition_label(kind: str, shift: int) -> str:
    """
    Get the plot and summary label for a crop kind and shift distance.

    Parameters
    ----------
    kind
        Crop kind.
    shift
        Shift distance in pixels.

    Returns
    -------
    :
        Condition label, for example "4 px" or "next frame".
    """

    if kind == CROP_KIND_SHIFT:
        return f"{shift} px"
    if kind == CROP_KIND_NEXT_FRAME:
        return "next frame"
    if kind == CROP_KIND_NEIGHBOR:
        return "adjacent crop"
    raise ValueError(f"No condition label for crop kind '{kind}'")


def calculate_pc_deltas(
    crop_pcs: pd.DataFrame,
    pc_columns: list[str],
    pc_sds: np.ndarray,
    reference_kind: str = CROP_KIND_BASE,
) -> pd.DataFrame:
    """
    Calculate the change in each PC between every crop and the reference crop of its grid crop.

    Changes are given as a percent of the PC standard deviation.

    Parameters
    ----------
    crop_pcs
        Crop metadata and PC values for all crops, including the reference crops.
    pc_columns
        PC column names.
    pc_sds
        Standard deviation of each PC over the PCA fit data, in the same order as `pc_columns`.
    reference_kind
        Crop kind to compare every other crop to.

    Returns
    -------
    :
        One row per non-reference crop with its PC changes.
    """

    is_reference = crop_pcs["kind"] == reference_kind
    reference = crop_pcs.loc[is_reference, [*CROP_KEY_COLUMNS, *pc_columns]]
    deltas = crop_pcs[~is_reference].merge(
        reference, on=CROP_KEY_COLUMNS, how="left", suffixes=("", "_reference")
    )

    reference_columns = [f"{pc}_reference" for pc in pc_columns]
    pct_sd = (
        100 * np.abs(deltas[pc_columns].to_numpy() - deltas[reference_columns].to_numpy()) / pc_sds
    )
    deltas[[f"pct_sd_{pc}" for pc in pc_columns]] = pct_sd

    return deltas.drop(columns=reference_columns)


def calculate_crop_shift_deltas(
    crop_pcs: pd.DataFrame, pc_columns: list[str], pc_sds: np.ndarray
) -> pd.DataFrame:
    """
    Calculate the change in each PC between every crop and its unshifted crop.

    Changes are given as a percent of the PC standard deviation.

    Parameters
    ----------
    crop_pcs
        Crop metadata and PC values for all crops, including the unshifted crops.
    pc_columns
        PC column names.
    pc_sds
        Standard deviation of each PC over the PCA fit data, in the same order as `pc_columns`.

    Returns
    -------
    :
        One row per non-base crop with its condition label and PC changes.
    """

    deltas = calculate_pc_deltas(crop_pcs, pc_columns, pc_sds)
    deltas["condition"] = [
        get_crop_condition_label(kind, shift)
        for kind, shift in zip(deltas["kind"], deltas["shift"], strict=True)
    ]

    return deltas


def summarize_crop_shift_deltas(deltas: pd.DataFrame, pc_columns: list[str]) -> pd.DataFrame:
    """
    Summarize PC changes for each condition and PC.

    Parameters
    ----------
    deltas
        PC changes from `calculate_crop_shift_deltas`.
    pc_columns
        PC column names to summarize.

    Returns
    -------
    :
        One row per condition and PC with the number of crops and the median, quartiles, mean, and
        90th percentile change as a percent of the PC standard deviation.
    """

    rows = []
    for condition in deltas["condition"].unique():
        subset = deltas[deltas["condition"] == condition]
        for pc in pc_columns:
            pct_sd = subset[f"pct_sd_{pc}"]
            rows.append(
                {
                    "condition": condition,
                    "pc": pc,
                    "num_crops": len(subset),
                    "median_pct_sd": pct_sd.median(),
                    "p25_pct_sd": pct_sd.quantile(0.25),
                    "p75_pct_sd": pct_sd.quantile(0.75),
                    "mean_pct_sd": pct_sd.mean(),
                    "p90_pct_sd": pct_sd.quantile(0.9),
                }
            )

    return pd.DataFrame(rows)
