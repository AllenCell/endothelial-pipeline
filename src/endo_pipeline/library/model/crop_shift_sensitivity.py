"""Methods for measuring how sensitive DiffAE PCs are to small crop shifts."""

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from endo_pipeline.library.model.diffae.eval_diffae import get_latent_vector_from_crop
from endo_pipeline.library.process.image_processing import crop_image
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

    Only timepoints whose next timepoint is also in the dataframe are kept, so
    that every selected crop has a next-frame reference.

    Parameters
    ----------
    feature_dataframe
        Grid-based feature dataframe for one dataset, after timepoint filtering.
    num_positions
        Number of positions to use (lowest position indices first).
    timepoint_quantiles
        Quantiles of the valid timepoint range to select for each position.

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


def get_interior_crop_starts(feature_dataframe: pd.DataFrame) -> tuple[list[int], list[int]]:
    """
    Get grid crop start coordinates that are not on the edge of the image.

    Dropping the first and last grid row and column leaves room to shift each
    crop by a few pixels in every direction, and to take the adjacent crop in +x.

    Parameters
    ----------
    feature_dataframe
        Grid-based feature dataframe with crop start coordinates.

    Returns
    -------
    :
        Interior crop start coordinates in y and in x.
    """

    starts_y = sorted(feature_dataframe[Column.DiffAEData.START_Y].unique())
    starts_x = sorted(feature_dataframe[Column.DiffAEData.START_X].unique())
    return [int(y) for y in starts_y[1:-1]], [int(x) for x in starts_x[1:-1]]


def transform_conditioning_image(
    image: np.ndarray, z_planes: list[int], model_config: "DictConfig"
) -> np.ndarray:
    """
    Apply the model's FOV preprocessing steps and return the conditioning image.

    Only the given Z planes are kept before preprocessing, as in the DiffAE
    evaluation dataframe, so that the projection matches production.

    Parameters
    ----------
    image
        Full field-of-view image for one timepoint with dimensions (C, Z, Y, X),
        as loaded from the zarr.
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


def build_shifted_crops(
    image: np.ndarray,
    next_image: np.ndarray,
    starts_y: list[int],
    starts_x: list[int],
    crop_size: int,
    shift_distances: list[int],
) -> tuple[np.ndarray, pd.DataFrame]:
    """
    Build the unshifted, shifted, next-frame, and adjacent crops for each grid crop.

    Parameters
    ----------
    image
        Preprocessed conditioning image at the selected timepoint.
    next_image
        Preprocessed conditioning image at the next timepoint.
    starts_y
        Grid crop start coordinates in y.
    starts_x
        Grid crop start coordinates in x.
    crop_size
        Crop width and height in pixels.
    shift_distances
        Shift distances in pixels, applied in each direction in `SHIFT_DIRECTIONS`.

    Returns
    -------
    :
        Stacked crops with shape (crop, channel, y, x) and one row of crop
        metadata per crop.
    """

    crops = []
    rows = []

    for start_y in starts_y:
        for start_x in starts_x:
            # (source image, crop start y, crop start x, kind, direction, shift)
            variants = [(image, start_y, start_x, CROP_KIND_BASE, "", 0)]
            for distance in shift_distances:
                for direction, (step_y, step_x) in SHIFT_DIRECTIONS.items():
                    y = start_y + step_y * distance
                    x = start_x + step_x * distance
                    variants.append((image, y, x, CROP_KIND_SHIFT, direction, distance))
            variants.append((next_image, start_y, start_x, CROP_KIND_NEXT_FRAME, "", 0))
            variants.append(
                (image, start_y, start_x + crop_size, CROP_KIND_NEIGHBOR, "+x", crop_size)
            )

            for source, y, x, kind, direction, shift in variants:
                crops.append(crop_image(source, x, y, crop_size))
                rows.append(
                    {
                        Column.DiffAEData.START_Y: start_y,
                        Column.DiffAEData.START_X: start_x,
                        "kind": kind,
                        "direction": direction,
                        "shift": shift,
                    }
                )

    return np.stack(crops), pd.DataFrame(rows)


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
        Latent vectors with shape (crop, latent) and PC values with shape
        (crop, num_pcs).
    """

    model.eval()
    latents = get_latent_vector_from_crop(model, crops, num_gpus=num_gpus)
    pcs = pca.transform(latents)[:, :num_pcs]
    return latents, pcs


def compare_to_stored_latents(
    latents: np.ndarray,
    crop_metadata: pd.DataFrame,
    stored_features: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compare re-encoded unshifted crops to the latent vectors stored by the pipeline.

    A cosine similarity near 1 confirms that the crops were loaded and
    preprocessed the same way as in production.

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
        One row per unshifted crop with its cosine similarity and relative
        error against the stored latent vector.
    """

    latent_columns = [ColumnTemplate.LATENT_FEATURE % i for i in range(latents.shape[1])]
    stored = stored_features.set_index([Column.DiffAEData.START_Y, Column.DiffAEData.START_X])[
        latent_columns
    ]

    rows = []
    is_base = (crop_metadata["kind"] == CROP_KIND_BASE).to_numpy()
    for (_, crop), latent in zip(crop_metadata[is_base].iterrows(), latents[is_base], strict=True):
        reference = stored.loc[
            (crop[Column.DiffAEData.START_Y], crop[Column.DiffAEData.START_X])
        ].to_numpy(float)
        rows.append(
            {
                Column.DiffAEData.START_Y: crop[Column.DiffAEData.START_Y],
                Column.DiffAEData.START_X: crop[Column.DiffAEData.START_X],
                "cosine_similarity": float(
                    latent @ reference / np.linalg.norm(latent) / np.linalg.norm(reference)
                ),
                "relative_error": float(
                    np.linalg.norm(latent - reference) / np.linalg.norm(reference)
                ),
            }
        )

    return pd.DataFrame(rows)


def calculate_pc_scales(
    pca: "PCA", pca_input_dataframe: pd.DataFrame, num_pcs: int
) -> pd.DataFrame:
    """
    Calculate the spread of each PC over the data used to fit the PCA.

    Parameters
    ----------
    pca
        PCA fit on `pca_input_dataframe`.
    pca_input_dataframe
        Latent features used to fit the PCA.
    num_pcs
        Number of leading PCs to include.

    Returns
    -------
    :
        One row per PC with its standard deviation, 1st and 99th percentile,
        and explained variance ratio.
    """

    fit_pcs = pca.transform(pca_input_dataframe.to_numpy())[:, :num_pcs]
    return pd.DataFrame(
        {
            "pc": [ColumnTemplate.PCA_FEATURE % (i + 1) for i in range(num_pcs)],
            "sd": fit_pcs.std(axis=0),
            "p1": np.percentile(fit_pcs, 1, axis=0),
            "p99": np.percentile(fit_pcs, 99, axis=0),
            "explained_variance_ratio": pca.explained_variance_ratio_[:num_pcs],
        }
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
        return f"adjacent crop ({shift} px)"
    raise ValueError(f"No condition label for crop kind '{kind}'")


def calculate_crop_shift_deltas(crop_pcs: pd.DataFrame, pc_scales: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate the change in each PC between every crop and its unshifted crop.

    Changes are given as absolute values and as a percent of the PC standard
    deviation and of the PC 1-99 percentile range over the PCA fit data.

    Parameters
    ----------
    crop_pcs
        Crop metadata and PC values for all crops, including the unshifted crops.
    pc_scales
        PC scales from `calculate_pc_scales`.

    Returns
    -------
    :
        One row per non-base crop with its condition label and PC changes.
    """

    pc_columns = list(pc_scales["pc"])
    is_base = crop_pcs["kind"] == CROP_KIND_BASE
    base = crop_pcs[is_base].set_index(CROP_KEY_COLUMNS)[pc_columns]

    deltas = crop_pcs[~is_base].copy()
    base_values = base.loc[pd.MultiIndex.from_frame(deltas[CROP_KEY_COLUMNS])].to_numpy()

    for i, scale in enumerate(pc_scales.to_dict("records")):
        pc = scale["pc"]
        abs_delta = np.abs(deltas[pc].to_numpy() - base_values[:, i])
        deltas[f"abs_delta_{pc}"] = abs_delta
        deltas[f"pct_sd_{pc}"] = 100 * abs_delta / scale["sd"]
        deltas[f"pct_range_{pc}"] = 100 * abs_delta / (scale["p99"] - scale["p1"])

    deltas["condition"] = [
        get_crop_condition_label(kind, shift)
        for kind, shift in zip(deltas["kind"], deltas["shift"], strict=True)
    ]

    return deltas


def get_ordered_conditions(deltas: pd.DataFrame) -> list[str]:
    """
    Get condition labels ordered as shifts, then next frame, then adjacent crop.

    Parameters
    ----------
    deltas
        PC changes from `calculate_crop_shift_deltas`.

    Returns
    -------
    :
        Ordered condition labels present in the dataframe.
    """

    kind_order = [CROP_KIND_SHIFT, CROP_KIND_NEXT_FRAME, CROP_KIND_NEIGHBOR]
    ordered = deltas[["kind", "shift", "condition"]].drop_duplicates()
    ordered = ordered.assign(kind_rank=ordered["kind"].map(kind_order.index))
    return list(ordered.sort_values(["kind_rank", "shift"])["condition"])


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
        One row per condition and PC with the number of crops and the median,
        mean, and 90th percentile change as a percent of PC standard deviation,
        and the median and 90th percentile change as a percent of the PC range.
    """

    rows = []
    for condition in get_ordered_conditions(deltas):
        subset = deltas[deltas["condition"] == condition]
        for pc in pc_columns:
            pct_sd = subset[f"pct_sd_{pc}"]
            pct_range = subset[f"pct_range_{pc}"]
            rows.append(
                {
                    "condition": condition,
                    "pc": pc,
                    "num_crops": len(subset),
                    "median_pct_sd": pct_sd.median(),
                    "mean_pct_sd": pct_sd.mean(),
                    "p90_pct_sd": pct_sd.quantile(0.9),
                    "median_pct_range": pct_range.median(),
                    "p90_pct_range": pct_range.quantile(0.9),
                }
            )

    return pd.DataFrame(rows)
