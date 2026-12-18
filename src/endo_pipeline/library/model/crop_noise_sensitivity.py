"""Methods for measuring how sensitive DiffAE PCs are to pixel noise in crops."""

import numpy as np
import pandas as pd

from endo_pipeline.library.model.crop_shift_sensitivity import (
    CROP_KIND_BASE,
    CROP_KIND_NEXT_FRAME,
    calculate_pc_deltas,
    extract_crops,
)
from endo_pipeline.settings.column_names import ColumnName as Column

CROP_KIND_NOISE = "noise"
"""Crop kind for a grid crop with a fraction of its pixels replaced by noise."""

EXAMPLE_KIND_ORDER: dict[str, int] = {
    CROP_KIND_BASE: 0,
    CROP_KIND_NEXT_FRAME: 1,
    CROP_KIND_NOISE: 2,
}
"""Order of crop kinds in example plots, with the next frame right after the unnoised crop."""


def add_pixel_noise(
    crops: np.ndarray,
    noise_fraction: float,
    mean: np.ndarray,
    sd: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Replace a random fraction of the pixels in each crop with Gaussian noise.

    Each pixel is replaced independently with probability `noise_fraction`, in all channels at
    once. Replacement values are drawn from a normal distribution with the given mean and standard
    deviation for each channel.

    Parameters
    ----------
    crops
        Stacked crops with shape (crop, channel, y, x).
    noise_fraction
        Probability that a pixel is replaced, from 0 (no pixels) to 1 (all pixels).
    mean
        Mean of the noise for each channel, with shape (channel, 1, 1).
    sd
        Standard deviation of the noise for each channel, with shape (channel, 1, 1).
    rng
        Random number generator.

    Returns
    -------
    :
        Noised crops with the same shape and dtype as `crops`.
    """

    num_crops, _, height, width = crops.shape
    is_noised = rng.random((num_crops, 1, height, width)) < noise_fraction
    noise = rng.normal(mean, sd, size=crops.shape)
    return np.where(is_noised, noise, crops).astype(crops.dtype)


def build_noised_crops(
    image: np.ndarray,
    next_image: np.ndarray,
    crop_starts: pd.DataFrame,
    crop_size: int,
    noise_percents: list[int],
    rng: np.random.Generator,
) -> tuple[np.ndarray, pd.DataFrame]:
    """
    Build the unnoised, noised, and next-frame crops for each grid crop.

    Noise is drawn with the per-channel mean and standard deviation of `image`, so that noised
    pixels have the same intensity distribution as the field of view.

    Parameters
    ----------
    image
        Preprocessed conditioning image at the selected timepoint, with shape (channel, y, x).
    next_image
        Preprocessed conditioning image at the next timepoint.
    crop_starts
        Start coordinates of the grid crops in this frame, one row per grid crop.
    crop_size
        Crop width and height in pixels.
    noise_percents
        Percents of pixels to replace with noise.
    rng
        Random number generator.

    Returns
    -------
    :
        Stacked crops with shape (crop, channel, y, x) and one row of crop metadata per crop. Crops
        are ordered by variant (unnoised, each noise percent in increasing order, next frame) and
        then by grid crop. This is also the plot order.
    """

    starts = crop_starts[[Column.DiffAEData.START_Y, Column.DiffAEData.START_X]].reset_index(
        drop=True
    )
    start_y = starts[Column.DiffAEData.START_Y].to_numpy()
    start_x = starts[Column.DiffAEData.START_X].to_numpy()
    frames = np.stack([image, next_image])
    base = extract_crops(frames, np.zeros_like(start_y), start_y, start_x, crop_size)
    next_frame = extract_crops(frames, np.ones_like(start_y), start_y, start_x, crop_size)

    mean = image.mean(axis=(-2, -1), keepdims=True)
    sd = image.std(axis=(-2, -1), keepdims=True)
    noise_percents = sorted(noise_percents)
    noised = [add_pixel_noise(base, percent / 100, mean, sd, rng) for percent in noise_percents]

    variants = [
        (CROP_KIND_BASE, 0),
        *[(CROP_KIND_NOISE, percent) for percent in noise_percents],
        (CROP_KIND_NEXT_FRAME, 0),
    ]
    metadata = pd.concat(
        [starts.assign(kind=kind, noise_percent=percent) for kind, percent in variants],
        ignore_index=True,
    )

    return np.concatenate([base, *noised, next_frame]), metadata


def get_example_crops(
    crops: np.ndarray, crop_metadata: pd.DataFrame
) -> tuple[np.ndarray, list[str]]:
    """
    Get every variant of the middle grid crop of a frame and its condition label, for plotting.

    The middle grid crop is the middle one in the order of `crop_metadata`, which is usually near
    the center of the field of view.

    Parameters
    ----------
    crops
        Stacked crops from `build_noised_crops` with shape (crop, channel, y, x).
    crop_metadata
        Crop metadata from `build_noised_crops`, in the same order as `crops`.

    Returns
    -------
    :
        Crops of the middle grid crop with shape (variant, channel, y, x), and the condition label
        of each variant. Variants are in the order of `EXAMPLE_KIND_ORDER`, so the next-frame crop
        is right after the unnoised crop for comparison, and noised crops follow in increasing order.
    """

    start_columns = [Column.DiffAEData.START_Y, Column.DiffAEData.START_X]
    starts = crop_metadata.loc[crop_metadata["kind"] == CROP_KIND_BASE, start_columns]
    start_y, start_x = starts.iloc[len(starts) // 2]
    is_example = (crop_metadata[Column.DiffAEData.START_Y] == start_y) & (
        crop_metadata[Column.DiffAEData.START_X] == start_x
    )
    example_metadata = crop_metadata.reset_index(drop=True)[is_example.to_numpy()].sort_values(
        "kind", key=lambda kinds: kinds.map(EXAMPLE_KIND_ORDER), kind="stable"
    )
    labels = [
        get_noise_condition_label(kind, percent)
        for kind, percent in zip(
            example_metadata["kind"], example_metadata["noise_percent"], strict=True
        )
    ]
    return crops[example_metadata.index.to_numpy()], labels


def get_noise_condition_label(kind: str, noise_percent: int) -> str:
    """
    Get the plot and summary label for a crop kind and noise percent.

    Parameters
    ----------
    kind
        Crop kind.
    noise_percent
        Percent of pixels replaced with noise.

    Returns
    -------
    :
        Condition label, for example "10%" or "next frame".
    """

    if kind in (CROP_KIND_BASE, CROP_KIND_NOISE):
        return f"{noise_percent}%"
    if kind == CROP_KIND_NEXT_FRAME:
        return "next frame"
    raise ValueError(f"No condition label for crop kind '{kind}'")


def calculate_crop_noise_deltas(
    crop_pcs: pd.DataFrame, pc_columns: list[str], pc_sds: np.ndarray
) -> pd.DataFrame:
    """
    Add the change in each PC relative to the unnoised crop.

    Changes are given as a percent of the PC standard deviation, in one "pct_sd_<pc>" column per
    PC, for the noised crops and for the next-frame crop. The unnoised crops are kept with their PC
    values, so the result has every crop, and their changes are NaN.

    Parameters
    ----------
    crop_pcs
        Crop metadata and PC values for all crops from `build_noised_crops`.
    pc_columns
        PC column names.
    pc_sds
        Standard deviation of each PC over the PCA fit data, in the same order as `pc_columns`.

    Returns
    -------
    :
        One row per crop with its metadata, PC values, condition label, and PC changes. Unnoised
        crops come first, followed by the other crops in their order in `crop_pcs`.
    """

    is_base = crop_pcs["kind"] == CROP_KIND_BASE
    crop_deltas = pd.concat(
        [crop_pcs[is_base], calculate_pc_deltas(crop_pcs, pc_columns, pc_sds)],
        ignore_index=True,
    )
    crop_deltas["condition"] = [
        get_noise_condition_label(kind, percent)
        for kind, percent in zip(crop_deltas["kind"], crop_deltas["noise_percent"], strict=True)
    ]

    return crop_deltas
