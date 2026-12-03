import numpy as np
import pandas as pd
import pytest

from endo_pipeline.library.model.crop_shift_sensitivity import (
    CROP_KIND_BASE,
    CROP_KIND_NEIGHBOR,
    CROP_KIND_NEXT_FRAME,
    CROP_KIND_SHIFT,
    build_shifted_crops,
    calculate_crop_shift_deltas,
    compare_to_stored_latents,
    get_interior_crop_starts,
    get_ordered_conditions,
    select_crop_shift_timepoints,
    summarize_crop_shift_deltas,
)
from endo_pipeline.settings.column_names import ColumnName as Column


def test_select_crop_shift_timepoints_requires_next_timepoint():
    dataframe = pd.DataFrame(
        {
            Column.POSITION: [0] * 5 + [1] * 2 + [2],
            Column.TIMEPOINT: [0, 1, 2, 5, 9, 3, 7, 0],
        }
    )

    selected = select_crop_shift_timepoints(dataframe, num_positions=2, timepoint_quantiles=(0, 1))

    # position 0 has next timepoints for 0 and 1 only; position 1 has none
    assert selected == {0: [0, 1]}


def test_get_interior_crop_starts_drops_edges():
    starts = [0, 128, 256, 384]
    dataframe = pd.DataFrame(
        {Column.DiffAEData.START_Y: starts, Column.DiffAEData.START_X: starts[::-1]}
    )

    assert get_interior_crop_starts(dataframe) == ([128, 256], [128, 256])


def test_build_shifted_crops_coordinates():
    # encode each pixel's (y, x) so crops reveal where they were taken from
    size = 8
    yy, xx = np.meshgrid(np.arange(32), np.arange(32), indexing="ij")
    image = (100 * yy + xx)[np.newaxis].astype(float)
    next_image = image + 0.5

    crops, metadata = build_shifted_crops(
        image, next_image, starts_y=[8], starts_x=[8], crop_size=size, shift_distances=[1, 2]
    )

    # one base, four directions per distance, one next frame, one neighbor
    assert crops.shape == (1 + 4 * 2 + 1 + 1, 1, size, size)
    assert list(metadata["kind"].value_counts().sort_index().items()) == [
        (CROP_KIND_BASE, 1),
        (CROP_KIND_NEIGHBOR, 1),
        (CROP_KIND_NEXT_FRAME, 1),
        (CROP_KIND_SHIFT, 8),
    ]

    def top_left(kind, direction="", shift=0):
        row = metadata.index[
            (metadata["kind"] == kind)
            & (metadata["direction"] == direction)
            & (metadata["shift"] == shift)
        ][0]
        return crops[row, 0, 0, 0]

    assert top_left(CROP_KIND_BASE) == 100 * 8 + 8
    assert top_left(CROP_KIND_SHIFT, "+x", 2) == 100 * 8 + 10
    assert top_left(CROP_KIND_SHIFT, "-y", 1) == 100 * 7 + 8
    assert top_left(CROP_KIND_NEXT_FRAME) == 100 * 8 + 8 + 0.5
    assert top_left(CROP_KIND_NEIGHBOR, "+x", size) == 100 * 8 + 8 + size


def make_crop_pcs():
    key = {
        Column.DATASET: "dataset",
        Column.POSITION: 0,
        Column.TIMEPOINT: 0,
        Column.DiffAEData.START_Y: 0,
        Column.DiffAEData.START_X: 0,
    }
    rows = [
        {**key, "kind": CROP_KIND_BASE, "direction": "", "shift": 0, "pc_1": 1.0},
        {**key, "kind": CROP_KIND_SHIFT, "direction": "+x", "shift": 1, "pc_1": 1.5},
        {**key, "kind": CROP_KIND_SHIFT, "direction": "-x", "shift": 1, "pc_1": 0.0},
        {**key, "kind": CROP_KIND_NEIGHBOR, "direction": "+x", "shift": 128, "pc_1": 3.0},
        {**key, "kind": CROP_KIND_NEXT_FRAME, "direction": "", "shift": 0, "pc_1": 2.0},
    ]
    return pd.DataFrame(rows)


def test_calculate_crop_shift_deltas():
    pc_scales = pd.DataFrame({"pc": ["pc_1"], "sd": [2.0], "p1": [-5.0], "p99": [5.0]})

    deltas = calculate_crop_shift_deltas(make_crop_pcs(), pc_scales)

    assert CROP_KIND_BASE not in set(deltas["kind"])
    assert deltas["abs_delta_pc_1"].tolist() == [0.5, 1.0, 2.0, 1.0]
    assert deltas["pct_sd_pc_1"].tolist() == [25.0, 50.0, 100.0, 50.0]
    assert deltas["pct_range_pc_1"].tolist() == [5.0, 10.0, 20.0, 10.0]
    assert get_ordered_conditions(deltas) == ["1 px", "next frame", "adjacent crop (128 px)"]

    summary = summarize_crop_shift_deltas(deltas, ["pc_1"])
    assert summary["condition"].tolist() == ["1 px", "next frame", "adjacent crop (128 px)"]
    assert summary["num_crops"].tolist() == [2, 1, 1]
    assert summary["median_pct_sd"].tolist() == pytest.approx([37.5, 50.0, 100.0])


def test_compare_to_stored_latents():
    metadata = pd.DataFrame(
        {
            "kind": [CROP_KIND_BASE, CROP_KIND_SHIFT, CROP_KIND_BASE],
            Column.DiffAEData.START_Y: [0, 0, 128],
            Column.DiffAEData.START_X: [0, 0, 0],
        }
    )
    latents = np.array([[1.0, 0.0], [5.0, 5.0], [0.0, 2.0]])
    stored = pd.DataFrame(
        {
            Column.DiffAEData.START_Y: [0, 128],
            Column.DiffAEData.START_X: [0, 0],
            "feat_0": [2.0, 1.0],
            "feat_1": [0.0, 0.0],
        }
    )

    validation = compare_to_stored_latents(latents, metadata, stored)

    assert validation["cosine_similarity"].tolist() == pytest.approx([1.0, 0.0])
    assert validation["relative_error"].tolist() == pytest.approx([0.5, np.sqrt(5)])
