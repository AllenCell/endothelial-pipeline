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
    calculate_similarity_to_stored_latents,
    select_crop_shift_timepoints,
    summarize_crop_shift_deltas,
)
from endo_pipeline.settings.column_names import ColumnName as Column

START_Y = Column.DiffAEData.START_Y
START_X = Column.DiffAEData.START_X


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


def test_build_shifted_crops():
    # encode each pixel's (y, x) so crops reveal where they were taken from
    size = 8
    yy, xx = np.meshgrid(np.arange(32), np.arange(32), indexing="ij")
    image = (100 * yy + xx)[np.newaxis].astype(float)
    next_image = image + 0.5
    grid = np.arange(0, 32, size)
    crop_starts = pd.DataFrame(
        {START_Y: np.repeat(grid, len(grid)), START_X: np.tile(grid, len(grid))}
    )

    crops, metadata = build_shifted_crops(
        image, next_image, crop_starts, crop_size=size, shift_distances=[1, 2]
    )

    # only the 2 x 2 interior grid crops have every variant inside the image
    assert set(zip(metadata[START_Y], metadata[START_X], strict=True)) == {
        (8, 8),
        (8, 16),
        (16, 8),
        (16, 16),
    }
    # per grid crop: base, next frame, four directions per distance, one neighbor in +x
    assert crops.shape == (4 * (1 + 1 + 4 * 2 + 1), 1, size, size)
    assert metadata["kind"].value_counts().to_dict() == {
        CROP_KIND_SHIFT: 4 * 8,
        CROP_KIND_NEIGHBOR: 4,
        CROP_KIND_BASE: 4,
        CROP_KIND_NEXT_FRAME: 4,
    }

    def top_left(kind, direction="", shift=0):
        row = metadata.index[
            (metadata[START_Y] == 8)
            & (metadata[START_X] == 16)
            & (metadata["kind"] == kind)
            & (metadata["direction"] == direction)
            & (metadata["shift"] == shift)
        ]
        assert len(row) == 1
        return crops[row[0], 0, 0, 0]

    assert top_left(CROP_KIND_BASE) == 100 * 8 + 16
    assert top_left(CROP_KIND_NEXT_FRAME) == 100 * 8 + 16 + 0.5
    assert top_left(CROP_KIND_SHIFT, "+x", 2) == 100 * 8 + 18
    assert top_left(CROP_KIND_SHIFT, "-y", 1) == 100 * 7 + 16
    assert top_left(CROP_KIND_NEIGHBOR, "+x", size) == 100 * 8 + 16 + size


@pytest.fixture
def crop_pcs():
    key = {
        Column.DATASET: "dataset",
        Column.POSITION: 0,
        Column.TIMEPOINT: 0,
        START_Y: 0,
        START_X: 0,
    }
    rows = [
        {**key, "kind": CROP_KIND_BASE, "direction": "", "shift": 0, "pc_1": 1.0},
        {**key, "kind": CROP_KIND_SHIFT, "direction": "+x", "shift": 1, "pc_1": 1.5},
        {**key, "kind": CROP_KIND_SHIFT, "direction": "-x", "shift": 1, "pc_1": 0.0},
        {**key, "kind": CROP_KIND_NEXT_FRAME, "direction": "", "shift": 0, "pc_1": 2.0},
        {**key, "kind": CROP_KIND_NEIGHBOR, "direction": "+x", "shift": 128, "pc_1": 3.0},
    ]
    return pd.DataFrame(rows)


def test_calculate_crop_shift_deltas(crop_pcs):
    deltas = calculate_crop_shift_deltas(crop_pcs, ["pc_1"], np.array([2.0]))

    assert CROP_KIND_BASE not in set(deltas["kind"])
    assert deltas["pct_sd_pc_1"].tolist() == [25.0, 50.0, 50.0, 100.0]

    summary = summarize_crop_shift_deltas(deltas, ["pc_1"])
    assert summary["condition"].tolist() == ["1 px", "next frame", "adjacent crop"]
    assert summary["num_crops"].tolist() == [2, 1, 1]
    assert summary["median_pct_sd"].tolist() == pytest.approx([37.5, 50.0, 100.0])


def test_calculate_similarity_to_stored_latents():
    metadata = pd.DataFrame(
        {
            "kind": [CROP_KIND_BASE, CROP_KIND_SHIFT, CROP_KIND_BASE],
            START_Y: [0, 0, 128],
            START_X: [0, 0, 0],
        }
    )
    latents = np.array([[1.0, 0.0], [5.0, 5.0], [0.0, 2.0]])
    stored = pd.DataFrame(
        {START_Y: [128, 0], START_X: [0, 0], "feat_0": [1.0, 2.0], "feat_1": [0.0, 0.0]}
    )

    similarity = calculate_similarity_to_stored_latents(latents, metadata, stored)

    assert similarity.tolist() == pytest.approx([1.0, 0.0])


def test_build_shifted_crops_requires_adjacent_grid_crop():
    size = 8
    image = np.zeros((1, 32, 32))
    grid = np.arange(0, 32, size)
    crop_starts = pd.DataFrame(
        {START_Y: np.repeat(grid, len(grid)), START_X: np.tile(grid, len(grid))}
    )
    # remove the adjacent crop of (8, 8) from the grid
    crop_starts = crop_starts[~((crop_starts[START_Y] == 8) & (crop_starts[START_X] == 16))]

    _, metadata = build_shifted_crops(
        image, image, crop_starts, crop_size=size, shift_distances=[1]
    )

    assert set(zip(metadata[START_Y], metadata[START_X], strict=True)) == {(16, 8), (16, 16)}
