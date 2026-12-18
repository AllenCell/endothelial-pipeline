import numpy as np
import pandas as pd
import pytest

from endo_pipeline.library.model.crop_noise_sensitivity import (
    CROP_KIND_NOISE,
    add_pixel_noise,
    build_noised_crops,
    calculate_crop_noise_deltas,
    get_example_crops,
)
from endo_pipeline.library.model.crop_shift_sensitivity import CROP_KIND_BASE, CROP_KIND_NEXT_FRAME
from endo_pipeline.settings.column_names import ColumnName as Column

START_Y = Column.DiffAEData.START_Y
START_X = Column.DiffAEData.START_X


@pytest.mark.parametrize("noise_fraction", [0.0, 0.3, 1.0])
def test_add_pixel_noise(noise_fraction):
    crops = np.zeros((10, 2, 64, 64), dtype=np.float32)
    # zero noise sd makes every noised pixel exactly equal to the channel mean
    mean = np.array([1.0, 2.0]).reshape(2, 1, 1)

    noised = add_pixel_noise(
        crops, noise_fraction, mean, np.zeros_like(mean), np.random.default_rng(0)
    )

    assert noised.shape == crops.shape
    assert noised.dtype == crops.dtype
    is_noised = noised != 0
    # pixels are noised in all channels at once, with each channel's mean
    np.testing.assert_array_equal(is_noised[:, 0], is_noised[:, 1])
    assert set(np.unique(noised[:, 1])) <= {0.0, 2.0}
    assert is_noised.mean() == pytest.approx(noise_fraction, abs=0.01)


def test_build_noised_crops():
    # encode each pixel's (y, x) so crops reveal where they were taken from
    size = 8
    yy, xx = np.meshgrid(np.arange(32), np.arange(32), indexing="ij")
    image = (100 * yy + xx)[np.newaxis].astype(float)
    next_image = image + 0.5
    crop_starts = pd.DataFrame({START_Y: [0, 8, 24], START_X: [16, 0, 24]}, index=[5, 7, 9])

    crops, metadata = build_noised_crops(
        image, next_image, crop_starts, size, [50, 10], np.random.default_rng(0)
    )

    # per grid crop: unnoised, two noise percents, next frame
    assert crops.shape == (3 * 4, 1, size, size)
    assert (
        metadata["kind"].tolist()
        == [CROP_KIND_BASE] * 3 + [CROP_KIND_NOISE] * 6 + [CROP_KIND_NEXT_FRAME] * 3
    )
    assert metadata["noise_percent"].tolist() == [0] * 3 + [10] * 3 + [50] * 3 + [0] * 3
    assert metadata[START_Y].tolist() == [0, 8, 24] * 4

    np.testing.assert_array_equal(crops[1, 0], image[0, 8:16, 0:8])
    np.testing.assert_array_equal(crops[-1, 0], next_image[0, 24:32, 24:32])
    # noised crops keep the unnoised pixels and change roughly the given fraction
    changed = crops[3:9] != np.tile(crops[:3], (2, 1, 1, 1))
    assert changed[:3].mean() == pytest.approx(0.1, abs=0.1)
    assert changed[3:].mean() == pytest.approx(0.5, abs=0.1)

    example, labels = get_example_crops(crops, metadata)

    # the middle grid crop, with the next frame right after the unnoised crop
    assert labels == ["0%", "next frame", "10%", "50%"]
    np.testing.assert_array_equal(example, crops[[1, 10, 4, 7]])


def test_calculate_crop_noise_deltas():
    key = {
        Column.DATASET: "dataset",
        Column.POSITION: 0,
        Column.TIMEPOINT: 0,
        START_Y: 0,
        START_X: 0,
    }
    crop_pcs = pd.DataFrame(
        [
            {**key, "kind": CROP_KIND_BASE, "noise_percent": 0, "pc_1": 1.0},
            {**key, "kind": CROP_KIND_NOISE, "noise_percent": 10, "pc_1": 1.5},
            {**key, "kind": CROP_KIND_NOISE, "noise_percent": 100, "pc_1": 5.0},
            {**key, "kind": CROP_KIND_NEXT_FRAME, "noise_percent": 0, "pc_1": 2.0},
        ]
    )

    crop_deltas = calculate_crop_noise_deltas(crop_pcs, ["pc_1"], np.array([2.0]))

    # one row per crop, keeping the PC values, with changes relative to the unnoised crop
    assert crop_deltas["pc_1"].tolist() == [1.0, 1.5, 5.0, 2.0]
    assert crop_deltas["condition"].tolist() == ["0%", "10%", "100%", "next frame"]
    np.testing.assert_array_equal(crop_deltas["pct_sd_pc_1"], [np.nan, 25.0, 200.0, 50.0])
