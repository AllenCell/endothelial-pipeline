import matplotlib
import numpy as np
import pandas as pd

from endo_pipeline.library.model.crop_noise_sensitivity import build_noised_crops
from endo_pipeline.library.visualize.crop_noise_sensitivity import plot_crop_noise_examples
from endo_pipeline.settings.column_names import ColumnName as Column

matplotlib.use("Agg")


def test_plot_crop_noise_examples(tmp_path):
    rng = np.random.default_rng(0)
    image = rng.normal(size=(1, 32, 32))
    grid = np.arange(0, 32, 8)
    crop_starts = pd.DataFrame(
        {
            Column.DiffAEData.START_Y: np.repeat(grid, len(grid)),
            Column.DiffAEData.START_X: np.tile(grid, len(grid)),
        }
    )
    crops, metadata = build_noised_crops(image, image, crop_starts, 8, [10, 100], rng)

    plot_crop_noise_examples(crops, metadata, tmp_path, file_name="examples", num_examples=2)

    assert (tmp_path / "examples.png").exists()
    assert (tmp_path / "examples.pdf").exists()
