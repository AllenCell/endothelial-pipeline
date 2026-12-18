import matplotlib
import numpy as np

from endo_pipeline.library.visualize.crop_noise_sensitivity import plot_crop_noise_examples

matplotlib.use("Agg")


def test_plot_crop_noise_examples(tmp_path):
    # two rows (datasets) of four variants
    example_crops = np.random.default_rng(0).normal(size=(2, 4, 1, 8, 8))

    plot_crop_noise_examples(
        example_crops,
        ["0%", "next frame", "10%", "50%"],
        ["dataset 1", "dataset 2"],
        tmp_path,
        file_name="examples",
    )

    assert (tmp_path / "examples.png").exists()
    assert (tmp_path / "examples.pdf").exists()
