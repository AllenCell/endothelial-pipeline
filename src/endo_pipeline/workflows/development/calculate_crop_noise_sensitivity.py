from endo_pipeline.cli import Datasets, UniqueIntList


def main(
    datasets: Datasets | None = None,
    noise_percents: UniqueIntList | None = None,
    num_positions: int = 2,
    num_pcs: int = 3,
    random_seed: int = 42,
    model_manifest_name: str | None = None,
    run_name: str | None = None,
) -> None:
    """
    Measure how much DiffAE PCs change when a fraction of a grid crop's pixels is noised.

    #diffae #pca #gpu #test-ready

    For each grid crop, the workflow replaces a random percent of the crop's pixels with Gaussian
    noise, for each noise percent. Noise is drawn with the per-channel mean and standard deviation
    of the preprocessed field of view, so noised pixels have the same intensity distribution as the
    image. It encodes the unnoised, noised, and next-frame crops and projects each latent vector
    onto the PCA used by the pipeline.

    PC changes of the noised crops are calculated relative to the unnoised crop. As a reference,
    the change between the unnoised crop and the same crop in the next frame is included, similar
    to the crop shift sensitivity workflow. Changes are reported as a percent of each PC's standard
    deviation over the PCA fit data. The PCs and changes of every crop are saved in one dataframe.

    For each dataset, the workflow selects positions and an early, a middle, and a late timepoint
    that have a next frame, the same as the crop shift sensitivity workflow.

    The workflow also plots one example crop for each of the low, high, and intermediate shear
    stress example datasets in `SUPP_FIG_PARAM_SWEEP`, whether or not they are in `datasets`. Each
    example is the middle grid crop of the first selected frame, with the next-frame crop right
    next to the unnoised crop, followed by the noised crops. Example crops are not encoded.

    ## Example usage

    To run the workflow in demo mode:

    ```bash
    uv run endopipe calculate-crop-noise-sensitivity -d -g 1
    ```

    To run the workflow for a single dataset and custom noise percents:

    ```bash
    uv run endopipe calculate-crop-noise-sensitivity --datasets DATASET_NAME \
        --noise-percents 1 5 10 15 20 -g 1
    ```

    ## Workflow demo

    Running the workflow in demo mode (`-d` or `--demo-mode`) uses only the first dataset, one
    position, and one timepoint, and plots only the first example dataset.

    Parameters
    ----------
    datasets
        List of datasets or dataset collections to use. Defaults to the DiffAE model training
        datasets.
    noise_percents
        Percents of crop pixels to replace with noise. Defaults to 1, 5, 10, and 20.
    num_positions
        Number of positions to use per dataset.
    num_pcs
        Number of leading PCs to compare.
    random_seed
        Seed for the random number generator used to add noise.
    model_manifest_name
        Name of the DiffAE model manifest. Defaults to the default model.
    run_name
        Run name in the model manifest. Defaults to the default run.
    """

    import logging
    from typing import cast

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from omegaconf import DictConfig

    from endo_pipeline.cli import DEMO_MODE, NUM_GPUS
    from endo_pipeline.configs import DatasetConfig, get_datasets_in_collection, load_dataset_config
    from endo_pipeline.io import get_output_path, load_dataframe, load_image, load_model
    from endo_pipeline.io.load_models import instantiate_model_target_class
    from endo_pipeline.library.analyze.pca import fit_pca
    from endo_pipeline.library.model.crop_noise_sensitivity import (
        build_noised_crops,
        calculate_crop_noise_deltas,
        get_example_crops,
    )
    from endo_pipeline.library.model.crop_shift_sensitivity import (
        CROP_KIND_BASE,
        calculate_similarity_to_stored_latents,
        encode_and_project_crops,
        select_crop_shift_timepoints,
        summarize_crop_shift_deltas,
        transform_conditioning_image,
    )
    from endo_pipeline.library.model.image_loading import get_plane_indices
    from endo_pipeline.library.visualize.crop_noise_sensitivity import (
        plot_crop_noise_examples,
        plot_crop_noise_sensitivity,
    )
    from endo_pipeline.manifests import (
        get_dataframe_location_for_dataset,
        get_zarr_location_for_position,
        load_dataframe_manifest,
        load_model_manifest,
    )
    from endo_pipeline.settings.column_names import ColumnName as Column
    from endo_pipeline.settings.column_names import ColumnNameTemplate as ColumnTemplate
    from endo_pipeline.settings.diffae_feature_dataframes import DIFFAE_FEATURE_COLUMN_NAMES
    from endo_pipeline.settings.examples import SUPP_FIG_PARAM_SWEEP
    from endo_pipeline.settings.image_data import DIFFAE_ZARR_RESOLUTION_LEVEL, Z_SLICE_OFFSETS
    from endo_pipeline.settings.unicode import UnicodeCharacters as Unicode
    from endo_pipeline.settings.workflow_defaults import (
        CROP_NOISE_DATASET_COLLECTION_NAME,
        CROP_NOISE_PERCENTS,
        CROP_SHIFT_TIMEPOINT_QUANTILES,
        DEFAULT_MODEL_MANIFEST_NAME,
        DEFAULT_MODEL_RUN_NAME,
        DEFAULT_PCA_DATASET_COLLECTION_NAME,
        GRID_BASED_FEATURES_FILTERED_MANIFEST_NAME,
    )

    logger = logging.getLogger(__name__)

    plt.style.use("endo_pipeline.figure")

    output_path = get_output_path(__file__)

    dataset_names = datasets or get_datasets_in_collection(CROP_NOISE_DATASET_COLLECTION_NAME)
    example_dataset_names = SUPP_FIG_PARAM_SWEEP
    noise_percents = noise_percents or CROP_NOISE_PERCENTS
    model_manifest_name = model_manifest_name or DEFAULT_MODEL_MANIFEST_NAME
    run_name = run_name or DEFAULT_MODEL_RUN_NAME
    timepoint_quantiles = CROP_SHIFT_TIMEPOINT_QUANTILES

    if any(not 0 < percent <= 100 for percent in noise_percents):
        raise ValueError(f"Noise percents must be in (0, 100], got {noise_percents}")

    if DEMO_MODE:
        dataset_names = dataset_names[:1]
        example_dataset_names = example_dataset_names[:1]
        num_positions = 1
        timepoint_quantiles = timepoint_quantiles[1:2]
        logger.warning(
            "DEMO MODE - Limiting to %d dataset, %d position, and %d timepoint.",
            len(dataset_names),
            num_positions,
            len(timepoint_quantiles),
        )

    rng = np.random.default_rng(random_seed)
    pc_columns = [ColumnTemplate.PCA_FEATURE % (i + 1) for i in range(num_pcs)]
    pca_fit_datasets = set(get_datasets_in_collection(DEFAULT_PCA_DATASET_COLLECTION_NAME))

    # Load model and model config
    model_manifest = load_model_manifest(model_manifest_name)
    model_ = load_model(model_manifest.locations[run_name], instantiate=False)
    model_config = cast(DictConfig, model_.cfg)
    model = instantiate_model_target_class(model_)
    crop_size = model_config.model.image_shape[-1]

    # Fit PCA on the same reference data as the pipeline
    feature_manifest_name = f"{model_manifest_name}_{run_name}_grid_based"
    pca = fit_pca(dataframe_manifest_name=feature_manifest_name)
    pc_sds = np.sqrt(pca.explained_variance_[:num_pcs])

    filtered_manifest = load_dataframe_manifest(GRID_BASED_FEATURES_FILTERED_MANIFEST_NAME)
    feature_manifest = load_dataframe_manifest(feature_manifest_name)
    key_columns = [
        Column.POSITION,
        Column.TIMEPOINT,
        Column.DiffAEData.START_Y,
        Column.DiffAEData.START_X,
    ]

    def build_frame_crops(
        dataset_config: DatasetConfig, crop_starts: pd.DataFrame, position: int, timepoint: int
    ) -> tuple[np.ndarray, pd.DataFrame]:
        """Load and preprocess a frame and the next frame, and build the noised crops."""

        zarr_location = get_zarr_location_for_position(dataset_config, position)
        z_planes = get_plane_indices(dataset_config, position, *Z_SLICE_OFFSETS)
        images = [
            transform_conditioning_image(
                load_image(
                    zarr_location,
                    level=DIFFAE_ZARR_RESOLUTION_LEVEL,
                    timepoints=t,
                    squeeze=True,
                    compute=True,
                ),
                z_planes,
                model_config,
            )
            for t in (timepoint, timepoint + 1)
        ]
        frame_crop_starts = crop_starts.loc[
            (crop_starts[Column.POSITION] == position)
            & (crop_starts[Column.TIMEPOINT] == timepoint),
            [Column.DiffAEData.START_Y, Column.DiffAEData.START_X],
        ]
        return build_noised_crops(
            images[0], images[1], frame_crop_starts, crop_size, noise_percents, rng
        )

    all_crop_pcs = []
    min_cosine_similarity = 1.0

    for dataset_name in dataset_names:
        if dataset_name not in filtered_manifest.locations:
            logger.warning(
                "Dataset '%s' not found in manifest '%s'. Skipping.",
                dataset_name,
                GRID_BASED_FEATURES_FILTERED_MANIFEST_NAME,
            )
            continue

        dataset_config = load_dataset_config(dataset_name)
        filtered_location = get_dataframe_location_for_dataset(filtered_manifest, dataset_name)
        filtered_dataframe = load_dataframe(filtered_location, delay=True)[key_columns].compute()
        feature_location = get_dataframe_location_for_dataset(feature_manifest, dataset_name)
        feature_dataframe = load_dataframe(feature_location, delay=True)[
            [*key_columns, *DIFFAE_FEATURE_COLUMN_NAMES]
        ].compute()

        selected = select_crop_shift_timepoints(
            filtered_dataframe, num_positions, timepoint_quantiles
        )

        for position, timepoints in selected.items():
            for timepoint in timepoints:
                crops, crop_metadata = build_frame_crops(
                    dataset_config, filtered_dataframe, position, timepoint
                )
                latents, pcs = encode_and_project_crops(model, pca, crops, num_pcs, NUM_GPUS)

                identifiers = {
                    Column.DATASET: dataset_name,
                    Column.POSITION: position,
                    Column.TIMEPOINT: timepoint,
                }
                crop_pcs = crop_metadata.assign(
                    **identifiers,
                    in_pca_fit=dataset_name in pca_fit_datasets,
                    **dict(zip(pc_columns, pcs.T, strict=True)),
                )
                all_crop_pcs.append(crop_pcs)

                stored = feature_dataframe[
                    (feature_dataframe[Column.POSITION] == position)
                    & (feature_dataframe[Column.TIMEPOINT] == timepoint)
                ]
                similarity = calculate_similarity_to_stored_latents(latents, crop_metadata, stored)
                min_cosine_similarity = min(min_cosine_similarity, similarity.min())

                logger.info(
                    "Encoded %d crops for [ %s ] position %d timepoint %d",
                    len(crops),
                    dataset_name,
                    position,
                    timepoint,
                )

    if not all_crop_pcs:
        logger.warning("No crops were encoded. Exiting.")
        return

    # Unnoised crops should match the stored latents if preprocessing matches production
    logger.info("Minimum cosine similarity to stored latents: %.6f", min_cosine_similarity)
    if min_cosine_similarity < 0.999:
        logger.warning("Re-encoded crops differ from stored latents. Check preprocessing.")

    crop_deltas = calculate_crop_noise_deltas(
        pd.concat(all_crop_pcs, ignore_index=True), pc_columns, pc_sds
    )
    deltas = crop_deltas[crop_deltas["kind"] != CROP_KIND_BASE]
    summary = summarize_crop_shift_deltas(deltas, pc_columns)

    crop_deltas.to_parquet(output_path / "crop_noise_pcs.parquet")
    summary.to_csv(output_path / "crop_noise_summary.csv", index=False)
    plot_crop_noise_sensitivity(deltas, pc_columns, output_path)

    # Plot the middle grid crop of the first selected frame of each example dataset
    example_crops = []
    example_row_titles = []
    example_column_titles: list[str] = []
    for dataset_name in example_dataset_names:
        if dataset_name not in filtered_manifest.locations:
            logger.warning("Example dataset '%s' not found. Skipping.", dataset_name)
            continue

        filtered_location = get_dataframe_location_for_dataset(filtered_manifest, dataset_name)
        filtered_dataframe = load_dataframe(filtered_location, delay=True)[key_columns].compute()
        selected = select_crop_shift_timepoints(filtered_dataframe, 1, timepoint_quantiles[:1])
        if not selected:
            continue

        position, (timepoint,) = next(iter(selected.items()))
        dataset_config = load_dataset_config(dataset_name)
        crops, crop_metadata = build_frame_crops(
            dataset_config, filtered_dataframe, position, timepoint
        )
        example, example_column_titles = get_example_crops(crops, crop_metadata)
        example_crops.append(example)
        shear_stress_bin = dataset_config.flow_conditions[-1].shear_stress_bin
        example_row_titles.append(
            f"{shear_stress_bin} dyn/cm{Unicode.SQUARED}\n"
            f"Replicate {dataset_config.replicate_number}"
        )

    if example_crops:
        plot_crop_noise_examples(
            np.stack(example_crops), example_column_titles, example_row_titles, output_path
        )


if __name__ == "__main__":
    from endo_pipeline.cli import workflow_cli

    workflow_cli(main)
