from endo_pipeline.cli import Datasets, UniqueIntList


def main(
    datasets: Datasets | None = None,
    shift_distances: UniqueIntList | None = None,
    num_positions: int = 2,
    num_pcs: int = 3,
    model_manifest_name: str | None = None,
    run_name: str | None = None,
) -> None:
    """
    Measure how much DiffAE PCs change when a grid crop is shifted by a few pixels.

    #diffae #pca #gpu #test-ready

    For each grid crop away from the image edge, the workflow re-encodes the crop after shifting it
    by each shift distance in +x, -x, +y, and -y on the same preprocessed field of view. It projects
    each latent vector onto the PCA used by the pipeline and compares the PCs to those of the
    unshifted crop. As references, it also compares the same crop in the next frame and the adjacent
    grid crop. We choose to take the adjacent crop only in +x (one crop width to the right), as one
    neighbor per crop is enough for this comparison. Changes are reported as a percent of each PC's
    standard deviation over the PCA fit data.

    For each dataset, the workflow selects positions and an early, a middle, and a late timepoint
    that have a next frame, loads and preprocesses both frames, builds the crops, and encodes and
    projects them.

    ## Example usage

    To run the workflow in demo mode:

    ```bash
    uv run endopipe calculate-crop-shift-sensitivity -d -g 1
    ```

    To run the workflow for a single dataset and custom shift distances:

    ```bash
    uv run endopipe calculate-crop-shift-sensitivity --datasets DATASET_NAME \
        --shift-distances 1 2 4 8 16 -g 1
    ```

    ## Workflow demo

    Running the workflow in demo mode (`-d` or `--demo-mode`) uses only the first dataset, one
    position, and one timepoint.

    Parameters
    ----------
    datasets
        List of datasets or dataset collections to use. Defaults to three datasets used to fit the
        PCA and three held-out datasets.
    shift_distances
        Crop shift distances in pixels. Defaults to 1, 2, 4, and 8.
    num_positions
        Number of positions to use per dataset.
    num_pcs
        Number of leading PCs to compare.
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
    from endo_pipeline.configs import get_datasets_in_collection, load_dataset_config
    from endo_pipeline.io import get_output_path, load_dataframe, load_image, load_model
    from endo_pipeline.io.load_models import instantiate_model_target_class
    from endo_pipeline.library.analyze.pca import fit_pca
    from endo_pipeline.library.model.crop_shift_sensitivity import (
        build_shifted_crops,
        calculate_crop_shift_deltas,
        calculate_similarity_to_stored_latents,
        encode_and_project_crops,
        select_crop_shift_timepoints,
        summarize_crop_shift_deltas,
        transform_conditioning_image,
    )
    from endo_pipeline.library.model.image_loading import get_plane_indices
    from endo_pipeline.library.visualize.crop_shift_sensitivity import plot_crop_shift_sensitivity
    from endo_pipeline.manifests import (
        get_dataframe_location_for_dataset,
        get_zarr_location_for_position,
        load_dataframe_manifest,
        load_model_manifest,
    )
    from endo_pipeline.settings.column_names import ColumnName as Column
    from endo_pipeline.settings.column_names import ColumnNameTemplate as ColumnTemplate
    from endo_pipeline.settings.diffae_feature_dataframes import DIFFAE_FEATURE_COLUMN_NAMES
    from endo_pipeline.settings.image_data import DIFFAE_ZARR_RESOLUTION_LEVEL, Z_SLICE_OFFSETS
    from endo_pipeline.settings.workflow_defaults import (
        CROP_SHIFT_DATASETS,
        CROP_SHIFT_DISTANCES,
        CROP_SHIFT_TIMEPOINT_QUANTILES,
        DEFAULT_MODEL_MANIFEST_NAME,
        DEFAULT_MODEL_RUN_NAME,
        DEFAULT_PCA_DATASET_COLLECTION_NAME,
        GRID_BASED_FEATURES_FILTERED_MANIFEST_NAME,
    )

    logger = logging.getLogger(__name__)

    plt.style.use("endo_pipeline.figure")

    output_path = get_output_path(__file__)

    dataset_names = datasets or CROP_SHIFT_DATASETS
    shift_distances = shift_distances or CROP_SHIFT_DISTANCES
    model_manifest_name = model_manifest_name or DEFAULT_MODEL_MANIFEST_NAME
    run_name = run_name or DEFAULT_MODEL_RUN_NAME
    timepoint_quantiles = CROP_SHIFT_TIMEPOINT_QUANTILES

    if DEMO_MODE:
        dataset_names = dataset_names[:1]
        num_positions = 1
        timepoint_quantiles = timepoint_quantiles[1:2]
        logger.warning(
            "DEMO MODE - Limiting to %d dataset, %d position, and %d timepoint.",
            len(dataset_names),
            num_positions,
            len(timepoint_quantiles),
        )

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
            zarr_location = get_zarr_location_for_position(dataset_config, position)
            z_planes = get_plane_indices(dataset_config, position, *Z_SLICE_OFFSETS)

            for timepoint in timepoints:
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
                crop_starts = filtered_dataframe.loc[
                    (filtered_dataframe[Column.POSITION] == position)
                    & (filtered_dataframe[Column.TIMEPOINT] == timepoint),
                    [Column.DiffAEData.START_Y, Column.DiffAEData.START_X],
                ]
                crops, crop_metadata = build_shifted_crops(
                    images[0], images[1], crop_starts, crop_size, shift_distances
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

    # Unshifted crops should match the stored latents if preprocessing matches production
    logger.info("Minimum cosine similarity to stored latents: %.6f", min_cosine_similarity)
    if min_cosine_similarity < 0.999:
        logger.warning("Re-encoded crops differ from stored latents. Check preprocessing.")

    crop_pcs = pd.concat(all_crop_pcs, ignore_index=True)
    deltas = calculate_crop_shift_deltas(crop_pcs, pc_columns, pc_sds)
    summary = summarize_crop_shift_deltas(deltas, pc_columns)

    crop_pcs.to_parquet(output_path / "crop_pcs.parquet")
    deltas.to_parquet(output_path / "crop_shift_deltas.parquet")
    summary.to_csv(output_path / "crop_shift_summary.csv", index=False)
    plot_crop_shift_sensitivity(deltas, pc_columns, output_path)

    print(summary.round(2).to_string(index=False))


if __name__ == "__main__":
    from endo_pipeline.cli import workflow_cli

    workflow_cli(main)
