from endo_pipeline.cli import UniqueIntList


def main(include_movies: UniqueIntList | None = None) -> None:
    """
    **Supplemental Movies**. Timelapse movies of VE-cadherin maximum intensity
    Z-projection, brightfield, and brightfield standard deviation Z-projections

    #supp-movies #workers

    | Movie | Description                                                           | Type       |
    | ----- | --------------------------------------------------------------------- | ---------- |
    | 1     | Example replicate at 6 dyn/cm² stitched across all positions          | _stitched_ |
    | 2     | Example replicate at 6 dyn/cm² FOV (1000 x 1000 px)                   | _fov_      |
    | 3     | Example replicate at 6 dyn/cm² inset (256 x 256 px)                   | _inset_    |
    | 4     | Example replicate at 21 dyn/cm² stitched across all positions         | _stitched_ |
    | 5     | Example replicate at 21 dyn/cm² FOV (1000 x 1000 px)                  | _fov_      |
    | 6     | Example replicate at 21 dyn/cm² inset (256 x 256)                     | _inset_    |
    | 7     | Retraction fiber blob example crop                                    | _merge_    |
    | 8     | Example replicate at 6 dyn/cm² FOV (1000 x 1000 px)                   | _fov_      |
    | 9     | Example replicate at 12 dyn/cm² stitched across all positions         | _stitched_ |
    | 10    | Example replicate at 12 dyn/cm² FOV (1000 x 1000 px)                  | _fov_      |
    | 11    | Example replicate at 12 dyn/cm² stitched across all positions         | _stitched_ |
    | 12    | Example replicate at 12 dyn/cm² FOV (1000 x 1000 px)                  | _fov_      |
    | 13    | Example replicate at 15 dyn/cm² stitched across all positions         | _stitched_ |
    | 14    | Example replicate at 15 dyn/cm² FOV (1000 x 1000 px)                  | _fov_      |
    | 15    | Example replicate at 15 dyn/cm² stitched across all positions         | _stitched_ |
    | 16    | Example replicate at 15 dyn/cm² FOV (1000 x 1000 px)                  | _fov_      |
    | 17    | Example replicate at 21 dyn/cm² FOV (1000 x 1000 px)                  | _fov_      |
    | 18    | Example replicate from 6 to 21 dyn/cm² stitched across all positions  | _stitched_ |
    | 19    | Example replicate from 21 to 6 dyn/cm² stitched across all positions  | _stitched_ |
    | 20    | Example replicate from 6 to 15 dyn/cm² stitched across all positions  | _stitched_ |
    | 21    | Example replicate from 21 to 12 dyn/cm² stitched across all positions | _stitched_ |
    | 22    | Sorting control replicate stitched across all positions               | _stitched_ |
    | 23    | Sorting control replicate FOV (1000 x 1000 px)                        | _fov_      |
    | 24    | Exon3Del replicate stitched across all positions                      | _stitched_ |
    | 25    | Exon3Del replicate FOV (1000 x 1000 px)                               | _fov_      |
    | 26    | Exon3Del replicate inset (256 x 256 px)                               | _inset_    |

    ## Example usage

    To run the movie workflow:

    ```bash
    uv run endopipe supp-movies
    ```

    To run the movie workflow for a specific movie:

    ```bash
    uv run endopipe supp-movies MOVIE
    ```

    To load frames in parallel with multiple workers (movies are still created
    one at a time, with frames written in timepoint order):

    ```bash
    uv run endopipe supp-movies -n 3
    ```

    Each worker holds the full z-stacks for all positions of one frame in memory
    when building stitched movies, so keep the number of workers small. Frames
    are read over the network, so more than ~3 workers is unlikely to help on a
    1 Gbps connection.

    ## Movie types

    Movies are one of four types:

    - _stitched_ = all positions stitched together for EGFP and BF std dev
      channels, filtered to steady-state timepoints
    - _fov_ = FOV of position for EGFP, BF, and BF std dev channels, cropped to
      1000 x 1000 px from the figure crop origin, filtered to steady-state timepoints
    - _inset_ = inset of position for EGFP, BF, and BF std dev channels, cropped
      to match figure
    - _merge_ = EGFP and BF channels along with merged EGFP+BF

    Parameters
    ----------
    include_movies
        List of movies to generate. Leave empty to generate all movies.
    """

    from functools import partial

    from endo_pipeline.cli import NUM_WORKERS
    from endo_pipeline.io import get_output_path
    from endo_pipeline.library.visualize.timelapse_movies import (
        create_fov_timelapse_movie_for_example,
        create_inset_timelapse_movie_for_example,
        create_merge_timelapse_movie_for_example,
        create_stitched_timelapse_movie_for_example,
    )
    from endo_pipeline.settings.examples import (
        FIGURE_1_BIO_SYSTEM_EXAMPLE_IMAGES,
        FIGURE_3_EXAMPLE_IMAGES,
        FIGURE_6_EXAMPLE_IMAGES,
        FLOW_SWITCH_MOVIE_EXAMPLES,
        SUPP_FIG_RETRACTION_FIBER_BLOB,
    )

    output_path = get_output_path(__file__)

    # Build list of all supplemental movies
    movie_examples_and_types = []

    # Figure 1: S1-S6 (2 examples x 3 videos: stitched + FOV + inset)
    for example in FIGURE_1_BIO_SYSTEM_EXAMPLE_IMAGES:
        movie_examples_and_types.append((example, "stitched"))
        movie_examples_and_types.append((example, "fov"))
        movie_examples_and_types.append((example, "inset_figure_1"))

    # Figure S11: S7 (retraction fiber blob crop)
    movie_examples_and_types.append((SUPP_FIG_RETRACTION_FIBER_BLOB, "merge"))

    # Figure 3: S8-S17 (4 unique stitched + 6 FOV; skip stitched for datasets in Figure 1)
    fig1_datasets = {example.dataset_name for example in FIGURE_1_BIO_SYSTEM_EXAMPLE_IMAGES}
    for example in FIGURE_3_EXAMPLE_IMAGES:
        if example.dataset_name not in fig1_datasets:
            movie_examples_and_types.append((example, "stitched"))
        movie_examples_and_types.append((example, "fov"))

    # Figure 5: S18-S21 (4 examples x 1 video: stitched)
    for example in FLOW_SWITCH_MOVIE_EXAMPLES:
        movie_examples_and_types.append((example, "stitched"))

    # Figure 6: S22-S26 (3 examples x 2 videos: stitched + FOV, + 1 inset for
    # knock_down; skip stitched and fov for datasets in Figure 1)
    for example in FIGURE_6_EXAMPLE_IMAGES:
        if example.dataset_name not in fig1_datasets:
            movie_examples_and_types.append((example, "stitched"))
            movie_examples_and_types.append((example, "fov"))
        if example.description == "knock_down":
            movie_examples_and_types.append((example, "inset_knock_down"))

    # Generate all movies if specific movies are not selected
    include_movies = include_movies or list(range(1, len(movie_examples_and_types) + 1))

    # Frames within each movie are loaded in parallel across workers
    num_workers = NUM_WORKERS or 1

    # Define movie builders
    movie_builder_map = {
        "stitched": partial(
            create_stitched_timelapse_movie_for_example,
            output_path=output_path,
            num_workers=num_workers,
        ),
        "fov": partial(
            create_fov_timelapse_movie_for_example,
            output_path=output_path,
            crop_size=1000,
            num_workers=num_workers,
        ),
        "inset_figure_1": partial(
            create_inset_timelapse_movie_for_example,
            output_path=output_path,
            crop_size=256,
            crop_x_offset=5,
            crop_y_offset=372,
            num_workers=num_workers,
        ),
        "inset_knock_down": partial(
            create_inset_timelapse_movie_for_example,
            output_path=output_path,
            crop_size=256,
            crop_x_offset=50,
            crop_y_offset=500,
            num_workers=num_workers,
        ),
        "merge": partial(
            create_merge_timelapse_movie_for_example,
            output_path=output_path,
            crop_size=400,
            timepoint_offset=15,
            num_workers=num_workers,
        ),
    }

    # Create movies one at a time
    for movie in include_movies:
        example, movie_type = movie_examples_and_types[movie - 1]
        movie_builder = movie_builder_map[movie_type]
        movie_builder(example=example, file_prefix=f"supp_movie_{movie}_")


if __name__ == "__main__":
    from endo_pipeline.cli import workflow_cli

    workflow_cli(main)
