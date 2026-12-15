"""Methods for adding metadata for data release."""

from pathlib import Path
from typing import Any

from endo_pipeline.configs import (
    ChannelName,
    DatasetConfig,
    get_available_dataset_names,
    get_datasets_in_collection,
    load_dataset_config,
)
from endo_pipeline.manifests import (
    DataframeManifest,
    ImageManifest,
    ModelManifest,
    get_dataframe_location_for_dataset,
    get_image_location_for_dataset,
    get_model_location_for_run,
)
from endo_pipeline.settings.image_data import (
    NUM_ZSLICES,
    IMG_SHAPE_RESOLUTION_0_3i_X,
    IMG_SHAPE_RESOLUTION_0_3i_Y,
    PIXEL_SIZE_3i_20x,
    Z_STEP_SIZE_ACTUAL_3i_20x,
)
from endo_pipeline.settings.unicode import UnicodeCharacters

CELL_LINES_METADATA = {
    "AICS-126 cl. 41": "Vascular endothelial VE-cadherin (CD144-sorted)",
    "AICS-126 cl. 41 CD31-sorted": "Vascular endothelial VE-cadherin (CD31-sorted)",
    "AICS-177 cl. 26": "Vascular endothelial VE-cadherin Exon 3 Deletion (CD31-sorted)",
}
"""Metadata mapping for cell lines."""


CHANNEL_WAVELENGTH_METADATA = {
    ChannelName.EGFP: "488 nm excitation laser (LuxX Diode laser series)",
    ChannelName.BF: "740 nm LED (Lambda TLED+, Sutter Instruments)",
    ChannelName.NucViolet: "405 nm excitation laser (LuxX Diode laser series)",
    ChannelName.SOX17: "561 nm excitation laser (LuxX Diode laser series)",
    ChannelName.NR2F2: "640 nm excitation laser (LuxX Diode laser series)",
    ChannelName.DAPI: "405 nm excitation laser (LuxX Diode laser series)",
}
"""Metadata mapping for channel wavelength."""


CHANNEL_CONTENT_METADATA = {
    ChannelName.EGFP: "mEGFP-VE-cadherin fluorescence emission",
    ChannelName.BF: "Transmitted light signal (brightfield)",
    ChannelName.NucViolet: "Nuclear Violet LCS1 stain emission",
    ChannelName.SOX17: "Anti-Sox17 Clone OTI3B10 Mouse Monoclonal Antibody, Goat anti-Mouse IgG (H+L) Alexa Fluor™ Plus 555 emission",
    ChannelName.NR2F2: "Anti-NR2F2 Rabbit Monoclonal Antibody, Goat anti-Rabbit IgG (H+L) Alexa Fluor™ Plus 647 emission",
    ChannelName.DAPI: "DAPI stain emission",
}
"""Metadata mapping for channel content."""

CHANNEL_LASER_POWER_METADATA = {
    ChannelName.EGFP: "2",
    ChannelName.BF: "Intensity histogram of brightfield images was adjusted to peak at around ~14,000 in grayscale value",
    ChannelName.NucViolet: "0.8",
    ChannelName.SOX17: "11",
    ChannelName.NR2F2: "11",
    ChannelName.DAPI: "1",
}
"""Metadata mapping for channel laser power."""


def build_image_manifest_release_metadata(
    manifest: ImageManifest, dataset_config: DatasetConfig, position: int
) -> dict:
    """Build release metadata for image manifest."""

    s3uri = get_image_location_for_dataset(manifest, dataset_config, position).s3uri

    assert s3uri is not None

    metadata: dict[str, Any] = {}

    add_file_metadata(metadata, s3uri, manifest.name)
    add_general_metadata(metadata)
    add_dataset_metadata(metadata, dataset_config, manifest.name)
    add_image_metadata(metadata, dataset_config, manifest.name)

    return metadata


def build_dataframe_manifest_release_metadata(
    manifest: DataframeManifest, location_key: str
) -> dict:
    s3uri = get_dataframe_location_for_dataset(manifest, location_key).s3uri

    assert s3uri is not None

    metadata: dict[str, Any] = {}

    add_file_metadata(metadata, s3uri, manifest.name)
    add_general_metadata(metadata)

    if location_key in get_available_dataset_names():
        dataset_config = load_dataset_config(location_key)
        add_dataset_metadata(metadata, dataset_config, manifest.name)

    if "training" in manifest.name:
        metadata["File Type"] = "Model Training Files"
        metadata["File Collection"] = DATASET_COLLECTION_NAMES["diffae_model_training"]
    else:
        add_dataframe_metadata(metadata, manifest)

    return metadata


def build_model_manifest_release_metadata(manifest: ModelManifest, location_key: str) -> list[dict]:
    s3uri = get_model_location_for_run(manifest, location_key).s3uri

    assert s3uri is not None
    s3uri = [s3uri] if isinstance(s3uri, str) else s3uri

    metadata_list = []

    for uri in s3uri:
        metadata: dict[str, Any] = {}
        add_file_metadata(metadata, uri, manifest.name)
        add_general_metadata(metadata)
        add_model_metadata(metadata, manifest.name)
        metadata_list.append(metadata)

    return metadata_list


def add_file_metadata(metadata: dict, s3uri: str, manifest_name: str) -> None:
    """Add metadata about the file itself."""

    _, key = s3uri.replace("s3://", "").split("/", 1)

    metadata["File Path"] = s3uri
    metadata["File Name"] = key.replace("aics/endo_cell_state_dynamics/", "")
    metadata["File Format"] = "".join(Path(key).suffixes)[1:]
    metadata["File Manifest"] = manifest_name
    metadata["File Type"] = None  # filled in by manifest-specific method
    metadata["File Collection"] = None  # filled in by manifest-specific method


def add_general_metadata(metadata: dict) -> None:
    """Add metadata that applies to all file types."""

    publication = {}
    publication["Title"] = (
        "Dynamics of ML-based Morphological Features Indicate a Shear Stress-Dependent Bifurcation of hiPSC-Derived Endothelial Cell States"
    )
    publication["DOI"] = "doi: placeholder"
    metadata["Publication"] = publication


DATASET_COLLECTION_NAMES = {
    "shear_stress": "Shear Stress Dataset",
    "diffae_model_training": "DiffAE Dataset",
    "nuclear_labelfree_model_training": "Nuclear Label-Free Model Training Dataset",
    "perturbation": "VE-Cadherin Exon3Del Perturbation Dataset",
    "immunofluorescence": "Immunofluorescence",
    "live_cdh5_seg_based_feat_datasets": "VE-cadherin Segmentations",
}
"""Mapping of collection names to dataset display names."""


def add_dataset_metadata(metadata: dict, dataset: DatasetConfig, manifest_name: str) -> None:
    """Add metadata specific to the dataset."""

    specimen: dict[str, Any] = {}
    experiment: dict[str, Any] = {}

    dataset_names = []
    for collection, display_name in DATASET_COLLECTION_NAMES.items():
        if dataset.name in get_datasets_in_collection(collection):
            dataset_names.append(display_name)
    metadata["File Collection"] = ", ".join(dataset_names) if dataset_names else ""

    experiment["Identity"] = dataset.barcode
    experiment["Date"] = dataset.date
    experiment["Original File ID"] = dataset.fmsid
    specimen["Organism"] = "human"
    specimen["Biological Entity"] = "WTC-11 hiPSC derived endothelial cells"
    specimen["Cell Line"] = CELL_LINES_METADATA[dataset.cell_lines[0]]
    specimen["Replicate"] = dataset.replicate_number

    if manifest_name == "image_zarr":
        specimen["Live or Fixed Cell Sample"] = dataset.live_or_fixed_sample
        specimen["Preparation Method"] = "See method description in publication"

    shear_stress_bins = list(dict.fromkeys(fc.shear_stress_bin for fc in dataset.flow_conditions))
    experiment[f"Shear Stress Bin (dyn/cm{UnicodeCharacters.SQUARED})"] = " to ".join(
        str(b) for b in shear_stress_bins
    )

    experiment["Shear Stress"] = {}
    for index, flow_condition in enumerate(dataset.flow_conditions):
        shear_stress = {}
        shear_stress[f"Level (dyn/cm{UnicodeCharacters.SQUARED})"] = round(
            flow_condition.shear_stress
        )
        shear_stress["Frame Start"] = flow_condition.start if index != 0 else 0
        shear_stress["Frame Stop"] = flow_condition.stop
        experiment["Shear Stress"][index + 1] = shear_stress

    flow_start = dataset.flow_conditions[0].start
    time_interval = dataset.time_interval_in_minutes or 1
    experiment["Shear Duration Prior to Imaging (min)"] = abs(flow_start) * time_interval

    metadata["Biological Specimen"] = specimen
    metadata["Experimental Condition"] = experiment


def add_image_metadata(metadata: dict, dataset: DatasetConfig, manifest_name: str) -> None:
    """Add image-only metadata."""

    acquisition: dict[str, Any] = {}
    image: dict[str, Any] = {}

    metadata["File Type"] = "Image Data"

    if manifest_name == "image_zarr":
        acquisition["Imaging Method"] = f"{dataset.microscope} spinning disk confocal microscopy"
        acquisition["Image Acquisition Settings"] = "See method description in publication"
        acquisition["Objective"] = dataset.objective
        acquisition["Objective Immersion Medium Refraction Index"] = "air RI=1.0"

        acquisition["Channels"] = {}
        for index, channel_name in enumerate(dataset.channel_names):
            channel = {}
            channel["Wavelength"] = CHANNEL_WAVELENGTH_METADATA[channel_name]
            channel["Image Content"] = CHANNEL_CONTENT_METADATA[channel_name]
            channel["Laser Power (mW)"] = CHANNEL_LASER_POWER_METADATA[channel_name]
            acquisition["Channels"][index] = channel

    if manifest_name == "image_zarr":
        image["Type"] = "raw"
    else:
        image["Type"] = "segmentation"

    image["Timelapse Duration (frames)"] = dataset.duration
    image["Time Interval (minutes)"] = dataset.time_interval_in_minutes

    if manifest_name == "nuclear_labelfree_seg_zarr":
        image["Segmentation Structure"] = "Nuclei"
    elif manifest_name == "cdh5_classic_seg_zarr":
        image["Segmentation Structure"] = "VE-cadherin"
    elif manifest_name == "cdh5_seg_validations_zarr":
        image["Segmentation Structure"] = "VE-cadherin,Nuclei"

    image["Format"] = "ome.zarr"

    if manifest_name == "image_zarr":
        image["Shape"] = {
            "T": dataset.duration,
            "C": len(dataset.channel_names),
            "Z": NUM_ZSLICES,
            "Y": IMG_SHAPE_RESOLUTION_0_3i_Y,
            "X": IMG_SHAPE_RESOLUTION_0_3i_X,
        }
    elif manifest_name in ("cdh5_classic_seg_zarr", "nuclear_labelfree_seg_zarr"):
        image["Shape"] = {
            "T": dataset.duration,
            "C": 1,
            "Z": 1,
            "Y": IMG_SHAPE_RESOLUTION_0_3i_Y,
            "X": IMG_SHAPE_RESOLUTION_0_3i_X,
        }
    elif manifest_name == "cdh5_seg_validations_zarr":
        image["Shape"] = {
            "T": dataset.duration // 48,
            "C": 8,
            "Z": 1,
            "Y": IMG_SHAPE_RESOLUTION_0_3i_Y,
            "X": IMG_SHAPE_RESOLUTION_0_3i_X,
        }

    image["Pixel Size (microns)"] = {"X": PIXEL_SIZE_3i_20x, "Y": PIXEL_SIZE_3i_20x}

    if manifest_name == "image_zarr":
        image["Pixel Size (microns)"]["Z"] = Z_STEP_SIZE_ACTUAL_3i_20x

    metadata["Image Acquisition"] = acquisition
    metadata["Image Data"] = image


def add_dataframe_metadata(metadata: dict, manifest: DataframeManifest) -> None:
    """Add dataframe-only metadata."""

    metadata["File Type"] = "Analysis Data"

    analysis = {}
    analysis["Workflow Name"] = manifest.workflow

    metadata["Data Analysis"] = analysis


def add_model_metadata(metadata: dict, manifest_name: str) -> None:
    """Add model-only metadata."""

    metadata["File Type"] = "Model Training Files"

    analysis = {}

    if manifest_name == "nuc_pred_labelfree":
        analysis["Model Type"] = "Cellpose"
        analysis["File Collection"] = DATASET_COLLECTION_NAMES["nuclear_labelfree_model_training"]
    else:
        analysis["Model Type"] = "DiffAE"
        analysis["File Collection"] = DATASET_COLLECTION_NAMES["diffae_model_training"]

    metadata["Data Analysis"] = analysis
