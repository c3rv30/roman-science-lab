"""Public API for the roman-science-lab astrophysics processing pipeline."""

from roman_lab.anomaly_detector import (
    CutoutAutoencoder,
    preprocess_cutouts,
    score_cutout_anomalies,
    train_cutout_autoencoder,
)
from roman_lab.catalog_matcher import (
    AnomalyCandidate,
    CatalogMatch,
    crossmatch_candidates,
    export_candidates_report,
    pixels_to_sky_coords,
    query_ned_cone,
    query_simbad_cone,
)
from roman_lab.image_pipeline import (
    compose_false_color_rgb,
    get_device,
    load_fits_band,
    normalize_band_gpu,
)
from roman_lab.mast_client import (
    download_science_fits,
    enable_s3_streaming,
    search_roman_observations,
)
from roman_lab.multiband_detector import (
    MultiBandCutoutAutoencoder,
    align_multiband_arrays,
    measure_multiband_photometry,
    preprocess_multiband_cutouts,
    project_latent_pca_2d,
    score_multiband_anomalies,
    select_spatially_distinct_indices,
    train_multiband_autoencoder,
)
from roman_lab.source_detector import (
    detect_astronomical_sources,
    extract_cutouts,
)

__all__ = [
    "AnomalyCandidate",
    "CatalogMatch",
    "CutoutAutoencoder",
    "MultiBandCutoutAutoencoder",
    "align_multiband_arrays",
    "compose_false_color_rgb",
    "crossmatch_candidates",
    "detect_astronomical_sources",
    "download_science_fits",
    "enable_s3_streaming",
    "export_candidates_report",
    "extract_cutouts",
    "get_device",
    "load_fits_band",
    "measure_multiband_photometry",
    "normalize_band_gpu",
    "pixels_to_sky_coords",
    "preprocess_cutouts",
    "preprocess_multiband_cutouts",
    "project_latent_pca_2d",
    "query_ned_cone",
    "query_simbad_cone",
    "score_cutout_anomalies",
    "score_multiband_anomalies",
    "search_roman_observations",
    "select_spatially_distinct_indices",
    "train_cutout_autoencoder",
    "train_multiband_autoencoder",
]
