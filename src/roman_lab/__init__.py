"""Public API for the roman-science-lab astrophysics processing pipeline."""

from roman_lab.anomaly_detector import (
    CutoutAutoencoder,
    preprocess_cutouts,
    score_cutout_anomalies,
    train_cutout_autoencoder,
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
from roman_lab.source_detector import (
    detect_astronomical_sources,
    extract_cutouts,
)

__all__ = [
    "CutoutAutoencoder",
    "compose_false_color_rgb",
    "detect_astronomical_sources",
    "download_science_fits",
    "enable_s3_streaming",
    "extract_cutouts",
    "get_device",
    "load_fits_band",
    "normalize_band_gpu",
    "preprocess_cutouts",
    "score_cutout_anomalies",
    "search_roman_observations",
    "train_cutout_autoencoder",
]
