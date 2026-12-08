"""MAST archive client for querying and downloading Nancy Grace Roman FITS data."""

from pathlib import Path
from typing import Any

from astropy.table import Table
from astroquery.mast import Observations

ROMAN_COLLECTION = "ROMAN"
IMAGE_DATAPRODUCT_TYPE = "image"
CALIBRATED_LEVELS: tuple[int, ...] = (2, 3)
SCIENCE_PRODUCT_TYPE = "SCIENCE"
FITS_EXTENSION = "fits"
AWS_CLOUD_PROVIDER = "AWS"
AWS_CLOUD_PROFILE = "default"
DEFAULT_MAX_OBSERVATIONS = 25
DEFAULT_MAX_DOWNLOAD_FILES = 3


def _validate_positive_int(value: int, parameter_name: str) -> None:
    """Raise ``ValueError`` when an integer limit is not strictly positive."""
    if value <= 0:
        raise ValueError(f"{parameter_name} must be a positive integer, got {value}.")


def _extract_downloaded_paths(manifest: Table | None) -> list[Path]:
    """Extract valid local file paths from an astroquery download manifest table."""
    if manifest is None or len(manifest) == 0 or "Local Path" not in manifest.colnames:
        return []

    has_status = "Status" in manifest.colnames
    downloaded_paths: list[Path] = []

    for row in manifest:
        if has_status and str(row["Status"]).upper() == "ERROR":
            continue
        raw_path = row["Local Path"]
        if raw_path is None or str(raw_path).strip() == "":
            continue
        downloaded_paths.append(Path(str(raw_path)))

    return downloaded_paths


def search_roman_observations(
    target_name: str | None = None,
    max_rows: int = DEFAULT_MAX_OBSERVATIONS,
) -> Table:
    """Query calibrated Nancy Grace Roman image observations from MAST.

    Args:
        target_name: Optional astronomical object name used to filter by ``objectname``.
        max_rows: Maximum number of observation rows to return (must be > 0).

    Returns:
        Astropy ``Table`` containing up to ``max_rows`` calibrated Roman image observations.

    Raises:
        ValueError: If ``max_rows`` is not strictly positive.
    """
    _validate_positive_int(max_rows, "max_rows")

    criteria: dict[str, Any] = {
        "obs_collection": ROMAN_COLLECTION,
        "dataproduct_type": IMAGE_DATAPRODUCT_TYPE,
        "calib_level": list(CALIBRATED_LEVELS),
    }
    if target_name is not None and target_name.strip():
        criteria["objectname"] = target_name.strip()

    observations = Observations.query_criteria(**criteria)
    return observations[:max_rows]


def download_science_fits(
    obs_table: Table,
    output_dir: Path,
    max_files: int = DEFAULT_MAX_DOWNLOAD_FILES,
) -> list[Path]:
    """Filter and download calibrated science FITS products for the given observations.

    Args:
        obs_table: Astropy ``Table`` of MAST observations returned by
            :func:`search_roman_observations`.
        output_dir: Local destination directory for downloaded FITS files.
        max_files: Maximum number of calibrated FITS files to download (must be > 0).

    Returns:
        List of local ``Path`` objects for successfully downloaded FITS files.

    Raises:
        ValueError: If ``max_files`` is not strictly positive.
    """
    _validate_positive_int(max_files, "max_files")

    if len(obs_table) == 0:
        return []

    products = Observations.get_product_list(obs_table)
    if products is None or len(products) == 0:
        return []

    filtered_products = Observations.filter_products(
        products,
        productType=SCIENCE_PRODUCT_TYPE,
        extension=FITS_EXTENSION,
        mrp_only=False,
    )
    if filtered_products is None or len(filtered_products) == 0:
        return []

    selected_products = filtered_products[:max_files]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = Observations.download_products(
        selected_products,
        download_dir=str(output_dir),
        flat=True,
    )
    return _extract_downloaded_paths(manifest)


def enable_s3_streaming() -> None:
    """Enable direct AWS S3 cloud dataset streaming in ``astroquery.mast``."""
    Observations.enable_cloud_dataset(
        provider=AWS_CLOUD_PROVIDER,
        profile=AWS_CLOUD_PROFILE,
    )
