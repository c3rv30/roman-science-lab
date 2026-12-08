"""Photometric source detection and boundary-safe cutout extraction for PyTorch."""

import math

import numpy as np
from astropy.nddata import Cutout2D, NoOverlapError
from astropy.stats import SigmaClip, mad_std
from astropy.table import Table
from photutils.background import Background2D, MedianBackground
from photutils.detection import DAOStarFinder

EXPECTED_IMAGE_NDIM = 2
DEFAULT_FWHM = 3.0
DEFAULT_THRESHOLD_SIGMA = 5.0
DEFAULT_CUTOUT_SIZE = 128
DEFAULT_BKG_BOX_SIZE = 64
MIN_BKG_BOX_SIZE = 8
DEFAULT_BKG_FILTER_SIZE = 3
SIGMA_CLIP_SIGMA = 3.0
CATALOG_COLUMNS: tuple[str, ...] = ("xcentroid", "ycentroid", "flux", "mag")


def _validate_2d_band(band: np.ndarray) -> None:
    """Validate that an image array is non-empty and 2D."""
    if band.ndim != EXPECTED_IMAGE_NDIM or band.size == 0:
        raise ValueError(f"band must be a non-empty 2D array, got shape {band.shape}.")


def _empty_source_catalog() -> Table:
    """Return an empty Astropy Table matching the standard photometric schema."""
    return Table(names=CATALOG_COLUMNS, dtype=("f8", "f8", "f8", "f8"))


def _compute_background_mesh(shape: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
    """Compute safe ``Background2D`` box and median filter sizes adapted to image shape."""
    min_dim = min(shape)
    box_dim = min(DEFAULT_BKG_BOX_SIZE, max(MIN_BKG_BOX_SIZE, min_dim // 4), min_dim)
    num_boxes = max(1, min_dim // box_dim)
    filter_dim = DEFAULT_BKG_FILTER_SIZE if num_boxes >= DEFAULT_BKG_FILTER_SIZE else 1
    return (box_dim, box_dim), (filter_dim, filter_dim)


def _normalize_catalog_columns(sources: Table) -> Table:
    """Standardize Photutils column names across 1.x/2.x and 3.x releases."""
    catalog = Table(sources)
    column_aliases = (
        ("x_centroid", "xcentroid"),
        ("y_centroid", "ycentroid"),
    )
    for source_name, target_name in column_aliases:
        if source_name in catalog.colnames and target_name not in catalog.colnames:
            catalog.rename_column(source_name, target_name)
    return catalog


def detect_astronomical_sources(
    band: np.ndarray,
    fwhm: float = DEFAULT_FWHM,
    threshold_sigma: float = DEFAULT_THRESHOLD_SIGMA,
) -> Table:
    """Estimate 2D sky background and detect astronomical sources into a photometric catalog.

    Args:
        band: 2D astronomical image array of shape ``(height, width)``.
        fwhm: Expected full width at half maximum of point sources in pixels (must be > 0).
        threshold_sigma: Detection threshold in units of background sky RMS (must be > 0).

    Returns:
        Astropy ``Table`` sorted in descending order of ``flux`` containing at least
        ``xcentroid``, ``ycentroid``, ``flux``, and ``mag`` columns. Returns an empty
        table with those columns when no sources exceed the threshold.

    Raises:
        ValueError: If ``band`` is not a non-empty 2D array or ``fwhm``/``threshold_sigma`` <= 0.
    """
    _validate_2d_band(band)
    if fwhm <= 0.0 or threshold_sigma <= 0.0:
        raise ValueError(
            "fwhm and threshold_sigma must be positive, "
            f"got fwhm={fwhm}, threshold_sigma={threshold_sigma}."
        )

    clean_band = np.nan_to_num(
        np.asarray(band, dtype=np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    box_size, filter_size = _compute_background_mesh(clean_band.shape)
    background = Background2D(
        clean_band,
        box_size=box_size,
        filter_size=filter_size,
        sigma_clip=SigmaClip(sigma=SIGMA_CLIP_SIGMA),
        bkg_estimator=MedianBackground(),
    )
    background_subtracted = clean_band - background.background

    noise_rms = float(background.background_rms_median)
    if noise_rms <= 0.0 or not math.isfinite(noise_rms):
        noise_rms = float(mad_std(background_subtracted))
    if noise_rms <= 0.0 or not math.isfinite(noise_rms):
        return _empty_source_catalog()

    finder = DAOStarFinder(fwhm=fwhm, threshold=threshold_sigma * noise_rms)
    sources = finder(background_subtracted)

    if sources is None or len(sources) == 0:
        return _empty_source_catalog()

    catalog = _normalize_catalog_columns(sources)
    catalog.sort("flux", reverse=True)
    return catalog


def extract_cutouts(
    band: np.ndarray,
    coords: list[tuple[float, float]],
    size: int = DEFAULT_CUTOUT_SIZE,
) -> np.ndarray:
    """Extract a boundary-safe batch of square cutouts centered on astronomical coordinates.

    Args:
        band: 2D astronomical image array of shape ``(height, width)``.
        coords: Sequence of ``(x, y)`` centroid coordinates in pixel units.
        size: Side length of each square cutout in pixels (must be > 0).

    Returns:
        ``np.float32`` batch array of shape ``(N, size, size)`` ready for PyTorch
        inference or clustering, zero-padded wherever a cutout extends past image borders.

    Raises:
        ValueError: If ``band`` is not a non-empty 2D array or ``size`` is not positive.
    """
    _validate_2d_band(band)
    if size <= 0:
        raise ValueError(f"size must be a positive integer, got {size}.")

    if len(coords) == 0:
        return np.empty((0, size, size), dtype=np.float32)

    clean_band = np.nan_to_num(
        np.asarray(band, dtype=np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    batch = np.zeros((len(coords), size, size), dtype=np.float32)

    for index, (x_center, y_center) in enumerate(coords):
        try:
            cutout = Cutout2D(
                clean_band,
                position=(x_center, y_center),
                size=(size, size),
                mode="partial",
                fill_value=0.0,
            )
            batch[index] = cutout.data.astype(np.float32, copy=False)
        except NoOverlapError:
            continue

    return batch
