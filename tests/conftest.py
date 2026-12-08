"""Shared pytest fixtures for synthetic FITS files and astronomical star fields."""

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

SYNTHETIC_IMAGE_SHAPE: tuple[int, int] = (128, 128)
DEFAULT_SKY_LEVEL: float = 100.0
DEFAULT_SKY_NOISE: float = 2.0
DEFAULT_STAR_SIGMA: float = 1.5
DEFAULT_RNG_SEED: int = 42

# (x_center, y_center, peak_amplitude) in pixel coordinates
SYNTHETIC_STARS: tuple[tuple[float, float, float], ...] = (
    (32.0, 40.0, 800.0),
    (64.0, 64.0, 1500.0),
    (96.0, 88.0, 500.0),
)


def make_gaussian_star_field(
    shape: tuple[int, int] = SYNTHETIC_IMAGE_SHAPE,
    stars: tuple[tuple[float, float, float], ...] = SYNTHETIC_STARS,
    sky_level: float = DEFAULT_SKY_LEVEL,
    sky_noise: float = DEFAULT_SKY_NOISE,
    star_sigma: float = DEFAULT_STAR_SIGMA,
    seed: int = DEFAULT_RNG_SEED,
) -> np.ndarray:
    """Generate a deterministic 2D float32 astronomical image with Gaussian stars.

    Args:
        shape: Image dimensions as ``(height, width)`` in pixels.
        stars: Sequence of ``(x, y, amplitude)`` tuples for injected point sources.
        sky_level: Constant background sky pedestal in flux units.
        sky_noise: Standard deviation of additive Gaussian sky noise.
        star_sigma: Standard deviation of each 2D Gaussian star profile in pixels.
        seed: Random seed for reproducible sky noise.

    Returns:
        2D ``np.float32`` image array of shape ``shape``.
    """
    rng = np.random.default_rng(seed)
    height, width = shape
    image = rng.normal(loc=sky_level, scale=sky_noise, size=(height, width)).astype(np.float64)

    y_grid, x_grid = np.mgrid[0:height, 0:width]
    inv_two_sigma_sq = 1.0 / (2.0 * star_sigma * star_sigma)

    for x_center, y_center, amplitude in stars:
        squared_dist = (x_grid - x_center) ** 2 + (y_grid - y_center) ** 2
        image += amplitude * np.exp(-squared_dist * inv_two_sigma_sq)

    return image.astype(np.float32)


@pytest.fixture
def star_field_factory():
    """Return the synthetic Gaussian star-field generator function."""
    return make_gaussian_star_field


@pytest.fixture
def synthetic_star_field() -> tuple[np.ndarray, list[tuple[float, float, float]]]:
    """Return a synthetic 2D star field and its injected ``(x, y, amplitude)`` ground truth."""
    image = make_gaussian_star_field()
    return image, list(SYNTHETIC_STARS)


@pytest.fixture
def blank_sky_image() -> np.ndarray:
    """Return a 2D Gaussian sky-noise frame containing no astronomical sources."""
    return make_gaussian_star_field(stars=())


@pytest.fixture
def standard_roman_fits(
    tmp_path: Path,
    synthetic_star_field: tuple[np.ndarray, list[tuple[float, float, float]]],
) -> Path:
    """Create a multi-extension FITS file with an empty PrimaryHDU and 2D SCI HDU at index 1."""
    image, _ = synthetic_star_field
    fits_path = tmp_path / "roman_wfi_sci.fits"

    primary_hdu = fits.PrimaryHDU()
    primary_hdu.header["TELESCOP"] = "ROMAN"
    primary_hdu.header["INSTRUME"] = "WFI"

    sci_hdu = fits.ImageHDU(data=image, name="SCI")
    sci_hdu.header["FILTER"] = "F158"
    sci_hdu.header["BUNIT"] = "MJy/sr"

    fits.HDUList([primary_hdu, sci_hdu]).writeto(fits_path)
    return fits_path


@pytest.fixture
def primary_only_fits(
    tmp_path: Path,
    synthetic_star_field: tuple[np.ndarray, list[tuple[float, float, float]]],
) -> Path:
    """Create a single-extension FITS file with 2D image data stored in PrimaryHDU (index 0)."""
    image, _ = synthetic_star_field
    fits_path = tmp_path / "primary_only.fits"
    fits.PrimaryHDU(data=image).writeto(fits_path)
    return fits_path


@pytest.fixture
def corrupted_fits(
    tmp_path: Path,
    synthetic_star_field: tuple[np.ndarray, list[tuple[float, float, float]]],
) -> Path:
    """Create a multi-extension FITS file containing NaN, +Inf, and -Inf pixel values."""
    image, _ = synthetic_star_field
    dirty_image = image.copy()
    dirty_image[0, 0] = np.nan
    dirty_image[0, 1] = np.inf
    dirty_image[1, 0] = -np.inf

    fits_path = tmp_path / "roman_corrupted.fits"
    hdul = fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(data=dirty_image, name="SCI")])
    hdul.writeto(fits_path)
    return fits_path
