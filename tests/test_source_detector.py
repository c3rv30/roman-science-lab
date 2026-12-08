"""Unit tests for roman_lab.source_detector covering detection and boundary cutouts."""

from collections.abc import Callable

import numpy as np
import pytest

from roman_lab.source_detector import (
    CATALOG_COLUMNS,
    detect_astronomical_sources,
    extract_cutouts,
)


def test_detect_astronomical_sources_recovers_synthetic_stars_sorted_by_flux(
    synthetic_star_field: tuple[np.ndarray, list[tuple[float, float, float]]],
) -> None:
    image, truth_stars = synthetic_star_field

    catalog = detect_astronomical_sources(image, fwhm=3.0, threshold_sigma=5.0)

    for col in CATALOG_COLUMNS:
        assert col in catalog.colnames
    assert len(catalog) == len(truth_stars)

    # Flux must be sorted descending (brightest injected star is at x=64, y=64)
    fluxes = np.asarray(catalog["flux"], dtype=np.float64)
    assert np.all(fluxes[:-1] >= fluxes[1:])
    assert catalog[0]["xcentroid"] == pytest.approx(64.0, abs=0.5)
    assert catalog[0]["ycentroid"] == pytest.approx(64.0, abs=0.5)

    # Verify all injected centroids are recovered within 0.5 px
    expected_sorted = sorted(truth_stars, key=lambda star: star[2], reverse=True)
    for row, (true_x, true_y, _) in zip(catalog, expected_sorted, strict=True):
        assert row["xcentroid"] == pytest.approx(true_x, abs=0.5)
        assert row["ycentroid"] == pytest.approx(true_y, abs=0.5)


def test_detect_astronomical_sources_blank_sky_returns_empty_structured_table(
    blank_sky_image: np.ndarray,
) -> None:
    catalog = detect_astronomical_sources(blank_sky_image, fwhm=3.0, threshold_sigma=6.0)

    assert len(catalog) == 0
    for col in CATALOG_COLUMNS:
        assert col in catalog.colnames


def test_detect_astronomical_sources_adapts_background2d_for_small_frames(
    star_field_factory: Callable[..., np.ndarray],
) -> None:
    small_image = star_field_factory(
        shape=(64, 64),
        stars=((32.0, 32.0, 1200.0),),
    )

    catalog = detect_astronomical_sources(small_image, fwhm=3.0, threshold_sigma=5.0)

    assert len(catalog) == 1
    assert catalog[0]["xcentroid"] == pytest.approx(32.0, abs=0.5)
    assert catalog[0]["ycentroid"] == pytest.approx(32.0, abs=0.5)


def test_detect_astronomical_sources_constant_image_returns_empty_table() -> None:
    flat_image = np.full((64, 64), 10.0, dtype=np.float32)

    catalog = detect_astronomical_sources(flat_image)

    assert len(catalog) == 0
    assert tuple(catalog.colnames) == CATALOG_COLUMNS


@pytest.mark.parametrize(
    ("bad_band", "fwhm", "threshold_sigma"),
    [
        (np.ones((32,), dtype=np.float32), 3.0, 5.0),
        (np.empty((0, 0), dtype=np.float32), 3.0, 5.0),
        (np.ones((64, 64), dtype=np.float32), 0.0, 5.0),
        (np.ones((64, 64), dtype=np.float32), 3.0, -2.0),
    ],
)
def test_detect_astronomical_sources_invalid_inputs_raise_value_error(
    bad_band: np.ndarray,
    fwhm: float,
    threshold_sigma: float,
) -> None:
    with pytest.raises(ValueError):
        detect_astronomical_sources(bad_band, fwhm=fwhm, threshold_sigma=threshold_sigma)


def test_extract_cutouts_centers_interior_sources_into_float32_batch(
    synthetic_star_field: tuple[np.ndarray, list[tuple[float, float, float]]],
) -> None:
    image, truth_stars = synthetic_star_field
    coords = [(x, y) for x, y, _ in truth_stars]

    batch = extract_cutouts(image, coords=coords, size=32)

    assert batch.shape == (3, 32, 32)
    assert batch.dtype == np.float32
    # Each centered star peak should appear at the middle of its 32x32 cutout
    for cutout in batch:
        peak_y, peak_x = np.unravel_index(int(np.argmax(cutout)), cutout.shape)
        assert abs(peak_x - 16) <= 1
        assert abs(peak_y - 16) <= 1


def test_extract_cutouts_zero_pads_border_and_corner_coordinates() -> None:
    image = np.full((64, 64), 5.0, dtype=np.float32)
    coords = [(1.0, 1.0), (63.0, 63.0)]

    batch = extract_cutouts(image, coords=coords, size=32)

    assert batch.shape == (2, 32, 32)
    assert batch.dtype == np.float32
    # Top-left corner cutout must be zero-padded on its upper-left out-of-bounds region
    assert batch[0, 0, 0] == 0.0
    assert batch[0, 16, 16] == 5.0
    # Bottom-right corner cutout must be zero-padded on its lower-right out-of-bounds region
    assert batch[1, 31, 31] == 0.0
    assert batch[1, 16, 16] == 5.0


def test_extract_cutouts_empty_coords_returns_empty_3d_batch() -> None:
    image = np.ones((64, 64), dtype=np.float32)

    batch = extract_cutouts(image, coords=[], size=64)

    assert batch.shape == (0, 64, 64)
    assert batch.dtype == np.float32


@pytest.mark.parametrize(
    ("bad_band", "size"),
    [
        (np.ones((64,), dtype=np.float32), 32),
        (np.ones((64, 64), dtype=np.float32), 0),
        (np.ones((64, 64), dtype=np.float32), -16),
    ],
)
def test_extract_cutouts_invalid_inputs_raise_value_error(
    bad_band: np.ndarray,
    size: int,
) -> None:
    with pytest.raises(ValueError):
        extract_cutouts(bad_band, coords=[(10.0, 10.0)], size=size)
