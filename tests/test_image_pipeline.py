"""Unit tests for roman_lab.image_pipeline covering FITS I/O, GPU stretch, and Lupton RGB."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from astropy.io import fits

from roman_lab.image_pipeline import (
    MAX_QUANTILE_SAMPLE_PIXELS,
    _stratified_sample,
    compose_false_color_rgb,
    get_device,
    load_fits_band,
    normalize_band_gpu,
)


def test_get_device_prefers_cuda_over_mps_and_cpu() -> None:
    with (
        patch("roman_lab.image_pipeline.torch.cuda.is_available", return_value=True),
        patch("roman_lab.image_pipeline.torch.backends.mps.is_available", return_value=True),
    ):
        assert get_device() == torch.device("cuda")


def test_get_device_selects_mps_when_cuda_unavailable() -> None:
    with (
        patch("roman_lab.image_pipeline.torch.cuda.is_available", return_value=False),
        patch("roman_lab.image_pipeline.torch.backends.mps.is_available", return_value=True),
    ):
        assert get_device() == torch.device("mps")


def test_get_device_falls_back_to_cpu_without_accelerators() -> None:
    with (
        patch("roman_lab.image_pipeline.torch.cuda.is_available", return_value=False),
        patch("roman_lab.image_pipeline.torch.backends.mps.is_available", return_value=False),
    ):
        assert get_device() == torch.device("cpu")


def test_load_fits_band_reads_standard_sci_extension_as_float32(standard_roman_fits: Path) -> None:
    band, header = load_fits_band(standard_roman_fits, ext=1)

    assert band.shape == (128, 128)
    assert band.dtype == np.float32
    assert np.isfinite(band).all()
    assert header["FILTER"] == "F158"


def test_load_fits_band_falls_back_to_primary_2d_hdu(primary_only_fits: Path) -> None:
    band, header = load_fits_band(primary_only_fits, ext=1)

    assert band.shape == (128, 128)
    assert band.dtype == np.float32
    assert np.isfinite(band).all()
    assert header["NAXIS"] == 2


def test_load_fits_band_sanitizes_nan_and_infinite_pixels(corrupted_fits: Path) -> None:
    band, _ = load_fits_band(corrupted_fits, ext=1)

    assert band.dtype == np.float32
    assert np.isfinite(band).all()
    assert band[0, 0] == 0.0
    assert band[0, 1] == 0.0
    assert band[1, 0] == 0.0


def test_load_fits_band_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_fits_band(tmp_path / "does_not_exist.fits")


def test_load_fits_band_without_2d_extension_raises_value_error(tmp_path: Path) -> None:
    empty_fits = tmp_path / "no_2d_image.fits"
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(data=np.arange(10, dtype=np.float32))]).writeto(
        empty_fits
    )

    with pytest.raises(ValueError, match="No valid 2D image extension"):
        load_fits_band(empty_fits)


def test_normalize_band_gpu_outputs_unit_bounded_float32(
    synthetic_star_field: tuple[np.ndarray, list[tuple[float, float, float]]],
) -> None:
    image, _ = synthetic_star_field

    normalized = normalize_band_gpu(image)

    assert normalized.shape == image.shape
    assert normalized.dtype == np.float32
    assert np.isfinite(normalized).all()
    assert float(normalized.min()) >= 0.0
    assert float(normalized.max()) <= 1.0
    # Brightest synthetic star center (x=64, y=64) should map close to 1.0
    assert normalized[64, 64] > 0.9


def test_normalize_band_gpu_large_array_uses_stratified_sampling_under_cap() -> None:
    large_flat = torch.linspace(0.0, 1.0, steps=2_250_000, dtype=torch.float32)
    sample = _stratified_sample(large_flat)
    assert sample.numel() <= MAX_QUANTILE_SAMPLE_PIXELS

    large_image = np.linspace(10.0, 5000.0, num=1500 * 1500, dtype=np.float32).reshape(1500, 1500)
    normalized = normalize_band_gpu(large_image, device=torch.device("cpu"))

    assert normalized.shape == (1500, 1500)
    assert normalized.dtype == np.float32
    assert np.isfinite(normalized).all()
    assert float(normalized.min()) >= 0.0
    assert float(normalized.max()) <= 1.0


def test_normalize_band_gpu_constant_and_nan_inputs_return_zeros_safely() -> None:
    constant_band = np.full((64, 64), 42.0, dtype=np.float32)
    constant_band[5, 5] = np.nan
    constant_band[6, 6] = np.inf

    normalized = normalize_band_gpu(constant_band, device=torch.device("cpu"))

    assert normalized.shape == (64, 64)
    assert normalized.dtype == np.float32
    assert np.isfinite(normalized).all()
    assert float(normalized.min()) >= 0.0
    assert float(normalized.max()) <= 1.0

    pure_constant = np.full((32, 32), 7.0, dtype=np.float32)
    assert np.array_equal(
        normalize_band_gpu(pure_constant, device=torch.device("cpu")),
        np.zeros((32, 32), dtype=np.float32),
    )


@pytest.mark.parametrize(
    ("bad_band", "low_pct", "high_pct"),
    [
        (np.ones((10,), dtype=np.float32), 0.5, 99.7),
        (np.empty((0, 0), dtype=np.float32), 0.5, 99.7),
        (np.ones((16, 16), dtype=np.float32), 50.0, 50.0),
        (np.ones((16, 16), dtype=np.float32), -1.0, 99.0),
        (np.ones((16, 16), dtype=np.float32), 0.5, 101.0),
    ],
)
def test_normalize_band_gpu_invalid_inputs_raise_value_error(
    bad_band: np.ndarray,
    low_pct: float,
    high_pct: float,
) -> None:
    with pytest.raises(ValueError):
        normalize_band_gpu(bad_band, low_pct=low_pct, high_pct=high_pct, device=torch.device("cpu"))


def test_compose_false_color_rgb_returns_uint8_rgb_cube(
    synthetic_star_field: tuple[np.ndarray, list[tuple[float, float, float]]],
) -> None:
    base_band, _ = synthetic_star_field
    rgb = compose_false_color_rgb(
        red_band=base_band * 1.2,
        green_band=base_band,
        blue_band=base_band * 0.8,
        stretch=0.4,
        q=8.0,
    )

    assert rgb.shape == (128, 128, 3)
    assert rgb.dtype == np.uint8
    assert int(rgb.max()) > 0


def test_compose_false_color_rgb_mismatched_shapes_raise_value_error() -> None:
    band_a = np.ones((64, 64), dtype=np.float32)
    band_b = np.ones((32, 64), dtype=np.float32)

    with pytest.raises(ValueError, match="identical 2D shapes"):
        compose_false_color_rgb(band_a, band_b, band_a, device=torch.device("cpu"))
