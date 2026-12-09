"""Offline unit tests for roman_lab.multiband_detector."""

from __future__ import annotations

import numpy as np
import pytest
import torch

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


def _make_gaussian_star_cube(
    num_samples: int = 24,
    channels: int = 3,
    size: int = 32,
    seed: int = 123,
) -> np.ndarray:
    """Create a synthetic batch of normal 3-band Gaussian point sources."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    center = size / 2.0
    cube = rng.normal(loc=0.0, scale=0.2, size=(num_samples, channels, size, size)).astype(
        np.float32
    )
    for i in range(num_samples):
        dx = float(rng.uniform(-1.5, 1.5))
        dy = float(rng.uniform(-1.5, 1.5))
        sigma = float(rng.uniform(2.0, 2.8))
        r2 = (xx - (center + dx)) ** 2 + (yy - (center + dy)) ** 2
        profile = np.exp(-r2 / (2.0 * sigma**2))
        for c in range(channels):
            cube[i, c] += 40.0 * profile
    return cube


def test_align_multiband_arrays_crops_one_pixel_drift() -> None:
    """1-pixel drizzle drift across bands is cropped cleanly to shared minimum shape."""
    band_a = np.ones((1978, 1206), dtype=np.float32)
    band_b = np.zeros((1977, 1205), dtype=np.float32)
    aligned = align_multiband_arrays([band_a, band_b])
    assert aligned[0].shape == (1977, 1205)
    assert aligned[1].shape == (1977, 1205)


def test_align_multiband_arrays_rejects_empty_or_non_2d() -> None:
    """Empty list or non-2D input raises ValueError."""
    with pytest.raises(ValueError, match="non-empty"):
        align_multiband_arrays([])
    with pytest.raises(ValueError, match="non-empty 2D"):
        align_multiband_arrays([np.ones((4, 4, 4), dtype=np.float32)])


def test_measure_multiband_photometry_with_err_returns_positive_flux_and_snr() -> None:
    """Aperture photometry recovers positive flux and high S/N on synthetic Gaussian stars."""
    yy, xx = np.mgrid[:64, :64].astype(np.float32)
    star_r = 100.0 * np.exp(-((xx - 32.0) ** 2 + (yy - 32.0) ** 2) / (2.0 * 2.5**2)) + 10.0
    star_b = 40.0 * np.exp(-((xx - 32.0) ** 2 + (yy - 32.0) ** 2) / (2.0 * 2.5**2)) + 5.0
    err = np.full((64, 64), 0.5, dtype=np.float32)

    phot = measure_multiband_photometry(
        bands={"F1500W": star_r, "F770W": star_b},
        coords=[(32.0, 32.0)],
        errors={"F1500W": err, "F770W": err},
    )
    assert phot["F1500W"].shape == (1,)
    assert phot["F1500W"][0] > phot["F770W"][0] > 0.0
    assert phot["snr_F1500W"][0] > 100.0
    assert phot["snr_F770W"][0] > 40.0


def test_measure_multiband_photometry_validates_arguments() -> None:
    """Invalid bands, coords, or radii raise ValueError."""
    img = np.ones((32, 32), dtype=np.float32)
    with pytest.raises(ValueError, match="bands"):
        measure_multiband_photometry({}, [(16.0, 16.0)])
    with pytest.raises(ValueError, match="coords"):
        measure_multiband_photometry({"R": img}, [])
    with pytest.raises(ValueError, match="aperture_radius"):
        measure_multiband_photometry({"R": img}, [(16.0, 16.0)], aperture_radius=0.0)
    with pytest.raises(ValueError, match="annulus_radii"):
        measure_multiband_photometry({"R": img}, [(16.0, 16.0)], annulus_radii=(10.0, 8.0))


def test_preprocess_multiband_cutouts_preserves_interband_color_and_bounds() -> None:
    """Shared per-cutout scaling preserves red > blue peaks while bounding in [0, 1]."""
    yy, xx = np.mgrid[:32, :32].astype(np.float32)
    profile = np.exp(-((xx - 16.0) ** 2 + (yy - 16.0) ** 2) / (2.0 * 2.5**2))
    cube = np.zeros((2, 3, 32, 32), dtype=np.float32)
    cube[0, 0] = 100.0 * profile  # Red channel bright
    cube[0, 2] = 20.0 * profile  # Blue channel dimmer
    cube[1, 0, 0, 0] = np.nan

    norm = preprocess_multiband_cutouts(cube, band_sigmas=np.array([1.0, 1.0, 1.0]))
    assert norm.dtype == np.float32
    assert norm.shape == (2, 3, 32, 32)
    assert np.isfinite(norm).all()
    assert norm.min() >= 0.0 and norm.max() <= 1.0
    assert norm[0, 0].max() > norm[0, 2].max()


def test_preprocess_multiband_cutouts_rejects_invalid_inputs() -> None:
    """Non-4D arrays or bad band_sigmas raise ValueError."""
    with pytest.raises(ValueError, match="4D"):
        preprocess_multiband_cutouts(np.zeros((4, 32, 32), dtype=np.float32))
    with pytest.raises(ValueError, match="band_sigmas"):
        preprocess_multiband_cutouts(
            np.zeros((2, 3, 32, 32), dtype=np.float32),
            band_sigmas=np.array([1.0, 1.0]),
        )


@pytest.mark.parametrize("size", [32, 64])
def test_multiband_autoencoder_preserves_shapes_and_bounds(size: int) -> None:
    """MultiBandCutoutAutoencoder preserves (B, C, S, S) dimensions and [0, 1] outputs."""
    model = MultiBandCutoutAutoencoder(in_channels=3, input_size=size, latent_dim=12)
    model.eval()
    x = torch.rand(2, 3, size, size)
    with torch.no_grad():
        recon, latent = model(x)
    assert recon.shape == (2, 3, size, size)
    assert latent.shape == (2, 12)
    assert recon.min().item() >= 0.0 and recon.max().item() <= 1.0


def test_multiband_autoencoder_validates_architecture_args() -> None:
    """Invalid channels, input_size, or latent_dim raise ValueError."""
    with pytest.raises(ValueError, match="in_channels"):
        MultiBandCutoutAutoencoder(in_channels=0, input_size=64)
    with pytest.raises(ValueError, match="input_size"):
        MultiBandCutoutAutoencoder(in_channels=3, input_size=40)
    with pytest.raises(ValueError, match="latent_dim"):
        MultiBandCutoutAutoencoder(in_channels=3, input_size=64, latent_dim=0)


def test_train_and_score_multiband_autoencoder_ranks_chromatic_outlier_first() -> None:
    """Reproducible training reduces loss and ranks an extended chromatic ring outlier #1."""
    raw_normal = _make_gaussian_star_cube(num_samples=20, channels=3, size=32, seed=7)
    norm_train = preprocess_multiband_cutouts(raw_normal, band_sigmas=np.array([0.2, 0.2, 0.2]))

    cpu = torch.device("cpu")
    model_a, losses_a = train_multiband_autoencoder(
        norm_train, latent_dim=8, epochs=12, batch_size=8, seed=42, device=cpu
    )
    _, losses_b = train_multiband_autoencoder(
        norm_train, latent_dim=8, epochs=12, batch_size=8, seed=42, device=cpu
    )
    assert losses_a == losses_b
    assert losses_a[-1] < losses_a[0]
    assert not model_a.training

    # Inject a bright green-only ring outlier (novel morphology + novel color)
    yy, xx = np.mgrid[:32, :32].astype(np.float32)
    ring = np.exp(-((np.hypot(xx - 16.0, yy - 16.0) - 9.0) ** 2) / 3.0)
    outlier = np.zeros((1, 3, 32, 32), dtype=np.float32)
    outlier[0, 1] = 80.0 * ring
    eval_cube = np.concatenate([raw_normal[:10], outlier], axis=0)
    norm_eval = preprocess_multiband_cutouts(eval_cube, band_sigmas=np.array([0.2, 0.2, 0.2]))

    scores = score_multiband_anomalies(model_a, norm_eval, device=cpu)
    assert int(scores["ranked_indices"][0]) == 10
    assert scores["reconstructions"].shape == (11, 3, 32, 32)
    assert scores["embeddings"].shape == (11, 8)
    assert np.isfinite(scores["anomaly_score"]).all()


def test_select_spatially_distinct_indices_applies_nms() -> None:
    """Spatial NMS keeps the highest-ranked source in each overlapping neighborhood."""
    coords = [(10.0, 10.0), (15.0, 12.0), (100.0, 100.0), (102.0, 101.0), (250.0, 250.0)]
    ranked = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    selected = select_spatially_distinct_indices(ranked, coords, max_count=3, min_separation_px=50)
    assert list(selected) == [0, 2, 4]


def test_project_latent_pca_2d_returns_valid_projection_and_variance() -> None:
    """Exact SVD projection returns (N, 2) coordinates and valid explained variance ratios."""
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(15, 8)).astype(np.float32)
    coords_2d, (v1, v2) = project_latent_pca_2d(emb)
    assert coords_2d.shape == (15, 2)
    assert 0.0 <= v2 <= v1 <= 1.0
    assert v1 + v2 <= 1.0 + 1e-6

    with pytest.raises(ValueError, match="2D array"):
        project_latent_pca_2d(np.ones((1, 8), dtype=np.float32))
