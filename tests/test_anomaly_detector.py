"""Unit tests for roman_lab.anomaly_detector."""

import numpy as np
import pytest
import torch

from roman_lab.anomaly_detector import (
    CutoutAutoencoder,
    preprocess_cutouts,
    score_cutout_anomalies,
    train_cutout_autoencoder,
)


def _make_gaussian_star_cutout(
    size: int = 32,
    amplitude: float = 500.0,
    sigma: float = 2.0,
    dx: float = 0.0,
    dy: float = 0.0,
    noise_std: float = 1.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Create a synthetic point-like 2D Gaussian star cutout with mild sky noise."""
    generator = rng if rng is not None else np.random.default_rng(0)
    y_grid, x_grid = np.mgrid[0:size, 0:size]
    center = (size - 1) / 2.0
    star = amplitude * np.exp(
        -((x_grid - (center + dx)) ** 2 + (y_grid - (center + dy)) ** 2) / (2.0 * sigma**2)
    )
    noise = generator.normal(loc=10.0, scale=noise_std, size=(size, size))
    return (star + noise).astype(np.float32)


def _make_ring_galaxy_cutout(size: int = 32, radius: float = 9.0) -> np.ndarray:
    """Create a synthetic ring-galaxy morphological outlier cutout."""
    y_grid, x_grid = np.mgrid[0:size, 0:size]
    center = (size - 1) / 2.0
    radial = np.hypot(x_grid - center, y_grid - center)
    ring = 450.0 * np.exp(-((radial - radius) ** 2) / (2.0 * 1.4**2))
    return (ring + 10.0).astype(np.float32)


def _make_bar_galaxy_cutout(size: int = 32) -> np.ndarray:
    """Create a synthetic edge-on bar-galaxy morphological outlier cutout."""
    y_grid, x_grid = np.mgrid[0:size, 0:size]
    center = (size - 1) / 2.0
    bar = (
        450.0
        * np.exp(-((y_grid - center) ** 2) / (2.0 * 1.3**2))
        * np.exp(-((x_grid - center) ** 2) / (2.0 * 10.0**2))
    )
    return (bar + 10.0).astype(np.float32)


def test_preprocess_cutouts_scales_each_cutout_independently_into_unit_range() -> None:
    rng = np.random.default_rng(1)
    bright_star = _make_gaussian_star_cutout(amplitude=10_000.0, rng=rng)
    faint_star = _make_gaussian_star_cutout(amplitude=50.0, rng=rng)
    batch = np.stack([bright_star, faint_star], axis=0)

    processed = preprocess_cutouts(batch)

    assert processed.shape == (2, 32, 32)
    assert processed.dtype == np.float32
    assert np.isfinite(processed).all()
    assert float(processed.min()) >= 0.0
    assert float(processed.max()) <= 1.0
    assert float(processed[0].max()) == pytest.approx(1.0, abs=1e-5)
    assert float(processed[1].max()) == pytest.approx(1.0, abs=1e-5)


def test_preprocess_cutouts_handles_constant_zero_and_non_finite_cutouts() -> None:
    constant = np.full((32, 32), 7.5, dtype=np.float32)
    zeros = np.zeros((32, 32), dtype=np.float32)
    corrupted = _make_gaussian_star_cutout(size=32)
    corrupted[0, 0] = np.nan
    corrupted[0, 1] = np.inf
    corrupted[0, 2] = -np.inf

    processed = preprocess_cutouts(np.stack([constant, zeros, corrupted], axis=0))

    assert np.isfinite(processed).all()
    assert np.allclose(processed[0], 0.0)
    assert np.allclose(processed[1], 0.0)
    assert float(processed[2].min()) >= 0.0
    assert float(processed[2].max()) <= 1.0


@pytest.mark.parametrize(
    "bad_batch",
    [
        np.zeros((32, 32), dtype=np.float32),
        np.zeros((0, 32, 32), dtype=np.float32),
        np.zeros((2, 1, 32, 32), dtype=np.float32),
    ],
)
def test_preprocess_cutouts_invalid_shapes_raise_value_error(bad_batch: np.ndarray) -> None:
    with pytest.raises(ValueError):
        preprocess_cutouts(bad_batch)


@pytest.mark.parametrize("size", [32, 64, 128])
def test_cutout_autoencoder_preserves_spatial_dimensions(size: int) -> None:
    model = CutoutAutoencoder(input_size=size, latent_dim=16)
    batch = torch.rand((2, 1, size, size), dtype=torch.float32)

    with torch.no_grad():
        reconstruction, latent = model(batch)

    assert reconstruction.shape == (2, 1, size, size)
    assert latent.shape == (2, 16)
    assert float(reconstruction.min().item()) >= 0.0
    assert float(reconstruction.max().item()) <= 1.0


@pytest.mark.parametrize(
    ("input_size", "latent_dim"),
    [
        (8, 16),
        (30, 16),
        (32, 0),
        (32, -4),
    ],
)
def test_cutout_autoencoder_invalid_parameters_raise_value_error(
    input_size: int,
    latent_dim: int,
) -> None:
    with pytest.raises(ValueError):
        CutoutAutoencoder(input_size=input_size, latent_dim=latent_dim)


def test_train_cutout_autoencoder_is_reproducible_and_reduces_loss_on_cpu() -> None:
    rng = np.random.default_rng(7)
    stars = np.stack(
        [_make_gaussian_star_cutout(size=32, amplitude=400.0, rng=rng) for _ in range(16)],
        axis=0,
    )

    model_a, losses_a = train_cutout_autoencoder(
        stars,
        latent_dim=8,
        epochs=10,
        batch_size=8,
        learning_rate=3e-3,
        seed=42,
        device=torch.device("cpu"),
    )
    _, losses_b = train_cutout_autoencoder(
        stars,
        latent_dim=8,
        epochs=10,
        batch_size=8,
        learning_rate=3e-3,
        seed=42,
        device=torch.device("cpu"),
    )

    assert len(losses_a) == 10
    assert losses_a == pytest.approx(losses_b, rel=1e-6, abs=1e-7)
    assert losses_a[-1] < losses_a[0]
    assert not model_a.training


def test_train_cutout_autoencoder_runs_on_auto_detected_device() -> None:
    rng = np.random.default_rng(11)
    stars = np.stack(
        [_make_gaussian_star_cutout(size=32, rng=rng) for _ in range(8)],
        axis=0,
    )

    model, losses = train_cutout_autoencoder(stars, latent_dim=8, epochs=4, batch_size=4, seed=42)

    assert len(losses) == 4
    assert all(np.isfinite(losses))
    assert not model.training


@pytest.mark.parametrize(
    ("bad_cutouts", "epochs", "batch_size", "lr"),
    [
        (np.zeros((4, 32, 32), dtype=np.float32), 0, 4, 1e-3),
        (np.zeros((4, 32, 32), dtype=np.float32), 5, 0, 1e-3),
        (np.zeros((4, 32, 32), dtype=np.float32), 5, 4, -1e-3),
        (np.zeros((4, 32, 40), dtype=np.float32), 5, 4, 1e-3),
        (np.zeros((4, 20, 20), dtype=np.float32), 5, 4, 1e-3),
    ],
)
def test_train_cutout_autoencoder_invalid_arguments_raise_value_error(
    bad_cutouts: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
) -> None:
    with pytest.raises(ValueError):
        train_cutout_autoencoder(
            bad_cutouts,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=lr,
            device=torch.device("cpu"),
        )


def test_score_cutout_anomalies_ranks_ring_and_bar_outliers_above_normal_stars() -> None:
    rng = np.random.default_rng(99)
    train_stars = np.stack(
        [
            _make_gaussian_star_cutout(
                size=32,
                amplitude=float(rng.uniform(300.0, 900.0)),
                sigma=float(rng.uniform(1.8, 2.2)),
                dx=float(rng.uniform(-0.5, 0.5)),
                dy=float(rng.uniform(-0.5, 0.5)),
                rng=rng,
            )
            for _ in range(32)
        ],
        axis=0,
    )

    model, _ = train_cutout_autoencoder(
        train_stars,
        latent_dim=8,
        epochs=25,
        batch_size=16,
        learning_rate=3e-3,
        seed=42,
        device=torch.device("cpu"),
    )

    normal_eval = train_stars[:10]
    outliers = np.stack([_make_ring_galaxy_cutout(32), _make_bar_galaxy_cutout(32)], axis=0)
    eval_batch = np.concatenate([normal_eval, outliers], axis=0)

    result = score_cutout_anomalies(model, eval_batch, device=torch.device("cpu"))

    assert result["reconstruction_error"].shape == (12,)
    assert result["latent_distance"].shape == (12,)
    assert result["anomaly_score"].shape == (12,)
    assert result["embeddings"].shape == (12, 8)
    assert result["ranked_indices"].shape == (12,)

    top_two = set(result["ranked_indices"][:2].tolist())
    assert top_two == {10, 11}
    assert float(result["anomaly_score"][10]) > float(result["anomaly_score"][:10].max())
    assert float(result["anomaly_score"][11]) > float(result["anomaly_score"][:10].max())


def test_score_cutout_anomalies_single_item_and_uniform_batch_have_no_nans() -> None:
    model = CutoutAutoencoder(input_size=32, latent_dim=8)
    single_cutout = np.stack([_make_gaussian_star_cutout(size=32)], axis=0)
    identical_batch = np.repeat(single_cutout, repeats=4, axis=0)

    single_result = score_cutout_anomalies(model, single_cutout, device=torch.device("cpu"))
    uniform_result = score_cutout_anomalies(model, identical_batch, device=torch.device("cpu"))

    for key in ("reconstruction_error", "latent_distance", "anomaly_score", "embeddings"):
        assert np.isfinite(single_result[key]).all()
        assert np.isfinite(uniform_result[key]).all()
    assert np.allclose(single_result["anomaly_score"], 0.0)
    assert np.allclose(uniform_result["anomaly_score"], 0.0)


def test_score_cutout_anomalies_size_mismatch_raises_value_error() -> None:
    model = CutoutAutoencoder(input_size=32, latent_dim=8)
    wrong_size = np.zeros((2, 64, 64), dtype=np.float32)

    with pytest.raises(ValueError, match="does not match"):
        score_cutout_anomalies(model, wrong_size, device=torch.device("cpu"))
