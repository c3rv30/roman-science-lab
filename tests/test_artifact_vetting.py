"""Offline unit tests for automated diffraction-spike and coverage artifact vetting."""

from __future__ import annotations

import numpy as np
import pytest

from roman_lab.artifact_vetting import (
    VettingVerdict,
    vet_cutout_artifact,
    vet_cutout_batch,
)


def _base_sky(size: int = 64, seed: int = 42, sigma: float = 0.05) -> np.ndarray:
    """Create reproducible Gaussian sky noise."""
    rng = np.random.default_rng(seed)
    return rng.normal(loc=0.2, scale=sigma, size=(size, size)).astype(np.float32)


def _add_gaussian_galaxy(
    img: np.ndarray,
    cx: float = 32.0,
    cy: float = 32.0,
    amp: float = 2.0,
    sx: float = 3.5,
    sy: float = 2.5,
) -> np.ndarray:
    """Inject a localized elliptical galaxy profile."""
    yy, xx = np.mgrid[0 : img.shape[0], 0 : img.shape[1]]
    out = img.copy()
    out += amp * np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
    return out


def _add_curved_lensing_arc(img: np.ndarray, amp: float = 1.8) -> np.ndarray:
    """Inject a localized curved gravitational lensing arc that does not span opposite borders."""
    yy, xx = np.mgrid[0 : img.shape[0], 0 : img.shape[1]]
    out = img.copy()
    # Arc centered around radius=16 px, spanning 100 degrees inside the central region.
    dx = xx - 32.0
    dy = yy - 44.0
    r = np.hypot(dx, dy)
    theta = np.arctan2(dy, dx)
    radial = np.exp(-0.5 * ((r - 16.0) / 1.8) ** 2)
    angular = np.exp(-0.5 * ((theta + np.pi / 2.0) / 0.55) ** 2)
    out += amp * radial * angular
    return out


def _add_diffraction_spike(
    img: np.ndarray,
    angle_deg: float,
    offset_px: float = 0.0,
    amp: float = 1.2,
    width_px: float = 1.2,
) -> np.ndarray:
    """Inject a narrow straight border-to-border JWST diffraction spike."""
    yy, xx = np.mgrid[0 : img.shape[0], 0 : img.shape[1]]
    cx = (img.shape[1] - 1) * 0.5
    cy = (img.shape[0] - 1) * 0.5
    rad = np.deg2rad(angle_deg)
    # Perpendicular distance to line passing through (cx, cy) at angle_deg shifted by offset_px.
    perp = -(xx - cx) * np.sin(rad) + (yy - cy) * np.cos(rad) - offset_px
    out = img.copy()
    out += amp * np.exp(-0.5 * (perp / width_px) ** 2)
    return out


def test_clean_compact_galaxy_passes_vetting() -> None:
    """A localized elliptical galaxy should pass vetting as CLEAN_ASTRO."""
    cutout = _add_gaussian_galaxy(_base_sky(seed=1))
    result = vet_cutout_artifact(cutout)

    assert result.verdict == VettingVerdict.CLEAN_ASTRO
    assert result.valid_pixel_fraction == pytest.approx(1.0)
    assert result.border_continuation_ratio < 0.55


def test_curved_lensing_arc_is_not_flagged_as_spike() -> None:
    """A curved gravitational lensing arc must remain CLEAN_ASTRO."""
    cutout = _add_curved_lensing_arc(_base_sky(seed=2))
    result = vet_cutout_artifact(cutout)

    assert result.verdict == VettingVerdict.CLEAN_ASTRO
    assert np.isfinite(result.spike_linearity_score)


@pytest.mark.parametrize(
    ("angle_deg", "offset_px"),
    [
        (0.0, 0.0),
        (30.0, 0.0),
        (60.0, 6.0),
        (120.0, -8.0),
    ],
)
def test_border_spanning_diffraction_spike_is_flagged(angle_deg: float, offset_px: float) -> None:
    """Straight edge-to-edge diffraction rays at JWST angles should be flagged."""
    cutout = _add_gaussian_galaxy(_base_sky(seed=3), amp=1.5)
    cutout = _add_diffraction_spike(cutout, angle_deg=angle_deg, offset_px=offset_px, amp=1.0)

    result = vet_cutout_artifact(cutout)

    assert result.verdict == VettingVerdict.SPIKE_CONTAMINATED
    assert result.border_continuation_ratio >= 0.55
    assert result.chord_occupancy >= 0.65
    # Dominant angle should match modulo 180 degrees within 6 degrees.
    angle_diff = min(
        abs(result.dominant_angle_deg - angle_deg),
        180.0 - abs(result.dominant_angle_deg - angle_deg),
    )
    assert angle_diff <= 6.0


def test_missing_coverage_and_flat_cutout_flagged_as_edge_or_artifact() -> None:
    """Cutouts with NaNs or low valid coverage must return EDGE_OR_ARTIFACT."""
    cutout = _add_gaussian_galaxy(_base_sky(seed=4))
    cutout[:10, :] = np.nan
    nan_res = vet_cutout_artifact(cutout)
    assert nan_res.verdict == VettingVerdict.EDGE_OR_ARTIFACT
    assert nan_res.valid_pixel_fraction < 0.95

    flat = np.ones((64, 64), dtype=np.float32) * 5.0
    flat_res = vet_cutout_artifact(flat)
    assert flat_res.verdict == VettingVerdict.EDGE_OR_ARTIFACT


def test_vet_cutout_batch_preserves_order_and_validates_shapes() -> None:
    """Batch vetting should preserve input ordering and validate 3D input shape."""
    clean = _add_gaussian_galaxy(_base_sky(seed=10))
    spike = _add_diffraction_spike(_base_sky(seed=11), angle_deg=60.0, amp=1.1)
    edge = _base_sky(seed=12)
    edge[:, :8] = np.nan

    results = vet_cutout_batch(np.stack([clean, spike, edge], axis=0))
    assert [r.verdict for r in results] == [
        VettingVerdict.CLEAN_ASTRO,
        VettingVerdict.SPIKE_CONTAMINATED,
        VettingVerdict.EDGE_OR_ARTIFACT,
    ]

    with pytest.raises(ValueError, match="shape"):
        vet_cutout_batch(clean)


def test_vet_multiband_cutout_batch_catches_chromatic_spike() -> None:
    """Multi-band vetting should catch a spike peaking in one filter and preserve clean objects."""
    from roman_lab.artifact_vetting import vet_multiband_cutout_batch

    clean_a = _add_gaussian_galaxy(_base_sky(seed=20))
    clean_b = _add_gaussian_galaxy(_base_sky(seed=21))
    spike_only_in_blue = _add_diffraction_spike(
        _add_gaussian_galaxy(_base_sky(seed=22)), angle_deg=30.0, offset_px=18.0, amp=1.3
    )

    cutouts_by_band = {
        "F277W": np.stack([clean_a, spike_only_in_blue], axis=0),
        "F356W": np.stack([clean_b, clean_b], axis=0),
    }
    results = vet_multiband_cutout_batch(cutouts_by_band)
    assert results[0].verdict == VettingVerdict.CLEAN_ASTRO
    assert results[1].verdict == VettingVerdict.SPIKE_CONTAMINATED
    assert "[F277W]" in results[1].reason


def test_vectorized_vetting_matches_scalar_chord_reference() -> None:
    """Vectorized chord plan must match the scalar _evaluate_chord_ridge loop numerically."""
    from roman_lab.artifact_vetting import (
        MAX_OFFSET_RATIO,
        MAX_ZSCORE_CLIP,
        VettingConfig,
        _evaluate_chord_ridge,
        _robust_background_stats,
    )

    cfg = VettingConfig(angle_step_deg=6.0, offset_step_px=2.0)
    cutout = _add_diffraction_spike(
        _add_gaussian_galaxy(_base_sky(seed=99)), angle_deg=48.0, offset_px=4.0, amp=1.2
    )
    vec_res = vet_cutout_artifact(cutout, config=cfg)

    image = np.asarray(cutout, dtype=np.float64)
    valid = np.isfinite(image)
    bg_med, bg_sig = _robust_background_stats(image, valid)
    z_map = np.clip((np.where(valid, image, bg_med) - bg_med) / bg_sig, -5.0, MAX_ZSCORE_CLIP)

    min_dim = float(min(image.shape))
    max_offset = MAX_OFFSET_RATIO * min_dim
    best_rank = -1.0
    best_tuple = (0.0, 0.0, 0.0, 0.0)
    for angle_deg in np.arange(0.0, 180.0, cfg.angle_step_deg):
        for offset_px in np.arange(-max_offset, max_offset + 1e-6, cfg.offset_step_px):
            out = _evaluate_chord_ridge(z_map, float(np.deg2rad(angle_deg)), float(offset_px), cfg)
            if out is None:
                continue
            lin, bor, occ = out
            rank = (bor + 0.05) * occ * lin
            if rank > best_rank:
                best_rank = rank
                best_tuple = (lin, bor, occ, float(angle_deg))

    assert vec_res.spike_linearity_score == pytest.approx(best_tuple[0], rel=1e-4, abs=1e-4)
    assert vec_res.border_continuation_ratio == pytest.approx(best_tuple[1], abs=1e-6)
    assert vec_res.chord_occupancy == pytest.approx(best_tuple[2], abs=1e-6)
    assert vec_res.dominant_angle_deg == pytest.approx(best_tuple[3], abs=1e-6)
