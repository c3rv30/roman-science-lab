"""Automated diffraction-spike and mosaic-edge artifact vetting for astronomical cutouts."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache

import numpy as np

MAD_TO_SIGMA = 1.4826
CHORD_SAMPLE_POINTS = 48
CHORD_MARGIN_PX = 1.5
BORDER_END_FRACTION = 0.20
MIN_CHORD_LENGTH_RATIO = 0.46
MAX_OFFSET_RATIO = 0.46
MAX_ZSCORE_CLIP = 30.0
SKY_PERCENTILE_CUTOFF = 60.0


class VettingVerdict(StrEnum):
    """Categorical triage outcome for an astronomical cutout."""

    CLEAN_ASTRO = "CLEAN_ASTRO"
    SPIKE_CONTAMINATED = "SPIKE_CONTAMINATED"
    EDGE_OR_ARTIFACT = "EDGE_OR_ARTIFACT"


@dataclass(frozen=True)
class VettingConfig:
    """Quantitative thresholds governing Airy-ridge diffraction-spike and coverage vetting."""

    min_valid_fraction: float = 0.95
    angle_step_deg: float = 2.0
    offset_step_px: float = 1.0
    flank_offset_px: float = 3.0
    ridge_sigma_threshold: float = 1.5
    bilateral_min_sigma: float = 0.3
    min_chord_occupancy: float = 0.70
    min_border_continuation: float = 0.60
    min_spike_linearity_score: float = 1.5


@dataclass(frozen=True)
class ArtifactVettingResult:
    """Quantitative vetting summary for a single astronomical cutout."""

    verdict: VettingVerdict
    spike_linearity_score: float
    border_continuation_ratio: float
    chord_occupancy: float
    dominant_angle_deg: float
    valid_pixel_fraction: float
    reason: str


def _robust_background_stats(
    cutout: np.ndarray,
    valid_mask: np.ndarray,
) -> tuple[float, float]:
    """Estimate background median and robust MAD standard deviation on the lower 60% of pixels."""
    valid_values = cutout[valid_mask]
    if valid_values.size < 16:
        return 0.0, 0.0
    # Lower 60% avoids background sigma inflation when dual diffraction spikes cross the stamp.
    cutoff = float(np.percentile(valid_values, SKY_PERCENTILE_CUTOFF))
    sky_pixels = valid_values[valid_values <= cutoff]
    if sky_pixels.size < 8:
        sky_pixels = valid_values
    median = float(np.median(sky_pixels))
    mad = float(np.median(np.abs(sky_pixels - median)))
    sigma = MAD_TO_SIGMA * mad
    if sigma <= 0.0:
        sigma = float(np.std(sky_pixels))
    return median, sigma


def _sample_bilinear(image: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Sample a 2D image at floating-point ``(xs, ys)`` coordinates using bilinear interpolation."""
    height, width = image.shape
    x_clamped = np.clip(xs, 0.0, float(width - 1) - 1e-6)
    y_clamped = np.clip(ys, 0.0, float(height - 1) - 1e-6)

    x0 = np.floor(x_clamped).astype(np.intp)
    y0 = np.floor(y_clamped).astype(np.intp)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)

    wx = x_clamped - x0
    wy = y_clamped - y0

    top = (1.0 - wx) * image[y0, x0] + wx * image[y0, x1]
    bottom = (1.0 - wx) * image[y1, x0] + wx * image[y1, x1]
    return (1.0 - wy) * top + wy * bottom


def _clip_chord_to_box(
    angle_rad: float,
    offset_px: float,
    width: int,
    height: int,
    margin: float,
) -> tuple[float, float] | None:
    """Return parameter range ``(t_min, t_max)`` where a straight line intersects the cutout box."""
    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.5
    ux = float(np.cos(angle_rad))
    uy = float(np.sin(angle_rad))
    nx = -uy
    ny = ux

    x_origin = cx + offset_px * nx
    y_origin = cy + offset_px * ny

    x_lo, x_hi = margin, (width - 1) - margin
    y_lo, y_hi = margin, (height - 1) - margin

    t_min = -1e9
    t_max = 1e9

    for origin, direction, lo, hi in (
        (x_origin, ux, x_lo, x_hi),
        (y_origin, uy, y_lo, y_hi),
    ):
        if abs(direction) < 1e-8:
            if origin < lo or origin > hi:
                return None
            continue
        t1 = (lo - origin) / direction
        t2 = (hi - origin) / direction
        t_min = max(t_min, min(t1, t2))
        t_max = min(t_max, max(t1, t2))

    if t_max <= t_min:
        return None
    return t_min, t_max


def _evaluate_chord_ridge(
    z_map: np.ndarray,
    angle_rad: float,
    offset_px: float,
    config: VettingConfig,
) -> tuple[float, float, float] | None:
    """Measure sharp bilateral Airy-ridge contrast, border continuation, and occupancy."""
    height, width = z_map.shape
    min_dim = float(min(height, width))
    interval = _clip_chord_to_box(angle_rad, offset_px, width, height, margin=CHORD_MARGIN_PX)
    if interval is None:
        return None
    t_min, t_max = interval
    if (t_max - t_min) < MIN_CHORD_LENGTH_RATIO * min_dim:
        return None

    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.5
    ux = float(np.cos(angle_rad))
    uy = float(np.sin(angle_rad))
    nx = -uy
    ny = ux

    ts = np.linspace(t_min, t_max, CHORD_SAMPLE_POINTS, dtype=np.float64)
    base_x = cx + offset_px * nx + ts * ux
    base_y = cy + offset_px * ny + ts * uy

    # Exact 1-px ridge vs. +/- 3 px bilateral flanks separates razor-sharp Airy spikes
    # from broader smooth galaxy disks, cluster halos, and curved lensing arcs.
    ridge = _sample_bilinear(z_map, base_x, base_y)
    flank = config.flank_offset_px
    flank_plus = _sample_bilinear(z_map, base_x + flank * nx, base_y + flank * ny)
    flank_minus = _sample_bilinear(z_map, base_x - flank * nx, base_y - flank * ny)

    contrast = ridge - 0.5 * (flank_plus + flank_minus)
    bilateral_min = ridge - np.maximum(flank_plus, flank_minus)
    above = (contrast >= config.ridge_sigma_threshold) & (
        bilateral_min >= config.bilateral_min_sigma
    )

    occupancy = float(np.mean(above))
    end_count = max(1, int(round(CHORD_SAMPLE_POINTS * BORDER_END_FRACTION)))
    left_frac = float(np.mean(above[:end_count]))
    right_frac = float(np.mean(above[-end_count:]))
    border_continuation = min(left_frac, right_frac)

    linearity_score = max(0.0, float(np.percentile(contrast, 30.0)))
    return linearity_score, border_continuation, occupancy


@dataclass(frozen=True)
class _BilinearRail:
    """Precomputed flat indices and bilinear weights for vectorized chord sampling."""

    i00: np.ndarray
    i01: np.ndarray
    i10: np.ndarray
    i11: np.ndarray
    w00: np.ndarray
    w01: np.ndarray
    w10: np.ndarray
    w11: np.ndarray


@dataclass(frozen=True)
class _ChordSamplingPlan:
    """Cached geometry-only sampling plan for all valid chords on a ``(H, W)`` cutout."""

    ridge: _BilinearRail
    flank_plus: _BilinearRail
    flank_minus: _BilinearRail
    angles_deg: np.ndarray


def _build_bilinear_rail(
    xs_rows: list[np.ndarray],
    ys_rows: list[np.ndarray],
    width: int,
    height: int,
) -> _BilinearRail:
    """Convert ``(M, K)`` floating-point sample coordinates into flat bilinear gather tables."""
    xs = np.clip(np.asarray(xs_rows, dtype=np.float64), 0.0, float(width - 1) - 1e-6)
    ys = np.clip(np.asarray(ys_rows, dtype=np.float64), 0.0, float(height - 1) - 1e-6)
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    wx = (xs - x0).astype(np.float32)
    wy = (ys - y0).astype(np.float32)
    one_minus_wx = 1.0 - wx
    one_minus_wy = 1.0 - wy
    return _BilinearRail(
        i00=y0 * width + x0,
        i01=y0 * width + x1,
        i10=y1 * width + x0,
        i11=y1 * width + x1,
        w00=one_minus_wx * one_minus_wy,
        w01=wx * one_minus_wy,
        w10=one_minus_wx * wy,
        w11=wx * wy,
    )


@lru_cache(maxsize=8)
def _build_chord_sampling_plan(
    height: int,
    width: int,
    angle_step_deg: float,
    offset_step_px: float,
    flank_offset_px: float,
) -> _ChordSamplingPlan | None:
    """Precompute bilinear sampling tables for every valid chord on a ``(height, width)`` box."""
    min_dim = float(min(height, width))
    max_offset = MAX_OFFSET_RATIO * min_dim
    offsets = np.arange(-max_offset, max_offset + 1e-6, offset_step_px)
    angles_deg = np.arange(0.0, 180.0, angle_step_deg)
    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.5
    u_lin = np.linspace(0.0, 1.0, CHORD_SAMPLE_POINTS, dtype=np.float64)

    bx_rows: list[np.ndarray] = []
    by_rows: list[np.ndarray] = []
    px_rows: list[np.ndarray] = []
    py_rows: list[np.ndarray] = []
    mx_rows: list[np.ndarray] = []
    my_rows: list[np.ndarray] = []
    valid_angles: list[float] = []

    for angle_deg in angles_deg:
        angle_rad = float(np.deg2rad(angle_deg))
        ux = float(np.cos(angle_rad))
        uy = float(np.sin(angle_rad))
        nx = -uy
        ny = ux
        for offset_px in offsets:
            interval = _clip_chord_to_box(
                angle_rad, float(offset_px), width, height, margin=CHORD_MARGIN_PX
            )
            if interval is None:
                continue
            t_min, t_max = interval
            if (t_max - t_min) < MIN_CHORD_LENGTH_RATIO * min_dim:
                continue
            ts = t_min + (t_max - t_min) * u_lin
            bx = cx + float(offset_px) * nx + ts * ux
            by = cy + float(offset_px) * ny + ts * uy
            bx_rows.append(bx)
            by_rows.append(by)
            px_rows.append(bx + flank_offset_px * nx)
            py_rows.append(by + flank_offset_px * ny)
            mx_rows.append(bx - flank_offset_px * nx)
            my_rows.append(by - flank_offset_px * ny)
            valid_angles.append(float(angle_deg))

    if not valid_angles:
        return None
    return _ChordSamplingPlan(
        ridge=_build_bilinear_rail(bx_rows, by_rows, width, height),
        flank_plus=_build_bilinear_rail(px_rows, py_rows, width, height),
        flank_minus=_build_bilinear_rail(mx_rows, my_rows, width, height),
        angles_deg=np.asarray(valid_angles, dtype=np.float64),
    )


def _sample_rail_flat(z_flat: np.ndarray, rail: _BilinearRail) -> np.ndarray:
    """Gather all ``(M, K)`` bilinear samples from a flattened ``z_map`` in one vectorized pass."""
    return (
        z_flat[rail.i00] * rail.w00
        + z_flat[rail.i01] * rail.w01
        + z_flat[rail.i10] * rail.w10
        + z_flat[rail.i11] * rail.w11
    )


def vet_cutout_artifact(
    cutout: np.ndarray,
    valid_mask: np.ndarray | None = None,
    config: VettingConfig | None = None,
) -> ArtifactVettingResult:
    """Classify a single 2D cutout as clean astrophysics, spike-contaminated, or edge artifact.

    Args:
        cutout: 2D floating-point image cutout ``(H, W)``.
        valid_mask: Optional boolean mask of valid (high-weight, unmasked) pixels.
        config: Optional :class:`VettingConfig` overriding detection thresholds.

    Returns:
        :class:`ArtifactVettingResult` with categorical verdict and quantitative diagnostics.
    """
    cfg = config if config is not None else VettingConfig()
    image = np.asarray(cutout, dtype=np.float64)
    if image.ndim != 2:
        raise ValueError(f"cutout must be 2D, got shape {image.shape}")

    finite_mask = np.isfinite(image)
    if valid_mask is not None:
        mask_arr = np.asarray(valid_mask, dtype=bool)
        if mask_arr.shape != image.shape:
            raise ValueError(
                f"valid_mask shape {mask_arr.shape} must match cutout shape {image.shape}"
            )
        combined_valid = finite_mask & mask_arr
    else:
        combined_valid = finite_mask

    valid_fraction = float(np.mean(combined_valid))
    if valid_fraction < cfg.min_valid_fraction:
        return ArtifactVettingResult(
            verdict=VettingVerdict.EDGE_OR_ARTIFACT,
            spike_linearity_score=0.0,
            border_continuation_ratio=0.0,
            chord_occupancy=0.0,
            dominant_angle_deg=0.0,
            valid_pixel_fraction=valid_fraction,
            reason=(
                f"Valid pixel coverage {valid_fraction * 100:.1f}% < "
                f"{cfg.min_valid_fraction * 100:.1f}% threshold"
            ),
        )

    bg_median, bg_sigma = _robust_background_stats(image, combined_valid)
    if bg_sigma <= 0.0:
        return ArtifactVettingResult(
            verdict=VettingVerdict.EDGE_OR_ARTIFACT,
            spike_linearity_score=0.0,
            border_continuation_ratio=0.0,
            chord_occupancy=0.0,
            dominant_angle_deg=0.0,
            valid_pixel_fraction=valid_fraction,
            reason="Zero background dispersion (flat or saturated cutout)",
        )

    clean_img = np.where(combined_valid, image, bg_median)
    z_map = np.clip((clean_img - bg_median) / bg_sigma, -5.0, MAX_ZSCORE_CLIP).astype(np.float32)

    height, width = z_map.shape
    plan = _build_chord_sampling_plan(
        height,
        width,
        cfg.angle_step_deg,
        cfg.offset_step_px,
        cfg.flank_offset_px,
    )

    best_linearity = 0.0
    best_border = 0.0
    best_occupancy = 0.0
    best_angle = 0.0

    if plan is not None:
        z_flat = np.ascontiguousarray(z_map).ravel()
        ridge = _sample_rail_flat(z_flat, plan.ridge)
        flank_plus = _sample_rail_flat(z_flat, plan.flank_plus)
        flank_minus = _sample_rail_flat(z_flat, plan.flank_minus)

        contrast = ridge - 0.5 * (flank_plus + flank_minus)
        bilateral_min = ridge - np.maximum(flank_plus, flank_minus)
        above = (contrast >= cfg.ridge_sigma_threshold) & (bilateral_min >= cfg.bilateral_min_sigma)

        occupancy = np.mean(above, axis=1, dtype=np.float64)
        active = np.flatnonzero(occupancy > 0.0)
        if active.size > 0:
            active_above = above[active]
            end_count = max(1, int(round(CHORD_SAMPLE_POINTS * BORDER_END_FRACTION)))
            border_active = np.minimum(
                np.mean(active_above[:, :end_count], axis=1, dtype=np.float64),
                np.mean(active_above[:, -end_count:], axis=1, dtype=np.float64),
            )
            # Exact linear-interpolated 30th percentile matching np.percentile(..., 30.0).
            pos = 0.30 * (CHORD_SAMPLE_POINTS - 1)
            k_lo = int(np.floor(pos))
            k_hi = int(np.ceil(pos))
            frac = pos - k_lo
            part = np.partition(contrast[active], (k_lo, k_hi), axis=1)
            p30 = part[:, k_lo] + frac * (part[:, k_hi] - part[:, k_lo])
            linearity_active = np.maximum(0.0, p30.astype(np.float64))

            rank_active = (border_active + 0.05) * occupancy[active] * linearity_active
            best_local = int(np.argmax(rank_active))
            best_global = int(active[best_local])
            if rank_active[best_local] > 0.0:
                best_linearity = float(linearity_active[best_local])
                best_border = float(border_active[best_local])
                best_occupancy = float(occupancy[best_global])
                best_angle = float(plan.angles_deg[best_global])

    is_spike = (
        best_linearity >= cfg.min_spike_linearity_score
        and best_border >= cfg.min_border_continuation
        and best_occupancy >= cfg.min_chord_occupancy
    )
    if is_spike:
        return ArtifactVettingResult(
            verdict=VettingVerdict.SPIKE_CONTAMINATED,
            spike_linearity_score=best_linearity,
            border_continuation_ratio=best_border,
            chord_occupancy=best_occupancy,
            dominant_angle_deg=best_angle,
            valid_pixel_fraction=valid_fraction,
            reason=(
                f"Linear edge-to-edge diffraction ray at {best_angle:.0f} deg "
                f"(linearity={best_linearity:.2f} sigma, border={best_border:.2f}, "
                f"occupancy={best_occupancy:.2f})"
            ),
        )

    return ArtifactVettingResult(
        verdict=VettingVerdict.CLEAN_ASTRO,
        spike_linearity_score=best_linearity,
        border_continuation_ratio=best_border,
        chord_occupancy=best_occupancy,
        dominant_angle_deg=best_angle,
        valid_pixel_fraction=valid_fraction,
        reason="No edge-spanning diffraction spike or mosaic coverage defect detected",
    )


def vet_cutout_batch(
    cutouts: np.ndarray,
    valid_masks: np.ndarray | None = None,
    config: VettingConfig | None = None,
) -> list[ArtifactVettingResult]:
    """Evaluate a batch of ``(N, H, W)`` cutouts in input order."""
    batch = np.asarray(cutouts)
    if batch.ndim != 3:
        raise ValueError(f"cutouts must have shape (N, H, W), got {batch.shape}")
    if valid_masks is not None and valid_masks.shape != batch.shape:
        raise ValueError(
            f"valid_masks shape {valid_masks.shape} must match cutouts shape {batch.shape}"
        )

    results: list[ArtifactVettingResult] = []
    for idx in range(batch.shape[0]):
        mask = valid_masks[idx] if valid_masks is not None else None
        results.append(vet_cutout_artifact(batch[idx], valid_mask=mask, config=config))
    return results


def vet_multiband_cutout_batch(
    cutouts_by_band: dict[str, np.ndarray],
    valid_masks: np.ndarray | None = None,
    config: VettingConfig | None = None,
) -> list[ArtifactVettingResult]:
    """Vet a multi-band stack by taking the most severe chromatic spike or coverage verdict.

    JWST diffraction spikes are chromatic Airy interference fringes that can peak in different
    bands across a cutout; evaluating every available band ensures chromatic spikes are caught.
    """
    if not cutouts_by_band:
        raise ValueError("cutouts_by_band must contain at least one band")

    per_band = {
        band: vet_cutout_batch(stack, valid_masks=valid_masks, config=config)
        for band, stack in cutouts_by_band.items()
    }
    n_items = len(next(iter(per_band.values())))
    severity = {
        VettingVerdict.CLEAN_ASTRO: 0,
        VettingVerdict.SPIKE_CONTAMINATED: 1,
        VettingVerdict.EDGE_OR_ARTIFACT: 2,
    }

    combined: list[ArtifactVettingResult] = []
    for idx in range(n_items):
        band_outcomes = [(band, res[idx]) for band, res in per_band.items()]
        best_band, worst = max(
            band_outcomes,
            key=lambda item: (
                severity[item[1].verdict],
                (item[1].border_continuation_ratio + 0.05)
                * item[1].chord_occupancy
                * item[1].spike_linearity_score,
            ),
        )
        if worst.verdict == VettingVerdict.SPIKE_CONTAMINATED:
            worst = ArtifactVettingResult(
                verdict=worst.verdict,
                spike_linearity_score=worst.spike_linearity_score,
                border_continuation_ratio=worst.border_continuation_ratio,
                chord_occupancy=worst.chord_occupancy,
                dominant_angle_deg=worst.dominant_angle_deg,
                valid_pixel_fraction=worst.valid_pixel_fraction,
                reason=f"[{best_band}] {worst.reason}",
            )
        combined.append(worst)
    return combined
