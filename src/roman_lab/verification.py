"""Forensic discovery verification for Roman WFI and multi-survey astronomical candidates."""

from __future__ import annotations

import io
import json
import math
import re
import urllib.parse
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import asdf
import astropy.units as u
import numpy as np
import requests
import roman_datamodels as rdm
from astropy.coordinates import SkyCoord
from astropy.io import fits
from roman_datamodels import dqflags

from roman_lab.roman_asdf import STSCI_ROMAN_S3_BASE

MAD_TO_SIGMA = 1.4826
DEFAULT_HTTP_TIMEOUT = 12.0
DEFAULT_VIZIER_MIRRORS: tuple[str, ...] = (
    "vizier.cfa.harvard.edu",
    "vizier.cds.unistra.fr",
)
ESA_GAIA_TAP_URL = "https://gea.esac.esa.int/tap-server/tap/sync"
LEGACY_SURVEY_CUTOUT_BASE = "https://www.legacysurvey.org/viewer"
DEFAULT_USER_AGENT = "roman-science-lab/0.7"
DEFAULT_SURVEY_WORKERS = 4
DEFAULT_L2_STAMP_HALF_PX = 12
DEFAULT_L3_STAMP_HALF_PX = 12
DEFAULT_HISTORICAL_SIZE_PX = 64
DEFAULT_HISTORICAL_PIXSCALE_ARCSEC = 0.262
DEFAULT_HISTORICAL_LAYER = "ls-dr10"

L2_EXPOSURE_FILENAME_RE = re.compile(
    r"_(?P<exp>\d{4})_(?P<det>wfi\d{2})_(?P<band>f\d{3}|grism|prism)_",
    re.IGNORECASE,
)

FATAL_ROMAN_DQ_MASK: int = int(
    dqflags.pixel.DO_NOT_USE
    | dqflags.pixel.SATURATED
    | dqflags.pixel.JUMP_DET
    | dqflags.pixel.DROPOUT
    | dqflags.pixel.OUTLIER
    | dqflags.pixel.NON_SCIENCE
    | dqflags.pixel.DEAD
    | dqflags.pixel.HOT
    | dqflags.pixel.TELEGRAPH
)

COSMIC_RAY_DQ_MASK: int = int(
    dqflags.pixel.DO_NOT_USE | dqflags.pixel.JUMP_DET | dqflags.pixel.OUTLIER | dqflags.pixel.HOT
)

DQ_FLAG_TABLE: tuple[tuple[int, str], ...] = tuple(
    (int(flag.value), str(flag.name))
    for flag in dqflags.pixel
    if int(flag.value) > 0 and (int(flag.value) & (int(flag.value) - 1)) == 0
)


@dataclass(frozen=True)
class _VizierSurveySpec:
    """Column schema and VizieR catalog ID for one deep external survey."""

    name: str
    catalog_id: str
    out_columns: str
    id_column: str
    ra_column: str
    dec_column: str
    mag_columns: tuple[tuple[str, str], ...]
    stellarity_column: str | None = None
    pmra_column: str | None = None
    pmdec_column: str | None = None
    pm_is_arcsec_per_yr: bool = False


DEEP_SURVEY_SPECS: dict[str, _VizierSurveySpec] = {
    "DES_DR2": _VizierSurveySpec(
        name="DES_DR2",
        catalog_id="II/371/des_dr2",
        out_columns="DES,RA_ICRS,DE_ICRS,gmag,rmag,imag,zmag,S/Gg",
        id_column="DES",
        ra_column="RA_ICRS",
        dec_column="DE_ICRS",
        mag_columns=(("g", "gmag"), ("r", "rmag"), ("i", "imag"), ("z", "zmag")),
        stellarity_column="S/Gg",
    ),
    "Gaia_DR3": _VizierSurveySpec(
        name="Gaia_DR3",
        catalog_id="I/355/gaiadr3",
        out_columns="Source,RA_ICRS,DE_ICRS,Gmag,Plx,pmRA,pmDE",
        id_column="Source",
        ra_column="RA_ICRS",
        dec_column="DE_ICRS",
        mag_columns=(("G", "Gmag"),),
        pmra_column="pmRA",
        pmdec_column="pmDE",
    ),
    "CatWISE2020": _VizierSurveySpec(
        name="CatWISE2020",
        catalog_id="II/365/catwise",
        out_columns="Name,RA_ICRS,DE_ICRS,W1mproPM,W2mproPM,pmRA,pmDE",
        id_column="Name",
        ra_column="RA_ICRS",
        dec_column="DE_ICRS",
        mag_columns=(("W1", "W1mproPM"), ("W2", "W2mproPM")),
        pmra_column="pmRA",
        pmdec_column="pmDE",
        pm_is_arcsec_per_yr=True,
    ),
    "VHS_DR5": _VizierSurveySpec(
        name="VHS_DR5",
        catalog_id="II/367/vhs_dr5",
        out_columns="SrcID,RAJ2000,DEJ2000,Jap3,Ksap3",
        id_column="SrcID",
        ra_column="RAJ2000",
        dec_column="DEJ2000",
        mag_columns=(("J", "Jap3"), ("Ks", "Ksap3")),
    ),
}

DEFAULT_DEEP_SURVEYS: tuple[str, ...] = tuple(DEEP_SURVEY_SPECS.keys())

BytesFetcher = Callable[[str], bytes]
TextFetcher = Callable[[str, dict[str, str]], str]
FileDownloader = Callable[[str, Path], Path]


class VerificationVerdict(StrEnum):
    """Auditable forensic verification outcome for an astronomical anomaly candidate."""

    VERIFIED_ASTRO = "VERIFIED_ASTRO"
    ARTIFACT_COSMIC_RAY = "ARTIFACT_COSMIC_RAY"
    ARTIFACT_SINGLE_EXPOSURE = "ARTIFACT_SINGLE_EXPOSURE"
    TRANSIENT_OR_MOVER_CANDIDATE = "TRANSIENT_OR_MOVER_CANDIDATE"
    INCONCLUSIVE = "INCONCLUSIVE"


@dataclass(frozen=True)
class VerificationConfig:
    """Quantitative thresholds governing L3/L2 forensics, deep cross-match, and verdicts."""

    var_poisson_spike_ratio: float = 12.0
    min_variance_to_flux_excess: float = 6.0
    max_flux_ratio_for_var_spike: float = 4.0
    sub_psf_concentration_threshold: float = 0.78
    l3_annulus_inner_px: float = 5.0
    l3_annulus_outer_px: float = 10.0
    l2_core_radius_px: float = 2.5
    l2_annulus_inner_px: float = 5.0
    l2_annulus_outer_px: float = 10.0
    l2_snr_threshold: float = 3.0
    min_clean_l2_detections: int = 2
    historical_core_radius_px: float = 2.5
    historical_annulus_inner_px: float = 8.0
    historical_annulus_outer_px: float = 16.0
    historical_snr_threshold: float = 3.0
    transient_f062_bright_mag: float = 23.5
    cone_radius_arcsec: float = 2.5


@dataclass(frozen=True)
class L3ForensicPlanes:
    """Auxiliary Level-3 mosaic arrays and exposure provenance metadata for forensic audits."""

    band: str
    data: np.ndarray
    var_poisson: np.ndarray | None = None
    weight: np.ndarray | None = None
    context: np.ndarray | None = None
    members: tuple[str, ...] = ()
    wcs: Any = None


@dataclass(frozen=True)
class L3ForensicMetrics:
    """Quantitative Level-3 variance spike, sharpness, and coverage provenance diagnostics."""

    band: str
    x_px: float
    y_px: float
    peak_data: float
    bg_data_median: float
    flux_contrast_ratio: float
    peak_var_poisson: float | None
    bg_var_poisson_median: float | None
    var_poisson_ratio: float | None
    variance_to_flux_excess: float | None
    peak_concentration: float
    n_contributing_exposures: int | None
    contributing_members: tuple[str, ...]
    is_variance_spike: bool
    is_sub_psf_spike: bool
    note: str


@dataclass(frozen=True)
class L2WCSMetadata:
    """Lightweight astrometric and temporal metadata extracted from a Roman ``*_wcs.asdf``."""

    member_name: str
    detector: str
    start_time: str | None
    wcs_l2: Any
    x_bounds: tuple[float, float]
    y_bounds: tuple[float, float]


@dataclass(frozen=True)
class L2ExposureCheck:
    """Single Level-2 exposure photometry and data-quality audit at a candidate sky coordinate."""

    member_name: str
    detector: str
    start_time: str | None
    x_px: float
    y_px: float
    in_bounds: bool
    aperture_flux: float | None
    flux_err: float | None
    snr: float | None
    center_dq: int
    core_dq_mask: int
    dq_flag_names: tuple[str, ...]
    is_clean_detection: bool
    has_cosmic_ray_dq: bool


@dataclass(frozen=True)
class L2ProvenanceAudit:
    """Aggregated multi-exposure repeatability audit across dithered Roman Level-2 frames."""

    band: str
    n_total_contributing: int
    n_checked_exposures: int
    n_clean_detections: int
    n_flagged_exposures: int
    unique_detectors: tuple[str, ...]
    is_multi_exposure_confirmed: bool
    checks: tuple[L2ExposureCheck, ...]
    note: str


@dataclass(frozen=True)
class DeepSurveyMatch:
    """Standardized cross-match record from a deep optical/NIR/MIR/astrometric survey."""

    survey: str
    object_id: str
    ra_deg: float
    dec_deg: float
    separation_arcsec: float
    magnitudes: dict[str, float] = field(default_factory=dict)
    stellarity: float | None = None
    pm_ra_mas_yr: float | None = None
    pm_dec_mas_yr: float | None = None


@dataclass(frozen=True)
class DeepSurveyQueryResult:
    """Aggregated deep-survey cross-match result including any unavailable upstream services."""

    ra_deg: float
    dec_deg: float
    radius_arcsec: float
    matches: tuple[DeepSurveyMatch, ...]
    queried_surveys: tuple[str, ...]
    unavailable_surveys: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class HistoricalCutoutResult:
    """Historical optical (~2014-2019 Legacy Surveys DR10) cutout audit at a sky position."""

    layer: str
    ra_deg: float
    dec_deg: float
    has_coverage: bool
    bands: tuple[str, ...]
    band_snrs: dict[str, float]
    peak_snr: float | None
    is_detected: bool
    fits_path: str | None = None
    jpeg_path: str | None = None
    note: str = ""


@dataclass(frozen=True)
class CandidateVerificationDossier:
    """Complete auditable verification dossier combining all four forensic pillars."""

    candidate_id: str
    ra_deg: float
    dec_deg: float
    verdict: VerificationVerdict
    rationale: str
    l3_metrics: L3ForensicMetrics | None = None
    l2_audit: L2ProvenanceAudit | None = None
    deep_surveys: DeepSurveyQueryResult | None = None
    historical_optical: HistoricalCutoutResult | None = None
    roman_f062_ab_mag: float | None = None
    n_roman_bands_detected: int = 0


def _to_finite_float(value: Any) -> float | None:
    """Parse a scalar string or numeric value into a finite Python ``float`` or ``None``."""
    if value is None:
        return None
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned or cleaned in {"--", "null", "NaN", "nan"}:
            return None
        value = cleaned
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _extract_clipped_window(
    array: np.ndarray,
    x_px: float,
    y_px: float,
    half_size: int,
) -> tuple[np.ndarray, float, float]:
    """Slice a 2D window clipped safely to image bounds and return local ``(cx, cy)``."""
    height, width = array.shape
    ix = int(round(x_px))
    iy = int(round(y_px))
    y0 = max(0, iy - half_size)
    y1 = min(height, iy + half_size + 1)
    x0 = max(0, ix - half_size)
    x1 = min(width, ix + half_size + 1)
    window = np.asarray(array[y0:y1, x0:x1], dtype=np.float64)
    return window, float(x_px - x0), float(y_px - y0)


def _robust_median_and_sigma(values: np.ndarray) -> tuple[float, float]:
    """Compute finite median and MAD-scaled robust standard deviation."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0, 0.0
    median = float(np.median(finite))
    mad = float(np.median(np.abs(finite - median)))
    sigma = MAD_TO_SIGMA * mad
    if sigma <= 0.0:
        sigma = float(np.std(finite))
    return median, sigma


def decode_roman_dq_flags(dq_value: int) -> tuple[str, ...]:
    """Decode an integer Roman WFI ``dq`` bitmask into human-readable ``dqflags.pixel`` names."""
    mask = int(dq_value)
    if mask <= 0:
        return ()
    return tuple(name for bit_val, name in DQ_FLAG_TABLE if (mask & bit_val) != 0)


def decode_context_members(
    context: np.ndarray | None,
    members: tuple[str, ...] | list[str],
    x_px: float,
    y_px: float,
) -> list[str]:
    """Decode contributing Roman Level-2 filenames from a Level-3 ``context`` bitmask cube.

    In STScI ``romancal`` mosaics, ``context`` has shape ``(n_planes, H, W)`` of ``uint32``
    words where bit ``b`` of plane ``p`` maps 1-to-1 to ``members[p * 32 + b]``.

    Args:
        context: Level-3 ``context`` array of shape ``(P, H, W)`` or ``(H, W)``, or ``None``.
        members: Ordered sequence of constituent L2 filenames from ``meta.resample.members``.
        x_px: 0-indexed X pixel coordinate in the L3 mosaic.
        y_px: 0-indexed Y pixel coordinate in the L3 mosaic.

    Returns:
        Ordered list of L2 member filenames whose bit is set at ``(x_px, y_px)``.
    """
    if context is None or not members:
        return []
    ctx = np.asarray(context)
    if ctx.ndim == 2:
        ctx = ctx[np.newaxis, :, :]
    if ctx.ndim != 3:
        raise ValueError(f"context must have shape (P, H, W) or (H, W), got {ctx.shape}")

    _, height, width = ctx.shape
    ix = int(round(x_px))
    iy = int(round(y_px))
    if ix < 0 or ix >= width or iy < 0 or iy >= height:
        return []

    words = ctx[:, iy, ix]
    n_members = len(members)
    active: list[str] = []
    for plane_idx, raw_word in enumerate(words):
        word = int(raw_word)
        if word == 0:
            continue
        base_idx = plane_idx * 32
        for bit in range(32):
            if (word >> bit) & 1:
                member_idx = base_idx + bit
                if member_idx < n_members:
                    active.append(str(members[member_idx]))
    return active


def audit_l3_variance_psf(
    planes: L3ForensicPlanes,
    x_px: float,
    y_px: float,
    config: VerificationConfig | None = None,
) -> L3ForensicMetrics:
    """Audit a candidate position on a Roman L3 mosaic for variance spikes and sub-PSF sharpness.

    A genuine astronomical source exhibits ``var_poisson`` scaling roughly linearly with total
    signal ``(B + S)``. A single-exposure cosmic ray averaged over ``N`` exposures lifts coadd
    science flux modestly while producing an extreme ``var_poisson`` spike inside a compact
    drizzled ``2x2`` footprint.

    Args:
        planes: :class:`L3ForensicPlanes` holding ``data`` and optional ``var_poisson``/``context``.
        x_px: 0-indexed X pixel coordinate in ``planes.data``.
        y_px: 0-indexed Y pixel coordinate in ``planes.data``.
        config: Optional :class:`VerificationConfig` overriding forensic thresholds.

    Returns:
        :class:`L3ForensicMetrics` summarizing variance excess, concentration, and exposure count.

    Raises:
        ValueError: If ``planes.data`` is not 2D or ``(x_px, y_px)`` is outside the image.
    """
    cfg = config if config is not None else VerificationConfig()
    data = np.asarray(planes.data, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError(f"planes.data must be 2D, got shape {data.shape}")
    height, width = data.shape
    if not (0.0 <= x_px < width and 0.0 <= y_px < height):
        raise ValueError(
            f"Coordinate ({x_px:.2f}, {y_px:.2f}) falls outside image shape ({height}, {width})."
        )

    win_data, cx, cy = _extract_clipped_window(data, x_px, y_px, DEFAULT_L3_STAMP_HALF_PX)
    yy, xx = np.indices(win_data.shape, dtype=np.float64)
    dist = np.hypot(xx - cx, yy - cy)
    annulus_mask = (dist >= cfg.l3_annulus_inner_px) & (dist <= cfg.l3_annulus_outer_px)
    core_3x3_mask = (np.abs(xx - round(cx)) <= 1.0) & (np.abs(yy - round(cy)) <= 1.0)
    box_7x7_mask = (np.abs(xx - round(cx)) <= 3.0) & (np.abs(yy - round(cy)) <= 3.0)

    bg_vals = win_data[annulus_mask]
    if np.count_nonzero(np.isfinite(bg_vals)) < 8:
        bg_vals = win_data[~core_3x3_mask]
    bg_median, bg_sigma = _robust_median_and_sigma(bg_vals)

    core_vals = win_data[core_3x3_mask]
    finite_core = core_vals[np.isfinite(core_vals)]
    peak_data = float(np.max(finite_core)) if finite_core.size > 0 else bg_median

    # Positive reference floor avoids divide-by-zero on zero-background synthetic frames.
    bg_floor = bg_median if bg_median > 1e-6 else max(bg_sigma, 1e-6)
    flux_contrast_ratio = max(peak_data, 0.0) / bg_floor if bg_floor > 0.0 else 0.0

    excess = np.where(np.isfinite(win_data), np.maximum(win_data - bg_median, 0.0), 0.0)
    sum_3x3 = float(np.sum(excess[core_3x3_mask]))
    sum_7x7 = float(np.sum(excess[box_7x7_mask]))
    peak_concentration = float(np.clip(sum_3x3 / sum_7x7, 0.0, 1.0)) if sum_7x7 > 0.0 else 0.0

    peak_vp: float | None = None
    bg_vp_med: float | None = None
    vp_ratio: float | None = None
    var_to_flux: float | None = None
    is_variance_spike = False

    if planes.var_poisson is not None:
        vp = np.asarray(planes.var_poisson, dtype=np.float64)
        if vp.shape != data.shape:
            raise ValueError(
                f"var_poisson shape {vp.shape} does not match data shape {data.shape}."
            )
        win_vp, _, _ = _extract_clipped_window(vp, x_px, y_px, DEFAULT_L3_STAMP_HALF_PX)
        vp_bg = win_vp[annulus_mask]
        vp_bg_pos = vp_bg[np.isfinite(vp_bg) & (vp_bg > 0.0)]
        if vp_bg_pos.size < 4:
            vp_alt = win_vp[~core_3x3_mask]
            vp_bg_pos = vp_alt[np.isfinite(vp_alt) & (vp_alt > 0.0)]
        vp_core = win_vp[core_3x3_mask]
        vp_core_fin = vp_core[np.isfinite(vp_core) & (vp_core >= 0.0)]

        if vp_bg_pos.size > 0 and vp_core_fin.size > 0:
            bg_vp_med = float(np.median(vp_bg_pos))
            peak_vp = float(np.max(vp_core_fin))
            vp_ratio = peak_vp / bg_vp_med
            var_to_flux = vp_ratio / max(flux_contrast_ratio, 1.0)
            is_variance_spike = (
                vp_ratio >= cfg.var_poisson_spike_ratio
                and var_to_flux >= cfg.min_variance_to_flux_excess
            )

    contributing = tuple(decode_context_members(planes.context, planes.members, x_px, y_px))
    n_contrib: int | None = None
    if planes.context is not None:
        if planes.members:
            n_contrib = len(contributing)
        else:
            ctx = np.asarray(planes.context)
            ctx_3d = ctx[np.newaxis, :, :] if ctx.ndim == 2 else ctx
            words = ctx_3d[:, int(round(y_px)), int(round(x_px))]
            n_contrib = sum(int(w).bit_count() for w in words)

    is_sub_psf_spike = (
        peak_concentration >= cfg.sub_psf_concentration_threshold
        and (peak_data - bg_median) >= 3.0 * max(bg_sigma, 1e-9)
        and (is_variance_spike or flux_contrast_ratio <= cfg.max_flux_ratio_for_var_spike)
    )

    if is_variance_spike and vp_ratio is not None and var_to_flux is not None:
        note = (
            f"Anomalous L3 var_poisson spike ({vp_ratio:.1f}x bg, "
            f"var/flux excess={var_to_flux:.1f}x, conc={peak_concentration:.2f})"
        )
    elif is_sub_psf_spike:
        note = f"Compact sub-PSF peak concentration ({peak_concentration:.2f})"
    else:
        ratio_str = f"{vp_ratio:.1f}x" if vp_ratio is not None else "n/a"
        note = f"Consistent L3 variance (var_poisson={ratio_str} bg, conc={peak_concentration:.2f})"

    return L3ForensicMetrics(
        band=planes.band.upper(),
        x_px=round(float(x_px), 2),
        y_px=round(float(y_px), 2),
        peak_data=round(peak_data, 6),
        bg_data_median=round(bg_median, 6),
        flux_contrast_ratio=round(flux_contrast_ratio, 3),
        peak_var_poisson=round(peak_vp, 6) if peak_vp is not None else None,
        bg_var_poisson_median=round(bg_vp_med, 6) if bg_vp_med is not None else None,
        var_poisson_ratio=round(vp_ratio, 2) if vp_ratio is not None else None,
        variance_to_flux_excess=round(var_to_flux, 2) if var_to_flux is not None else None,
        peak_concentration=round(peak_concentration, 4),
        n_contributing_exposures=n_contrib,
        contributing_members=contributing,
        is_variance_spike=is_variance_spike,
        is_sub_psf_spike=is_sub_psf_spike,
        note=note,
    )


def select_diverse_l2_members(
    members: list[str] | tuple[str, ...],
    max_exposures: int = 4,
) -> list[str]:
    """Select a dither- and detector-diverse subset of contributing Roman L2 exposures.

    Prioritizes distinct WFI detectors first, then evenly spreads selections across the sorted
    exposure sequence so independent dither positions are audited rather than adjacent frames.

    Args:
        members: Ordered list of contributing L2 filenames.
        max_exposures: Maximum number of exposures to select (must be >= 1).

    Returns:
        Selected list of up to ``max_exposures`` L2 member filenames.

    Raises:
        ValueError: If ``max_exposures < 1``.
    """
    if max_exposures < 1:
        raise ValueError(f"max_exposures must be >= 1, got {max_exposures}.")
    unique_members = list(dict.fromkeys(str(m) for m in members))
    if len(unique_members) <= max_exposures:
        return unique_members

    by_detector: dict[str, list[str]] = {}
    for name in unique_members:
        match = L2_EXPOSURE_FILENAME_RE.search(name)
        det = match.group("det").upper() if match is not None else "UNKNOWN"
        by_detector.setdefault(det, []).append(name)

    selected: list[str] = []
    det_names = sorted(by_detector)
    for det in det_names:
        if len(selected) >= max_exposures:
            break
        selected.append(by_detector[det][0])

    if len(selected) < max_exposures:
        remaining = [m for m in unique_members if m not in selected]
        needed = max_exposures - len(selected)
        if len(remaining) <= needed:
            selected.extend(remaining)
        else:
            indices = np.linspace(0, len(remaining) - 1, needed, dtype=int)
            for idx in indices:
                cand = remaining[int(idx)]
                if cand not in selected:
                    selected.append(cand)
    return selected[:max_exposures]


def measure_l2_exposure_cutout(
    data: np.ndarray,
    err: np.ndarray | None,
    dq: np.ndarray | None,
    x_px: float,
    y_px: float,
    member_name: str = "synthetic_l2",
    detector: str = "WFI01",
    start_time: str | None = None,
    config: VerificationConfig | None = None,
) -> L2ExposureCheck:
    """Measure local aperture SNR and inspect ``dq`` flags on one calibrated Roman L2 frame.

    Args:
        data: 2D calibrated Level-2 science array.
        err: Optional 2D Level-2 error array matching ``data.shape``.
        dq: Optional 2D integer Level-2 data-quality bitmask matching ``data.shape``.
        x_px: 0-indexed X detector pixel coordinate of the candidate.
        y_px: 0-indexed Y detector pixel coordinate of the candidate.
        member_name: L2 exposure filename for provenance tracking.
        detector: WFI SCA detector name (e.g., ``"WFI01"``).
        start_time: Optional ISO-8601 observation start timestamp.
        config: Optional :class:`VerificationConfig`.

    Returns:
        :class:`L2ExposureCheck` with aperture flux, SNR, DQ bitmask, and clean-detection flag.
    """
    cfg = config if config is not None else VerificationConfig()
    sci = np.asarray(data, dtype=np.float64)
    if sci.ndim != 2:
        raise ValueError(f"L2 data must be 2D, got shape {sci.shape}")
    height, width = sci.shape

    if not (math.isfinite(x_px) and math.isfinite(y_px)):
        return L2ExposureCheck(
            member_name=member_name,
            detector=detector,
            start_time=start_time,
            x_px=float("nan"),
            y_px=float("nan"),
            in_bounds=False,
            aperture_flux=None,
            flux_err=None,
            snr=None,
            center_dq=0,
            core_dq_mask=0,
            dq_flag_names=(),
            is_clean_detection=False,
            has_cosmic_ray_dq=False,
        )

    ix = int(round(x_px))
    iy = int(round(y_px))
    if ix < 1 or ix >= width - 1 or iy < 1 or iy >= height - 1:
        return L2ExposureCheck(
            member_name=member_name,
            detector=detector,
            start_time=start_time,
            x_px=round(float(x_px), 2),
            y_px=round(float(y_px), 2),
            in_bounds=False,
            aperture_flux=None,
            flux_err=None,
            snr=None,
            center_dq=0,
            core_dq_mask=0,
            dq_flag_names=(),
            is_clean_detection=False,
            has_cosmic_ray_dq=False,
        )

    win_sci, cx, cy = _extract_clipped_window(sci, x_px, y_px, DEFAULT_L2_STAMP_HALF_PX)
    yy, xx = np.indices(win_sci.shape, dtype=np.float64)
    dist = np.hypot(xx - cx, yy - cy)
    core_mask = dist <= cfg.l2_core_radius_px
    annulus_mask = (dist >= cfg.l2_annulus_inner_px) & (dist <= cfg.l2_annulus_outer_px)
    center_3x3 = (np.abs(xx - round(cx)) <= 1.0) & (np.abs(yy - round(cy)) <= 1.0)

    center_dq = 0
    core_dq_mask = 0
    dq_good_mask = np.ones_like(win_sci, dtype=bool)
    if dq is not None:
        dq_arr = np.asarray(dq, dtype=np.uint32)
        if dq_arr.shape != sci.shape:
            raise ValueError(f"dq shape {dq_arr.shape} must match data shape {sci.shape}")
        center_dq = int(dq_arr[iy, ix])
        y0 = max(0, iy - DEFAULT_L2_STAMP_HALF_PX)
        y1 = min(height, iy + DEFAULT_L2_STAMP_HALF_PX + 1)
        x0 = max(0, ix - DEFAULT_L2_STAMP_HALF_PX)
        x1 = min(width, ix + DEFAULT_L2_STAMP_HALF_PX + 1)
        win_dq = dq_arr[y0:y1, x0:x1]
        core_dq_vals = win_dq[center_3x3]
        core_dq_mask = int(np.bitwise_or.reduce(core_dq_vals)) if core_dq_vals.size > 0 else 0
        dq_good_mask = (win_dq & np.uint32(FATAL_ROMAN_DQ_MASK)) == 0

    bg_sel = annulus_mask & np.isfinite(win_sci) & dq_good_mask
    if np.count_nonzero(bg_sel) < 8:
        bg_sel = annulus_mask & np.isfinite(win_sci)
    bg_median, bg_sigma = _robust_median_and_sigma(win_sci[bg_sel])

    core_valid = core_mask & np.isfinite(win_sci)
    n_core = int(np.count_nonzero(core_valid))
    if n_core == 0:
        aperture_flux = None
        flux_err = None
        snr = None
    else:
        aperture_flux = float(np.sum(win_sci[core_valid] - bg_median))
        sky_var_total = (bg_sigma**2) * n_core
        err_var_total = 0.0
        if err is not None:
            err_arr = np.asarray(err, dtype=np.float64)
            if err_arr.shape != sci.shape:
                raise ValueError(f"err shape {err_arr.shape} must match data shape {sci.shape}")
            win_err, _, _ = _extract_clipped_window(err_arr, x_px, y_px, DEFAULT_L2_STAMP_HALF_PX)
            core_errs = win_err[core_valid]
            valid_errs = core_errs[np.isfinite(core_errs) & (core_errs > 0.0)]
            if valid_errs.size > 0:
                err_var_total = float(np.sum(valid_errs**2))
        total_err = math.sqrt(max(err_var_total, sky_var_total))
        flux_err = total_err if total_err > 0.0 else None
        snr = (aperture_flux / flux_err) if flux_err is not None else None

    flag_names = decode_roman_dq_flags(core_dq_mask)
    has_fatal_dq = (core_dq_mask & FATAL_ROMAN_DQ_MASK) != 0
    has_cr_dq = (core_dq_mask & COSMIC_RAY_DQ_MASK) != 0
    is_clean = (
        snr is not None and snr >= cfg.l2_snr_threshold and center_dq == 0 and not has_fatal_dq
    )

    return L2ExposureCheck(
        member_name=member_name,
        detector=detector,
        start_time=start_time,
        x_px=round(float(x_px), 2),
        y_px=round(float(y_px), 2),
        in_bounds=True,
        aperture_flux=round(aperture_flux, 5) if aperture_flux is not None else None,
        flux_err=round(flux_err, 5) if flux_err is not None else None,
        snr=round(snr, 2) if snr is not None else None,
        center_dq=center_dq,
        core_dq_mask=core_dq_mask,
        dq_flag_names=flag_names,
        is_clean_detection=is_clean,
        has_cosmic_ray_dq=has_cr_dq,
    )


def parse_vizier_asu_tsv(
    tsv_text: str,
    survey_name: str,
    target_ra_deg: float,
    target_dec_deg: float,
) -> list[DeepSurveyMatch]:
    """Parse a VizieR ASU-TSV text response into sorted :class:`DeepSurveyMatch` records.

    Args:
        tsv_text: Raw TSV body returned by ``https://{host}/viz-bin/asu-tsv``.
        survey_name: Survey key in ``DEEP_SURVEY_SPECS`` (e.g., ``"DES_DR2"``).
        target_ra_deg: Query Right Ascension in ICRS degrees (for separation calculation).
        target_dec_deg: Query Declination in ICRS degrees.

    Returns:
        List of :class:`DeepSurveyMatch` records sorted by ascending ``separation_arcsec``.

    Raises:
        ValueError: If ``survey_name`` is unknown.
    """
    if survey_name not in DEEP_SURVEY_SPECS:
        raise ValueError(
            f"Unknown survey {survey_name!r}; expected one of {sorted(DEEP_SURVEY_SPECS)}."
        )
    spec = DEEP_SURVEY_SPECS[survey_name]
    data_lines = [
        line for line in tsv_text.splitlines() if line.strip() and not line.startswith("#")
    ]
    if len(data_lines) < 4:
        return []

    headers = [col.strip() for col in data_lines[0].split("\t")]
    col_idx = {name: idx for idx, name in enumerate(headers)}
    if spec.ra_column not in col_idx or spec.dec_column not in col_idx:
        return []

    target_sky = SkyCoord(ra=target_ra_deg * u.deg, dec=target_dec_deg * u.deg, frame="icrs")
    matches: list[DeepSurveyMatch] = []

    # VizieR ASU-TSV places units on line 1 and dashed separator on line 2; rows start at line 3.
    for row_line in data_lines[3:]:
        cells = row_line.split("\t")

        def _cell(col_name: str | None, _cells: list[str] = cells) -> str | None:
            if col_name is None or col_name not in col_idx:
                return None
            idx = col_idx[col_name]
            return _cells[idx].strip() if idx < len(_cells) else None

        row_ra = _to_finite_float(_cell(spec.ra_column))
        row_dec = _to_finite_float(_cell(spec.dec_column))
        if row_ra is None or row_dec is None:
            continue

        obj_id = _cell(spec.id_column) or f"{survey_name}@{row_ra:.5f},{row_dec:.5f}"
        sep_arcsec = float(
            target_sky.separation(SkyCoord(row_ra * u.deg, row_dec * u.deg)).to(u.arcsec).value
        )

        mags: dict[str, float] = {}
        for label, col_name in spec.mag_columns:
            val = _to_finite_float(_cell(col_name))
            if val is not None:
                mags[label] = round(val, 3)

        stellarity = _to_finite_float(_cell(spec.stellarity_column))
        pm_ra = _to_finite_float(_cell(spec.pmra_column))
        pm_dec = _to_finite_float(_cell(spec.pmdec_column))
        if spec.pm_is_arcsec_per_yr:
            pm_ra = round(pm_ra * 1000.0, 2) if pm_ra is not None else None
            pm_dec = round(pm_dec * 1000.0, 2) if pm_dec is not None else None
        else:
            pm_ra = round(pm_ra, 2) if pm_ra is not None else None
            pm_dec = round(pm_dec, 2) if pm_dec is not None else None

        matches.append(
            DeepSurveyMatch(
                survey=survey_name,
                object_id=obj_id,
                ra_deg=round(row_ra, 6),
                dec_deg=round(row_dec, 6),
                separation_arcsec=round(sep_arcsec, 3),
                magnitudes=mags,
                stellarity=round(stellarity, 3) if stellarity is not None else None,
                pm_ra_mas_yr=pm_ra,
                pm_dec_mas_yr=pm_dec,
            )
        )

    matches.sort(key=lambda m: m.separation_arcsec)
    return matches


def measure_historical_optical_cutout(
    cube: np.ndarray,
    ra_deg: float,
    dec_deg: float,
    bands: tuple[str, ...] = ("g", "r", "i", "z"),
    layer: str = DEFAULT_HISTORICAL_LAYER,
    fits_path: str | None = None,
    jpeg_path: str | None = None,
    config: VerificationConfig | None = None,
) -> HistoricalCutoutResult:
    """Measure per-band central aperture SNR on a historical optical cutout cube or 2D image.

    Handles both 2D ``(H, W)`` single-band cutouts and 3D ``(B, H, W)`` multi-band cubes (such
    as Legacy Surveys DR10 ``g, r, i, z`` FITS cutouts), sanitizing non-finite pixels safely
    and detecting empty/outside-footprint arrays.

    Args:
        cube: 2D ``(H, W)`` or 3D ``(B, H, W)`` floating-point image array.
        ra_deg: Target Right Ascension in ICRS degrees.
        dec_deg: Target Declination in ICRS degrees.
        bands: Band labels matching axis 0 when ``cube`` is 3D.
        layer: Survey layer identifier (e.g., ``"ls-dr10"``).
        fits_path: Optional cached local FITS path recorded for provenance.
        jpeg_path: Optional cached local JPEG path recorded for provenance.
        config: Optional :class:`VerificationConfig`.

    Returns:
        :class:`HistoricalCutoutResult` summarizing coverage, per-band SNR, and detection flag.
    """
    cfg = config if config is not None else VerificationConfig()
    arr = np.asarray(cube, dtype=np.float64)
    if arr.ndim == 2:
        planes = arr[np.newaxis, :, :]
        band_names = bands[:1] if bands else ("opt",)
    elif arr.ndim == 3:
        planes = arr
        band_names = bands[: planes.shape[0]]
        if len(band_names) < planes.shape[0]:
            band_names = tuple(
                list(band_names) + [f"b{i}" for i in range(len(band_names), planes.shape[0])]
            )
    else:
        raise ValueError(f"Historical cutout must be 2D or 3D, got shape {arr.shape}")

    _, height, width = planes.shape
    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.5
    yy, xx = np.indices((height, width), dtype=np.float64)
    dist = np.hypot(xx - cx, yy - cy)
    core_mask = dist <= cfg.historical_core_radius_px
    annulus_mask = (dist >= cfg.historical_annulus_inner_px) & (
        dist <= cfg.historical_annulus_outer_px
    )
    if np.count_nonzero(annulus_mask) < 12:
        annulus_mask = dist > max(cfg.historical_core_radius_px + 1.0, min(height, width) * 0.25)

    band_snrs: dict[str, float] = {}
    has_any_signal = False
    for idx, band in enumerate(band_names):
        img = planes[idx]
        finite_mask = np.isfinite(img)
        if np.count_nonzero(finite_mask) < 16:
            continue
        clean_vals = img[finite_mask]
        if float(np.ptp(clean_vals)) <= 0.0:
            continue
        has_any_signal = True

        ann_vals = img[annulus_mask & finite_mask]
        bg_med, bg_sig = _robust_median_and_sigma(ann_vals)
        core_vals = img[core_mask & finite_mask]
        if core_vals.size == 0 or bg_sig <= 0.0:
            continue
        flux = float(np.sum(core_vals - bg_med))
        noise = bg_sig * math.sqrt(float(core_vals.size))
        band_snrs[band] = round(flux / noise, 2)

    if not has_any_signal or not band_snrs:
        return HistoricalCutoutResult(
            layer=layer,
            ra_deg=round(float(ra_deg), 6),
            dec_deg=round(float(dec_deg), 6),
            has_coverage=False,
            bands=band_names,
            band_snrs={},
            peak_snr=None,
            is_detected=False,
            fits_path=fits_path,
            jpeg_path=jpeg_path,
            note="Blank or unavailable historical optical footprint",
        )

    peak_snr = max(band_snrs.values())
    is_detected = peak_snr >= cfg.historical_snr_threshold
    best_band = max(band_snrs, key=lambda b: band_snrs[b])
    note = (
        f"Detected in {layer} ({best_band} SNR={peak_snr:.1f})"
        if is_detected
        else (
            f"No >= {cfg.historical_snr_threshold:.1f}sigma detection "
            f"in {layer} (max={peak_snr:.1f})"
        )
    )
    return HistoricalCutoutResult(
        layer=layer,
        ra_deg=round(float(ra_deg), 6),
        dec_deg=round(float(dec_deg), 6),
        has_coverage=True,
        bands=band_names,
        band_snrs=band_snrs,
        peak_snr=round(peak_snr, 2),
        is_detected=is_detected,
        fits_path=fits_path,
        jpeg_path=jpeg_path,
        note=note,
    )


def synthesize_verification_verdict(
    candidate_id: str,
    ra_deg: float,
    dec_deg: float,
    l3_metrics: L3ForensicMetrics | None = None,
    l2_audit: L2ProvenanceAudit | None = None,
    deep_surveys: DeepSurveyQueryResult | None = None,
    historical_optical: HistoricalCutoutResult | None = None,
    roman_f062_ab_mag: float | None = None,
    n_roman_bands_detected: int = 0,
    config: VerificationConfig | None = None,
) -> CandidateVerificationDossier:
    """Synthesize all four forensic verification pillars into an auditable categorical verdict.

    Artifact falsification strictly takes precedence over astrophysical confirmation:
    1. L2 multi-exposure failure (``n_clean_detections < min_clean_l2_detections``) ->
       ``ARTIFACT_COSMIC_RAY`` if cosmic-ray DQ flags or an L3 ``var_poisson`` spike exist,
       otherwise ``ARTIFACT_SINGLE_EXPOSURE``.
    2. Unrebutted L3 ``var_poisson`` spike -> ``ARTIFACT_COSMIC_RAY``.
    3. Multi-exposure confirmed or multi-band clean Roman source ->
       ``TRANSIENT_OR_MOVER_CANDIDATE`` if brightly detected in optical ``F062`` yet absent in
       covered historical optical imaging and DES/Gaia catalogs; otherwise ``VERIFIED_ASTRO``.
    4. Insufficient evidence -> ``INCONCLUSIVE``.
    """
    cfg = config if config is not None else VerificationConfig()

    l2_checked = l2_audit is not None and (
        l2_audit.n_checked_exposures >= cfg.min_clean_l2_detections
        or (l2_audit.n_checked_exposures >= 1 and l2_audit.n_clean_detections == 0)
    )
    l2_confirmed = l2_audit is not None and l2_audit.is_multi_exposure_confirmed
    l3_var_spike = l3_metrics is not None and l3_metrics.is_variance_spike
    l2_has_cr_dq = l2_audit is not None and any(c.has_cosmic_ray_dq for c in l2_audit.checks)

    verdict: VerificationVerdict
    rationale: str

    if l2_checked and not l2_confirmed:
        assert l2_audit is not None
        if l2_has_cr_dq or l3_var_spike:
            verdict = VerificationVerdict.ARTIFACT_COSMIC_RAY
            rationale = (
                f"Rejected: only {l2_audit.n_clean_detections}/{l2_audit.n_checked_exposures} "
                f"clean L2 detections with cosmic-ray/outlier signature "
                f"(L2 flagged={l2_audit.n_flagged_exposures}, L3 var_spike={l3_var_spike})."
            )
        else:
            verdict = VerificationVerdict.ARTIFACT_SINGLE_EXPOSURE
            rationale = (
                f"Rejected: not repeated across independent L2 dithers "
                f"({l2_audit.n_clean_detections}/{l2_audit.n_checked_exposures} clean detections)."
            )
    elif l3_var_spike and not l2_confirmed:
        assert l3_metrics is not None
        verdict = VerificationVerdict.ARTIFACT_COSMIC_RAY
        rationale = f"Rejected on L3 variance forensics: {l3_metrics.note}."
    elif l2_confirmed or (n_roman_bands_detected >= 2 and not l3_var_spike):
        has_optical_catalog = deep_surveys is not None and any(
            m.survey in {"DES_DR2", "Gaia_DR3"} and m.separation_arcsec <= cfg.cone_radius_arcsec
            for m in deep_surveys.matches
        )
        bright_f062 = (
            roman_f062_ab_mag is not None and roman_f062_ab_mag <= cfg.transient_f062_bright_mag
        )
        absent_in_historical = (
            historical_optical is not None
            and historical_optical.has_coverage
            and not historical_optical.is_detected
        )

        if bright_f062 and absent_in_historical and not has_optical_catalog:
            verdict = VerificationVerdict.TRANSIENT_OR_MOVER_CANDIDATE
            rationale = (
                f"Confirmed in Roman (F062={roman_f062_ab_mag:.2f} mag AB) yet absent in "
                f"{historical_optical.layer} historical optical imaging and DES/Gaia catalogs; "
                "requires human transient/proper-motion follow-up."
            )
        else:
            verdict = VerificationVerdict.VERIFIED_ASTRO
            proof_parts: list[str] = []
            if l2_confirmed and l2_audit is not None:
                proof_parts.append(
                    f"L2 confirmed ({l2_audit.n_clean_detections}/{l2_audit.n_checked_exposures} "
                    f"clean DQ=0 dithers)"
                )
            if n_roman_bands_detected >= 2:
                proof_parts.append(f"{n_roman_bands_detected}-band Roman detection")
            if deep_surveys is not None and deep_surveys.matches:
                best = deep_surveys.matches[0]
                proof_parts.append(
                    f'archive match {best.survey}:{best.object_id} ({best.separation_arcsec:.2f}")'
                )
            elif historical_optical is not None and historical_optical.is_detected:
                proof_parts.append(historical_optical.note)
            else:
                proof_parts.append("no optical archive counterpart (faint/optically dark)")
            rationale = "Verified astrophysical source: " + "; ".join(proof_parts) + "."
    else:
        verdict = VerificationVerdict.INCONCLUSIVE
        rationale = (
            "Insufficient multi-exposure L2 or multi-band Roman evidence to confirm or falsify."
        )

    return CandidateVerificationDossier(
        candidate_id=candidate_id,
        ra_deg=round(float(ra_deg), 6),
        dec_deg=round(float(dec_deg), 6),
        verdict=verdict,
        rationale=rationale,
        l3_metrics=l3_metrics,
        l2_audit=l2_audit,
        deep_surveys=deep_surveys,
        historical_optical=historical_optical,
        roman_f062_ab_mag=(
            round(float(roman_f062_ab_mag), 3) if roman_f062_ab_mag is not None else None
        ),
        n_roman_bands_detected=int(n_roman_bands_detected),
    )


# ---------------------------------------------------------------------------
# Disk & Network I/O Boundary (injectable fetchers/downloaders for unit tests)
# ---------------------------------------------------------------------------


def _default_bytes_fetch(url: str) -> bytes:
    """Fetch raw bytes over HTTPS with an explicit timeout and user-agent header."""
    resp = requests.get(
        url,
        timeout=DEFAULT_HTTP_TIMEOUT,
        headers={"User-Agent": DEFAULT_USER_AGENT},
    )
    resp.raise_for_status()
    return resp.content


def _default_text_fetch(url: str, params: dict[str, str]) -> str:
    """Fetch UTF-8 text over HTTPS with query parameters and timeout."""
    resp = requests.get(
        url,
        params=params,
        timeout=DEFAULT_HTTP_TIMEOUT,
        headers={"User-Agent": DEFAULT_USER_AGENT},
    )
    resp.raise_for_status()
    return resp.text


def _default_file_download(url: str, destination: Path) -> Path:
    """Stream-download a remote file atomically to ``destination``."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".part")
    with requests.get(
        url,
        stream=True,
        timeout=60.0,
        headers={"User-Agent": DEFAULT_USER_AGENT},
    ) as resp:
        resp.raise_for_status()
        with tmp_path.open("wb") as handle:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
    tmp_path.replace(destination)
    return destination


def _extract_attr(obj: Any, name: str, default: Any = None) -> Any:
    """Safely read an attribute or mapping key from a Roman ASDF / DataModel node."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    try:
        return getattr(obj, name)
    except AttributeError:
        try:
            return obj[name]
        except (KeyError, TypeError, IndexError):
            return default


def load_l3_forensic_planes(asdf_path: Path, band: str | None = None) -> L3ForensicPlanes:
    """Load L3 science, ``var_poisson``, ``weight``, ``context``, WCS, and L2 members from ASDF.

    Args:
        asdf_path: Local path to a calibrated Roman Level-3 ``*_coadd.asdf`` mosaic.
        band: Optional filter override (auto-resolved from ``meta.instrument.optical_element``).

    Returns:
        :class:`L3ForensicPlanes` ready for :func:`audit_l3_variance_psf`.

    Raises:
        FileNotFoundError: If ``asdf_path`` does not exist.
        ValueError: If the ASDF file lacks a 2D ``data`` array.
    """
    path = Path(asdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"Roman L3 ASDF file not found: {path}")

    with rdm.open(path) as dm:
        raw_data = _extract_attr(dm, "data")
        if raw_data is None or getattr(raw_data, "ndim", 0) != 2:
            raise ValueError(f"Roman L3 ASDF file lacks 2D data array: {path}")
        data = np.asarray(raw_data, dtype=np.float32)

        raw_vp = _extract_attr(dm, "var_poisson")
        var_poisson = np.asarray(raw_vp, dtype=np.float32) if raw_vp is not None else None

        raw_wht = _extract_attr(dm, "weight")
        weight = np.asarray(raw_wht, dtype=np.float32) if raw_wht is not None else None

        raw_ctx = _extract_attr(dm, "context")
        context = np.asarray(raw_ctx, dtype=np.uint32) if raw_ctx is not None else None

        meta = _extract_attr(dm, "meta")
        instrument = _extract_attr(meta, "instrument")
        optical_element = _extract_attr(instrument, "optical_element")
        resolved_band = (band or str(optical_element or "UNKNOWN")).strip().upper()
        wcs_obj = _extract_attr(meta, "wcs")

        resample = _extract_attr(meta, "resample")
        raw_members = _extract_attr(resample, "members", ())
        members = tuple(str(m) for m in raw_members) if raw_members is not None else ()

    return L3ForensicPlanes(
        band=resolved_band,
        data=data,
        var_poisson=var_poisson,
        weight=weight,
        context=context,
        members=members,
        wcs=wcs_obj,
    )


def _wcs_bounds_from_gwcs(wcs_obj: Any) -> tuple[tuple[float, float], tuple[float, float]]:
    """Extract ``((x_lo, x_hi), (y_lo, y_hi))`` pixel intervals from a ``gwcs`` bounding box."""
    bbox = getattr(wcs_obj, "bounding_box", None)
    if bbox is None:
        return (0.0, 4087.5), (0.0, 4087.5)
    intervals = getattr(bbox, "intervals", None)
    if isinstance(intervals, dict) and "x" in intervals and "y" in intervals:
        ix = intervals["x"]
        iy = intervals["y"]
        return (float(ix.lower), float(ix.upper)), (float(iy.lower), float(iy.upper))
    try:
        raw_tuple = bbox.bounding_box(order="F")
        return (float(raw_tuple[0][0]), float(raw_tuple[0][1])), (
            float(raw_tuple[1][0]),
            float(raw_tuple[1][1]),
        )
    except Exception:  # noqa: BLE001 - safe default for standard 4088x4088 Roman SCA
        return (0.0, 4087.5), (0.0, 4087.5)


def fetch_l2_wcs_metadata(
    program_id: str,
    member_name: str,
    cache_dir: Path | None = None,
    fetcher: BytesFetcher | None = None,
) -> L2WCSMetadata:
    """Download/cache a lightweight ~50 KB ``*_wcs.asdf`` sidecar and parse its ``wcs_l2``.

    Args:
        program_id: Roman program ID string (e.g., ``"1061"``).
        member_name: L2 filename (either ``*_cal.asdf`` or ``*_wcs.asdf``).
        cache_dir: Optional directory for caching downloaded ``*_wcs.asdf`` files.
        fetcher: Optional injectable URL-to-bytes callable for offline testing.

    Returns:
        :class:`L2WCSMetadata` with ``wcs_l2``, detector SCA, start timestamp, and pixel bounds.
    """
    wcs_filename = (
        member_name.replace("_cal.asdf", "_wcs.asdf")
        if member_name.endswith("_cal.asdf")
        else member_name
    )
    fetch_fn = fetcher if fetcher is not None else _default_bytes_fetch

    local_path = (Path(cache_dir) / wcs_filename) if cache_dir is not None else None
    if local_path is not None and local_path.is_file():
        raw_bytes = local_path.read_bytes()
    else:
        url = f"{STSCI_ROMAN_S3_BASE}/roman/public/{str(program_id).strip()}/L2/{wcs_filename}"
        raw_bytes = fetch_fn(url)
        if local_path is not None:
            local_path.parent.mkdir(parents=True, exist_ok=True)
            local_path.write_bytes(raw_bytes)

    with asdf.open(io.BytesIO(raw_bytes)) as af:
        roman_node = _extract_attr(af, "roman", af)
        wcs_l2 = _extract_attr(roman_node, "wcs_l2")
        meta = _extract_attr(roman_node, "meta", {})
        if wcs_l2 is None:
            wcs_l2 = _extract_attr(meta, "wcs")
        if wcs_l2 is None:
            raise ValueError(f"Roman L2 WCS sidecar lacks wcs_l2: {wcs_filename}")

        instrument = _extract_attr(meta, "instrument", {})
        detector = str(_extract_attr(instrument, "detector", "UNKNOWN")).upper()
        exposure = _extract_attr(meta, "exposure", {})
        raw_start = _extract_attr(exposure, "start_time")
        start_time = str(raw_start) if raw_start is not None else None
        x_bounds, y_bounds = _wcs_bounds_from_gwcs(wcs_l2)

    return L2WCSMetadata(
        member_name=member_name,
        detector=detector,
        start_time=start_time,
        wcs_l2=wcs_l2,
        x_bounds=x_bounds,
        y_bounds=y_bounds,
    )


def audit_l2_exposures_for_candidate(
    program_id: str,
    band: str,
    ra_deg: float,
    dec_deg: float,
    contributing_members: list[str] | tuple[str, ...],
    cache_dir: Path,
    max_exposures: int = 4,
    config: VerificationConfig | None = None,
    wcs_fetcher: BytesFetcher | None = None,
    cal_downloader: FileDownloader | None = None,
) -> L2ProvenanceAudit:
    """Verify multi-exposure repeatability and ``dq == 0`` flags on Roman Level-2 exposures.

    First inspects lightweight ``*_wcs.asdf`` sidecars to verify detector pixel bounds, then
    downloads/caches a dither-diverse subset of ``*_cal.asdf`` files into ``cache_dir`` and
    measures local SNR + DQ flags on each exposure.

    Args:
        program_id: Roman program ID string (e.g., ``"1061"``).
        band: Optical filter code (e.g., ``"F213"``).
        ra_deg: Candidate Right Ascension in ICRS degrees.
        dec_deg: Candidate Declination in ICRS degrees.
        contributing_members: Contributing L2 filenames decoded from ``dm.context``.
        cache_dir: Local cache directory shared across candidates in the same skycell.
        max_exposures: Maximum number of diverse L2 ``*_cal.asdf`` exposures to audit.
        config: Optional :class:`VerificationConfig`.
        wcs_fetcher: Optional injectable bytes fetcher for ``*_wcs.asdf`` sidecars.
        cal_downloader: Optional injectable file downloader ``(url, dest) -> Path`` for ``_cal``.

    Returns:
        :class:`L2ProvenanceAudit` summarizing per-exposure checks and repeatability status.
    """
    cfg = config if config is not None else VerificationConfig()
    selected = select_diverse_l2_members(list(contributing_members), max_exposures=max_exposures)
    dest_dir = Path(cache_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    download_fn = cal_downloader if cal_downloader is not None else _default_file_download

    checks: list[L2ExposureCheck] = []
    detectors_seen: list[str] = []

    for member in selected:
        wcs_meta = fetch_l2_wcs_metadata(
            program_id=program_id,
            member_name=member,
            cache_dir=dest_dir,
            fetcher=wcs_fetcher,
        )
        lx, ly = wcs_meta.wcs_l2.world_to_pixel_values(ra_deg, dec_deg)
        lx_f, ly_f = float(lx), float(ly)
        in_x = wcs_meta.x_bounds[0] <= lx_f <= wcs_meta.x_bounds[1]
        in_y = wcs_meta.y_bounds[0] <= ly_f <= wcs_meta.y_bounds[1]
        if not (math.isfinite(lx_f) and math.isfinite(ly_f) and in_x and in_y):
            continue

        cal_path = dest_dir / member
        if not cal_path.is_file():
            cal_url = f"{STSCI_ROMAN_S3_BASE}/roman/public/{str(program_id).strip()}/L2/{member}"
            download_fn(cal_url, cal_path)

        with rdm.open(cal_path) as dm:
            sci = np.asarray(_extract_attr(dm, "data"), dtype=np.float32)
            raw_err = _extract_attr(dm, "err")
            err = np.asarray(raw_err, dtype=np.float32) if raw_err is not None else None
            raw_dq = _extract_attr(dm, "dq")
            dq = np.asarray(raw_dq, dtype=np.uint32) if raw_dq is not None else None

        check = measure_l2_exposure_cutout(
            data=sci,
            err=err,
            dq=dq,
            x_px=lx_f,
            y_px=ly_f,
            member_name=member,
            detector=wcs_meta.detector,
            start_time=wcs_meta.start_time,
            config=cfg,
        )
        if check.in_bounds:
            checks.append(check)
            if wcs_meta.detector not in detectors_seen:
                detectors_seen.append(wcs_meta.detector)

    n_clean = sum(1 for c in checks if c.is_clean_detection)
    n_flagged = sum(1 for c in checks if c.core_dq_mask != 0)
    confirmed = n_clean >= cfg.min_clean_l2_detections
    note = (
        f"Confirmed in {n_clean}/{len(checks)} clean DQ=0 L2 dithers "
        f"(detectors={','.join(detectors_seen) or 'none'})"
        if confirmed
        else f"Only {n_clean}/{len(checks)} clean DQ=0 L2 detections (flagged={n_flagged})"
    )
    return L2ProvenanceAudit(
        band=band.upper(),
        n_total_contributing=len(contributing_members),
        n_checked_exposures=len(checks),
        n_clean_detections=n_clean,
        n_flagged_exposures=n_flagged,
        unique_detectors=tuple(detectors_seen),
        is_multi_exposure_confirmed=confirmed,
        checks=tuple(checks),
        note=note,
    )


def _query_esa_gaia_tap(
    ra_deg: float,
    dec_deg: float,
    radius_arcsec: float,
    text_fetcher: TextFetcher,
) -> list[DeepSurveyMatch]:
    """Query ESA Gaia Archive TAP directly as a fallback when VizieR mirrors fail."""
    radius_deg = radius_arcsec / 3600.0
    adql = (
        "SELECT TOP 5 source_id, ra, dec, phot_g_mean_mag, pmra, pmdec "
        "FROM gaiadr3.gaia_source "
        f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), "
        f"CIRCLE('ICRS', {ra_deg:.8f}, {dec_deg:.8f}, {radius_deg:.8f}))"
    )
    raw = text_fetcher(
        ESA_GAIA_TAP_URL,
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql},
    )
    payload = json.loads(raw)
    target_sky = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    matches: list[DeepSurveyMatch] = []
    for row in payload.get("data", []):
        if len(row) < 6:
            continue
        row_ra = _to_finite_float(row[1])
        row_dec = _to_finite_float(row[2])
        if row_ra is None or row_dec is None:
            continue
        sep = float(
            target_sky.separation(SkyCoord(row_ra * u.deg, row_dec * u.deg)).to(u.arcsec).value
        )
        g_mag = _to_finite_float(row[3])
        pmra = _to_finite_float(row[4])
        pmdec = _to_finite_float(row[5])
        matches.append(
            DeepSurveyMatch(
                survey="Gaia_DR3",
                object_id=str(row[0]).strip(),
                ra_deg=round(row_ra, 6),
                dec_deg=round(row_dec, 6),
                separation_arcsec=round(sep, 3),
                magnitudes={"G": round(g_mag, 3)} if g_mag is not None else {},
                pm_ra_mas_yr=round(pmra, 2) if pmra is not None else None,
                pm_dec_mas_yr=round(pmdec, 2) if pmdec is not None else None,
            )
        )
    matches.sort(key=lambda m: m.separation_arcsec)
    return matches


def query_deep_surveys(
    ra_deg: float,
    dec_deg: float,
    radius_arcsec: float = 2.5,
    surveys: tuple[str, ...] = DEFAULT_DEEP_SURVEYS,
    mirrors: tuple[str, ...] = DEFAULT_VIZIER_MIRRORS,
    fetcher: TextFetcher | None = None,
) -> DeepSurveyQueryResult:
    """Cross-match a sky coordinate across deep optical/NIR/MIR/astrometric surveys.

    Queries VizieR ASU-TSV with automatic mirror fallback (and ESA Gaia Archive TAP fallback
    for ``Gaia_DR3``). Individual survey outages are recorded in ``unavailable_surveys``
    rather than aborting remaining surveys.

    Args:
        ra_deg: Target Right Ascension in ICRS degrees.
        dec_deg: Target Declination in ICRS degrees.
        radius_arcsec: Cone search radius in arcseconds (must be > 0).
        surveys: Tuple of survey keys from ``DEEP_SURVEY_SPECS``.
        mirrors: Ordered VizieR mirror hostnames tried sequentially.
        fetcher: Optional injectable ``(url, params) -> str`` fetcher for offline tests.

    Returns:
        :class:`DeepSurveyQueryResult` containing sorted matches and any outage notices.

    Raises:
        ValueError: If ``radius_arcsec <= 0``, ``surveys`` is empty/invalid, or ``mirrors`` empty.
    """
    if radius_arcsec <= 0.0:
        raise ValueError(f"radius_arcsec must be positive, got {radius_arcsec}.")
    if not surveys:
        raise ValueError("surveys must contain at least one survey name.")
    if not mirrors:
        raise ValueError("mirrors must contain at least one VizieR hostname.")
    for survey_name in surveys:
        if survey_name not in DEEP_SURVEY_SPECS:
            raise ValueError(
                f"Unknown survey {survey_name!r}; expected subset of {sorted(DEEP_SURVEY_SPECS)}."
            )

    text_fn = fetcher if fetcher is not None else _default_text_fetch

    def _query_one_survey(survey_name: str) -> tuple[str, list[DeepSurveyMatch], str | None]:
        spec = DEEP_SURVEY_SPECS[survey_name]
        params = {
            "-source": spec.catalog_id,
            "-c": f"{ra_deg:.6f} {dec_deg:.6f}",
            "-c.rs": f"{radius_arcsec:.3f}",
            "-out": spec.out_columns,
            "-out.add": "_r",
            "-sort": "_r",
            "-out.max": "5",
        }
        last_err: Exception | None = None
        for host in mirrors:
            url = f"https://{host}/viz-bin/asu-tsv"
            try:
                body = text_fn(url, params)
                return (
                    survey_name,
                    parse_vizier_asu_tsv(body, survey_name, ra_deg, dec_deg),
                    None,
                )
            except Exception as exc:  # noqa: BLE001 - intentional mirror fallback
                last_err = exc

        if survey_name == "Gaia_DR3":
            try:
                return (
                    survey_name,
                    _query_esa_gaia_tap(ra_deg, dec_deg, radius_arcsec, text_fn),
                    None,
                )
            except Exception as exc:  # noqa: BLE001 - graceful degradation
                last_err = exc

        return survey_name, [], f"{type(last_err).__name__}: {last_err}"

    all_matches: list[DeepSurveyMatch] = []
    unavailable: dict[str, str] = {}
    max_workers = min(DEFAULT_SURVEY_WORKERS, len(surveys))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for name, rows, err_msg in pool.map(_query_one_survey, surveys):
            if err_msg is not None:
                unavailable[name] = err_msg
            else:
                all_matches.extend(rows)

    all_matches.sort(key=lambda m: m.separation_arcsec)
    return DeepSurveyQueryResult(
        ra_deg=round(float(ra_deg), 6),
        dec_deg=round(float(dec_deg), 6),
        radius_arcsec=float(radius_arcsec),
        matches=tuple(all_matches),
        queried_surveys=tuple(surveys),
        unavailable_surveys=unavailable,
    )


def fetch_legacy_survey_cutout(
    ra_deg: float,
    dec_deg: float,
    size_px: int = DEFAULT_HISTORICAL_SIZE_PX,
    pixscale_arcsec: float = DEFAULT_HISTORICAL_PIXSCALE_ARCSEC,
    layer: str = DEFAULT_HISTORICAL_LAYER,
    cache_dir: Path | None = None,
    include_jpeg: bool = True,
    fetcher: BytesFetcher | None = None,
    config: VerificationConfig | None = None,
) -> HistoricalCutoutResult:
    """Fetch and audit a Legacy Surveys DR10 historical optical FITS cube (and optional JPEG).

    Args:
        ra_deg: Target Right Ascension in ICRS degrees.
        dec_deg: Target Declination in ICRS degrees.
        size_px: Cutout width/height in pixels (must be >= 8).
        pixscale_arcsec: Pixel scale in arcseconds/pixel (default ``0.262`` DECam native).
        layer: Legacy Surveys viewer layer name (default ``"ls-dr10"``).
        cache_dir: Optional directory for caching FITS and JPEG stamps.
        include_jpeg: Whether to also download the RGB JPEG preview stamp.
        fetcher: Optional injectable bytes fetcher for offline testing.
        config: Optional :class:`VerificationConfig`.

    Returns:
        :class:`HistoricalCutoutResult` with historical optical SNR and cached paths.

    Raises:
        ValueError: If ``size_px < 8`` or ``pixscale_arcsec <= 0``.
    """
    if size_px < 8:
        raise ValueError(f"size_px must be >= 8, got {size_px}.")
    if pixscale_arcsec <= 0.0:
        raise ValueError(f"pixscale_arcsec must be positive, got {pixscale_arcsec}.")

    fetch_fn = fetcher if fetcher is not None else _default_bytes_fetch
    query = urllib.parse.urlencode(
        {
            "ra": f"{ra_deg:.6f}",
            "dec": f"{dec_deg:.6f}",
            "layer": layer,
            "pixscale": f"{pixscale_arcsec:.4f}",
            "size": str(size_px),
        }
    )
    fits_url = f"{LEGACY_SURVEY_CUTOUT_BASE}/cutout.fits?{query}"
    jpg_url = f"{LEGACY_SURVEY_CUTOUT_BASE}/cutout.jpg?{query}"

    stem = f"{layer}_{ra_deg:.5f}_{dec_deg:.5f}_{size_px}px".replace("-", "m").replace("+", "p")
    fits_local = (Path(cache_dir) / f"{stem}.fits") if cache_dir is not None else None
    jpg_local = (
        (Path(cache_dir) / f"{stem}.jpg") if (cache_dir is not None and include_jpeg) else None
    )

    try:
        if fits_local is not None and fits_local.is_file():
            raw_fits = fits_local.read_bytes()
        else:
            raw_fits = fetch_fn(fits_url)
            if fits_local is not None:
                fits_local.parent.mkdir(parents=True, exist_ok=True)
                fits_local.write_bytes(raw_fits)

        if include_jpeg and jpg_local is not None and not jpg_local.is_file():
            try:
                jpg_bytes = fetch_fn(jpg_url)
                jpg_local.parent.mkdir(parents=True, exist_ok=True)
                jpg_local.write_bytes(jpg_bytes)
            except Exception:  # noqa: BLE001 - optional preview failure does not block FITS audit
                jpg_local = None

        with fits.open(io.BytesIO(raw_fits)) as hdul:
            hdu = hdul[0]
            if hdu.data is None:
                raise ValueError("Legacy Surveys FITS HDU contains no image data.")
            cube = np.asarray(hdu.data, dtype=np.float64)
            header = hdu.header
            header_bands = tuple(
                str(header[f"BAND{i}"]).strip() for i in range(6) if f"BAND{i}" in header
            )
            if not header_bands and "BANDS" in header:
                header_bands = tuple(str(header["BANDS"]).strip())
            if not header_bands:
                header_bands = ("g", "r", "i", "z")
    except Exception as exc:  # noqa: BLE001 - graceful degradation on outage/corrupt FITS
        return HistoricalCutoutResult(
            layer=layer,
            ra_deg=round(float(ra_deg), 6),
            dec_deg=round(float(dec_deg), 6),
            has_coverage=False,
            bands=(),
            band_snrs={},
            peak_snr=None,
            is_detected=False,
            fits_path=str(fits_local) if (fits_local and fits_local.is_file()) else None,
            jpeg_path=str(jpg_local) if (jpg_local and jpg_local.is_file()) else None,
            note=f"Historical cutout unavailable: {type(exc).__name__}: {exc}",
        )

    return measure_historical_optical_cutout(
        cube=cube,
        ra_deg=ra_deg,
        dec_deg=dec_deg,
        bands=header_bands,
        layer=layer,
        fits_path=str(fits_local) if fits_local is not None else None,
        jpeg_path=str(jpg_local) if (jpg_local is not None and jpg_local.is_file()) else None,
        config=config,
    )


def export_verification_dossier(
    dossiers: list[CandidateVerificationDossier],
    json_path: Path,
    markdown_path: Path | None = None,
    title: str = "Forensic Discovery Verification Dossier",
) -> None:
    """Export candidate verification dossiers to structured JSON and optional Markdown report.

    Args:
        dossiers: Ordered list of :class:`CandidateVerificationDossier` records.
        json_path: Destination JSON file path.
        markdown_path: Optional destination Markdown summary report path.
        title: Report title heading used in the Markdown file.
    """
    json_dest = Path(json_path)
    json_dest.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(item) for item in dossiers]
    json_dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if markdown_path is None:
        return

    md_dest = Path(markdown_path)
    md_dest.parent.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for item in dossiers:
        key = str(item.verdict)
        counts[key] = counts.get(key, 0) + 1

    lines = [
        f"# {title}",
        "",
        f"- **Candidates Audited:** {len(dossiers)}",
    ]
    for verdict_name in (
        VerificationVerdict.VERIFIED_ASTRO,
        VerificationVerdict.TRANSIENT_OR_MOVER_CANDIDATE,
        VerificationVerdict.ARTIFACT_COSMIC_RAY,
        VerificationVerdict.ARTIFACT_SINGLE_EXPOSURE,
        VerificationVerdict.INCONCLUSIVE,
    ):
        if counts.get(str(verdict_name), 0) > 0:
            lines.append(f"- **`{verdict_name}`:** {counts[str(verdict_name)]}")

    lines.extend(
        [
            "",
            "| Candidate | RA (ICRS) | Dec (ICRS) | Verdict | L3 `var_poisson` | "
            "L2 Clean (`DQ=0`) | Deep Archive Match | Historical DR10 | Rationale |",
            "| :--- | ---: | ---: | :--- | ---: | :---: | :--- | :--- | :--- |",
        ]
    )

    for item in dossiers:
        vp_str = (
            f"{item.l3_metrics.var_poisson_ratio:.1f}x"
            if (item.l3_metrics is not None and item.l3_metrics.var_poisson_ratio is not None)
            else "—"
        )
        l2_str = (
            f"{item.l2_audit.n_clean_detections}/{item.l2_audit.n_checked_exposures}"
            if item.l2_audit is not None
            else "—"
        )
        if item.deep_surveys is not None and item.deep_surveys.matches:
            m = item.deep_surveys.matches[0]
            mag_str = ", ".join(f"{k}={v:.2f}" for k, v in list(m.magnitudes.items())[:2])
            arc_str = f'{m.survey}: `{m.object_id}` ({m.separation_arcsec:.2f}"; {mag_str})'
        else:
            arc_str = "None"

        if item.historical_optical is not None and item.historical_optical.has_coverage:
            hist_str = (
                f"Detected (SNR={item.historical_optical.peak_snr:.1f})"
                if item.historical_optical.is_detected
                and item.historical_optical.peak_snr is not None
                else f"Non-det (max SNR={item.historical_optical.peak_snr:.1f})"
                if item.historical_optical.peak_snr is not None
                else "Non-det"
            )
        else:
            hist_str = "No coverage"

        lines.append(
            f"| `{item.candidate_id}` | {item.ra_deg:.5f} | {item.dec_deg:.5f} | "
            f"**`{item.verdict}`** | {vp_str} | {l2_str} | {arc_str} | {hist_str} | "
            f"{item.rationale} |"
        )

    md_dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
