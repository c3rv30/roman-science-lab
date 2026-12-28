"""Scalable multi-skycell Roman L4 transient, supernova, and high-proper-motion discovery hunter."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
import pyarrow.parquet as pq
import requests
from astropy.coordinates import SkyCoord
from astropy.time import Time

from roman_lab.roman_asdf import (
    NJY_PER_UJY,
    STSCI_ROMAN_S3_BASE,
    RomanProductInfo,
    XmlFetcher,
    download_roman_skycell,
    list_roman_s3_products,
)
from roman_lab.sed_photometry import ujy_to_ab_mag
from roman_lab.verification import (
    DEFAULT_HTTP_TIMEOUT,
    DEFAULT_USER_AGENT,
    DEFAULT_VIZIER_MIRRORS,
    BytesFetcher,
    CandidateVerificationDossier,
    FileDownloader,
    TextFetcher,
    VerificationConfig,
    VerificationVerdict,
    audit_l2_exposures_for_candidate,
    audit_l3_variance_psf,
    fetch_legacy_survey_cutout,
    load_l3_forensic_planes,
    query_deep_surveys,
    synthesize_verification_verdict,
)

SKYBOT_CONESEARCH_URL = "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php"
BULK_VIZIER_MAX_ROWS = 5000
BULK_VIZIER_TRUNCATION_WARN = 4900
SOUTHERN_DES_DEC_LIMIT_DEG = -30.0
DEFAULT_EPOCH_ISO = "2026-10-27T00:00:00"
DEFAULT_BASELINE_YEARS = 10.0
DEFAULT_MIN_L2_SHIFT_ARCSEC = 0.25

StatusTextFetcher = Callable[[str, dict[str, str]], tuple[int, str]]


@dataclass(frozen=True)
class _BulkRefSpec:
    """VizieR catalog column mapping for fast per-skycell bulk optical/astrometric queries."""

    name: str
    catalog_id: str
    out_columns: str
    id_column: str
    ra_column: str
    dec_column: str
    mag_columns: tuple[str, ...]
    stellarity_column: str | None = None
    ps1_psf_mag_col: str | None = None
    ps1_kron_mag_col: str | None = None


BULK_REF_SPECS: dict[str, _BulkRefSpec] = {
    "DES_DR2": _BulkRefSpec(
        name="DES_DR2",
        catalog_id="II/371/des_dr2",
        out_columns="DES,RA_ICRS,DE_ICRS,gmag,rmag,imag,zmag,S/Gg",
        id_column="DES",
        ra_column="RA_ICRS",
        dec_column="DE_ICRS",
        mag_columns=("rmag", "imag", "gmag", "zmag"),
        stellarity_column="S/Gg",
    ),
    "PS1_DR1": _BulkRefSpec(
        name="PS1_DR1",
        catalog_id="II/349/ps1",
        out_columns="objID,RAJ2000,DEJ2000,gmag,rmag,imag,iKmag,zmag",
        id_column="objID",
        ra_column="RAJ2000",
        dec_column="DEJ2000",
        mag_columns=("rmag", "imag", "gmag", "zmag"),
        ps1_psf_mag_col="imag",
        ps1_kron_mag_col="iKmag",
    ),
    "Gaia_DR3": _BulkRefSpec(
        name="Gaia_DR3",
        catalog_id="I/355/gaiadr3",
        out_columns="Source,RA_ICRS,DE_ICRS,Gmag,pmRA,pmDE",
        id_column="Source",
        ra_column="RA_ICRS",
        dec_column="DE_ICRS",
        mag_columns=("Gmag",),
    ),
}


class DiscoveryClass(StrEnum):
    """Categorical discovery classification for a differential Roman L4 transient/mover hunter."""

    SUPERNOVA_CANDIDATE = "SUPERNOVA_CANDIDATE"
    HIGH_PM_MOVER_CANDIDATE = "HIGH_PM_MOVER_CANDIDATE"
    ORPHAN_OPTICAL_TRANSIENT = "ORPHAN_OPTICAL_TRANSIENT"
    KNOWN_SOLAR_SYSTEM = "KNOWN_SOLAR_SYSTEM"
    KNOWN_HISTORICAL_SOURCE = "KNOWN_HISTORICAL_SOURCE"
    REJECTED_ARTIFACT = "REJECTED_ARTIFACT"


@dataclass(frozen=True)
class HuntConfig:
    """Quantitative quality, dual-band, bulk cross-match, dipole, and escalation thresholds."""

    min_ab_mag: float = 16.5
    max_ab_mag: float = 22.8
    min_snr: float = 12.0
    min_fwhm_px: float = 0.35
    max_fwhm_px: float = 6.5
    max_ellipticity: float = 0.45
    border_margin_px: float = 64.0
    require_clean_flags: bool = True
    require_compact: bool = True
    require_dual_band: bool = True
    dual_band_match_arcsec: float = 0.35
    historical_match_arcsec: float = 2.0
    dipole_min_arcsec: float = 2.0
    dipole_max_arcsec: float = 12.0
    dipole_vanished_arcsec: float = 1.5
    host_min_arcsec: float = 0.5
    host_max_arcsec: float = 15.0
    skycell_radius_arcmin: float = 3.4
    dr10_demote_snr: float = 4.0
    baseline_years: float = DEFAULT_BASELINE_YEARS
    l2_drift_rate_threshold_arcsec_hr: float = 1.5
    skybot_radius_arcsec: float = 15.0


@dataclass(frozen=True)
class RichL4Source:
    """Calibrated Roman Level-4 Parquet source row with PSF, morphology, and quality flags."""

    label: int
    ra_deg: float
    dec_deg: float
    x_px: float
    y_px: float
    flux_ujy: float | None
    flux_err_ujy: float | None
    snr: float | None
    ab_mag: float | None
    fwhm_px: float | None
    ellipticity: float | None
    is_extended: bool | None
    warning_flags: int
    image_flags: int


@dataclass(frozen=True)
class DualBandL4Pair:
    """Optical (``F062``) and near-infrared (``F158``) co-detected Roman L4 source pair."""

    f062: RichL4Source
    f158: RichL4Source | None
    sep_arcsec: float | None
    color_f062_f158: float | None


@dataclass(frozen=True)
class ReferenceCatalogSource:
    """Standardized historical optical or Gaia reference catalog entry for bulk skycell matching."""

    survey: str
    object_id: str
    ra_deg: float
    dec_deg: float
    mag_opt: float | None
    stellarity: float | None
    is_extended: bool


@dataclass(frozen=True)
class SkyBotMatch:
    """Known Solar System minor body returned by the IMCCE SkyBoT cone search service."""

    name: str
    object_class: str
    separation_arcsec: float
    vmag: float | None = None


@dataclass(frozen=True)
class L2DriftResult:
    """Inter-exposure astrometric motion diagnostic measured across timestamped Roman L2 frames."""

    n_epochs: int
    baseline_hours: float
    total_shift_arcsec: float
    rate_arcsec_per_hr: float
    is_monotonic: bool
    is_moving_in_l2: bool


@dataclass(frozen=True)
class TransientCandidate:
    """Differential Roman 2026 discovery candidate with host, dipole, SkyBoT, and Phase 7 data."""

    candidate_id: str
    discovery_class: DiscoveryClass
    program_id: str
    skycell: str
    ra_deg: float
    dec_deg: float
    x_px: float
    y_px: float
    f062_mag: float | None
    f158_mag: float | None
    color_f062_f158: float | None
    f062_snr: float | None
    f062_fwhm_px: float | None
    nearest_ref_arcsec: float | None
    host_match: ReferenceCatalogSource | None = None
    host_sep_arcsec: float | None = None
    dipole_partner: ReferenceCatalogSource | None = None
    dipole_sep_arcsec: float | None = None
    implied_pm_arcsec_yr: float | None = None
    skybot_match: SkyBotMatch | None = None
    l2_drift: L2DriftResult | None = None
    forensic_dossier: CandidateVerificationDossier | None = None
    l4_product_key: str | None = None
    note: str = ""


@dataclass(frozen=True)
class SkycellHuntSummary:
    """Per-skycell funnel statistics and surviving differential candidates."""

    program_id: str
    skycell: str
    ra_center: float
    dec_center: float
    n_f062_total: int
    n_compact_clean: int
    n_dual_band: int
    n_ref_sources: int
    n_orphans: int
    candidates: tuple[TransientCandidate, ...]
    unavailable_surveys: dict[str, str]
    ref_truncated: bool = False


def _to_finite_float(value: Any) -> float | None:
    """Parse a scalar value into a finite Python ``float`` or ``None``."""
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


def _to_int_flag(value: Any) -> int:
    """Convert a nullable Parquet flag field to an integer bitmask."""
    if value is None:
        return 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


# ---------------------------------------------------------------------------
# Pure Numerical & Classification Core (zero network/disk I/O)
# ---------------------------------------------------------------------------


def filter_compact_l4_sources(
    sources: Sequence[RichL4Source],
    config: HuntConfig | None = None,
    image_shape: tuple[int, int] = (5000, 5000),
) -> list[RichL4Source]:
    """Filter Roman L4 sources down to clean, bright, interior, compact point-like candidates.

    Args:
        sources: Sequence of :class:`RichL4Source` entries loaded from an ``F062`` Parquet table.
        config: Optional :class:`HuntConfig` specifying magnitude, SNR, shape, and flag cuts.
        image_shape: Skycell ``(height, width)`` pixel bounds for interior border exclusion.

    Returns:
        List of :class:`RichL4Source` objects passing all quality and compactness criteria.
    """
    cfg = config if config is not None else HuntConfig()
    height, width = int(image_shape[0]), int(image_shape[1])
    margin = cfg.border_margin_px

    kept: list[RichL4Source] = []
    for src in sources:
        if not (math.isfinite(src.ra_deg) and math.isfinite(src.dec_deg)):
            continue
        if not (margin <= src.x_px < (width - margin) and margin <= src.y_px < (height - margin)):
            continue
        if src.ab_mag is None or not (cfg.min_ab_mag <= src.ab_mag <= cfg.max_ab_mag):
            continue
        if src.snr is not None and src.snr < cfg.min_snr:
            continue
        if cfg.require_clean_flags and (
            src.warning_flags != 0 or src.image_flags != 0 or src.flux_ujy is None
        ):
            continue
        if cfg.require_compact:
            if src.is_extended is True:
                continue
            if src.fwhm_px is not None and (
                src.fwhm_px < cfg.min_fwhm_px or src.fwhm_px > cfg.max_fwhm_px
            ):
                continue
            if src.ellipticity is not None and src.ellipticity > cfg.max_ellipticity:
                continue
        kept.append(src)
    return kept


def match_dual_band_l4_sources(
    f062_sources: Sequence[RichL4Source],
    f158_sources: Sequence[RichL4Source],
    config: HuntConfig | None = None,
) -> list[DualBandL4Pair]:
    """Cross-match optical ``F062`` candidates against near-IR ``F158`` L4 sources via KD-tree.

    Requiring ``F062 ↔ F158`` spatial coincidence within ``dual_band_match_arcsec`` locally
    eliminates single-band cosmic rays, hot pixels, and transient glitches before network queries.

    Args:
        f062_sources: Filtered optical ``F062`` :class:`RichL4Source` list.
        f158_sources: Full near-infrared ``F158`` :class:`RichL4Source` list for the same skycell.
        config: Optional :class:`HuntConfig`.

    Returns:
        List of :class:`DualBandL4Pair` objects with ``F062 - F158`` colors.
    """
    cfg = config if config is not None else HuntConfig()
    if cfg.dual_band_match_arcsec <= 0.0:
        raise ValueError(
            f"dual_band_match_arcsec must be positive, got {cfg.dual_band_match_arcsec}."
        )
    if not f062_sources:
        return []
    if not f158_sources:
        if cfg.require_dual_band:
            return []
        return [
            DualBandL4Pair(f062=s, f158=None, sep_arcsec=None, color_f062_f158=None)
            for s in f062_sources
        ]

    q_sky = SkyCoord(
        ra=[s.ra_deg for s in f062_sources] * u.deg,
        dec=[s.dec_deg for s in f062_sources] * u.deg,
        frame="icrs",
    )
    r_sky = SkyCoord(
        ra=[s.ra_deg for s in f158_sources] * u.deg,
        dec=[s.dec_deg for s in f158_sources] * u.deg,
        frame="icrs",
    )
    match_idx, sep2d, _ = q_sky.match_to_catalog_sky(r_sky)
    seps = sep2d.to(u.arcsec).value

    pairs: list[DualBandL4Pair] = []
    for src_opt, idx, sep_val in zip(f062_sources, match_idx, seps, strict=True):
        sep_f = float(sep_val)
        if sep_f <= cfg.dual_band_match_arcsec:
            src_ir = f158_sources[int(idx)]
            color = (
                round(src_opt.ab_mag - src_ir.ab_mag, 3)
                if (src_opt.ab_mag is not None and src_ir.ab_mag is not None)
                else None
            )
            pairs.append(
                DualBandL4Pair(
                    f062=src_opt,
                    f158=src_ir,
                    sep_arcsec=round(sep_f, 4),
                    color_f062_f158=color,
                )
            )
        elif not cfg.require_dual_band:
            pairs.append(
                DualBandL4Pair(
                    f062=src_opt,
                    f158=None,
                    sep_arcsec=None,
                    color_f062_f158=None,
                )
            )
    return pairs


def parse_bulk_reference_tsv(
    tsv_text: str,
    survey_name: str,
) -> list[ReferenceCatalogSource]:
    """Parse a bulk skycell VizieR ASU-TSV table into :class:`ReferenceCatalogSource` objects.

    Args:
        tsv_text: Raw TSV body returned by VizieR ASU-TSV.
        survey_name: Key in ``BULK_REF_SPECS`` (``"DES_DR2"``, ``"PS1_DR1"``, or ``"Gaia_DR3"``).

    Returns:
        List of parsed :class:`ReferenceCatalogSource` records with finite sky coordinates.

    Raises:
        ValueError: If ``survey_name`` is unknown.
    """
    if survey_name not in BULK_REF_SPECS:
        raise ValueError(
            f"Unknown bulk survey {survey_name!r}; expected one of {sorted(BULK_REF_SPECS)}."
        )
    spec = BULK_REF_SPECS[survey_name]
    lines = [ln for ln in tsv_text.splitlines() if ln.strip() and not ln.startswith("#")]
    if len(lines) < 4:
        return []

    headers = [col.strip() for col in lines[0].split("\t")]
    col_idx = {name: i for i, name in enumerate(headers)}
    if spec.ra_column not in col_idx or spec.dec_column not in col_idx:
        return []

    results: list[ReferenceCatalogSource] = []
    for row_line in lines[3:]:
        cells = row_line.split("\t")

        def _cell(col_name: str | None, _cells: list[str] = cells) -> str | None:
            if col_name is None or col_name not in col_idx:
                return None
            idx = col_idx[col_name]
            return _cells[idx].strip() if idx < len(_cells) else None

        ra_val = _to_finite_float(_cell(spec.ra_column))
        dec_val = _to_finite_float(_cell(spec.dec_column))
        if ra_val is None or dec_val is None:
            continue

        obj_id = _cell(spec.id_column) or f"{survey_name}@{ra_val:.5f},{dec_val:.5f}"
        mag_opt: float | None = None
        for mcol in spec.mag_columns:
            parsed_mag = _to_finite_float(_cell(mcol))
            if parsed_mag is not None:
                mag_opt = round(parsed_mag, 3)
                break

        stellarity = _to_finite_float(_cell(spec.stellarity_column))
        if survey_name == "Gaia_DR3":
            is_ext = False
        elif stellarity is not None:
            is_ext = stellarity < 0.5
        elif spec.ps1_psf_mag_col and spec.ps1_kron_mag_col:
            ipsf = _to_finite_float(_cell(spec.ps1_psf_mag_col))
            ikron = _to_finite_float(_cell(spec.ps1_kron_mag_col))
            # Standard Pan-STARRS star/galaxy separation: (i_PSF - i_Kron) > 0.05 -> galaxy.
            is_ext = (ipsf - ikron) > 0.05 if (ipsf is not None and ikron is not None) else False
        else:
            is_ext = False

        results.append(
            ReferenceCatalogSource(
                survey=survey_name,
                object_id=obj_id,
                ra_deg=round(ra_val, 6),
                dec_deg=round(dec_val, 6),
                mag_opt=mag_opt,
                stellarity=round(stellarity, 3) if stellarity is not None else None,
                is_extended=is_ext,
            )
        )
    return results


def parse_skybot_response(text: str) -> list[SkyBotMatch]:
    """Parse an IMCCE SkyBoT pipe-delimited plain-text cone-search response."""
    cleaned = text.strip()
    if not cleaned or "No solar system object" in cleaned:
        return []

    matches: list[SkyBotMatch] = []
    for line in cleaned.splitlines():
        row = line.strip()
        if not row or row.startswith("#") or row.lower().startswith("num"):
            continue
        parts = [p.strip() for p in row.split("|")]
        if len(parts) < 6:
            continue
        name = parts[1] if len(parts) > 1 and parts[1] else parts[0]
        obj_class = parts[4] if len(parts) > 4 and parts[4] else "Asteroid"
        vmag = _to_finite_float(parts[5]) if len(parts) > 5 else None
        # SkyBoT basic output places angular separation (arcsec) in column 7 when present.
        sep = _to_finite_float(parts[7]) if len(parts) > 7 else _to_finite_float(parts[6])
        matches.append(
            SkyBotMatch(
                name=name,
                object_class=obj_class,
                separation_arcsec=round(sep, 3) if sep is not None else 0.0,
                vmag=round(vmag, 2) if vmag is not None else None,
            )
        )
    matches.sort(key=lambda m: m.separation_arcsec)
    return matches


def measure_l2_astrometric_drift(
    timestamps_iso: Sequence[str],
    ra_decs_deg: Sequence[tuple[float, float]],
    threshold_arcsec_hr: float = 1.5,
    min_shift_arcsec: float = DEFAULT_MIN_L2_SHIFT_ARCSEC,
) -> L2DriftResult:
    """Measure inter-exposure astrometric drift across timestamped Roman Level-2 detections.

    Args:
        timestamps_iso: ISO-8601 observation timestamps for each clean L2 exposure.
        ra_decs_deg: Matching ``(ra_deg, dec_deg)`` measured centroid coordinates.
        threshold_arcsec_hr: Minimum angular motion rate (arcsec/hr) to flag a Solar System mover.
        min_shift_arcsec: Minimum cumulative sky displacement (arcsec) to reject centroid noise.

    Returns:
        :class:`L2DriftResult` reporting baseline duration, total shift, rate, and mover flag.

    Raises:
        ValueError: If sequence lengths mismatch.
    """
    if len(timestamps_iso) != len(ra_decs_deg):
        raise ValueError("timestamps_iso and ra_decs_deg must have equal length.")
    if len(timestamps_iso) < 2:
        return L2DriftResult(
            n_epochs=len(timestamps_iso),
            baseline_hours=0.0,
            total_shift_arcsec=0.0,
            rate_arcsec_per_hr=0.0,
            is_monotonic=False,
            is_moving_in_l2=False,
        )

    times = Time(list(timestamps_iso), format="isot", scale="utc")
    order = np.argsort(times.mjd)
    mjds = times.mjd[order]
    ordered_coords = [ra_decs_deg[int(i)] for i in order]
    sky = SkyCoord(
        ra=[c[0] for c in ordered_coords] * u.deg,
        dec=[c[1] for c in ordered_coords] * u.deg,
        frame="icrs",
    )

    baseline_hours = float((mjds[-1] - mjds[0]) * 24.0)
    total_shift = float(sky[0].separation(sky[-1]).to(u.arcsec).value)
    rate = (total_shift / baseline_hours) if baseline_hours > 1e-6 else 0.0

    # Verify progressive displacement along the trajectory so random jitter is not misclassified.
    dists_from_start = [float(sky[0].separation(s).to(u.arcsec).value) for s in sky]
    is_monotonic = all(
        dists_from_start[i + 1] >= dists_from_start[i] - 0.05
        for i in range(len(dists_from_start) - 1)
    )
    is_moving = (
        baseline_hours > 0.0
        and total_shift >= min_shift_arcsec
        and rate >= threshold_arcsec_hr
        and is_monotonic
    )
    return L2DriftResult(
        n_epochs=len(timestamps_iso),
        baseline_hours=round(baseline_hours, 4),
        total_shift_arcsec=round(total_shift, 4),
        rate_arcsec_per_hr=round(rate, 3),
        is_monotonic=is_monotonic,
        is_moving_in_l2=is_moving,
    )


def classify_skycell_orphans(
    program_id: str,
    skycell: str,
    pairs: Sequence[DualBandL4Pair],
    all_roman_sources: Sequence[RichL4Source],
    ref_sources: Sequence[ReferenceCatalogSource],
    config: HuntConfig | None = None,
) -> list[TransientCandidate]:
    """Identify Roman 2026 orphans absent in historical catalogs and classify SN/mover signatures.

    Args:
        program_id: Roman program ID string.
        skycell: Roman skycell identifier string.
        pairs: Filtered dual-band (or single-band) Roman L4 candidates.
        all_roman_sources: Full Roman L4 catalog for checking whether a nearby historical star
            vanished from its ~2015 position (blink-dipole proper-motion test).
        ref_sources: Bulk historical optical + Gaia reference catalog covering the skycell.
        config: Optional :class:`HuntConfig`.

    Returns:
        List of classified :class:`TransientCandidate` orphans sorted by bright ``f062_mag``.
    """
    cfg = config if config is not None else HuntConfig()
    if not pairs:
        return []

    pair_sky = SkyCoord(
        ra=[p.f062.ra_deg for p in pairs] * u.deg,
        dec=[p.f062.dec_deg for p in pairs] * u.deg,
        frame="icrs",
    )

    if ref_sources:
        ref_sky = SkyCoord(
            ra=[r.ra_deg for r in ref_sources] * u.deg,
            dec=[r.dec_deg for r in ref_sources] * u.deg,
            frame="icrs",
        )
        _, nearest_sep2d, _ = pair_sky.match_to_catalog_sky(ref_sky)
        nearest_ref_seps = nearest_sep2d.to(u.arcsec).value
    else:
        ref_sky = None
        nearest_ref_seps = np.full(len(pairs), np.inf, dtype=np.float64)

    all_roman_sky = (
        SkyCoord(
            ra=[s.ra_deg for s in all_roman_sources] * u.deg,
            dec=[s.dec_deg for s in all_roman_sources] * u.deg,
            frame="icrs",
        )
        if all_roman_sources
        else None
    )

    # Pre-check which historical point sources vanished from the Roman 2026 L4 catalog.
    ref_vanished: np.ndarray | None = None
    if ref_sky is not None and all_roman_sky is not None:
        _, ref_to_roman_sep, _ = ref_sky.match_to_catalog_sky(all_roman_sky)
        ref_vanished = ref_to_roman_sep.to(u.arcsec).value > cfg.dipole_vanished_arcsec

    orphans: list[TransientCandidate] = []
    search_radius = max(cfg.dipole_max_arcsec, cfg.host_max_arcsec)

    for idx, pair in enumerate(pairs):
        near_sep = float(nearest_ref_seps[idx])
        if near_sep <= cfg.historical_match_arcsec:
            continue

        opt = pair.f062
        ir = pair.f158
        cand_sky = pair_sky[idx]

        dipole_partner: ReferenceCatalogSource | None = None
        dipole_sep: float | None = None
        host_match: ReferenceCatalogSource | None = None
        host_sep: float | None = None

        if ref_sky is not None:
            seps_all = cand_sky.separation(ref_sky).to(u.arcsec).value
            nearby_idx = np.flatnonzero(seps_all <= search_radius)

            # 1) Check for vanished historical point source -> 10-year blink-dipole mover.
            best_dip_sep = math.inf
            best_host_sep = math.inf
            for r_i in nearby_idx:
                r_src = ref_sources[int(r_i)]
                sep_i = float(seps_all[int(r_i)])
                if (
                    not r_src.is_extended
                    and cfg.dipole_min_arcsec <= sep_i <= cfg.dipole_max_arcsec
                    and ref_vanished is not None
                    and bool(ref_vanished[int(r_i)])
                    and sep_i < best_dip_sep
                ):
                    best_dip_sep = sep_i
                    dipole_partner = r_src
                    dipole_sep = round(sep_i, 3)

                if (
                    r_src.is_extended
                    and cfg.host_min_arcsec <= sep_i <= cfg.host_max_arcsec
                    and sep_i < best_host_sep
                ):
                    best_host_sep = sep_i
                    host_match = r_src
                    host_sep = round(sep_i, 3)

        implied_pm: float | None = None
        if dipole_partner is not None and dipole_sep is not None:
            d_class = DiscoveryClass.HIGH_PM_MOVER_CANDIDATE
            implied_pm = round(dipole_sep / max(cfg.baseline_years, 0.1), 3)
            note = (
                f"Blink dipole: vanished {dipole_partner.survey} point source "
                f'{dipole_partner.object_id} at {dipole_sep:.2f}" (~{implied_pm:.2f}"/yr)'
            )
        elif host_match is not None and host_sep is not None:
            d_class = DiscoveryClass.SUPERNOVA_CANDIDATE
            note = (
                f'Compact Roman optical/NIR orphan offset {host_sep:.2f}" from '
                f"{host_match.survey} galaxy {host_match.object_id}"
            )
        else:
            d_class = DiscoveryClass.ORPHAN_OPTICAL_TRANSIENT
            note = "Isolated compact Roman optical/NIR orphan absent in bulk reference catalogs"

        cand_id = f"P{program_id}_{skycell}_L{opt.label}"
        orphans.append(
            TransientCandidate(
                candidate_id=cand_id,
                discovery_class=d_class,
                program_id=str(program_id),
                skycell=str(skycell),
                ra_deg=round(opt.ra_deg, 6),
                dec_deg=round(opt.dec_deg, 6),
                x_px=round(opt.x_px, 2),
                y_px=round(opt.y_px, 2),
                f062_mag=round(opt.ab_mag, 3) if opt.ab_mag is not None else None,
                f158_mag=round(ir.ab_mag, 3)
                if (ir is not None and ir.ab_mag is not None)
                else None,
                color_f062_f158=pair.color_f062_f158,
                f062_snr=round(opt.snr, 1) if opt.snr is not None else None,
                f062_fwhm_px=round(opt.fwhm_px, 2) if opt.fwhm_px is not None else None,
                nearest_ref_arcsec=round(near_sep, 2) if math.isfinite(near_sep) else None,
                host_match=host_match,
                host_sep_arcsec=host_sep,
                dipole_partner=dipole_partner,
                dipole_sep_arcsec=dipole_sep,
                implied_pm_arcsec_yr=implied_pm,
                note=note,
            )
        )

    orphans.sort(key=lambda c: c.f062_mag if c.f062_mag is not None else 99.0)
    return orphans


# ---------------------------------------------------------------------------
# Disk & Network I/O Boundary (injectable fetchers/downloaders for unit tests)
# ---------------------------------------------------------------------------


def _default_text_fetch(url: str, params: dict[str, str]) -> str:
    resp = requests.get(
        url,
        params=params,
        timeout=DEFAULT_HTTP_TIMEOUT + 4.0,
        headers={"User-Agent": DEFAULT_USER_AGENT},
    )
    resp.raise_for_status()
    return resp.text


def _default_status_text_fetch(url: str, params: dict[str, str]) -> tuple[int, str]:
    resp = requests.get(
        url,
        params=params,
        timeout=DEFAULT_HTTP_TIMEOUT,
        headers={"User-Agent": DEFAULT_USER_AGENT},
    )
    return int(resp.status_code), resp.text


def _default_file_download(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".part")
    with requests.get(
        url,
        stream=True,
        timeout=45.0,
        headers={"User-Agent": DEFAULT_USER_AGENT},
    ) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as handle:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
    tmp.replace(destination)
    return destination


def load_rich_roman_l4_parquet(
    parquet_path: Path,
    flux_column: str = "aper04_flux",
) -> list[RichL4Source]:
    """Load an official STScI Roman L4 Parquet catalog including quality, SNR, and shape columns.

    Gracefully handles both full 80-column ``romancal 1.2.0`` tables and minimal synthetic
    schemas missing optional flag or morphology columns.

    Args:
        parquet_path: Local path to a Roman L4 ``*_cat.parquet`` file.
        flux_column: Flux column in nanojanskys (default ``"aper04_flux"``).

    Returns:
        List of :class:`RichL4Source` records with finite sky coordinates.

    Raises:
        FileNotFoundError: If ``parquet_path`` does not exist.
        ValueError: If required columns (``ra``, ``dec``, ``x_centroid``, ``y_centroid``)
            are missing.
    """
    path = Path(parquet_path)
    if not path.is_file():
        raise FileNotFoundError(f"Roman L4 Parquet catalog not found: {path}")

    schema_cols = set(pq.read_schema(path).names)
    required = {"ra", "dec", "x_centroid", "y_centroid"}
    missing = sorted(required - schema_cols)
    if missing:
        raise ValueError(f"Roman L4 Parquet missing required columns {missing}: {path}")

    err_column = f"{flux_column}_err"
    wanted_cols = [
        c
        for c in (
            "label",
            "ra",
            "dec",
            "x_centroid",
            "y_centroid",
            flux_column,
            err_column,
            "kron_abmag",
            "fwhm",
            "ellipticity",
            "is_extended",
            "warning_flags",
            "image_flags",
        )
        if c in schema_cols
    ]
    table = pq.read_table(path, columns=wanted_cols)
    n_rows = table.num_rows
    present = set(table.column_names)

    def _col(name: str, default: Any = None) -> list[Any]:
        return table[name].to_pylist() if name in present else [default] * n_rows

    labels = _col("label")
    ras = _col("ra")
    decs = _col("dec")
    xs = _col("x_centroid")
    ys = _col("y_centroid")
    fluxes = _col(flux_column)
    errs = _col(err_column)
    kron_mags = _col("kron_abmag")
    fwhms = _col("fwhm")
    ellips = _col("ellipticity")
    ext_flags = _col("is_extended")
    warn_flags = _col("warning_flags", 0)
    img_flags = _col("image_flags", 0)

    sources: list[RichL4Source] = []
    for i in range(n_rows):
        ra_v = _to_finite_float(ras[i])
        dec_v = _to_finite_float(decs[i])
        x_v = _to_finite_float(xs[i])
        y_v = _to_finite_float(ys[i])
        if ra_v is None or dec_v is None or x_v is None or y_v is None:
            continue

        raw_njy = _to_finite_float(fluxes[i])
        err_njy = _to_finite_float(errs[i])
        flux_ujy = (raw_njy / NJY_PER_UJY) if raw_njy is not None else None
        err_ujy = (err_njy / NJY_PER_UJY) if (err_njy is not None and err_njy > 0.0) else None
        snr = (flux_ujy / err_ujy) if (flux_ujy is not None and err_ujy is not None) else None

        # Prefer calibrated aperture AB mag (matches point-source flux cleanly), fallback kron.
        ab_mag = ujy_to_ab_mag(flux_ujy) if (flux_ujy is not None and flux_ujy > 0.0) else None
        if ab_mag is None:
            ab_mag = _to_finite_float(kron_mags[i])

        sources.append(
            RichL4Source(
                label=int(labels[i]) if labels[i] is not None else (i + 1),
                ra_deg=ra_v,
                dec_deg=dec_v,
                x_px=x_v,
                y_px=y_v,
                flux_ujy=flux_ujy,
                flux_err_ujy=err_ujy,
                snr=snr,
                ab_mag=ab_mag,
                fwhm_px=_to_finite_float(fwhms[i]),
                ellipticity=_to_finite_float(ellips[i]),
                is_extended=bool(ext_flags[i]) if ext_flags[i] is not None else None,
                warning_flags=_to_int_flag(warn_flags[i]),
                image_flags=_to_int_flag(img_flags[i]),
            )
        )
    return sources


def discover_paired_l4_skycells(
    program_id: str,
    primary_band: str = "F062",
    secondary_band: str = "F158",
    max_skycells: int | None = None,
    fetcher: XmlFetcher | None = None,
) -> list[tuple[str, RomanProductInfo, RomanProductInfo]]:
    """Enumerate Roman skycells that possess both ``primary_band`` and ``secondary_band`` catalogs.

    Sorted descending by ``primary_band`` Parquet file size (richest skycells first).
    """
    p_band = primary_band.strip().upper()
    s_band = secondary_band.strip().upper()
    products = list_roman_s3_products(program_id, level="L4", fetcher=fetcher)

    primary_map: dict[str, RomanProductInfo] = {}
    secondary_map: dict[str, RomanProductInfo] = {}
    for prod in products:
        if not prod.skycell or prod.product_suffix != "cat" or not prod.key.endswith(".parquet"):
            continue
        if prod.band == p_band:
            prev = primary_map.get(prod.skycell)
            if prev is None or prod.size_bytes > prev.size_bytes:
                primary_map[prod.skycell] = prod
        elif prod.band == s_band:
            prev = secondary_map.get(prod.skycell)
            if prev is None or prod.size_bytes > prev.size_bytes:
                secondary_map[prod.skycell] = prod

    paired = [(sc, primary_map[sc], secondary_map[sc]) for sc in primary_map if sc in secondary_map]
    paired.sort(key=lambda item: (-item[1].size_bytes, item[0]))
    if max_skycells is not None:
        return paired[: max(0, int(max_skycells))]
    return paired


def fetch_bulk_skycell_reference(
    ra_center: float,
    dec_center: float,
    radius_arcmin: float = 3.4,
    mirrors: tuple[str, ...] = DEFAULT_VIZIER_MIRRORS,
    fetcher: TextFetcher | None = None,
) -> tuple[list[ReferenceCatalogSource], dict[str, str], bool]:
    """Fetch bulk historical optical (DES DR2 or Pan-STARRS DR1) + Gaia DR3 catalog for a skycell.

    Automatically picks ``DES_DR2`` for ``dec_center < -30 deg`` and ``PS1_DR1`` for
    ``dec_center >= -30 deg``, always paired with ``Gaia_DR3``.

    Returns:
        Tuple ``(reference_sources, unavailable_surveys, truncated_warning)``.

    Raises:
        ValueError: If ``radius_arcmin <= 0`` or ``mirrors`` is empty.
    """
    if radius_arcmin <= 0.0:
        raise ValueError(f"radius_arcmin must be positive, got {radius_arcmin}.")
    if not mirrors:
        raise ValueError("mirrors must contain at least one VizieR hostname.")

    optical_survey = "DES_DR2" if dec_center < SOUTHERN_DES_DEC_LIMIT_DEG else "PS1_DR1"
    surveys = (optical_survey, "Gaia_DR3")
    text_fn = fetcher if fetcher is not None else _default_text_fetch

    def _fetch_one(survey_name: str) -> tuple[str, list[ReferenceCatalogSource], str | None]:
        spec = BULK_REF_SPECS[survey_name]
        params = {
            "-source": spec.catalog_id,
            "-c": f"{ra_center:.6f} {dec_center:.6f}",
            "-c.rm": f"{radius_arcmin:.3f}",
            "-out": spec.out_columns,
            "-out.max": str(BULK_VIZIER_MAX_ROWS),
        }
        last_err: Exception | None = None
        for host in mirrors:
            url = f"https://{host}/viz-bin/asu-tsv"
            try:
                body = text_fn(url, params)
                return survey_name, parse_bulk_reference_tsv(body, survey_name), None
            except Exception as exc:  # noqa: BLE001 - mirror fallback
                last_err = exc
        return survey_name, [], f"{type(last_err).__name__}: {last_err}"

    all_refs: list[ReferenceCatalogSource] = []
    unavailable: dict[str, str] = {}
    truncated = False
    with ThreadPoolExecutor(max_workers=2) as pool:
        for name, rows, err_msg in pool.map(_fetch_one, surveys):
            if err_msg is not None:
                unavailable[name] = err_msg
            else:
                if len(rows) >= BULK_VIZIER_TRUNCATION_WARN:
                    truncated = True
                all_refs.extend(rows)

    return all_refs, unavailable, truncated


def query_skybot_cone(
    ra_deg: float,
    dec_deg: float,
    epoch_iso: str = DEFAULT_EPOCH_ISO,
    radius_arcsec: float = 15.0,
    fetcher: StatusTextFetcher | None = None,
) -> list[SkyBotMatch]:
    """Query IMCCE SkyBoT for known Solar System asteroids near ``(ra_deg, dec_deg)`` at ``epoch``.

    Handles HTTP ``204 No Content`` (zero known asteroids) and network timeouts cleanly without
    raising exceptions.
    """
    if radius_arcsec <= 0.0:
        raise ValueError(f"radius_arcsec must be positive, got {radius_arcsec}.")
    fetch_fn = fetcher if fetcher is not None else _default_status_text_fetch
    radius_deg = max(radius_arcsec / 3600.0, 0.003)
    params = {
        "-ep": epoch_iso,
        "-ra": f"{ra_deg:.6f}",
        "-dec": f"{dec_deg:.6f}",
        "-rd": f"{radius_deg:.5f}",
        "-mime": "text",
        "-output": "basic",
    }
    try:
        status, body = fetch_fn(SKYBOT_CONESEARCH_URL, params)
    except Exception:  # noqa: BLE001 - graceful degradation when SkyBoT is unreachable
        return []
    if status == 204 or status >= 400:
        return []
    return [m for m in parse_skybot_response(body) if m.separation_arcsec <= radius_arcsec]


def hunt_skycell_transients(
    program_id: str,
    skycell: str,
    f062_product: RomanProductInfo,
    f158_product: RomanProductInfo,
    cache_dir: Path,
    config: HuntConfig | None = None,
    downloader: FileDownloader | None = None,
    ref_fetcher: TextFetcher | None = None,
) -> SkycellHuntSummary:
    """Download/cache a paired ``F062 + F158`` skycell and run bulk differential orphan hunting."""
    cfg = config if config is not None else HuntConfig()
    dest_dir = Path(cache_dir) / f"pid_{program_id}"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dl_fn = downloader if downloader is not None else _default_file_download

    f062_path = dest_dir / Path(f062_product.key).name
    f158_path = dest_dir / Path(f158_product.key).name
    if not f062_path.is_file():
        dl_fn(f062_product.url, f062_path)
    if not f158_path.is_file():
        dl_fn(f158_product.url, f158_path)

    f062_all = load_rich_roman_l4_parquet(f062_path)
    f158_all = load_rich_roman_l4_parquet(f158_path)
    if not f062_all:
        return SkycellHuntSummary(
            program_id=program_id,
            skycell=skycell,
            ra_center=0.0,
            dec_center=0.0,
            n_f062_total=0,
            n_compact_clean=0,
            n_dual_band=0,
            n_ref_sources=0,
            n_orphans=0,
            candidates=(),
            unavailable_surveys={},
        )

    ra_center = float(np.median([s.ra_deg for s in f062_all]))
    dec_center = float(np.median([s.dec_deg for s in f062_all]))

    compact = filter_compact_l4_sources(f062_all, config=cfg)
    pairs = match_dual_band_l4_sources(compact, f158_all, config=cfg)

    if not pairs:
        return SkycellHuntSummary(
            program_id=program_id,
            skycell=skycell,
            ra_center=round(ra_center, 5),
            dec_center=round(dec_center, 5),
            n_f062_total=len(f062_all),
            n_compact_clean=len(compact),
            n_dual_band=0,
            n_ref_sources=0,
            n_orphans=0,
            candidates=(),
            unavailable_surveys={},
        )

    ref_sources, unavailable, truncated = fetch_bulk_skycell_reference(
        ra_center=ra_center,
        dec_center=dec_center,
        radius_arcmin=cfg.skycell_radius_arcmin,
        fetcher=ref_fetcher,
    )
    orphans = [
        replace(c, l4_product_key=f062_product.key)
        for c in classify_skycell_orphans(
            program_id=program_id,
            skycell=skycell,
            pairs=pairs,
            all_roman_sources=f062_all,
            ref_sources=ref_sources,
            config=cfg,
        )
    ]
    return SkycellHuntSummary(
        program_id=program_id,
        skycell=skycell,
        ra_center=round(ra_center, 5),
        dec_center=round(dec_center, 5),
        n_f062_total=len(f062_all),
        n_compact_clean=len(compact),
        n_dual_band=len(pairs),
        n_ref_sources=len(ref_sources),
        n_orphans=len(orphans),
        candidates=tuple(orphans),
        unavailable_surveys=unavailable,
        ref_truncated=truncated,
    )


def escalate_candidates_to_forensics(
    candidates: Sequence[TransientCandidate],
    cache_dir: Path,
    config: HuntConfig | None = None,
    epoch_iso: str = DEFAULT_EPOCH_ISO,
    check_l3_l2: bool = False,
    max_l2_exposures: int = 4,
    cutout_fetcher: BytesFetcher | None = None,
    survey_fetcher: TextFetcher | None = None,
    skybot_fetcher: StatusTextFetcher | None = None,
) -> list[TransientCandidate]:
    """Escalate surviving bulk-hunt orphans into Phase 7 forensic verification.

    Tier 1 (always executed): Legacy Surveys DR10 ``~2015`` optical blink check + deep multi-survey
    query + IMCCE SkyBoT Solar System check. Any candidate clearly detected in DR10 historical
    imaging (``peak_snr >= dr10_demote_snr``) or matching an optical catalog is demoted to
    ``KNOWN_HISTORICAL_SOURCE``; SkyBoT matches become ``KNOWN_SOLAR_SYSTEM``.

    Tier 2 (when ``check_l3_l2=True`` and candidate survives Tier 1): Downloads/caches its Roman
    L3 ``F062`` ASDF mosaic + diverse L2 ``*_cal.asdf`` exposures for ``var_poisson`` and
    ``DQ == 0`` multi-dither proof.
    """
    cfg = config if config is not None else HuntConfig()
    v_cfg = VerificationConfig(
        cone_radius_arcsec=cfg.historical_match_arcsec,
        transient_f062_bright_mag=cfg.max_ab_mag + 0.7,
    )
    hist_dir = Path(cache_dir) / "historical_dr10"
    hist_dir.mkdir(parents=True, exist_ok=True)
    l3_cache_planes: dict[tuple[str, str], Any] = {}

    escalated: list[TransientCandidate] = []
    for cand in candidates:
        deep_res = query_deep_surveys(
            ra_deg=cand.ra_deg,
            dec_deg=cand.dec_deg,
            radius_arcsec=cfg.historical_match_arcsec,
            fetcher=survey_fetcher,
        )
        hist_res = fetch_legacy_survey_cutout(
            ra_deg=cand.ra_deg,
            dec_deg=cand.dec_deg,
            size_px=64,
            pixscale_arcsec=0.262,
            layer="ls-dr10",
            cache_dir=hist_dir,
            include_jpeg=True,
            fetcher=cutout_fetcher,
            config=v_cfg,
        )
        sb_matches = query_skybot_cone(
            ra_deg=cand.ra_deg,
            dec_deg=cand.dec_deg,
            epoch_iso=epoch_iso,
            radius_arcsec=cfg.skybot_radius_arcsec,
            fetcher=skybot_fetcher,
        )
        sb_best = sb_matches[0] if sb_matches else None

        has_opt_archive = any(
            m.survey in {"DES_DR2", "Gaia_DR3"}
            and m.separation_arcsec <= cfg.historical_match_arcsec
            for m in deep_res.matches
        )
        bright_in_dr10 = (
            hist_res.has_coverage
            and hist_res.peak_snr is not None
            and hist_res.peak_snr >= cfg.dr10_demote_snr
        )

        new_class = cand.discovery_class
        note = cand.note
        l3_m = None
        l2_a = None

        if sb_best is not None:
            new_class = DiscoveryClass.KNOWN_SOLAR_SYSTEM
            note = f"Known Solar System object: {sb_best.name} ({sb_best.object_class})"
        elif has_opt_archive or bright_in_dr10:
            new_class = DiscoveryClass.KNOWN_HISTORICAL_SOURCE
            note = (
                f"Demoted in Tier-1 blink: archive_opt={has_opt_archive}, "
                f"DR10_SNR={hist_res.peak_snr}"
            )
        elif check_l3_l2:
            l3_key: str | None = None
            if (
                cand.l4_product_key
                and "/L4/" in cand.l4_product_key
                and cand.l4_product_key.endswith("_cat.parquet")
            ):
                l3_key = cand.l4_product_key.replace("/L4/", "/L3/", 1).replace(
                    "_cat.parquet", "_coadd.asdf"
                )
            sc_key = (cand.program_id, cand.skycell, l3_key or "default")
            if sc_key not in l3_cache_planes:
                l3_dir = Path(cache_dir) / f"l3_pid_{cand.program_id}"
                l3_path: Path | None = None
                if l3_key is not None:
                    exact_dest = l3_dir / Path(l3_key).name
                    try:
                        if not exact_dest.is_file():
                            _default_file_download(f"{STSCI_ROMAN_S3_BASE}/{l3_key}", exact_dest)
                        l3_path = exact_dest
                    except Exception:  # noqa: BLE001 - fallback to skycell lookup
                        l3_path = None
                if l3_path is None:
                    l3_paths = download_roman_skycell(
                        cand.program_id, cand.skycell, l3_dir, bands=("F062",)
                    )
                    l3_path = l3_paths.get("F062")
                if l3_path is not None and l3_path.is_file():
                    l3_cache_planes[sc_key] = load_l3_forensic_planes(l3_path, band="F062")
            planes = l3_cache_planes.get(sc_key)
            if planes is not None and planes.wcs is not None:
                gx, gy = planes.wcs.world_to_pixel_values(cand.ra_deg, cand.dec_deg)
                l3_m = audit_l3_variance_psf(planes, float(gx), float(gy), config=v_cfg)
                if not l3_m.is_variance_spike and l3_m.contributing_members:
                    l2_dir = Path(cache_dir) / f"l2_pid_{cand.program_id}"
                    l2_a = audit_l2_exposures_for_candidate(
                        program_id=cand.program_id,
                        band="F062",
                        ra_deg=cand.ra_deg,
                        dec_deg=cand.dec_deg,
                        contributing_members=l3_m.contributing_members,
                        cache_dir=l2_dir,
                        max_exposures=max_l2_exposures,
                        config=v_cfg,
                    )

        n_det_bands = 2 if cand.f158_mag is not None else 1
        dossier = synthesize_verification_verdict(
            candidate_id=cand.candidate_id,
            ra_deg=cand.ra_deg,
            dec_deg=cand.dec_deg,
            l3_metrics=l3_m,
            l2_audit=l2_a,
            deep_surveys=deep_res,
            historical_optical=hist_res,
            roman_f062_ab_mag=cand.f062_mag,
            n_roman_bands_detected=n_det_bands,
            config=v_cfg,
        )
        if dossier.verdict in {
            VerificationVerdict.ARTIFACT_COSMIC_RAY,
            VerificationVerdict.ARTIFACT_SINGLE_EXPOSURE,
        }:
            new_class = DiscoveryClass.REJECTED_ARTIFACT
            note = f"Rejected in Tier-2 L3/L2 forensics: {dossier.rationale}"

        escalated.append(
            TransientCandidate(
                candidate_id=cand.candidate_id,
                discovery_class=new_class,
                program_id=cand.program_id,
                skycell=cand.skycell,
                ra_deg=cand.ra_deg,
                dec_deg=cand.dec_deg,
                x_px=cand.x_px,
                y_px=cand.y_px,
                f062_mag=cand.f062_mag,
                f158_mag=cand.f158_mag,
                color_f062_f158=cand.color_f062_f158,
                f062_snr=cand.f062_snr,
                f062_fwhm_px=cand.f062_fwhm_px,
                nearest_ref_arcsec=cand.nearest_ref_arcsec,
                host_match=cand.host_match,
                host_sep_arcsec=cand.host_sep_arcsec,
                dipole_partner=cand.dipole_partner,
                dipole_sep_arcsec=cand.dipole_sep_arcsec,
                implied_pm_arcsec_yr=cand.implied_pm_arcsec_yr,
                skybot_match=sb_best,
                l2_drift=cand.l2_drift,
                forensic_dossier=dossier,
                l4_product_key=cand.l4_product_key,
                note=note,
            )
        )
    return escalated


def export_hunt_dossier(
    summaries: Sequence[SkycellHuntSummary],
    candidates: Sequence[TransientCandidate],
    json_path: Path,
    markdown_path: Path | None = None,
    title: str = "Roman WFI Systematic Transient & Mover Discovery Hunt",
) -> None:
    """Export multi-skycell hunt funnel statistics and escalated candidates to JSON and Markdown."""
    json_dest = Path(json_path)
    json_dest.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "totals": {
            "n_skycells": len(summaries),
            "n_f062_total": sum(s.n_f062_total for s in summaries),
            "n_compact_clean": sum(s.n_compact_clean for s in summaries),
            "n_dual_band": sum(s.n_dual_band for s in summaries),
            "n_ref_sources": sum(s.n_ref_sources for s in summaries),
            "n_orphans_initial": sum(s.n_orphans for s in summaries),
            "n_candidates_exported": len(candidates),
        },
        "skycells": [asdict(s) for s in summaries],
        "candidates": [asdict(c) for c in candidates],
    }
    json_dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if markdown_path is None:
        return

    md_dest = Path(markdown_path)
    md_dest.parent.mkdir(parents=True, exist_ok=True)
    totals = payload["totals"]
    class_counts: dict[str, int] = {}
    for c in candidates:
        k = str(c.discovery_class)
        class_counts[k] = class_counts.get(k, 0) + 1

    lines = [
        f"# {title}",
        "",
        "## 1. Multi-Skycell Hunt Funnel Summary",
        "",
        f"- **Skycells Scanned (`F062 + F158` L4 Parquet):** {totals['n_skycells']}",
        f"- **Total Roman `F062` L4 Sources Scanned:** {totals['n_f062_total']:,}",
        f"- **Clean Bright Compact Sources Passing Quality Cuts:** {totals['n_compact_clean']:,}",
        f"- **Dual-Band (`F062 + F158`) Self-Vetted Pairs:** {totals['n_dual_band']:,}",
        "- **Bulk Reference Sources Cross-Matched (DES / PS1 / Gaia):** "
        f"{totals['n_ref_sources']:,}",
        f"- **Initial Bulk Orphans:** {totals['n_orphans_initial']}",
        "",
    ]
    for cls_name, cnt in sorted(class_counts.items()):
        lines.append(f"- **`{cls_name}`:** {cnt}")

    lines.extend(
        [
            "",
            "## 2. Escalated Candidates Table",
            "",
            "| Candidate | Class | RA (ICRS) | Dec (ICRS) | `F062` | `F158` | "
            "`F062-F158` | DR10 SNR | Forensic Verdict | Notes |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
        ]
    )

    for c in candidates:
        f062_s = f"{c.f062_mag:.2f}" if c.f062_mag is not None else "—"
        f158_s = f"{c.f158_mag:.2f}" if c.f158_mag is not None else "—"
        col_s = f"{c.color_f062_f158:+.2f}" if c.color_f062_f158 is not None else "—"
        dr10_s = (
            f"{c.forensic_dossier.historical_optical.peak_snr:.1f}"
            if (
                c.forensic_dossier is not None
                and c.forensic_dossier.historical_optical is not None
                and c.forensic_dossier.historical_optical.peak_snr is not None
            )
            else "—"
        )
        fv_s = str(c.forensic_dossier.verdict) if c.forensic_dossier is not None else "—"
        lines.append(
            f"| `{c.candidate_id}` | **`{c.discovery_class.value}`** | "
            f"{c.ra_deg:.5f} | {c.dec_deg:.5f} | {f062_s} | {f158_s} | {col_s} | "
            f"{dr10_s} | `{fv_s}` | {c.note} |"
        )

    md_dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
