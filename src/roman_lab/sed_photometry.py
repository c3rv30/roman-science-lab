"""WCS-calibrated forced sky-aperture multi-band AB photometry and SED triage."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_area
from photutils.aperture import (
    ApertureMask,
    SkyCircularAnnulus,
    SkyCircularAperture,
    aperture_photometry,
)

from roman_lab.artifact_vetting import ArtifactVettingResult
from roman_lab.catalog_matcher import AnomalyCandidate

AB_ZEROPOINT_UJY = 23.90
MJY_TO_UJY = 1e12
MAG_ERR_FACTOR = 2.5 / math.log(10.0)
STERADIANS_PER_SQ_DEG = (math.pi / 180.0) ** 2

FILTER_PIVOT_MICRONS: dict[str, float] = {
    "F062": 0.620,
    "F070W": 0.704,
    "F087": 0.869,
    "F090W": 0.901,
    "F106": 1.060,
    "F115W": 1.154,
    "F129": 1.293,
    "F146": 1.464,
    "F150W": 1.501,
    "F158": 1.577,
    "F184": 1.842,
    "F200W": 1.990,
    "F213": 2.125,
    "F277W": 2.786,
    "F356W": 3.563,
    "F410M": 4.092,
    "F444W": 4.421,
    "F770W": 7.700,
    "F1000W": 10.000,
    "F1280W": 12.800,
    "F1500W": 15.000,
    "F1800W": 18.000,
}


class SEDClass(StrEnum):
    """Astrophysical color/dropout triage category for a multi-band candidate."""

    DROPOUT_CANDIDATE = "DROPOUT_CANDIDATE"
    EXTREMELY_RED_OBJECT = "EXTREMELY_RED_OBJECT"
    RED_GALAXY = "RED_GALAXY"
    BLUE_OR_FLAT = "BLUE_OR_FLAT"
    UNCONSTRAINED = "UNCONSTRAINED"


@dataclass(frozen=True)
class ApertureConfig:
    """Physical sky-aperture geometry and detection thresholds for forced photometry."""

    radius_arcsec: float = 0.35
    annulus_r_in_arcsec: float = 0.65
    annulus_r_out_arcsec: float = 1.05
    snr_detection_threshold: float = 3.0
    sigma_clip: float = 3.0


@dataclass(frozen=True)
class BandMosaic:
    """Calibrated single-filter mosaic arrays and WCS header for forced photometry."""

    band: str
    sci: np.ndarray
    header: fits.Header
    err: np.ndarray | None = None
    wht: np.ndarray | None = None
    wavelength_um: float | None = None


@dataclass(frozen=True)
class BandMeasurement:
    """Calibrated forced-aperture photometric measurement in one astronomical filter."""

    band: str
    wavelength_um: float
    flux_ujy: float
    flux_err_ujy: float
    snr: float
    ab_mag: float | None
    ab_mag_err: float | None
    upper_limit_ab_mag: float | None
    is_detection: bool


@dataclass(frozen=True)
class CandidateSED:
    """Multi-band spectral energy distribution, colors, and physical triage class."""

    ra_deg: float
    dec_deg: float
    bands: dict[str, BandMeasurement]
    colors: dict[str, float | None]
    color_errs: dict[str, float | None]
    sed_class: SEDClass
    triage_note: str


def mjysr_sum_to_ujy(pixel_sum_mjysr: float, pixar_sr: float) -> float:
    """Convert an aperture sum in ``MJy/sr`` pixels into physical flux density in ``uJy``."""
    if pixar_sr <= 0.0:
        raise ValueError(f"pixar_sr must be positive, got {pixar_sr}")
    return float(pixel_sum_mjysr) * MJY_TO_UJY * float(pixar_sr)


def ujy_to_ab_mag(flux_ujy: float) -> float | None:
    """Convert flux density in ``uJy`` to Oke & Gunn AB magnitude (returns ``None`` if <= 0)."""
    if not math.isfinite(flux_ujy) or flux_ujy <= 0.0:
        return None
    return float(AB_ZEROPOINT_UJY - 2.5 * math.log10(flux_ujy))


def resolve_pixar_sr(header: fits.Header, wcs: WCS) -> float:
    """Read pixel solid angle ``PIXAR_SR`` from a FITS header or derive it from celestial WCS."""
    raw = header.get("PIXAR_SR")
    if raw is not None:
        val = float(raw)
        if math.isfinite(val) and val > 0.0:
            return val
    pixel_area_deg2 = float(proj_plane_pixel_area(wcs.celestial))
    return pixel_area_deg2 * STERADIANS_PER_SQ_DEG


def _resolve_wavelength_um(band: str, override: float | None) -> float:
    """Resolve filter pivot wavelength in microns."""
    if override is not None:
        return float(override)
    key = band.strip().upper()
    if key in FILTER_PIVOT_MICRONS:
        return FILTER_PIVOT_MICRONS[key]
    return float("nan")


def _estimate_local_background(
    sci: np.ndarray,
    annulus_mask: ApertureMask,
    invalid_mask: np.ndarray,
    sigma_clip: float,
) -> tuple[float, float, int]:
    """Compute sigma-clipped local median sky level and pixel scatter inside an annulus.

    Only the annulus bounding-box cutout is touched (``O(annulus area)``), never a
    full-mosaic-sized temporary image, so cost is independent of mosaic size.
    """
    values = np.asarray(annulus_mask.get_values(sci, mask=invalid_mask), dtype=np.float64)
    if values.size < 8:
        return 0.0, 0.0, int(values.size)
    _, median, std = sigma_clipped_stats(values, sigma=sigma_clip, maxiters=5)
    med_val = float(median) if math.isfinite(float(median)) else 0.0
    std_val = float(std) if math.isfinite(float(std)) else 0.0
    return med_val, std_val, int(values.size)


def measure_sky_aperture_band(
    mosaic: BandMosaic,
    sky_coords_deg: list[tuple[float, float]],
    config: ApertureConfig | None = None,
) -> list[BandMeasurement]:
    """Perform WCS-aligned forced sky-aperture AB photometry across a list of ICRS positions.

    Args:
        mosaic: Calibrated :class:`BandMosaic` containing ``SCI``, ``header``, and optional
            ``ERR``/``WHT`` arrays.
        sky_coords_deg: List of ``(ra_deg, dec_deg)`` ICRS coordinates.
        config: Optional :class:`ApertureConfig` specifying physical radii in arcseconds.

    Returns:
        List of :class:`BandMeasurement` in exact input order.
    """
    if not sky_coords_deg:
        return []
    cfg = config if config is not None else ApertureConfig()
    wcs = WCS(mosaic.header).celestial
    pixar_sr = resolve_pixar_sr(mosaic.header, wcs)
    wavelength_um = _resolve_wavelength_um(mosaic.band, mosaic.wavelength_um)

    sci = np.asarray(mosaic.sci, dtype=np.float64)
    err = np.asarray(mosaic.err, dtype=np.float64) if mosaic.err is not None else None
    valid_mask = np.isfinite(sci)
    if mosaic.wht is not None:
        valid_mask &= np.asarray(mosaic.wht, dtype=np.float64) > 0.0
    if err is not None:
        valid_mask &= np.isfinite(err) & (err >= 0.0)

    clean_sci = np.where(valid_mask, sci, 0.0)
    clean_err = np.where(valid_mask, err, 0.0) if err is not None else None

    coords = SkyCoord(
        ra=[c[0] for c in sky_coords_deg] * u.deg,
        dec=[c[1] for c in sky_coords_deg] * u.deg,
        frame="icrs",
    )
    sky_ap = SkyCircularAperture(coords, r=cfg.radius_arcsec * u.arcsec)
    sky_ann = SkyCircularAnnulus(
        coords,
        r_in=cfg.annulus_r_in_arcsec * u.arcsec,
        r_out=cfg.annulus_r_out_arcsec * u.arcsec,
    )
    pix_ap = sky_ap.to_pixel(wcs)
    pix_ann = sky_ann.to_pixel(wcs)

    ap_area_px = float(pix_ap.area)
    ap_table = aperture_photometry(
        clean_sci,
        pix_ap,
        error=clean_err,
        mask=~valid_mask,
    )
    ann_masks = pix_ann.to_mask(method="center")
    invalid_mask = ~valid_mask

    measurements: list[BandMeasurement] = []
    for idx in range(len(sky_coords_deg)):
        raw_sum = float(ap_table["aperture_sum"][idx])
        err_sum = (
            float(ap_table["aperture_sum_err"][idx])
            if "aperture_sum_err" in ap_table.colnames
            else 0.0
        )
        if not math.isfinite(raw_sum):
            raw_sum = 0.0
        if not math.isfinite(err_sum):
            err_sum = 0.0

        bg_med, bg_std, n_ann = _estimate_local_background(
            sci, ann_masks[idx], invalid_mask, cfg.sigma_clip
        )

        net_sum = raw_sum - bg_med * ap_area_px
        bg_var_term = 0.0
        if bg_std > 0.0 and n_ann > 0:
            bg_var_term = ap_area_px * (bg_std**2) * (1.0 + ap_area_px / float(n_ann))
        total_err_sum = math.sqrt(err_sum**2 + bg_var_term)

        flux_ujy = mjysr_sum_to_ujy(net_sum, pixar_sr)
        flux_err_ujy = mjysr_sum_to_ujy(total_err_sum, pixar_sr)
        snr = flux_ujy / flux_err_ujy if flux_err_ujy > 0.0 else 0.0

        is_detection = snr >= cfg.snr_detection_threshold and flux_ujy > 0.0
        if is_detection:
            ab_mag = ujy_to_ab_mag(flux_ujy)
            ab_mag_err = MAG_ERR_FACTOR / snr
            upper_limit = None
        else:
            ab_mag = None
            ab_mag_err = None
            upper_limit = (
                ujy_to_ab_mag(cfg.snr_detection_threshold * flux_err_ujy)
                if flux_err_ujy > 0.0
                else None
            )

        measurements.append(
            BandMeasurement(
                band=mosaic.band,
                wavelength_um=wavelength_um,
                flux_ujy=flux_ujy,
                flux_err_ujy=flux_err_ujy,
                snr=snr,
                ab_mag=ab_mag,
                ab_mag_err=ab_mag_err,
                upper_limit_ab_mag=upper_limit,
                is_detection=is_detection,
            )
        )
    return measurements


def classify_sed_colors(
    band_measurements: dict[str, BandMeasurement],
) -> tuple[dict[str, float | None], dict[str, float | None], SEDClass, str]:
    """Compute ordered multi-band AB colors, uncertainties, and astrophysical SED triage class."""
    ordered = sorted(
        band_measurements.values(),
        key=lambda m: (math.isnan(m.wavelength_um), m.wavelength_um, m.band),
    )
    colors: dict[str, float | None] = {}
    color_errs: dict[str, float | None] = {}

    if len(ordered) >= 2:
        pairs: list[tuple[BandMeasurement, BandMeasurement]] = [
            (ordered[i], ordered[i + 1]) for i in range(len(ordered) - 1)
        ]
        if len(ordered) > 2:
            pairs.append((ordered[0], ordered[-1]))

        for blue, red in pairs:
            key = f"{blue.band}-{red.band}"
            if (
                blue.is_detection
                and red.is_detection
                and blue.ab_mag is not None
                and red.ab_mag is not None
            ):
                colors[key] = float(blue.ab_mag - red.ab_mag)
                b_err = blue.ab_mag_err or 0.0
                r_err = red.ab_mag_err or 0.0
                color_errs[key] = math.hypot(b_err, r_err)
            else:
                colors[key] = None
                color_errs[key] = None

    # Check dropout: strong red detection (SNR >= 5) + bluer non-detection (>= 1.0 mag drop).
    for i, blue in enumerate(ordered):
        if blue.is_detection or blue.upper_limit_ab_mag is None:
            continue
        for red in ordered[i + 1 :]:
            if red.is_detection and red.snr >= 5.0 and red.ab_mag is not None:
                drop_mag = blue.upper_limit_ab_mag - red.ab_mag
                if drop_mag >= 1.0:
                    return (
                        colors,
                        color_errs,
                        SEDClass.DROPOUT_CANDIDATE,
                        (
                            f"{blue.band}-dropout: {blue.band} > "
                            f"{blue.upper_limit_ab_mag:.2f} (3s), "
                            f"{red.band} = {red.ab_mag:.2f} (drop >= {drop_mag:.2f} mag)"
                        ),
                    )

    detected = [m for m in ordered if m.is_detection and m.ab_mag is not None]
    if len(detected) < 2:
        return (
            colors,
            color_errs,
            SEDClass.UNCONSTRAINED,
            "Insufficient multi-band detections for color classification",
        )

    bluest, reddest = detected[0], detected[-1]
    assert bluest.ab_mag is not None and reddest.ab_mag is not None
    baseline_color = float(bluest.ab_mag - reddest.ab_mag)
    baseline_label = f"{bluest.band}-{reddest.band}"

    if baseline_color >= 1.0:
        return (
            colors,
            color_errs,
            SEDClass.EXTREMELY_RED_OBJECT,
            f"Extremely red SED ({baseline_label} = {baseline_color:+.2f} mag)",
        )
    if baseline_color >= 0.3:
        return (
            colors,
            color_errs,
            SEDClass.RED_GALAXY,
            f"Reddened SED ({baseline_label} = {baseline_color:+.2f} mag)",
        )
    return (
        colors,
        color_errs,
        SEDClass.BLUE_OR_FLAT,
        f"Blue/flat continuum ({baseline_label} = {baseline_color:+.2f} mag)",
    )


def measure_multiband_seds(
    mosaics: list[BandMosaic],
    sky_coords_deg: list[tuple[float, float]],
    config: ApertureConfig | None = None,
) -> list[CandidateSED]:
    """Measure forced multi-band AB SEDs and classify every candidate at ``sky_coords_deg``."""
    if not mosaics:
        raise ValueError("mosaics must contain at least one BandMosaic")
    if not sky_coords_deg:
        return []

    per_band: dict[str, list[BandMeasurement]] = {
        mosaic.band: measure_sky_aperture_band(mosaic, sky_coords_deg, config=config)
        for mosaic in mosaics
    }

    seds: list[CandidateSED] = []
    for idx, (ra_deg, dec_deg) in enumerate(sky_coords_deg):
        band_map = {band: values[idx] for band, values in per_band.items()}
        colors, color_errs, sed_class, note = classify_sed_colors(band_map)
        seds.append(
            CandidateSED(
                ra_deg=ra_deg,
                dec_deg=dec_deg,
                bands=band_map,
                colors=colors,
                color_errs=color_errs,
                sed_class=sed_class,
                triage_note=note,
            )
        )
    return seds


def _format_mag_cell(meas: BandMeasurement) -> str:
    """Format a band measurement as ``24.12 +/- 0.05`` or ``>27.80 (3s)``."""
    if meas.is_detection and meas.ab_mag is not None:
        err_str = f" ± {meas.ab_mag_err:.2f}" if meas.ab_mag_err is not None else ""
        return f"{meas.ab_mag:.2f}{err_str}"
    if meas.upper_limit_ab_mag is not None:
        return f">{meas.upper_limit_ab_mag:.2f} (3σ)"
    return "—"


def export_triage_report(
    candidates: list[AnomalyCandidate],
    vetting_results: list[ArtifactVettingResult],
    seds: list[CandidateSED],
    json_path: Path,
    markdown_path: Path,
    title: str = "Multi-Band Candidate Vetting & Forced AB Photometry Report",
) -> None:
    """Export combined catalog cross-match, artifact vetting, and multi-band SED triage reports."""
    if not (len(candidates) == len(vetting_results) == len(seds)):
        raise ValueError("candidates, vetting_results, and seds must have identical length")

    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)

    payload_rows: list[dict[str, Any]] = []
    for cand, vet, sed in zip(candidates, vetting_results, seds, strict=True):
        payload_rows.append(
            {
                "candidate": asdict(cand),
                "vetting": {**asdict(vet), "verdict": vet.verdict.value},
                "sed": {
                    **asdict(sed),
                    "sed_class": sed.sed_class.value,
                },
            }
        )
    json_path.write_text(json.dumps(payload_rows, indent=2), encoding="utf-8")

    ordered_bands: list[str] = []
    if seds:
        ordered_bands = [
            m.band
            for m in sorted(
                seds[0].bands.values(),
                key=lambda b: (math.isnan(b.wavelength_um), b.wavelength_um, b.band),
            )
        ]

    clean_count = sum(1 for v in vetting_results if v.verdict.value == "CLEAN_ASTRO")
    spike_count = sum(1 for v in vetting_results if v.verdict.value == "SPIKE_CONTAMINATED")
    ero_or_drop = sum(
        1
        for s in seds
        if s.sed_class in (SEDClass.DROPOUT_CANDIDATE, SEDClass.EXTREMELY_RED_OBJECT)
    )

    color_key = f"{ordered_bands[0]}-{ordered_bands[-1]}" if len(ordered_bands) >= 2 else ""

    lines = [
        f"# {title}",
        "",
        f"- **Total Candidates Triaged:** {len(candidates)}",
        f"- **Clean Astrophysical Sources (`CLEAN_ASTRO`):** {clean_count}",
        f"- **Diffraction-Spike Flagged (`SPIKE_CONTAMINATED`):** {spike_count}",
        f"- **High-Priority Red / Dropout Candidates:** {ero_or_drop}",
        "",
        '> Photometry uses WCS-aligned `SkyCircularAperture` (`r = 0.35"`) with sigma-clipped '
        'local sky annulus subtraction (`0.65"–1.05"`), FITS `PIXAR_SR` `MJy/sr -> µJy` '
        "calibration, and quadrature `ERR` + sky variance propagation. No PSF homogenization is "
        "applied (~0.05 mag residual aperture correction across LW bands).",
        "",
    ]

    band_headers = " | ".join(f"{b} (AB)" for b in ordered_bands)
    color_header = f" | {color_key}" if color_key else ""
    lines.append(
        f"| Rank | Catalog Status | Artifact Verdict | {band_headers}{color_header} "
        "| SED Class | Notes |"
    )
    band_align = " | ".join("---:" for _ in ordered_bands)
    color_align = " | ---:" if color_key else ""
    lines.append(f"| ---: | :--- | :--- | {band_align}{color_align} | :--- | :--- |")

    for cand, vet, sed in zip(candidates, vetting_results, seds, strict=True):
        if cand.best_match is not None:
            m = cand.best_match
            z_tag = f" (z={m.redshift:.3f})" if m.redshift is not None else ""
            cat_str = f"**KNOWN** {m.object_type}{z_tag}"
        else:
            cat_str = "**UNCATALOGED**"

        mag_cells = " | ".join(_format_mag_cell(sed.bands[b]) for b in ordered_bands)
        if color_key:
            c_val = sed.colors.get(color_key)
            c_err = sed.color_errs.get(color_key)
            if c_val is not None:
                c_cell = (
                    f" | {c_val:+.2f} ± {c_err:.2f}" if c_err is not None else f" | {c_val:+.2f}"
                )
            else:
                c_cell = " | —"
        else:
            c_cell = ""

        note = vet.reason if vet.verdict.value != "CLEAN_ASTRO" else sed.triage_note
        lines.append(
            f"| #{cand.rank} | {cat_str} | `{vet.verdict.value}` | {mag_cells}{c_cell} "
            f"| `{sed.sed_class.value}` | {note} |"
        )

    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
