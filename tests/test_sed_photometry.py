"""Offline unit tests for WCS forced sky-aperture AB photometry and SED triage."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from roman_lab.artifact_vetting import ArtifactVettingResult, VettingVerdict
from roman_lab.catalog_matcher import AnomalyCandidate, CatalogMatch
from roman_lab.sed_photometry import (
    ApertureConfig,
    BandMeasurement,
    BandMosaic,
    SEDClass,
    classify_sed_colors,
    export_triage_report,
    measure_multiband_seds,
    measure_sky_aperture_band,
    mjysr_sum_to_ujy,
    resolve_pixar_sr,
    ujy_to_ab_mag,
)


def _make_wcs_header(
    ra_deg: float,
    dec_deg: float,
    pixel_scale_arcsec: float,
    size: int = 121,
    include_pixar: bool = True,
) -> fits.Header:
    """Create a synthetic TAN WCS FITS header with known pixel scale and PIXAR_SR."""
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [size / 2.0 + 0.5, size / 2.0 + 0.5]
    wcs.wcs.crval = [ra_deg, dec_deg]
    deg_per_px = pixel_scale_arcsec / 3600.0
    wcs.wcs.cdelt = [-deg_per_px, deg_per_px]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    header = wcs.to_header()
    header["NAXIS"] = 2
    header["NAXIS1"] = size
    header["NAXIS2"] = size
    if include_pixar:
        rad_per_px = math.radians(deg_per_px)
        header["PIXAR_SR"] = rad_per_px**2
    return header


def _inject_point_source_ujy(
    size: int,
    pixel_scale_arcsec: float,
    total_flux_ujy: float,
    background_mjysr: float = 0.05,
    err_mjysr: float = 0.002,
    fwhm_arcsec: float = 0.12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create synthetic SCI/ERR/WHT mosaics with an exact physical flux in uJy."""
    rad_per_px = math.radians(pixel_scale_arcsec / 3600.0)
    pixar_sr = rad_per_px**2
    total_sum_mjysr = total_flux_ujy / (1e12 * pixar_sr)

    yy, xx = np.mgrid[0:size, 0:size]
    center = size / 2.0 - 0.5
    sigma_px = (fwhm_arcsec / pixel_scale_arcsec) / 2.35482
    psf = np.exp(-0.5 * (((xx - center) ** 2 + (yy - center) ** 2) / (sigma_px**2)))
    psf /= np.sum(psf)

    sci = (background_mjysr + total_sum_mjysr * psf).astype(np.float64)
    err = np.full((size, size), err_mjysr, dtype=np.float64)
    wht = np.ones((size, size), dtype=np.float64)
    return sci, err, wht


def test_exact_mjysr_to_ujy_and_ab_mag_conversions() -> None:
    """Flux density and AB magnitude conversions must follow STScI JWST calibration."""
    pixar_sr = 9.3e-14
    flux_ujy = mjysr_sum_to_ujy(10.0, pixar_sr)
    assert flux_ujy == pytest.approx(10.0 * 1e12 * pixar_sr)

    assert ujy_to_ab_mag(1.0) == pytest.approx(23.90)
    assert ujy_to_ab_mag(10.0) == pytest.approx(21.40)
    assert ujy_to_ab_mag(0.0) is None
    assert ujy_to_ab_mag(-2.5) is None

    with pytest.raises(ValueError, match="positive"):
        mjysr_sum_to_ujy(1.0, 0.0)


def test_resolve_pixar_sr_falls_back_to_wcs() -> None:
    """resolve_pixar_sr should derive pixel solid angle from WCS if PIXAR_SR is missing."""
    header = _make_wcs_header(110.83, -73.45, pixel_scale_arcsec=0.063, include_pixar=False)
    wcs = WCS(header)
    pixar = resolve_pixar_sr(header, wcs)
    expected = math.radians(0.063 / 3600.0) ** 2
    assert pixar == pytest.approx(expected, rel=1e-4)


def test_wcs_sky_aperture_recovers_consistent_flux_across_sw_and_lw_scales() -> None:
    """Forced sky-aperture photometry must recover identical uJy flux across SW & LW scales."""
    ra_deg, dec_deg = 110.83237, -73.45447
    target_flux_ujy = 5.0

    # Short-wavelength mosaic (0.031"/px) vs Long-wavelength mosaic (0.063"/px).
    sw_hdr = _make_wcs_header(ra_deg, dec_deg, pixel_scale_arcsec=0.031, size=201)
    sw_sci, sw_err, sw_wht = _inject_point_source_ujy(
        size=201, pixel_scale_arcsec=0.031, total_flux_ujy=target_flux_ujy
    )
    lw_hdr = _make_wcs_header(ra_deg, dec_deg, pixel_scale_arcsec=0.063, size=121)
    lw_sci, lw_err, lw_wht = _inject_point_source_ujy(
        size=121, pixel_scale_arcsec=0.063, total_flux_ujy=target_flux_ujy
    )

    cfg = ApertureConfig(radius_arcsec=0.35, annulus_r_in_arcsec=0.65, annulus_r_out_arcsec=1.05)
    sw_meas = measure_sky_aperture_band(
        BandMosaic("F150W", sw_sci, sw_hdr, err=sw_err, wht=sw_wht), [(ra_deg, dec_deg)], cfg
    )[0]
    lw_meas = measure_sky_aperture_band(
        BandMosaic("F356W", lw_sci, lw_hdr, err=lw_err, wht=lw_wht), [(ra_deg, dec_deg)], cfg
    )[0]

    assert sw_meas.is_detection and lw_meas.is_detection
    assert sw_meas.flux_ujy == pytest.approx(target_flux_ujy, rel=0.03)
    assert lw_meas.flux_ujy == pytest.approx(target_flux_ujy, rel=0.03)
    assert sw_meas.ab_mag is not None and lw_meas.ab_mag is not None
    assert abs(sw_meas.ab_mag - lw_meas.ab_mag) < 0.04


def test_non_detection_reports_three_sigma_ab_upper_limit() -> None:
    """Blank sky at the aperture must produce is_detection=False and a finite 3-sigma limit."""
    ra_deg, dec_deg = 110.80, -73.45
    hdr = _make_wcs_header(ra_deg, dec_deg, pixel_scale_arcsec=0.063, size=101)
    sci = np.full((101, 101), 0.05, dtype=np.float64)
    err = np.full((101, 101), 0.01, dtype=np.float64)

    meas = measure_sky_aperture_band(
        BandMosaic("F277W", sci, hdr, err=err),
        [(ra_deg, dec_deg)],
    )[0]

    assert meas.is_detection is False
    assert meas.ab_mag is None
    assert meas.upper_limit_ab_mag is not None
    expected_limit = ujy_to_ab_mag(3.0 * meas.flux_err_ujy)
    assert meas.upper_limit_ab_mag == pytest.approx(expected_limit)


def test_annulus_background_matches_full_image_reference_on_edges_and_masks() -> None:
    """Cutout-only annulus sky must equal the full-mosaic boolean-mask reference exactly."""
    from astropy.stats import sigma_clipped_stats
    from photutils.aperture import CircularAnnulus

    from roman_lab.sed_photometry import _estimate_local_background

    rng = np.random.default_rng(7)
    sci = rng.normal(0.05, 0.01, size=(96, 128))
    valid = np.ones_like(sci, dtype=bool)
    valid[40:60, 10:30] = False  # masked coverage hole crossing an annulus
    # Interior, masked-overlap, edge-clipped, and fully off-mosaic positions.
    positions = [(64.0, 48.0), (20.0, 50.0), (2.0, 3.0), (500.0, 500.0)]
    masks = CircularAnnulus(positions, r_in=6.0, r_out=11.0).to_mask(method="center")

    for ann in masks:
        image = ann.to_image(sci.shape)
        ref_values = sci[(image > 0.0) & valid] if image is not None else np.array([])
        med, std, n_pix = _estimate_local_background(sci, ann, ~valid, sigma_clip=3.0)
        assert n_pix == ref_values.size
        if ref_values.size >= 8:
            _, ref_med, ref_std = sigma_clipped_stats(ref_values, sigma=3.0, maxiters=5)
            assert med == pytest.approx(float(ref_med), rel=1e-12)
            assert std == pytest.approx(float(ref_std), rel=1e-12)
        else:
            assert (med, std) == (0.0, 0.0)


def test_sky_aperture_photometry_never_allocates_full_mosaic_images(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Per-source background must stay O(annulus area); 175 MP scans depend on it."""
    from photutils.aperture import ApertureMask

    def _forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("ApertureMask.to_image allocates a full mosaic per source")

    monkeypatch.setattr(ApertureMask, "to_image", _forbidden)
    ra_deg, dec_deg = 110.83237, -73.45447
    hdr = _make_wcs_header(ra_deg, dec_deg, pixel_scale_arcsec=0.063, size=121)
    sci, err, wht = _inject_point_source_ujy(size=121, pixel_scale_arcsec=0.063, total_flux_ujy=5.0)
    meas = measure_sky_aperture_band(
        BandMosaic("F444W", sci, hdr, err=err, wht=wht), [(ra_deg, dec_deg)]
    )[0]
    assert meas.is_detection
    assert meas.flux_ujy == pytest.approx(5.0, rel=0.03)


def test_classify_sed_colors_dropout_and_extremely_red_object() -> None:
    """Dropout and Extremely Red Object triage classes must follow physical color rules."""
    dropout_bands = {
        "F277W": BandMeasurement("F277W", 2.786, 0.01, 0.02, 0.5, None, None, 27.50, False),
        "F356W": BandMeasurement("F356W", 3.563, 0.40, 0.03, 13.3, 24.90, 0.08, None, True),
        "F444W": BandMeasurement("F444W", 4.421, 0.65, 0.04, 16.2, 24.37, 0.07, None, True),
    }
    colors, color_errs, sed_class, _ = classify_sed_colors(dropout_bands)
    assert sed_class == SEDClass.DROPOUT_CANDIDATE
    assert colors["F277W-F356W"] is None
    assert colors["F356W-F444W"] == pytest.approx(0.53)
    assert color_errs["F356W-F444W"] == pytest.approx(math.hypot(0.08, 0.07))

    ero_bands = {
        "F277W": BandMeasurement("F277W", 2.786, 0.15, 0.02, 7.5, 25.96, 0.14, None, True),
        "F356W": BandMeasurement("F356W", 3.563, 0.35, 0.02, 17.5, 25.04, 0.06, None, True),
        "F444W": BandMeasurement("F444W", 4.421, 0.60, 0.03, 20.0, 24.45, 0.05, None, True),
    }
    ero_colors, _, ero_class, _ = classify_sed_colors(ero_bands)
    assert ero_class == SEDClass.EXTREMELY_RED_OBJECT
    assert ero_colors["F277W-F444W"] == pytest.approx(1.51)


def test_measure_multiband_seds_and_export_triage_report(tmp_path: Path) -> None:
    """End-to-end multi-band SED measurement and JSON/Markdown report export."""
    ra_deg, dec_deg = 110.83, -73.45
    hdr = _make_wcs_header(ra_deg, dec_deg, pixel_scale_arcsec=0.063, size=101)
    f277_sci, err, wht = _inject_point_source_ujy(101, 0.063, total_flux_ujy=1.0)
    f356_sci, _, _ = _inject_point_source_ujy(101, 0.063, total_flux_ujy=2.0)
    f444_sci, _, _ = _inject_point_source_ujy(101, 0.063, total_flux_ujy=3.5)

    mosaics = [
        BandMosaic("F277W", f277_sci, hdr, err=err, wht=wht),
        BandMosaic("F356W", f356_sci, hdr, err=err, wht=wht),
        BandMosaic("F444W", f444_sci, hdr, err=err, wht=wht),
    ]
    seds = measure_multiband_seds(mosaics, [(ra_deg, dec_deg)])
    assert len(seds) == 1
    assert seds[0].sed_class == SEDClass.EXTREMELY_RED_OBJECT

    cand = AnomalyCandidate(
        rank=1,
        ra_deg=ra_deg,
        dec_deg=dec_deg,
        x_px=50.0,
        y_px=50.0,
        anomaly_score=5.5,
        status="KNOWN",
        best_match=CatalogMatch("NED", "TEST_LENS", "G_Lens", 0.05, redshift=3.23),
        matches=(),
        esasky_url="https://sky.esa.int/esasky/",
        aladin_url="https://aladin.cds.unistra.fr/AladinLite/",
    )
    vet = ArtifactVettingResult(
        verdict=VettingVerdict.CLEAN_ASTRO,
        spike_linearity_score=0.4,
        border_continuation_ratio=0.1,
        chord_occupancy=0.15,
        dominant_angle_deg=45.0,
        valid_pixel_fraction=1.0,
        reason="Clean source",
    )

    json_path = tmp_path / "triage.json"
    md_path = tmp_path / "triage.md"
    export_triage_report([cand], [vet], seds, json_path=json_path, markdown_path=md_path)

    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(loaded) == 1
    assert loaded[0]["vetting"]["verdict"] == "CLEAN_ASTRO"
    assert loaded[0]["sed"]["sed_class"] == "EXTREMELY_RED_OBJECT"

    md_text = md_path.read_text(encoding="utf-8")
    assert "F277W (AB)" in md_text
    assert "EXTREMELY_RED_OBJECT" in md_text
    assert "z=3.230" in md_text
