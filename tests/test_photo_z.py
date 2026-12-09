"""Offline unit tests for analytical SED templates and photometric redshift (photo-z) estimation."""

from __future__ import annotations

import numpy as np
import pytest

from roman_lab.photo_z import (
    PhotoZConfig,
    TemplateFamily,
    build_template_grid,
    estimate_candidate_photoz,
    estimate_photoz_batch,
    evaluate_rest_template_fnu,
)
from roman_lab.sed_photometry import (
    FILTER_PIVOT_MICRONS,
    BandMeasurement,
    CandidateSED,
    classify_sed_colors,
    ujy_to_ab_mag,
)

NIRCAM_6_BANDS: tuple[str, ...] = ("F090W", "F150W", "F200W", "F277W", "F356W", "F444W")


def _build_synthetic_sed(
    bands: tuple[str, ...],
    true_z: float,
    family: TemplateFamily,
    peak_flux_ujy: float = 0.35,
    noise_ujy: float = 0.008,
    seed: int = 42,
) -> CandidateSED:
    """Create a realistic synthetic multi-band CandidateSED at ``true_z``."""
    rng = np.random.default_rng(seed)
    waves = np.array([FILTER_PIVOT_MICRONS[b] for b in bands], dtype=np.float64)
    clean_flux = peak_flux_ujy * evaluate_rest_template_fnu(waves, redshift=true_z, family=family)

    meas_map: dict[str, BandMeasurement] = {}
    for bname, wl, f_true in zip(bands, waves, clean_flux, strict=True):
        f_obs = float(f_true + rng.normal(0.0, noise_ujy))
        snr = f_obs / noise_ujy
        is_det = snr >= 3.0 and f_obs > 0.0
        ab_mag = ujy_to_ab_mag(f_obs) if is_det else None
        ab_err = (1.0857 / snr) if is_det else None
        upper_lim = None if is_det else ujy_to_ab_mag(3.0 * noise_ujy)
        meas_map[bname] = BandMeasurement(
            band=bname,
            wavelength_um=float(wl),
            flux_ujy=f_obs,
            flux_err_ujy=noise_ujy,
            snr=snr,
            ab_mag=ab_mag,
            ab_mag_err=ab_err,
            upper_limit_ab_mag=upper_lim,
            is_detection=is_det,
        )

    colors, color_errs, sed_class, note = classify_sed_colors(meas_map)
    return CandidateSED(
        ra_deg=110.83,
        dec_deg=-73.45,
        bands=meas_map,
        colors=colors,
        color_errs=color_errs,
        sed_class=sed_class,
        triage_note=note,
    )


def test_lyman_break_suppresses_f090w_at_z9() -> None:
    """At z=9.0 (Lya at 1.216 um), F090W (0.901 um) flux must be suppressed by >98%."""
    waves = np.array([FILTER_PIVOT_MICRONS["F090W"], FILTER_PIVOT_MICRONS["F200W"]])
    fnu = evaluate_rest_template_fnu(
        waves, redshift=9.0, family=TemplateFamily.LYMAN_BREAK_STARBURST
    )
    assert fnu[0] / fnu[1] < 0.02

    with pytest.raises(ValueError, match=">= 0"):
        evaluate_rest_template_fnu(waves, redshift=-0.1)


def test_photoz_recovers_z8p5_lyman_break_dropout_from_6_bands() -> None:
    """6-band NIRCam SED at z_true=8.5 must yield z_best near 8.5 and P(z >= 6) > 0.90."""
    sed = _build_synthetic_sed(
        NIRCAM_6_BANDS,
        true_z=8.5,
        family=TemplateFamily.NEBULAR_EMISSION_GALAXY,
        peak_flux_ujy=0.30,
        noise_ujy=0.007,
        seed=7,
    )
    est = estimate_candidate_photoz(sed)

    assert abs(est.z_best - 8.5) <= 0.6
    assert est.p_high_z > 0.90
    assert est.z_low_68 <= est.z_best <= est.z_high_68
    assert sum(est.posterior) == pytest.approx(1.0)
    assert set(est.model_fluxes_ujy.keys()) == set(NIRCAM_6_BANDS)


def test_photoz_recovers_z1p5_evolved_balmer_and_stellar_bump() -> None:
    """6-band NIRCam SED with 1.6 um bump at z_true=1.5 must recover z_best in [1.0, 2.1]."""
    sed = _build_synthetic_sed(
        NIRCAM_6_BANDS,
        true_z=1.50,
        family=TemplateFamily.BALMER_BREAK_EVOLVED,
        peak_flux_ujy=1.20,
        noise_ujy=0.015,
        seed=11,
    )
    est = estimate_candidate_photoz(sed)

    assert 1.0 <= est.z_best <= 2.1
    assert est.p_high_z < 0.05
    assert est.best_template == TemplateFamily.BALMER_BREAK_EVOLVED


def test_estimate_photoz_batch_and_empty_inputs() -> None:
    """Batch estimator should preserve input order and handle empty band dictionaries safely."""
    sed_high = _build_synthetic_sed(
        NIRCAM_6_BANDS, true_z=9.5, family=TemplateFamily.LYMAN_BREAK_STARBURST, seed=19
    )
    sed_low = _build_synthetic_sed(
        NIRCAM_6_BANDS, true_z=1.4, family=TemplateFamily.BALMER_BREAK_EVOLVED, seed=23
    )

    batch = estimate_photoz_batch([sed_high, sed_low], config=PhotoZConfig(z_step=0.1))
    assert len(batch) == 2
    assert batch[0].z_best > 8.0
    assert batch[1].z_best < 2.5

    empty_sed = CandidateSED(
        ra_deg=0.0,
        dec_deg=0.0,
        bands={},
        colors={},
        color_errs={},
        sed_class=sed_low.sed_class,
        triage_note="empty",
    )
    empty_est = estimate_candidate_photoz(empty_sed)
    assert np.isnan(empty_est.chi2_reduced)
    assert estimate_photoz_batch([]) == []

    z_grid, cube, families = build_template_grid(np.array([0.9, 1.5, 2.0]))
    assert cube.shape == (len(families), z_grid.size, 3)
