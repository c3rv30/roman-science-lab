# Change: Automated Diffraction-Spike Vetting & WCS Multi-Band AB Photometry (Phase 4)

## Why

In Phase 3 (`v0.3.0`), the unsupervised discovery pipeline on Webb's First Deep Field (SMACS 0723, `NIRCam F356W`) confirmed 5 high-redshift galaxies in NASA/IPAC NED (including gravitationally lensed galaxies up to `z = 3.230`) and flagged 11 `UNCATALOGED CANDIDATE` patches. Visual inspection revealed two critical scientific gaps before any uncataloged candidate can be prioritized for follow-up:

1. **Automated Artifact & Diffraction-Spike Triage**: Bright JWST foreground stars cast crisp hexagonal diffraction spikes that traverse distant galaxies (e.g., SMACS 0723 `#8` and `#11`), creating high autoencoder reconstruction errors that mimic genuine morphological anomalies unless filtered quantitatively without discarding curved gravitationally lensed arcs.
2. **Physical Multi-Band Fluxes, AB Magnitudes, & Color Classification**: Single-band pixel counts cannot distinguish faint foreground galaxies from Extremely Red Objects (EROs), high-redshift Balmer/Lyman-break dropouts, or dusty galaxies. Measuring calibrated flux density (`µJy`), AB magnitudes (`m_AB`), propagated FITS `ERR` uncertainties, and `3σ` upper limits across multiple JWST NIRCam bands (`F277W`, `F356W`, `F444W`) via sky-coordinate forced apertures (`SkyCircularAperture` + local `SkyCircularAnnulus`) turns raw cutouts into quantitative Spectral Energy Distributions (SEDs).

## What Changes

- Add `src/roman_lab/artifact_vetting.py`:
  - `VettingVerdict` enum (`CLEAN_ASTRO`, `SPIKE_CONTAMINATED`, `EDGE_OR_ARTIFACT`).
  - `ArtifactVettingResult` frozen dataclass with quantitative diagnostics (`verdict`, `spike_linearity_score`, `border_continuation_ratio`, `dominant_angle_deg`, `valid_pixel_fraction`, `reason`).
  - `vet_cutout_artifact` and `vet_cutout_batch` combining border-to-border Radon/line-profile ridge continuity, 2D FFT directional anisotropy, and valid-pixel coverage to separate straight JWST diffraction spikes from localized or curved astrophysical sources.
- Add `src/roman_lab/sed_photometry.py`:
  - `BandMeasurement` and `CandidateSED` frozen dataclasses storing calibrated `flux_ujy`, `flux_err_ujy`, `snr`, `ab_mag`, `ab_mag_err`, `upper_limit_ab_mag`, `is_detection`, derived color indices (`colors`, `color_errs`), and `sed_class` (`DROPOUT_CANDIDATE`, `EXTREMELY_RED_OBJECT`, `RED_GALAXY`, `BLUE_OR_FLAT`, `UNCONSTRAINED`).
  - `mjysr_sum_to_ujy` and `ujy_to_ab_mag` implementing exact STScI JWST `PIXAR_SR` flux-density and AB-magnitude conversion.
  - `measure_sky_aperture_band` performing WCS-aware forced `SkyCircularAperture` photometry with sigma-clipped local `SkyCircularAnnulus` background subtraction and quadrature `ERR` uncertainty propagation.
  - `measure_multiband_seds` and `classify_sed_colors` evaluating multi-filter SEDs, `3σ` upper limits, NIRCam color indices, and physical triage classes.
  - `export_triage_report` producing structured JSON and publication-ready Markdown candidate triage tables.
- Export new public APIs from `src/roman_lab/__init__.py`.
- Add comprehensive offline unit tests in `tests/test_artifact_vetting.py` and `tests/test_sed_photometry.py`.
- Add real NASA JWST pipeline script `scripts/smacs0723_candidate_triage.py` executing automated vetting and 3-band NIRCam (`F277W`, `F356W`, `F444W`) forced AB photometry across all 16 SMACS 0723 candidates, generating curated visual evidence and `docs/reports/smacs0723_multiband_triage.md`.

## Impact

- Affected specs: New capabilities `artifact-vetting` and `multiband-sed-photometry`.
- Affected code: `src/roman_lab/artifact_vetting.py`, `src/roman_lab/sed_photometry.py`, `src/roman_lab/__init__.py`, `scripts/smacs0723_candidate_triage.py`, `tests/test_artifact_vetting.py`, `tests/test_sed_photometry.py`.
- Backward compatibility: Purely additive; all 28 existing `roman_lab` public exports and 86 existing tests remain unchanged.
