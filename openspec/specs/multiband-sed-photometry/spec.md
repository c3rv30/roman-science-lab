# multiband-sed-photometry Specification

## Purpose
Provide WCS-aligned forced sky-aperture multi-band AB photometry with local sigma-clipped sky subtraction, exact FITS `PIXAR_SR` flux calibration, quadrature uncertainty propagation, `3σ` upper limits, astrophysical SED color/dropout triage, and structured JSON/Markdown reporting.

## Requirements

### Requirement: Calibrated JWST Flux Density and AB Magnitude Conversion
The system SHALL convert integrated surface-brightness sums in `MJy/sr` using FITS pixel solid angle (`PIXAR_SR`) into physical flux density in microjanskys (`µJy`) and AB magnitudes (`m_AB = 23.90 - 2.5 * log10(F_uJy)`).

#### Scenario: Exact conversion from MJy/sr sum to uJy and AB magnitude
- **WHEN** `mjysr_sum_to_ujy` and `ujy_to_ab_mag` are called with a known pixel sum and `PIXAR_SR`
- **THEN** `flux_ujy` equals `pixel_sum * 1e12 * pixar_sr` and `ab_mag` equals `23.90 - 2.5 * log10(flux_ujy)` within floating-point precision

#### Scenario: Non-positive flux yields no finite AB magnitude
- **WHEN** `ujy_to_ab_mag` is called with zero or negative flux
- **THEN** it returns `None` rather than raising a domain error or emitting `NaN`

### Requirement: WCS-Aligned Forced Sky-Aperture Multi-Band Photometry
The system SHALL measure forced circular aperture fluxes with local sigma-clipped annular sky subtraction across arbitrarily scaled or rotated FITS mosaics using ICRS `(RA, Dec)` sky coordinates.

#### Scenario: Multi-band forced photometry across different WCS pixel scales
- **WHEN** `measure_sky_aperture_band` measures a source at `(ra_deg, dec_deg)` on mosaics with different pixel scales (e.g., NIRCam SW `0.031"/px` and LW `0.063"/px`)
- **THEN** the aperture and background annulus are evaluated in physical arcseconds via FITS WCS, returning consistent calibrated `flux_ujy`, propagated quadrature `flux_err_ujy`, and `snr`

#### Scenario: Non-detection reports 3-sigma AB upper limit
- **WHEN** a source has `snr < snr_detection_threshold` (default `3.0`) in a filter with positive uncertainty
- **THEN** `BandMeasurement.is_detection` is `False`, `ab_mag` is `None`, and `upper_limit_ab_mag` equals `ujy_to_ab_mag(snr_detection_threshold * flux_err_ujy)`

### Requirement: Color-Index Calculation, SED Triage Classification, and Reporting
The system SHALL derive multi-band color indices with propagated photometric uncertainties, classify candidates into interpretable astrophysical regimes, and export structured JSON and Markdown triage reports.

#### Scenario: Dropout and Extremely Red Object classification
- **WHEN** `classify_sed_colors` evaluates a candidate strongly detected (`S/N >= 5`) in a redder filter but undetected (`< 3σ`) in a bluer filter with `m_blue_limit - m_red >= 1.0`
- **THEN** it classifies the candidate as `DROPOUT_CANDIDATE`; and when detected across red and blue bands with `m_blue - m_red >= 1.0`, it classifies the candidate as `EXTREMELY_RED_OBJECT`

#### Scenario: Exporting combined vetting and multi-band SED triage reports
- **WHEN** `export_triage_report` is called with candidate metadata, `ArtifactVettingResult` records, and `CandidateSED` measurements
- **THEN** it writes a valid UTF-8 JSON report and a GitHub-Flavored Markdown table containing rank, status, artifact verdict, per-band AB magnitudes / upper limits, colors, and SED classification
