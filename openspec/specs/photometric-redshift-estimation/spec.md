# photometric-redshift-estimation Specification

## Purpose
Provide analytical multi-template Bayesian photometric redshift (`photo-z`) estimation across Roman WFI and JWST NIRCam/MIRI filters alongside zero-disk HTTP `Range` (`206 Partial Content`) remote FITS sub-mosaic streaming for early-universe Lyman-break dropout verification.

## Requirements

### Requirement: Analytical Rest-Frame SED Templates and Redshifted Flux Prediction
The system SHALL evaluate physically motivated rest-frame spectral energy distributions across Roman WFI and JWST NIRCam/MIRI pivot wavelengths, modeling intergalactic medium Lyman-alpha (`0.1216 µm`) and Lyman-limit (`0.0912 µm`) absorption, the Balmer/`4000 Å` break, the `1.6 µm` stellar bump, wide-band `[OIII]+Hβ` and `Hα` nebular emission boosts, and UV/optical dust attenuation.

#### Scenario: High-redshift Lyman break suppresses flux blueward of redshifted 1216 Angstroms
- **WHEN** `evaluate_rest_template_fnu` evaluates a template at redshift `z = 9.0` (where Lyman-alpha shifts to `1.216 µm`) across `F090W` (`0.901 µm`) and `F200W` (`1.990 µm`)
- **THEN** the predicted flux density $F_\nu$ in `F090W` is suppressed by more than `98%` relative to `F200W`

### Requirement: Maximum-Likelihood Template Grid Fitting and Posterior Redshift Estimation
The system SHALL fit observed `CandidateSED` flux densities (`flux_ujy`, `flux_err_ujy`, including non-detections and negative-flux noise measurements) over a configurable redshift grid `z_grid` using analytical inverse-variance scale optimization, returning a normalized posterior $P(z)$, `z_best`, `68%` credible interval (`z_low_68`, `z_high_68`), `p_high_z` ($P(z \ge z_{\text{high}})$), `best_template`, `model_fluxes_ujy`, and `chi2_reduced`.

#### Scenario: Accurate photo-z recovery for synthetic high-redshift Lyman-break dropout
- **WHEN** `estimate_candidate_photoz` fits a synthetic 6-band JWST NIRCam `CandidateSED` (`F090W`..`F444W`) generated at true redshift `z_true = 8.5` (undetected in `F090W`, breaking across `F115W`/`F150W`, detected in `F200W`..`F444W`)
- **THEN** `PhotoZEstimate.z_best` recovers `z_true` within `|z_best - 8.5| <= 0.6`, `p_high_z` (`z >= 6.0`) exceeds `0.90`, and `posterior` sums to `1.0`

#### Scenario: Intermediate-redshift 1.6-micron stellar bump recovery
- **WHEN** `estimate_candidate_photoz` fits a multi-band SED exhibiting a Balmer break and `1.6 µm` stellar bump peaking in `F356W`/`F444W` at `z_true = 1.5`
- **THEN** `PhotoZEstimate.z_best` falls within `[1.0, 2.2]` and selects an evolved/reddened template rather than a `z > 6` Lyman-break solution

#### Scenario: Batch photometric redshift estimation preserves candidate order
- **WHEN** `estimate_photoz_batch` is called on a list of `N` `CandidateSED` records
- **THEN** it returns `N` `PhotoZEstimate` records in exact input order

### Requirement: Zero-Disk HTTP Byte-Range FITS Sub-Mosaic Streaming
The system SHALL index multi-extension remote FITS headers via HTTP `Range` (`206 Partial Content`) requests (`index_remote_fits`) and stream WCS-calibrated `SCI`, `ERR`, and `WHT` sub-mosaics (`stream_remote_band_submosaic`) with exact `CRPIX1`/`CRPIX2` pixel offsets and zero local disk storage.

#### Scenario: Streamed remote sub-mosaic recovers identical WCS aperture flux density
- **WHEN** `stream_remote_band_submosaic` extracts a sky-centered sub-mosaic from an indexed multi-HDU FITS resource
- **THEN** WCS sky-aperture photometry on the streamed `BandMosaic` matches full-mosaic photometry within `< 0.01 µJy` and out-of-footprint coordinates raise `ValueError`
