# discovery-verification Specification

## Purpose
Provide publication-grade forensic verification of astronomical anomaly candidates by auditing Roman Level-3 variance and PSF anomalies, confirming repeatability across Level-2 exposures with clean data-quality flags, cross-matching deeper multi-wavelength archives, comparing against historical optical imaging over a ~10-year baseline, and synthesizing an auditable verdict dossier.

## Requirements

### Requirement: Roman Level-3 Variance Spike and Sub-PSF Forensic Audit
The system SHALL audit a candidate's local cutout on a calibrated Level-3 mosaic for single-exposure Poisson variance spikes, sub-PSF sharpness, and contributing exposure count while handling image boundaries and non-finite pixels defensively.

#### Scenario: Single-exposure cosmic ray triggers variance spike flag
- **WHEN** a candidate cutout contains a sharp peak whose local `var_poisson` ratio relative to the surrounding background annulus exceeds the cosmic-ray threshold while science flux increases modestly across a compact 2x2 drizzled footprint
- **THEN** the L3 forensic audit flags `is_variance_spike = True` and reports finite `var_poisson_ratio`, `flux_contrast_ratio`, `peak_concentration`, and `n_contributing_exposures`

#### Scenario: Genuine astrophysical source passes L3 variance audit
- **WHEN** a candidate cutout contains a resolved galaxy or PSF-sampled point source whose `var_poisson` scales smoothly with signal and shows no anomalous variance excess
- **THEN** the L3 forensic audit returns `is_variance_spike = False` and `is_sub_psf_spike = False`

#### Scenario: Boundary cutouts, NaN/Inf values, and missing auxiliary planes
- **WHEN** a candidate lies near a mosaic edge, contains `NaN`/`Inf` pixels in `data` or `var_poisson`, or the mosaic omits `var_poisson` or `context`
- **THEN** non-finite pixels are masked without raising exceptions, out-of-bounds slices are safely clipped, and unavailable planes yield `None` metrics rather than fabricated values

### Requirement: Roman Level-3 Context Bitmask to Level-2 Exposure Provenance Decoding
The system SHALL decode the Level-3 `context` bitmask at any sky or pixel coordinate against `meta.resample.members` to enumerate the exact constituent Level-2 exposures that contributed to that pixel.

#### Scenario: Multi-plane 32-bit context bitmask decodes exact member filenames
- **WHEN** a multi-plane `uint32` `context` cube has set bits across planes `0` and `1` at a candidate pixel
- **THEN** the decoder returns the exact subset of `meta.resample.members` filenames whose bit index `(plane * 32 + bit)` is set, preserving order and ignoring out-of-range bits

#### Scenario: Zero context bits at unexposed mosaic border
- **WHEN** all context bit planes at a coordinate are zero
- **THEN** the decoder returns an empty list of contributing Level-2 exposures

### Requirement: Roman Level-2 Multi-Exposure and Data-Quality Verification
The system SHALL verify whether a candidate appears across independent Level-2 exposures with clean data-quality flags (`dq == 0`), using lightweight `*_wcs.asdf` sidecars to locate detector coordinates and observation timestamps before sampling `*_cal.asdf` exposures.

#### Scenario: Real source confirmed across multiple clean dithered exposures
- **WHEN** a candidate is detected above the SNR threshold with `dq == 0` at distinct detector coordinates across at least the minimum required number of Level-2 exposures
- **THEN** the L2 audit reports `n_clean_detections >= min_clean_detections`, records per-exposure detector names, pixel coordinates, timestamps, and DQ bitmasks, and marks multi-exposure repeatability as confirmed

#### Scenario: Single-exposure cosmic ray or flagged detector defect rejected
- **WHEN** flux appears in only one Level-2 exposure or carries non-zero `dq` bits (such as `JUMP_DET`, `OUTLIER`, `HOT`, or `DO_NOT_USE`) while remaining exposures measure background noise
- **THEN** the L2 audit records the non-zero DQ flags and reports `n_clean_detections < min_clean_detections`

#### Scenario: Candidate falls outside an exposure's WCS bounding box
- **WHEN** projecting `(RA, Dec)` through an exposure's `wcs_l2` places the pixel outside the detector bounds
- **THEN** that exposure is skipped safely without raising an indexing error

### Requirement: Resilient Deep Multi-Survey Archive Cross-Matching
The system SHALL cross-match candidate sky coordinates against deep optical, near-infrared, mid-infrared, and astrometric surveys (DES DR2, Gaia DR3, CatWISE2020, and VHS DR5) using resilient mirror fallback and graceful degradation on upstream outages.

#### Scenario: Multi-survey query returns standardized matches sorted by separation
- **WHEN** deep-survey endpoints return valid tabular responses within the cone radius
- **THEN** the cross-matcher parses survey name, catalog identifier, separation in arcseconds, band magnitudes, star/galaxy classifier, and proper motion into standardized match records sorted by separation

#### Scenario: Primary VizieR mirror fails and secondary mirror succeeds
- **WHEN** the first configured VizieR mirror times out or returns an HTTP error and a fallback mirror succeeds
- **THEN** the query transparently falls back to the working mirror and returns parsed matches

#### Scenario: Invalid search radius raises ValueError
- **WHEN** `radius_arcsec <= 0`
- **THEN** the cross-matcher raises a `ValueError`

#### Scenario: Graceful degradation during partial upstream outage
- **WHEN** all mirrors for one survey fail while remaining surveys succeed
- **THEN** the failed survey records an explicit unavailable status without aborting remaining surveys or failing the run

### Requirement: Historical Optical Cutout Retrieval and Baseline Comparison
The system SHALL retrieve historical optical FITS cubes and preview cutouts (Legacy Surveys DR10 `g, r, i, z`, ~2014–2019 baseline) for a candidate position, handle 2D/3D FITS layouts and non-finite pixels safely, and compute historical optical aperture signal-to-noise.

#### Scenario: Historical griz FITS cube yields per-band optical SNR
- **WHEN** Legacy Surveys DR10 returns a valid `(4, H, W)` FITS cube containing `g, r, i, z` bands with valid WCS
- **THEN** the system measures central aperture flux and background-annulus noise in each band (sanitizing any `NaN`/`Inf` pixels) and reports peak historical optical SNR and detection status

#### Scenario: FITS cutout unavailable or blank footprint
- **WHEN** the historical cutout service fails or returns an all-zero / non-finite cube outside survey coverage
- **THEN** the system records historical coverage as unavailable without crashing the verification pipeline

### Requirement: Composite Forensic Verdict Synthesis and Dossier Export
The system SHALL synthesize L3 variance forensics, L2 multi-exposure provenance, deep-archive cross-matches, and historical optical comparison into an auditable categorical verdict and export machine-readable JSON and Markdown dossiers.

#### Scenario: Cosmic ray classified as ARTIFACT_COSMIC_RAY
- **WHEN** L3 flags an extreme `var_poisson` / sub-PSF spike or L2 confirms flux in only one exposure with non-zero DQ
- **THEN** the composite verdict is `ARTIFACT_COSMIC_RAY` (or `ARTIFACT_SINGLE_EXPOSURE` when unflagged in L3) with an explicit quantitative rationale

#### Scenario: Multi-exposure confirmed astrophysical source classified accurately
- **WHEN** a candidate passes L3 variance checks and L2 multi-exposure `dq == 0` confirmation, and matches deep optical/NIR/MIR archives or shows a physically consistent red/optically-dark SED
- **THEN** the composite verdict is `VERIFIED_ASTRO` with full provenance and survey counterpart summaries

#### Scenario: Bright optical Roman detection absent in deep historical optical imaging
- **WHEN** a candidate is confirmed across multiple clean L2 exposures in Roman optical `F062` far brighter than the Legacy Surveys DR10 optical limit yet exhibits no detection in historical `g/r/i/z` imaging or deep catalogs
- **THEN** the composite verdict is `TRANSIENT_OR_MOVER_CANDIDATE` flagged for human follow-up

#### Scenario: Forensic dossier exported to JSON and Markdown
- **WHEN** verification results are exported to JSON and Markdown paths
- **THEN** valid JSON serializes all numeric metrics, L2 exposure records, and survey matches, and the Markdown report presents a clean summary table of verdicts, rationales, and provenance
