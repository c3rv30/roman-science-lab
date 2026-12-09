# artifact-vetting Specification

## Purpose
Provide automated, physics-based cutout vetting that flags mosaic-edge coverage defects and straight, border-spanning stellar diffraction spikes (single-band and multi-band chromatic rays) while preserving genuine galaxies and curved gravitational lensing arcs.

## Requirements

### Requirement: Quantitative Cutout Artifact and Diffraction-Spike Vetting
The system SHALL evaluate astronomical cutouts for edge/coverage defects and straight, border-spanning stellar diffraction spikes without misclassifying localized galaxies or curved gravitational lensing arcs.

#### Scenario: Clean compact galaxy or curved lensing arc passes vetting
- **WHEN** `vet_cutout_artifact` evaluates a well-covered cutout containing a localized elliptical galaxy or curved lensing arc whose signal fades before reaching opposite cutout boundaries
- **THEN** it returns an `ArtifactVettingResult` with `verdict == VettingVerdict.CLEAN_ASTRO` and finite diagnostic metrics (`spike_linearity_score`, `border_continuation_ratio`, `dominant_angle_deg`, `valid_pixel_fraction`)

#### Scenario: Straight border-spanning diffraction spike is flagged
- **WHEN** `vet_cutout_artifact` evaluates a cutout traversed edge-to-edge by a narrow, high-contrast straight diffraction ray (at any JWST hexagonal or detector axis angle)
- **THEN** it returns an `ArtifactVettingResult` with `verdict == VettingVerdict.SPIKE_CONTAMINATED` and a human-readable `reason`

#### Scenario: Mosaic edge or missing-coverage cutout is flagged
- **WHEN** `vet_cutout_artifact` evaluates a cutout whose finite/valid pixel fraction falls below the minimum coverage threshold (via explicit `valid_mask` or non-finite values)
- **THEN** it returns an `ArtifactVettingResult` with `verdict == VettingVerdict.EDGE_OR_ARTIFACT`

#### Scenario: Batch cutout vetting preserves ordering
- **WHEN** `vet_cutout_batch` is called on an `(N, H, W)` cutout stack
- **THEN** it returns a list of `N` `ArtifactVettingResult` instances in exact input order
