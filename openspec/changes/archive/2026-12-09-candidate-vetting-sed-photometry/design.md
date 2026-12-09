# Design: Automated Diffraction-Spike Vetting & WCS Multi-Band AB Photometry

## Context

Phase 3 surfaced 16 distinct SMACS 0723 anomalies (`5 KNOWN`, `11 UNCATALOGED`). Two practical astrophysical requirements emerged:
1. Automatically separate straight JWST hexagonal diffraction spikes crossing cutouts from genuine localized or curved galaxies/lensing arcs.
2. Perform WCS-calibrated forced aperture photometry across multiple JWST NIRCam bands (`F277W`, `F356W`, `F444W`, extensible to SW `F090W`/`F150W`/`F200W`) in physical units (`µJy`, `m_AB`) with local background subtraction and FITS `ERR` propagation.

## Decisions

### 1. Diffraction-Spike Vetting Algorithm (`src/roman_lab/artifact_vetting.py`)
A straight diffraction spike traversing a `(64, 64)` cutout differs geometrically from both compact galaxies and curved lensing arcs in two simultaneous ways:
- **Linear ridge continuity across the frame**: Sampling rotated parallel strips (discrete Radon projection over `0°..175°` in `5°` steps) of a background-subtracted, positive-clipped cutout reveals a sharp peak in the maximum-vs-median line integral (`spike_linearity_score`) at `dominant_angle_deg`.
- **Border-to-border persistence (`border_continuation_ratio`)**: Along the strongest linear ridge passing through the peak line, a stellar diffraction spike maintains elevated flux (`> 2.5σ_bg`) into the outer border ring (`r >= 0.72 * half_size` on BOTH sides or strong continuous fraction `>= 0.70` along the entire chord of the cutout), whereas a compact galaxy or curved gravitational lensing arc drops back to sky background near the borders.
- Combining both criteria (`spike_linearity_score >= threshold` AND `border_continuation_ratio >= threshold` AND high chord occupancy) cleanly flags straight spikes at any orientation while keeping curved arcs and bright elliptical galaxies as `CLEAN_ASTRO`.

### 2. WCS Forced Sky-Aperture AB Photometry (`src/roman_lab/sed_photometry.py`)
- Uses `photutils.aperture.SkyCircularAperture` (default `r = 0.35"`) and `SkyCircularAnnulus` (`r_in = 0.65"`, `r_out = 1.05"`) converted to each mosaic's native pixel frame via `aperture.to_pixel(wcs)`.
- Local background per pixel is estimated with sigma-clipped median (`astropy.stats.sigma_clipped_stats`, `sigma=3.0`) over finite, positive-weight pixels inside the annulus, avoiding contamination from neighboring deep-field galaxies.
- Flux uncertainty propagates BOTH FITS `ERR` map quadrature inside the circular aperture AND the background-estimation variance (`N_ap^2 * sigma_bg^2 / N_ann`) in quadrature:
  `sigma_sum = sqrt(sum(err_i^2) + N_ap * sigma_bg^2 * (1 + N_ap / N_ann))` (standard astronomical CCD/IR aperture error equation).
- Flux calibration reads `PIXAR_SR` directly from the FITS `SCI` header (falling back to pixel area computed from WCS `proj_plane_pixel_area` if absent), converting `MJy/sr` sums to `µJy` via `F_uJy = sum_mjysr * 1e12 * pixar_sr` and `m_AB = 23.90 - 2.5 * log10(F_uJy)`.
- When `S/N < 3.0`, `is_detection = False` and `upper_limit_ab_mag = ujy_to_ab_mag(3.0 * flux_err_ujy)`.

### 3. Clean-Code & Scientific-Visualization Standards
- Keep functions short, typed, single-responsibility, with explicit dataclasses (`ArtifactVettingResult`, `BandMeasurement`, `CandidateSED`, `ApertureConfig`, `VettingConfig`).
- Figures use Okabe-Ito colorblind-safe palette paired with distinct marker shapes (circles vs. diamonds vs. triangles/X), explicit uncertainty error bars, downward/rightward arrows for `3σ` upper limits, and honest labeling of spike-contaminated objects.

## Risks / Trade-offs
- **Crowded Cluster Core**: In SMACS 0723's cluster core, intracluster light (ICL) and close neighbors can elevate local annuli; sigma-clipped median annulus subtraction mitigates neighbor bias while keeping computation fast (< 2s for 16 targets × 3 bands).
- **No PSF Homogenization**: `F277W` (`FWHM ~ 0.092"`), `F356W` (`~0.116"`), and `F444W` (`~0.145"`) have slightly different PSF widths; using a `0.35"` radius aperture (`~2.4–3.8× FWHM`) encloses ~80–85% of point-source flux consistently across LW bands with small (~0.05 mag) aperture-correction residuals, which we explicitly note in the report for scientific honesty.
