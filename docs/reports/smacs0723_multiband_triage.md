# SMACS 0723 Deep Field — Automated Spike Vetting & 3-Band JWST NIRCam AB Triage Report

- **Total Candidates Triaged:** 16
- **Clean Astrophysical Sources (`CLEAN_ASTRO`):** 13
- **Diffraction-Spike Flagged (`SPIKE_CONTAMINATED`):** 3
- **High-Priority Red / Dropout Candidates:** 0

> Photometry uses WCS-aligned `SkyCircularAperture` (`r = 0.35"`) with sigma-clipped local sky annulus subtraction (`0.65"–1.05"`), FITS `PIXAR_SR` `MJy/sr -> µJy` calibration, and quadrature `ERR` + sky variance propagation. No PSF homogenization is applied (~0.05 mag residual aperture correction across LW bands).

| Rank | Catalog Status | Artifact Verdict | F277W (AB) | F356W (AB) | F444W (AB) | F277W-F444W | SED Class | Notes |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| #1 | **KNOWN** ExtGal (z=1.082) | `CLEAN_ASTRO` | 24.37 ± 0.01 | 24.32 ± 0.01 | 24.56 ± 0.01 | -0.18 ± 0.01 | `BLUE_OR_FLAT` | Blue/flat continuum (F277W-F444W = -0.18 mag) |
| #2 | **UNCATALOGED** | `CLEAN_ASTRO` | 25.35 ± 0.03 | 25.79 ± 0.05 | 26.20 ± 0.09 | -0.85 ± 0.09 | `BLUE_OR_FLAT` | Blue/flat continuum (F277W-F444W = -0.85 mag) |
| #3 | **UNCATALOGED** | `CLEAN_ASTRO` | 24.68 ± 0.01 | 24.70 ± 0.01 | 24.73 ± 0.01 | -0.05 ± 0.01 | `BLUE_OR_FLAT` | Blue/flat continuum (F277W-F444W = -0.05 mag) |
| #4 | **UNCATALOGED** | `CLEAN_ASTRO` | 24.48 ± 0.00 | 24.95 ± 0.01 | 25.29 ± 0.01 | -0.81 ± 0.01 | `BLUE_OR_FLAT` | Blue/flat continuum (F277W-F444W = -0.81 mag) |
| #5 | **KNOWN** ExtGal (z=1.500) | `CLEAN_ASTRO` | 23.76 ± 0.13 | 23.26 ± 0.09 | 23.32 ± 0.09 | +0.44 ± 0.16 | `RED_GALAXY` | Reddened SED (F277W-F444W = +0.44 mag) |
| #6 | **UNCATALOGED** | `CLEAN_ASTRO` | 24.54 ± 0.01 | 24.56 ± 0.01 | 24.41 ± 0.01 | +0.13 ± 0.01 | `BLUE_OR_FLAT` | Blue/flat continuum (F277W-F444W = +0.13 mag) |
| #7 | **UNCATALOGED** | `CLEAN_ASTRO` | 24.78 ± 0.01 | 24.74 ± 0.01 | 24.71 ± 0.01 | +0.07 ± 0.01 | `BLUE_OR_FLAT` | Blue/flat continuum (F277W-F444W = +0.07 mag) |
| #8 | **UNCATALOGED** | `SPIKE_CONTAMINATED` | 24.92 ± 0.02 | 25.16 ± 0.02 | 25.30 ± 0.02 | -0.37 ± 0.03 | `BLUE_OR_FLAT` | [F356W] Linear edge-to-edge diffraction ray at 90 deg (linearity=1.95 sigma, border=0.90, occupancy=0.96) |
| #9 | **KNOWN** G_Lens (z=3.230) | `CLEAN_ASTRO` | 25.09 ± 0.06 | 25.17 ± 0.04 | 25.21 ± 0.04 | -0.12 ± 0.07 | `BLUE_OR_FLAT` | Blue/flat continuum (F277W-F444W = -0.12 mag) |
| #10 | **UNCATALOGED** | `SPIKE_CONTAMINATED` | 25.10 ± 0.01 | 25.19 ± 0.01 | 25.57 ± 0.02 | -0.47 ± 0.02 | `BLUE_OR_FLAT` | [F356W] Linear edge-to-edge diffraction ray at 26 deg (linearity=8.51 sigma, border=1.00, occupancy=1.00) |
| #11 | **UNCATALOGED** | `SPIKE_CONTAMINATED` | 25.15 ± 0.01 | 25.04 ± 0.01 | 25.08 ± 0.01 | +0.07 ± 0.02 | `BLUE_OR_FLAT` | [F277W] Linear edge-to-edge diffraction ray at 90 deg (linearity=13.91 sigma, border=1.00, occupancy=1.00) |
| #12 | **UNCATALOGED** | `CLEAN_ASTRO` | 25.19 ± 0.02 | 25.05 ± 0.01 | 25.08 ± 0.02 | +0.11 ± 0.02 | `BLUE_OR_FLAT` | Blue/flat continuum (F277W-F444W = +0.11 mag) |
| #13 | **UNCATALOGED** | `CLEAN_ASTRO` | 23.58 ± 0.01 | 24.06 ± 0.01 | 24.38 ± 0.01 | -0.80 ± 0.02 | `BLUE_OR_FLAT` | Blue/flat continuum (F277W-F444W = -0.80 mag) |
| #14 | **KNOWN** G_Lens (z=1.270) | `CLEAN_ASTRO` | 23.93 ± 0.05 | 23.87 ± 0.03 | 24.05 ± 0.03 | -0.12 ± 0.06 | `BLUE_OR_FLAT` | Blue/flat continuum (F277W-F444W = -0.12 mag) |
| #15 | **UNCATALOGED** | `CLEAN_ASTRO` | 24.71 ± 0.01 | 24.77 ± 0.01 | 25.11 ± 0.01 | -0.40 ± 0.02 | `BLUE_OR_FLAT` | Blue/flat continuum (F277W-F444W = -0.40 mag) |
| #16 | **KNOWN** ExtGal (z=1.482) | `CLEAN_ASTRO` | 23.70 ± 0.02 | 23.61 ± 0.02 | 23.59 ± 0.02 | +0.10 ± 0.03 | `BLUE_OR_FLAT` | Blue/flat continuum (F277W-F444W = +0.10 mag) |
