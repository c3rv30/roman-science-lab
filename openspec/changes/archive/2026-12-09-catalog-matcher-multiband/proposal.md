# Proposal: Multi-Band Anomaly Engine & Astronomical Catalog Cross-Matcher

## Why
Phase 2 (`v0.2.0`) proved that self-supervised PyTorch Convolutional Autoencoders can surface extraordinary real astrophysical anomalies on NASA JWST mosaics—from edge-on background spirals and gravitational lensing arcs to shock-excited molecular hydrogen ($H_2$) knots in Stephan's Quintet. However, two critical capabilities are still missing from the core `roman_lab` library:
1. Our multi-band 3-channel CAE (`GroupNorm`), `ERR`-calibrated aperture photometry, noise-suppressed joint color preprocessing, spatial Non-Maximum Suppression (NMS), and 2D PCA latent manifold projection currently live inside a standalone demo script rather than reusable, unit-tested library APIs.
2. Identifying whether an unsupervised anomaly is a **known cataloged object** (with an official astronomical ID, spectral/morphological type, and redshift $z$) or a genuine **`UNCATALOGED CANDIDATE`** currently requires manual lookup.

## What Changes
- **Promote Multi-Band Anomaly Engine (`src/roman_lab/multiband_detector.py`)**:
  - `align_multiband_arrays`: Aligns multi-filter 2D mosaics to a shared bounding box.
  - `measure_multiband_photometry`: Local-sky-subtracted `photutils` aperture photometry across arbitrary bands with optional `ERR`-calibrated S/N calculation.
  - `preprocess_multiband_cutouts`: Noise-suppressed joint `asinh` normalization of `(N, C, H, W)` cutout cubes preserving physical inter-band color ratios.
  - `MultiBandCutoutAutoencoder`: Shape-adaptive 4-stage `GroupNorm` multi-channel PyTorch Convolutional Autoencoder.
  - `train_multiband_autoencoder` & `score_multiband_anomalies`: Reproducible GPU/CPU training (`AdamW` + `CosineAnnealingLR` + `MSELoss`) and 3-component anomaly scoring (reconstruction MSE + latent distance + chromatic residual).
  - `select_spatially_distinct_indices` & `project_latent_pca_2d`: Spatial NMS and exact SVD 2D latent manifold projection.
- **Add Live Astronomical Catalog Cross-Matcher (`src/roman_lab/catalog_matcher.py`)**:
  - Frozen dataclasses `CatalogMatch` and `AnomalyCandidate`.
  - `pixels_to_sky_coords`: WCS `(x, y)` → ICRS `(RA, Dec)` conversion.
  - `query_simbad_cone`: Resilient IVOA ADQL/TAP JSON cone search with automatic mirror fallback (`simbad.cfa.harvard.edu` → `simbad.cds.unistra.fr`).
  - `query_ned_cone`: NASA/IPAC NED cone search via `astroquery.ipac.ned.Ned` supporting both `astroquery 0.4.12+` and legacy schemas.
  - `crossmatch_candidates` & `export_candidates_report`: Dual-catalog SIMBAD + NED cross-matching, `KNOWN` vs. `UNCATALOGED CANDIDATE` classification, ESASky/Aladin deep links, and JSON/Markdown discovery reports.
- **Public API & Offline Testing**:
  - Re-export the new public symbols in `src/roman_lab/__init__.py` (`__all__`).
  - Add fast offline unit test suites (`tests/test_multiband_detector.py` and `tests/test_catalog_matcher.py`) with mocked TAP/NED responses and synthetic multi-band data.
- **Real-Data Discovery Hunt Demo**:
  - Add `scripts/deep_field_discovery_hunt.py` running live SIMBAD + NED cross-matching against our real NASA JWST `SMACS 0723` deep-field and `Stephan's Quintet` 3-band anomalies, exporting a real discovery catalog report and annotated figure.

## Impact
- **Capabilities added**: `multiband-anomaly-engine`, `catalog-cross-matching`.
- **Dependencies**: Zero new third-party dependencies (uses existing `torch`, `astropy`, `photutils`, `astroquery`, `numpy`).
- **Backwards compatibility**: 100% additive; all existing 13 public symbols and 69 tests remain unchanged.
