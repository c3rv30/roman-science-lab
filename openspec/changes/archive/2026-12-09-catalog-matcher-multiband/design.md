# Design: Multi-Band Anomaly Engine & Astronomical Catalog Cross-Matcher

## Architecture Overview
Phase 3 splits cleanly into two cohesive, single-responsibility modules inside `src/roman_lab/`:

1. **`src/roman_lab/multiband_detector.py`**
   - Promotes the battle-tested multi-band discoveries from Stephan's Quintet into clean, validated, unit-tested library APIs:
     - `align_multiband_arrays`: Crops 2D bands/weights/errors to shared `(min_h, min_w)`.
     - `measure_multiband_photometry`: Uses `photutils.aperture.CircularAperture` + `CircularAnnulus` for local-background-subtracted fluxes and optional `ERR`-calibrated S/N ratios.
     - `preprocess_multiband_cutouts`: Converts `(N, C, H, W)` cubes to noise-suppressed `[0.0, 1.0]` `float32` using a **shared per-cutout scale across all `C` channels** so physical infrared colors are preserved while sub-`sigma_floor` background static does not dominate MSE.
     - `MultiBandCutoutAutoencoder`: 4-stage strided `Conv2d` + `GroupNorm` + `LeakyReLU` encoder (`S → S/16`) and symmetric `ConvTranspose2d` + `GroupNorm` + `Sigmoid` decoder. Uses `GroupNorm` (divisible channel counts `24/48/96/128` with `6/8/8/8` groups) to prevent sparse-background decoder collapse without batch-size instability (`B=1` safe!).
     - `train_multiband_autoencoder` & `score_multiband_anomalies`: Reproducible `AdamW` + `CosineAnnealingLR` + `MSELoss` + gradient clipping, plus 3-term standardized scoring (`0.45 * z_recon + 0.35 * z_latent + 0.20 * z_chromatic`).
     - `select_spatially_distinct_indices` (greedy Euclidean spatial NMS) and `project_latent_pca_2d` (exact NumPy SVD).

2. **`src/roman_lab/catalog_matcher.py`**
   - Frozen standard-library `@dataclass(frozen=True)` models (`CatalogMatch`, `AnomalyCandidate`) keep zero extra dependencies while offering crisp JSON serialization via `dataclasses.asdict`.
   - **Why direct IVOA ADQL/TAP JSON for SIMBAD instead of `astroquery.simbad.Simbad`:** Live testing against `astroquery 0.4.12` showed `simbad.cds.unistra.fr/simbad/sim-tap/capabilities` returning HTTP 404 during VOSI pre-flight, whereas direct synchronous IVOA TAP queries (`https://<mirror>/simbad/sim-tap/sync?request=doQuery&lang=adql&format=json&query=...`) with automatic fallback (`simbad.cfa.harvard.edu` → `simbad.cds.unistra.fr`) succeed in < 1 second with zero extra round-trips.
   - **Dual-catalog coverage (`SIMBAD` + `NASA/IPAC NED`):** SIMBAD excels for stars, X-ray/radio sources, and bright nearby galaxies; NASA NED excels for faint extragalactic galaxies, gravitational lensing arcs, and spectroscopic/photometric redshifts. Combining both provides authoritative `KNOWN` vs. `UNCATALOGED CANDIDATE` classification.
   - **External inspection links:** Every candidate automatically receives direct `esasky_url` (`https://sky.esa.int/esasky/...`) and `aladin_url` (`https://aladin.cds.unistra.fr/AladinLite/...`) links for one-click visual verification on desktop or mobile.

## Error Handling & Testability
- All network calls in `query_simbad_cone` and `query_ned_cone` are isolated behind clean helper functions so `tests/test_catalog_matcher.py` runs 100% offline using `monkeypatch` without ever hitting the network.
- Invalid dimensions, negative radii, empty catalogs, and degenerate variance vectors are rejected cleanly with explicit `ValueError` guards or safe finite zero fallbacks.
