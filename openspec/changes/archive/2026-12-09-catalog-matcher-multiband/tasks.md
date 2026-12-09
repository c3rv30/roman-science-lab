# Tasks

## 1. Multi-Band Anomaly Engine (`src/roman_lab/multiband_detector.py`)

- [x] 1.1 Implement `align_multiband_arrays`, `measure_multiband_photometry`, `preprocess_multiband_cutouts`, `MultiBandCutoutAutoencoder`, `train_multiband_autoencoder`, `score_multiband_anomalies`, `select_spatially_distinct_indices`, and `project_latent_pca_2d` in `src/roman_lab/multiband_detector.py` with full type hints, guard clauses, and English docstrings.
- [x] 1.2 Add `tests/test_multiband_detector.py` covering alignment, aperture photometry + `ERR` S/N, color-preserving noise-suppressed preprocessing, 4-stage `GroupNorm` CAE shapes & reproducibility, chromatic outlier ranking, spatial NMS, and 2D PCA projection; verify `uv run pytest tests/test_multiband_detector.py -v` passes.

## 2. Astronomical Catalog Cross-Matcher (`src/roman_lab/catalog_matcher.py`)

- [x] 2.1 Implement `CatalogMatch`, `AnomalyCandidate`, `pixels_to_sky_coords`, `query_simbad_cone` (IVOA ADQL/TAP JSON with mirror fallback), `query_ned_cone` (NED `0.4.12+` & legacy schema support), `crossmatch_candidates`, and `export_candidates_report` in `src/roman_lab/catalog_matcher.py`.
- [x] 2.2 Add offline mocked unit tests in `tests/test_catalog_matcher.py` covering WCS conversion, SIMBAD TAP parsing & mirror fallback, NED parsing & empty results, `KNOWN` vs. `UNCATALOGED CANDIDATE` classification, ESASky/Aladin URL generation, and JSON/Markdown report export; verify `uv run pytest tests/test_catalog_matcher.py -v` passes.

## 3. Public API Integration & Real-Data Discovery Hunt

- [x] 3.1 Re-export all new public symbols from `roman_lab.multiband_detector` and `roman_lab.catalog_matcher` in `src/roman_lab/__init__.py` via `__all__` and refactor `scripts/stephans_quintet_multiband_hunt.py` to reuse the promoted `roman_lab` APIs cleanly.
- [x] 3.2 Implement and run `scripts/deep_field_discovery_hunt.py` performing live SIMBAD + NASA NED cross-matching on real NASA JWST **SMACS 0723 Deep Field** top anomalies, generating a discovery report (`docs/reports/smacs0723_discovery_report.md` & `outputs/smacs0723_discovery_report.json`) and curated visual discovery figure (`docs/figures/discovery_crossmatch_summary.png`).

## 4. Documentation & Full Quality Gate

- [x] 4.1 Update `README.md` and `docs/LEARNING_GUIDE.md` with Phase 3 API documentation, live SIMBAD/NED discovery findings, and embedded curated figure.
- [x] 4.2 Run `uv run ruff check .`, `uv run ruff format --check .`, and `uv run pytest -v` and verify all checks and tests pass with zero failures.
