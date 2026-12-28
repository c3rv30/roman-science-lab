# Tasks

## 1. Pure Forensic Core & L3 Diagnostics (`roman_lab.verification`)

- [x] 1.1 Create `src/roman_lab/verification.py` with `VerificationVerdict`, `VerificationConfig`, `L3ForensicMetrics`, `L2ExposureCheck`, `L2ProvenanceAudit`, `DeepSurveyMatch`, `HistoricalCutoutResult`, and `CandidateVerificationDossier` dataclasses plus `decode_context_members` and `audit_l3_variance_psf`; verify with offline unit tests in `tests/test_verification.py` covering cosmic-ray `var_poisson` spikes, clean PSF sources, multi-plane `uint32` bitmasks, mosaic-edge clipping, NaN/Inf masking, and missing `var_poisson`/`context` planes (`uv run pytest tests/test_verification.py -k "l3 or context"`).
- [x] 1.2 Implement pure L2 cutout measurement (`measure_l2_exposure_cutout` with `roman_datamodels.dqflags.pixel` flag decoding), `select_diverse_l2_members`, `parse_vizier_asu_tsv`, `measure_historical_optical_cutout` (supporting 2D and `(4, H, W)` FITS cubes with NaN/Inf sanitization), and `synthesize_verification_verdict`; verify every verdict branch (`VERIFIED_ASTRO`, `ARTIFACT_COSMIC_RAY`, `ARTIFACT_SINGLE_EXPOSURE`, `TRANSIENT_OR_MOVER_CANDIDATE`, `INCONCLUSIVE`) via unit tests (`uv run pytest tests/test_verification.py -k "l2_cutout or vizier_parse or historical_cutout or verdict"`).

## 2. Network & Disk I/O Boundary + Public API Exports

- [x] 2.1 Implement disk and network adapters in `src/roman_lab/verification.py` with injectable fetchers/downloaders: `load_l3_forensic_planes`, `fetch_l2_wcs_metadata`, `audit_l2_exposures_for_candidate`, `query_deep_surveys` (VizieR ASU-TSV with mirror fallback for DES DR2, Gaia DR3, CatWISE2020, VHS DR5 + ESA Gaia TAP fallback + graceful partial-outage reporting), `fetch_legacy_survey_cutout` (FITS + JPEG with local caching), and `export_verification_dossier` (JSON + Markdown); verify mirror fallback, invalid radius `ValueError`, out-of-bounds WCS skipping, partial outage handling, and dossier serialization with offline mocked tests (`uv run pytest tests/test_verification.py`).
- [x] 2.2 Re-export all public `roman_lab.verification` symbols cleanly in `src/roman_lab/__init__.py` (`__all__` sorted alphabetically) and verify imports plus full static quality checks (`uv run ruff check . && uv run ruff format --check . && uv run pytest -v`).

## 3. Live Abell 3128 Forensic Verification Audit & Evidence Artifacts

- [x] 3.1 Author and run `scripts/roman_abell3128_verification.py` against cached real 5-band Roman WFI Abell 3128 L3 mosaics (`data/roman_abell3128/`), STScI S3 L2 `*_wcs.asdf` / diverse `*_cal.asdf` exposures, live VizieR CfA deep surveys, and Legacy Surveys DR10 historical `g, r, i, z` cutouts across our priority candidates (double parallel arc `#2`, uncataloged ERO `#9`, both `F062` optical-dropout galaxies, Colab L4 uncataloged candidates `#2/#3/#4`, and Colab L4 `#1` cosmic ray negative control); verify the script exits cleanly, classifies Colab L4 `#1` as `ARTIFACT_COSMIC_RAY`, and confirms astrophysical candidates across clean `DQ == 0` L2 dithers.
- [x] 3.2 Generate, visually audit (high-resolution inspection), and archive publication-grade figures in `docs/figures/` (`roman_abell3128_forensic_l2_proof.png` showing L3 `var_poisson` & individual L2 dither stamps with `DQ` flags, and `roman_abell3128_forensic_10yr_baseline.png` showing DES/Legacy Surveys DR10 `~2015` vs. Roman WFI `Oct 2026` stamps and deep-survey counterparts) alongside the Markdown audit report `docs/reports/roman_abell3128_verification.md`; verify every figure renders cleanly with zero clipped labels or overlapping annotations.

## 4. Documentation & End-to-End Integration Verification

- [x] 4.1 Update `README.md`, `docs/LEARNING_GUIDE.md` (Section 4.20 covering L3 variance forensics, L2 `context` bitmasks, `DQ` flags, deep-survey cross-matching, and ~10-year optical baselines), `CHANGELOG.md`, and `pyproject.toml` (`0.7.0`); verify every file link and documented example matches actual module symbols and file paths.
- [x] 4.2 Run the complete integration validation suite (`uv run ruff check . && uv run ruff format --check . && uv run pytest -v && openspec validate --all`) and verify zero lint errors, zero test failures, and zero OpenSpec validation errors or warnings.

## Workflow follow-up

- Archive the completed `roman-discovery-verification` OpenSpec change (`openspec archive`) and sync `openspec/specs/discovery-verification/spec.md`.
- Merge `feat/roman-discovery-verification` into `develop` (`--no-ff`) and cut Gitflow release `v0.7.0` on `main` after review.
- Proceed to the follow-up visual Roman First-Light Colab target (`Fornax A` `PID 1060` or `Carina` `PID 1059`).
