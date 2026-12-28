# Proposal

## Why

Unsupervised GPU anomaly detection on real Nancy Grace Roman Space Telescope (WFI) First-Light mosaics surfaces genuinely compelling extragalactic candidates alongside subtle instrumental impostors that survive standard Level-3 (`romancal`) mosaicking and diffraction-spike vetting — notably single-exposure cosmic rays or hot pixels (such as Abell 3128 Colab L4 candidate `#1`, which exhibits a `120x` `var_poisson` spike inside a `2x2` drizzled L3 pixel block despite `14` contributing exposures). Reaching publication-grade (RNAAS / IAU TNS / ApJ) scientific certainty requires a dedicated forensic verification engine that proves whether any candidate is a real astrophysical source, a single-exposure instrumental artifact, a previously cataloged object in deeper optical/NIR/MIR surveys, or a genuine ~10-year transient/proper-motion candidate.

## What Changes

- Introduce a new `roman_lab.verification` module (re-exported through `roman_lab.__init__`) providing four composable forensic pillars:
  1. **Roman L3 Forensic Variance & PSF Audit**: Inspect local `data`, `var_poisson`, `var_rnoise`, `weight`, and `context` bitmasks on L3 `_coadd.asdf` mosaics to detect cosmic-ray / hot-pixel Poisson variance spikes (`var_poisson` excess ratio), sub-PSF sharpness (`peak-to-3x3 concentration` / `2x2` native-pixel boxiness), and exact contributing L2 exposure counts.
  2. **Roman L2 Multi-Exposure & DQ Provenance Audit**: Decode the exact contributing L2 `*_cal.asdf` filenames directly from L3 `context` bitmasks + `meta.resample.members`, pre-inspect lightweight `~50 KB` `*_wcs.asdf` sidecars on STScI S3 (`wcs_l2`, detector SCA, `start_time`), selectively fetch a dither-diverse subset of L2 `*_cal.asdf` files, and verify per-exposure SNR and `dq == 0` (`roman_datamodels.dqflags.pixel`) repeatability across independent dithers/detectors.
  3. **Resilient Multi-Survey Deep-Archive Cross-Match**: Query deeper external catalogs beyond SIMBAD/NED — **DES DR2** (`II/371/des_dr2`), **Gaia DR3** (`I/355/gaiadr3`), **CatWISE2020** (`II/365/catwise`), and **VHS DR5** (`II/367/vhs_dr5`) — via VizieR ASU-TSV with automatic mirror fallback (`vizier.cfa.harvard.edu`, `vizier.cds.unistra.fr`) and ESA Gaia TAP fallback, returning standardized `DeepSurveyMatch` records with optical/NIR/MIR magnitudes and proper motions.
  4. **Historical Optical Cutout & ~10-Year Baseline Comparison**: Fetch calibrated **Legacy Surveys DR10** (`~2014–2019` DECam `g, r, i, z`) FITS cubes and RGB JPEG stamps around candidate sky coordinates, measure historical optical aperture significance, and synthesize a structured `VerificationVerdict` (`VERIFIED_ASTRO`, `ARTIFACT_COSMIC_RAY`, `ARTIFACT_SINGLE_EXPOSURE`, `TRANSIENT_OR_MOVER_CANDIDATE`, `INCONCLUSIVE`).
- Add comprehensive offline unit tests (`tests/test_verification.py`) using synthetic L3/L2 ASDF data models, synthetic `context` bitmasks, and mocked HTTP/VizieR/Legacy-Surveys responses.
- Add an end-to-end live verification script (`scripts/roman_abell3128_verification.py`) auditing our highest-interest Abell 3128 candidates (double parallel arc `#2`, uncataloged ERO `#9`, both `F062` optical-dropout galaxies, Colab L4 uncataloged candidates `#2/#3/#4`, and Colab L4 `#1` cosmic ray as a negative control), archiving publication-grade figures (`docs/figures/`) and a verification dossier (`docs/reports/`).

### In Scope
- Pure numerical L3 variance/PSF forensics and `context` bitmask decoding (`roman_lab.verification`).
- Network/disk I/O adapters for STScI S3 L2 `*_wcs.asdf` / `*_cal.asdf` inspection, VizieR ASU-TSV multi-survey cross-matching, and Legacy Surveys DR10 FITS/JPEG cutout retrieval, all with injectable fetchers/downloaders for fast offline testing.
- Composite candidate verdict logic and JSON/Markdown forensic dossier export.
- Live forensic audit of real Abell 3128 Roman WFI First-Light candidates with visually audited figures and documentation updates (`README.md`, `docs/LEARNING_GUIDE.md`, `CHANGELOG.md`).

### Out of Scope
- Automated submission to IAU TNS, Minor Planet Center (MPC), or journal portals (human review remains mandatory before any public claim).
- Full-frame reprocessing of Roman L1/L2 exposures via `romancal` or PSF-subtraction difference imaging (`HOTPANTS`/`ZOGY`) across entire 25 MP skycells.
- Running a second Roman First-Light Colab target (Fornax A / Carina) — planned as a follow-up after this verification capability ships.
- Breaking changes to existing `roman_lab` APIs (`roman_asdf`, `catalog_matcher`, `artifact_vetting`, `sed_photometry`).

## Capabilities

### New Capabilities
- `discovery-verification`: Forensic verification of astronomical anomaly candidates combining Roman L3 variance/PSF diagnostics, L2 multi-exposure `DQ == 0` provenance checks, resilient deep-survey cross-matching (DES DR2, Gaia DR3, CatWISE2020, VHS DR5), historical optical cutout comparison (~10-year baseline), and composite verdict dossier export.

### Modified Capabilities
<!-- No existing capability requirements are changing. -->

## Impact

- **New Source Module**: `src/roman_lab/verification.py`
- **Public API Exports**: `src/roman_lab/__init__.py` (adds verification dataclasses, enum, and functions; backwards-compatible)
- **Tests**: `tests/test_verification.py` (offline synthetic & mocked test suite)
- **Live Verification Script & Evidence**: `scripts/roman_abell3128_verification.py`, `docs/figures/roman_abell3128_forensic_*.png`, `docs/reports/roman_abell3128_verification.md`
- **Documentation**: `README.md`, `docs/LEARNING_GUIDE.md`, `CHANGELOG.md`, `pyproject.toml` (release `0.7.0`)
- **Dependencies**: Uses existing project dependencies (`numpy`, `astropy`, `asdf`, `roman-datamodels`, `requests`, `matplotlib`); no new third-party packages required.
