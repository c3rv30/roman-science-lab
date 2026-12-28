# Changelog

All notable changes to `roman-science-lab` are documented in this file.

## [0.8.0] - 2026-12-28

### Added
- **Scalable Multi-Skycell Transient, Supernova & High-Proper-Motion Discovery Hunter (`roman_lab.transient_hunter`)**:
  - Added 22 new public API symbols (`DiscoveryClass`, `HuntConfig`, `RichL4Source`, `DualBandL4Pair`, `ReferenceCatalogSource`, `SkyBotMatch`, `L2DriftResult`, `TransientCandidate`, `SkycellHuntSummary`, `filter_compact_l4_sources`, `match_dual_band_l4_sources`, `classify_skycell_orphans`, `parse_bulk_reference_tsv`, `parse_skybot_response`, `measure_l2_astrometric_drift`, `load_rich_roman_l4_parquet`, `discover_paired_l4_skycells`, `fetch_bulk_skycell_reference`, `query_skybot_cone`, `hunt_skycell_transients`, `escalate_candidates_to_forensics`, `export_hunt_dossier`), expanding `roman_lab.__all__` to **112 exported symbols**.
  - **Dual-Band L4 Mining & Sub-PSF Quality Filtering**: Reads full 80-column STScI `romancal 1.2.0` Parquet catalogs (and minimal schemas), enforces calibrated `min_fwhm_px = 0.35`, finite `aper04_flux`, clean flags, and `F062 <-> F158 <= 0.35"` KD-tree coincidence before issuing network requests.
  - **Bulk Per-Skycell Reference Matching (`~1,000x` speedup)**: Automatically queries **DES DR2** (`Dec < -30°`) or **Pan-STARRS DR1** (`Dec >= -30°`) paired with **Gaia DR3** over an entire `3.4'` skycell in one VizieR CfA call, then classifies Roman-only orphans into `SUPERNOVA_CANDIDATE`, `HIGH_PM_MOVER_CANDIDATE` (vanished `~2015` blink-dipole partner), or `ORPHAN_OPTICAL_TRANSIENT`.
  - **Solar System Screening & Two-Tier Phase 7 Forensics**: Integrates **IMCCE SkyBoT** cone searches (`HTTP 204` & timeout safe), L2 inter-exposure astrometric drift measurement (`measure_l2_astrometric_drift`), Tier-1 Legacy Surveys DR10 `~2015` blink checks, and Tier-2 exact-visit Roman L3 `var_poisson` + L2 `DQ == 0` provenance verification.
- **Live 100-Skycell Multi-Program Discovery Hunt (`scripts/roman_transient_hunt.py`)**:
  - Scanned **100 paired `F062 + F158` Roman skycells (`~0.59 deg²`)** across **Abell 3128 (`PID 1061`)**, **Fornax A (`PID 1060`)**, **COSMOS (`PID 1049`)**, and **DES-6Band (`PID 1062`)**, mining **`576,820`** Roman sources against **`108,146`** bulk reference objects down to **`117`** bulk orphans — all **`117/117`** verified as historical sources (`0` false positives!).
  - Blindly recovered real high-proper-motion ultracool star **`P1049_149p03x29y45_L9` (`Gaia DR3 3836369311111664128`, `F062 = 18.33`, `F062 - F158 = +3.19`)** via its `2.23"` blink dipole, matching Gaia DR3 astrometry (`μ = 206.16 mas/yr`, predicted `10.86`-yr shift `2.24"`) to `< 0.02"`.
  - Exposed and archived two systematic `romancal 1.2.0` detector leaks surviving naive dual-band L4 flags: cross-hemisphere permanent `HOT` pixel **`WFI18 (2317, 1052)` (`DQ = 2048`)** and dead/saturated snowball ring **`WFI18 (1515, 3459)` (`var_poisson = 67,275x`)**.
  - Archived visually audited publication figures `docs/figures/roman_transient_hunt_funnel.png` and `docs/figures/roman_transient_hunt_blink_board.png` plus `docs/reports/roman_transient_hunt.md`.
- **Testing & OpenSpec Governance**:
  - Added 9 comprehensive offline unit tests in `tests/test_transient_hunter.py` plus single-exposure `0/1` `HOT`-pixel regression coverage in `tests/test_verification.py` (**150 total tests passing**).
  - Synced `openspec/specs/transient-mover-hunting/spec.md` (**13/13 validated specs with zero warnings**).

### Fixed
- **Single-Exposure `0/1` `HOT`-Pixel Rejection (`roman_lab.verification.synthesize_verification_verdict`)**: Strictly rejects candidates with `n_checked_exposures >= 1` and `n_clean_detections == 0` as `ARTIFACT_COSMIC_RAY` (when `DQ` flags or L3 variance spikes exist) or `ARTIFACT_SINGLE_EXPOSURE`, preventing 1-exposure-deep edge-strip `HOT` pixels from slipping through as `TRANSIENT_OR_MOVER_CANDIDATE`.

## [0.7.0] - 2026-12-28

### Added
- **Forensic Discovery Verification Engine (`roman_lab.verification`)**:
  - Added 25 new public API symbols (`VerificationVerdict`, `VerificationConfig`, `L3ForensicPlanes`, `L3ForensicMetrics`, `L2WCSMetadata`, `L2ExposureCheck`, `L2ProvenanceAudit`, `DeepSurveyMatch`, `DeepSurveyQueryResult`, `HistoricalCutoutResult`, `CandidateVerificationDossier`, `decode_context_members`, `decode_roman_dq_flags`, `audit_l3_variance_psf`, `select_diverse_l2_members`, `measure_l2_exposure_cutout`, `parse_vizier_asu_tsv`, `measure_historical_optical_cutout`, `synthesize_verification_verdict`, `load_l3_forensic_planes`, `fetch_l2_wcs_metadata`, `audit_l2_exposures_for_candidate`, `query_deep_surveys`, `fetch_legacy_survey_cutout`, `export_verification_dossier`), expanding `roman_lab.__all__` to **90 exported symbols**.
  - **Pillar 1 — L3 Variance & Sub-PSF Forensics**: Computes local `var_poisson / bg_median`, `variance_to_flux_excess`, `3x3 / 7x7` peak concentration, and zero-network `dm.context` multi-plane `uint32` bitmask decoding against `meta.resample.members`.
  - **Pillar 2 — L2 Multi-Dither & `DQ == 0` Provenance Audit**: Pre-inspects `~50 KB` `*_wcs.asdf` sidecars on STScI S3 (`wcs_l2`, detector SCA, `start_time`), selects detector- and dither-diverse `*_cal.asdf` exposures, and verifies per-exposure SNR plus `roman_datamodels.dqflags.pixel` bitmasks.
  - **Pillar 3 — Resilient Deep Multi-Survey Cross-Matching**: Queries **DES DR2**, **Gaia DR3**, **CatWISE2020**, and **VHS DR5** via VizieR ASU-TSV with mirror fallback (`vizier.cfa.harvard.edu`, `vizier.cds.unistra.fr`), ESA Gaia Archive TAP fallback, and graceful partial-outage recording.
  - **Pillar 4 — ~10-Year Historical Optical Cutout Comparison & Verdict Synthesis**: Fetches/caches Legacy Surveys DR10 (`~2014–2019` DECam `g, r, i, z`) FITS cubes and RGB cutouts, synthesizes auditable verdicts (`VERIFIED_ASTRO`, `ARTIFACT_COSMIC_RAY`, `ARTIFACT_SINGLE_EXPOSURE`, `TRANSIENT_OR_MOVER_CANDIDATE`, `INCONCLUSIVE`), and exports JSON + Markdown dossiers.
- **Live Abell 3128 Forensic Verification Audit (`scripts/roman_abell3128_verification.py`)**:
  - Audited 8 priority real Roman WFI Abell 3128 targets (`7` astrophysical candidates + `1` negative control) with **8/8 accurate verdicts** and zero upstream survey errors:
    - Caught negative control `Colab L4 #1` red-handed as **`ARTIFACT_COSMIC_RAY`** (`119.0x` L3 `var_poisson` spike, `v/f = 72.41x`, `center_dq = 2048 [HOT]` on `WFI01 #0001`, `0/4` clean L2 detections across `WFI02/WFI04/WFI05`, `DR10 SNR = -1.27`).
    - Confirmed all **7/7 genuine astrophysical systems** (`VERIFIED_ASTRO`) across independent `DQ == 0` Roman dithers (`Arc #2`, `ERO #9`, `F062 Dropout #1` resolved via CatWISE2020 `0.77"` `W1 - W2 = +0.92 mag`, compact optically-dark `F062 Dropout #2` at `13.3–16.2σ` across `WFI01/WFI02/WFI05` with `DR10 SNR = -0.06`, and uncataloged Colab L4 galaxies `#2`, `#3`, `#4`).
  - Archived visually audited publication figures `docs/figures/roman_abell3128_forensic_l2_proof.png`, `docs/figures/roman_abell3128_forensic_10yr_baseline.png`, and `docs/reports/roman_abell3128_verification.md`.
- **Testing & OpenSpec Governance**:
  - Added 16 fast offline unit tests in `tests/test_verification.py` (**140 total tests passing**).
  - Synced `openspec/specs/discovery-verification/spec.md` (**12/12 validated specs with zero warnings**).

## [0.6.0] - 2026-12-28

### Added
- **Native Nancy Grace Roman Space Telescope (WFI) ASDF, GWCS, S3 & L4 Parquet Ingestion (`roman_lab.roman_asdf`)**:
  - Added official STScI dependencies (`roman-datamodels`, `asdf`, `gwcs`, `pyarrow`) and 8 new public API symbols (`RomanProductInfo`, `RomanCatalogSource`, `gwcs_to_fits_header`, `load_roman_asdf_band`, `list_roman_s3_products`, `download_roman_skycell`, `load_roman_parquet_catalog`, `crossmatch_roman_l4_catalog`), expanding `roman_lab.__all__` to **65 exported symbols**.
  - Converts Roman `gwcs.WCS` models into FITS-SIP headers (`1.3e-9 arcsec` fidelity on tangent-plane L3 skycells) with exact `PIXAR_SR` so all downstream forced photometry, anomaly detection, and Bayesian `photo-z` engines run seamlessly on native Roman L3 (`_coadd.asdf`) and L2 (`_cal.asdf`) files.
- **Real 5-Band Roman WFI First Light on Abell 3128 (`scripts/roman_abell3128_first_light.py`)**:
  - Ingested all 5 co-aligned Level-3 Roman ASDF bands (`F062`, `F106`, `F146`, `F158`, `F213`, `5000 x 5000 px` = **125.0 MP**) for Program `1061` (`CAR 169.3`), skycell `054m53x61y62`, completing end-to-end in **`53.0 s`** on Apple Silicon `mps`.
  - Validated independent `MJy/sr -> µJy -> m_AB` aperture photometry against NASA/STScI's official Level-4 `romancal 1.2.0` Parquet catalog (`6,281` sources) across **480 matched objects** (`15–24 mag AB`): **`Median Δm = +0.175 mag`, `σ_MAD = 0.098 mag`**.
  - Rejected **22 real 6-vane Roman diffraction spikes** in `11.8 s`, surfaced a double parallel lensing/tidal arc (`#2`), an uncataloged BCG-halo cluster-redshift compact system (`#1`, `z_phot = 0.05`), an uncataloged edge-on Extremely Red Object (`#9`, `F062 - F213 = +3.57 mag`), and **2 complete `F062` optical-dropout galaxies (`F062 > 28.5 -> F213 = 22.73 / 23.57 mag AB`)**.
  - Archived `docs/figures/roman_abell3128_first_light_rgb.png`, `docs/figures/roman_abell3128_top12_gallery_sed.png`, `docs/figures/roman_abell3128_calibration_diagnostics.png`, and `docs/reports/roman_abell3128_first_light.md`.
- **Google Colab Pro (A100) Roman WFI First-Light Explorer (`notebooks/colab_a100_roman_first_light.ipynb`)**:
  - 7-stage notebook with 1-line presets for live public Roman S3 First-Light skycells (`ABELL_3128` 5-band, `FORNAX_A` 4-band, `CARINA` 4-band), official L4 Parquet calibration audit, GPU CAE anomaly hunting, Bayesian `photo-z`, live NED/SIMBAD cross-matching, and `/content/roman_wfi_first_light_results.zip` export.
- **Testing & OpenSpec Governance**:
  - Added offline tests in `tests/test_roman_asdf.py` and expanded `tests/test_notebook.py` (**124 total tests passing in `5.7 s`**).
  - Added `openspec/specs/roman-asdf-ingestion/spec.md` and updated `openspec/specs/colab-a100-orchestration/spec.md` (**11/11 validated specs with zero warnings**).

## [0.5.3] - 2026-12-09

### Performance & UX
- **~53x Faster Chromatic Diffraction-Spike Vetting (`roman_lab.artifact_vetting`)**:
  - Precomputed and cached (`@lru_cache`) flat bilinear sampling indices and weights for all valid Airy-ridge chords on a `(H, W)` cutout, replacing `~5,400` scalar Python loop iterations per cutout with one vectorized NumPy pass plus exact `np.partition` 30th-percentile scoring (`442.6 ms -> 8.34 ms/cutout`; `3,600` cutouts in `30.0 s` instead of `~26–60 min`).
  - Added exact numerical equivalence test against `_evaluate_chord_ridge` in `tests/test_artifact_vetting.py` (**116 total tests passing in `6.2 s`**).
- **Stage 4 Live Progress & Timing (`notebooks/colab_a100_highz_hunter.ipynb`)**:
  - Added flushed `[1/2]` vetting and `[2/2]` photometry progress messages with wall-clock timings so Colab cells never appear frozen.

## [0.5.2] - 2026-12-09

### Fixed
- **Colab Stage 3 LW Drizzle-Drift Alignment (`notebooks/colab_a100_highz_hunter.ipynb`)**:
  - Applied `align_multiband_arrays([f277.sci, f356.sci, f444.sci, f356.wht])` before co-adding `F356W + F444W`, extracting 64×64 cutouts, and composing the Lupton RGB image, resolving the 1-pixel JWST Level-3 drizzle shape mismatch (`F356W (2301, 5062)` vs `F444W (2301, 5061)`) while preserving exact `(0, 0)` pixel anchoring against `f356.header`.
  - Enforced `align_multiband_arrays` usage in `tests/test_notebook.py`.

## [0.5.1] - 2026-12-09

### Fixed
- **~60x Faster 6-Band Forced Aperture Photometry (`roman_lab.sed_photometry`)**:
  - Replaced per-source full-mosaic `ApertureMask.to_image(sci.shape)` allocations inside `measure_sky_aperture_band` with cutout-only `ApertureMask.get_values(sci, mask=~valid_mask)`, cutting Stage 4 background estimation on `~47 MP` JWST NIRCam SW mosaics from `~113 ms/source` to `~1.9 ms/source` (`~40 min -> < 1 min` for 1,200 sources across 6 bands on Colab).
- **Colab High-Redshift Hunter Notebook (`notebooks/colab_a100_highz_hunter.ipynb`)**:
  - Fixed Stage 3 `TypeError` by unpacking `pca_xy, (pc1_var, pc2_var) = project_latent_pca_2d(...)` and annotating PCA axes with explained variance.
  - Updated Stage 1 to always `git pull --ff-only` when re-running on a live Colab VM, check available RAM (`>= 12 GB`) + disk (`>= 15 GB`) under `FULL_6BAND_GPU`, scale `CAE_BATCH_SIZE` by VRAM, silence repetitive `FITSFixedWarning` notices, and print per-stage/total wall-clock timing.
  - Hardened Stage 7 against off-chip SW cutouts, missing band keys in `model_fluxes_ujy`, and non-web Colab backends (such as PyCharm's Colab plugin) during `files.download`.
- **Developer Environment & Regression Tests**:
  - Added `ipykernel` to the `dev` dependency group in `pyproject.toml`.
  - Added regression tests in `tests/test_sed_photometry.py` and `tests/test_notebook.py` (**115 total tests passing**).

## [0.5.0] - 2026-12-09

### Added
- **Bayesian Multi-Template Photometric Redshift Engine (`roman_lab.photo_z`)**:
  - `TemplateFamily` (`LYMAN_BREAK_STARBURST`, `NEBULAR_EMISSION_GALAXY`, `BLUE_CONTINUUM`, `BALMER_BREAK_EVOLVED`, `DUSTY_STAR_FORMING`), `PhotoZConfig`, and `PhotoZEstimate` frozen dataclasses.
  - `evaluate_rest_template_fnu`, `build_template_grid`, `estimate_candidate_photoz`, and `estimate_photoz_batch` modeling Madau IGM Lyman-alpha (`0.1216 µm`) & Lyman-limit (`0.0912 µm`) absorption, Balmer/`4000 Å` breaks, the `1.6 µm` stellar bump, wide-filter `[OIII]+Hβ` and `Hα` nebular emission boosts, and heavily dust-obscured HST-dark (`A_V ~ 3.4`) interlopers with closed-form linear `µJy` scale optimization.
- **Zero-Disk Cloud S3 HTTP Byte-Range FITS Sub-Mosaic Streamer (`roman_lab.remote_fits`)**:
  - `RemoteHDUEntry`, `RemoteFITSIndex`, `index_remote_fits`, and `stream_remote_band_submosaic` enabling zero-disk HTTP `206 Partial Content` `Range` streaming of WCS-calibrated `SCI`/`ERR`/`WHT` sub-mosaics from multi-gigabyte S3 FITS files with exact `CRPIX1`/`CRPIX2` alignment.
  - Public API expanded to **57 exported symbols** in `roman_lab.__all__`.
- **Google Colab Pro (NVIDIA A100) 175-MP High-Redshift Discovery Notebooks**:
  - `notebooks/colab_a100_highz_hunter.ipynb`: 7-stage Ampere `TF32` GPU orchestrator ingesting all 6 calibrated SMACS 0723 NIRCam mosaics (`F090W`..`F444W`, `~175 MP`, `~6 GB`, or zero-disk HTTP Range fallback), training a 32-D `MultiBandCutoutAutoencoder`, running 6-band WCS forced AB photometry & chromatic Airy-ridge spike vetting, fitting Bayesian $P(z)$ across $z = 0.05\text{--}14.0$, cross-matching live against SIMBAD + NASA NED to surface uncataloged $z \ge 6$ Lyman-break dropouts, and packaging `/content/roman_science_lab_a100_results.zip`.
  - Upgraded `notebooks/colab_a100_runner.ipynb` with Stages 6–8 (GPU CAE anomaly hunting, artifact vetting + AB SED `photo-z`, and live SIMBAD/NED cross-matching).
- **Live 6-Band (`0.90–4.42 µm`) JWST NIRSpec Spectroscopic Validation (`scripts/smacs0723_photoz_benchmark.py`)**:
  - Evaluated 8 spectroscopically confirmed SMACS 0723 galaxies (`z_spec = 1.082–8.496`, `σ_NMAD = 0.1065`), recovering all **4 Epoch-of-Reionization NIRSpec galaxies** within `< 8%` (`|Δz|/(1+z) <= 0.079`, `P(z >= 6) = 1.00`): `JWST ERO 04590` ($z_{\text{spec}} = 8.496 \rightarrow z_{\text{phot}} = 7.90$, `F090W > 28.83 mag AB` dropout), `JWST ERO 06355` ($z_{\text{spec}} = 7.664 \rightarrow z_{\text{phot}} = 8.35$), `JWST ERO 10612` ($z_{\text{spec}} = 7.659 \rightarrow z_{\text{phot}} = 8.15$), and `JWST ERO 05144` ($z_{\text{spec}} = 6.379 \rightarrow z_{\text{phot}} = 6.20$), while recovering an exact $z_{\text{phot}} = 1.50$ on `SMACS #5 Giant Arc` ($z_{\text{spec}} = 1.500$) and rejecting HST-dark dusty galaxy `WDF-C-2420` ($z_{\text{spec}} = 2.741$, `P(z >= 6) = 0.00`).
  - Archived `docs/figures/smacs0723_early_universe_6band_dropouts.png`, `docs/figures/smacs0723_photoz_validation.png`, and `docs/reports/smacs0723_photoz_benchmark.md`.
- **Testing & OpenSpec Governance**:
  - Added 10 new offline unit and AST call-signature notebook tests (**111 total tests passing**).
  - Synced `photometric-redshift-estimation` and updated `colab-a100-orchestration` (**10/10 validated specs with zero warnings**).

## [0.4.0] - 2026-12-09

### Added
- **Automated Diffraction-Spike & Coverage Vetting (`roman_lab.artifact_vetting`)**:
  - `VettingVerdict` (`CLEAN_ASTRO`, `SPIKE_CONTAMINATED`, `EDGE_OR_ARTIFACT`), `VettingConfig`, and `ArtifactVettingResult` frozen dataclasses.
  - `vet_cutout_artifact`, `vet_cutout_batch`, and `vet_multiband_cutout_batch` implementing bilateral `±3 px` Airy-ridge chord vetting across all orientations and offsets (`-46%..+46%`) to catch chromatic JWST diffraction spikes without misclassifying thick galaxies or curved gravitational lensing arcs.
- **WCS-Aligned Multi-Band Forced AB Photometry & SED Triage (`roman_lab.sed_photometry`)**:
  - `SEDClass`, `ApertureConfig`, `BandMosaic`, `BandMeasurement`, and `CandidateSED` frozen dataclasses.
  - `mjysr_sum_to_ujy`, `ujy_to_ab_mag`, and `resolve_pixar_sr` implementing exact STScI JWST `PIXAR_SR` `MJy/sr -> µJy -> m_AB` calibration.
  - `measure_sky_aperture_band` and `measure_multiband_seds` performing `SkyCircularAperture` (`r = 0.35"`) forced photometry with sigma-clipped local `SkyCircularAnnulus` (`0.65"–1.05"`) sky subtraction, quadrature `ERR` + sky variance propagation, and `3σ` AB upper limits for non-detections.
  - `classify_sed_colors` and `export_triage_report` deriving color indices with propagated uncertainties, astrophysical triage classes (`DROPOUT_CANDIDATE`, `EXTREMELY_RED_OBJECT`, `RED_GALAXY`, `BLUE_OR_FLAT`, `UNCONSTRAINED`), and structured JSON + Markdown reports.
  - Public API expanded to **46 exported symbols** in `roman_lab.__all__`.
- **Real NASA JWST 3-Band SMACS 0723 Triage & Curated Evidence**:
  - `scripts/smacs0723_candidate_triage.py`: Runs automated chromatic spike vetting and 3-band NIRCam LW (`F277W`, `F356W`, `F444W` — 34.9 MP total) WCS forced AB photometry across all 16 SMACS 0723 candidates in `22.8 s`.
  - Achieved **16/16 vetting accuracy** on real JWST data: flagged all 3 spike-contaminated cutouts (`#8` at `90°`, `#10` at `26°`, `#11` at `90°`) while preserving 13/13 clean astrophysical sources (including `#5` lensing arc at $z = 1.50$ and `#9` `G_Lens` at $z = 3.23$).
  - Measured `#5`'s redshifted `1.6 µm` stellar bump (`F277W = 23.76`, `F356W = 23.26`, `F444W = 23.32`, `F277W - F444W = +0.44 ± 0.16`, `RED_GALAXY`) and separated clean flat/reddish uncataloged galaxies (`#6`, `#7`, `#12`) from steep blue foreground/cluster galaxies (`#2`, `#4`, `#13`).
  - Added curated figures `docs/figures/smacs0723_multiband_rgb_triage.png` and `docs/figures/smacs0723_nircam_color_sed.png` plus `docs/reports/smacs0723_multiband_triage.md`, embedded in `README.md` and `docs/LEARNING_GUIDE.md`.
- **Testing & OpenSpec Governance**:
  - Added 15 new offline unit tests in `tests/test_artifact_vetting.py` and `tests/test_sed_photometry.py` (**101 total tests passing**).
  - Synced `artifact-vetting` and `multiband-sed-photometry` specs into `openspec/specs/` (**9/9 validated specs with zero warnings**) and archived `candidate-vetting-sed-photometry`.

## [0.3.0] - 2026-12-09

### Added
- **Multi-Band Anomaly Engine (`roman_lab.multiband_detector`)**:
  - `align_multiband_arrays` for cropping multi-filter mosaics with 1-pixel drizzle drift to a shared bounding box.
  - `measure_multiband_photometry` for local-sky-subtracted `photutils` aperture photometry with optional FITS `ERR`-calibrated S/N calculation.
  - `preprocess_multiband_cutouts` for noise-suppressed joint `asinh` normalization of `(N, C, H, W)` cubes preserving inter-band infrared color ratios.
  - `MultiBandCutoutAutoencoder`, `train_multiband_autoencoder`, and `score_multiband_anomalies` (4-stage `GroupNorm` multi-channel PyTorch CAE with AdamW, CosineAnnealingLR, and 3-term morphological + latent + chromatic scoring).
  - `select_spatially_distinct_indices` (spatial Non-Maximum Suppression) and `project_latent_pca_2d` (exact SVD 2D manifold projection).
- **Live Astronomical Catalog Cross-Matcher (`roman_lab.catalog_matcher`)**:
  - `CatalogMatch` and `AnomalyCandidate` frozen dataclasses.
  - `pixels_to_sky_coords` converting FITS pixel centroids to ICRS `(RA, Dec)` via `astropy.wcs.WCS`.
  - `query_simbad_cone` executing resilient IVOA ADQL/TAP JSON cone searches with automatic mirror fallback (`simbad.cfa.harvard.edu` -> `simbad.cds.unistra.fr`).
  - `query_ned_cone` querying NASA/IPAC NED with `astroquery >= 0.4.12` and legacy schema compatibility.
  - `crossmatch_candidates` & `export_candidates_report` classifying `KNOWN` vs. `UNCATALOGED CANDIDATE` sources with direct ESASky and Aladin Lite links plus JSON/Markdown reports.
  - Public API expanded to **28 exported symbols** in `roman_lab.__all__`.
- **Live Deep-Field Discovery Hunt & Curated Evidence**:
  - `scripts/deep_field_discovery_hunt.py`: Runs live SIMBAD + NASA NED cross-matching on SMACS 0723 (`S/N >= 15`, 72 px spatial NMS), confirming 5 high-redshift galaxies and gravitational lenses (including `G_Lens` at $z = 3.230$ matched to `0.06"` and our giant lensing arc at $z = 1.500$) and flagging 11 `UNCATALOGED CANDIDATE` patches.
  - Added curated discovery figure `docs/figures/discovery_crossmatch_summary.png` and clickable catalog report `docs/reports/smacs0723_discovery_report.md`, embedded in `README.md` and `docs/LEARNING_GUIDE.md`.
  - Refactored `scripts/stephans_quintet_multiband_hunt.py` to reuse the promoted `roman_lab` APIs cleanly.
- **Testing & OpenSpec Governance**:
  - Added 17 new fast offline unit tests in `tests/test_multiband_detector.py` and `tests/test_catalog_matcher.py` (**86 total tests passing**).
  - Synced `multiband-anomaly-engine` and `catalog-cross-matching` specs into `openspec/specs/` (**7/7 validated specs**) and archived `catalog-matcher-multiband`.

## [0.2.0] - 2026-12-08

### Added
- **Self-Supervised PyTorch Anomaly Detection (`roman_lab.anomaly_detector`)**:
  - `preprocess_cutouts` for per-cutout `asinh` normalization bounded in `[0.0, 1.0]` with `NaN`/`Inf` and zero/constant safety.
  - `CutoutAutoencoder` (`nn.Module`), a shape-adaptive 3-stage Convolutional Autoencoder with Kaiming initialization supporting square cutout sizes `S >= 16` divisible by 8.
  - `train_cutout_autoencoder` for deterministic, device-agnostic (`cuda` > `mps` > `cpu`) training with Adam and gradient clipping.
  - `score_cutout_anomalies` computing composite morphological anomaly scores combining standardized MSE reconstruction error and Euclidean distance from the median latent embedding.
  - Public API expanded to 13 exported symbols via `roman_lab.__all__`.
- **Real NASA JWST Science Demos & Curated Evidence Gallery (`docs/figures/`)**:
  - `scripts/anomaly_hunt_demo.py`: Unsupervised PyTorch CAE hunt on NGC 3132 (`MIRI F770W`), surfacing the edge-on background spiral galaxy (`x=626, y=768`) as Rank #2 out of 400 interior cutouts.
  - `scripts/smacs0723_deep_field_hunt.py`: Deep-field anomaly hunt on Webb's First Deep Field (`SMACS 0723`, 11.6 MP `NIRCam F356W`, 6,068 sources) with `astropy.wcs.WCS` ICRS `(RA, Dec)` coordinates—surfacing real gravitational lensing arcs (`#3`, `#5`) and an interacting galaxy merger with a curved tidal tail (`#15`).
  - `scripts/stephans_quintet_multiband_hunt.py`: Advanced 3-channel multi-band CAE (`GroupNorm`, `latent_dim=24`), `ERR`-calibrated `photutils` aperture photometry (`S/N >= 15`), 72 px spatial NMS, and 24D Latent Manifold (2D PCA) vs. MIRI Color-Color physics diagram on Stephan's Quintet (`F1500W`, `F1000W`, `F770W`)—surfacing shock-excited molecular hydrogen ($H_2$ 9.66 µm) knots (`#3`, `#4`, `#12`), NGC 7319's 24M-$M_\odot$ AGN environment, and a `S/N = 675` tidal starburst (`#7`).
  - Archived all 10 curated real-data NASA JWST scientific figures under `docs/figures/` and embedded them in `README.md` and `docs/LEARNING_GUIDE.md`.
- **Testing & OpenSpec Governance**:
  - Added 22 offline deterministic PyTorch tests in `tests/test_anomaly_detector.py` (69 total unit tests passing).
  - Synced `morphological-anomaly-detection` spec into `openspec/specs/` (5 validated specs) and archived `pytorch-anomaly-detector`.

## [0.1.0] - 2026-12-08

### Added
- **MAST Data Access (`roman_lab.mast_client`)**:
  - `search_roman_observations` for querying calibrated (`calib_level=[2, 3]`) Roman image observations from NASA's MAST archive.
  - `download_science_fits` for strictly filtered calibrated `SCIENCE` `.fits` downloads with file caps.
  - `enable_s3_streaming` for AWS S3 cloud dataset streaming in Google Colab / AWS environments.
- **GPU FITS Imaging (`roman_lab.image_pipeline`)**:
  - `get_device` with strict accelerator priority (`cuda` > `mps` > `cpu`).
  - `load_fits_band` with `memmap=True`, dynamic 2D HDU fallback, `float32` conversion, and `NaN`/`Inf` sanitization.
  - `normalize_band_gpu` with deterministic stratified quantile sampling (`<= 2_000_000` pixels), MPS/CUDA-safe `asinh` stretch bounded in `[0.0, 1.0]`, and optional device injection.
  - `compose_false_color_rgb` for calibrated 3-filter Lupton infrared RGB synthesis (`uint8`).
- **Photometric Source Extraction (`roman_lab.source_detector`)**:
  - `detect_astronomical_sources` using adaptive `Background2D` (`MedianBackground`) + `DAOStarFinder`, returning a flux-descending Astropy `Table` normalized across Photutils 1.x/2.x and 3.x.
  - `extract_cutouts` producing boundary-safe zero-padded `(N, size, size)` `float32` batches via `Cutout2D(..., mode="partial")`.
- **Google Colab Pro A100 Orchestrator**:
  - 5-stage nbformat v4.5 notebook at `notebooks/colab_a100_runner.ipynb` with automated structural and syntax tests.
- **First-Light Real NASA Demo & Learning Documentation**:
  - `scripts/first_light_demo.py` processing three real calibrated NASA Level 3 MIRI mosaics of NGC 3132 (Southern Ring Nebula) from STScI's public AWS S3 bucket (`stpubdata`).
  - Permanent beginner-friendly guide at `docs/LEARNING_GUIDE.md` and `README.md`.
- **Testing & OpenSpec Governance**:
  - 47 offline deterministic pytest unit tests (`tests/`), strict Ruff linting/formatting, and 4 synced OpenSpec specifications under `openspec/specs/`.
