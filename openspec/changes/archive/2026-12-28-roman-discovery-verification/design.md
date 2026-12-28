# Design

## Context

See [proposal.md](proposal.md) for motivation and scope, and [specs/discovery-verification/spec.md](specs/discovery-verification/spec.md) for normative requirements.

In `roman-science-lab`, Phases 1–6 established native Roman Level-3 (`_coadd.asdf`) ingestion (`roman_lab.roman_asdf`), GPU multi-band anomaly detection (`roman_lab.multiband_detector`), automated diffraction-spike vetting (`roman_lab.artifact_vetting`), calibrated aperture photometry (`roman_lab.sed_photometry`), Bayesian photometric redshifts (`roman_lab.photo_z`), and SIMBAD/NED cross-matching (`roman_lab.catalog_matcher`).

Empirically probing live Roman First-Light data (`PID 1061`, Abell 3128 `054m53x61y62`) and external astronomical services revealed four architectural realities that directly shape this design:
1. Roman Level-3 `_coadd.asdf` mosaics store 2D `var_poisson` (`float32`), `var_rnoise` (`float32`), `weight` (`float32`), and a multi-plane `context` (`uint32`, shape `(ceil(N_members / 32), H, W)`) bitmask aligned 1-to-1 with `meta.resample.members`.
2. STScI hosts lightweight `~50 KB` `*_wcs.asdf` sidecars alongside every `~211 MB` `*_cal.asdf` Level-2 exposure under `s3://stpubdata/roman/public/{pid}/L2/`, exposing `roman.wcs_l2`, `roman.meta.instrument.detector`, and `roman.meta.exposure.start_time`.
3. CDS Strasbourg TAP endpoints (`simbad.cds.unistra.fr`, `tapvizier.cds.unistra.fr`) experience intermittent outages/404s, whereas VizieR CfA Harvard ASU-TSV (`https://vizier.cfa.harvard.edu/viz-bin/asu-tsv`) serves DES DR2 (`II/371/des_dr2`), Gaia DR3 (`I/355/gaiadr3`), CatWISE2020 (`II/365/catwise`), and VHS DR5 (`II/367/vhs_dr5`) in `~3–4 s`, and ESA Gaia Archive TAP (`https://gea.esac.esa.int/tap-server/tap/sync`) responds in `< 2 s`.
4. Legacy Surveys DR10 Cutout Service (`https://www.legacysurvey.org/viewer/cutout.fits` and `cutout.jpg`) returns calibrated `(4, H, W)` `g, r, i, z` FITS cubes and RGB previews (`~2014–2019` DECam epoch) in `~1.5–2.1 s`.

## Goals / Non-Goals

**Goals:**
- Keep pure numerical forensic computations (`audit_l3_variance_psf`, `decode_context_members`, `measure_historical_optical_cutout`, `synthesize_verification_verdict`, `parse_vizier_asu_tsv`) completely decoupled from disk/network I/O so unit tests execute offline in `< 1 s` with zero live HTTP calls.
- Make Level-2 multi-exposure verification bandwidth-efficient: decode contributing exposures locally in `< 1 ms` via `dm.context`, inspect tiny `50 KB` `*_wcs.asdf` sidecars first, and cache/download only a compact, dither-diverse subset of `*_cal.asdf` exposures (default `max_exposures=4`).
- Ensure all forensic math runs deterministically on CPU (`numpy`) regardless of whether upstream anomaly detection ran on Apple Silicon MPS, NVIDIA CUDA, or CPU.
- Follow existing `roman_lab` conventions: frozen dataclasses, `StrEnum` verdicts, explicit `ValueError` validation, injectable `fetcher`/`downloader` callables, and re-export via `roman_lab.__init__`.

**Non-Goals:**
- Replacing `roman_lab.artifact_vetting` (diffraction-spike Airy-ridge vetting stays orthogonal; `verification.py` focuses on post-vetting cosmic-ray/hot-pixel variance spikes, L2 provenance, deep archives, and historical epochs).
- Building an asynchronous job queue or database cache; simple file-based caching in a user-provided `cache_dir` (matching `download_roman_skycell`) is sufficient.
- Implementing PSF-matched image subtraction (`ZOGY`/`HOTPANTS`).

## Decisions

### 1. Single Cohesive Module `src/roman_lab/verification.py` with Strict Pure/IO Boundary
- **Decision**: Implement all Phase 7 forensic primitives inside `src/roman_lab/verification.py`, cleanly split into:
  - **Pure numerical & parsing core**:
    - `VerificationVerdict(StrEnum)`: `VERIFIED_ASTRO`, `ARTIFACT_COSMIC_RAY`, `ARTIFACT_SINGLE_EXPOSURE`, `TRANSIENT_OR_MOVER_CANDIDATE`, `INCONCLUSIVE`
    - `VerificationConfig(dataclass)`: quantitative thresholds (`var_poisson_spike_ratio=12.0`, `max_flux_ratio_for_var_spike=4.0`, `sub_psf_concentration_threshold=0.72`, `l2_snr_threshold=3.0`, `min_clean_l2_detections=2`, `historical_snr_threshold=3.0`, `transient_f062_bright_mag=23.5`, `cone_radius_arcsec=2.5`)
    - `L3ForensicMetrics(dataclass)` & `audit_l3_variance_psf(data, var_poisson, context, members, x_px, y_px, config)`
    - `decode_context_members(context, members, x_px, y_px) -> list[str]`
    - `L2ExposureCheck(dataclass)`, `L2ProvenanceAudit(dataclass)` & `measure_l2_exposure_cutout(data, err, dq, x_px, y_px, ...)`
    - `DeepSurveyMatch(dataclass)` & `parse_vizier_asu_tsv(tsv_text, survey_name, ...)`
    - `HistoricalCutoutResult(dataclass)` & `measure_historical_optical_cutout(cube, header, bands, ...)`
    - `CandidateVerificationDossier(dataclass)` & `synthesize_verification_verdict(...)`
  - **I/O & network boundary** (every function accepts injectable `fetcher`/`downloader` callables):
    - `load_l3_forensic_planes(asdf_path)` (reads `data`, `var_poisson`, `weight`, `context`, `meta.wcs`, `meta.resample.members`)
    - `fetch_l2_wcs_metadata(program_id, member_name, cache_dir, fetcher)` (downloads/caches 50 KB `*_wcs.asdf`, parses `roman.wcs_l2`, detector, `start_time`)
    - `select_diverse_l2_members(members, max_exposures=4)` (picks exposures maximizing distinct exposure numbers / detectors across dithers)
    - `audit_l2_exposures_for_candidate(program_id, ra_deg, dec_deg, members, cache_dir, ...)` (checks `*_wcs.asdf` bounds, downloads/caches selected `*_cal.asdf`, inspects `data`, `err`, `dq` via `roman_datamodels.dqflags.pixel`)
    - `query_deep_surveys(ra_deg, dec_deg, radius_arcsec, surveys, mirrors, fetcher)` (concurrently queries VizieR ASU-TSV across configured mirrors `("vizier.cfa.harvard.edu", "vizier.cds.unistra.fr")` with ESA Gaia DR3 TAP fallback)
    - `fetch_legacy_survey_cutout(ra_deg, dec_deg, size_px=64, pixscale_arcsec=0.262, layer="ls-dr10", cache_dir=None, fetcher=None)` (fetches `cutout.fits` + optional `cutout.jpg`)
    - `export_verification_dossier(dossiers, json_path, markdown_path, title)`
- **Alternative Considered**: Splitting into 4 micro-modules (`l3_forensics.py`, `l2_audit.py`, `deep_surveys.py`, `historical_cutouts.py`). Rejected to keep package layout pragmatic and parallel to `roman_asdf.py`, `sed_photometry.py`, and `catalog_matcher.py`.

### 2. L3 Cosmic-Ray & Sub-PSF Detection Metric (`var_poisson` Excess + Concentration)
- **Decision**: Compute robust background-annulus (`r = 5–10 px`) medians of `data` and `var_poisson`, alongside peak (`3x3` max) and core (`3x3` vs `7x7` excess-flux concentration):
  - `var_poisson_ratio = peak_var_poisson / bg_var_poisson_median`
  - `flux_contrast_ratio = peak_data / max(bg_data_median, eps)`
  - `variance_to_flux_excess = var_poisson_ratio / max(flux_contrast_ratio, 1.0)`
  - `peak_concentration = sum(excess_3x3) / sum(excess_7x7)` (clipped to `[0, 1]`)
  - Flag `is_variance_spike = True` when `var_poisson_ratio >= config.var_poisson_spike_ratio` AND (`variance_to_flux_excess >= 6.0` OR `flux_contrast_ratio <= config.max_flux_ratio_for_var_spike`).
  - Rationale: For genuine Poisson photon noise of a bright source (`F = B + S`), `var_poisson` scales approximately linearly with `(B + S)`, so `var_poisson_ratio / flux_contrast_ratio ~ 1`. For a single-exposure cosmic ray averaged over `N = 14` exposures, the coadd flux rises by only `S_cr / N` (`1.65x` in Colab `#1`), whereas the unrejected variance outlier spikes by `~120x`, yielding `variance_to_flux_excess ~ 73`!
- **Alternative Considered**: Simple `data / err` SNR cut or single-band detection veto. Rejected because real high-$z$ / optically-dark galaxies can legitimately appear in only 1–2 reddest bands while maintaining normal `var_poisson` scaling.

### 3. Zero-Network L2 Exposure Pre-Selection via `dm.context` + `50 KB` `*_wcs.asdf` Sidecars
- **Decision**: Decode active L2 member filenames directly from `dm.context[:, y, x]` bitmasks (`plane = idx // 32`, `bit = idx % 32`) against `dm.meta.resample.members`. When `context` is absent, fall back to probing `*_wcs.asdf` bounding boxes. Select up to `max_exposures` (default `4`) exposures spanning distinct dither visits/detectors (`_0001`, `_0005`, `_0009`, ...) so a fixed hot pixel on one detector coordinate cannot masquerade as repeated astrophysical signal.
- **Alternative Considered**: Downloading all 46 L2 `*_cal.asdf` files (`~9.7 GB` per band). Rejected as prohibitive on both local laptops and Colab disks; selecting 4 diverse exposures requires `< 850 MB` cached once per skycell band and reused across all candidates in that skycell!

### 4. VizieR ASU-TSV with Mirror Fallback + ESA Gaia TAP Fallback
- **Decision**: Use VizieR's lightweight ASU-TSV REST endpoint (`https://{host}/viz-bin/asu-tsv`) with ordered mirrors `("vizier.cfa.harvard.edu", "vizier.cds.unistra.fr")` and standardized catalog definitions:
  - `DES_DR2` (`II/371/des_dr2`): `DES,RA_ICRS,DE_ICRS,gmag,rmag,imag,zmag,S/Gg`
  - `Gaia_DR3` (`I/355/gaiadr3`): `Source,RA_ICRS,DE_ICRS,Gmag,Plx,pmRA,pmDE` (with automatic fallback to ESA Gaia Archive TAP `https://gea.esac.esa.int/tap-server/tap/sync`)
  - `CatWISE2020` (`II/365/catwise`): `Name,RA_ICRS,DE_ICRS,W1mproPM,W2mproPM,pmRA,pmDE`
  - `VHS_DR5` (`II/367/vhs_dr5`): `SrcID,RAJ2000,DEJ2000,Jap3,Ksap3`
- **Alternative Considered**: Exclusively using `tapvizier.cds.unistra.fr` or NOIRLab Astro Data Lab TAP. Rejected because live probes on 2026-12-28 showed both endpoints timing out/failing, while `vizier.cfa.harvard.edu/viz-bin/asu-tsv` and `gea.esac.esa.int` answered reliably in `2–4 s`.

### 5. Composite Verdict Decision Tree
- **Decision**: Evaluate evidence in strict falsification order (artifact rejection takes precedence over astrophysical claims):
  1. If `l2_audit` ran and `n_checked_exposures >= 2` and `n_clean_detections < min_clean_l2_detections`:
     - Return `ARTIFACT_COSMIC_RAY` if any L2 exposure has cosmic-ray/outlier DQ bits (`JUMP_DET`, `OUTLIER`, `HOT`, `DO_NOT_USE`) OR `l3_metrics.is_variance_spike` is `True`; else `ARTIFACT_SINGLE_EXPOSURE`.
  2. Else if `l3_metrics` ran and `l3_metrics.is_variance_spike` is `True` (and no overriding clean multi-exposure L2 confirmation):
     - Return `ARTIFACT_COSMIC_RAY`.
  3. Else if multi-exposure L2 confirmation passed (`n_clean_detections >= min_clean_l2_detections`) OR multi-band Roman detections (`n_roman_bands_detected >= 2`) with clean L3 metrics:
     - Check optical historical mismatch: if Roman `F062` is brightly detected (`f062_ab_mag <= transient_f062_bright_mag`, e.g., `<= 23.5 mag`, well above Legacy Surveys DR10 `r ~ 24.5` limit), historical DR10 optical cutout has valid coverage with `peak_snr < historical_snr_threshold`, AND no DES DR2 / Gaia DR3 match lies within `cone_radius_arcsec`, return `TRANSIENT_OR_MOVER_CANDIDATE`.
     - Otherwise return `VERIFIED_ASTRO`.
  4. Otherwise return `INCONCLUSIVE`.

## Risks / Trade-offs

- **[External Archive Outages / Rate Limits]** → Use multi-mirror VizieR fallback, per-survey timeouts (`12 s`), graceful per-survey error recording (`unavailable_surveys`), and local disk caching for Legacy Surveys cutouts and Roman L2 files so re-runs never hammer upstream servers.
- **[Large L2 `_cal.asdf` Disk Footprint (~211 MB each)]** → Select a small diverse subset (`default max_exposures=4`, shared across all candidates inside a skycell) and cache inside gitignored `data/roman_abell3128/l2_cache/`; never commit `.asdf` files to Git.
- **[Southern-Hemisphere vs. All-Sky Historical Coverage]** → Legacy Surveys DR10 (`ls-dr10`) covers DEC `< +32 deg` including Abell 3128 (`DEC ~ -52.5 deg`), Fornax A (`-38 deg`), and DES footprints, but excludes Galactic plane / northern fields (`Carina` may have sparse DR10 coverage). Our `measure_historical_optical_cutout` detects blank/zero cubes and marks `has_coverage=False` so `TRANSIENT_OR_MOVER_CANDIDATE` is never falsely triggered outside DR10 footprint.
- **[Optically-Dark Galaxies vs. Transients]** → Only classify `TRANSIENT_OR_MOVER_CANDIDATE` when Roman *optical* `F062` (`0.62 um`, overlapping DECam `r`-band) is brightly detected (`<= 23.5 mag`) yet absent in `~2015` DECam `g/r/i/z`. Genuine NIR-only / `F062`-dropout galaxies (`F062 > 28 mag`) are NOT misclassified as optical transients!

## Migration Plan

- Backwards-compatible additive release (`v0.7.0`); no breaking changes or migrations required for existing notebooks, scripts, or callers.
- Rollback strategy: clean Git revert of the `--no-ff` merge commit on `develop` / `main` if needed.
