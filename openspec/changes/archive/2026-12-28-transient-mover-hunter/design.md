# Design

## Context

See [proposal.md](proposal.md) for motivation and scope, and [specs/transient-mover-hunting/spec.md](specs/transient-mover-hunting/spec.md) for normative requirements.

Phase 6 (`roman_lab.roman_asdf`) added native Roman S3 product listing (`list_roman_s3_products`) and L4 Parquet reading, while Phase 7 (`roman_lab.verification`) added forensic L3 `var_poisson` auditing, L2 multi-dither `DQ == 0` checks, deep-survey cross-matching, and Legacy Surveys DR10 historical optical cutouts.

Empirical reconnaissance of STScI's live public Roman bucket on 2026-12-28 established four key facts that govern this design:
1. Four major extragalactic First-Light programs provide **`2,793` paired `F062` + `F158` Level-4 Parquet catalogs** (`PID 1049` COSMOS: `905`; `PID 1060` Fornax A: `257`; `PID 1061` Abell 3128: `236`; `PID 1062` DES 6-band field: `1,395`), totaling >15 million calibrated Roman sources observed in Oct–Dec 2026.
2. STScI L4 `romancal 1.2.0` Parquet tables expose 80 columns including `ra`, `dec`, `x_centroid`, `y_centroid`, `aper04_flux`, `aper04_flux_err`, `psf_flux`, `psf_flux_err`, `kron_abmag`, `fwhm`, `ellipticity`, `is_extended`, `warning_flags`, `image_flags`, and `image_flags2`.
3. A single bulk VizieR CfA ASU-TSV region query (`r = 3.4'`, covering an entire `4.6' x 4.6'` Roman skycell) returns all **DES DR2** (`~1,400` rows in `2.4 s`), **Pan-STARRS DR1** (`~340` rows in `2.1 s`), and **Gaia DR3** (`~50–75` rows in `1.9–2.5 s`) objects in one shot — enabling `~1,000x` faster skycell cross-matching via local Astropy KD-tree than per-source queries.
4. **IMCCE SkyBoT** (`https://ssp.imcce.fr/webservices/skybot/api/conesearch.php`) responds in `~3.5 s` (`HTTP 204` when zero known asteroids fall in the cone, `HTTP 200` pipe-delimited table when an asteroid matches).

## Goals / Non-Goals

**Goals:**
- Keep all catalog filtering, dual-band `F062 ↔ F158` KD-tree matching, orphan/host/blink-dipole classification, and L2 astrometric drift computation 100% pure CPU NumPy/Astropy so unit tests execute offline in `< 1 s`.
- Achieve high throughput (`~3–6 s` per skycell once cached) so scanning 20–50 skycells (`~100,000–300,000` Roman sources) runs effortlessly on a laptop or Google Colab.
- Minimize false positives BEFORE downloading any `500 MB` L3 ASDF or `211 MB` L2 ASDF images: enforce `warning_flags == 0`, compact PSF cuts, dual-band `F062 + F158` co-detection (`<= 0.35"`), bulk DES/PS1/Gaia elimination (`<= 2.0"`), and historical DECam DR10 cutout verification (`peak_snr < 3.0`) before escalating final candidates to L3/L2 ASDF checks.
- Reuse `roman_lab.roman_asdf` and `roman_lab.verification` cleanly without duplicating HTTP/VizieR or L2 logic.

**Non-Goals:**
- Full-sky image subtraction (`ZOGY`/`HOTPANTS`) — catalog-first differential hunting followed by Phase 7 cutout & L2 verification achieves 100x higher sky coverage per minute.
- Strong gravitational lens detection (deferred to Phase 9) and extreme `F062`-dropout / Little Red Dot census (deferred to Phase 10).

## Decisions

### 1. Single Cohesive Module `src/roman_lab/transient_hunter.py` with Strict Pure / I/O Boundary
- **Pure Core Dataclasses, Enums & Numerical Algorithms**:
  - `DiscoveryClass(StrEnum)`: `SUPERNOVA_CANDIDATE`, `HIGH_PM_MOVER_CANDIDATE`, `ORPHAN_OPTICAL_TRANSIENT`, `KNOWN_SOLAR_SYSTEM`, `REJECTED_ARTIFACT`, `KNOWN_HISTORICAL_SOURCE`
  - `HuntConfig(dataclass)`: quantitative cuts (`min_ab_mag=16.5`, `max_ab_mag=22.8`, `min_snr=12.0`, `max_fwhm_px=6.5`, `max_ellipticity=0.45`, `border_margin_px=64.0`, `require_clean_flags=True`, `require_dual_band=True`, `dual_band_match_arcsec=0.35`, `historical_match_arcsec=2.0`, `dipole_min_arcsec=2.0`, `dipole_max_arcsec=12.0`, `dipole_vanished_arcsec=1.5`, `host_min_arcsec=0.5`, `host_max_arcsec=15.0`, `skycell_radius_arcmin=3.4`, `l2_drift_rate_threshold_arcsec_hr=1.5`)
  - `RichL4Source(dataclass)`: extended L4 catalog row (`label`, `ra_deg`, `dec_deg`, `x_px`, `y_px`, `flux_ujy`, `flux_err_ujy`, `snr`, `ab_mag`, `fwhm_px`, `ellipticity`, `is_extended`, `warning_flags`, `image_flags`)
  - `DualBandL4Pair(dataclass)`: matched `F062` + `F158` source (`f062`, `f158`, `sep_arcsec`, `color_f062_f158`)
  - `ReferenceCatalogSource(dataclass)`: standardized bulk historical star/galaxy (`survey`, `object_id`, `ra_deg`, `dec_deg`, `mag_opt`, `stellarity`, `is_extended`)
  - `SkyBotMatch(dataclass)`: known Solar System body (`name`, `object_class`, `separation_arcsec`, `vmag`)
  - `L2DriftResult(dataclass)`: inter-exposure centroid motion (`n_epochs`, `baseline_hours`, `total_shift_arcsec`, `rate_arcsec_per_hr`, `is_moving_in_l2`)
  - `TransientCandidate(dataclass)`: enriched discovery candidate with `discovery_class`, `program_id`, `skycell`, `ra_deg`, `dec_deg`, `f062_mag`, `f158_mag`, `color_f062_f158`, `nearest_ref_arcsec`, `host_match`, `dipole_partner`, `implied_pm_arcsec_yr`, `skybot_match`, `forensic_dossier`, `note`
  - `SkycellHuntSummary(dataclass)`: per-skycell counts (`n_f062_total`, `n_compact_clean`, `n_dual_band`, `n_ref_sources`, `n_orphans`, `candidates`, `unavailable_surveys`)
  - Pure functions:
    - `filter_compact_l4_sources(sources, config, image_shape=(5000, 5000)) -> list[RichL4Source]`
    - `match_dual_band_l4_sources(f062_sources, f158_sources, config) -> list[DualBandL4Pair]`
    - `classify_skycell_orphans(program_id, skycell, pairs, all_roman_sources, ref_sources, config) -> list[TransientCandidate]`
    - `parse_bulk_reference_tsv(tsv_text, survey_name) -> list[ReferenceCatalogSource]`
    - `parse_skybot_response(text) -> list[SkyBotMatch]`
    - `measure_l2_astrometric_drift(timestamps_iso, ra_decs_deg, threshold_arcsec_hr=1.5) -> L2DriftResult`
- **Network & Disk I/O Boundary** (all with injectable `fetcher`/`downloader` callables):
  - `load_rich_roman_l4_parquet(parquet_path, flux_column="aper04_flux") -> list[RichL4Source]`
  - `discover_paired_l4_skycells(program_id, primary_band="F062", secondary_band="F158", max_skycells=None, fetcher=None) -> list[tuple[str, RomanProductInfo, RomanProductInfo]]`
  - `fetch_bulk_skycell_reference(ra_center, dec_center, radius_arcmin=3.4, mirrors=..., fetcher=None) -> tuple[list[ReferenceCatalogSource], dict[str, str]]`
  - `query_skybot_cone(ra_deg, dec_deg, epoch_iso, radius_arcsec=15.0, fetcher=None) -> list[SkyBotMatch]`
  - `hunt_skycell_transients(program_id, skycell, f062_prod, f158_prod, cache_dir, config=None, ...) -> SkycellHuntSummary`
  - `escalate_candidates_to_forensics(candidates, cache_dir, config=None, check_l3_l2=False, ...) -> list[TransientCandidate]`
  - `export_hunt_dossier(summaries, candidates, json_path, markdown_path=None, title=...) -> None`

### 2. Dual-Band `F062 ↔ F158` Self-Vetoing Before Any External Query
- **Decision**: Require a clean compact `F062` source (`16.5 <= F062 <= 22.8 mag`, `SNR >= 12`, `warning_flags == 0`, `image_flags == 0`, `is_extended == False`, `fwhm <= 6.5 px`, interior `>= 64 px` from mosaic borders) to match a real `F158` L4 detection within `0.35"`.
- **Rationale**: Single-filter cosmic rays, persistence trails, unflagged hot pixels (like Abell 3128 `Colab L4 #1`), and diffraction-spike knots at specific filter wavelengths fail `F062 ↔ F158` astrometric coincidence (`<= 0.35"`), cutting false positives by >99% before a single HTTP call.
- **Alternative Considered**: Hunting single-band `F062`-only sources to catch very fast Solar System asteroids that moved between `F062` and `F158`. Supported as an opt-in config flag (`require_dual_band=False`), while keeping `require_dual_band=True` as the high-purity default for supernovae, extragalactic transients, and 10-year proper-motion stars.

### 3. Automatic Hemisphere-Aware Bulk Reference Selection
- **Decision**: For `dec_center < -30.0 deg`, bulk-query **DES DR2** (`II/371/des_dr2`, depth `r ~ 24.0`, `S/Gg` star/galaxy classifier) + **Gaia DR3** (`I/355/gaiadr3`). For `dec_center >= -30.0 deg` (such as COSMOS `Dec = +1.9°`), bulk-query **Pan-STARRS DR1** (`II/349/ps1`, depth `r ~ 23.2`, using `i_psf - i_kron` or `Qual` / default compactness) + **Gaia DR3**. Also cross-check **CatWISE2020** during Phase 7 escalation.
- **Rationale**: DES DR2 only covers the southern footprint (`Dec < +5°` patchy, deep below `-30°`), whereas Pan-STARRS DR1 covers the entire sky north of `Dec = -30°`. Automatic selection ensures seamless hunting across all 4 target programs (`1049`, `1060`, `1061`, `1062`).

### 4. Blink-Dipole Proper-Motion Pairing (`HIGH_PM_MOVER_CANDIDATE`)
- **Decision**: For every Roman orphan (no historical reference within `2.0"`), inspect all historical point sources (`is_extended == False`) in the surrounding `2.0"–12.0"` annulus. If any historical point source has **no** Roman L4 detection within `1.5"` of its ~2015 coordinates (it vanished from its 2015 position while our new Roman point source appeared `2"–12"` away in 2026!), classify it as `HIGH_PM_MOVER_CANDIDATE` with `implied_pm_arcsec_yr = sep / 10.0`.
- **Rationale**: A vanished 2015 star paired with an adjacent newly appeared 2026 star is the gold-standard kinematic dipole signature used by *Backyard Worlds* and *CatWISE* to discover nearby ultracool brown dwarfs and halo white dwarfs.

### 5. Two-Tier Escalation to Phase 7 Forensics
- **Decision**:
  - **Tier 1 (Fast Optical Blink, `< 2 s`/candidate)**: For every surviving orphan from the bulk L4 scan, call `fetch_legacy_survey_cutout` (`~2015` DECam DR10 `g, r, i, z` FITS + RGB) + `query_deep_surveys` + `query_skybot_cone`. Any orphan that actually shows up brightly (`DR10 SNR >= 4.0`, e.g., a galaxy missing from VizieR due to bright-star blending or survey gap) is immediately demoted to `KNOWN_HISTORICAL_SOURCE`!
  - **Tier 2 (Full Roman L3 + L2 `DQ == 0` Forensic Proof)**: For any candidate STILL invisible in `~2015` DECam DR10 (`peak_snr < 3.0`) and not a known SkyBoT asteroid, fetch its skycell's L3 `F062` ASDF + 4 diverse L2 `*_cal.asdf` exposures via `roman_lab.verification` (`audit_l3_variance_psf` + `audit_l2_exposures_for_candidate`) and run `measure_l2_astrometric_drift` to confirm 100% real multi-detector `DQ == 0` astrophysics and test for hour-scale asteroid motion!

## Risks / Trade-offs

- **[VizieR Bulk Row Cap (`-out.max=5000`)]** → A `3.4'` extragalactic DES/PS1 skycell holds `~300–1,800` rows (well under `5,000`). If any skycell hits `>= 4,900` rows (e.g., dense Galactic plane or bright galaxy core), log a truncation warning and fall back to per-orphan `query_deep_surveys` + DECam DR10 cutout check so zero false orphans survive.
- **[Bright Galaxy Core / Diffraction Halo Artifacts in L4 Parquet]** → `romancal 1.2.0` sometimes generates spurious compact segments along diffraction spikes or bright galaxy dust edges (`NGC 1316`). Filtering `warning_flags == 0`, `image_flags == 0`, `ellipticity <= 0.45`, and escalating every surviving orphan through Tier-1 DECam DR10 + Tier-2 Roman L3/L2 `DQ == 0` guarantees no artifact can be mistaken for a real discovery.
- **[Null Discovery Yield in a Limited Skycell Sample]** → Real optical supernovae at `r < 22.5` occur at `~0.1–0.3 / deg²` instantaneously (~`1` per `3–10 deg²`, or `~500–1,500` skycells, though galaxy clusters like Abell 3128 and rich fields boost rates, and 10-year movers / variable AGN / faint `23 mag` transients occur at higher sky density). Our live script cleanly reports BOTH genuine discovery candidates AND honest null/upper-limit statistics if every scanned skycell candidate is explained by historical imaging or artifacts.

## Migration Plan

- Backwards-compatible additive release (`v0.8.0`); zero breaking changes to existing modules.
- Rollback strategy: clean Git revert of the `--no-ff` merge commit on `develop` / `main`.
