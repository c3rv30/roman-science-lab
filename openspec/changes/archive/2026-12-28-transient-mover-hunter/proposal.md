# Proposal

## Why

Inspecting single Roman Space Telescope skycells with unsupervised morphological autoencoders validates pipeline physics but covers too little sky area (`~0.018 deg²`) to yield genuine, publishable astrophysical discoveries. STScI's public Roman First-Light archive already hosts `2,793` extragalactic skycells with official Level-4 `F062` + `F158` Parquet source catalogs across COSMOS (`PID 1049`), Fornax A (`PID 1060`), Abell 3128 (`PID 1061`), and a 6-band DES field (`PID 1062`), observed in late 2026 (~10 years after DES DR2 / Pan-STARRS DR1 / Legacy Surveys DR10); systematically mining those lightweight catalogs in bulk enables genuine discovery hunting for uncataloged supernovae, extragalactic optical transients, ~10-year high-proper-motion brown dwarfs / halo white dwarfs, and Solar System movers.

## What Changes

- Introduce a new `roman_lab.transient_hunter` module (re-exported through `roman_lab.__init__`) implementing a scalable, four-stage differential discovery engine:
  1. **Dual-Band Roman L4 Parquet Mining & Quality Filtering**: Read official STScI L4 Parquet catalogs (`F062` and `F158`) with full quality/PSF columns (`aper04_flux`, `aper04_flux_err`, `psf_flux`, `is_extended`, `fwhm`, `ellipticity`, `warning_flags`, `image_flags`), isolate clean, bright, compact optical sources (`F062 <= 22.8 mag AB`), and cross-match `F062 ↔ F158` locally (`<= 0.35"`) to self-veto single-filter cosmic rays and hot pixels in milliseconds before any network request.
  2. **Bulk Per-Skycell Reference Catalog Cross-Matching (`~1,000x` speedup)**: Fetch every known **DES DR2** (`Dec < -30°`) or **Pan-STARRS DR1** (`Dec >= -30°`) plus **Gaia DR3** source across an entire `4.6' x 4.6'` Roman skycell in one `~2 s` VizieR CfA ASU-TSV bulk query (`r = 3.4'`), then eliminate known stars and galaxies in `< 5 ms` via Astropy KD-tree.
  3. **Discovery Classification (`SUPERNOVA_CANDIDATE`, `HIGH_PM_MOVER_CANDIDATE`, `ORPHAN_OPTICAL_TRANSIENT`, `KNOWN_SOLAR_SYSTEM`)**:
     - Flag compact Roman 2026 optical/NIR sources absent at `<= 2.0"` in historical optical catalogs.
     - Automatically inspect the surrounding `2.0"–15.0"` annulus for nearby host galaxies (supernova/nuclear-offset signature) and vanished historical point sources (10-year proper-motion blink-dipole signature).
     - Query **IMCCE SkyBoT** (`https://ssp.imcce.fr/webservices/skybot/api/conesearch.php`) to filter out known Solar System asteroids at the exact Roman observation epoch.
  4. **Automated Phase 7 Forensic Escalation & Discovery Hunter Dossier**: Escalate surviving top candidates directly into `roman_lab.verification` (`fetch_legacy_survey_cutout` ~2015 DECam blink verification, `audit_l3_variance_psf` on the L3 mosaic, `audit_l2_exposures_for_candidate` for multi-dither `DQ == 0` proof + inter-exposure astrometric shift measurement), and export structured JSON/Markdown hunter dossiers.
- Add comprehensive offline unit tests (`tests/test_transient_hunter.py`) using synthetic paired L4 Parquet tables, synthetic bulk reference catalogs, injected supernova/host, blink-dipole proper-motion, and cosmic-ray test cases, and mocked SkyBoT/VizieR responses.
- Add a live multi-program Roman discovery-hunt script (`scripts/roman_transient_hunt.py`) scanning dozens of skycells across **Abell 3128 (`PID 1061`)**, **Fornax A (`PID 1060`)**, **COSMOS (`PID 1049`)**, and **`PID 1062`**, escalating surviving finalists through full Phase 7 forensic verification, visually auditing blink-comparison figures (`docs/figures/`), and archiving the live hunt report (`docs/reports/`).

### In Scope
- `src/roman_lab/transient_hunter.py` pure-core filtering, dual-band L4 matching, KD-tree orphan/host/mover classification, and injectable bulk-catalog + SkyBoT I/O adapters.
- Integration with existing `roman_lab.roman_asdf` and `roman_lab.verification` APIs without breaking any existing signatures.
- Fast offline unit tests (`tests/test_transient_hunter.py`), live multi-skycell hunt (`scripts/roman_transient_hunt.py`), audited figures, report, and documentation (`v0.8.0`).

### Out of Scope (Deferred to Future Phases)
- **Phase 9 (Planned Follow-Up — Strong Gravitational Lens / Einstein Ring Hunter)**: Targeted cross-match of massive DES/COSMOS elliptical galaxies with Roman `0.055"/px` cutouts to detect unresolved tangential lensing arcs.
- **Phase 10 (Planned Follow-Up — Systematic Optically-Dark / Little Red Dot Census)**: Wide-area `L4 F213` vs. `L4 F062` dropout census (`F062 > 28 -> F213 < 23.0`) across all multi-band extragalactic Roman programs.
- Automated submission to IAU TNS or the Minor Planet Center (MPC) — human astrophysical vetting remains mandatory prior to external reporting.

## Capabilities

### New Capabilities
- `transient-mover-hunting`: Scalable multi-skycell Roman L4 Parquet mining, dual-band (`F062+F158`) self-vetoing, bulk per-skycell optical/astrometric reference cross-matching (DES DR2, Pan-STARRS DR1, Gaia DR3), SkyBoT Solar System screening, supernova/proper-motion dipole triage, and Phase 7 forensic escalation.

### Modified Capabilities
<!-- No existing capability requirements are changing. -->

## Impact

- **New Source Module**: `src/roman_lab/transient_hunter.py`
- **Public API Exports**: `src/roman_lab/__init__.py` (backwards-compatible additive re-exports)
- **Tests**: `tests/test_transient_hunter.py` (offline synthetic & mocked test suite)
- **Live Hunt Script & Curated Evidence**: `scripts/roman_transient_hunt.py`, `docs/figures/roman_transient_hunt_*.png`, `docs/reports/roman_transient_hunt.md`
- **Documentation**: `README.md`, `docs/LEARNING_GUIDE.md` (Section 4.21), `CHANGELOG.md`, `pyproject.toml` (`0.8.0`)
- **Dependencies**: Reuses existing project packages (`pyarrow`, `numpy`, `astropy`, `requests`, `matplotlib`, `roman-datamodels`); zero new third-party dependencies required.
