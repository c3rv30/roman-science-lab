# Tasks

## 1. Pure Discovery Core (`roman_lab.transient_hunter`)

- [x] 1.1 Create `src/roman_lab/transient_hunter.py` with `DiscoveryClass`, `HuntConfig`, `RichL4Source`, `DualBandL4Pair`, `ReferenceCatalogSource`, `SkyBotMatch`, `L2DriftResult`, `TransientCandidate`, and `SkycellHuntSummary` dataclasses plus `filter_compact_l4_sources` and `match_dual_band_l4_sources`; verify clean quality/border/NaN filtering and dual-band `F062 ↔ F158` cosmic-ray self-vetoing with offline tests in `tests/test_transient_hunter.py` (`uv run pytest tests/test_transient_hunter.py -k "filter or dual_band"`).
- [x] 1.2 Implement `classify_skycell_orphans`, `parse_bulk_reference_tsv` (DES DR2, Pan-STARRS DR1, Gaia DR3), `parse_skybot_response`, and `measure_l2_astrometric_drift`; verify `SUPERNOVA_CANDIDATE` (nearby host galaxy), `HIGH_PM_MOVER_CANDIDATE` (vanished 2015 blink-dipole partner), `ORPHAN_OPTICAL_TRANSIENT`, `KNOWN_SOLAR_SYSTEM`, and L2 astrometric drift detection via unit tests (`uv run pytest tests/test_transient_hunter.py -k "orphan or dipole or skybot or drift"`).

## 2. Bulk I/O Adapters, Phase 7 Escalation & Public Exports

- [x] 2.1 Implement injectable I/O adapters in `src/roman_lab/transient_hunter.py`: `load_rich_roman_l4_parquet` (supporting both full 80-column `romancal` Parquets and minimal schemas), `discover_paired_l4_skycells`, `fetch_bulk_skycell_reference` (hemisphere-aware DES DR2 vs. Pan-STARRS DR1 + Gaia DR3 with mirror fallback and `ValueError` validation), `query_skybot_cone` (handling HTTP `204` and timeouts safely), `hunt_skycell_transients`, `escalate_candidates_to_forensics` (Tier-1 DR10/deep-survey/SkyBoT blink + optional Tier-2 Roman L3/L2 `DQ == 0`), and `export_hunt_dossier`; verify all adapters offline with mocked fetchers and synthetic Parquet files (`uv run pytest tests/test_transient_hunter.py`).
- [x] 2.2 Re-export all public `roman_lab.transient_hunter` symbols cleanly in `src/roman_lab/__init__.py` (`__all__` alphabetically sorted) and verify imports plus full linting and tests (`uv run ruff check . && uv run ruff format --check . && uv run pytest -v`).

## 3. Live Multi-Program Roman First-Light Discovery Hunt & Visual Audit

- [x] 3.1 Author and run `scripts/roman_transient_hunt.py` scanning paired `F062 + F158` L4 Parquet skycells across **Abell 3128 (`PID 1061`)**, **Fornax A (`PID 1060`)**, **COSMOS (`PID 1049`)**, and **DES 6-band field (`PID 1062`)**, escalating surviving orphans through Tier-1 DECam DR10 / VizieR / SkyBoT and Tier-2 Roman L3/L2 `DQ == 0` verification; verify clean execution and full scan accounting (total skycells, sources, dual-band pairs, orphans, demoted historical sources, and surviving finalists).
- [x] 3.2 Generate, visually inspect at high resolution, and archive publication-grade hunt figures in `docs/figures/` (`roman_transient_hunt_funnel.png` showing multi-program candidate funnel & color-magnitude discovery space, and `roman_transient_hunt_blink_board.png` showing `~2015 DECam DR10` vs. `2026 Roman F062/F158` blink stamps for the top finalists or highest-interest rejected/confirmed objects) alongside the curated report `docs/reports/roman_transient_hunt.md`.

## 4. Documentation & End-to-End Integration Verification

- [x] 4.1 Update `README.md`, `docs/LEARNING_GUIDE.md` (Section 4.21 documenting bulk L4 Parquet mining, dual-band self-vetoing, blink-dipole proper-motion hunting, SkyBoT screening, and the Phase 8/9/10 discovery roadmap), `CHANGELOG.md`, and `pyproject.toml` (`0.8.0`); verify every file link and documented symbol matches the codebase.
- [x] 4.2 Run the full integration suite (`uv run ruff check . && uv run ruff format --check . && uv run pytest -v && openspec validate --all --strict`) and verify zero lint errors, zero test failures, and zero OpenSpec validation errors or warnings.

## Workflow follow-up

- Archive the completed `transient-mover-hunter` OpenSpec change (`openspec archive`) and sync `openspec/specs/transient-mover-hunting/spec.md`.
- Merge `feat/transient-mover-hunter` into `develop` (`--no-ff`) and publish Gitflow release `v0.8.0` on `main`.
- Future phases reserved per roadmap: Phase 9 (Strong Gravitational Lens / Einstein Ring Hunter) and Phase 10 (Systematic Optically-Dark / Little Red Dot Census).
