## 1. Core Library Implementation
- [x] 1.1 Implement `src/roman_lab/artifact_vetting.py` (`VettingVerdict`, `VettingConfig`, `ArtifactVettingResult`, `vet_cutout_artifact`, `vet_cutout_batch`, `vet_multiband_cutout_batch`)
- [x] 1.2 Implement `src/roman_lab/sed_photometry.py` (`ApertureConfig`, `BandMeasurement`, `BandMosaic`, `CandidateSED`, `SEDClass`, `mjysr_sum_to_ujy`, `ujy_to_ab_mag`, `resolve_pixar_sr`, `measure_sky_aperture_band`, `measure_multiband_seds`, `classify_sed_colors`, `export_triage_report`)
- [x] 1.3 Export all new public symbols from `src/roman_lab/__init__.py`

## 2. Offline Unit Tests
- [x] 2.1 Add `tests/test_artifact_vetting.py` covering clean galaxies, curved lensing arcs, straight diffraction spikes at multiple angles, chromatic multi-band spikes, edge/NaN coverage defects, and batch ordering
- [x] 2.2 Add `tests/test_sed_photometry.py` covering exact `MJy/sr -> µJy -> m_AB` calibration, multi-scale WCS sky apertures, `3σ` upper limits, color uncertainty propagation, dropout/ERO classification, and JSON/Markdown triage report export

## 3. Real NASA JWST SMACS 0723 3-Band Triage Pipeline & Curated Evidence
- [x] 3.1 Implement `scripts/smacs0723_candidate_triage.py` running automated chromatic diffraction-spike vetting and 3-band NIRCam (`F277W`, `F356W`, `F444W`) WCS forced AB photometry across all 16 SMACS 0723 candidates
- [x] 3.2 Execute live on real JWST FITS mosaics (`F277W`, `F356W`, `F444W`), inspect all generated figures visually, and curate into `docs/figures/` and `docs/reports/smacs0723_multiband_triage.md`
- [x] 3.3 Update `README.md`, `docs/LEARNING_GUIDE.md`, and learning guide artifact with Phase 4 discoveries and figures

## 4. Verification, OpenSpec Sync & Integration
- [x] 4.1 Run `uv run pytest`, `uv run ruff check .`, `uv run ruff format --check .`, and `openspec validate --all`
- [x] 4.2 Sync delta specs to `openspec/specs/` and archive `candidate-vetting-sed-photometry`
- [x] 4.3 Commit on `feat/candidate-vetting-sed-photometry` and merge `--no-ff` into `develop`
