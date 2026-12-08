# Changelog

All notable changes to `roman-science-lab` are documented in this file.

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
