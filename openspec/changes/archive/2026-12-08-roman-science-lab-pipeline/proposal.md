# Proposal

## Why

Scientific observations from the Nancy Grace Roman Space Telescope Wide Field Instrument (WFI) are large-format infrared FITS images that require an ergonomic, reproducible Python pipeline for archive discovery, GPU-accelerated visualization, and photometric source extraction. This change replaces the empty project scaffold with the complete `roman-science-lab` package, test suite, and Google Colab A100 orchestrator notebook so researchers can develop locally on macOS (Apple Silicon MPS / CPU) and scale seamlessly to cloud GPUs (NVIDIA A100 CUDA).

## What Changes

- **BREAKING**: Replace the placeholder `nancy_grace_telescope` package scaffold (`src/nancy_grace_telescope/`) and `pyproject.toml` metadata with the `roman-science-lab` package (`src/roman_lab/`, Hatchling build backend, `requires-python = ">=3.11"`, scientific runtime dependencies, and `pytest`/`ruff` dev dependencies).
- Add `src/roman_lab/mast_client.py` providing MAST observation search, calibrated science FITS downloading, and AWS S3 cloud streaming activation.
- Add `src/roman_lab/image_pipeline.py` providing automatic PyTorch device selection (`cuda` > `mps` > `cpu`), memory-mapped FITS loading with 2D HDU fallback and `NaN`/`Inf` sanitization, GPU-accelerated stratified-quantile `asinh` normalization, and Lupton false-color RGB composition.
- Add `src/roman_lab/source_detector.py` providing 2D sky background estimation (`Background2D`), photometric source detection returning an Astropy catalog, and boundary-safe `(N, size, size)` cutout batch extraction.
- Add `src/roman_lab/__init__.py` re-exporting the public pipeline API.
- Add `notebooks/colab_a100_runner.ipynb` orchestrating GPU verification, MAST queries, single-band rendering, optional 3-filter false-color RGB composition, and a 4x4 photometric cutout gallery.
- Add a fast unit test suite under `tests/` using synthetic FITS files, synthetic astronomical images, and MAST mocks (no live network or large downloads required), plus concise English project documentation in `README.md`.

### Scope Boundaries

- **In Scope:**
  - Package restructuring (`pyproject.toml`, `.python-version` compatibility adjustment if needed, `src/roman_lab/`, `tests/`, `notebooks/colab_a100_runner.ipynb`, `README.md`).
  - Core pipeline modules (`mast_client`, `image_pipeline`, `source_detector`) following Clean Code practices and I/O vs. pure-computation separation.
  - Offline unit testing (`pytest`) and static quality checks (`ruff`).
- **Out of Scope:**
  - Deep learning model training, fine-tuning, or inference architectures beyond producing PyTorch-ready cutout batches.
  - Multi-telescope support (e.g., JWST, HST) or distributed job queues/REST APIs.
  - Astrometric reprojection / WCS mosaicking across mismatched filter frames (RGB composition assumes co-aligned same-shape band arrays).
  - Live integration tests hitting MAST servers during CI/local unit test runs.

## Capabilities

### New Capabilities
- `mast-data-access`: Query Nancy Grace Roman Space Telescope image observations in MAST, filter and download calibrated science FITS files, and enable AWS S3 cloud streaming.
- `fits-gpu-imaging`: Auto-select hardware accelerator (`cuda` > `mps` > `cpu`), load scientific FITS bands with dynamic 2D extension fallback and sanitization, normalize bands on GPU via stratified quantile estimation and `asinh` stretch, and compose calibrated Lupton false-color RGB images.
- `photometric-source-extraction`: Estimate 2D sky background, detect point and extended astronomical sources into an Astropy photometric table, and extract boundary-safe `(N, size, size)` cutout batches ready for PyTorch vision workflows.
- `colab-a100-orchestration`: Provide a structured Google Colab Pro (A100) notebook orchestrating setup, GPU diagnostics, MAST discovery, single-band display, false-color RGB rendering, and a 4x4 detected-source cutout gallery.

### Modified Capabilities
<!-- No existing specifications in openspec/specs/ yet. -->

## Impact

- **Project configuration & packaging:** `pyproject.toml`, `uv.lock`, `.python-version` (currently pinned to `3.14`; may require pinning to a Python `3.11`–`3.13` release with full binary wheel support for `torch`, `astropy`, `photutils`, and `scikit-image`).
- **Source code:** Removes placeholder `src/nancy_grace_telescope/__init__.py`; introduces `src/roman_lab/{__init__,mast_client,image_pipeline,source_detector}.py`.
- **Testing & tooling:** Introduces `tests/` (`pytest`), `ruff` lint/format configuration in `pyproject.toml`, and `notebooks/colab_a100_runner.ipynb`.
- **Dependencies:** Adds `astroquery`, `astropy`, `photutils`, `numpy`, `scipy`, `matplotlib`, `scikit-image`, `torch` (runtime) and `pytest`, `ruff` (dev).
