# colab-a100-orchestration Specification

## Purpose
Provide an executable, clean Google Colab Pro (NVIDIA A100) Jupyter notebook orchestrating end-to-end MAST discovery, GPU FITS normalization, false-color RGB rendering, and photometric cutout gallery visualization using the `roman_lab` public API.

## Requirements

### Requirement: Google Colab A100 orchestrator notebook structure
The system SHALL provide a valid nbformat v4 Jupyter notebook at `notebooks/colab_a100_runner.ipynb` written in English that orchestrates the end-to-end `roman_lab` pipeline for Google Colab Pro (NVIDIA A100).

#### Scenario: Notebook JSON validity and structural completeness
- **WHEN** `notebooks/colab_a100_runner.ipynb` is parsed as JSON
- **THEN** it conforms to Jupyter nbformat v4, contains English markdown and Python code cells with valid syntax, and references only public symbols from `roman_lab`

### Requirement: Five-stage end-to-end astrophysics workflow cells
The orchestrator notebook SHALL include five ordered stages: (1) Colab repository setup and CUDA GPU/VRAM verification, (2) MAST `ROMAN` observation discovery table (`obs_id`, `target_name`, `filters`, `t_exptime`, `s_ra`, `s_dec`), (3) FITS download and single-band `normalize_band_gpu` visualization (`magma` or `inferno`), (4) conditional 3-filter `compose_false_color_rgb` PNG export, and (5) `detect_astronomical_sources` and `extract_cutouts` 4x4 cutout gallery.

#### Scenario: Graceful handling when fewer than 3 same-target filters exist
- **WHEN** Stage 4 executes and fewer than 3 matching same-target filter FITS files are available
- **THEN** the cell prints a clear informative message and skips RGB composition without crashing
