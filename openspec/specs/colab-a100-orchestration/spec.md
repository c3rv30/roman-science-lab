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

### Requirement: Six-band JWST high-redshift Colab A100 discovery notebook
The system SHALL provide a valid nbformat v4 Jupyter notebook at `notebooks/colab_a100_highz_hunter.ipynb` written in English that orchestrates a 6-band (`F090W`, `F150W`, `F200W`, `F277W`, `F356W`, `F444W`, `~175 MP`) high-redshift dropout and morphological anomaly discovery workflow on Google Colab Pro (NVIDIA A100) using public `roman_lab` APIs.

#### Scenario: High-z Colab notebook validity, compilation, and public API conformance
- **WHEN** `notebooks/colab_a100_highz_hunter.ipynb` is parsed as JSON and its Python cells are stripped of IPython magics
- **THEN** every code cell compiles cleanly under `ast.parse`, conforms to nbformat v4, references valid `roman_lab.__all__` symbols (including multi-band CAE, artifact vetting, forced sky-aperture AB photometry, `photo-z` estimation, and live SIMBAD/NED cross-matching), and packages generated figures and reports into an exportable ZIP archive
