# Tasks

## 1. Environment and Package Scaffolding

- [x] 1.1 Replace the placeholder `src/nancy_grace_telescope/` scaffold with `src/roman_lab/` and update `pyproject.toml` (Hatchling backend, `name = "roman-science-lab"`, `requires-python = ">=3.11"`, scientific runtime dependencies, `pytest`/`ruff` dev dependency group, and Ruff configuration); verify `.python-version` resolves all binary wheels cleanly and `uv sync` completes with exit code 0.
- [x] 1.2 Create `tests/conftest.py` with reusable fixtures for synthetic 2D FITS files (standard multi-extension `SCI` HDU, Primary-HDU-only FITS, and NaN/Inf-corrupted FITS) and synthetic Gaussian star fields; verify `uv run pytest --collect-only` discovers the test directory cleanly.

## 2. MAST Data Access Module (`mast_client.py`)

- [x] 2.1 Implement `search_roman_observations`, `download_science_fits`, and `enable_s3_streaming` in `src/roman_lab/mast_client.py` with full type hints, English docstrings, input validation (`max_rows > 0`, `max_files > 0`), and strict calibrated science FITS filtering (`productType="SCIENCE"`, `extension="fits"`, `mrp_only=False`, `flat=True`).
- [x] 2.2 Add `tests/test_mast_client.py` mocking `astroquery.mast.Observations` to verify query criteria (with and without `target_name`), empty-table and zero-product short-circuiting, download file-count caps, invalid argument `ValueError` handling, and AWS S3 streaming activation; verify `uv run pytest tests/test_mast_client.py` passes.

## 3. FITS Ingestion and GPU Imaging Pipeline (`image_pipeline.py`)

- [x] 3.1 Implement `get_device`, `load_fits_band`, `normalize_band_gpu`, and `compose_false_color_rgb` in `src/roman_lab/image_pipeline.py` with `memmap=True`, dynamic 2D HDU fallback, `np.nan_to_num` sanitization, deterministic stratified quantile sampling capped at `2_000_000` pixels, MPS/CUDA-safe `asinh` stretch bounded in `[0.0, 1.0]`, optional `device` injection, and `make_lupton_rgb` composition.
- [x] 3.2 Add `tests/test_image_pipeline.py` covering CUDA/MPS/CPU device priority via mocking, standard vs. fallback FITS loading, `NaN`/`Inf` sanitization, missing/invalid FITS errors, large-array (`> 2_000_000` pixels) stratified quantile normalization, constant/zero band stability, and same-shape vs. mismatched-shape Lupton RGB composition; verify `uv run pytest tests/test_image_pipeline.py` passes.

## 4. Photometric Source Detection and Cutout Extraction (`source_detector.py`)

- [x] 4.1 Implement `detect_astronomical_sources` (`Background2D` + `MedianBackground` + `DAOStarFinder` with adaptive box sizing, descending flux sort, and empty-table schema guarantee) and `extract_cutouts` (boundary-safe `Cutout2D` partial-mode zero-padded `(N, size, size)` `float32` batches) in `src/roman_lab/source_detector.py`.
- [x] 4.2 Add `tests/test_source_detector.py` verifying centroid recovery on synthetic Gaussian star fields, empty structured Astropy `Table` output on blank noise images, small-frame adaptive `Background2D` handling, interior and border/corner zero-padded cutouts, empty coordinate lists, and invalid parameter errors; verify `uv run pytest tests/test_source_detector.py` passes.

## 5. Public Package API and Documentation

- [x] 5.1 Populate `src/roman_lab/__init__.py` re-exporting all 9 public pipeline functions via `__all__` and verify `uv run python -c "import roman_lab; print(roman_lab.__all__)"` succeeds without error.
- [x] 5.2 Write concise English project documentation in `README.md` covering installation (`uv sync`), local macOS vs. Google Colab A100 usage, public API quickstart, testing (`uv run pytest`), and linting (`uv run ruff check .`); verify all documented commands match the repository structure and run cleanly.

## 6. Google Colab A100 Orchestrator Notebook

- [x] 6.1 Generate `notebooks/colab_a100_runner.ipynb` (valid nbformat v4, English markdown and code cells) covering all five required stages: (1) Colab repo setup and GPU/VRAM diagnostics, (2) MAST `ROMAN` query summary table, (3) FITS download and single-band GPU visualization, (4) conditional 3-filter Lupton RGB composition and PNG export, and (5) photometric detection and 4x4 cutout gallery.
- [x] 6.2 Add `tests/test_notebook.py` validating that `notebooks/colab_a100_runner.ipynb` parses as valid nbformat v4 JSON, compiles every Python code cell (ignoring Colab `%`/`!` shell magics) via `ast.parse`, and invokes all expected `roman_lab` public symbols; verify `uv run pytest tests/test_notebook.py` passes.

## 7. End-to-End Verification

- [x] 7.1 Run `uv run ruff check .` and `uv run ruff format --check .` and verify zero lint or formatting issues across `src/` and `tests/`.
- [x] 7.2 Run the full test suite (`uv run pytest -v`) and package import check (`uv run python -c "import roman_lab"`) and verify all tests pass cleanly on the local machine.

## Workflow follow-up

- Run `/opsx-verify` after implementation is complete to validate implementation against all delta specs.
- Commit changes on `feat/roman-science-lab-pipeline` using Conventional Commits in English and merge back into `develop` with `--no-ff`.
- Run `/opsx-archive` to sync delta specs into `openspec/specs/` and archive the completed change.
