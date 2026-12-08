# Design

## Context

See `proposal.md` for motivation and scope. Currently the repository contains a PyCharm-generated `uv` placeholder (`src/nancy_grace_telescope/__init__.py`, `pyproject.toml` with `requires-python = ">=3.14"`, `.python-version = 3.14`, empty `README.md`) alongside `PROJECT_SPEC.md`, OpenSpec configuration, and installed Agent Skills. The pipeline must run reliably both locally on macOS (Apple Silicon MPS / CPU via `uv`) and on Google Colab Pro (NVIDIA A100 CUDA via `pip install -e .`).

## Goals / Non-Goals

**Goals:**
- Establish a clean, well-typed, testable Python package `roman_lab` under `src/roman_lab/` built with `hatchling` and managed with `uv`.
- Enforce a clean separation between network/disk I/O (`mast_client.py`, `load_fits_band`) and pure numerical/GPU functions (`normalize_band_gpu`, `compose_false_color_rgb`, `detect_astronomical_sources`, `extract_cutouts`).
- Guarantee memory safety on large Roman WFI frames (4088x4088+ pixels per detector) via FITS `memmap=True` and capped stratified quantile sampling (`<= 2_000_000` pixels).
- Keep all unit tests 100% offline, deterministic, and fast (<5 seconds) using synthetic FITS HDUs, synthetic Gaussian star fields, and `unittest.mock` patches on `astroquery.mast.Observations`.
- Produce a clean, nbformat-v4-valid `notebooks/colab_a100_runner.ipynb` generated programmatically (following the `jupyter-notebook` skill) to avoid malformed JSON.

**Non-Goals:**
- Implementing abstract repository/adapter layers or dependency-injection frameworks (pragmatic parameter injection such as `device: torch.device | None = None` is sufficient).
- Handling cross-filter WCS reprojection or mosaicking inside `compose_false_color_rgb`.
- Building neural network architectures or training loops beyond outputting `(N, size, size)` float32 cutout batches.

## Decisions

### 1. Python Version Compatibility (`>=3.11` and `.python-version`)
- **Decision:** Set `requires-python = ">=3.11"` in `pyproject.toml` per `PROJECT_SPEC.md`, and pin local `.python-version` to `3.12` (or `3.13` if `uv sync` resolves all wheels cleanly; fallback to `3.12` if `torch` / `photutils` / `scikit-image` lack Python `3.14` binary wheels on macOS arm64).
- **Rationale:** The existing `.python-version` (`3.14`) was auto-created by PyCharm before any scientific packages were added; scientific C/C++/PyTorch ecosystems routinely lag behind bleeding-edge Python releases, and Google Colab currently runs Python 3.11/3.12.
- **Alternative considered:** Keeping `>=3.14` — rejected because it breaks Google Colab compatibility (`requires-python` mismatch) and risks wheel-build failures for `torch` and `photutils`.

### 2. Clean Separation of I/O Boundary vs. Pure Numerical Core
- **Decision:** Keep all `astroquery.mast.Observations` interactions exclusively inside `mast_client.py`, keep disk FITS I/O isolated in `image_pipeline.load_fits_band`, and keep all remaining functions (`normalize_band_gpu`, `compose_false_color_rgb`, `detect_astronomical_sources`, `extract_cutouts`) pure `np.ndarray -> np.ndarray / Table` transformations accepting optional `device: torch.device | None = None` where PyTorch is used.
- **Rationale:** Maximizes testability and notebook ergonomics (`from roman_lab import ...`) without introducing Clean Architecture boilerplate.
- **Alternative considered:** Formal Hexagonal ports/adapters — rejected as unnecessary accidental complexity for a 3-module scientific library.

### 3. Stratified Quantile Sampling and MPS/CUDA Tensor Safety in `normalize_band_gpu`
- **Decision:**
  - Sanitize non-finite values (`np.nan_to_num`) before tensor conversion.
  - Flatten the tensor on the target device; when `tensor.numel() > MAX_QUANTILE_SAMPLE_PIXELS` (`2_000_000`), compute an integer stride `step = math.ceil(numel / MAX_QUANTILE_SAMPLE_PIXELS)` and sample `flat[::step]` deterministically.
  - Perform quantile calculation in `float32` (falling back safely to CPU only for the small `<= 2M` sample if MPS lacks a specific quantile edge case on a given PyTorch build, while keeping full-array `asinh` normalization on the active GPU device).
  - Subtract the lower quantile floor, scale by `max(high - low, eps)` with a dedicated guard returning zeros when `high <= low`, apply `torch.asinh(scaled * ASINH_SOFTENING)` normalized by `math.asinh(ASINH_SOFTENING)`, clamp to `[0.0, 1.0]`, and return `np.float32`.
- **Rationale:** `torch.quantile` rejects tensors larger than `2^24` elements on several PyTorch versions and can OOM on large WFI mosaics; deterministic strided sampling is O(1) memory, reproducible across runs, and representative across the full detector field.
- **Alternative considered:** Random subsampling (`torch.randperm`) — rejected because `randperm(N)` allocates an O(N) index tensor (defeating the memory cap) and introduces non-determinism.

### 4. Dynamic FITS Extension Selection in `load_fits_band`
- **Decision:** Open with `fits.open(fits_path, memmap=True)`. First inspect HDU `ext` (default `1`); if `0 <= ext < len(hdul)` and `hdul[ext].data is not None` and `hdul[ext].data.ndim == 2`, use it. Otherwise iterate over `hdul` in order and select the first HDU with non-None 2D image data, copying the selected header and converting data to `np.float32` sanitized with `np.nan_to_num(..., nan=0.0, posinf=0.0, neginf=0.0)`.
- **Rationale:** Real Roman Level 2/3 FITS files store science data in HDU 1 (`SCI`), while simple FITS files or synthetic products often store 2D data in PrimaryHDU (`0`). Dynamic fallback handles both gracefully without silently returning empty primary HDUs.
- **Alternative considered:** Requiring `"SCI"` extension name strictly — rejected because FITS files from diverse archive stages may omit `EXTNAME="SCI"`.

### 5. Source Detection & Boundary-Safe Cutout Extraction in `source_detector.py`
- **Decision:**
  - Estimate sky background with `photutils.background.Background2D` using `MedianBackground` and `SigmaClip(sigma=3.0)`, dynamically clamping `box_size` to `min(DEFAULT_BOX_SIZE, max(8, min(height, width) // 4))` and `filter_size` to an odd integer `<= box_size` so both small synthetic test images (`64x64`) and large WFI frames (`4088x4088`) work seamlessly.
  - Detect sources on `band - bkg.background` using `DAOStarFinder(fwhm=fwhm, threshold=threshold_sigma * bkg.background_rms_median)` (or fallback RMS via `mad_std` if `background_rms_median <= 0`). When no sources are found (`sources is None`), return a standardized empty `astropy.table.Table` with columns `xcentroid`, `ycentroid`, `flux`, `mag`. When sources are found, sort descending by `flux`.
  - Extract cutouts using `astropy.nddata.Cutout2D(..., mode="partial", fill_value=0.0)` (or equivalent NumPy slice-and-pad helper) so edge sources always produce exact `(size, size)` `float32` chips without raising `PartialOverlapError`.
- **Rationale:** `Cutout2D(..., mode="partial", fill_value=0.0)` is battle-tested Astropy behavior, preserves subpixel centering conventions, and guarantees uniform `(N, size, size)` tensors for PyTorch batching.
- **Alternative considered:** Skipping edge sources — rejected because the batch dimension `N` should match `len(coords)` predictably for downstream indexing.

### 6. Public API Surface (`src/roman_lab/__init__.py`)
- **Decision:** Export all 9 core functions explicitly via `__all__`:
  - `search_roman_observations`, `download_science_fits`, `enable_s3_streaming`
  - `get_device`, `load_fits_band`, `normalize_band_gpu`, `compose_false_color_rgb`
  - `detect_astronomical_sources`, `extract_cutouts`
- **Rationale:** Matches `PROJECT_SPEC.md` Section 4.1 while exposing the full pipeline cleanly for notebook imports.

### 7. Notebook Authoring (`notebooks/colab_a100_runner.ipynb`)
- **Decision:** Generate the notebook using `nbformat` or a clean Python JSON generator (following the `jupyter-notebook` skill) and validate JSON structure and Python syntax of every code cell in tests.
- **Rationale:** Prevents hand-edited JSON corruption and ensures reproducibility.

## Risks / Trade-offs

- **[Python 3.14 wheel unavailability on macOS arm64]** → During `uv sync`, pin `.python-version` to `3.12` (supported by `requires-python = ">=3.11"` and matching Colab's runtime) if Python `3.14` lacks prebuilt wheels for `torch`, `photutils`, or `scikit-image`.
- **[MAST API schema or `ROMAN` public data availability changes]** → Isolate all `astroquery.mast` calls in `mast_client.py`, guard column selection in the notebook against missing optional columns, and cover `mast_client.py` with thorough `unittest.mock` unit tests.
- **[PyTorch MPS `torch.quantile` behavioral differences across PyTorch versions]** → Compute quantiles on the compact `<= 2M`-element sample with an automatic CPU fallback if MPS raises `NotImplementedError`, while keeping full-resolution array math on MPS/CUDA.
- **[Large FITS memory pressure on local laptops]** → Use `memmap=True` in `load_fits_band`, convert directly to `float32`, and keep `torch.no_grad()` around GPU normalization to avoid autograd graph retention.
