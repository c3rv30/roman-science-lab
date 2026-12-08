# Project: `roman-science-lab`
## Technical Specification and Architecture for Development Agent (PyCharm)

### 1. Project Objective
Build a modular Python pipeline to query, download, and process real scientific observations (`.fits` files) from the **Nancy Grace Roman Space Telescope** via the public **MAST** (*Mikulski Archive for Space Telescopes* - STScI) archive.

The design must support:
1. **Local development and testing** on macOS (Apple Silicon / MPS or CPU) using `uv` for environment and dependency management.
2. **Large-scale GPU-accelerated execution (CUDA)** on **Google Colab Pro (NVIDIA A100)** via Git repository cloning, leveraging high network bandwidth and 40/80 GB of VRAM to process large-format infrared imagery from the *Wide Field Instrument* (WFI).

---

### 2. Required Directory Structure

```text
roman-science-lab/
├── pyproject.toml
├── README.md
├── .gitignore
├── openspec/
│   ├── config.yaml               # Spec-driven configuration (context, rules, and guidance)
│   ├── specs/                    # Source-of-truth system specifications
│   └── changes/                  # Active change proposals, designs, and task lists
├── .agents/                      # Agent skills and commands (OpenSpec + stack skills)
├── src/
│   └── roman_lab/
│       ├── __init__.py
│       ├── mast_client.py        # I/O boundary: querying, filtering, and downloading from MAST / AWS S3
│       ├── image_pipeline.py     # FITS ingestion, background subtraction, and GPU Lupton stretch
│       └── source_detector.py    # Photometric detection and segmentation of stars/galaxies
├── tests/                        # Fast unit tests using synthetic FITS/arrays and MAST mocks
└── notebooks/
    └── colab_a100_runner.ipynb   # Orchestrator notebook ready for Google Colab (A100)
```

---

### 3. Environment Configuration (`pyproject.toml` and `uv`)

Initialize the project with `uv` (Python `>=3.11`):

```toml
[project]
name = "roman-science-lab"
version = "0.1.0"
description = "Astrophysics and computer vision processing pipeline for Nancy Grace Roman Space Telescope data"
readme = "README.md"
requires-python = ">=3.11"
dependencies = [
    "astroquery>=0.4.7",
    "astropy>=6.1.0",
    "photutils>=1.13.0",
    "numpy>=1.26.0",
    "scipy>=1.13.0",
    "matplotlib>=3.9.0",
    "scikit-image>=0.24.0",
    "torch>=2.3.0",
]

[dependency-groups]
dev = [
    "pytest>=8.3.0",
    "ruff>=0.8.0",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/roman_lab"]

[tool.ruff]
line-length = 100
target-version = "py311"

[tool.ruff.lint]
select = ["E", "F", "I", "UP", "B", "SIM"]
```

---

### 4. Module Specification

#### 4.1. `src/roman_lab/__init__.py`
Expose the core public functions for querying, downloading, normalization, and RGB composition.

#### 4.2. `src/roman_lab/mast_client.py`
Responsible for interacting with `astroquery.mast.Observations`:
- `search_roman_observations(target_name: str | None = None, max_rows: int = 25) -> Table`:
  - Queries observations with `obs_collection="ROMAN"`, `dataproduct_type="image"`, `calib_level=[2, 3]`.
  - If `target_name` is provided, filters by `objectname=target_name`.
- `download_science_fits(obs_table: Table, output_dir: Path, max_files: int = 3) -> list[Path]`:
  - Retrieves products via `Observations.get_product_list(obs_table)`.
  - Strictly filters calibrated science files (`productType="SCIENCE"`, `extension="fits"`, `mrp_only=False`).
  - Downloads with `flat=True` into `output_dir` and returns the list of local `Path` objects.
- `enable_s3_streaming() -> None`:
  - Enables `Observations.enable_cloud_dataset(provider="AWS", profile="default")` for direct cloud streaming (e.g., Colab) without prior download when the public bucket is available.

#### 4.3. `src/roman_lab/image_pipeline.py`
Responsible for scientific `.fits` array ingestion and hardware-accelerated processing (`cuda` > `mps` > `cpu`):
- `get_device() -> torch.device`: Automatically detects CUDA (A100 on Colab), MPS (Apple Silicon MacBook Pro), or CPU.
- `load_fits_band(fits_path: Path, ext: int = 1) -> tuple[np.ndarray, fits.Header]`:
  - Opens the FITS file using `memmap=True`.
  - Converts the science extension (`SCI`, index `1` by default, with dynamic fallback to the first valid 2D extension if the HDU layout varies) to `np.float32`, cleaning `NaN` and infinite values with `np.nan_to_num`.
- `normalize_band_gpu(band: np.ndarray, low_pct: float = 0.5, high_pct: float = 99.7) -> np.ndarray`:
  - Transfers the array to a `torch.Tensor` on the active device (`cuda` / `mps` / `cpu`).
  - Estimates the sky background noise floor and upper percentile using stratified sampling (max 2M pixels to avoid out-of-memory issues in `torch.quantile`).
  - Applies background subtraction and hyperbolic nonlinear compression (`torch.asinh`) to preserve both faint galaxies and bright stellar cores.
  - Returns a `float32` NumPy array normalized to `[0.0, 1.0]`.
- `compose_false_color_rgb(red_band: np.ndarray, green_band: np.ndarray, blue_band: np.ndarray, stretch: float = 0.4, q: float = 8.0) -> np.ndarray`:
  - Normalizes each infrared band (e.g., `F184`, `F129`, `F087` filters) on GPU and generates a calibrated RGB composite using `astropy.visualization.make_lupton_rgb`.

#### 4.4. `src/roman_lab/source_detector.py`
Photometric extraction and cutout generation module for downstream computer vision models:
- `detect_astronomical_sources(band: np.ndarray, fwhm: float = 3.0, threshold_sigma: float = 5.0)`:
  - Estimates the 2D sky background (`Background2D` with `MedianBackground` from `photutils.background`).
  - Detects point and extended sources using `DAOStarFinder` or segmentation (`detect_sources` + `deblend_sources`).
  - Returns an Astropy `Table` with centroids `(xcentroid, ycentroid)`, flux, and instrumental magnitude.
- `extract_cutouts(band: np.ndarray, coords: list[tuple[float, float]], size: int = 128) -> np.ndarray`:
  - Produces a `(N, size, size)` batch array of cutouts centered on the brightest or most extended objects, ready for PyTorch inference or clustering.

---

### 5. Orchestrator Notebook (`notebooks/colab_a100_runner.ipynb`)

Create a valid Jupyter `.ipynb` notebook with the following structured cells:
1. **Environment setup and GPU check:** Clone repository, install dependencies (`pip install -e .`), and print `torch.cuda.get_device_name(0)` along with available VRAM.
2. **MAST query:** Query the latest observations from `obs_collection="ROMAN"` and display a summary table (`obs_id`, `target_name`, `filters`, `t_exptime`, `s_ra`, `s_dec`).
3. **Download and single-band visualization:** Download up to 3 FITS files, load the science extension, run `normalize_band_gpu`, and render in high resolution (`cmap="magma"` or `"inferno"`).
4. **Infrared false-color composition (if >= 3 filters exist for the same target):** Combine long/medium/short wavelength bands with `compose_false_color_rgb` and save a high-resolution PNG.
5. **Photometric detection and cutout gallery:** Run `detect_astronomical_sources` on the field and plot a 4x4 grid of the most interesting detected objects.

---

### 6. Engineering Standards: Clean Code and Pragmatic Modular Architecture

This project enforces **strict Clean Code** paired with a **pragmatic modular architecture** (avoiding over-engineered Hexagonal/Onion layers while the scope remains a scientific library used from notebooks and scripts):

- **Language policy (English only):**
  - All project artifacts must be written in **English**: source code, identifiers, docstrings, comments, tests, Jupyter notebooks, documentation (`README.md`, specifications), commit messages, and OpenSpec artifacts.
- **Mandatory Clean Code practices:**
  - Small, focused functions with a single responsibility and no hidden side effects.
  - Complete `type hints` across the entire public API and internal helpers.
  - Clear docstrings specifying physical units, expected value ranges, and array/tensor shapes.
  - Named constants instead of magic numbers (e.g., `MAX_QUANTILE_SAMPLE_PIXELS = 2_000_000`).
  - Defensive handling of real astrophysical edge cases: varying FITS HDU layouts, `NaN`/`Inf` values, empty or constant arrays, cutouts near image boundaries, and GPU memory safety.
  - Automated quality checks with `ruff` (linting + formatting) and fast unit tests with `pytest` using synthetic FITS/arrays and MAST mocks (zero network or multi-GB file dependencies).
- **Pragmatic separation of concerns (I/O vs. computation):**
  - **Network/I/O boundary:** isolated in `mast_client.py` (and disk FITS ingestion in `load_fits_band`).
  - **Pure numerical core:** processing functions in `image_pipeline.py` and `source_detector.py` operate directly on `np.ndarray` / `torch.Tensor`, decoupled from MAST and filesystem paths.
  - **Lightweight parameter injection:** accept optional runtime dependencies via arguments (e.g., `device: torch.device | None = None`) for testability and portability across macOS MPS, CPU, and Colab CUDA A100.
- **Version control (Gitflow):**
  - Permanent `main` (production) and `develop` (integration) branches.
  - Every phase, feature, or fix is developed on a dedicated branch created from `develop` (`feat/...`, `fix/...`), committed with *Conventional Commits*, and merged back into `develop` using `--no-ff`.

---

### 7. Spec-Driven Workflow with OpenSpec

The project uses **OpenSpec** (`schema: spec-driven`) to plan, specify, implement, and verify changes traceably:

- **Initialization:** `openspec init --tools antigravity --no-animation` (creates `openspec/config.yaml`, `openspec/specs/`, `openspec/changes/`, and 12 skills/commands in `.agents/`).
- **Workflow lifecycle:**
  1. `/opsx-propose` (or `/opsx-new` + `/opsx-ff`): generates proposal, delta specs, design, and task checklist before writing code.
  2. `/opsx-apply`: implements tasks against the specs.
  3. `/opsx-verify`: validates that implementation matches specs and tests.
  4. `/opsx-archive`: syncs delta specs into `openspec/specs/` and archives the completed change.
- **Recommended `openspec/config.yaml` context:** enforce **English** for all OpenSpec artifacts and code, dual-target execution (macOS Apple Silicon MPS/CPU + Google Colab CUDA A100), Clean Code / `pytest` / `ruff` standards, and Gitflow.

---

### 8. Recommended Agent Skills and Plugins

#### 8.1. Agent Skills (`npx skills add`)
Recommended skills to equip the agent with specialized patterns for the `roman-science-lab` stack:

- **Astrophysics, FITS, and Photometry:**
  - `npx skills add K-Dense-AI/scientific-agent-skills --skill astropy scientific-visualization` *(Astropy FITS I/O, WCS, tables, units, and scientific visualization with `uv`)*.
  - `npx skills add tondevrel/scientific-agent-skills --skill photutils` *(dedicated `photutils` patterns: `Background2D`, `DAOStarFinder`, segmentation)*.
- **PyTorch GPU and Jupyter Notebooks:**
  - `npx skills add affaan-m/ecc --skill pytorch-patterns` *(GPU memory management for MPS/CUDA and idiomatic tensor patterns)*.
  - `npx skills add openai/skills --skill jupyter-notebook` *(clean, reproducible `.ipynb` authoring without JSON corruption)*.
- **Modern Python (`uv`, `ruff`, `pytest`) and Clean Code:**
  - `npx skills add trailofbits/skills@modern-python` *(modern Python workflow with `uv`, `ruff`, `pytest`, and typing)*.
  - `npx skills add https://github.com/ertugrul-dmr/clean-code-skills --skill python-clean-code` *(Clean Code principles tailored to Python)*.
  - `npx skills add wshobson/agents --skill python-testing-patterns` *(fixtures, network/MAST mocking, parametrization, and coverage with `pytest`)*.

#### 8.2. PyCharm Plugins (JetBrains Marketplace) and Tooling
Install via **Settings (`Cmd+,`) → Plugins → Marketplace**:

- **FITS Viewer** *(essential)*: native `.fits` inspection inside PyCharm with `asinh`/log/linear stretch, Matplotlib colormaps, interactive histogram, pixel/RA-Dec readout, and lazy loading for large Roman WFI images.
- **OpenSpec** *(by John Boyce)*: IDE-native integration for `propose → implement → archive`, change deltas view, and spec validation *(lightweight read-only alternative: **spek - OpenSpec Viewer**)*.
- **Ruff** *(or **RyeCharm** for Ruff + `uv`)*: real-time linting, formatting, and import sorting driven by `pyproject.toml`.
- **Built-in PyCharm capabilities (no external plugin needed):** native `uv` environment management, Jupyter Notebook support, and scientific tools (**Plots** and **Data View** for NumPy arrays).
- **Optional future additions:** **Slabview HDF5/netCDF Viewer** (if `.h5`/`.nc` products are added later) and the `sandyyuan-astro_mcp` MCP server for direct astronomical catalog queries.

---

### 9. Execution Instructions for the Agent (Antigravity)
1. Verify OpenSpec initialization (`openspec/config.yaml`) and configure the project context (including the English-only policy).
2. Install the selected Agent Skills from Section 8.1.
3. Create the complete directory and file structure described in Sections 2 to 5, adhering to Section 6 standards (English only, Clean Code, I/O vs. computation separation, and `tests/`).
4. Configure a standard Python `.gitignore` (ignoring `.venv/`, `__pycache__/`, `data/`, `*.fits`, `outputs/`).
5. Run `uv sync` to validate dependency resolution, verify package imports (`uv run python -c "import roman_lab"`), run linting (`uv run ruff check .`), and execute the test suite (`uv run pytest`).