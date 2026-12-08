# `roman-science-lab`

Modular Python astrophysics and computer vision pipeline for querying, downloading, GPU-normalizing, and extracting photometric sources from **Nancy Grace Roman Space Telescope** `.fits` observations hosted on NASA's **MAST** (*Mikulski Archive for Space Telescopes*).

Built for seamless dual-target execution:
- **Local development on macOS** (Apple Silicon MPS or CPU) with `uv` (`Python >= 3.11`).
- **Large-scale GPU processing on Google Colab Pro (NVIDIA A100 CUDA)** via [notebooks/colab_a100_runner.ipynb](notebooks/colab_a100_runner.ipynb).

---

## Repository Structure

```text
roman-science-lab/
├── pyproject.toml
├── README.md
├── PROJECT_SPEC.md
├── docs/
│   └── LEARNING_GUIDE.md           # Beginner-friendly astrophysics & engineering guide
├── openspec/                       # Spec-driven workflow artifacts
├── src/
│   └── roman_lab/
│       ├── __init__.py             # Public API exports
│       ├── mast_client.py          # MAST query, calibrated FITS download & AWS S3 streaming
│       ├── image_pipeline.py       # memmap FITS loader, GPU asinh stretch & Lupton RGB
│       └── source_detector.py      # Background2D, DAOStarFinder & boundary-safe Cutout2D batches
├── tests/                          # Fast offline pytest suite (synthetic FITS + MAST mocks)
└── notebooks/
    └── colab_a100_runner.ipynb     # 5-stage Google Colab Pro A100 orchestrator notebook
```

New to computational astrophysics? Start with the [Learning Guide](docs/LEARNING_GUIDE.md) for a jargon-free walkthrough of FITS files, `asinh` stretching, Lupton RGB composition, `Background2D`, and `DAOStarFinder`.

---

## Local Setup (macOS / Linux)

Install dependencies with [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync
```

Verify package imports and active hardware accelerator (`cuda` > `mps` > `cpu`):

```bash
uv run python -c "import roman_lab; print(roman_lab.get_device(), roman_lab.__all__)"
```

---

## Quickstart

```python
from pathlib import Path

from roman_lab import (
    compose_false_color_rgb,
    detect_astronomical_sources,
    download_science_fits,
    extract_cutouts,
    load_fits_band,
    normalize_band_gpu,
    search_roman_observations,
)

# 1. Query calibrated Roman image observations from MAST
observations = search_roman_observations(max_rows=10)

# 2. Download up to 3 calibrated science FITS files
fits_paths = download_science_fits(observations, output_dir=Path("data"), max_files=3)

# 3. Load and normalize on GPU (CUDA / MPS) or CPU
band, header = load_fits_band(fits_paths[0])
stretched = normalize_band_gpu(band)

# 4. Detect astronomical sources and extract PyTorch-ready (N, 128, 128) cutouts
catalog = detect_astronomical_sources(band, fwhm=3.0, threshold_sigma=5.0)
coords = list(zip(catalog["xcentroid"][:16], catalog["ycentroid"][:16], strict=True))
cutout_batch = extract_cutouts(band, coords=coords, size=128)
```

---

## Running on Google Colab Pro (NVIDIA A100)

Open [notebooks/colab_a100_runner.ipynb](notebooks/colab_a100_runner.ipynb) in Google Colab with an **A100 GPU** runtime. The notebook orchestrates:
1. Repository clone, `pip install -e .`, and CUDA VRAM verification.
2. Live MAST `ROMAN` query and observation summary table.
3. Science FITS download and high-resolution single-band `asinh` rendering.
4. Conditional 3-filter Lupton infrared false-color RGB export to `outputs/`.
5. Photometric detection and a 4x4 cutout gallery of the brightest detected sources.

---

## Local First-Light Demo (Real NASA FITS on MPS / CUDA / CPU)

Run an end-to-end experiment on three real calibrated NASA Level 3 infrared mosaics (JWST MIRI observations of **NGC 3132**, the Southern Ring Nebula, streamed from STScI's public AWS S3 bucket `stpubdata`):

```bash
uv run python scripts/first_light_demo.py
```

This generates three publication-ready PNGs under `outputs/` (single-band GPU `asinh` stretch, 3-filter Lupton infrared RGB composite, and a 4x4 cutout gallery of the 16 brightest detected sources).

---

## Quality Checks & Testing

All unit tests run offline using synthetic multi-extension FITS files, deterministic Gaussian star fields, and mocked MAST responses:

```bash
# Run unit tests
uv run pytest -v

# Run linter and formatter checks
uv run ruff check .
uv run ruff format --check .
```
