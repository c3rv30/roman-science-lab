# From Zero to Computational Astrophysics: `roman-science-lab` Learning Guide
### Learn to process real NASA space telescope imagery step by step with Python and PyTorch

> [!TIP]
> **Who is this guide for?** Anyone curious about science and software engineering—**no prior astronomy background required**. Every astrophysics concept is translated into plain engineering intuition, clean math, and runnable Python code.

---

## 1. What We Are Building (From Deep-Space Photons to PyTorch)

Space telescopes do not take "JPEG photos." They record massive floating-point matrices counting infrared photons across millions of pixels. This project builds the complete bridge between raw NASA archive files and modern GPU visualization and computer vision workflows:

```mermaid
flowchart LR
    A["Space Telescope (Roman WFI)"] --> B["Public MAST Archive (.fits)"]
    B --> C["Module 1: mast_client.py (Query & Download)"]
    C --> D["Module 2: image_pipeline.py (FITS + GPU asinh + RGB)"]
    D --> E["Module 3: source_detector.py (2D Background + Stars + Cutouts)"]
    E --> F["Module 4: colab_a100_runner.ipynb (A100 Gallery)"]
    E --> G["Next: PyTorch ML (Rare Galaxies / Anomalies)"]
```

---

## 2. Glossary: Astronomy Translated for Programmers

Mastering these 8 concepts unlocks 90% of observational astrophysics:

| Astronomy Term | Programmer's Translation | Why It Matters in `roman-science-lab` |
|---|---|---|
| **FITS (`.fits`) & HDUs** | A scientific container (like a multi-layer archive) made of *HDUs*. Each HDU has a `Header` (key-value metadata dictionary) and `Data` (a NumPy array). | Real NASA calibrated files store the science image in HDU `1` (`SCI`), while simpler files use HDU `0`. That is why `load_fits_band` supports dynamic 2D fallback. |
| **Infrared Light & Filters (`F087`, `F129`, `F184`)** | Monochrome sensors behind optical filters capturing wavelengths invisible to human eyes. The number denotes wavelength (e.g., `F184` ≈ 1.84 micrometers). | Because infrared light is invisible, we map the longest wavelength to **Red**, medium to **Green**, and shortest to **Blue** (*scientific false color*). |
| **Extreme Dynamic Range & `asinh` Stretch** | In a `.fits` file, empty sky might have value ~10 while a star core hits ~100,000. On a linear scale, the image looks pure black except for a few white dots. | We apply a hyperbolic `asinh` compression (Lupton stretch) that brings out faint galaxies without blowing out bright stellar cores. |
| **Sky Background (`Background2D`)** | Space is never exact `0.0`: zodiacal dust, scattered light, and detector bias form a smooth, non-zero glow across the frame. | Before searching for stars, `Background2D` models that smooth surface and subtracts it so real objects sit cleanly near zero. |
| **RMS Noise ($\sigma$) & `threshold_sigma`** | The standard deviation of random sky noise. A `5.0` $\sigma$ threshold means: *"only accept a source if it shines at least 5x above background noise."* | Prevents false detections from random sensor noise. |
| **FWHM (*Full Width at Half Maximum*)** | The apparent width (in pixels) of an in-focus point source—due to telescope optics, even a point-like star spreads across multiple pixels. | `DAOStarFinder` searches for 2D Gaussian-shaped peaks matching roughly `fwhm` pixels across. |
| **Flux & Instrumental Magnitude (`mag`)** | **Flux** = total light summed over an object. **Magnitude** = an *inverted* logarithmic brightness scale: a **smaller or negative** number means a **brighter** object. | We sort the output catalog by descending `flux` so the brightest targets come first. |
| **Cutouts `(N, 128, 128)`** | Square "postage stamp" crops centered on each detected star or galaxy, zero-padded cleanly when an object sits near an image border. | Matches the exact batch tensor shape expected by PyTorch computer vision models. |

---

## 3. Step-by-Step Learning Roadmap (6 Modules)

Each module maps directly to the archived implementation plan in [tasks.md](../openspec/changes/archive/2026-12-08-roman-science-lab-pipeline/tasks.md).

### Module 0 — Modern Scientific Python Foundation
- **Goal:** Configure `pyproject.toml`, `uv`, `pytest`, and `ruff`, and understand why pinning a compatible Python runtime (`>=3.11`) matters for C/CUDA scientific libraries.
- **What you learn:**
  - Separating reusable library code (`src/roman_lab/`) from exploratory notebooks (`notebooks/`).
  - How [tests/conftest.py](../tests/conftest.py) generates **synthetic star fields** (2D Gaussians + sky noise) and **mini FITS files** so you can test astrophysics pipelines offline in milliseconds.
- **Verification:** `uv sync` + `uv run pytest --collect-only`.

### Module 1 — Talking to NASA's Public Archive (`mast_client.py`)
- **Goal:** Query **MAST** (*Mikulski Archive for Space Telescopes*), filter strictly for calibrated science FITS files, and enable AWS S3 cloud streaming.
- **What you learn:**
  - What astronomical calibration levels mean (`calib_level 1` raw vs. `2` calibrated exposure vs. `3` combined mosaic).
  - Why isolating all network calls inside a single I/O boundary module ([src/roman_lab/mast_client.py](../src/roman_lab/mast_client.py)) keeps the rest of the pipeline clean and fast to test.
  - How to unit-test external APIs reliably with `unittest.mock` without downloading gigabytes from NASA.
- **Verification:** `uv run pytest tests/test_mast_client.py`.

### Module 2 — Processing Space Light on GPU (`image_pipeline.py`)
- **Goal:** Read large `.fits` arrays safely (`memmap=True`), sanitize broken pixels (`NaN`/`Inf`), normalize on GPU (`cuda` > `mps` > `cpu`), and synthesize calibrated Lupton RGB composites.
- **What you learn:**
  - How `memmap=True` prevents unnecessary RAM spikes when inspecting multi-hundred-MB FITS files.
  - Why `torch.quantile` fails on >16M-pixel mosaics and how **deterministic stratified sampling** (capped at `2_000_000` pixels) solves it cleanly.
  - The math behind hyperbolic dynamic-range compression:
    $$y = \frac{\operatorname{asinh}\!\left(\alpha \cdot \operatorname{clip}\!\left(\frac{x - p_{\text{low}}}{p_{\text{high}} - p_{\text{low}}},\, 0,\, 1\right)\right)}{\operatorname{asinh}(\alpha)}$$
  - How `make_lupton_rgb` preserves true color ratios when combining 3 infrared filter bands.
- **Verification:** `uv run pytest tests/test_image_pipeline.py` (including >2M-pixel arrays, constant images, and `NaN`/`Inf` edge cases).

### Module 3 — Teaching Python to Find Stars and Galaxies (`source_detector.py`)
- **Goal:** Model the 2D sky background, detect luminous sources into an Astropy catalog, and extract a boundary-safe `(N, size, size)` cutout batch for PyTorch.
- **What you learn:**
  - How `Background2D` divides an image into meshes and uses *sigma-clipping* to ignore stars while estimating the sky floor.
  - How `DAOStarFinder` locates peaks with sub-pixel centroid accuracy `(xcentroid, ycentroid)`.
  - How `Cutout2D(..., mode="partial", fill_value=0.0)` extracts exact-size chips even at the very corners of an image.
- **Verification:** `uv run pytest tests/test_source_detector.py` (confirming recovered centroids match our synthetic stars).

### Module 4 — Packaging, Docs, and Google Colab A100 Runner (`colab_a100_runner.ipynb`)
- **Goal:** Expose the public API in [src/roman_lab/__init__.py](../src/roman_lab/__init__.py), document setup and usage in [README.md](../README.md), and generate the 5-stage Colab A100 orchestrator notebook.
- **What you learn:**
  - Packaging a local Python library cleanly with Hatchling so Colab only needs `pip install -e .`.
  - Structuring a reproducible 5-stage notebook (GPU diagnostics → MAST query → single-band render → conditional 3-filter Lupton RGB → 4x4 detected-source cutout gallery).
  - Automatically validating `.ipynb` JSON integrity and Python syntax in [tests/test_notebook.py](../tests/test_notebook.py).
- **Verification:** `uv run ruff check .` + `uv run pytest -v`.

### Module 5 — Exploring the Real Universe (Beyond the MVP)
Once the core pipeline is tested and archived in OpenSpec, you can launch real citizen-science and ML experiments:
1. **First Real Light:** Run the pipeline against live MAST archive products (`ROMAN`, `JWST`, or `HST`).
2. **Rare-Galaxy Hunter with PyTorch:** Feed `(N, 128, 128)` cutouts through a pretrained vision backbone (e.g., DINOv2 / ResNet), project embeddings with UMAP, and hunt for outliers—gravitational lenses, galaxy mergers, and ring galaxies.
3. **Transient & Asteroid Detector:** Align and subtract two epochs of the same sky region to highlight newly appearing supernovae or moving asteroids.

---

## 4. Deep-Dive Study Notes (Q&A Reference)

### 4.1. What Is MAST?
**MAST** stands for **Mikulski Archive for Space Telescopes**.
- Named after former U.S. Senator **Barbara Mikulski** of Maryland, a longtime champion of NASA science and the Hubble Space Telescope.
- Operated by the **Space Telescope Science Institute (STScI)** in Baltimore, MAST is NASA's public, free scientific archive for optical, ultraviolet, and infrared space telescopes—hosting data from **Hubble (`HST`)**, **James Webb (`JWST`)**, **Kepler**, **TESS**, and **Nancy Grace Roman (`ROMAN`)**.

### 4.2. Why Filter by `calib_level=[2, 3]` and `productType="SCIENCE"`?
- **Level 1 (`calib_level=1`):** Raw detector readouts straight from the spacecraft, full of sensor artifacts and lacking sky coordinates.
- **Level 2 (`calib_level=2`):** Individual calibrated exposures ready for scientific measurement.
- **Level 3 (`calib_level=3`):** Combined multi-exposure mosaics—deeper, cleaner, and higher signal-to-noise.
- A single MAST observation bundles dozens of auxiliary files (JPEG previews, telemetry tables, logs). Filtering strictly for `productType="SCIENCE"` and `extension="fits"` ensures we download only real calibrated science imagery.

### 4.3. Why Are Synthetic Stars Modeled as 2D Gaussians (PSF)?
Because of optical diffraction inside a telescope, even a point-like distant star never illuminates just a single pixel—its light spreads smoothly into a tiny bell-shaped profile called the **Point Spread Function (PSF)**:
$$I(x, y) = A \exp\!\left(-\frac{(x - x_0)^2 + (y - y_0)^2}{2\sigma^2}\right)$$
In [tests/conftest.py](../tests/conftest.py), injecting 2D Gaussian stars (`star_sigma = 1.5` → FWHM ≈ 3.5 px) onto noisy sky (`sky_level = 100.0`, `sky_noise = 2.0`) gives us exact ground-truth coordinates `(x, y)` to verify our pipeline offline in milliseconds.

### 4.4. Why `memmap=True` When Opening FITS Files?
Real NASA `.fits` files often weigh **500 MB to 2 GB** because they bundle multiple HDU layers (`SCI` image, `ERR` error map, `DQ` data-quality flags, calibration tables).
- **Without `memmap`:** Opening the file reads the entire multi-layer archive into RAM up front.
- **With `memmap=True`:** The OS maps the file lazily into virtual memory and only pulls bytes from disk for the exact 2D science extension we access—saving gigabytes of RAM on laptops.

### 4.5. Why `asinh` Stretch ("Mathematical HDR for the Universe")?
A raw astronomical image spans an extreme dynamic range:
- Empty sky background ≈ `10`
- A faint spiral galaxy ≈ `25`
- A bright foreground star core ≈ `100,000`

Standard monitors only display **256 brightness levels** (`0`–`255`):
- **Linear scaling:** Maps the faint galaxy (`25`) near `0` → completely black on screen.
- **Logarithmic scaling (`log`):** Explodes at `0` and breaks on negative pixels (common after sky subtraction).
- **Inverse hyperbolic sine (`asinh`):** Behaves **almost linearly near zero** (lifting faint galaxies cleanly without blowing up noise) and **logarithmically at high values** (gently compressing bright stellar cores so they do not saturate the frame).

### 4.6. How Does Lupton RGB (`make_lupton_rgb`) Preserve True Colors?
Infrared wavelengths are invisible to human eyes, so we assign three filters to RGB channels: longest wavelength → **Red** (cooler/dusty regions), middle → **Green**, shortest → **Blue** (hotter/younger stars).
- **Naive per-channel stretching:** Bright objects saturate all three channels to `(255, 255, 255)`, turning colored stars pure **white**.
- **Robert Lupton's algorithm (`make_lupton_rgb`):** Computes total pixel intensity $I = (R + G + B) / 3$, applies the `asinh` stretch (controlled by `stretch` and `Q`) to **$I$ alone**, and scales $R$, $G$, and $B$ by the **same multiplicative factor**. That preserves the physical color ratio $R : G : B$ even in ultra-bright cores—the exact technique behind iconic Hubble and JWST press-release images.

### 4.7. How Does `Background2D` + Sigma-Clipping Measure the Sky Without Counting Stars?
If you take a plain average of the sky, bright stars bias the average upward. `Background2D` solves this cleanly in three steps:
1. Divides the image into a 2D mesh of boxes (adaptively sized by `_compute_background_mesh` so both small `64x64` frames and massive `4088x4088` Roman detectors work).
2. Inside each box, runs **Sigma-Clipping** (`SigmaClip(sigma=3.0)`): iteratively discards pixels more than $3\sigma$ away from the median (stars and cosmic rays!) and estimates the true sky floor with `MedianBackground`.
3. Smoothly interpolates the grid back into a full 2D sky surface (`bkg.background`) and a noise map (`bkg.background_rms_median`). Subtracting `bkg.background` leaves only real astronomical sources hovering over zero.

### 4.8. Sub-Pixel Centroids (`DAOStarFinder`) & Real-World Version Compatibility
`DAOStarFinder` convolves the background-subtracted image with a 2D Gaussian kernel matching `fwhm`, locates peaks above `threshold_sigma * rms`, and computes sub-pixel centers—in our unit tests, stars injected at `(64.0, 64.0)` and `(32.0, 40.0)` are recovered to better than **0.001 pixel** accuracy.
- **Real-world engineering lesson:** Our test suite immediately caught a breaking change in `photutils 3.1.1`, which renamed `xcentroid`/`ycentroid` to `x_centroid`/`y_centroid`. Adding `_normalize_catalog_columns` guarantees a consistent API across both older Colab environments (`photutils 1.x/2.x`) and modern `photutils 3.x`.

### 4.9. Boundary-Safe Cutouts (`Cutout2D(..., mode="partial")`)
When extracting `(N, size, size)` postage-stamp crops for PyTorch, stars near an image edge (e.g., `(1.0, 1.0)`) would normally crash naive NumPy slicing or produce irregular shapes. `astropy.nddata.Cutout2D(..., mode="partial", fill_value=0.0)` guarantees exact `(size, size)` `float32` chips by padding out-of-bounds pixels with `0.0`—ready for batched neural-network inference.

### 4.10. Architecture Trade-Off: Should This Project Use Pydantic?
- **Skip for the current MVP:** Our pipeline passes scientific array/table objects (`np.ndarray`, `torch.Tensor`, `astropy.table.Table`, `fits.Header`) directly between ergonomic notebook functions. Pydantic excels at validating JSON payloads, external dicts, and configuration schemas—not 16-megapixel tensors (which require `arbitrary_types_allowed=True`). Lightweight pure-Python guard clauses (`ValueError`) keep the library fast and dependency-light.
- **When to adopt Pydantic in Phase 2+:**
  1. **Reproducible ML / CLI configs (`pydantic-settings`):** Loading `pipeline_config.yaml` for large A100 sweeps and dumping validated `run_metadata.json` beside experiment outputs.
  2. **Web APIs / Anomaly Dashboards (FastAPI):** Serializing detected candidate anomalies (`DetectedSource(obs_id, ra, dec, flux, mag, anomaly_score)`) to JSON.
  3. **Zero-dependency stepping stone:** Standard-library `@dataclass(frozen=True)` covers 80% of in-memory config grouping before introducing Pydantic.

### 4.11. Clean Packaging (`__all__`, `pip install -e .`) and Automated Notebook Testing
- **Explicit public API (`__all__`):** Re-exporting the 9 core functions in [src/roman_lab/__init__.py](../src/roman_lab/__init__.py) gives notebook users clean one-line imports (`from roman_lab import ...`) while hiding internal helpers (`_stratified_sample`, `_compute_background_mesh`).
- **Editable install on Colab (`%pip install -q -e .`):** Lets Google Colab import `roman_lab` directly from the cloned repo without publishing to PyPI.
- **Automated notebook hygiene:** [tests/test_notebook.py](../tests/test_notebook.py) parses [notebooks/colab_a100_runner.ipynb](../notebooks/colab_a100_runner.ipynb) as nbformat v4 JSON, strips Colab `%`/`!` magics to syntax-check every cell with `ast.parse`, and verifies that every `roman_lab` symbol referenced exists in `__all__`—while `ruff check .` lints the notebook cells natively.

### 4.12. First Real Light Lessons (NGC 3132 on Apple Silicon MPS)
Running [scripts/first_light_demo.py](../scripts/first_light_demo.py) against three real calibrated NASA Level 3 MIRI mosaics (`F1800W`, `F1280W`, `F770W`) of **NGC 3132 (Southern Ring Nebula)** on Apple Silicon (`mps`) immediately taught three authentic observational-astrophysics lessons:
1. **1-pixel mosaic shape drift:** Real drizzled mosaics across filters can differ by a single pixel (`(1163, 1734)` vs. `(1163, 1735)`). Our strict guard clause in `compose_false_color_rgb` caught it immediately instead of silently misaligning channels; cropping to the shared `(min_height, min_width)` bounding box aligns them cleanly.
2. **Irregular detector footprints & sky pedestal:** Real space mosaics contain large zero-valued borders outside the sensor footprint (~20% of pixels). Subtracting the sky floor estimated *only* over valid (`> 0`) footprint pixels restores deep black space and dramatic Lupton RGB contrast—revealing both stars of the central binary system and a background edge-on spiral galaxy.
3. **STScI AWS S3 Open Data (`stpubdata`):** When MAST's CAOM SQL API experiences high latency or while Roman public Level 2/3 science images are pending release, STScI's public S3 bucket streams calibrated NASA FITS files at full speed with zero authentication.
