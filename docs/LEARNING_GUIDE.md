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

![NGC 3132 Lupton Infrared False-Color RGB](figures/first_light_ngc3132_lupton_rgb.png)

| Single-Band `F770W` GPU `asinh` Stretch | Top 16 Detected Sources (4x4 Cutout Gallery) |
| :---: | :---: |
| ![NGC 3132 F770W Single-Band GPU Stretch](figures/first_light_single_band_f770w.png) | ![Top 16 Detected Sources 4x4 Cutout Gallery](figures/first_light_cutout_gallery_4x4.png) |

### 4.13. Self-Supervised PyTorch Anomaly Hunting (`anomaly_detector.py`)
How do you find rare galaxies or cosmic anomalies when nobody has labeled your dataset? A **Convolutional Autoencoder (`CutoutAutoencoder`)** solves this in an unsupervised way:
1. **Per-cutout `asinh` normalization (`preprocess_cutouts`):** Scales every cutout independently into `[0, 1]` so the neural network learns **shapes** (point stars vs. rings, bars, filaments) instead of raw brightness.
2. **Bottleneck compression (`(B, 1, S, S) → (B, 16) → (B, 1, S, S)`):** Three stride-2 convolutional layers compress each `64x64` cutout down to just 16 numbers (`latent_dim=16`), then three transposed convolutions reconstruct it. Because the network sees mostly common morphologies during training, it reconstructs typical objects accurately while struggling on rare morphologies.
3. **Composite Anomaly Score (`score_cutout_anomalies`):** Combines standardized per-cutout MSE reconstruction error ($e_i$) with Euclidean distance from the median latent embedding ($d_i = \|z_i - \operatorname{median}(Z)\|_2$):
   $$\text{score}_i = 0.5\,z(e_i) + 0.5\,z(d_i)$$
4. **Real-world lesson on NGC 3132:** Running [scripts/anomaly_hunt_demo.py](../scripts/anomaly_hunt_demo.py) first revealed mosaic edge cliffs and a dead pixel—proving why ML pipelines in astronomy must filter out sensor-footprint borders (`>= 98%` valid interior pixels). Once filtered to interior cutouts, the PyTorch CAE trained in ~10 seconds on Apple Silicon `mps` (`MSE: 0.0838 → 0.0069`) and **unsupervisedly ranked the famous edge-on background spiral galaxy behind NGC 3132 (`x=626, y=768`) as Rank #2 out of 400 real sources**.

![NGC 3132 Top Morphological Anomalies (PyTorch CAE)](figures/anomaly_hunt_ngc3132_top_anomalies.png)

![CutoutAutoencoder MSE Training Curve on MPS](figures/anomaly_hunt_loss_curve.png)

### 4.14. Scaling to Webb's First Deep Field (`SMACS 0723`) & Sky Coordinates (`WCS`)
Running [scripts/smacs0723_deep_field_hunt.py](../scripts/smacs0723_deep_field_hunt.py) scales the exact same pipeline to a real **311 MB, 11.6-megapixel (`2301 x 5062`) NASA JWST NIRCam `F356W` mosaic of SMACS 0723**. In ~15 seconds on Apple Silicon `mps`, the pipeline detects **6,068 real deep-field sources**, trains `CutoutAutoencoder` (`latent_dim=16`, 25 epochs, `MSE: 0.10424 → 0.01371`) on 800 interior `64x64` cutouts, and converts every top anomaly's pixel centroid into standard astronomical **ICRS `(RA, Dec)`** coordinates using `astropy.wcs.WCS(header).pixel_to_world(x, y)`:
- **Gravitational lensing arcs:** Rank #3 (`RA=110.79913°, Dec=-73.44807°`, `score=7.11`) and Rank #5 (`RA=110.82314°, Dec=-73.45488°`, `score=4.44`) surface genuine lensed background galaxies bent by the massive foreground galaxy cluster 4.6 billion light-years away.
- **Galaxy mergers & close pairs:** Rank #15 (`RA=110.83090°, Dec=-73.44436°`, `score=2.91`) captures a textbook interacting galaxy merger with a curved tidal tail, alongside close double-galaxy pairs and inclined spirals (Ranks #6, #7, #8, #11).
- **Sensor artifacts (`DQ` HDU lesson):** Rank #1 (`score=12.70`) highlights an elongated galaxy next to isolated hot/dead sensor pixels, illustrating why large-scale Roman and JWST ML pipelines pair interior-footprint filtering with FITS `DQ` (*Data Quality*) bitmask filtering.

| SMACS 0723 Annotated Deep-Field Map | Top 16 Anomalies with ICRS `(RA, Dec)` |
| :---: | :---: |
| ![SMACS 0723 Deep-Field Anomaly Map](figures/smacs0723_deep_field_anomalies_map.png) | ![SMACS 0723 Top 16 Morphological Anomalies](figures/smacs0723_top16_anomalies_grid.png) |

### 4.15. Multi-Band 3-Channel CAE & Latent Manifold (`Stephan's Quintet`, JWST MIRI)
Running [scripts/stephans_quintet_multiband_hunt.py](../scripts/stephans_quintet_multiband_hunt.py) combines three real calibrated JWST MIRI Level 3 filters (`F1500W`, `F1000W`, `F770W`) covering **NGC 7318A**, **NGC 7318B**, the intergalactic shock wave, and the **24M-$M_\odot$ AGN in NGC 7319** (`14.15 s` end-to-end on Apple Silicon `mps`):
1. **Why naive autoencoders over-rank faint noise:** Stretching low-S/N patches to `[0, 1]` turns random photon noise into high-frequency static that no bottleneck can reconstruct. Filtering sources to **S/N ≥ 15** via the FITS `ERR` extension and suppressing `< 1.5σ` sky static while preserving inter-band color ratios solves this cleanly.
2. **Preventing sparse-background decoder collapse:** Pairing `GroupNorm` with pure `MSELoss` (instead of L1 on mostly-black cutouts) enables a 4-stage 3-channel CAE (`latent_dim=24`) to converge smoothly (`0.17002 → 0.00631` in 11.5 s), while 72 px spatial Non-Maximum Suppression ensures spatially distinct top anomalies.
3. **Physics validated in Color-Color & Latent Space:** Unsupervised outliers `#3`, `#4`, and `#12` surface emerald-green **10 µm-peaked knots** along the intergalactic shock front (warm shock-excited molecular hydrogen $H_2$ 0–0 S(3) at 9.66 µm inside `F1000W`), alongside intense 15 µm AGN rays around NGC 7319 and a blazing `S/N = 675` tidal starburst knot (`#7`).

![Stephan's Quintet Lupton RGB Map with Top 12 Multi-Band Anomalies](figures/stephans_quintet_lupton_anomalies_map.png)

![Stephan's Quintet Top 8 Multi-Band RGB Diagnostics & SEDs](figures/stephans_quintet_multiband_diagnostics.png)

![Stephan's Quintet 24D Latent Manifold vs. MIRI Color-Color Diagram](figures/stephans_quintet_latent_and_color_space.png)

### 4.16. Phase 3: Live Astronomical Catalog Cross-Matching (`SIMBAD` + `NASA NED`)
Finding rare morphologies is only half the scientific loop—the next step is asking: *"Has anyone already cataloged this object, and how far away is it?"* [src/roman_lab/catalog_matcher.py](../src/roman_lab/catalog_matcher.py) automates this directly from FITS WCS headers:
1. **Resilient IVOA TAP + NASA NED dual lookup:** `query_simbad_cone` sends synchronous ADQL/JSON cone searches with automatic mirror fallback (`simbad.cfa.harvard.edu` → `simbad.cds.unistra.fr`), while `query_ned_cone` queries NASA/IPAC's Extragalactic Database (`astroquery.ipac.ned.Ned`) for faint high-redshift galaxies and gravitational lenses.
2. **Real-data live discovery run on SMACS 0723 ([scripts/deep_field_discovery_hunt.py](../scripts/deep_field_discovery_hunt.py)):** Cross-matching the Top 16 spatially distinct (`72 px` NMS, `S/N ≥ 15`) unsupervised deep-field anomalies within a `2.5"` cone confirmed **5 high-redshift galaxies & gravitational lenses** (including `SMACS J0723-73:[MJR2023] 013.4`, a confirmed `G_Lens` at **$z = 3.23$** matched to `0.06"`, and our giant lensing arc at **$z = 1.50$**) and flagged **11 `UNCATALOGED CANDIDATE`** patches (including real uncataloged galaxies and pairs such as `#2`, `#10`, `#13`, and `#15`, alongside two real galaxies `#8` and `#11` crossed by JWST diffraction spikes).
3. **Full clickable catalog report:** See [docs/reports/smacs0723_discovery_report.md](reports/smacs0723_discovery_report.md) for exact coordinates, redshifts, and direct ESASky/Aladin inspection links.

![SMACS 0723 Live SIMBAD + NASA NED Discovery Board](figures/discovery_crossmatch_summary.png)

### 4.17. Phase 4: Automated Diffraction-Spike Vetting & 3-Band NIRCam Forced AB Photometry
Moving from raw morphological anomaly scores to quantitative observational astrophysics requires two additional pillars now implemented in [src/roman_lab/artifact_vetting.py](../src/roman_lab/artifact_vetting.py) and [src/roman_lab/sed_photometry.py](../src/roman_lab/sed_photometry.py):
1. **Optical-physics diffraction-spike vetting (`vet_multiband_cutout_batch`):** JWST's hexagonal primary mirror produces razor-sharp chromatic Airy interference rays (`FWHM ~ 2 px`) that traverse cutouts edge-to-edge, whereas real galaxies and curved gravitational lensing arcs are broader and fade before reaching opposite cutout borders. Measuring bilateral `±3 px` ridge contrast across all angles and offsets (`-46%..+46%`) across `F277W`/`F356W`/`F444W` automatically flags all **3 spike-contaminated SMACS 0723 cutouts** (`#8` at `90°`, `#10` at `26°`, `#11` at `90°`) while keeping **13/13 genuine astrophysical sources** (`CLEAN_ASTRO`), including the curved `z = 1.50` lensing arc `#5` and the `z = 3.23` `G_Lens` `#9`.
2. **WCS-calibrated forced sky-aperture AB photometry (`measure_multiband_seds`):** Using `SkyCircularAperture` (`r = 0.35"`) with sigma-clipped local `SkyCircularAnnulus` (`0.65"–1.05"`) sky subtraction and exact STScI FITS `PIXAR_SR` conversion ($F_\nu\,[\mu\text{Jy}] = \sum I_i \times 10^{12} \times \text{PIXAR\_SR}$, $m_{\text{AB}} = 23.90 - 2.5\log_{10} F_\nu$), [scripts/smacs0723_candidate_triage.py](../scripts/smacs0723_candidate_triage.py) measures calibrated AB SEDs across all 3 NIRCam LW mosaics (`F277W`, `F356W`, `F444W`) in `22.8 s`.
3. **Physical interpretation & scientific honesty:** The giant lensing arc `#5` ($z = 1.50$) exhibits a textbook redshifted `1.6 µm` stellar bump peaking near `4.0 µm` (`F277W = 23.76 → F356W = 23.26`, `F277W - F444W = +0.44 ± 0.16`, `RED_GALAXY`); clean uncataloged compact galaxies `#6`, `#7`, and `#12` share flat/slightly positive LW colors (`+0.07` to `+0.13`) similar to `#9` (`z = 3.23`) and `#16` (`z = 1.48`), whereas `#2`, `#4`, and `#13` show steep blue Rayleigh-Jeans slopes (`-0.80` to `-0.85`). None of these 16 bright (`23.3–26.2 mag AB`) LW-selected objects are `F277W`-dropouts or Extremely Red Objects (`>= 1.0 mag`), demonstrating quantitatively why `z > 8` dropout searches require deeper (`27–29 mag`) short-wavelength NIRCam mosaics (`F090W`/`F150W`). Full table: [docs/reports/smacs0723_multiband_triage.md](reports/smacs0723_multiband_triage.md).

![SMACS 0723 3-Band NIRCam RGB Triage Board](figures/smacs0723_multiband_rgb_triage.png)

![SMACS 0723 NIRCam Color-Color Diagram & Multi-Band AB SEDs](figures/smacs0723_nircam_color_sed.png)

### 4.18. Phase 5: 6-Band Early-Universe Lyman-Break Dropouts ($z = 6.38\text{--}8.50$), Bayesian `photo-z` & Google Colab Pro (NVIDIA A100)
Phase 4 taught us an essential physical truth: 3 Long-Wavelength bands (`2.7–4.4 µm`) alone suffer from a classic **redshift degeneracy** between an intermediate-redshift (`z ~ 1.5–3`) Balmer/dust break and an early-universe (`z > 7`) **Lyman-alpha break** (`1216 Å` neutral hydrogen absorption in the intergalactic medium). Phase 5 breaks that degeneracy cleanly via [src/roman_lab/photo_z.py](../src/roman_lab/photo_z.py), [src/roman_lab/remote_fits.py](../src/roman_lab/remote_fits.py), and [notebooks/colab_a100_highz_hunter.ipynb](../notebooks/colab_a100_highz_hunter.ipynb):
1. **Zero-Disk HTTP `206 Range` FITS Sub-Mosaic Streaming (`remote_fits.py`):** Each calibrated JWST NIRCam Short-Wavelength mosaic (`F090W`, `F150W`, `F200W`, `0.031"/px`) weighs `1.68 GB` on STScI's AWS S3 bucket (`5.04 GB` total). Rather than filling a laptop's SSD, `index_remote_fits` reads only the `2880`-byte FITS header blocks via HTTP `Range` requests, and `stream_remote_band_submosaic` streams the exact `SCI`/`ERR`/`WHT` pixel rows around `(RA, Dec)` while shifting `CRPIX1`/`CRPIX2` so WCS `SkyCircularAperture` forced photometry matches full-mosaic photometry identically with **0 MB of disk**.
2. **Bayesian Multi-Template `photo-z` Engine (`photo_z.py`):** Fits linear `µJy` flux densities (preserving noisy or negative `F090W` non-detection pixels without upper-limit bias!) across $z = 0.05\text{--}14.0$ against analytical templates modeling Madau IGM Lyα/Lyc transmission, Balmer/`4000 Å` breaks, the `1.6 µm` stellar H⁻ bump, wide-band `[OIII]+Hβ` (`5007 Å`) and `Hα` (`6563 Å`) nebular emission boosts, and heavily dust-obscured HST-dark (`A_V ~ 3.4`) interlopers.
3. **Real 6-Band JWST NIRSpec Validation ([scripts/smacs0723_photoz_benchmark.py](../scripts/smacs0723_photoz_benchmark.py), `σ_NMAD = 0.1065`):** Across 8 spectroscopically confirmed SMACS 0723 galaxies (`z_spec = 1.082` to `8.496`), all **4 famous Epoch-of-Reionization NIRSpec galaxies** are recovered within `< 8%` (`|Δz|/(1+z) <= 0.079`, `P(z >= 6) = 1.00`): **`JWST ERO 04590`** ($z_{\text{spec}} = 8.496$, `~13.1 Gyr` lookback: `F090W > 28.83 mag AB` total dropout $\rightarrow$ `F444W = 26.36 mag AB` `[OIII]+Hβ` boost, $z_{\text{phot}} = 7.90$), **`JWST ERO 06355`** ($z_{\text{spec}} = 7.664 \rightarrow z_{\text{phot}} = 8.35$), **`JWST ERO 10612`** ($z_{\text{spec}} = 7.659 \rightarrow z_{\text{phot}} = 8.15$), and **`JWST ERO 05144`** ($z_{\text{spec}} = 6.379 \rightarrow z_{\text{phot}} = 6.20$, `[OIII]+Hβ` peaking inside `F356W` at `S/N = 75.7`!), while collapsing `SMACS #5 Giant Arc` ($z_{\text{spec}} = 1.500$) onto an **exact $z_{\text{phot}} = 1.50$** and rejecting HST-dark dusty galaxy `WDF-C-2420` ($z_{\text{spec}} = 2.741$, `P(z >= 6) = 0.00`). Full table: [docs/reports/smacs0723_photoz_benchmark.md](reports/smacs0723_photoz_benchmark.md).
4. **Unleashing Google Colab Pro (NVIDIA A100):** On an A100 VM (`~100 GB` disk + `40/80 GB` VRAM + `TF32` tensor cores), [notebooks/colab_a100_highz_hunter.ipynb](../notebooks/colab_a100_highz_hunter.ipynb) downloads all 6 full mosaics (`~6 GB`, **175 megapixels**) in parallel, trains `MultiBandCutoutAutoencoder` at scale, scans the entire field down to `~28.5 mag AB` for `CLEAN_ASTRO` $z_{\text{phot}} \ge 6$ Lyman-break dropouts, cross-matches live against SIMBAD + NASA NED to surface **uncataloged early-universe galaxy candidates**, and exports `/content/roman_science_lab_a100_results.zip`.

![SMACS 0723 Real 6-Band JWST NIRCam Early-Universe Dropouts](figures/smacs0723_early_universe_6band_dropouts.png)

![SMACS 0723 6-Band Photo-z Spectroscopic Validation & Degeneracy Collapse](figures/smacs0723_photoz_validation.png)

### 4.19. Phase 6: True First Light on the Nancy Grace Roman Space Telescope (`Abell 3128`, 5 Bands, 125 MP)
Following the August 30, 2026 launch and December 2026 public First-Light release of the **Nancy Grace Roman Space Telescope**, Phase 6 connects `roman-science-lab` directly to real calibrated **Roman Wide Field Instrument (WFI)** observations in STScI's public AWS S3 bucket (`s3://stpubdata/roman/public/`, 53 live public programs!) via [src/roman_lab/roman_asdf.py](../src/roman_lab/roman_asdf.py) and [scripts/roman_abell3128_first_light.py](../scripts/roman_abell3128_first_light.py):
1. **Why Roman Uses ASDF + GWCS + Parquet Instead of FITS:** Unlike Hubble and JWST, Roman WFI distributes calibrated Level-3 skycell mosaics as **ASDF** (`*_coadd.asdf`, `MosaicModel`) with generalized **GWCS** distortion models and official Level-4 source catalogs in **Apache Parquet** (`*_cat.parquet`). Because Roman Level-3 skycells are drizzled onto a common `0.055"/px` (`5000 × 5000 px`, `25 MP` per filter) tangent-plane projection, `gwcs_to_fits_header` bridges native `gwcs.WCS` into a FITS-SIP header with `1.3 × 10⁻⁹ arcsec` astrometric fidelity and exact `PIXAR_SR = 7.1055 × 10⁻¹⁴ sr`—making every downstream `roman_lab` module (Lupton RGB, PyTorch CAE, vectorized spike vetting, forced AB photometry, and Bayesian `photo-z`) work natively on Roman data without modification.
2. **Independent Calibration Verification Against NASA/STScI `romancal 1.2.0`:** Running on **Abell 3128** (`PID 1061`, skycell `054m53x61y62`, **5 co-aligned bands `F062–F213` = 125.0 MP total**, `53.0 s` end-to-end on Apple Silicon `mps`), our first-principles `MJy/sr → µJy → m_AB` forced aperture photometry (`r = 0.35"`) matches STScI's official Level-4 Parquet `aper04_flux` (`r = 0.40"`, `nJy → µJy`) across **480 matched objects (`15–24 mag AB`)** to **`Median Δm = +0.175 mag`, `σ_MAD = 0.098 mag`**! Moreover, because STScI's commissioning L4 pipeline ran with `deblend=False, npixels=25`, our pipeline recovered **119 additional interior sources** in crowded cluster halos.
3. **Real Scientific Discoveries & Honest Degeneracy Analysis:** Vectorized chromatic Airy-ridge vetting automatically rejected all **22 real 6-vane Roman diffraction spikes** in `11.8 s`, leaving `578` clean astrophysical sources. Our unsupervised 32-D multi-band CAE surfaced a **double parallel lensing/tidal arc (`#2`)**, an uncataloged compact cluster-halo system peaking at the `1.6 µm` bump (`#1`, `z_phot = 0.05`, matching Abell 3128's $z = 0.06$), an uncataloged edge-on Extremely Red Object (`#9`, `F062 - F213 = +3.57 mag`), and **2 complete `F062` optical-dropout galaxies** (`F062 > 28.5 mag AB → F213 = 22.73` and `23.57 mag AB`, `SSTSL2` Spitzer-IRAC counterparts). Because Roman WFI's reddest filter ends at `2.13 µm`, optically-dark heavily dusty galaxies ($A_V > 5$) and $z \sim 7$ Lyman-break dropouts remain photometrically degenerate without longer-wavelength (`> 2.5 µm`) or Roman WFI grism spectroscopy—an essential observational lesson demonstrated directly on real Roman First-Light data. Full table: [docs/reports/roman_abell3128_first_light.md](reports/roman_abell3128_first_light.md).

![Nancy Grace Roman WFI First Light — Abell 3128 25-MP Lupton RGB & Top 16 Anomalies](figures/roman_abell3128_first_light_rgb.png)

![Nancy Grace Roman WFI Abell 3128 5-Band Cutout Dossier, SEDs & P(z)](figures/roman_abell3128_top12_gallery_sed.png)

![Nancy Grace Roman WFI Calibration Audit vs STScI L4 Parquet, CAE Manifold & Color-Color Triage](figures/roman_abell3128_calibration_diagnostics.png)

### 4.20. Phase 7: Forensic Discovery Verification (`verification.py` — L3 Variance, L2 `DQ == 0` Dithers, Deep Surveys & ~10-Year Baseline)
In observational astrophysics, an unsupervised anomaly score or a "not in SIMBAD/NED" label is **never** proof of a real discovery—subtle instrumental defects (like a single-exposure cosmic ray or hot pixel that slips past `romancal`'s `OutlierDetectionStep`) can masquerade as extreme high-redshift dropouts. Phase 7 adds a 4-pillar publication-grade forensic verification engine ([src/roman_lab/verification.py](../src/roman_lab/verification.py) and [scripts/roman_abell3128_verification.py](../scripts/roman_abell3128_verification.py)) built to falsify artifacts first and confirm real astrophysics with auditable evidence:
1. **Level-3 `var_poisson` Excess & `context` Bitmask Forensics:** For any genuine photon source ($F = B + S$), Poisson variance scales roughly linearly with total signal ($\text{var\_poisson\_ratio} / \text{flux\_contrast} \approx 1.0$). For a single-exposure outlier averaged across $N = 14$ coadded frames, the coadd science flux rises modestly while `var_poisson` spikes dramatically inside a compact `2×2` drizzled native pixel block. Simultaneously, `decode_context_members` unpacks Roman's 32-bit multi-plane `dm.context` bitmask against `meta.resample.members` in `< 1 ms` with zero network I/O to reveal every constituent L2 exposure.
2. **Level-2 Multi-Dither & `DQ == 0` Provenance Audit:** Downloading lightweight `~50 KB` `*_wcs.asdf` sidecars first yields each exposure's exact `wcs_l2`, detector (`WFI01`–`WFI18`), and timestamp before selectively fetching a detector-diverse subset of `*_cal.asdf` exposures. Checking `roman_datamodels.dqflags.pixel` catches our real Abell 3128 negative control (`Colab L4 #1`) red-handed: **`119.0×` L3 `var_poisson` (`v/f = 72.4×`), `DQ = HOT` on `WFI01 #0001`**, and pure sky noise (`SNR = -0.3` to `+1.2`, `DQ = 0`) on three independent silicon detectors (`WFI02`, `WFI04`, `WFI05`) $\rightarrow$ **`ARTIFACT_COSMIC_RAY`**.
3. **Resilient Deep Multi-Survey Cross-Matching & ~10-Year Historical Optical Baseline:** Querying **DES DR2**, **Gaia DR3**, **CatWISE2020**, and **VHS DR5** via VizieR CfA ASU-TSV (with mirror fallback + ESA Gaia Archive TAP fallback) alongside **Legacy Surveys DR10 (`~2014–2019` DECam `g, r, i, z`)** cutouts compares Roman's `Oct 2026` view against ~10-year-old optical imaging. On Abell 3128, this breaks the dusty vs. $z \sim 7$ degeneracy on `F062 Dropout #1` (**CatWISE2020 `0.77"`, `W1 - W2 = +0.92 mag`**), confirms `Arc #2` shattered into a crisp double parallel arc relative to blurry ~2015 DECam imaging, and confirms all **7/7 genuine astrophysical candidates (`VERIFIED_ASTRO`)** across independent `DQ == 0` Roman dithers. Full dossier: [docs/reports/roman_abell3128_verification.md](reports/roman_abell3128_verification.md).

![Roman WFI L3 Variance Forensics & Multi-Dither Level-2 (DQ == 0) Provenance Proof](figures/roman_abell3128_forensic_l2_proof.png)

![~10-Year Multi-Epoch Forensic Comparison: DECam DR10 (~2015) vs NASA Roman WFI (Oct 2026)](figures/roman_abell3128_forensic_10yr_baseline.png)

### 4.21. Phase 8: Systematic Multi-Skycell Transient, Supernova & High-Proper-Motion Discovery Hunting (`transient_hunter.py`)
Inspecting one Roman skycell (`~0.0059 deg²`) validates image physics, but real optical supernovae (`r < 22.5 AB`) occur at roughly `~0.1–0.3 deg⁻²` instantaneously — meaning genuine archival discovery hunting requires scaling across dozens to thousands of skycells. Phase 8 introduces [src/roman_lab/transient_hunter.py](../src/roman_lab/transient_hunter.py) and [scripts/roman_transient_hunt.py](../scripts/roman_transient_hunt.py) to mine STScI's lightweight official Level-4 Parquet source catalogs (`2,793` paired `F062 + F158` extragalactic skycells across **COSMOS**, **Fornax A**, **Abell 3128**, and **DES-6Band**) at `~1,000×` higher throughput than per-source archive queries:
1. **Quality Filtering & Dual-Band (`F062 ↔ F158`) Self-Vetoing:** `filter_compact_l4_sources` isolates bright, interior, compact point sources (`16.5 <= F062 <= 22.8 AB`, `SNR >= 12`, `0.35 <= FWHM <= 6.5`, `warning_flags == 0`, `image_flags == 0`, finite `aper04_flux`, `is_extended == False`), and `match_dual_band_l4_sources` requires `<= 0.35"` spatial coincidence between optical `F062` and near-IR `F158` via local Astropy KD-tree to veto single-band cosmic rays before issuing any network call.
2. **Bulk Per-Skycell Reference Matching & Blink-Dipole Proper-Motion Classification:** Instead of querying VizieR once per star, `fetch_bulk_skycell_reference` retrieves the entire `3.4'` skycell footprint of **DES DR2** (`Dec < -30°`) or **Pan-STARRS DR1** (`Dec >= -30°`) plus **Gaia DR3** in one `~2 s` bulk VizieR CfA query. `classify_skycell_orphans` then eliminates known historical objects (`<= 2.0"`) in milliseconds and inspects the surrounding `2"–15"` annulus to classify surviving Roman-only orphans into `SUPERNOVA_CANDIDATE` (offset from a historical galaxy), `HIGH_PM_MOVER_CANDIDATE` (paired with a vanished `~2015` star in a `2"–12"` blink dipole!), or `ORPHAN_OPTICAL_TRANSIENT`.
3. **Solar System Screening (`IMCCE SkyBoT`) & Two-Tier Phase 7 Forensics:** Surviving orphans enter Tier-1 (`fetch_legacy_survey_cutout` `~2015` DECam DR10 optical blink + deep multi-survey VizieR + `query_skybot_cone` asteroid screening at the observation epoch). Any survivor still absent in `~2015` DECam DR10 (`SNR < 4`) escalates to Tier-2 (`escalate_candidates_to_forensics` downloading the exact matched L3 visit `*_coadd.asdf` + 4 dither-diverse L2 `*_cal.asdf` frames for `DQ == 0` proof and `measure_l2_astrometric_drift`).
4. **Live 100-Skycell Hunt Results (`576,820` Roman Sources, `~0.59 deg²`) & Real Detector Forensics:**
   - **Zero-False-Positive Funnel:** Across **100** paired skycells (`25` each in Abell 3128, Fornax A, COSMOS, DES-6Band), the pipeline compressed **`576,820`** raw Roman `F062` sources $\rightarrow$ **`2,227`** clean dual-band compact sources $\rightarrow$ **`117`** bulk orphans (cross-matched against `108,146` historical stars/galaxies) $\rightarrow$ **`117/117`** verified as real historical sources (`0` false positives!).
   - **Blind Recovery of a Real High-Proper-Motion Star (`COSMOS L9`):** Our blink-dipole engine blindly flagged `P1049_149p03x29y45_L9` (`F062 = 18.33`, `F158 = 15.13`, extreme red color `F062 - F158 = +3.19`) paired with vanished **`Gaia DR3 3836369311111664128`** at `2.23"` (`~0.22"/yr`). Gaia DR3 astrometry (`pmRA = -178.06 mas/yr`, `pmDE = -103.90 mas/yr`, `μ = 206.16 mas/yr`) predicts a `10.86`-year displacement of `2.24"` — matching Roman's measured `Nov 2026` position to **`< 0.02"`** and visibly walking across Row 3 of the archived blink board!
   - **Real `romancal 1.2.0` WFI18 Detector Leakage Discovery:** Pre-calibration Tier-2 forensics exposed why naive dual-band `F062 + F158` matching alone cannot veto permanent WFI hot pixels: because both filters share the same HgCdTe detectors, permanent `HOT` pixel **`WFI18 (2317, 1052)` (`DQ = 2048 [HOT, WARM]`)** appeared a month apart in both COSMOS (`2026-11-12`) and DES-6Band (`2026-10-11`) with `warning_flags = 0`, `FWHM = 0.21`, and an artificial blue color `F062 - F158 ≈ -0.95`, alongside dead/saturated snowball ring **`WFI18 (1515, 3459)` (`var_poisson = 67,275×`)**. Adding `min_fwhm_px = 0.35`, matched-visit L3 resolution, and strict `0/1` L2 `DQ` falsification eliminated 100% of these detector leaks.
   - **Discovery Roadmap (Phases 9 & 10):** Scaling Phase 8 across all `2,793` paired skycells (`~16.4 deg²`) directly enters the multi-supernova discovery regime, while future **Phase 9** targets **Strong Gravitational Lenses / Einstein Rings** (`0.055"/px` Roman cutouts around massive DES/COSMOS ellipticals) and **Phase 10** targets a wide-area **Optically-Dark / Little Red Dot Census (`F062 > 28 → F213 < 23.0`)**. Full dossier: [docs/reports/roman_transient_hunt.md](reports/roman_transient_hunt.md).

![Roman WFI Multi-Program Discovery Funnel & Dual-Band CMD](figures/roman_transient_hunt_funnel.png)

![Phase 8 Multi-Epoch Blink Board: DECam DR10 (~2015) vs NASA Roman WFI (2026 F062 & F158)](figures/roman_transient_hunt_blink_board.png)

