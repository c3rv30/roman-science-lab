# `roman-science-lab`

Modular Python astrophysics and computer vision pipeline for querying, downloading, GPU-normalizing, detecting morphological anomalies, and running Bayesian `photo-z` analysis on real **Nancy Grace Roman Space Telescope (WFI `.asdf` / `gwcs` / L4 Parquet)** and **JWST (`.fits`)** observations hosted on NASA's **MAST** (*Mikulski Archive for Space Telescopes*) and STScI's public AWS S3 bucket (`stpubdata`).

Built for seamless dual-target execution:
- **Local development on macOS** (Apple Silicon MPS or CPU) with `uv` (`Python >= 3.11`).
- **Large-scale GPU processing on Google Colab Pro (NVIDIA A100 CUDA)** via:
  - [`notebooks/colab_a100_roman_first_light.ipynb`](notebooks/colab_a100_roman_first_light.ipynb) — **Nancy Grace Roman Space Telescope (WFI) First Light Explorer (`Abell 3128` / `Fornax A` / `Carina`, 125 MP ASDF)** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/c3rv30/roman-science-lab/blob/main/notebooks/colab_a100_roman_first_light.ipynb)
  - [`notebooks/colab_a100_highz_hunter.ipynb`](notebooks/colab_a100_highz_hunter.ipynb) — **6-Band JWST High-Redshift ($z = 6\text{--}14$) Galaxy Hunter & Bayesian `photo-z` Lab** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/c3rv30/roman-science-lab/blob/main/notebooks/colab_a100_highz_hunter.ipynb)
  - [`notebooks/colab_a100_runner.ipynb`](notebooks/colab_a100_runner.ipynb) — **8-Stage Roman/JWST End-to-End Pipeline Runner** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/c3rv30/roman-science-lab/blob/main/notebooks/colab_a100_runner.ipynb)

---

## Repository Structure

```text
roman-science-lab/
├── pyproject.toml
├── README.md
├── PROJECT_SPEC.md
├── docs/
│   ├── LEARNING_GUIDE.md                 # Beginner-friendly astrophysics & engineering guide
│   ├── figures/                          # Curated real-data NASA Roman & JWST figures (22 PNGs)
│   └── reports/                          # Roman First Light, discovery hunt, forensics & photo-z reports
├── openspec/                             # Spec-driven workflow artifacts (13 validated specs)
├── src/
│   └── roman_lab/
│       ├── __init__.py                   # Public API exports (112 symbols)
│       ├── mast_client.py                # MAST query, calibrated FITS download & AWS S3 streaming
│       ├── roman_asdf.py                 # Native Roman WFI ASDF, GWCS->FITS-SIP, S3 & L4 Parquet
│       ├── image_pipeline.py             # memmap FITS loader, GPU asinh stretch & Lupton RGB
│       ├── source_detector.py            # Background2D, DAOStarFinder & boundary-safe Cutout2D
│       ├── anomaly_detector.py           # Single-band PyTorch CAE & morphological anomaly ranking
│       ├── multiband_detector.py         # Multi-band photometry, GroupNorm CAE, NMS & PCA manifold
│       ├── catalog_matcher.py            # WCS RA/Dec & live SIMBAD TAP + NASA NED cross-matching
│       ├── artifact_vetting.py           # Vectorized Airy-ridge diffraction-spike & coverage vetting
│       ├── sed_photometry.py             # WCS SkyCircularAperture + PIXAR_SR forced AB photometry
│       ├── photo_z.py                    # Bayesian SED template grid & photometric redshift engine
│       ├── remote_fits.py                # Zero-disk HTTP 206 Range S3 FITS sub-mosaic streamer
│       ├── verification.py               # L3 variance, L2 DQ==0 dithers, deep surveys & 10-yr cutouts
│       └── transient_hunter.py           # Bulk multi-skycell L4 transient, SN & high-PM mover hunter
├── scripts/
│   ├── roman_transient_hunt.py           # Phase 8: 100-skycell Roman L4 transient & mover hunt
│   ├── roman_abell3128_verification.py   # Phase 7: L3/L2 forensic verification & 10-yr DR10 audit
│   ├── roman_abell3128_first_light.py    # Real 5-band Roman WFI First Light on Abell 3128 (125 MP)
│   ├── first_light_demo.py               # Real NASA JWST MIRI NGC 3132 RGB & cutout gallery demo
│   ├── anomaly_hunt_demo.py              # Real-data PyTorch CAE anomaly hunt on NGC 3132 cutouts
│   ├── smacs0723_deep_field_hunt.py      # Deep-field CAE hunt on SMACS 0723 with WCS RA/Dec output
│   ├── stephans_quintet_multiband_hunt.py # 3-channel MIRI CAE, ERR S/N photometry & latent manifold
│   ├── deep_field_discovery_hunt.py      # Live SIMBAD + NASA NED discovery hunt on SMACS 0723
│   ├── smacs0723_candidate_triage.py     # Chromatic spike vetting & 3-band NIRCam AB SED triage
│   └── smacs0723_photoz_benchmark.py     # Live 6-band (0.90-4.42 um) photo-z benchmark up to z=8.50
├── tests/                                # Fast offline pytest suite (150 tests, mocked network APIs)
└── notebooks/
    ├── colab_a100_roman_first_light.ipynb # 125-MP 5-band Roman WFI First Light Explorer (A100)
    ├── colab_a100_highz_hunter.ipynb     # 175-MP 6-band Colab Pro A100 High-z (z=6-14) Galaxy Hunter
    └── colab_a100_runner.ipynb           # 8-stage Google Colab Pro A100 orchestrator notebook
```

New to computational astrophysics? Start with the [Learning Guide](docs/LEARNING_GUIDE.md) for a jargon-free walkthrough of FITS files, `asinh` stretching, Lupton RGB composition, `Background2D`, `DAOStarFinder`, PyTorch Convolutional Autoencoders, diffraction-spike vetting, forced AB photometry, and Bayesian `photo-z` Lyman-break dropouts.

---

## Local Setup (macOS / Linux)

Install dependencies with [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync
```

Verify package imports and active hardware accelerator (`cuda` > `mps` > `cpu`):

```bash
uv run python -c "import roman_lab; print(roman_lab.get_device(), len(roman_lab.__all__))"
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
    score_cutout_anomalies,
    search_roman_observations,
    train_cutout_autoencoder,
)

# 1. Query calibrated Roman image observations from MAST
observations = search_roman_observations(max_rows=10)

# 2. Download up to 3 calibrated science FITS files
fits_paths = download_science_fits(observations, output_dir=Path("data"), max_files=3)

# 3. Load and normalize on GPU (CUDA / MPS) or CPU
band, header = load_fits_band(fits_paths[0])
stretched = normalize_band_gpu(band)

# 4. Detect astronomical sources and extract PyTorch-ready (N, 64, 64) cutouts
catalog = detect_astronomical_sources(band, fwhm=3.0, threshold_sigma=5.0)
coords = list(zip(catalog["xcentroid"][:200], catalog["ycentroid"][:200], strict=True))
cutout_batch = extract_cutouts(band, coords=coords, size=64)

# 5. Train a self-supervised PyTorch CAE on GPU and rank morphological anomalies
model, losses = train_cutout_autoencoder(cutout_batch, latent_dim=16, epochs=20)
scores = score_cutout_anomalies(model, cutout_batch)
most_anomalous_idx = scores["ranked_indices"][:10]
```

---

## Running on Google Colab Pro (NVIDIA A100)

1. **[`notebooks/colab_a100_roman_first_light.ipynb`](notebooks/colab_a100_roman_first_light.ipynb) — Nancy Grace Roman Space Telescope (WFI) First Light Explorer:**
   - One-line target presets for real public Roman Level-3 ASDF skycells on STScI AWS S3 (`ABELL_3128` 5-band `125 MP`, `FORNAX_A` 4-band, `CARINA` 4-band), native `roman_datamodels` + `gwcs -> FITS-SIP` ingestion, official STScI L4 Parquet calibration audit, GPU Lupton RGB & 32-D CAE anomaly detection, vectorized diffraction-spike vetting, 5-band Bayesian `photo-z`, live NED/SIMBAD cross-matching, and `/content/roman_wfi_first_light_results.zip` export.
2. **[`notebooks/colab_a100_highz_hunter.ipynb`](notebooks/colab_a100_highz_hunter.ipynb) — Full 175-MP 6-Band High-$z$ ($z = 6\text{--}14$) Galaxy Hunter:**
   - Enables Ampere/Hopper **TensorFloat-32 (`TF32`)** CUDA acceleration and parallel STScI AWS S3 ingestion of all 6 calibrated SMACS 0723 NIRCam mosaics (`F090W`, `F150W`, `F200W`, `F277W`, `F356W`, `F444W` — `~6 GB`, `175 MP`, with automatic zero-disk HTTP `206 Range` fallback).
   - Trains a 32-D `MultiBandCutoutAutoencoder`, vets 6-vane diffraction spikes, measures forced WCS `SkyCircularAperture` AB photometry down to `~28.5 mag AB`, fits Bayesian $P(z)$ posteriors across $z = 0.05\text{--}14.0$, cross-matches live against **SIMBAD + NASA NED** to isolate **uncataloged $z \ge 6$ dropout candidates**, and exports `/content/roman_science_lab_a100_results.zip`.
3. **[`notebooks/colab_a100_runner.ipynb`](notebooks/colab_a100_runner.ipynb) — 8-Stage Roman WFI / JWST Pipeline Runner:**
   - Covers environment setup, MAST discovery, FITS download & GPU `asinh` stretch, Lupton RGB composition, photometric detection, GPU `CutoutAutoencoder` anomaly ranking, diffraction-spike vetting + forced AB `photo-z`, and live SIMBAD/NED cross-matching.

---

## Local Real-Data Demos (NASA FITS on MPS / CUDA / CPU)

Run end-to-end experiments on real calibrated NASA Level 3 infrared mosaics streamed from STScI's public AWS S3 bucket (`stpubdata`):

```bash
# Single-band GPU stretch, 3-filter Lupton RGB composite, and 4x4 cutout gallery (NGC 3132)
uv run python scripts/first_light_demo.py

# Self-supervised PyTorch CAE morphological anomaly hunt on 400 interior cutouts (NGC 3132)
uv run python scripts/anomaly_hunt_demo.py

# Deep-field CAE anomaly hunt on Webb's First Deep Field (SMACS 0723, 11.6 MP, WCS RA/Dec)
uv run python scripts/smacs0723_deep_field_hunt.py

# Advanced 3-channel multi-band CAE, ERR-calibrated S/N photometry & latent manifold (Stephan's Quintet)
uv run python scripts/stephans_quintet_multiband_hunt.py

# Live SIMBAD (Harvard TAP) + NASA NED catalog cross-matching on SMACS 0723 Deep Field
uv run python scripts/deep_field_discovery_hunt.py

# Phase 4: Automated JWST diffraction-spike vetting & 3-band NIRCam AB photometry (SMACS 0723)
uv run python scripts/smacs0723_candidate_triage.py

# Phase 6: REAL Nancy Grace Roman WFI First Light on Abell 3128 (5-band ASDF, 125 MP + L4 Parquet)
uv run python scripts/roman_abell3128_first_light.py

# Phase 7: Forensic discovery verification (L3 var_poisson, L2 DQ==0 dithers, DES/Gaia/CatWISE & 10-yr DR10)
uv run python scripts/roman_abell3128_verification.py

# Phase 8: 100-skycell multi-program Roman L4 transient, supernova & high-proper-motion mover hunt
uv run python scripts/roman_transient_hunt.py

# Phase 5: Zero-disk HTTP 206 Range 6-band (0.90-4.42 um) photo-z benchmark up to z_spec = 8.496
uv run python scripts/smacs0723_photoz_benchmark.py
```

Outputs are written under `outputs/` (curated scientific evidence figures are archived under `docs/figures/`, and live discovery, triage & spectroscopic benchmark reports under `docs/reports/`).

---

## Real NASA Roman WFI & JWST Results Showcase (Apple Silicon MPS & Cloud S3)

All figures below were generated end-to-end from calibrated NASA **Nancy Grace Roman Space Telescope** Level 3 ASDF skycells and **JWST** Level 3 FITS mosaics streamed from STScI's public AWS S3 bucket (`stpubdata`) with zero training labels. Full walkthroughs and coordinates are documented in [docs/LEARNING_GUIDE.md](docs/LEARNING_GUIDE.md).

### 1. Systematic 100-Skycell Roman L4 Transient, Supernova & High-Proper-Motion Mover Hunt (`576,820` Sources)
*Scalable bulk L4 Parquet differential discovery hunter (`roman_lab.transient_hunter`) mining **100 paired `F062 + F158` Roman skycells (`~0.59 deg²`)** across **Abell 3128 (`PID 1061`)**, **Fornax A (`PID 1060`)**, **COSMOS (`PID 1049`)**, and **DES-6Band (`PID 1062`)** against **108,146** bulk **DES DR2 / Pan-STARRS DR1 + Gaia DR3** stars/galaxies, **~2015 DECam DR10** optical blink cutouts, **IMCCE SkyBoT**, and Phase 7 L3/L2 `DQ == 0` forensics.* Compresses **`576,820`** raw Roman `F062` detections down to **`2,227`** clean dual-band compact sources and **`117`** bulk orphans — all **`117/117`** verified as historical sources (`ZERO` false positives!). Blindly recovers a real high-proper-motion ultracool star in COSMOS (**`P1049_149p03x29y45_L9` = `Gaia DR3 3836369311111664128`**, `F062 = 18.33`, `F062 - F158 = +3.19`, visibly displaced **`2.23"`** from ~2015 DECam to Nov 2026 Roman, matching Gaia's `206.2 mas/yr` proper motion to `< 0.02"`!) while exposing and filtering two systematic `romancal 1.2.0` WFI18 detector leaks (cross-hemisphere `HOT` pixel `WFI18 (2317, 1052)` and `67,275x` `var_poisson` snowball ring `WFI18 (1515, 3459)`) ([full 100-skycell discovery hunt report](docs/reports/roman_transient_hunt.md)):

![Roman WFI Multi-Program Discovery Funnel & Dual-Band CMD](docs/figures/roman_transient_hunt_funnel.png)

![Phase 8 Multi-Epoch Blink Board: DECam DR10 (~2015) vs NASA Roman WFI (2026 F062 & F158)](docs/figures/roman_transient_hunt_blink_board.png)

### 2. Forensic Discovery Verification (`Abell 3128` Roman L3/L2 + ~10-Year DECam Baseline & Deep Archives)
*4-pillar publication-grade forensic verification (`roman_lab.verification`) auditing 8 priority Abell 3128 candidates across Roman L3 `var_poisson` & `context` bitmasks, individual Roman L2 `*_cal.asdf` exposures (`DQ == 0`) spanning 4 physical WFI detectors (`WFI01`, `WFI02`, `WFI04`, `WFI05`), live VizieR CfA deep catalogs (**DES DR2**, **Gaia DR3**, **CatWISE2020**, **VHS DR5**), and **~10-year historical Legacy Surveys DR10 (`~2015` DECam `g, r, i, z`)** cutouts.* Decisively catches negative control `Colab L4 #1` red-handed as an **`ARTIFACT_COSMIC_RAY`** (**`119.0x`** L3 `var_poisson` spike, **`DQ = HOT` on `WFI01 #0001`**, `0/4` clean L2 detections on `WFI02/WFI04/WFI05`, `DR10 SNR = -1.3`), resolves optically-dark `F062 Dropout #1` via **CatWISE2020 (`0.77"`, `W1 - W2 = +0.92 mag`)**, and confirms all **7/7 genuine astrophysical candidates (`VERIFIED_ASTRO`)** across independent `DQ == 0` Roman dithers — including `Arc #2` shattered into a crisp double parallel arc compared to ~2015 DECam and compact optically-dark `F062 Dropout #2` (`13.3–16.2σ` across `WFI01/WFI02/WFI05`, `DR10 SNR = -0.1`) ([full forensic verification report](docs/reports/roman_abell3128_verification.md)):

![Roman WFI L3 Variance Forensics & Multi-Dither Level-2 (DQ == 0) Provenance Proof](docs/figures/roman_abell3128_forensic_l2_proof.png)

![~10-Year Multi-Epoch Forensic Comparison: DECam DR10 (~2015) vs NASA Roman WFI (Oct 2026)](docs/figures/roman_abell3128_forensic_10yr_baseline.png)

### 3. Real Nancy Grace Roman Space Telescope (WFI) First Light — Abell 3128 Core (`PID 1061`, 5 Bands, 125 MP)
*Native Roman Level-3 ASDF + GWCS (`F062`, `F106`, `F146`, `F158`, `F213`, `5000 × 5000 px` at `0.055"/px` — **125.0 MP** total, **53.0 s** end-to-end on Apple Silicon `mps`).* Our independent first-principles `MJy/sr → µJy → m_AB` forced aperture photometry agrees with NASA/STScI's official Level-4 `romancal 1.2.0` Parquet catalog (`6,281` sources) across **480 matched objects** (`15–24 mag AB`) to **`Median Δm = +0.175 mag`, `σ_MAD = 0.098 mag`**. Vectorized 3-band Airy-ridge vetting automatically rejects all **22 real 6-vane Roman diffraction spikes** (`11.8 s`), while the 32-D GPU CAE surfaces a **double parallel lensing/tidal arc** (`#2`), an uncataloged BCG-halo compact system with an exact cluster-redshift `1.6 µm` bump (`#1`, `z_phot = 0.05`), an uncataloged edge-on Extremely Red Object (`#9`, `F062 - F213 = +3.57 mag`), and **2 complete `F062` optical-dropout galaxies (`F062 > 28.5 mag AB → F213 = 22.73 / 23.57 mag AB`)** ([full Roman First Light report](docs/reports/roman_abell3128_first_light.md)):

![Nancy Grace Roman WFI First Light — Abell 3128 25-MP Lupton RGB & Top 16 Anomalies](docs/figures/roman_abell3128_first_light_rgb.png)

![Nancy Grace Roman WFI Abell 3128 5-Band Cutout Dossier, SEDs & P(z)](docs/figures/roman_abell3128_top12_gallery_sed.png)

![Nancy Grace Roman WFI Calibration Audit vs STScI L4 Parquet, CAE Manifold & Color-Color Triage](docs/figures/roman_abell3128_calibration_diagnostics.png)

### 4. Real 6-Band JWST NIRCam (`0.90–4.42 µm`) Early-Universe Dropouts & Bayesian `photo-z` (`z_spec = 1.08–8.50`)
*Zero-disk HTTP `206 Range` sub-mosaic streaming from `1.68 GB × 3` Short-Wavelength mosaics (`F090W`, `F150W`, `F200W`, `0.031"/px`) + local Long-Wavelength mosaics (`F277W`, `F356W`, `F444W`, `0.063"/px`).* Combining all 6 bands breaks the low-$z$ Balmer/dust vs. high-$z$ Lyman-break degeneracy (`σ_NMAD = 0.1065`) and recovers all **4 famous JWST NIRSpec Epoch-of-Reionization galaxies** in Webb's First Deep Field within $< 8\%$ (`|Δz| / (1 + z_spec) <= 0.079`, `P(z >= 6) = 1.00`), including **`JWST ERO 04590` ($z_{\text{spec}} = 8.496$, ~13.1 Gyr lookback: `F090W > 28.83 mag AB` total dropout $\rightarrow$ `F444W = 26.36 mag AB`, $z_{\text{phot}} = 7.90$)**, **`JWST ERO 06355` ($z_{\text{spec}} = 7.664 \rightarrow z_{\text{phot}} = 8.35$)**, **`JWST ERO 10612` ($z_{\text{spec}} = 7.659 \rightarrow z_{\text{phot}} = 8.15$)**, **`JWST ERO 05144` ($z_{\text{spec}} = 6.379 \rightarrow z_{\text{phot}} = 6.20$)**, and an **exact $z_{\text{phot}} = 1.50$** on **`SMACS #5 Giant Arc` ($z_{\text{spec}} = 1.500$)** while rejecting HST-dark dusty sub-mm interloper `WDF-C-2420` ($z_{\text{spec}} = 2.741$, `P(z >= 6) = 0.00`) ([full spectroscopic benchmark report](docs/reports/smacs0723_photoz_benchmark.md)):

![SMACS 0723 Real 6-Band JWST NIRCam Early-Universe Dropouts](docs/figures/smacs0723_early_universe_6band_dropouts.png)

![SMACS 0723 6-Band Photo-z Spectroscopic Validation & Degeneracy Collapse](docs/figures/smacs0723_photoz_validation.png)

### 5. Automated Diffraction-Spike Vetting & 3-Band NIRCam Forced AB Photometry (`SMACS 0723`)
*34.9 MP across 3 calibrated JWST NIRCam LW mosaics (`F277W` 2.79 µm, `F356W` 3.56 µm, `F444W` 4.42 µm) — 22.8 s end-to-end.* Our bilateral `±3 px` Airy-ridge diffraction-spike vetter flags all **3 real JWST spike-contaminated cutouts** (`#8` at `90°`, `#10` at `26°`, `#11` at `90°`) while preserving **13/13 clean astrophysical sources** (including the curved `z = 1.50` giant lensing arc `#5` and `z = 3.23` `G_Lens` `#9`). WCS `SkyCircularAperture` (`r = 0.35"`) + FITS `PIXAR_SR` forced AB photometry reveals `#5`'s redshifted `1.6 µm` stellar bump (`F277W - F444W = +0.44 ± 0.16`, `RED_GALAXY`) and separates clean flat/reddish uncataloged galaxies (`#6`, `#7`, `#12`) from steep blue foreground/cluster galaxies (`#2`, `#4`, `#13`) ([full AB triage report](docs/reports/smacs0723_multiband_triage.md)):

![SMACS 0723 3-Band NIRCam RGB Triage Board](docs/figures/smacs0723_multiband_rgb_triage.png)

![SMACS 0723 NIRCam Color-Color Diagram & Multi-Band AB SEDs](docs/figures/smacs0723_nircam_color_sed.png)

### 6. Live SIMBAD + NASA NED Discovery Cross-Match (`SMACS 0723` Deep Field)
*11.6 MP NIRCam `F356W` mosaic (`S/N >= 15`, 72 px spatial NMS) cross-matched live against SIMBAD TAP and NASA/IPAC NED within `2.5"` — 38.4 s total.* Confirms 5 high-redshift galaxies & gravitational lenses (including `G_Lens` at **$z = 3.230$** matched to `0.06"` and our giant lensing arc at **$z = 1.500$**) and flags 11 `UNCATALOGED CANDIDATE` patches ([full clickable report](docs/reports/smacs0723_discovery_report.md)):

![SMACS 0723 Live SIMBAD + NASA NED Discovery Board](docs/figures/discovery_crossmatch_summary.png)

### 7. Stephan's Quintet — 3-Channel MIRI CAE, `ERR`-Calibrated Photometry & 24D Latent Manifold
*`F1500W` (15 µm, R) + `F1000W` (10 µm, G) + `F770W` (7.7 µm, B) — 14.15 s end-to-end on MPS.* Surfacing shock-excited molecular hydrogen ($H_2$ 9.66 µm) knots along the intergalactic shock front (`#3`, `#4`, `#12`), the surroundings of NGC 7319's 24M-$M_\odot$ Active Galactic Nucleus (`#1`, `#2`, `#5`), and a `S/N = 675` tidal starburst complex (`#7`):

| Lupton False-Color RGB Anomaly Map | 24D Neural Latent Manifold vs. MIRI Color-Color Diagram |
| :---: | :---: |
| ![Stephan's Quintet Lupton RGB Anomalies](docs/figures/stephans_quintet_lupton_anomalies_map.png) | ![Stephan's Quintet Latent & Color Space](docs/figures/stephans_quintet_latent_and_color_space.png) |

![Stephan's Quintet Multi-Band Diagnostics & SEDs](docs/figures/stephans_quintet_multiband_diagnostics.png)

### 8. Webb's First Deep Field (`SMACS 0723`) — Unsupervised Lensing Arcs & Galaxy Mergers
*11.6 MP (`2301 × 5062`) NIRCam `F356W` mosaic — 6,068 sources detected, 15 s on MPS.* Surfacing real gravitational lensing arcs (`#3`, `#5`) and an interacting galaxy merger with a curved tidal tail (`#15`) with WCS ICRS `(RA, Dec)` coordinates:

| Annotated Deep-Field Anomaly Map | Top 16 Rare Morphologies with ICRS `(RA, Dec)` |
| :---: | :---: |
| ![SMACS 0723 Deep-Field Anomaly Map](docs/figures/smacs0723_deep_field_anomalies_map.png) | ![SMACS 0723 Top 16 Anomalies](docs/figures/smacs0723_top16_anomalies_grid.png) |

### 9. NGC 3132 (Southern Ring Nebula) — First Light RGB & Background Spiral Galaxy Hunt
*Three MIRI filters (`F1800W`, `F1280W`, `F770W`) — ~6–10 s on MPS.* Unsupervisedly ranking the edge-on background spiral galaxy photobombing NGC 3132 (`x=626, y=768`) as **Rank #2** out of 400 interior cutouts:

| NGC 3132 Lupton Infrared RGB | PyTorch CAE Top Morphological Anomalies |
| :---: | :---: |
| ![NGC 3132 Lupton RGB](docs/figures/first_light_ngc3132_lupton_rgb.png) | ![NGC 3132 Top Anomalies](docs/figures/anomaly_hunt_ngc3132_top_anomalies.png) |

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
