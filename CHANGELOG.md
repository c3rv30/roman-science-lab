# Changelog

All notable changes to `roman-science-lab` are documented in this file.

## [0.2.0] - 2026-12-08

### Added
- **Self-Supervised PyTorch Anomaly Detection (`roman_lab.anomaly_detector`)**:
  - `preprocess_cutouts` for per-cutout `asinh` normalization bounded in `[0.0, 1.0]` with `NaN`/`Inf` and zero/constant safety.
  - `CutoutAutoencoder` (`nn.Module`), a shape-adaptive 3-stage Convolutional Autoencoder with Kaiming initialization supporting square cutout sizes `S >= 16` divisible by 8.
  - `train_cutout_autoencoder` for deterministic, device-agnostic (`cuda` > `mps` > `cpu`) training with Adam and gradient clipping.
  - `score_cutout_anomalies` computing composite morphological anomaly scores combining standardized MSE reconstruction error and Euclidean distance from the median latent embedding.
  - Public API expanded to 13 exported symbols via `roman_lab.__all__`.
- **Real NASA JWST Science Demos & Curated Evidence Gallery (`docs/figures/`)**:
  - `scripts/anomaly_hunt_demo.py`: Unsupervised PyTorch CAE hunt on NGC 3132 (`MIRI F770W`), surfacing the edge-on background spiral galaxy (`x=626, y=768`) as Rank #2 out of 400 interior cutouts.
  - `scripts/smacs0723_deep_field_hunt.py`: Deep-field anomaly hunt on Webb's First Deep Field (`SMACS 0723`, 11.6 MP `NIRCam F356W`, 6,068 sources) with `astropy.wcs.WCS` ICRS `(RA, Dec)` coordinates—surfacing real gravitational lensing arcs (`#3`, `#5`) and an interacting galaxy merger with a curved tidal tail (`#15`).
  - `scripts/stephans_quintet_multiband_hunt.py`: Advanced 3-channel multi-band CAE (`GroupNorm`, `latent_dim=24`), `ERR`-calibrated `photutils` aperture photometry (`S/N >= 15`), 72 px spatial NMS, and 24D Latent Manifold (2D PCA) vs. MIRI Color-Color physics diagram on Stephan's Quintet (`F1500W`, `F1000W`, `F770W`)—surfacing shock-excited molecular hydrogen ($H_2$ 9.66 µm) knots (`#3`, `#4`, `#12`), NGC 7319's 24M-$M_\odot$ AGN environment, and a `S/N = 675` tidal starburst (`#7`).
  - Archived all 10 curated real-data NASA JWST scientific figures under `docs/figures/` and embedded them in `README.md` and `docs/LEARNING_GUIDE.md`.
- **Testing & OpenSpec Governance**:
  - Added 22 offline deterministic PyTorch tests in `tests/test_anomaly_detector.py` (69 total unit tests passing).
  - Synced `morphological-anomaly-detection` spec into `openspec/specs/` (5 validated specs) and archived `pytorch-anomaly-detector`.

## [0.1.0] - 2026-12-08

### Added
- **MAST Data Access (`roman_lab.mast_client`)**:
  - `search_roman_observations` for querying calibrated (`calib_level=[2, 3]`) Roman image observations from NASA's MAST archive.
  - `download_science_fits` for strictly filtered calibrated `SCIENCE` `.fits` downloads with file caps.
  - `enable_s3_streaming` for AWS S3 cloud dataset streaming in Google Colab / AWS environments.
- **GPU FITS Imaging (`roman_lab.image_pipeline`)**:
  - `get_device` with strict accelerator priority (`cuda` > `mps` > `cpu`).
  - `load_fits_band` with `memmap=True`, dynamic 2D HDU fallback, `float32` conversion, and `NaN`/`Inf` sanitization.
  - `normalize_band_gpu` with deterministic stratified quantile sampling (`<= 2_000_000` pixels), MPS/CUDA-safe `asinh` stretch bounded in `[0.0, 1.0]`, and optional device injection.
  - `compose_false_color_rgb` for calibrated 3-filter Lupton infrared RGB synthesis (`uint8`).
- **Photometric Source Extraction (`roman_lab.source_detector`)**:
  - `detect_astronomical_sources` using adaptive `Background2D` (`MedianBackground`) + `DAOStarFinder`, returning a flux-descending Astropy `Table` normalized across Photutils 1.x/2.x and 3.x.
  - `extract_cutouts` producing boundary-safe zero-padded `(N, size, size)` `float32` batches via `Cutout2D(..., mode="partial")`.
- **Google Colab Pro A100 Orchestrator**:
  - 5-stage nbformat v4.5 notebook at `notebooks/colab_a100_runner.ipynb` with automated structural and syntax tests.
- **First-Light Real NASA Demo & Learning Documentation**:
  - `scripts/first_light_demo.py` processing three real calibrated NASA Level 3 MIRI mosaics of NGC 3132 (Southern Ring Nebula) from STScI's public AWS S3 bucket (`stpubdata`).
  - Permanent beginner-friendly guide at `docs/LEARNING_GUIDE.md` and `README.md`.
- **Testing & OpenSpec Governance**:
  - 47 offline deterministic pytest unit tests (`tests/`), strict Ruff linting/formatting, and 4 synced OpenSpec specifications under `openspec/specs/`.
