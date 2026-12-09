# multiband-anomaly-engine Specification

## Purpose
Provide reusable multi-wavelength astronomical photometry, noise-suppressed multi-channel cutout preprocessing, a 4-stage `GroupNorm` multi-band PyTorch Convolutional Autoencoder, spatial Non-Maximum Suppression (NMS), and 2D PCA latent manifold projection.

## Requirements

### Requirement: Multi-band mosaic alignment and aperture photometry
The system SHALL provide `align_multiband_arrays(arrays: list[np.ndarray]) -> list[np.ndarray]` and `measure_multiband_photometry(bands: dict[str, np.ndarray], coords: list[tuple[float, float]], errors: dict[str, np.ndarray] | None = None, aperture_radius: float = 5.0, annulus_radii: tuple[float, float] = (8.0, 12.0)) -> dict[str, np.ndarray]` in `roman_lab.multiband_detector`.

#### Scenario: Aligning mosaics with 1-pixel drizzle drift
- **WHEN** `align_multiband_arrays` receives 2D arrays of shapes `(1978, 1206)` and `(1977, 1205)`
- **THEN** all returned arrays share the common cropped shape `(1977, 1205)`

#### Scenario: Local-sky-subtracted aperture photometry with ERR uncertainty
- **WHEN** `measure_multiband_photometry` measures fluxes at synthetic Gaussian star coordinates with `errors` maps provided
- **THEN** it returns per-band positive `float32` net flux arrays and corresponding `snr_<band>` arrays of length `len(coords)`

#### Scenario: Invalid empty bands or invalid radii
- **WHEN** `bands` is empty, `coords` is empty, or `aperture_radius <= 0` or `annulus_radii[0] >= annulus_radii[1]`
- **THEN** `measure_multiband_photometry` raises a `ValueError`

### Requirement: Noise-suppressed joint multi-band cutout preprocessing
The system SHALL provide `preprocess_multiband_cutouts(cutouts: np.ndarray, band_sigmas: np.ndarray | None = None, sigma_floor: float = 1.5) -> np.ndarray` accepting `(N, C, H, W)` arrays, sanitizing `NaN`/`Inf`, suppressing sub-`sigma_floor` background noise when `band_sigmas` are provided, and jointly `asinh`-scaling each cutout across its `C` channels into `[0.0, 1.0]` as `np.float32` while preserving inter-band color ratios.

#### Scenario: Color-preserving multi-channel normalization
- **WHEN** a cutout has strictly higher flux in channel `0` (red) than channel `2` (blue)
- **THEN** the preprocessed `[0.0, 1.0]` `float32` cutout preserves channel `0` peak > channel `2` peak

#### Scenario: Invalid 4D dimensions or empty batch
- **WHEN** `cutouts.ndim != 4` or `cutouts.size == 0`
- **THEN** `preprocess_multiband_cutouts` raises a `ValueError`

### Requirement: Multi-channel GroupNorm Convolutional Autoencoder training and scoring
The system SHALL provide `MultiBandCutoutAutoencoder(nn.Module)`, `train_multiband_autoencoder(...) -> tuple[MultiBandCutoutAutoencoder, list[float]]`, and `score_multiband_anomalies(...) -> dict[str, np.ndarray]` in `roman_lab.multiband_detector` supporting `in_channels >= 1` and square `input_size >= 32` divisible by `16`.

#### Scenario: Reproducible multi-band training and chromatic outlier detection
- **WHEN** `train_multiband_autoencoder` trains deterministically (`seed=42`) on normal 3-channel synthetic stars and `score_multiband_anomalies` evaluates a batch containing a bright chromatic/extended outlier
- **THEN** training loss decreases monotonically overall, returned model is in `eval()` mode, and the outlier ranks at the top of `ranked_indices` with finite `anomaly_score`, `recon_mse`, `latent_distance`, `chromatic_residual`, `embeddings`, and `reconstructions`

#### Scenario: Invalid multi-band architecture parameters
- **WHEN** `in_channels <= 0`, `input_size < 32`, `input_size % 16 != 0`, or `latent_dim <= 0`
- **THEN** `MultiBandCutoutAutoencoder` raises a `ValueError`

### Requirement: Spatial Non-Maximum Suppression and 2D PCA latent manifold projection
The system SHALL provide `select_spatially_distinct_indices(ranked_indices: np.ndarray, coords: list[tuple[float, float]], max_count: int, min_separation_px: float = 64.0) -> np.ndarray` and `project_latent_pca_2d(embeddings: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]`.

#### Scenario: Spatial NMS removes duplicate overlapping detections
- **WHEN** top-ranked candidates include points separated by less than `min_separation_px`
- **THEN** `select_spatially_distinct_indices` retains the highest-ranked candidate in each neighborhood and guarantees pairwise Euclidean separation `>= min_separation_px`

#### Scenario: Exact SVD 2D manifold projection
- **WHEN** `project_latent_pca_2d` receives an `(N, D)` embedding matrix with `N >= 2` and `D >= 2`
- **THEN** it returns `(coords_2d, (var_pc1, var_pc2))` where `coords_2d` has shape `(N, 2)` and both explained variance fractions are bounded in `[0.0, 1.0]`
