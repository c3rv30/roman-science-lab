# morphological-anomaly-detection Specification

## Purpose
Provide self-supervised PyTorch Convolutional Autoencoder preprocessing, reproducible GPU/CPU training, latent embedding extraction, and composite morphological anomaly ranking on `(N, size, size)` astronomical cutout batches.

## Requirements

### Requirement: Morphology-preserving cutout preprocessing
The system SHALL provide `preprocess_cutouts(cutouts: np.ndarray) -> np.ndarray` in `roman_lab.anomaly_detector` that validates a 3D `(N, H, W)` batch, sanitizes `NaN`/`Inf` values, subtracts each cutout's minimum, applies `asinh` compression, and scales each cutout independently into `[0.0, 1.0]` as `np.float32`.

#### Scenario: Standard astronomical cutout batch preprocessing
- **WHEN** `preprocess_cutouts` receives a `(N, H, W)` array containing stars and galaxies of varying peak fluxes
- **THEN** it returns a finite `np.float32` array of shape `(N, H, W)` with every cutout independently bounded in `[0.0, 1.0]`

#### Scenario: Constant, zero, or NaN-containing cutouts
- **WHEN** any cutout in the batch is constant, all-zero, or contains `NaN`/`Inf` pixels
- **THEN** non-finite pixels are sanitized to `0.0` and constant cutouts produce all zeros without division-by-zero errors

#### Scenario: Invalid cutout dimensions or empty batch
- **WHEN** `cutouts.ndim != 3` or `cutouts.size == 0`
- **THEN** `preprocess_cutouts` raises a `ValueError`

### Requirement: Shape-adaptive PyTorch Convolutional Autoencoder
The system SHALL provide `CutoutAutoencoder(nn.Module)` in `roman_lab.anomaly_detector` with configurable `input_size: int` and `latent_dim: int = 16`, exposing `encode(x) -> Tensor`, `decode(z) -> Tensor`, and `forward(x) -> tuple[Tensor, Tensor]` returning `(reconstruction, latent)` matching `(B, 1, input_size, input_size)` and `(B, latent_dim)`.

#### Scenario: Forward pass preserves spatial dimensions across standard cutout sizes
- **WHEN** `CutoutAutoencoder(input_size=S, latent_dim=16)` runs on a `(B, 1, S, S)` tensor for `S` in `{32, 64, 128}`
- **THEN** `reconstruction` has shape `(B, 1, S, S)` bounded in `[0.0, 1.0]` and `latent` has shape `(B, 16)`

#### Scenario: Invalid architecture parameters
- **WHEN** `input_size < 16`, `input_size % 8 != 0`, or `latent_dim <= 0`
- **THEN** `CutoutAutoencoder` raises a `ValueError`

### Requirement: Reproducible device-agnostic autoencoder training
The system SHALL provide `train_cutout_autoencoder(cutouts: np.ndarray, latent_dim: int = 16, epochs: int = 15, batch_size: int = 32, learning_rate: float = 1e-3, seed: int = 42, device: torch.device | None = None) -> tuple[CutoutAutoencoder, list[float]]` in `roman_lab.anomaly_detector`. It MUST seed randomness deterministically, train on the resolved device (`cuda` > `mps` > `cpu`), clip gradients, and return the eval-mode model and per-epoch MSE loss history.

#### Scenario: Training reduces reconstruction loss reproducibly
- **WHEN** `train_cutout_autoencoder` is called twice with the same synthetic cutout batch and `seed=42` on CPU
- **THEN** both runs return identical loss histories of length `epochs`, final loss is lower than initial loss, and the returned model is in `eval()` mode

#### Scenario: Invalid training hyperparameters or non-square cutouts
- **WHEN** `epochs <= 0`, `batch_size <= 0`, `learning_rate <= 0`, or cutouts are not square `(N, S, S)` with `S >= 16` and `S % 8 == 0`
- **THEN** `train_cutout_autoencoder` raises a `ValueError`

### Requirement: Composite morphological anomaly scoring and ranking
The system SHALL provide `score_cutout_anomalies(model: CutoutAutoencoder, cutouts: np.ndarray, device: torch.device | None = None) -> dict[str, np.ndarray]` in `roman_lab.anomaly_detector` running under `torch.no_grad()` in `eval()` mode. It MUST return `reconstruction_error`, `latent_distance`, `anomaly_score`, `embeddings`, and descending `ranked_indices`.

#### Scenario: Morphologically unusual outliers rank above normal point sources
- **WHEN** a `CutoutAutoencoder` trained on normal synthetic 2D Gaussian stars scores a batch mixing normal stars with extended ring/bar outliers
- **THEN** the outliers receive strictly higher `anomaly_score` values than normal stars and appear at the top of `ranked_indices`

#### Scenario: Single-item or uniform-score batch avoids NaN standardization
- **WHEN** `score_cutout_anomalies` scores a batch of size `1` or cutouts with identical reconstruction errors
- **THEN** all returned arrays (`reconstruction_error`, `latent_distance`, `anomaly_score`, `embeddings`, `ranked_indices`) are finite with matching length `N` and no `NaN` values
