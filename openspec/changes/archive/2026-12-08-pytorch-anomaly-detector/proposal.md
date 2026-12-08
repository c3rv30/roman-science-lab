# Proposal

## Why

The `roman-science-lab` pipeline already extracts boundary-safe `(N, size, size)` `float32` photometric cutout batches from space-telescope observations, but lacks a machine-learning stage to sift through hundreds or thousands of detected sources and surface morphologically unusual astronomical objects (such as edge-on background galaxies, gravitational lenses, galaxy mergers, or nebular knots) without labeled training data. Adding a fast, reproducible, self-supervised PyTorch Convolutional Autoencoder (CAE) directly turns extracted cutout batches into ranked anomaly candidates on both local Apple Silicon MPS and Google Colab A100 CUDA GPUs.

## What Changes

- Add a new pure-PyTorch module `src/roman_lab/anomaly_detector.py` implementing:
  - `CutoutAutoencoder(nn.Module)`: a lightweight, shape-adaptive Convolutional Autoencoder operating on `(B, 1, size, size)` cutouts with explicit encoder, latent vector bottleneck, and decoder blocks.
  - `preprocess_cutouts(cutouts: np.ndarray) -> np.ndarray`: per-cutout `NaN`/`Inf` sanitization and robust `asinh` unit-range scaling so morphology dominates over raw flux scale.
  - `train_cutout_autoencoder(cutouts, latent_dim=16, epochs=15, batch_size=32, learning_rate=1e-3, seed=42, device=None) -> tuple[CutoutAutoencoder, list[float]]`: deterministic, device-agnostic self-supervised training loop with gradient clipping and per-epoch MSE loss tracking.
  - `score_cutout_anomalies(model, cutouts, device=None) -> dict[str, np.ndarray]`: evaluation-mode inference returning `reconstruction_error`, `latent_distance`, `anomaly_score` (standardized composite score), `embeddings` (`(N, latent_dim)`), and `ranked_indices` (most anomalous first).
- Re-export the new public anomaly-detection API from `src/roman_lab/__init__.py` via `__all__`.
- Extend `scripts/first_light_demo.py` (or add a dedicated real-data anomaly script `scripts/anomaly_hunt_demo.py`) to run the CAE on the real **NGC 3132** MIRI cutouts on Apple Silicon MPS and render a visual top-16 anomaly gallery comparing original vs. reconstructed cutouts.
- Add fast, deterministic offline unit tests in `tests/test_anomaly_detector.py` verifying architecture shapes, reproducibility with fixed seeds, clear anomaly separation between synthetic point stars and synthetic extended/ring/bar outliers, edge-case handling (`NaN`/`Inf`, constant cutouts, invalid inputs), and device fallback.

**In Scope:**
- Unsupervised/self-supervised morphological anomaly scoring on single-band `(N, size, size)` `float32` cutouts.
- Reproducible PyTorch training and inference across `cuda`, `mps`, and `cpu` with zero external pretrained weight downloads.
- Real-data validation on NGC 3132 cutouts and documentation updates in `README.md` and `docs/LEARNING_GUIDE.md`.

**Out of Scope:**
- Downloading external pretrained foundation models (e.g., DINOv2 / ResNet weights from Hugging Face or TorchHub).
- Supervised galaxy classification or multi-band 3-channel neural architectures.
- Distributed multi-GPU training or checkpoint registry services.

## Capabilities

### New Capabilities
- `morphological-anomaly-detection`: Self-supervised PyTorch Convolutional Autoencoder preprocessing, reproducible GPU/CPU training, latent embedding extraction, and composite morphological anomaly ranking on astronomical cutout batches.

### Modified Capabilities
<!-- No existing specification requirements are modified by this change. -->

## Impact

- **New source module:** `src/roman_lab/anomaly_detector.py`
- **Modified exports:** `src/roman_lab/__init__.py` (`__all__` grows from 9 to 13 public symbols, fully backward-compatible)
- **New test module:** `tests/test_anomaly_detector.py`
- **New real-data demo script:** `scripts/anomaly_hunt_demo.py`
- **Dependencies:** Zero new runtime dependencies (uses existing `torch` and `numpy` in `pyproject.toml`).
