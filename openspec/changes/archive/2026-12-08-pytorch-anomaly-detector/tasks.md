# Tasks

## 1. PyTorch Convolutional Autoencoder & Anomaly Scoring Core

- [x] 1.1 Implement `preprocess_cutouts`, `CutoutAutoencoder`, `train_cutout_autoencoder`, and `score_cutout_anomalies` in `src/roman_lab/anomaly_detector.py` with full type hints, English docstrings with tensor shapes, Kaiming weight initialization, deterministic seeding, gradient clipping, and composite anomaly scoring (MSE reconstruction error + median latent distance); verify imports cleanly via `uv run python -c "import roman_lab.anomaly_detector"`.
- [x] 1.2 Add `tests/test_anomaly_detector.py` covering `preprocess_cutouts` (unit bounds, constant/zero/`NaN`/`Inf` safety, invalid dimensions), `CutoutAutoencoder` (shapes for `32`/`64`/`128`, invalid `input_size`/`latent_dim`), `train_cutout_autoencoder` (CPU bitwise reproducibility, decreasing loss, `eval()` mode, active GPU/CPU execution, invalid hyperparameters), and `score_cutout_anomalies` (synthetic ring/bar outliers ranking above Gaussian stars, single-item and uniform-score NaN safety); verify `uv run pytest tests/test_anomaly_detector.py -v` passes.

## 2. Public API Exports & Documentation

- [x] 2.1 Re-export `CutoutAutoencoder`, `preprocess_cutouts`, `train_cutout_autoencoder`, and `score_cutout_anomalies` in `src/roman_lab/__init__.py` via `__all__` and verify `uv run python -c "import roman_lab; print(len(roman_lab.__all__))"` prints `13`.
- [x] 2.2 Document the PyTorch anomaly-detection workflow and conceptual intuition in `README.md` and `docs/LEARNING_GUIDE.md`; verify all documented snippets match public signatures.

## 3. Real-Data NGC 3132 Anomaly Hunt Demo

- [x] 3.1 Implement `scripts/anomaly_hunt_demo.py` running `detect_astronomical_sources` + `extract_cutouts` + `train_cutout_autoencoder` + `score_cutout_anomalies` on the real NASA JWST MIRI **NGC 3132** F770W mosaic on the active device (`mps`/`cuda`/`cpu`), saving a visual top-16 anomaly comparison figure (original vs. reconstruction + anomaly score) and loss curve under `outputs/`; verify `uv run python scripts/anomaly_hunt_demo.py` executes cleanly and writes both figures.

## 4. Full Quality Gate

- [x] 4.1 Run `uv run ruff check .` and `uv run ruff format --check .` and verify zero lint or formatting issues across `src/`, `tests/`, `scripts/`, and `notebooks/`.
- [x] 4.2 Run the full test suite (`uv run pytest -v`) and verify all tests pass with zero failures.

## Workflow follow-up

- Run `/opsx-verify` and `/opsx-archive` to sync `morphological-anomaly-detection` into `openspec/specs/`.
- Commit on `feat/pytorch-anomaly-detector`, merge `--no-ff` into `develop`, cut `release/v0.2.0` → `main` (tag `v0.2.0`), and push to GitHub.
