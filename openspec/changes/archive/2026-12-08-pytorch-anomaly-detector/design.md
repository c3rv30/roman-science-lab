# Design

## Context

See `proposal.md` for motivation and scope. `roman_lab.source_detector.extract_cutouts` already outputs `(N, size, size)` `np.float32` batches (commonly `size=64` or `size=128`), and `roman_lab.image_pipeline.get_device` provides consistent accelerator resolution (`cuda` > `mps` > `cpu`). We need a self-contained, zero-download PyTorch anomaly-detection module that runs fast locally on Apple Silicon MPS / CPU and scales cleanly to NVIDIA A100 GPUs in Google Colab.

## Goals / Non-Goals

**Goals:**
- Keep `src/roman_lab/anomaly_detector.py` 100% pure numerical/PyTorch computation with zero disk or network I/O.
- Guarantee deterministic, reproducible runs across tests via explicit seeding (`torch.manual_seed`, `np.random.seed`, `random.seed`) and a dedicated `torch.Generator` for `DataLoader` shuffling.
- Support standard square cutout sizes divisible by `8` (`16`, `32`, `64`, `128`, etc.) using 3 stride-2 downsampling blocks (`S -> S/2 -> S/4 -> S/8`) and symmetric `ConvTranspose2d` upsampling blocks.
- Normalize each cutout independently (`asinh` + unit range) so anomaly detection focuses on **spatial morphology** (bars, rings, diffraction anomalies, galaxies) rather than raw brightness.
- Produce an interpretable composite `anomaly_score` combining standardized per-pixel MSE reconstruction error and standardized Euclidean distance from the median latent embedding.

**Non-Goals:**
- Supporting arbitrary non-square or non-multiple-of-8 spatial dimensions (explicitly rejected with a clear `ValueError`).
- Using `BatchNorm2d` in the small-batch convolutional stack (avoids batch-size-1 crashes and train/eval drift on small astronomical samples; `GroupNorm` or clean `Conv2d + LeakyReLU` is simpler and more stable).
- Saving/loading model checkpoints to disk inside the library API (left to downstream experiment scripts).

## Decisions

### 1. Compact 3-Stage Convolutional Autoencoder without BatchNorm
- **Decision:** Build `CutoutAutoencoder(nn.Module)` with:
  - **Encoder:** 3 `Conv2d(kernel_size=3, stride=2, padding=1)` + `LeakyReLU(0.2)` blocks (`1 -> 16 -> 32 -> 64`), reducing `(B, 1, S, S)` to `(B, 64, S//8, S//8)`, flattened and projected via `Linear(64 * (S//8)^2, latent_dim)`.
  - **Decoder:** `Linear(latent_dim, 64 * (S//8)^2)` + `LeakyReLU(0.2)`, reshaped to `(B, 64, S//8, S//8)`, followed by 3 `ConvTranspose2d(kernel_size=4, stride=2, padding=1)` blocks (`64 -> 32 -> 16 -> 1`) ending in `Sigmoid()` to bound reconstructions cleanly in `[0.0, 1.0]`.
  - **Initialization:** Explicit Kaiming normal initialization for conv/linear weights and zero biases (following `pytorch-patterns`).
- **Rationale:** `stride=2` `Conv2d` + `kernel_size=4, stride=2, padding=1` `ConvTranspose2d` is exact for any `S % 8 == 0`, avoids checkerboard/off-by-one padding issues, trains in ~1 second on CPU/MPS for hundreds of `64x64` chips, and works cleanly even when `batch_size == 1`.
- **Alternative considered:** Variational Autoencoder (VAE) — rejected for v0.2.0 because KL-divergence weighting (`beta`) adds tuning fragility on small cutout counts (< 200 sources) without improving ranking clarity over reconstruction + latent distance.

### 2. Per-Cutout `asinh` Morphological Preprocessing (`preprocess_cutouts`)
- **Decision:** For each cutout independently: sanitize `NaN`/`Inf` → subtract per-cutout minimum → divide by per-cutout maximum (or return zeros if flat) → apply `np.arcsinh(scaled * 10.0) / np.arcsinh(10.0)` → cast to `np.float32` in `[0.0, 1.0]`.
- **Rationale:** Raw astronomical cutouts span 4+ orders of magnitude in flux. Without per-cutout scaling, MSE reconstruction loss is completely dominated by the brightest star rather than unusual shapes. `asinh` preserves faint spiral arms and extended halos around bright cores.
- **Alternative considered:** Global dataset min-max scaling — rejected because faint edge-on galaxies would be squashed to ~`0.001` and become invisible to MSE loss.

### 3. Composite Anomaly Score (Reconstruction Error + Latent Distance)
- **Decision:** For each cutout $i$:
  - Compute per-cutout MSE reconstruction error $e_i = \operatorname{mean}((x_i - \hat{x}_i)^2)$.
  - Compute Euclidean distance in latent space from the coordinate-wise median latent vector: $d_i = \| z_i - \operatorname{median}(Z) \|_2$.
  - Robustly standardize both vectors via z-score (`(v - mean) / std`, returning zeros when `std <= 1e-12`) and average them: `anomaly_score = 0.5 * z(e) + 0.5 * z(d)`.
  - Return `ranked_indices = np.argsort(anomaly_score)[::-1]` alongside raw `reconstruction_error`, `latent_distance`, `anomaly_score`, and `embeddings`.
- **Rationale:** Reconstruction error catches fine high-frequency structural deviations (diffraction artifacts, cosmic rays, compact double peaks), while latent distance catches globally shifted morphologies (extended galaxies, nebular filaments) even if smoothly reconstructed. Using the coordinate-wise median makes the latent center resistant to outlier contamination.
- **Alternative considered:** Reconstruction MSE alone — rejected because smooth extended nebular patches can occasionally reconstruct with low MSE despite sitting far from point stars in latent space.

### 4. Device-Agnostic Training Loop & Safe MPS/CUDA Behavior
- **Decision:** Resolve `active_device = device if device is not None else get_device()`, move model once before the epoch loop, use `Adam(lr=learning_rate)`, `optimizer.zero_grad(set_to_none=True)`, `clip_grad_norm_(model.parameters(), max_norm=1.0)`, and switch to `model.eval()` before returning. Keep full `float32` precision (no forced CUDA-only `GradScaler`) so identical numerical behavior holds across `cuda`, `mps`, and `cpu`.
- **Rationale:** Matches `pytorch-patterns` while staying completely portable across macOS MPS, CPU CI, and Colab A100.

## Risks / Trade-offs

- **[Small cutout counts (< 20 sources) overfitting]** → Keeping the bottleneck compact (`latent_dim=16`) and lightweight channel widths (`16/32/64`) limits memorization; callers can also reduce `latent_dim` or `epochs` for tiny fields.
- **[Minor floating-point non-determinism on GPU backends (`mps`/`cuda`)]** → Exact bitwise reproducibility tests run on `torch.device("cpu")` with fixed `seed`, while GPU tests assert bounded loss decrease and finite outputs on the active accelerator.
- **[Real nebular fields like NGC 3132 mixing stars and bright gas knots]** → Document in `scripts/anomaly_hunt_demo.py` and `docs/LEARNING_GUIDE.md` how the CAE naturally separates point-like stars from extended nebular knots and background galaxies!
