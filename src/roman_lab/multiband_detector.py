"""Multi-band photometry, GroupNorm PyTorch CAE, spatial NMS, and latent manifold tools."""

from __future__ import annotations

import math
import random

import numpy as np
import torch
from photutils.aperture import CircularAnnulus, CircularAperture, aperture_photometry
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from roman_lab.image_pipeline import get_device

EXPECTED_MULTIBAND_NDIM = 4
MIN_MULTIBAND_CUTOUT_SIZE = 32
MULTIBAND_DOWNSAMPLE_FACTOR = 16
DEFAULT_MULTIBAND_LATENT_DIM = 24
DEFAULT_MULTIBAND_EPOCHS = 30
DEFAULT_MULTIBAND_BATCH_SIZE = 32
DEFAULT_MULTIBAND_INFERENCE_BATCH = 128
DEFAULT_MULTIBAND_LR = 1e-3
DEFAULT_SEED = 42
ASINH_SOFTENING = 14.0
MAX_GRAD_NORM = 1.0
LEAKY_RELU_SLOPE = 0.2
STD_EPSILON = 1e-12


def _set_deterministic_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch random generators deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _standardize_scores(values: np.ndarray) -> np.ndarray:
    """Compute finite z-scores safely, returning zeros for degenerate variance."""
    mean_val = float(np.mean(values))
    std_val = float(np.std(values))
    if std_val <= STD_EPSILON or not math.isfinite(std_val):
        return np.zeros(values.shape, dtype=np.float32)
    return ((values - mean_val) / std_val).astype(np.float32, copy=False)


def _validate_multiband_batch(
    cutouts: np.ndarray,
    require_square_multiple: bool = False,
) -> None:
    """Validate 4D ``(N, C, H, W)`` astronomical cutout cubes."""
    if cutouts.ndim != EXPECTED_MULTIBAND_NDIM or cutouts.size == 0:
        raise ValueError(
            f"cutouts must be a non-empty 4D array of shape (N, C, H, W), got {cutouts.shape}."
        )
    if require_square_multiple:
        _, _, height, width = cutouts.shape
        if height != width:
            raise ValueError(f"cutouts must be square (N, C, S, S), got {cutouts.shape}.")
        if height < MIN_MULTIBAND_CUTOUT_SIZE or height % MULTIBAND_DOWNSAMPLE_FACTOR != 0:
            raise ValueError(
                f"cutout size must be >= {MIN_MULTIBAND_CUTOUT_SIZE} and divisible by "
                f"{MULTIBAND_DOWNSAMPLE_FACTOR}, got {height}."
            )


def align_multiband_arrays(arrays: list[np.ndarray]) -> list[np.ndarray]:
    """Crop a list of 2D multi-filter mosaic arrays to their shared minimum ``(H, W)`` shape.

    Handles 1-pixel drizzle shape drift commonly observed between calibrated Level 3
    mosaics from different infrared filters.

    Args:
        arrays: Non-empty list of 2D NumPy arrays.

    Returns:
        List of cropped 2D arrays sharing identical ``(min_h, min_w)`` dimensions.

    Raises:
        ValueError: If ``arrays`` is empty or any element is not 2D.
    """
    if not arrays:
        raise ValueError("arrays must be a non-empty list of 2D arrays.")
    for idx, arr in enumerate(arrays):
        if arr.ndim != 2 or arr.size == 0:
            raise ValueError(f"Array at index {idx} must be non-empty 2D, got shape {arr.shape}.")
    min_h = min(arr.shape[0] for arr in arrays)
    min_w = min(arr.shape[1] for arr in arrays)
    return [arr[:min_h, :min_w] for arr in arrays]


def measure_multiband_photometry(
    bands: dict[str, np.ndarray],
    coords: list[tuple[float, float]],
    errors: dict[str, np.ndarray] | None = None,
    aperture_radius: float = 5.0,
    annulus_radii: tuple[float, float] = (8.0, 12.0),
) -> dict[str, np.ndarray]:
    """Measure local-sky-subtracted circular aperture fluxes and optional S/N across bands.

    Args:
        bands: Mapping of filter name to 2D science image array.
        coords: Non-empty list of ``(x, y)`` source centroids in pixel coordinates.
        errors: Optional mapping of filter name to 2D pixel uncertainty (``ERR``) array.
        aperture_radius: Circular source aperture radius in pixels (must be > 0).
        annulus_radii: ``(r_in, r_out)`` local sky background annulus radii in pixels.

    Returns:
        Dictionary mapping each ``<band>`` to positive ``float32`` net aperture flux and,
        when ``errors`` includes ``<band>``, ``snr_<band>`` to its calibrated signal-to-noise.

    Raises:
        ValueError: If ``bands`` or ``coords`` is empty, or aperture radii are invalid.
    """
    if not bands:
        raise ValueError("bands must be a non-empty mapping of filter names to 2D arrays.")
    if not coords:
        raise ValueError("coords must be a non-empty list of (x, y) positions.")
    if aperture_radius <= 0.0:
        raise ValueError(f"aperture_radius must be positive, got {aperture_radius}.")
    r_in, r_out = annulus_radii
    if r_in <= 0.0 or r_out <= r_in:
        raise ValueError(f"annulus_radii must satisfy 0 < r_in < r_out, got {annulus_radii}.")

    apertures = CircularAperture(coords, r=aperture_radius)
    annuli = CircularAnnulus(coords, r_in=r_in, r_out=r_out)
    results: dict[str, np.ndarray] = {}

    for band_name, image in bands.items():
        err_map = errors.get(band_name) if errors is not None else None
        phot = aperture_photometry(image, [apertures, annuli], error=err_map)
        bkg_mean = np.asarray(phot["aperture_sum_1"], dtype=np.float64) / annuli.area
        net_flux = np.asarray(phot["aperture_sum_0"], dtype=np.float64) - bkg_mean * apertures.area
        results[band_name] = np.maximum(net_flux, 1e-4).astype(np.float32)

        if err_map is not None:
            flux_err = np.maximum(np.asarray(phot["aperture_sum_err_0"], dtype=np.float64), 1e-6)
            results[f"snr_{band_name}"] = (net_flux / flux_err).astype(np.float32)

    return results


def preprocess_multiband_cutouts(
    cutouts: np.ndarray,
    band_sigmas: np.ndarray | None = None,
    sigma_floor: float = 1.5,
) -> np.ndarray:
    """Noise-suppressed joint ``asinh`` normalization of ``(N, C, H, W)`` cutouts into ``[0, 1]``.

    Scaling all ``C`` channels of each cutout by a shared per-cutout factor preserves
    physical inter-band color ratios, while optional ``band_sigmas`` suppresses faint
    sky static below ``sigma_floor`` so autoencoders focus on real morphology and color.

    Args:
        cutouts: Raw 4D cutout cube of shape ``(N, C, H, W)``.
        band_sigmas: Optional 1D array of length ``C`` containing positive sky RMS values.
        sigma_floor: Sky noise floor in sigma units when ``band_sigmas`` is provided.

    Returns:
        Finite ``np.float32`` array of shape ``(N, C, H, W)`` bounded in ``[0.0, 1.0]``.

    Raises:
        ValueError: If ``cutouts`` is not non-empty 4D or ``band_sigmas`` shape mismatches ``C``.
    """
    _validate_multiband_batch(cutouts, require_square_multiple=False)
    num_channels = cutouts.shape[1]

    clean = np.nan_to_num(
        np.asarray(cutouts, dtype=np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    local_sky = np.percentile(clean, 25.0, axis=(2, 3), keepdims=True).astype(np.float32)
    shifted = clean - local_sky

    if band_sigmas is not None:
        sigma_arr = np.asarray(band_sigmas, dtype=np.float32)
        if sigma_arr.ndim != 1 or sigma_arr.shape[0] != num_channels or np.any(sigma_arr <= 0.0):
            raise ValueError(
                f"band_sigmas must be a positive 1D array of length {num_channels}, "
                f"got shape {sigma_arr.shape}."
            )
        snr_cube = shifted / sigma_arr.reshape(1, num_channels, 1, 1)
        signal = np.maximum(snr_cube - float(sigma_floor), 0.0)
        shared_scale = np.percentile(signal, 99.8, axis=(1, 2, 3), keepdims=True).astype(np.float32)
        shared_scale = np.maximum(shared_scale, 8.0)
    else:
        signal = np.maximum(shifted, 0.0)
        pct_scale = np.percentile(signal, 99.8, axis=(1, 2, 3), keepdims=True).astype(np.float32)
        max_scale = signal.max(axis=(1, 2, 3), keepdims=True).astype(np.float32)
        shared_scale = np.where(pct_scale > 1e-8, pct_scale, max_scale)

    normalized = np.zeros_like(signal, dtype=np.float32)
    np.divide(signal, shared_scale, out=normalized, where=shared_scale > 1e-8)
    normalized = np.clip(normalized, 0.0, 1.5)

    stretched = np.arcsinh(normalized * ASINH_SOFTENING) / math.asinh(ASINH_SOFTENING * 1.5)
    return np.clip(stretched, 0.0, 1.0).astype(np.float32, copy=False)


class MultiBandCutoutAutoencoder(nn.Module):
    """Shape-adaptive 4-stage ``GroupNorm`` Convolutional Autoencoder for multi-band cutouts.

    Args:
        in_channels: Number of wavelength channels ``C`` (must be >= 1).
        input_size: Spatial side length ``S`` (must be ``>= 32`` and divisible by ``16``).
        latent_dim: Compact bottleneck dimensionality (must be > 0).

    Raises:
        ValueError: If any architectural constraint is violated.
    """

    def __init__(
        self,
        in_channels: int = 3,
        input_size: int = 64,
        latent_dim: int = DEFAULT_MULTIBAND_LATENT_DIM,
    ) -> None:
        super().__init__()
        if in_channels <= 0:
            raise ValueError(f"in_channels must be a positive integer, got {in_channels}.")
        if input_size < MIN_MULTIBAND_CUTOUT_SIZE or input_size % MULTIBAND_DOWNSAMPLE_FACTOR != 0:
            raise ValueError(
                f"input_size must be >= {MIN_MULTIBAND_CUTOUT_SIZE} and divisible by "
                f"{MULTIBAND_DOWNSAMPLE_FACTOR}, got {input_size}."
            )
        if latent_dim <= 0:
            raise ValueError(f"latent_dim must be a positive integer, got {latent_dim}.")

        self.in_channels = in_channels
        self.input_size = input_size
        self.latent_dim = latent_dim
        self._encoded_spatial = input_size // MULTIBAND_DOWNSAMPLE_FACTOR
        self._flat_dim = 128 * self._encoded_spatial * self._encoded_spatial

        self.encoder_conv = nn.Sequential(
            # (B, C, S, S) -> (B, 24, S/2, S/2)
            nn.Conv2d(in_channels, 24, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(6, 24),
            nn.LeakyReLU(LEAKY_RELU_SLOPE),
            # (B, 24, S/2, S/2) -> (B, 48, S/4, S/4)
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 48),
            nn.LeakyReLU(LEAKY_RELU_SLOPE),
            # (B, 48, S/4, S/4) -> (B, 96, S/8, S/8)
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 96),
            nn.LeakyReLU(LEAKY_RELU_SLOPE),
            # (B, 96, S/8, S/8) -> (B, 128, S/16, S/16)
            nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.LeakyReLU(LEAKY_RELU_SLOPE),
        )
        self.encoder_fc = nn.Linear(self._flat_dim, latent_dim)

        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim, self._flat_dim),
            nn.LeakyReLU(LEAKY_RELU_SLOPE),
        )
        self.decoder_conv = nn.Sequential(
            # (B, 128, S/16, S/16) -> (B, 96, S/8, S/8)
            nn.ConvTranspose2d(128, 96, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 96),
            nn.LeakyReLU(LEAKY_RELU_SLOPE),
            # (B, 96, S/8, S/8) -> (B, 48, S/4, S/4)
            nn.ConvTranspose2d(96, 48, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 48),
            nn.LeakyReLU(LEAKY_RELU_SLOPE),
            # (B, 48, S/4, S/4) -> (B, 24, S/2, S/2)
            nn.ConvTranspose2d(48, 24, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(6, 24),
            nn.LeakyReLU(LEAKY_RELU_SLOPE),
            # (B, 24, S/2, S/2) -> (B, C, S, S) in [0, 1]
            nn.ConvTranspose2d(24, in_channels, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Apply Kaiming normal initialization to convolutional and linear layers."""
        if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            nn.init.kaiming_normal_(
                module.weight,
                a=LEAKY_RELU_SLOPE,
                mode="fan_in",
                nonlinearity="leaky_relu",
            )
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, C, S, S)`` tensor into ``(B, latent_dim)`` manifold vector."""
        features = self.encoder_conv(x)
        return self.encoder_fc(features.reshape(features.size(0), -1))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode ``(B, latent_dim)`` latent vector back to ``(B, C, S, S)`` in ``[0, 1]``."""
        projected = self.decoder_fc(z)
        feature_map = projected.reshape(
            z.size(0),
            128,
            self._encoded_spatial,
            self._encoded_spatial,
        )
        return self.decoder_conv(feature_map)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run encode-decode pass returning ``(reconstruction, latent)``."""
        latent = self.encode(x)
        reconstruction = self.decode(latent)
        return reconstruction, latent


def train_multiband_autoencoder(
    normalized_cutouts: np.ndarray,
    latent_dim: int = DEFAULT_MULTIBAND_LATENT_DIM,
    epochs: int = DEFAULT_MULTIBAND_EPOCHS,
    batch_size: int = DEFAULT_MULTIBAND_BATCH_SIZE,
    learning_rate: float = DEFAULT_MULTIBAND_LR,
    seed: int = DEFAULT_SEED,
    device: torch.device | None = None,
) -> tuple[MultiBandCutoutAutoencoder, list[float]]:
    """Train a :class:`MultiBandCutoutAutoencoder` reproducibly with AdamW + CosineAnnealingLR.

    Args:
        normalized_cutouts: Preprocessed ``(N, C, S, S)`` ``float32`` cutouts in ``[0, 1]``.
        latent_dim: Latent bottleneck dimensionality (> 0).
        epochs: Training epoch count (> 0).
        batch_size: Mini-batch size (> 0).
        learning_rate: Initial AdamW learning rate (> 0).
        seed: Deterministic random seed.
        device: Optional compute device; auto-detected via :func:`get_device` when omitted.

    Returns:
        Tuple ``(model, loss_history)`` with ``model`` in ``eval()`` mode and per-epoch MSE loss.

    Raises:
        ValueError: If input dimensions or hyperparameters are invalid.
    """
    _validate_multiband_batch(normalized_cutouts, require_square_multiple=True)
    if epochs <= 0:
        raise ValueError(f"epochs must be a positive integer, got {epochs}.")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size}.")
    if learning_rate <= 0.0:
        raise ValueError(f"learning_rate must be positive, got {learning_rate}.")

    _set_deterministic_seed(seed)
    data = np.asarray(normalized_cutouts, dtype=np.float32)
    num_samples, in_channels, cutout_size, _ = data.shape

    active_device = device if device is not None else get_device()
    model = MultiBandCutoutAutoencoder(
        in_channels=in_channels,
        input_size=cutout_size,
        latent_dim=latent_dim,
    ).to(active_device)

    dataset = TensorDataset(torch.from_numpy(data))
    generator = torch.Generator().manual_seed(seed)
    dataloader = DataLoader(
        dataset,
        batch_size=min(batch_size, num_samples),
        shuffle=True,
        generator=generator,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.MSELoss()
    loss_history: list[float] = []

    model.train()
    for _ in range(epochs):
        epoch_loss_sum = 0.0
        for (batch_x,) in dataloader:
            batch_x = batch_x.to(active_device)
            optimizer.zero_grad(set_to_none=True)
            recon, _ = model(batch_x)
            loss = criterion(recon, batch_x)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=MAX_GRAD_NORM)
            optimizer.step()
            epoch_loss_sum += loss.item() * batch_x.size(0)
        scheduler.step()
        loss_history.append(epoch_loss_sum / num_samples)

    model.eval()
    return model, loss_history


@torch.no_grad()
def score_multiband_anomalies(
    model: MultiBandCutoutAutoencoder,
    normalized_cutouts: np.ndarray,
    device: torch.device | None = None,
) -> dict[str, np.ndarray]:
    """Score multi-band cutouts by combined morphological, latent, and chromatic anomaly score.

    Args:
        model: Trained :class:`MultiBandCutoutAutoencoder`.
        normalized_cutouts: Preprocessed ``(N, C, S, S)`` ``float32`` batch matching ``model``.
        device: Optional compute device; defaults to the model's current device.

    Returns:
        Dictionary with ``reconstructions``, ``embeddings``, ``recon_mse``,
        ``latent_distance``, ``chromatic_residual``, ``anomaly_score``, and ``ranked_indices``.

    Raises:
        ValueError: If input shape mismatches ``model.in_channels`` or ``model.input_size``.
    """
    _validate_multiband_batch(normalized_cutouts, require_square_multiple=True)
    data = np.asarray(normalized_cutouts, dtype=np.float32)
    if data.shape[1] != model.in_channels or data.shape[2] != model.input_size:
        raise ValueError(
            f"normalized_cutouts shape {data.shape} does not match "
            f"(N, {model.in_channels}, {model.input_size}, {model.input_size})."
        )

    active_device = (
        device
        if device is not None
        else next(model.parameters(), torch.empty(0, device=get_device())).device
    )
    model = model.to(active_device)
    model.eval()

    loader = DataLoader(
        TensorDataset(torch.from_numpy(data)),
        batch_size=DEFAULT_MULTIBAND_INFERENCE_BATCH,
        shuffle=False,
    )
    recons_list: list[np.ndarray] = []
    latents_list: list[np.ndarray] = []

    for (batch_x,) in loader:
        batch_x = batch_x.to(active_device)
        recon, latent = model(batch_x)
        recons_list.append(recon.detach().cpu().numpy().astype(np.float32))
        latents_list.append(latent.detach().cpu().numpy().astype(np.float32))

    reconstructions = np.concatenate(recons_list, axis=0)
    embeddings = np.concatenate(latents_list, axis=0)

    sq_diff = (reconstructions - data) ** 2
    recon_mse = sq_diff.mean(axis=(1, 2, 3)).astype(np.float32)
    per_band_mse = sq_diff.mean(axis=(2, 3)).astype(np.float32)
    chromatic_residual = per_band_mse.max(axis=1).astype(np.float32)

    median_z = np.median(embeddings, axis=0, keepdims=True)
    latent_distance = np.linalg.norm(embeddings - median_z, axis=1).astype(np.float32)

    anomaly_score = (
        0.45 * _standardize_scores(recon_mse)
        + 0.35 * _standardize_scores(latent_distance)
        + 0.20 * _standardize_scores(chromatic_residual)
    ).astype(np.float32)
    ranked_indices = np.argsort(anomaly_score)[::-1].astype(np.int64)

    return {
        "reconstructions": reconstructions,
        "embeddings": embeddings,
        "recon_mse": recon_mse,
        "latent_distance": latent_distance,
        "chromatic_residual": chromatic_residual,
        "anomaly_score": anomaly_score,
        "ranked_indices": ranked_indices,
    }


def select_spatially_distinct_indices(
    ranked_indices: np.ndarray,
    coords: list[tuple[float, float]],
    max_count: int,
    min_separation_px: float = 64.0,
) -> np.ndarray:
    """Apply greedy spatial Non-Maximum Suppression to keep distinct top-ranked sky objects.

    Args:
        ranked_indices: 1D array of candidate indices sorted from highest to lowest score.
        coords: Full list of ``(x, y)`` pixel coordinates matching index space.
        max_count: Maximum number of distinct indices to return (must be > 0).
        min_separation_px: Minimum pairwise Euclidean pixel distance (must be >= 0).

    Returns:
        1D ``np.int64`` array of selected spatially distinct indices.

    Raises:
        ValueError: If ``max_count <= 0`` or ``min_separation_px < 0``.
    """
    if max_count <= 0:
        raise ValueError(f"max_count must be positive, got {max_count}.")
    if min_separation_px < 0.0:
        raise ValueError(f"min_separation_px must be non-negative, got {min_separation_px}.")

    selected: list[int] = []
    for raw_idx in ranked_indices:
        cand = int(raw_idx)
        cx, cy = coords[cand]
        if all(
            math.hypot(cx - coords[prev][0], cy - coords[prev][1]) >= min_separation_px
            for prev in selected
        ):
            selected.append(cand)
            if len(selected) >= max_count:
                break
    return np.array(selected, dtype=np.int64)


def project_latent_pca_2d(embeddings: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
    """Project an ``(N, D)`` latent embedding matrix to 2D via exact SVD.

    Args:
        embeddings: 2D array of shape ``(N, D)`` with ``N >= 2`` and ``D >= 2``.

    Returns:
        Tuple ``(coords_2d, (var_pc1, var_pc2))`` where ``coords_2d`` has shape ``(N, 2)``
        and each variance ratio lies in ``[0.0, 1.0]``.

    Raises:
        ValueError: If ``embeddings`` is not 2D or has fewer than 2 samples/dimensions.
    """
    arr = np.asarray(embeddings, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        raise ValueError(f"embeddings must be a 2D array with shape (N>=2, D>=2), got {arr.shape}.")
    centered = arr - arr.mean(axis=0, keepdims=True)
    _, singular_vals, vt = np.linalg.svd(centered, full_matrices=False)
    coords_2d = (centered @ vt[:2].T).astype(np.float32)
    variances = singular_vals**2
    total_var = float(variances.sum())
    if total_var <= STD_EPSILON:
        return coords_2d, (0.0, 0.0)
    return coords_2d, (float(variances[0] / total_var), float(variances[1] / total_var))
