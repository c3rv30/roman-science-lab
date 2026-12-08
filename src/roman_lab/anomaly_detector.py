"""Self-supervised PyTorch Convolutional Autoencoder for astronomical anomaly detection."""

import math
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from roman_lab.image_pipeline import get_device

EXPECTED_BATCH_NDIM = 3
MIN_CUTOUT_SIZE = 16
SPATIAL_DOWNSAMPLE_FACTOR = 8
ASINH_SOFTENING = 10.0
DEFAULT_LATENT_DIM = 16
DEFAULT_EPOCHS = 15
DEFAULT_BATCH_SIZE = 32
DEFAULT_INFERENCE_BATCH_SIZE = 128
DEFAULT_LEARNING_RATE = 1e-3
DEFAULT_SEED = 42
MAX_GRAD_NORM = 1.0
LEAKY_RELU_SLOPE = 0.2
STD_EPSILON = 1e-12


def _set_deterministic_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch random number generators reproducibly."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _validate_cutout_batch(cutouts: np.ndarray, require_square_multiple: bool = False) -> None:
    """Validate 3D astronomical cutout batch dimensions and optional square size constraints."""
    if cutouts.ndim != EXPECTED_BATCH_NDIM or cutouts.size == 0:
        raise ValueError(
            f"cutouts must be a non-empty 3D array of shape (N, H, W), got shape {cutouts.shape}."
        )
    if require_square_multiple:
        _, height, width = cutouts.shape
        if height != width:
            raise ValueError(f"cutouts must be square (N, S, S), got shape {cutouts.shape}.")
        if height < MIN_CUTOUT_SIZE or height % SPATIAL_DOWNSAMPLE_FACTOR != 0:
            raise ValueError(
                f"cutout size must be >= {MIN_CUTOUT_SIZE} and divisible by "
                f"{SPATIAL_DOWNSAMPLE_FACTOR}, got {height}."
            )


def _standardize_scores(values: np.ndarray) -> np.ndarray:
    """Z-score normalize a 1D score vector, returning zeros when variance is degenerate."""
    mean_val = float(np.mean(values))
    std_val = float(np.std(values))
    if std_val <= STD_EPSILON or not math.isfinite(std_val):
        return np.zeros(values.shape, dtype=np.float32)
    return ((values - mean_val) / std_val).astype(np.float32, copy=False)


def preprocess_cutouts(cutouts: np.ndarray) -> np.ndarray:
    """Sanitize and per-cutout ``asinh``-normalize a 3D astronomical cutout batch into ``[0, 1]``.

    Each cutout is scaled independently so downstream convolutional models focus on
    spatial morphology rather than absolute flux amplitude.

    Args:
        cutouts: Raw 3D cutout batch of shape ``(N, H, W)``.

    Returns:
        Finite ``np.float32`` array of shape ``(N, H, W)`` bounded in ``[0.0, 1.0]``.

    Raises:
        ValueError: If ``cutouts`` is not a non-empty 3D array.
    """
    _validate_cutout_batch(cutouts, require_square_multiple=False)

    clean = np.nan_to_num(
        np.asarray(cutouts, dtype=np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    mins = clean.min(axis=(1, 2), keepdims=True)
    shifted = clean - mins
    maxs = shifted.max(axis=(1, 2), keepdims=True)

    scaled = np.zeros_like(shifted, dtype=np.float32)
    np.divide(shifted, maxs, out=scaled, where=maxs > 0.0)

    stretched = np.arcsinh(scaled * ASINH_SOFTENING) / math.asinh(ASINH_SOFTENING)
    return np.clip(stretched, 0.0, 1.0).astype(np.float32, copy=False)


class CutoutAutoencoder(nn.Module):
    """Shape-adaptive 3-stage Convolutional Autoencoder for square astronomical cutouts.

    Args:
        input_size: Spatial side length ``S`` of input cutouts (``S >= 16`` and ``S % 8 == 0``).
        latent_dim: Dimensionality of the compact morphological bottleneck vector.

    Raises:
        ValueError: If ``input_size`` or ``latent_dim`` violates architectural constraints.
    """

    def __init__(self, input_size: int, latent_dim: int = DEFAULT_LATENT_DIM) -> None:
        super().__init__()
        if input_size < MIN_CUTOUT_SIZE or input_size % SPATIAL_DOWNSAMPLE_FACTOR != 0:
            raise ValueError(
                f"input_size must be >= {MIN_CUTOUT_SIZE} and divisible by "
                f"{SPATIAL_DOWNSAMPLE_FACTOR}, got {input_size}."
            )
        if latent_dim <= 0:
            raise ValueError(f"latent_dim must be a positive integer, got {latent_dim}.")

        self.input_size = input_size
        self.latent_dim = latent_dim
        self._encoded_spatial = input_size // SPATIAL_DOWNSAMPLE_FACTOR
        self._flat_dim = 64 * self._encoded_spatial * self._encoded_spatial

        self.encoder_conv = nn.Sequential(
            # (B, 1, S, S) -> (B, 16, S/2, S/2)
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(LEAKY_RELU_SLOPE),
            # (B, 16, S/2, S/2) -> (B, 32, S/4, S/4)
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(LEAKY_RELU_SLOPE),
            # (B, 32, S/4, S/4) -> (B, 64, S/8, S/8)
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(LEAKY_RELU_SLOPE),
        )
        self.encoder_fc = nn.Linear(self._flat_dim, latent_dim)

        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim, self._flat_dim),
            nn.LeakyReLU(LEAKY_RELU_SLOPE),
        )
        self.decoder_conv = nn.Sequential(
            # (B, 64, S/8, S/8) -> (B, 32, S/4, S/4)
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(LEAKY_RELU_SLOPE),
            # (B, 32, S/4, S/4) -> (B, 16, S/2, S/2)
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(LEAKY_RELU_SLOPE),
            # (B, 16, S/2, S/2) -> (B, 1, S, S) in [0, 1]
            nn.ConvTranspose2d(16, 1, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Apply Kaiming normal initialization to linear and convolutional layers."""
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
        """Encode a ``(B, 1, S, S)`` tensor into a ``(B, latent_dim)`` representation."""
        features = self.encoder_conv(x)
        flattened = features.reshape(features.size(0), -1)
        return self.encoder_fc(flattened)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode a ``(B, latent_dim)`` latent vector back into ``(B, 1, S, S)`` in ``[0, 1]``."""
        projected = self.decoder_fc(z)
        feature_map = projected.reshape(
            z.size(0),
            64,
            self._encoded_spatial,
            self._encoded_spatial,
        )
        return self.decoder_conv(feature_map)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run a full encode-decode pass returning ``(reconstruction, latent)``."""
        latent = self.encode(x)
        reconstruction = self.decode(latent)
        return reconstruction, latent


def train_cutout_autoencoder(
    cutouts: np.ndarray,
    latent_dim: int = DEFAULT_LATENT_DIM,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    seed: int = DEFAULT_SEED,
    device: torch.device | None = None,
) -> tuple[CutoutAutoencoder, list[float]]:
    """Train a self-supervised ``CutoutAutoencoder`` reproducibly on GPU or CPU.

    Args:
        cutouts: Square astronomical cutout batch of shape ``(N, S, S)`` with ``S >= 16``
            and ``S % 8 == 0``.
        latent_dim: Size of the latent embedding vector (must be > 0).
        epochs: Number of full training epochs (must be > 0).
        batch_size: Mini-batch size for Adam updates (must be > 0).
        learning_rate: Learning rate for the Adam optimizer (must be > 0).
        seed: Random seed controlling weight initialization and batch shuffling.
        device: Optional PyTorch compute device; auto-detected via :func:`get_device` when omitted.

    Returns:
        Tuple ``(model, loss_history)`` where ``model`` is in ``eval()`` mode on the active
        device and ``loss_history`` contains the mean MSE reconstruction loss per epoch.

    Raises:
        ValueError: If cutouts or training hyperparameters are invalid.
    """
    _validate_cutout_batch(cutouts, require_square_multiple=True)
    if epochs <= 0:
        raise ValueError(f"epochs must be a positive integer, got {epochs}.")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size}.")
    if learning_rate <= 0.0:
        raise ValueError(f"learning_rate must be positive, got {learning_rate}.")

    _set_deterministic_seed(seed)
    normalized = preprocess_cutouts(cutouts)
    num_samples, cutout_size, _ = normalized.shape

    active_device = device if device is not None else get_device()
    model = CutoutAutoencoder(input_size=cutout_size, latent_dim=latent_dim).to(active_device)

    tensor_data = torch.from_numpy(normalized).unsqueeze(1)  # (N, 1, S, S)
    dataset = TensorDataset(tensor_data)
    generator = torch.Generator().manual_seed(seed)
    dataloader = DataLoader(
        dataset,
        batch_size=min(batch_size, num_samples),
        shuffle=True,
        generator=generator,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()
    loss_history: list[float] = []

    model.train()
    for _ in range(epochs):
        epoch_loss_sum = 0.0
        for (batch_x,) in dataloader:
            batch_x = batch_x.to(active_device)
            optimizer.zero_grad(set_to_none=True)

            reconstruction, _ = model(batch_x)
            loss = criterion(reconstruction, batch_x)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=MAX_GRAD_NORM)
            optimizer.step()

            epoch_loss_sum += loss.item() * batch_x.size(0)

        loss_history.append(epoch_loss_sum / num_samples)

    model.eval()
    return model, loss_history


@torch.no_grad()
def score_cutout_anomalies(
    model: CutoutAutoencoder,
    cutouts: np.ndarray,
    device: torch.device | None = None,
) -> dict[str, np.ndarray]:
    """Score and rank astronomical cutouts by combined morphological anomaly score.

    Args:
        model: Trained :class:`CutoutAutoencoder` instance.
        cutouts: 3D cutout batch of shape ``(N, model.input_size, model.input_size)``.
        device: Optional PyTorch compute device; defaults to the model's current device.

    Returns:
        Dictionary containing:
        - ``reconstruction_error``: ``(N,)`` ``float32`` per-cutout MSE error.
        - ``latent_distance``: ``(N,)`` ``float32`` Euclidean distance from median embedding.
        - ``anomaly_score``: ``(N,)`` ``float32`` composite standardized anomaly score.
        - ``embeddings``: ``(N, latent_dim)`` ``float32`` latent morphological embeddings.
        - ``ranked_indices``: ``(N,)`` ``int64`` indices sorted from most to least anomalous.

    Raises:
        ValueError: If ``cutouts`` is invalid or its spatial size mismatches ``model.input_size``.
    """
    _validate_cutout_batch(cutouts, require_square_multiple=True)
    if cutouts.shape[1] != model.input_size:
        raise ValueError(
            f"cutouts spatial size {cutouts.shape[1]} does not match "
            f"model.input_size={model.input_size}."
        )

    active_device = (
        device
        if device is not None
        else next(model.parameters(), torch.empty(0, device=get_device())).device
    )
    model = model.to(active_device)
    model.eval()

    normalized = preprocess_cutouts(cutouts)
    tensor_data = torch.from_numpy(normalized).unsqueeze(1)
    dataloader = DataLoader(
        TensorDataset(tensor_data),
        batch_size=DEFAULT_INFERENCE_BATCH_SIZE,
        shuffle=False,
    )

    recon_errors: list[np.ndarray] = []
    latent_batches: list[np.ndarray] = []

    for (batch_x,) in dataloader:
        batch_x = batch_x.to(active_device)
        reconstruction, latent = model(batch_x)
        mse_per_sample = torch.mean((reconstruction - batch_x) ** 2, dim=(1, 2, 3))
        recon_errors.append(mse_per_sample.detach().cpu().numpy().astype(np.float32))
        latent_batches.append(latent.detach().cpu().numpy().astype(np.float32))

    reconstruction_error = np.concatenate(recon_errors, axis=0)
    embeddings = np.concatenate(latent_batches, axis=0)

    median_embedding = np.median(embeddings, axis=0, keepdims=True)
    latent_distance = np.linalg.norm(embeddings - median_embedding, axis=1).astype(np.float32)

    z_recon = _standardize_scores(reconstruction_error)
    z_latent = _standardize_scores(latent_distance)
    anomaly_score = (0.5 * z_recon + 0.5 * z_latent).astype(np.float32)
    ranked_indices = np.argsort(anomaly_score)[::-1].astype(np.int64)

    return {
        "reconstruction_error": reconstruction_error,
        "latent_distance": latent_distance,
        "anomaly_score": anomaly_score,
        "embeddings": embeddings,
        "ranked_indices": ranked_indices,
    }
