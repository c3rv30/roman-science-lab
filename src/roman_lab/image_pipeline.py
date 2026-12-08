"""FITS ingestion and GPU-accelerated image normalization and RGB composition."""

import math
from pathlib import Path

import numpy as np
import torch
from astropy.io import fits
from astropy.visualization import make_lupton_rgb

DEFAULT_SCIENCE_HDU_INDEX = 1
DEFAULT_LOW_PERCENTILE = 0.5
DEFAULT_HIGH_PERCENTILE = 99.7
MAX_QUANTILE_SAMPLE_PIXELS = 2_000_000
ASINH_SOFTENING = 10.0
DEFAULT_LUPTON_STRETCH = 0.4
DEFAULT_LUPTON_Q = 8.0
EXPECTED_IMAGE_NDIM = 2


def get_device() -> torch.device:
    """Return the highest-priority compute device available: CUDA > MPS > CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _is_valid_2d_hdu(hdu: fits.hdu.base.ExtensionHDU | fits.PrimaryHDU) -> bool:
    """Return True when an HDU carries a non-empty 2D image array."""
    return hdu.data is not None and getattr(hdu.data, "ndim", 0) == EXPECTED_IMAGE_NDIM


def _select_2d_hdu(
    hdul: fits.HDUList,
    preferred_ext: int,
    fits_path: Path,
) -> fits.hdu.base.ExtensionHDU | fits.PrimaryHDU:
    """Select the preferred 2D HDU or dynamically fall back to the first valid 2D HDU."""
    if 0 <= preferred_ext < len(hdul) and _is_valid_2d_hdu(hdul[preferred_ext]):
        return hdul[preferred_ext]

    for hdu in hdul:
        if _is_valid_2d_hdu(hdu):
            return hdu

    raise ValueError(f"No valid 2D image extension found in FITS file: {fits_path}")


def _validate_2d_band(band: np.ndarray, name: str = "band") -> None:
    """Validate that an input array is a non-empty 2D image."""
    if band.ndim != EXPECTED_IMAGE_NDIM or band.size == 0:
        raise ValueError(f"{name} must be a non-empty 2D array, got shape {band.shape}.")


def _stratified_sample(flat_tensor: torch.Tensor) -> torch.Tensor:
    """Subsample a 1D tensor deterministically to at most ``MAX_QUANTILE_SAMPLE_PIXELS``."""
    num_elements = flat_tensor.numel()
    if num_elements <= MAX_QUANTILE_SAMPLE_PIXELS:
        return flat_tensor

    stride = math.ceil(num_elements / MAX_QUANTILE_SAMPLE_PIXELS)
    return flat_tensor[::stride]


def _compute_percentiles(
    sample: torch.Tensor,
    low_pct: float,
    high_pct: float,
) -> tuple[float, float]:
    """Compute lower and upper quantiles on the active device with safe CPU fallback."""
    quantile_fractions = [low_pct / 100.0, high_pct / 100.0]
    try:
        q_tensor = torch.tensor(quantile_fractions, dtype=torch.float32, device=sample.device)
        quantiles = torch.quantile(sample, q_tensor)
    except (NotImplementedError, RuntimeError):
        q_cpu = torch.tensor(quantile_fractions, dtype=torch.float32)
        quantiles = torch.quantile(sample.detach().cpu(), q_cpu)

    return float(quantiles[0].item()), float(quantiles[1].item())


def load_fits_band(
    fits_path: Path,
    ext: int = DEFAULT_SCIENCE_HDU_INDEX,
) -> tuple[np.ndarray, fits.Header]:
    """Load a 2D scientific image band from a FITS file with memory mapping.

    Args:
        fits_path: Path to a local ``.fits`` file.
        ext: Preferred HDU index (default ``1`` for standard Roman ``SCI`` extensions).
            Falls back dynamically to the first valid 2D HDU if unavailable.

    Returns:
        Tuple of ``(band, header)`` where ``band`` is a finite ``np.float32`` 2D array
        and ``header`` is a copy of the selected HDU's FITS header.

    Raises:
        FileNotFoundError: If ``fits_path`` does not exist.
        ValueError: If no valid 2D image HDU exists in the file.
    """
    path = Path(fits_path)
    if not path.is_file():
        raise FileNotFoundError(f"FITS file not found: {path}")

    with fits.open(path, memmap=True) as hdul:
        selected_hdu = _select_2d_hdu(hdul, preferred_ext=ext, fits_path=path)
        raw_band = np.asarray(selected_hdu.data, dtype=np.float32)
        clean_band = np.nan_to_num(raw_band, nan=0.0, posinf=0.0, neginf=0.0)
        header = selected_hdu.header.copy()

    return clean_band, header


@torch.no_grad()
def normalize_band_gpu(
    band: np.ndarray,
    low_pct: float = DEFAULT_LOW_PERCENTILE,
    high_pct: float = DEFAULT_HIGH_PERCENTILE,
    device: torch.device | None = None,
) -> np.ndarray:
    """Normalize a 2D astronomical band on GPU using stratified quantiles and ``asinh`` stretch.

    Args:
        band: 2D astronomical image array of shape ``(height, width)``.
        low_pct: Lower sky-floor percentile in ``[0.0, 100.0)``.
        high_pct: Upper highlight percentile in ``(low_pct, 100.0]``.
        device: Optional PyTorch compute device; auto-detected via :func:`get_device` when omitted.

    Returns:
        Normalized ``np.float32`` 2D NumPy array bounded strictly in ``[0.0, 1.0]``.

    Raises:
        ValueError: If ``band`` is not a non-empty 2D array or percentile bounds are invalid.
    """
    _validate_2d_band(band)
    if not (0.0 <= low_pct < high_pct <= 100.0):
        raise ValueError(
            f"Percentiles must satisfy 0.0 <= low_pct < high_pct <= 100.0, "
            f"got low_pct={low_pct}, high_pct={high_pct}."
        )

    clean_band = np.nan_to_num(
        np.asarray(band, dtype=np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    active_device = device if device is not None else get_device()
    tensor = torch.as_tensor(clean_band, dtype=torch.float32, device=active_device)

    sample = _stratified_sample(tensor.reshape(-1))
    low_val, high_val = _compute_percentiles(sample, low_pct=low_pct, high_pct=high_pct)
    dynamic_range = high_val - low_val

    if dynamic_range <= 0.0 or not math.isfinite(dynamic_range):
        return np.zeros(clean_band.shape, dtype=np.float32)

    scaled = torch.clamp((tensor - low_val) / dynamic_range, min=0.0, max=1.0)
    stretched = torch.asinh(scaled * ASINH_SOFTENING) / math.asinh(ASINH_SOFTENING)
    clamped = torch.clamp(stretched, min=0.0, max=1.0)

    return clamped.detach().cpu().numpy().astype(np.float32, copy=False)


def compose_false_color_rgb(
    red_band: np.ndarray,
    green_band: np.ndarray,
    blue_band: np.ndarray,
    stretch: float = DEFAULT_LUPTON_STRETCH,
    q: float = DEFAULT_LUPTON_Q,
    device: torch.device | None = None,
) -> np.ndarray:
    """Normalize three co-aligned infrared bands on GPU and compose a Lupton RGB image.

    Args:
        red_band: Long-wavelength 2D band array (e.g., ``F184``), shape ``(H, W)``.
        green_band: Medium-wavelength 2D band array (e.g., ``F129``), shape ``(H, W)``.
        blue_band: Short-wavelength 2D band array (e.g., ``F087``), shape ``(H, W)``.
        stretch: Linear stretch factor passed to ``make_lupton_rgb`` (must be > 0).
        q: Asinh softening parameter ``Q`` passed to ``make_lupton_rgb`` (must be > 0).
        device: Optional PyTorch device forwarded to :func:`normalize_band_gpu`.

    Returns:
        Calibrated ``uint8`` RGB image array of shape ``(H, W, 3)``.

    Raises:
        ValueError: If bands are not 2D, have mismatched shapes, or stretch/q are non-positive.
    """
    _validate_2d_band(red_band, "red_band")
    _validate_2d_band(green_band, "green_band")
    _validate_2d_band(blue_band, "blue_band")

    if not (red_band.shape == green_band.shape == blue_band.shape):
        raise ValueError(
            "All RGB bands must have identical 2D shapes, got "
            f"red={red_band.shape}, green={green_band.shape}, blue={blue_band.shape}."
        )
    if stretch <= 0.0 or q <= 0.0:
        raise ValueError(f"stretch and q must be positive, got stretch={stretch}, q={q}.")

    active_device = device if device is not None else get_device()
    red_norm = normalize_band_gpu(red_band, device=active_device)
    green_norm = normalize_band_gpu(green_band, device=active_device)
    blue_norm = normalize_band_gpu(blue_band, device=active_device)

    return np.asarray(
        make_lupton_rgb(red_norm, green_norm, blue_norm, stretch=stretch, Q=q),
        dtype=np.uint8,
    )
