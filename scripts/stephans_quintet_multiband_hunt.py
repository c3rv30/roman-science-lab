"""Multi-band 3-channel PyTorch CAE anomaly hunt on NASA JWST Stephan's Quintet (MIRI).

Demonstrates advanced multi-wavelength computational astrophysics on real calibrated
Level 3 NASA JWST MIRI mosaics (F1500W, F1000W, F770W) covering the colliding galaxies
NGC 7318A, NGC 7318B, the intergalactic shock front, and the 24-million-solar-mass
Active Galactic Nucleus (AGN) in NGC 7319:

1. Multi-band FITS ingestion (`SCI` + `ERR` + `WHT` extensions) & common-shape alignment
2. Stacked white-light detection image + `DAOStarFinder` cataloging
3. Real `ERR`-calibrated aperture photometry (`photutils`), S/N quality cuts & MIRI colors
4. Noise-suppressed 3-channel `(N, 3, 64, 64)` preprocessing preserving IR color ratios
   while preventing faint background static from dominating CAE reconstruction MSE
5. Deep 4-stage 3-channel PyTorch Convolutional Autoencoder (AdamW + CosineAnnealingLR)
   trained on Apple Silicon MPS / NVIDIA CUDA / CPU
6. Composite morphological + latent-manifold + chromatic anomaly scoring & WCS cross-match
7. Publication-grade outputs: Lupton RGB anomaly map, 4-column RGB diagnostic grid, and
   side-by-side 2D Neural Latent Manifold + JWST MIRI Color-Color physics diagram.
"""

from __future__ import annotations

import math
import random
import time
from pathlib import Path
from urllib.request import urlretrieve

import astropy.units as u
import matplotlib
import numpy as np
import torch
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from photutils.aperture import CircularAnnulus, CircularAperture, aperture_photometry
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Circle

from roman_lab import (
    compose_false_color_rgb,
    detect_astronomical_sources,
    extract_cutouts,
    get_device,
)

S3_BASE_URL = "https://stpubdata.s3.amazonaws.com/jwst/public/jw02732/L3/t/o002/"
BAND_FILENAMES: dict[str, str] = {
    "F1500W": "jw02732-o002_t001_miri_f1500w_i2d.fits",
    "F1000W": "jw02732-o002_t001_miri_f1000w_i2d.fits",
    "F770W": "jw02732-o002_t001_miri_f770w_i2d.fits",
}
BAND_ORDER = ["F1500W", "F1000W", "F770W"]
BAND_WAVELENGTHS_UM = [7.7, 10.0, 15.0]

DATA_DIR = Path("data/stephans_quintet")
OUTPUT_DIR = Path("outputs")
CUTOUT_SIZE = 64
LATENT_DIM = 24
TRAIN_EPOCHS = 45
BATCH_SIZE = 32
LEARNING_RATE = 1.5e-3
SEED = 42
ASINH_SOFTENING = 14.0
MIN_MULTIBAND_SNR = 15.0
FIGURE_DPI = 180
TOP_MAP_COUNT = 12
TOP_DIAG_COUNT = 8

KNOWN_LANDMARKS: dict[str, SkyCoord] = {
    "NGC 7319 (24M Msun AGN)": SkyCoord("22h36m03.54s +33d58m32.6s"),
    "NGC 7318A": SkyCoord("22h35m56.75s +33d57m55.7s"),
    "NGC 7318B": SkyCoord("22h35m58.40s +33d57m57.3s"),
}


def set_deterministic_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_miri_fits(data_dir: Path) -> dict[str, Path]:
    """Ensure the three calibrated Stephan's Quintet MIRI Level 3 FITS files exist locally."""
    data_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for band_name, filename in BAND_FILENAMES.items():
        path = data_dir / filename
        if not path.is_file():
            print(f"Downloading {filename} from STScI AWS S3...")
            urlretrieve(S3_BASE_URL + filename, path)
        paths[band_name] = path
    return paths


def load_science_error_weight(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, fits.Header]:
    """Load memory-mapped SCI, ERR, and WHT extensions from a JWST Level 3 FITS file."""
    with fits.open(path, memmap=True) as hdul:
        sci = np.asarray(hdul["SCI"].data, dtype=np.float32)
        err = np.asarray(hdul["ERR"].data, dtype=np.float32)
        wht = np.asarray(hdul["WHT"].data, dtype=np.float32)
        header = hdul["SCI"].header.copy()
    sci = np.nan_to_num(sci, nan=0.0, posinf=0.0, neginf=0.0)
    err = np.nan_to_num(err, nan=0.0, posinf=0.0, neginf=0.0)
    wht = np.nan_to_num(wht, nan=0.0, posinf=0.0, neginf=0.0)
    return sci, err, wht, header


def crop_to_common_shape(arrays: list[np.ndarray]) -> list[np.ndarray]:
    """Crop a list of 2D mosaic arrays to their shared minimum (height, width)."""
    min_h = min(arr.shape[0] for arr in arrays)
    min_w = min(arr.shape[1] for arr in arrays)
    return [arr[:min_h, :min_w] for arr in arrays]


def estimate_sky_stats(band: np.ndarray, valid_mask: np.ndarray) -> tuple[float, float]:
    """Estimate robust sky median and MAD sigma over valid footprint pixels."""
    vals = band[valid_mask]
    median_val = float(np.median(vals))
    mad = float(np.median(np.abs(vals - median_val)))
    sigma = max(1.4826 * mad, 1e-6)
    return median_val, sigma


def build_detection_image(
    bands: dict[str, np.ndarray],
    sky_stats: dict[str, tuple[float, float]],
    valid_mask: np.ndarray,
) -> np.ndarray:
    """Build a stacked SNR white-light detection image across all 3 MIRI bands."""
    stacked = np.zeros_like(bands[BAND_ORDER[0]], dtype=np.float32)
    for name in BAND_ORDER:
        median_val, sigma = sky_stats[name]
        snr_band = np.where(valid_mask, np.maximum(bands[name] - median_val, 0.0) / sigma, 0.0)
        stacked += snr_band.astype(np.float32)
    return stacked


def preprocess_multiband_cutouts(
    cutouts: np.ndarray,
    band_sigmas: np.ndarray,
) -> np.ndarray:
    """Noise-suppressed joint asinh normalization of (N, 3, H, W) cutouts into [0, 1].

    Each channel is converted to signal-above-sky in units of its real sky RMS sigma,
    suppressing background static (< 1.5 sigma) so the autoencoder focuses on real
    astrophysical morphology and inter-band color rather than random photon noise.
    """
    clean = np.nan_to_num(cutouts.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
    # Subtract per-cutout per-channel robust local sky median and express in SNR units
    local_sky = np.percentile(clean, 25.0, axis=(2, 3), keepdims=True).astype(np.float32)
    sigmas = band_sigmas.reshape(1, 3, 1, 1).astype(np.float32)
    snr_cube = (clean - local_sky) / sigmas
    # Soft-threshold sub-1.5-sigma background static smoothly to zero
    signal = np.maximum(snr_cube - 1.5, 0.0)

    # Shared scale across all 3 channels per cutout preserves physical IR color ratios
    shared_scale = np.percentile(signal, 99.8, axis=(1, 2, 3), keepdims=True).astype(np.float32)
    shared_scale = np.maximum(shared_scale, 8.0)

    normalized = np.clip(signal / shared_scale, 0.0, 1.5)
    stretched = np.arcsinh(normalized * ASINH_SOFTENING) / math.asinh(ASINH_SOFTENING * 1.5)
    return np.clip(stretched, 0.0, 1.0).astype(np.float32)


def measure_multiband_aperture_photometry(
    bands: dict[str, np.ndarray],
    errs: dict[str, np.ndarray],
    coords: list[tuple[float, float]],
) -> dict[str, np.ndarray]:
    """Measure local-sky-subtracted aperture flux, SNR (via ERR HDU), and MIRI colors."""
    apertures = CircularAperture(coords, r=5.0)
    annuli = CircularAnnulus(coords, r_in=8.0, r_out=12.0)
    result: dict[str, np.ndarray] = {}

    for band_name in BAND_ORDER:
        phot = aperture_photometry(bands[band_name], [apertures, annuli], error=errs[band_name])
        bkg_mean = np.asarray(phot["aperture_sum_1"], dtype=np.float64) / annuli.area
        net_flux = np.asarray(phot["aperture_sum_0"], dtype=np.float64) - bkg_mean * apertures.area
        flux_err = np.maximum(np.asarray(phot["aperture_sum_err_0"], dtype=np.float64), 1e-6)
        snr = net_flux / flux_err
        result[band_name] = np.maximum(net_flux, 1e-4).astype(np.float32)
        result[f"snr_{band_name}"] = snr.astype(np.float32)

    result["color_7_10"] = (-2.5 * np.log10(result["F770W"] / result["F1000W"])).astype(np.float32)
    result["color_10_15"] = (-2.5 * np.log10(result["F1000W"] / result["F1500W"])).astype(
        np.float32
    )
    return result


class MultiBandCutoutAutoencoder(nn.Module):
    """Deep 4-stage 3-channel Convolutional Autoencoder for multi-band IR cutouts."""

    def __init__(self, in_channels: int = 3, latent_dim: int = LATENT_DIM) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.latent_dim = latent_dim

        self.encoder_conv = nn.Sequential(
            nn.Conv2d(in_channels, 24, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(6, 24),
            nn.LeakyReLU(0.2),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 48),
            nn.LeakyReLU(0.2),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 96),
            nn.LeakyReLU(0.2),
            nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.LeakyReLU(0.2),
        )
        self.encoder_fc = nn.Linear(128 * 4 * 4, latent_dim)

        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim, 128 * 4 * 4),
            nn.LeakyReLU(0.2),
        )
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(128, 96, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 96),
            nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(96, 48, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 48),
            nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(48, 24, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(6, 24),
            nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(24, in_channels, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            nn.init.kaiming_normal_(module.weight, a=0.2, nonlinearity="leaky_relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.encoder_conv(x)
        latent = self.encoder_fc(encoded.reshape(encoded.size(0), -1))
        decoded = self.decoder_fc(latent).reshape(x.size(0), 128, 4, 4)
        reconstruction = self.decoder_conv(decoded)
        return reconstruction, latent


def train_multiband_cae(
    normalized_cutouts: np.ndarray,
    device: torch.device,
) -> tuple[MultiBandCutoutAutoencoder, list[float]]:
    """Train the 3-channel CAE with AdamW, CosineAnnealingLR, and MSE loss."""
    set_deterministic_seed(SEED)
    model = MultiBandCutoutAutoencoder(in_channels=3, latent_dim=LATENT_DIM).to(device)
    dataset = TensorDataset(torch.from_numpy(normalized_cutouts))
    generator = torch.Generator().manual_seed(SEED)
    loader = DataLoader(
        dataset,
        batch_size=min(BATCH_SIZE, len(normalized_cutouts)),
        shuffle=True,
        generator=generator,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=TRAIN_EPOCHS)
    mse_fn = nn.MSELoss()

    losses: list[float] = []
    model.train()
    for _ in range(TRAIN_EPOCHS):
        running = 0.0
        for (batch_x,) in loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad(set_to_none=True)
            recon, _ = model(batch_x)
            loss = mse_fn(recon, batch_x)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running += loss.item() * batch_x.size(0)
        scheduler.step()
        losses.append(running / len(normalized_cutouts))

    model.eval()
    return model, losses


def standardize(values: np.ndarray) -> np.ndarray:
    """Compute safe z-scores."""
    std = float(np.std(values))
    if std <= 1e-12:
        return np.zeros_like(values, dtype=np.float32)
    return ((values - float(np.mean(values))) / std).astype(np.float32)


@torch.no_grad()
def score_multiband_anomalies(
    model: MultiBandCutoutAutoencoder,
    normalized_cutouts: np.ndarray,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Compute morphological, latent-manifold, and chromatic anomaly scores."""
    model.eval()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(normalized_cutouts)),
        batch_size=128,
        shuffle=False,
    )
    recons_list: list[np.ndarray] = []
    latents_list: list[np.ndarray] = []

    for (batch_x,) in loader:
        batch_x = batch_x.to(device)
        recon, latent = model(batch_x)
        recons_list.append(recon.detach().cpu().numpy().astype(np.float32))
        latents_list.append(latent.detach().cpu().numpy().astype(np.float32))

    recons = np.concatenate(recons_list, axis=0)
    embeddings = np.concatenate(latents_list, axis=0)

    sq_diff = (recons - normalized_cutouts) ** 2
    recon_mse = sq_diff.mean(axis=(1, 2, 3)).astype(np.float32)
    per_band_mse = sq_diff.mean(axis=(2, 3)).astype(np.float32)
    chromatic_residual = per_band_mse.max(axis=1).astype(np.float32)

    median_z = np.median(embeddings, axis=0, keepdims=True)
    latent_dist = np.linalg.norm(embeddings - median_z, axis=1).astype(np.float32)

    composite = (
        0.45 * standardize(recon_mse)
        + 0.35 * standardize(latent_dist)
        + 0.20 * standardize(chromatic_residual)
    ).astype(np.float32)
    ranked_indices = np.argsort(composite)[::-1].astype(np.int64)

    return {
        "reconstructions": recons,
        "embeddings": embeddings,
        "recon_mse": recon_mse,
        "latent_distance": latent_dist,
        "chromatic_residual": chromatic_residual,
        "anomaly_score": composite,
        "ranked_indices": ranked_indices,
    }


def compute_pca_2d(embeddings: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
    """Project high-dimensional latent vectors to 2D via exact SVD."""
    centered = embeddings - embeddings.mean(axis=0, keepdims=True)
    _, singular_vals, vt = np.linalg.svd(centered, full_matrices=False)
    coords_2d = centered @ vt[:2].T
    var = singular_vals**2
    explained = var / max(float(var.sum()), 1e-12)
    return coords_2d.astype(np.float32), (float(explained[0]), float(explained[1]))


def match_nearest_landmark(sky: SkyCoord) -> tuple[str, float]:
    """Find the closest known Stephan's Quintet galaxy and separation in arcseconds."""
    best_name = ""
    best_sep = float("inf")
    for name, ref_coord in KNOWN_LANDMARKS.items():
        sep_arcsec = float(sky.separation(ref_coord).to(u.arcsec).value)
        if sep_arcsec < best_sep:
            best_sep = sep_arcsec
            best_name = name
    return best_name, best_sep


def save_lupton_anomaly_map(
    bands_sky_sub: dict[str, np.ndarray],
    wcs: WCS,
    top_coords: list[tuple[float, float]],
    output_path: Path,
) -> None:
    """Save the full-resolution Stephan's Quintet Lupton RGB map with top anomalies."""
    rgb = compose_false_color_rgb(
        bands_sky_sub["F1500W"],
        bands_sky_sub["F1000W"],
        bands_sky_sub["F770W"],
        stretch=1.35,
        q=10.0,
    )

    fig, ax = plt.subplots(figsize=(9, 13), dpi=FIGURE_DPI)
    ax.imshow(rgb, origin="lower")

    for label, ref_sky in KNOWN_LANDMARKS.items():
        lx, ly = wcs.world_to_pixel(ref_sky)
        ax.plot(lx, ly, marker="+", color="white", markersize=11, markeredgewidth=1.3, alpha=0.9)
        ax.text(
            lx + 18,
            ly - 22,
            label,
            color="white",
            fontsize=8.5,
            fontweight="bold",
            bbox={"facecolor": "black", "alpha": 0.6, "edgecolor": "none", "pad": 2.0},
        )

    for rank, (x_pos, y_pos) in enumerate(top_coords, start=1):
        circle = Circle((x_pos, y_pos), radius=26, edgecolor="#00f5d4", facecolor="none", lw=1.6)
        ax.add_patch(circle)
        ax.text(
            x_pos + 30,
            y_pos + 8,
            f"#{rank}",
            color="#00f5d4",
            fontsize=8.5,
            fontweight="bold",
            bbox={"facecolor": "black", "alpha": 0.55, "edgecolor": "none", "pad": 1.2},
        )

    ax.set_title(
        "Stephan's Quintet (JWST MIRI: R=15µm, G=10µm, B=7.7µm)\n"
        "Top 12 High-S/N Multi-Band PyTorch CAE Anomalies",
        fontsize=11,
    )
    ax.set_xlabel("X (pixels)")
    ax.set_ylabel("Y (pixels)")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def save_multiband_diagnostics(
    normalized_cutouts: np.ndarray,
    reconstructions: np.ndarray,
    top_indices: np.ndarray,
    scores: dict[str, np.ndarray],
    photometry: dict[str, np.ndarray],
    sky_meta: list[tuple[float, float, str, float]],
    output_path: Path,
) -> None:
    """Save 4-column RGB + Reconstruction + Residual + 3-Band SED diagnostics for Top 8."""
    n_rows = min(TOP_DIAG_COUNT, len(top_indices))
    fig, axes = plt.subplots(n_rows, 4, figsize=(13.5, 2.35 * n_rows), dpi=FIGURE_DPI)
    col_titles = [
        "Original 3-Band IR RGB\n(R=15µm, G=10µm, B=7.7µm)",
        "PyTorch CAE Reconstruction\n(24D Bottleneck)",
        "Multi-Band Residual\n(|Original - Recon|)",
        "Mid-IR Flux SED Profile\n(7.7 -> 10.0 -> 15.0 µm)",
    ]

    for row_idx in range(n_rows):
        src_idx = int(top_indices[row_idx])
        orig_rgb = np.transpose(normalized_cutouts[src_idx], (1, 2, 0))
        recon_rgb = np.transpose(reconstructions[src_idx], (1, 2, 0))
        residual = np.abs(orig_rgb - recon_rgb).mean(axis=2)

        ra_deg, dec_deg, landmark, sep_arcsec = sky_meta[row_idx]
        score_val = float(scores["anomaly_score"][src_idx])

        ax_orig, ax_rec, ax_res, ax_sed = axes[row_idx]
        ax_orig.imshow(orig_rgb, origin="lower")
        ax_rec.imshow(recon_rgb, origin="lower")
        ax_res.imshow(residual, origin="lower", cmap="inferno", vmin=0.0, vmax=0.30)

        sed_fluxes = [
            float(photometry["F770W"][src_idx]),
            float(photometry["F1000W"][src_idx]),
            float(photometry["F1500W"][src_idx]),
        ]
        ax_sed.plot(
            BAND_WAVELENGTHS_UM,
            sed_fluxes,
            marker="o",
            color="#ff595e",
            linewidth=2.0,
            markersize=6,
        )
        ax_sed.fill_between(BAND_WAVELENGTHS_UM, 0, sed_fluxes, color="#ff595e", alpha=0.15)
        ax_sed.set_xticks(BAND_WAVELENGTHS_UM)
        ax_sed.set_xticklabels(["7.7", "10.0", "15.0"], fontsize=8)
        ax_sed.set_ylabel("Net Flux", fontsize=8)
        ax_sed.grid(True, linestyle="--", alpha=0.35)
        ax_sed.set_title(
            f'RA={ra_deg:.4f}°, Dec={dec_deg:.4f}°\n{sep_arcsec:.1f}" from {landmark}',
            fontsize=7.8,
        )

        ax_orig.set_ylabel(
            f"Rank #{row_idx + 1}\nscore={score_val:.2f}", fontsize=9, fontweight="bold"
        )
        for ax in (ax_orig, ax_rec, ax_res):
            ax.set_xticks([])
            ax.set_yticks([])

        if row_idx == 0:
            for ax, title in zip(axes[0], col_titles, strict=True):
                ax.set_title(title, fontsize=9.5, fontweight="bold")

    fig.suptitle(
        "Stephan's Quintet — Top 8 High-S/N Multi-Band PyTorch CAE Anomalies & Mid-IR SEDs",
        fontsize=12.5,
        y=1.005,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def save_latent_and_color_space(
    pca_2d: np.ndarray,
    explained_var: tuple[float, float],
    photometry: dict[str, np.ndarray],
    anomaly_scores: np.ndarray,
    top_indices: np.ndarray,
    output_path: Path,
) -> None:
    """Save side-by-side 2D Neural Latent Manifold and JWST MIRI Color-Color diagram."""
    fig, (ax_lat, ax_col) = plt.subplots(1, 2, figsize=(13.5, 5.8), dpi=FIGURE_DPI)

    ax_lat.scatter(
        pca_2d[:, 0],
        pca_2d[:, 1],
        c=anomaly_scores,
        cmap="plasma",
        s=26,
        alpha=0.82,
        edgecolors="none",
    )
    for rank, idx in enumerate(top_indices, start=1):
        i = int(idx)
        ax_lat.scatter(
            pca_2d[i, 0], pca_2d[i, 1], s=80, facecolors="none", edgecolors="#00f5d4", lw=1.6
        )
        ax_lat.text(
            pca_2d[i, 0] + 0.12, pca_2d[i, 1] + 0.08, f"#{rank}", fontsize=8, fontweight="bold"
        )
    ax_lat.set_title("PyTorch 24D Latent Space Manifold (2D PCA Projection)", fontsize=10.5)
    ax_lat.set_xlabel(f"Latent PC1 ({explained_var[0] * 100:.1f}% variance)")
    ax_lat.set_ylabel(f"Latent PC2 ({explained_var[1] * 100:.1f}% variance)")
    ax_lat.grid(True, linestyle="--", alpha=0.3)

    c_7_10 = np.clip(photometry["color_7_10"], -3.5, 3.5)
    c_10_15 = np.clip(photometry["color_10_15"], -3.5, 3.5)
    sc2 = ax_col.scatter(
        c_7_10,
        c_10_15,
        c=anomaly_scores,
        cmap="plasma",
        s=26,
        alpha=0.82,
        edgecolors="none",
    )
    for rank, idx in enumerate(top_indices, start=1):
        i = int(idx)
        ax_col.scatter(c_7_10[i], c_10_15[i], s=80, facecolors="none", edgecolors="#00f5d4", lw=1.6)
        ax_col.text(c_7_10[i] + 0.08, c_10_15[i] + 0.06, f"#{rank}", fontsize=8, fontweight="bold")
    ax_col.axhline(0.0, color="gray", linestyle=":", alpha=0.6)
    ax_col.axvline(0.0, color="gray", linestyle=":", alpha=0.6)
    ax_col.text(
        -3.2, -2.8, "7.7µm PAH\nShock / Starburst", fontsize=8, color="#3a86ff", fontweight="bold"
    )
    ax_col.text(
        1.1, 2.3, "Hot 15µm Dust\nAGN / Dusty Cores", fontsize=8, color="#ff006e", fontweight="bold"
    )
    ax_col.set_title("JWST MIRI Physical Color-Color Diagram (High-S/N Sources)", fontsize=10.5)
    ax_col.set_xlabel("[F770W - F1000W] (mag, redder ->)")
    ax_col.set_ylabel("[F1000W - F1500W] (mag, redder ->)")
    ax_col.grid(True, linestyle="--", alpha=0.3)

    cbar = fig.colorbar(sc2, ax=[ax_lat, ax_col], fraction=0.025, pad=0.02)
    cbar.set_label("Composite Multi-Band Anomaly Score (z)", fontsize=9)
    fig.suptitle(
        "Stephan's Quintet: Neural Latent Manifold vs. Mid-Infrared Astrophysics",
        fontsize=12.5,
        y=1.02,
    )
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def run_stephans_quintet_hunt() -> None:
    """Execute the end-to-end multi-band MIRI anomaly hunt on Stephan's Quintet."""
    t0 = time.perf_counter()
    device = get_device()
    print(f"Active compute device: {device}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fits_paths = ensure_miri_fits(DATA_DIR)

    # 1. Load SCI + ERR + WHT across all 3 MIRI bands and align shapes
    raw_sci: list[np.ndarray] = []
    raw_err: list[np.ndarray] = []
    raw_wht: list[np.ndarray] = []
    headers: dict[str, fits.Header] = {}

    for name in BAND_ORDER:
        sci, err, wht, hdr = load_science_error_weight(fits_paths[name])
        raw_sci.append(sci)
        raw_err.append(err)
        raw_wht.append(wht)
        headers[name] = hdr

    aligned_sci = crop_to_common_shape(raw_sci)
    aligned_err = crop_to_common_shape(raw_err)
    aligned_wht = crop_to_common_shape(raw_wht)
    sci_map = dict(zip(BAND_ORDER, aligned_sci, strict=True))
    err_map = dict(zip(BAND_ORDER, aligned_err, strict=True))
    wcs = WCS(headers["F770W"])

    # Strict 3-band exposure weight & non-zero ERR quality mask
    valid_mask = np.ones(aligned_sci[0].shape, dtype=bool)
    for wht, err in zip(aligned_wht, aligned_err, strict=True):
        pos = wht > 0.0
        wht_floor = 0.25 * float(np.median(wht[pos]))
        valid_mask &= (wht >= wht_floor) & (err > 0.0)

    sky_stats = {name: estimate_sky_stats(sci_map[name], valid_mask) for name in BAND_ORDER}
    band_sigmas = np.array([sky_stats[name][1] for name in BAND_ORDER], dtype=np.float32)
    sky_sub_map = {
        name: np.where(valid_mask, np.maximum(sci_map[name] - sky_stats[name][0], 0.0), 0.0).astype(
            np.float32
        )
        for name in BAND_ORDER
    }

    print(
        f"Aligned 3-band MIRI mosaic shape: {aligned_sci[0].shape} | "
        f"valid 3-band high-WHT pixels: {valid_mask.mean() * 100:.1f}%"
    )

    # 2. Multi-band white-light source detection
    detection_img = build_detection_image(sci_map, sky_stats, valid_mask)
    catalog = detect_astronomical_sources(detection_img, fwhm=3.5, threshold_sigma=5.0)
    all_coords = [(float(row["xcentroid"]), float(row["ycentroid"])) for row in catalog]

    # 3. Extract 3-band cutouts + WHT quality mask cutouts
    wht_cutouts = extract_cutouts(
        valid_mask.astype(np.float32), coords=all_coords, size=CUTOUT_SIZE
    )
    band_cutouts = [
        extract_cutouts(sci_map[name], coords=all_coords, size=CUTOUT_SIZE) for name in BAND_ORDER
    ]
    stacked_cutouts = np.stack(band_cutouts, axis=1)  # (N, 3, 64, 64)

    # 4. Calibrated ERR-based aperture photometry & strict high-S/N scientific filter
    all_phot = measure_multiband_aperture_photometry(sky_sub_map, err_map, all_coords)
    snr_stack = np.stack([all_phot[f"snr_{name}"] for name in BAND_ORDER], axis=1)
    max_snr = snr_stack.max(axis=1)
    bands_above_5 = (snr_stack >= 5.0).sum(axis=1)

    wht_ok = wht_cutouts.mean(axis=(1, 2)) >= 0.998
    snr_ok = (max_snr >= MIN_MULTIBAND_SNR) & (bands_above_5 >= 2)
    keep_indices = np.flatnonzero(wht_ok & snr_ok)

    cutouts_3band = stacked_cutouts[keep_indices]
    coords = [all_coords[int(i)] for i in keep_indices]
    photometry = {k: v[keep_indices] for k, v in all_phot.items()}
    print(
        f"Detected {len(catalog)} multi-band sources -> {len(cutouts_3band)} high-S/N "
        f"(>= {MIN_MULTIBAND_SNR:.0f} sigma, >=99.8% valid WHT) interior cutouts"
    )

    # 5. Noise-suppressed 3-channel preprocessing & PyTorch CAE training on GPU
    normalized = preprocess_multiband_cutouts(cutouts_3band, band_sigmas)
    t_train = time.perf_counter()
    model, loss_history = train_multiband_cae(normalized, device=device)
    train_sec = time.perf_counter() - t_train
    print(
        f"Trained 3-channel MultiBandCutoutAutoencoder ({TRAIN_EPOCHS} epochs, "
        f"latent_dim={LATENT_DIM}) in {train_sec:.2f}s on {device}: "
        f"loss {loss_history[0]:.5f} -> {loss_history[-1]:.5f}"
    )

    # 6. Score anomalies, project 24D latent space, cross-match WCS landmarks
    scores = score_multiband_anomalies(model, normalized, device=device)
    pca_2d, explained_var = compute_pca_2d(scores["embeddings"])

    # Spatial Non-Maximum Suppression (min 72 px separation) to avoid duplicate overlapping knots
    selected: list[int] = []
    for raw_idx in scores["ranked_indices"]:
        cand = int(raw_idx)
        cx, cy = coords[cand]
        if all(math.hypot(cx - coords[s][0], cy - coords[s][1]) >= 72.0 for s in selected):
            selected.append(cand)
            if len(selected) >= TOP_MAP_COUNT:
                break
    top_map_idx = np.array(selected, dtype=np.int64)
    top_coords = [coords[int(i)] for i in top_map_idx]

    sky_meta: list[tuple[float, float, str, float]] = []
    print("\nTop 12 High-S/N Multi-Band Anomalies in Stephan's Quintet:")
    for rank, idx in enumerate(top_map_idx, start=1):
        i = int(idx)
        x_pos, y_pos = coords[i]
        sky = wcs.pixel_to_world(x_pos, y_pos)
        ra_deg, dec_deg = float(sky.ra.deg), float(sky.dec.deg)
        landmark, sep_arcsec = match_nearest_landmark(sky)
        sky_meta.append((ra_deg, dec_deg, landmark, sep_arcsec))
        c710 = photometry["color_7_10"][i]
        c1015 = photometry["color_10_15"][i]
        peak_snr = float(max(photometry[f"snr_{b}"][i] for b in BAND_ORDER))
        print(
            f"  Rank #{rank:2d}: (x={x_pos:6.1f}, y={y_pos:6.1f}) | "
            f"RA={ra_deg:.5f}°, Dec={dec_deg:.5f}° | "
            f"score={scores['anomaly_score'][i]:5.2f} | maxSNR={peak_snr:6.1f} | "
            f"[7.7-10]={c710:+.2f}, [10-15]={c1015:+.2f} | "
            f'{sep_arcsec:5.1f}" from {landmark}'
        )

    # 7. Save all 3 publication-grade figures
    map_path = OUTPUT_DIR / "stephans_quintet_lupton_anomalies_map.png"
    save_lupton_anomaly_map(sky_sub_map, wcs, top_coords, map_path)

    diag_path = OUTPUT_DIR / "stephans_quintet_multiband_diagnostics.png"
    save_multiband_diagnostics(
        normalized,
        scores["reconstructions"],
        top_map_idx[:TOP_DIAG_COUNT],
        scores,
        photometry,
        sky_meta[:TOP_DIAG_COUNT],
        diag_path,
    )

    space_path = OUTPUT_DIR / "stephans_quintet_latent_and_color_space.png"
    save_latent_and_color_space(
        pca_2d,
        explained_var,
        photometry,
        scores["anomaly_score"],
        top_map_idx,
        space_path,
    )

    total_sec = time.perf_counter() - t0
    print(f"\nSaved 3 publication figures in {total_sec:.2f}s total:")
    print(f"  1. {map_path}")
    print(f"  2. {diag_path}")
    print(f"  3. {space_path}")


if __name__ == "__main__":
    run_stephans_quintet_hunt()
