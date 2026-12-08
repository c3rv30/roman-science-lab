"""Deep-field morphological anomaly hunt on NASA JWST's SMACS 0723 (Webb's First Deep Field).

Runs the full ``roman_lab`` pipeline on the calibrated Level 3 NIRCam F356W mosaic
(3.56 micrometers, ~4.6 billion light-years to the lensing galaxy cluster) using GPU
acceleration (MPS / CUDA):
1. Memory-mapped FITS ingestion (``load_fits_band``) + WCS sky coordinate lookup
2. 2D background subtraction & photometric source catalog (``detect_astronomical_sources``)
3. Interior cutout extraction (``extract_cutouts``) filtering sensor footprint edges
4. Self-supervised PyTorch ``CutoutAutoencoder`` training & anomaly ranking
5. Annotated deep-field map marking the top anomalous galaxies/lensing arcs + 4x4 gallery
"""

from pathlib import Path
from urllib.request import urlretrieve

import matplotlib
import numpy as np
import torch
from astropy.wcs import WCS

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Circle

from roman_lab import (
    detect_astronomical_sources,
    extract_cutouts,
    get_device,
    load_fits_band,
    normalize_band_gpu,
    preprocess_cutouts,
    score_cutout_anomalies,
    train_cutout_autoencoder,
)

F356W_URL = (
    "https://stpubdata.s3.amazonaws.com/jwst/public/jw02736/L3/t/o001/"
    "jw02736-o001_t001_nircam_clear-f356w_i2d.fits"
)
F356W_PATH = Path("data/smacs0723/jw02736_nircam_f356w_i2d.fits")
OUTPUT_DIR = Path("outputs")
CUTOUT_SIZE = 64
MAX_SOURCES = 800
LATENT_DIM = 16
TRAIN_EPOCHS = 25
BATCH_SIZE = 64
TOP_GALLERY = 16
FIGURE_DPI = 180


def ensure_smacs_fits(path: Path) -> Path:
    """Ensure the calibrated SMACS 0723 NIRCam F356W mosaic exists locally."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        print(f"Downloading {path.name} from STScI AWS S3...")
        urlretrieve(F356W_URL, path)
    return path


def subtract_sky_pedestal(band: np.ndarray, percentile: float = 25.0) -> np.ndarray:
    """Subtract the sky floor estimated over positive valid detector footprint pixels."""
    valid_mask = band > 0.0
    if not np.any(valid_mask):
        return band
    sky_floor = float(np.percentile(band[valid_mask], percentile))
    return np.where(valid_mask, np.maximum(band - sky_floor, 0.0), 0.0).astype(np.float32)


def save_annotated_deep_field(
    band: np.ndarray,
    top_coords: list[tuple[float, float]],
    device: torch.device,
    output_path: Path,
) -> None:
    """Save the SMACS 0723 Deep Field map with numbered circles on the top anomalies."""
    sky_sub = subtract_sky_pedestal(band)
    stretched = normalize_band_gpu(sky_sub, low_pct=2.0, high_pct=99.6, device=device)

    fig, ax = plt.subplots(figsize=(10, 10), dpi=FIGURE_DPI)
    ax.imshow(stretched, origin="lower", cmap="magma")
    for rank, (x_pos, y_pos) in enumerate(top_coords, start=1):
        circle = Circle((x_pos, y_pos), radius=48, edgecolor="#00f5d4", facecolor="none", lw=1.4)
        ax.add_patch(circle)
        ax.text(
            x_pos + 56,
            y_pos + 18,
            f"#{rank}",
            color="#00f5d4",
            fontsize=8,
            fontweight="bold",
        )
    ax.set_title(
        "Webb's First Deep Field (SMACS 0723, NIRCam F356W) — Top 16 PyTorch CAE Anomalies",
        fontsize=11,
    )
    ax.set_xlabel("X (pixels)")
    ax.set_ylabel("Y (pixels)")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def save_top_anomaly_grid(
    cutouts: np.ndarray,
    scores: np.ndarray,
    sky_labels: list[str],
    output_path: Path,
) -> None:
    """Save a 4x4 grid of the 16 most morphologically anomalous deep-field objects."""
    preprocessed = preprocess_cutouts(cutouts)
    fig, axes = plt.subplots(4, 4, figsize=(11, 11), dpi=FIGURE_DPI)
    for idx, ax in enumerate(axes.flat):
        if idx < len(preprocessed):
            ax.imshow(preprocessed[idx], origin="lower", cmap="inferno", vmin=0.0, vmax=1.0)
            ax.set_title(f"#{idx + 1} | score={scores[idx]:.2f}\n{sky_labels[idx]}", fontsize=8)
        ax.axis("off")
    fig.suptitle(
        "Top 16 Morphologically Rare Objects in SMACS 0723 Deep Field (PyTorch CAE)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def run_deep_field_hunt() -> None:
    """Execute the unsupervised PyTorch anomaly hunt on SMACS 0723 Deep Field."""
    device = get_device()
    print(f"Active compute device: {device}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fits_path = ensure_smacs_fits(F356W_PATH)
    band, header = load_fits_band(fits_path)
    wcs = WCS(header)
    print(f"Loaded SMACS 0723 F356W mosaic: shape={band.shape}, dtype={band.dtype}")

    catalog = detect_astronomical_sources(band, fwhm=3.0, threshold_sigma=5.0)
    all_coords = [(float(row["xcentroid"]), float(row["ycentroid"])) for row in catalog]
    all_cutouts = extract_cutouts(band, coords=all_coords, size=CUTOUT_SIZE)

    interior_mask = (all_cutouts > 0.0).mean(axis=(1, 2)) >= 0.99
    interior_indices = np.flatnonzero(interior_mask)[:MAX_SOURCES]
    cutouts = all_cutouts[interior_indices]
    coords = [all_coords[int(i)] for i in interior_indices]
    print(
        f"Detected {len(catalog)} deep-field sources ({int(interior_mask.sum())} interior); "
        f"training CutoutAutoencoder on {len(cutouts)} cutouts of shape {cutouts.shape[1:]}..."
    )

    model, loss_history = train_cutout_autoencoder(
        cutouts,
        latent_dim=LATENT_DIM,
        epochs=TRAIN_EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=1e-3,
        seed=42,
        device=device,
    )
    print(
        f"Training complete: initial MSE={loss_history[0]:.5f} -> final MSE={loss_history[-1]:.5f}"
    )

    scores = score_cutout_anomalies(model, cutouts, device=device)
    top_idx = scores["ranked_indices"][:TOP_GALLERY]
    top_coords = [coords[int(i)] for i in top_idx]
    top_scores = scores["anomaly_score"][top_idx]

    sky_labels: list[str] = []
    print("Top 16 morphologically anomalous objects in SMACS 0723 (with ICRS sky coords):")
    for rank, idx in enumerate(top_idx, start=1):
        i = int(idx)
        x_pos, y_pos = coords[i]
        sky = wcs.pixel_to_world(x_pos, y_pos)
        ra_deg = float(sky.ra.deg)
        dec_deg = float(sky.dec.deg)
        sky_labels.append(f"RA={ra_deg:.4f}, Dec={dec_deg:.4f}")
        print(
            f"  Rank #{rank:2d}: (x={x_pos:6.1f}, y={y_pos:6.1f}) | "
            f"RA={ra_deg:.5f} deg, Dec={dec_deg:.5f} deg | "
            f"score={scores['anomaly_score'][i]:.2f}"
        )

    map_path = OUTPUT_DIR / "smacs0723_deep_field_anomalies_map.png"
    save_annotated_deep_field(band, top_coords, device=device, output_path=map_path)
    print(f"Saved annotated deep-field map: {map_path}")

    grid_path = OUTPUT_DIR / "smacs0723_top16_anomalies_grid.png"
    save_top_anomaly_grid(cutouts[top_idx], top_scores, sky_labels, output_path=grid_path)
    print(f"Saved top-16 anomaly gallery: {grid_path}")


if __name__ == "__main__":
    run_deep_field_hunt()
