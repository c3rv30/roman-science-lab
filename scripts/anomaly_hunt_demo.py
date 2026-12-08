"""Real-data morphological anomaly hunt on NGC 3132 using PyTorch Convolutional Autoencoder.

Loads the calibrated NASA JWST MIRI F770W Level 3 mosaic of NGC 3132 (Southern Ring
Nebula), detects astronomical sources with ``detect_astronomical_sources``, extracts
``64x64`` cutouts, trains a self-supervised ``CutoutAutoencoder`` on GPU (MPS/CUDA) or CPU,
and ranks the most morphologically unusual sources (nebular structures, diffraction
artifacts, extended background galaxies) by composite reconstruction + latent distance score.
"""

from pathlib import Path
from urllib.request import urlretrieve

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from roman_lab import (
    detect_astronomical_sources,
    extract_cutouts,
    get_device,
    load_fits_band,
    preprocess_cutouts,
    score_cutout_anomalies,
    train_cutout_autoencoder,
)

F770W_URL = (
    "https://stpubdata.s3.amazonaws.com/jwst/public/jw02733/L3/t/o002/"
    "jw02733-o002_t001_miri_f770w_i2d.fits"
)
F770W_PATH = Path("data/first_light/jw02733_miri_f770w_i2d.fits")
OUTPUT_DIR = Path("outputs")
CUTOUT_SIZE = 64
MAX_SOURCES = 400
LATENT_DIM = 16
TRAIN_EPOCHS = 25
BATCH_SIZE = 32
TOP_ANOMALIES = 8
FIGURE_DPI = 180


def ensure_f770w_fits(path: Path) -> Path:
    """Ensure the calibrated NGC 3132 F770W FITS mosaic exists locally."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        print(f"Downloading {path.name} from STScI AWS S3...")
        urlretrieve(F770W_URL, path)
    return path


def save_loss_curve(loss_history: list[float], output_path: Path) -> None:
    """Save the autoencoder MSE reconstruction loss curve across epochs."""
    epochs = np.arange(1, len(loss_history) + 1)
    fig, ax = plt.subplots(figsize=(7, 4), dpi=FIGURE_DPI)
    ax.plot(epochs, loss_history, marker="o", linewidth=2.0, color="#6c2bd9")
    ax.set_title("NGC 3132 CutoutAutoencoder Training Curve (MSE)", fontsize=11)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean Squared Error (unit-scaled asinh flux)")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def save_anomaly_comparison_gallery(
    originals: np.ndarray,
    reconstructions: np.ndarray,
    scores: np.ndarray,
    coords: list[tuple[float, float]],
    output_path: Path,
) -> None:
    """Save a paired gallery comparing the top anomalous cutouts against reconstructions."""
    count = len(originals)
    fig, axes = plt.subplots(count, 3, figsize=(9, 2.4 * count), dpi=FIGURE_DPI)
    if count == 1:
        axes = np.expand_dims(axes, axis=0)

    for idx in range(count):
        orig = originals[idx]
        recon = reconstructions[idx]
        residual = np.abs(orig - recon)
        x_pos, y_pos = coords[idx]

        axes[idx, 0].imshow(orig, origin="lower", cmap="inferno", vmin=0.0, vmax=1.0)
        axes[idx, 0].set_title(
            f"Rank #{idx + 1} Original (score={scores[idx]:.2f})\n(x={x_pos:.0f}, y={y_pos:.0f})",
            fontsize=8.5,
        )
        axes[idx, 1].imshow(recon, origin="lower", cmap="inferno", vmin=0.0, vmax=1.0)
        axes[idx, 1].set_title("CAE Reconstruction", fontsize=8.5)

        axes[idx, 2].imshow(residual, origin="lower", cmap="magma")
        axes[idx, 2].set_title("Abs Residual |x - x_hat|", fontsize=8.5)

        for col in range(3):
            axes[idx, col].axis("off")

    fig.suptitle(
        "Top Morphologically Anomalous Sources in NGC 3132 (PyTorch CAE on GPU)",
        fontsize=12,
        y=1.005,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def run_anomaly_hunt() -> None:
    """Run end-to-end morphological anomaly detection on real NGC 3132 cutouts."""
    device = get_device()
    print(f"Active compute device: {device}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fits_path = ensure_f770w_fits(F770W_PATH)
    band, _ = load_fits_band(fits_path)

    catalog = detect_astronomical_sources(band, fwhm=3.5, threshold_sigma=5.0)
    all_coords = [(float(row["xcentroid"]), float(row["ycentroid"])) for row in catalog]
    all_cutouts = extract_cutouts(band, coords=all_coords, size=CUTOUT_SIZE)

    interior_mask = (all_cutouts > 0.0).mean(axis=(1, 2)) >= 0.98
    interior_indices = np.flatnonzero(interior_mask)[:MAX_SOURCES]
    cutouts = all_cutouts[interior_indices]
    coords = [all_coords[int(i)] for i in interior_indices]
    print(
        f"Detected {len(catalog)} sources ({int(interior_mask.sum())} interior); "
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

    loss_path = OUTPUT_DIR / "anomaly_hunt_loss_curve.png"
    save_loss_curve(loss_history, loss_path)
    print(f"Saved training loss curve: {loss_path}")

    scores = score_cutout_anomalies(model, cutouts, device=device)
    top_indices = scores["ranked_indices"][:TOP_ANOMALIES]

    preprocessed = preprocess_cutouts(cutouts[top_indices])
    tensor_top = torch.from_numpy(preprocessed).unsqueeze(1).to(device)
    with torch.no_grad():
        recon_top, _ = model(tensor_top)
    recon_np = recon_top.squeeze(1).detach().cpu().numpy()

    top_scores = scores["anomaly_score"][top_indices]
    top_coords = [coords[int(i)] for i in top_indices]
    for rank, idx in enumerate(top_indices, start=1):
        i = int(idx)
        print(
            f"  Rank #{rank}: idx={i:3d} (x={coords[i][0]:6.1f}, y={coords[i][1]:6.1f}) "
            f"| score={scores['anomaly_score'][i]:.2f} "
            f"(mse={scores['reconstruction_error'][i]:.4f}, "
            f"latent_dist={scores['latent_distance'][i]:.2f})"
        )

    gallery_path = OUTPUT_DIR / "anomaly_hunt_ngc3132_top_anomalies.png"
    save_anomaly_comparison_gallery(
        originals=preprocessed,
        reconstructions=recon_np,
        scores=top_scores,
        coords=top_coords,
        output_path=gallery_path,
    )
    print(f"Saved anomaly comparison gallery: {gallery_path}")


if __name__ == "__main__":
    run_anomaly_hunt()
