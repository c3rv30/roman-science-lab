"""First-light end-to-end demo processing real calibrated NASA FITS data on GPU.

Downloads or reuses three co-aligned Level 3 calibrated infrared FITS mosaics
(JWST MIRI observations of NGC 3132, the Southern Ring Nebula, hosted publicly
on STScI's AWS S3 bucket ``stpubdata``) and runs the full ``roman_lab`` pipeline:
1. Memory-mapped FITS loading (``load_fits_band``)
2. GPU-accelerated ``asinh`` normalization (``normalize_band_gpu``)
3. Three-filter Lupton infrared false-color RGB composition (``compose_false_color_rgb``)
4. 2D sky background subtraction, source detection, and 4x4 cutout gallery
   (``detect_astronomical_sources`` + ``extract_cutouts``)
"""

from pathlib import Path
from urllib.request import urlretrieve

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from roman_lab import (
    compose_false_color_rgb,
    detect_astronomical_sources,
    extract_cutouts,
    get_device,
    load_fits_band,
    normalize_band_gpu,
)

STPUBDATA_BASE_URL = "https://stpubdata.s3.amazonaws.com/jwst/public/jw02733/L3/t/o002"
DEMO_BANDS: dict[str, tuple[str, str]] = {
    "red": (
        "jw02733_miri_f1800w_i2d.fits",
        f"{STPUBDATA_BASE_URL}/jw02733-o002_t001_miri_f1800w_i2d.fits",
    ),
    "green": (
        "jw02733_miri_f1280w_i2d.fits",
        f"{STPUBDATA_BASE_URL}/jw02733-o002_t001_miri_f1280w_i2d.fits",
    ),
    "blue": (
        "jw02733_miri_f770w_i2d.fits",
        f"{STPUBDATA_BASE_URL}/jw02733-o002_t001_miri_f770w_i2d.fits",
    ),
}
DATA_DIR = Path("data/first_light")
OUTPUT_DIR = Path("outputs")
GALLERY_ROWS = 4
GALLERY_COLS = 4
CUTOUT_SIZE = 64
FIGURE_DPI = 180


def crop_to_common_shape(*bands: np.ndarray) -> tuple[np.ndarray, ...]:
    """Crop co-aligned 2D mosaics to their shared minimum ``(height, width)``."""
    min_height = min(band.shape[0] for band in bands)
    min_width = min(band.shape[1] for band in bands)
    return tuple(band[:min_height, :min_width] for band in bands)


def subtract_sky_pedestal(band: np.ndarray, percentile: float = 20.0) -> np.ndarray:
    """Subtract the sky floor estimated over non-zero detector footprint pixels."""
    valid_mask = band > 0.0
    if not np.any(valid_mask):
        return band
    sky_floor = float(np.percentile(band[valid_mask], percentile))
    return np.where(valid_mask, np.maximum(band - sky_floor, 0.0), 0.0).astype(np.float32)


def ensure_demo_fits(data_dir: Path) -> dict[str, Path]:
    """Ensure the three calibrated MIRI FITS mosaics exist locally."""
    data_dir.mkdir(parents=True, exist_ok=True)
    local_paths: dict[str, Path] = {}
    for channel, (filename, url) in DEMO_BANDS.items():
        target = data_dir / filename
        if not target.is_file():
            print(f"Downloading {filename} from STScI AWS S3...")
            urlretrieve(url, target)
        local_paths[channel] = target
    return local_paths


def save_single_band_figure(normalized: np.ndarray, output_path: Path) -> None:
    """Save a publication-style single-band GPU-normalized visualization."""
    fig, ax = plt.subplots(figsize=(8, 8), dpi=FIGURE_DPI)
    im = ax.imshow(normalized, origin="lower", cmap="magma")
    ax.set_title("NGC 3132 (Southern Ring Nebula) — F770W GPU asinh Stretch", fontsize=12)
    ax.set_xlabel("X (pixels)")
    ax.set_ylabel("Y (pixels)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Normalized asinh flux [0, 1]")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def save_lupton_rgb_figure(rgb_image: np.ndarray, output_path: Path) -> None:
    """Save the 3-filter Lupton infrared false-color composite."""
    fig, ax = plt.subplots(figsize=(8, 8), dpi=FIGURE_DPI)
    ax.imshow(rgb_image, origin="lower")
    ax.set_title(
        "NGC 3132 — Lupton Infrared False-Color RGB (R=F1800W, G=F1280W, B=F770W)",
        fontsize=11,
    )
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def save_cutout_gallery(
    cutouts: np.ndarray,
    magnitudes: list[float],
    output_path: Path,
) -> None:
    """Save a 4x4 cutout gallery of the brightest detected astronomical sources."""
    fig, axes = plt.subplots(GALLERY_ROWS, GALLERY_COLS, figsize=(10, 10), dpi=FIGURE_DPI)
    for idx, ax in enumerate(axes.flat):
        if idx < len(cutouts):
            chip = normalize_band_gpu(cutouts[idx])
            ax.imshow(chip, origin="lower", cmap="inferno")
            ax.set_title(f"#{idx + 1} | mag={magnitudes[idx]:.2f}", fontsize=9)
        ax.axis("off")
    fig.suptitle(
        "Top 16 Detected Sources in NGC 3132 Field (F770W, 64x64 Cutouts)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def run_first_light() -> None:
    """Execute the full end-to-end first-light experiment on real NASA FITS data."""
    device = get_device()
    print(f"Active compute device: {device}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fits_paths = ensure_demo_fits(DATA_DIR)

    red_band, red_hdr = load_fits_band(fits_paths["red"])
    green_band, _ = load_fits_band(fits_paths["green"])
    blue_band, blue_hdr = load_fits_band(fits_paths["blue"])
    target_name = blue_hdr.get("TARGNAME", red_hdr.get("TARGNAME", "NGC 3132"))
    print(
        f"Loaded calibrated L3 mosaics: R={red_band.shape}, G={green_band.shape}, "
        f"B={blue_band.shape}, target={target_name}"
    )

    blue_sky_sub = subtract_sky_pedestal(blue_band)
    blue_stretched = normalize_band_gpu(blue_sky_sub, low_pct=5.0, high_pct=99.7, device=device)
    single_band_path = OUTPUT_DIR / "first_light_single_band_f770w.png"
    save_single_band_figure(blue_stretched, single_band_path)
    print(f"Saved single-band figure: {single_band_path}")

    red_crop, green_crop, blue_crop = crop_to_common_shape(
        subtract_sky_pedestal(red_band),
        subtract_sky_pedestal(green_band),
        blue_sky_sub,
    )
    rgb_image = compose_false_color_rgb(
        red_crop,
        green_crop,
        blue_crop,
        stretch=0.45,
        q=8.0,
        device=device,
    )
    rgb_path = OUTPUT_DIR / "first_light_ngc3132_lupton_rgb.png"
    save_lupton_rgb_figure(rgb_image, rgb_path)
    print(f"Saved Lupton RGB figure: {rgb_path} (shape={rgb_image.shape}, dtype={rgb_image.dtype})")

    catalog = detect_astronomical_sources(blue_band, fwhm=3.5, threshold_sigma=5.0)
    print(f"Detected {len(catalog)} astronomical sources above 5-sigma in F770W.")

    top_count = GALLERY_ROWS * GALLERY_COLS
    top_sources = catalog[:top_count]
    coords = [(float(row["xcentroid"]), float(row["ycentroid"])) for row in top_sources]
    magnitudes = [float(row["mag"]) for row in top_sources]

    cutouts = extract_cutouts(blue_band, coords=coords, size=CUTOUT_SIZE)
    print(f"Extracted PyTorch-ready cutout batch: shape={cutouts.shape}, dtype={cutouts.dtype}")

    gallery_path = OUTPUT_DIR / "first_light_cutout_gallery_4x4.png"
    save_cutout_gallery(cutouts, magnitudes, gallery_path)
    print(f"Saved 4x4 cutout gallery: {gallery_path}")


if __name__ == "__main__":
    run_first_light()
