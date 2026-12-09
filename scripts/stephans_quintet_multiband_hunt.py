"""Multi-band 3-channel PyTorch CAE anomaly hunt on NASA JWST Stephan's Quintet (MIRI).

Uses the promoted ``roman_lab.multiband_detector`` and ``roman_lab.catalog_matcher``
APIs on three calibrated Level 3 NASA JWST MIRI mosaics (F1500W, F1000W, F770W).
"""

from __future__ import annotations

import time
from pathlib import Path
from urllib.request import urlretrieve

import astropy.units as u
import matplotlib
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Circle

from roman_lab import (
    align_multiband_arrays,
    compose_false_color_rgb,
    detect_astronomical_sources,
    extract_cutouts,
    get_device,
    measure_multiband_photometry,
    pixels_to_sky_coords,
    preprocess_multiband_cutouts,
    project_latent_pca_2d,
    score_multiband_anomalies,
    select_spatially_distinct_indices,
    train_multiband_autoencoder,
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
MIN_MULTIBAND_SNR = 15.0
NMS_SEPARATION_PX = 72.0
FIGURE_DPI = 180
TOP_MAP_COUNT = 12
TOP_DIAG_COUNT = 8

KNOWN_LANDMARKS: dict[str, SkyCoord] = {
    "NGC 7319 (24M Msun AGN)": SkyCoord("22h36m03.54s +33d58m32.6s"),
    "NGC 7318A": SkyCoord("22h35m56.75s +33d57m55.7s"),
    "NGC 7318B": SkyCoord("22h35m58.40s +33d57m57.3s"),
}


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
    return (
        np.nan_to_num(sci, nan=0.0, posinf=0.0, neginf=0.0),
        np.nan_to_num(err, nan=0.0, posinf=0.0, neginf=0.0),
        np.nan_to_num(wht, nan=0.0, posinf=0.0, neginf=0.0),
        header,
    )


def estimate_sky_stats(band: np.ndarray, valid_mask: np.ndarray) -> tuple[float, float]:
    """Estimate robust sky median and MAD sigma over valid footprint pixels."""
    vals = band[valid_mask]
    median_val = float(np.median(vals))
    mad = float(np.median(np.abs(vals - median_val)))
    return median_val, max(1.4826 * mad, 1e-6)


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


def match_nearest_landmark(ra_deg: float, dec_deg: float) -> tuple[str, float]:
    """Find the closest known Stephan's Quintet galaxy and separation in arcseconds."""
    sky = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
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

    c_7_10 = np.clip(-2.5 * np.log10(photometry["F770W"] / photometry["F1000W"]), -3.5, 3.5)
    c_10_15 = np.clip(-2.5 * np.log10(photometry["F1000W"] / photometry["F1500W"]), -3.5, 3.5)
    sc2 = ax_col.scatter(
        c_7_10, c_10_15, c=anomaly_scores, cmap="plasma", s=26, alpha=0.82, edgecolors="none"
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

    raw_sci, raw_err, raw_wht = [], [], []
    headers: dict[str, fits.Header] = {}
    for name in BAND_ORDER:
        sci, err, wht, hdr = load_science_error_weight(fits_paths[name])
        raw_sci.append(sci)
        raw_err.append(err)
        raw_wht.append(wht)
        headers[name] = hdr

    aligned_sci = align_multiband_arrays(raw_sci)
    aligned_err = align_multiband_arrays(raw_err)
    aligned_wht = align_multiband_arrays(raw_wht)
    sci_map = dict(zip(BAND_ORDER, aligned_sci, strict=True))
    err_map = dict(zip(BAND_ORDER, aligned_err, strict=True))
    wcs = WCS(headers["F770W"])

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

    detection_img = build_detection_image(sci_map, sky_stats, valid_mask)
    catalog = detect_astronomical_sources(detection_img, fwhm=3.5, threshold_sigma=5.0)
    all_coords = [(float(row["xcentroid"]), float(row["ycentroid"])) for row in catalog]

    wht_cutouts = extract_cutouts(
        valid_mask.astype(np.float32), coords=all_coords, size=CUTOUT_SIZE
    )
    stacked_cutouts = np.stack(
        [
            extract_cutouts(sci_map[name], coords=all_coords, size=CUTOUT_SIZE)
            for name in BAND_ORDER
        ],
        axis=1,
    )

    all_phot = measure_multiband_photometry(sky_sub_map, all_coords, errors=err_map)
    snr_stack = np.stack([all_phot[f"snr_{name}"] for name in BAND_ORDER], axis=1)
    keep_indices = np.flatnonzero(
        (wht_cutouts.mean(axis=(1, 2)) >= 0.998)
        & (snr_stack.max(axis=1) >= MIN_MULTIBAND_SNR)
        & ((snr_stack >= 5.0).sum(axis=1) >= 2)
    )

    cutouts_3band = stacked_cutouts[keep_indices]
    coords = [all_coords[int(i)] for i in keep_indices]
    photometry = {k: v[keep_indices] for k, v in all_phot.items()}

    normalized = preprocess_multiband_cutouts(cutouts_3band, band_sigmas=band_sigmas)
    model, loss_history = train_multiband_autoencoder(
        normalized, latent_dim=LATENT_DIM, epochs=TRAIN_EPOCHS, device=device
    )
    scores = score_multiband_anomalies(model, normalized, device=device)
    pca_2d, explained_var = project_latent_pca_2d(scores["embeddings"])
    top_map_idx = select_spatially_distinct_indices(
        scores["ranked_indices"],
        coords,
        max_count=TOP_MAP_COUNT,
        min_separation_px=NMS_SEPARATION_PX,
    )
    top_coords = [coords[int(i)] for i in top_map_idx]
    top_sky = pixels_to_sky_coords(top_coords, headers["F770W"])

    sky_meta = [(ra, dec, *match_nearest_landmark(ra, dec)) for ra, dec in top_sky]
    print(
        f"Finished Stephan's Quintet hunt on {device} in {time.perf_counter() - t0:.2f}s "
        f"(loss {loss_history[0]:.5f} -> {loss_history[-1]:.5f}, {len(cutouts_3band)} cutouts)."
    )

    save_lupton_anomaly_map(
        sky_sub_map, wcs, top_coords, OUTPUT_DIR / "stephans_quintet_lupton_anomalies_map.png"
    )
    save_multiband_diagnostics(
        normalized,
        scores["reconstructions"],
        top_map_idx[:TOP_DIAG_COUNT],
        scores,
        photometry,
        sky_meta[:TOP_DIAG_COUNT],
        OUTPUT_DIR / "stephans_quintet_multiband_diagnostics.png",
    )
    save_latent_and_color_space(
        pca_2d,
        explained_var,
        photometry,
        scores["anomaly_score"],
        top_map_idx,
        OUTPUT_DIR / "stephans_quintet_latent_and_color_space.png",
    )


if __name__ == "__main__":
    run_stephans_quintet_hunt()
