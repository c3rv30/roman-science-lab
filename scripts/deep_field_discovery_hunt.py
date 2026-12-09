"""Live SIMBAD + NASA NED discovery cross-match on real NASA JWST SMACS 0723 Deep Field.

Runs the full Phase 3 discovery pipeline on Webb's First Deep Field (11.6 MP NIRCam F356W):
1. Memory-mapped FITS SCI + ERR + WHT ingestion and strict high-WHT / S/N quality filtering
2. Photometric source cataloging (`detect_astronomical_sources`) & cutout extraction
3. Self-supervised PyTorch `CutoutAutoencoder` training on GPU (MPS / CUDA / CPU)
4. Spatial Non-Maximum Suppression (`select_spatially_distinct_indices`) for 16 distinct objects
5. WCS pixel -> ICRS `(RA, Dec)` conversion (`pixels_to_sky_coords`)
6. Live dual-catalog cone search against SIMBAD (IVOA TAP) & NASA/IPAC NED (`2.5"` radius)
7. Exports JSON + Markdown discovery reports and a color-coded Known vs. Uncataloged board.
"""

from __future__ import annotations

import time
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib
import numpy as np
from astropy.io import fits

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from roman_lab import (
    AnomalyCandidate,
    crossmatch_candidates,
    detect_astronomical_sources,
    export_candidates_report,
    extract_cutouts,
    get_device,
    measure_multiband_photometry,
    pixels_to_sky_coords,
    preprocess_cutouts,
    score_cutout_anomalies,
    select_spatially_distinct_indices,
    train_cutout_autoencoder,
)

F356W_URL = (
    "https://stpubdata.s3.amazonaws.com/jwst/public/jw02736/L3/t/o001/"
    "jw02736-o001_t001_nircam_clear-f356w_i2d.fits"
)
F356W_PATH = Path("data/smacs0723/jw02736_nircam_f356w_i2d.fits")
OUTPUT_DIR = Path("outputs")
DOCS_REPORT_PATH = Path("docs/reports/smacs0723_discovery_report.md")
CUTOUT_SIZE = 64
MAX_TRAIN_SOURCES = 1000
LATENT_DIM = 16
TRAIN_EPOCHS = 25
TOP_CANDIDATES = 16
NMS_SEPARATION_PX = 72.0
CROSSMATCH_RADIUS_ARCSEC = 2.5
MIN_SOURCE_SNR = 15.0
FIGURE_DPI = 180


def ensure_smacs_fits(path: Path) -> Path:
    """Ensure the calibrated SMACS 0723 NIRCam F356W mosaic exists locally."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        print(f"Downloading {path.name} from STScI AWS S3...")
        urlretrieve(F356W_URL, path)
    return path


def load_smacs_extensions(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, fits.Header]:
    """Load memory-mapped SCI, ERR, and WHT extensions from SMACS 0723 FITS."""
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


def save_discovery_board(
    cutouts: np.ndarray,
    candidates: list[AnomalyCandidate],
    output_path: Path,
) -> None:
    """Save a 4x4 color-coded discovery board distinguishing KNOWN vs. UNCATALOGED objects."""
    preprocessed = preprocess_cutouts(cutouts)
    known_count = sum(1 for c in candidates if c.status == "KNOWN")
    uncat_count = len(candidates) - known_count

    fig, axes = plt.subplots(4, 4, figsize=(12.5, 13.0), dpi=FIGURE_DPI)
    for idx, ax in enumerate(axes.flat):
        if idx >= len(candidates):
            ax.axis("off")
            continue

        cand = candidates[idx]
        ax.imshow(preprocessed[idx], origin="lower", cmap="inferno", vmin=0.0, vmax=1.0)

        if cand.best_match is not None:
            border_color = "#2ec4b6"
            m = cand.best_match
            short_id = m.object_id if len(m.object_id) <= 22 else f"{m.object_id[:20]}.."
            z_tag = f" | z={m.redshift:.3f}" if m.redshift is not None else ""
            subtitle = (
                f'[{m.catalog}] {short_id}\n{m.object_type}{z_tag} ({m.separation_arcsec:.2f}")'
            )
        else:
            border_color = "#ffbe0b"
            subtitle = f"UNCATALOGED CANDIDATE\nRA={cand.ra_deg:.4f}°, Dec={cand.dec_deg:.4f}°"

        ax.set_title(
            f"#{cand.rank} (score={cand.anomaly_score:.2f}) — {subtitle}",
            fontsize=7.6,
            color="#0b3d38" if cand.best_match else "#8a4b00",
            fontweight="bold",
        )
        for spine in ax.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(2.8)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        "Webb's First Deep Field (SMACS 0723, JWST NIRCam F356W) — "
        "Live SIMBAD + NED Discovery Board\n"
        f"Teal = KNOWN Catalog Match ({known_count})  |  "
        f'Amber = UNCATALOGED CANDIDATE within {CROSSMATCH_RADIUS_ARCSEC:.1f}" ({uncat_count})',
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def run_discovery_hunt() -> None:
    """Execute the end-to-end SMACS 0723 anomaly hunt + live SIMBAD/NED cross-match."""
    t0 = time.perf_counter()
    device = get_device()
    print(f"Active compute device: {device}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fits_path = ensure_smacs_fits(F356W_PATH)
    sci, err, wht, header = load_smacs_extensions(fits_path)

    pos_wht = wht > 0.0
    wht_floor = 0.25 * float(np.median(wht[pos_wht]))
    valid_mask = (wht >= wht_floor) & (err > 0.0) & (sci > 0.0)
    print(
        f"Loaded SMACS 0723 F356W: shape={sci.shape} | "
        f"high-WHT valid coverage={valid_mask.mean() * 100:.1f}%"
    )

    catalog = detect_astronomical_sources(sci, fwhm=3.0, threshold_sigma=5.0)
    all_coords = [(float(row["xcentroid"]), float(row["ycentroid"])) for row in catalog]

    wht_cutouts = extract_cutouts(
        valid_mask.astype(np.float32), coords=all_coords, size=CUTOUT_SIZE
    )
    all_cutouts = extract_cutouts(sci, coords=all_coords, size=CUTOUT_SIZE)
    phot = measure_multiband_photometry({"F356W": sci}, all_coords, errors={"F356W": err})

    # Strict scientific quality cut: >=99.8% valid WHT pixels + high S/N (eliminates dead pixels)
    keep_mask = (wht_cutouts.mean(axis=(1, 2)) >= 0.998) & (phot["snr_F356W"] >= MIN_SOURCE_SNR)
    keep_indices = np.flatnonzero(keep_mask)[:MAX_TRAIN_SOURCES]
    cutouts = all_cutouts[keep_indices]
    coords = [all_coords[int(i)] for i in keep_indices]
    print(
        f"Detected {len(catalog)} sources -> {int(keep_mask.sum())} high-S/N high-WHT interior; "
        f"training CutoutAutoencoder on {len(cutouts)} cutouts..."
    )

    model, loss_history = train_cutout_autoencoder(
        cutouts,
        latent_dim=LATENT_DIM,
        epochs=TRAIN_EPOCHS,
        batch_size=64,
        learning_rate=1e-3,
        seed=42,
        device=device,
    )
    print(f"CAE trained on {device}: MSE {loss_history[0]:.5f} -> {loss_history[-1]:.5f}")

    scores = score_cutout_anomalies(model, cutouts, device=device)
    top_idx = select_spatially_distinct_indices(
        scores["ranked_indices"],
        coords,
        max_count=TOP_CANDIDATES,
        min_separation_px=NMS_SEPARATION_PX,
    )
    top_coords = [coords[int(i)] for i in top_idx]
    top_scores = scores["anomaly_score"][top_idx]
    top_sky = pixels_to_sky_coords(top_coords, header)

    print(
        f"\nCross-matching Top {len(top_idx)} distinct deep-field anomalies live against "
        f'SIMBAD (Harvard TAP) & NASA NED (radius={CROSSMATCH_RADIUS_ARCSEC:.1f}")...'
    )
    candidates = crossmatch_candidates(
        coords_px=top_coords,
        sky_coords_deg=top_sky,
        anomaly_scores=top_scores,
        radius_arcsec=CROSSMATCH_RADIUS_ARCSEC,
        query_simbad=True,
        query_ned=True,
    )

    for cand in candidates:
        if cand.best_match is not None:
            m = cand.best_match
            z_str = f"z={m.redshift:.4f}" if m.redshift is not None else "z=N/A"
            detail = (
                f"KNOWN [{m.catalog}] {m.object_id} ({m.object_type}, {z_str}, "
                f'sep={m.separation_arcsec:.2f}")'
            )
        else:
            detail = "UNCATALOGED CANDIDATE (0 matches in SIMBAD & NED)"
        print(
            f"  Rank #{cand.rank:2d}: RA={cand.ra_deg:.5f}°, Dec={cand.dec_deg:.5f}° | "
            f"score={cand.anomaly_score:5.2f} | {detail}"
        )

    json_path = OUTPUT_DIR / "smacs0723_discovery_report.json"
    export_candidates_report(
        candidates,
        json_path=json_path,
        markdown_path=DOCS_REPORT_PATH,
        title="SMACS 0723 Deep Field (JWST NIRCam F356W) — Live SIMBAD & NED Discovery Report",
    )

    board_path = OUTPUT_DIR / "discovery_crossmatch_summary.png"
    save_discovery_board(cutouts[top_idx], candidates, output_path=board_path)
    print(f"\nCompleted live discovery hunt in {time.perf_counter() - t0:.2f}s:")
    print(f"  - JSON report: {json_path}")
    print(f"  - Markdown report: {DOCS_REPORT_PATH}")
    print(f"  - Discovery board: {board_path}")


if __name__ == "__main__":
    run_discovery_hunt()
