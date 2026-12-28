"""Phase 6: Real 5-band Nancy Grace Roman Space Telescope (WFI) First Light on Abell 3128.

Downloads and ingests all 5 co-aligned Level-3 Roman WFI ASDF skycell coadds
(`F062`, `F106`, `F146`, `F158`, `F213`, `5000x5000` = `125.0 MP` total) plus the
official STScI Level-4 `romancal 1.2.0` Parquet catalog for Program 1061 (`CAR 169.3`),
skycell `054m53x61y62` (Abell 3128 galaxy cluster core, observed 2026-10-27).

Runs end-to-end:
1. Native Roman ASDF + GWCS -> FITS-SIP calibrated ingestion (`roman_lab.roman_asdf`)
2. GPU-accelerated Lupton false-color RGB (`F213 / F158 / F062`)
3. Deep co-added (`F158 + F213`) source extraction & 3-band GPU Convolutional Autoencoder
4. Vectorized chromatic Airy-ridge diffraction-spike & coverage vetting
5. 5-band (`0.62–2.13 um`) WCS forced AB photometry & quantitative calibration audit
   against STScI's official L4 Parquet catalog
6. Bayesian 5-band photometric redshift (`photo-z`) estimation & live NED/SIMBAD cross-match
7. Publication-grade multi-panel figures and Markdown/JSON scientific evidence reports.
"""

from __future__ import annotations

import math
import time
import urllib.request
import warnings
from pathlib import Path

import matplotlib
import numpy as np
from astropy.wcs import WCS, FITSFixedWarning

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from roman_lab import (
    ApertureConfig,
    BandMosaic,
    CandidateSED,
    PhotoZConfig,
    PhotoZEstimate,
    SEDClass,
    VettingVerdict,
    compose_false_color_rgb,
    crossmatch_candidates,
    crossmatch_roman_l4_catalog,
    detect_astronomical_sources,
    download_roman_skycell,
    estimate_photoz_batch,
    export_candidates_report,
    export_triage_report,
    extract_cutouts,
    get_device,
    list_roman_s3_products,
    load_roman_asdf_band,
    load_roman_parquet_catalog,
    measure_multiband_seds,
    pixels_to_sky_coords,
    preprocess_multiband_cutouts,
    project_latent_pca_2d,
    score_multiband_anomalies,
    select_spatially_distinct_indices,
    train_multiband_autoencoder,
    ujy_to_ab_mag,
    vet_multiband_cutout_batch,
)

warnings.filterwarnings("ignore", category=FITSFixedWarning)

PROGRAM_ID = "1061"
SKYCELL_ID = "054m53x61y62"
ROMAN_5BANDS: tuple[str, ...] = ("F062", "F106", "F146", "F158", "F213")
DATA_DIR = Path("data/roman_abell3128")
OUTPUT_DIR = Path("outputs/roman_abell3128")
FIGURES_DIR = Path("docs/figures")
REPORT_MD = Path("docs/reports/roman_abell3128_first_light.md")

SEED = 42
MAX_CAE_SOURCES = 600
TOP_ANOMALIES = 16
FIGURE_DPI = 200

# Colorblind-safe Okabe-Ito palette
OKABE_BLUE = "#0072B2"
OKABE_SKY = "#56B4E9"
OKABE_TEAL = "#009E73"
OKABE_ORANGE = "#E69F00"
OKABE_VERMILION = "#D55E00"
OKABE_PURPLE = "#CC79A7"
OKABE_GRAY = "#6E7781"


def _probe_simbad_available() -> bool:
    """Quick 3-second probe so offline SIMBAD mirrors never stall live cross-matching."""
    url = (
        "https://simbad.cds.unistra.fr/simbad/sim-tap/sync?"
        "request=doQuery&lang=adql&format=json&query=SELECT+TOP+1+main_id+FROM+basic"
    )
    try:
        with urllib.request.urlopen(url, timeout=3.0) as resp:
            return resp.status == 200
    except Exception:  # noqa: BLE001
        return False


def _download_l4_parquet(program_id: str, skycell: str, band: str, dest_dir: Path) -> Path:
    """Download the official STScI L4 skycell Parquet catalog for ``band`` if not cached."""
    prods = list_roman_s3_products(program_id, level="L4", skycell=skycell)
    matches = [
        p
        for p in prods
        if p.band == band.upper() and p.product_suffix == "cat" and p.key.endswith(".parquet")
    ]
    if not matches:
        raise FileNotFoundError(f"No L4 Parquet catalog found for {program_id}/{skycell}/{band}")
    best = max(matches, key=lambda p: p.size_bytes)
    dest = dest_dir / Path(best.key).name
    if not dest.is_file():
        print(f"Downloading STScI L4 catalog {best.band} -> {dest}...", flush=True)
        urllib.request.urlretrieve(best.url, dest)  # noqa: S310 - public STScI S3 HTTPS
    return dest


def _select_interior_distinct_sources(
    catalog: object,
    shape: tuple[int, int],
    max_sources: int,
    border_px: int = 44,
    min_dist_px: float = 20.0,
) -> list[tuple[float, float]]:
    """Select well-separated interior detections to avoid halo duplicates in CAE training."""
    height, width = shape
    coords: list[tuple[float, float]] = []
    for row in catalog:  # type: ignore[union-attr]
        x = float(row["xcentroid"])
        y = float(row["ycentroid"])
        if border_px <= x < (width - border_px) and border_px <= y < (height - border_px):
            coords.append((x, y))
    if not coords:
        return []
    # Catalog is flux-sorted descending; apply NMS to spread across distinct galaxies/stars.
    flux_order = np.arange(len(coords), dtype=np.int64)
    keep = select_spatially_distinct_indices(
        ranked_indices=flux_order,
        coords=coords,
        max_count=min(max_sources, len(coords)),
        min_separation_px=min_dist_px,
    )
    return [coords[int(i)] for i in keep]


def _render_full_field_rgb_figure(
    rgb: np.ndarray,
    header_ref: object,
    top_candidates: list[object],
    out_path: Path,
) -> None:
    """Render Figure 1: 25-MP Roman WFI Lupton RGB of Abell 3128 with annotated anomalies."""
    height, width = rgb.shape[:2]
    wcs = WCS(header_ref).celestial  # type: ignore[arg-type]
    scale_arcsec = math.sqrt(float(header_ref["PIXAR_SR"])) * 206264.806247  # type: ignore[index]

    fig = plt.figure(figsize=(11.5, 10.6), dpi=FIGURE_DPI, layout="constrained")
    ax = fig.add_subplot(111, projection=wcs)
    ax.imshow(rgb, origin="lower", interpolation="nearest")

    # Annotate top 16 CLEAN_ASTRO anomalies with redundant color + marker/linestyle cues.
    for cand in top_candidates:
        is_known = cand.best_match is not None  # type: ignore[attr-defined]
        color = OKABE_SKY if is_known else OKABE_VERMILION
        ls = "-" if is_known else "--"
        circle = plt.Circle(
            (cand.x_px, cand.y_px),  # type: ignore[attr-defined]
            radius=58.0,
            edgecolor=color,
            facecolor="none",
            linewidth=1.8,
            linestyle=ls,
            alpha=0.95,
        )
        ax.add_patch(circle)
        # Offset label outward to keep center galaxy unobstructed.
        dx = 72.0 if cand.x_px < width * 0.85 else -135.0  # type: ignore[attr-defined]
        dy = 68.0 if cand.y_px < height * 0.85 else -88.0  # type: ignore[attr-defined]
        ax.text(
            cand.x_px + dx,  # type: ignore[attr-defined]
            cand.y_px + dy,  # type: ignore[attr-defined]
            f"#{cand.rank}",  # type: ignore[attr-defined]
            color="white",
            fontsize=8.5,
            fontweight="bold",
            bbox={"facecolor": color, "alpha": 0.82, "pad": 1.6, "edgecolor": "none"},
        )

    # Physical 30" scale bar at bottom-left
    bar_px = 30.0 / scale_arcsec
    x0, y0 = 260.0, 260.0
    ax.plot([x0, x0 + bar_px], [y0, y0], color="white", lw=3.2)
    ax.text(
        x0 + 0.5 * bar_px,
        y0 + 75.0,
        '30" (~34 kpc at z=0.06)',
        color="white",
        fontsize=9.5,
        fontweight="bold",
        ha="center",
        bbox={"facecolor": "black", "alpha": 0.65, "pad": 2.5, "edgecolor": "none"},
    )

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="none",
            markeredgecolor=OKABE_SKY,
            markeredgewidth=2.0,
            markersize=9,
            linestyle="-",
            label='Known (NASA/IPAC NED match <= 3")',
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="none",
            markeredgecolor=OKABE_VERMILION,
            markeredgewidth=2.0,
            markersize=9,
            linestyle="--",
            label="Uncataloged Roman WFI anomaly (no NED entry)",
        ),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper right",
        frameon=True,
        facecolor="#111111",
        edgecolor="#444444",
        labelcolor="white",
        fontsize=9.0,
    )

    ax.set_xlabel("Right Ascension (ICRS)", fontsize=10.5)
    ax.set_ylabel("Declination (ICRS)", fontsize=10.5)
    ax.set_title(
        "Nancy Grace Roman WFI First Light — Abell 3128 Core (PID 1061, Skycell 054m53x61y62)\n"
        "Lupton RGB: F213 (2.13 um, R) / F158 (1.58 um, G) / F062 (0.62 um, B) | "
        "Top 16 CLEAN_ASTRO GPU Anomalies",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)


def _render_multiband_dossier_figure(
    ordered_mosaics: list[BandMosaic],
    full_rgb: np.ndarray,
    showcase_rows: list[tuple[int, object, CandidateSED, PhotoZEstimate, str]],
    out_path: Path,
) -> None:
    """Render Figure 2: 5-band Roman stamps + RGB + 5-band SED + P(z) for top 6 targets."""
    n_rows = len(showcase_rows)
    fig = plt.figure(figsize=(17.5, 2.95 * n_rows), dpi=FIGURE_DPI, layout="constrained")
    gs = fig.add_gridspec(
        n_rows,
        8,
        width_ratios=[1.0, 1.0, 1.0, 1.0, 1.0, 1.05, 2.35, 1.75],
    )
    half_px = 36  # ~4.0" x 4.0" stamp at 0.055"/px

    for r_idx, (_src_idx, cand, sed, pz, role_tag) in enumerate(showcase_rows):
        cx = int(round(cand.x_px))  # type: ignore[attr-defined]
        cy = int(round(cand.y_px))  # type: ignore[attr-defined]
        ny, nx = ordered_mosaics[0].sci.shape
        y0, y1 = max(0, cy - half_px), min(ny, cy + half_px)
        x0, x1 = max(0, cx - half_px), min(nx, cx + half_px)

        for b_col, mosaic in enumerate(ordered_mosaics):
            ax = fig.add_subplot(gs[r_idx, b_col])
            chip = mosaic.sci[y0:y1, x0:x1]
            vmin, vmax = np.percentile(chip, [8, 99.3]) if chip.size > 0 else (0.0, 1.0)
            ax.imshow(
                chip,
                origin="lower",
                cmap="inferno",
                vmin=vmin,
                vmax=max(float(vmax), float(vmin) + 1e-4),
            )
            meas = sed.bands[mosaic.band]
            mag_str = (
                f"{meas.ab_mag:.2f} AB"
                if (meas.is_detection and meas.ab_mag is not None)
                else f">{(meas.upper_limit_ab_mag or 27.0):.1f} (3s)"
            )
            ax.set_title(f"{mosaic.band}\n{mag_str}", fontsize=8.0, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])
            if b_col == 0:
                ax.set_ylabel(
                    f"#{cand.rank} ({role_tag})\n"  # type: ignore[attr-defined]
                    f"RA {sed.ra_deg:.4f}\nDec {sed.dec_deg:.4f}",
                    fontsize=7.8,
                    fontweight="bold",
                )

        # Locally normalized RGB stamp (prevents BCG intracluster light washout)
        ax_rgb = fig.add_subplot(gs[r_idx, 5])
        r_ch = ordered_mosaics[4].sci[y0:y1, x0:x1]
        g_ch = ordered_mosaics[3].sci[y0:y1, x0:x1]
        b_ch = ordered_mosaics[0].sci[y0:y1, x0:x1]
        if r_ch.size > 0 and r_ch.shape == g_ch.shape == b_ch.shape:
            local_rgb = compose_false_color_rgb(r_ch, g_ch, b_ch, stretch=0.45, q=6.0)
            ax_rgb.imshow(local_rgb, origin="lower")
        else:
            ax_rgb.imshow(full_rgb[y0:y1, x0:x1], origin="lower")
        ax_rgb.set_title("Local WFI RGB\nF213/158/062", fontsize=8.0, fontweight="bold")
        ax_rgb.set_xticks([])
        ax_rgb.set_yticks([])

        # 5-band SED panel (uJy vs wavelength)
        ax_sed = fig.add_subplot(gs[r_idx, 6])
        waves = [sed.bands[b].wavelength_um for b in ROMAN_5BANDS]
        obs_f = [sed.bands[b].flux_ujy for b in ROMAN_5BANDS]
        obs_e = [sed.bands[b].flux_err_ujy for b in ROMAN_5BANDS]
        mod_f = [pz.model_fluxes_ujy.get(b, np.nan) for b in ROMAN_5BANDS]

        ax_sed.plot(
            waves,
            mod_f,
            "s--",
            color=OKABE_BLUE,
            lw=1.6,
            ms=4.5,
            label=f"Fit ({pz.best_template.value.lower()[:16]})",
        )
        for w, flx, err, b in zip(waves, obs_f, obs_e, ROMAN_5BANDS, strict=True):
            if sed.bands[b].is_detection:
                ax_sed.errorbar(w, flx, yerr=err, fmt="o", color=OKABE_VERMILION, ms=5.5, capsize=3)
            else:
                upper_ujy = 3.0 * max(err, 1e-4)
                ax_sed.plot(w, upper_ujy, "v", color=OKABE_GRAY, ms=6.0)

        ax_sed.set_xlim(0.45, 2.30)
        ax_sed.axhline(0.0, color="#CCCCCC", lw=0.8, ls=":")
        if r_idx == n_rows - 1:
            ax_sed.set_xlabel("Observed Wavelength [um]", fontsize=8.5)
        ax_sed.set_ylabel("Flux [uJy]", fontsize=8.5)
        bm = cand.best_match  # type: ignore[attr-defined]
        id_str = (
            f"{bm.object_id[:22]} (z={bm.redshift:.3f})"
            if (bm is not None and bm.redshift is not None)
            else (bm.object_id[:24] if bm is not None else "UNCATALOGED (NED)")
        )
        ax_sed.set_title(f"{id_str} | {sed.sed_class.value}", fontsize=8.2, fontweight="bold")
        ax_sed.tick_params(labelsize=7.5)
        ax_sed.grid(alpha=0.22)

        # Posterior P(z)
        ax_pz = fig.add_subplot(gs[r_idx, 7])
        z_arr = np.asarray(pz.z_grid)
        p_arr = np.asarray(pz.posterior)
        ax_pz.fill_between(z_arr, p_arr, color=OKABE_TEAL, alpha=0.32)
        ax_pz.plot(z_arr, p_arr, color=OKABE_TEAL, lw=1.6)
        ax_pz.axvline(pz.z_best, color=OKABE_VERMILION, ls="--", lw=1.4)
        if bm is not None and bm.redshift is not None:
            ax_pz.axvline(
                bm.redshift, color=OKABE_BLUE, ls=":", lw=1.6, label=f"z_lit={bm.redshift:.3f}"
            )
            ax_pz.legend(fontsize=7.0, loc="upper right", frameon=False)
        ax_pz.set_xlim(0.0, 8.5)
        if r_idx == n_rows - 1:
            ax_pz.set_xlabel("Photometric Redshift z", fontsize=8.5)
        ax_pz.set_title(
            f"z_phot={pz.z_best:.2f} [{pz.z_low_68:.2f}, {pz.z_high_68:.2f}]",
            fontsize=8.2,
            fontweight="bold",
        )
        ax_pz.tick_params(labelsize=7.5)
        ax_pz.grid(alpha=0.22)

    fig.suptitle(
        "Nancy Grace Roman WFI (Abell 3128) — "
        "5-Band Cutout Dossier, Calibrated uJy SEDs & Bayesian P(z)",
        fontsize=13.0,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)


def _render_calibration_and_manifold_figure(
    our_f158_mags: np.ndarray,
    stsci_f158_mags: np.ndarray,
    delta_median: float,
    delta_mad: float,
    pca_xy: np.ndarray,
    pca_var: tuple[float, float],
    anomaly_scores: np.ndarray,
    top_indices: list[int],
    seds: list[CandidateSED],
    vetting_results: list[object],
    out_path: Path,
) -> None:
    """Render Figure 3: STScI L4 photometric calibration check, 32-D CAE PCA, and Color-Color."""
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.2), dpi=FIGURE_DPI, layout="constrained")

    # Panel A: Photometric calibration vs official STScI L4 Parquet (aper04_flux)
    ax0 = axes[0]
    ax0.scatter(
        stsci_f158_mags, our_f158_mags, s=18, alpha=0.65, color=OKABE_BLUE, edgecolors="none"
    )
    lo = float(min(stsci_f158_mags.min(), our_f158_mags.min())) - 0.4
    hi = float(max(stsci_f158_mags.max(), our_f158_mags.max())) + 0.4
    ax0.plot([lo, hi], [lo, hi], color=OKABE_VERMILION, ls="--", lw=1.6, label="1:1 identity")
    ax0.set_xlim(lo, hi)
    ax0.set_ylim(lo, hi)
    ax0.set_xlabel('STScI Official L4 F158 AB Mag (r = 0.40")', fontsize=9.5)
    ax0.set_ylabel('roman_lab Forced F158 AB Mag (r = 0.35")', fontsize=9.5)
    ax0.set_title(
        f"(a) Roman L4 Calibration Audit (N={len(our_f158_mags)})\n"
        f"Median dMag = {delta_median:+.3f}, sigma_MAD = {delta_mad:.3f} mag",
        fontsize=10.0,
        fontweight="bold",
    )
    ax0.legend(loc="upper left", fontsize=8.5, frameon=True)
    ax0.grid(alpha=0.25)

    # Panel B: 32-D Multi-Band Autoencoder Latent Manifold (PCA 2D)
    ax1 = axes[1]
    sc = ax1.scatter(
        pca_xy[:, 0],
        pca_xy[:, 1],
        c=anomaly_scores,
        cmap="viridis",
        s=18,
        alpha=0.78,
        edgecolors="none",
    )
    ax1.scatter(
        pca_xy[top_indices, 0],
        pca_xy[top_indices, 1],
        facecolors="none",
        edgecolors=OKABE_VERMILION,
        s=70,
        linewidths=1.5,
        label="Top 16 CLEAN_ASTRO anomalies",
    )
    ax1.set_xlabel(f"PC 1 ({pca_var[0]:.1%} variance)", fontsize=9.5)
    ax1.set_ylabel(f"PC 2 ({pca_var[1]:.1%} variance)", fontsize=9.5)
    ax1.set_title(
        "(b) 32-D WFI Multi-Band CAE Manifold\n(F062 / F158 / F213 Color-Preserving Cubes)",
        fontsize=10.0,
        fontweight="bold",
    )
    ax1.legend(loc="best", fontsize=8.2, frameon=True)
    fig.colorbar(sc, ax=ax1, label="Composite Anomaly Score")
    ax1.grid(alpha=0.25)

    # Panel C: Roman 5-band Color-Color Diagram (F062 - F158 vs F158 - F213)
    ax2 = axes[2]
    class_style = {
        SEDClass.BLUE_OR_FLAT: (OKABE_SKY, "o", "Blue / Flat"),
        SEDClass.RED_GALAXY: (OKABE_ORANGE, "s", "Red Galaxy"),
        SEDClass.EXTREMELY_RED_OBJECT: (OKABE_VERMILION, "D", "Extremely Red (ERO)"),
        SEDClass.DROPOUT_CANDIDATE: (OKABE_PURPLE, "^", "F062 Dropout (lower lim)"),
    }
    plotted_classes: set[SEDClass] = set()
    for sed, vet in zip(seds, vetting_results, strict=True):
        if vet.verdict != VettingVerdict.CLEAN_ASTRO:  # type: ignore[attr-defined]
            continue
        m062, m158, m213 = sed.bands["F062"], sed.bands["F158"], sed.bands["F213"]
        if not (m158.is_detection and m213.is_detection and m158.ab_mag and m213.ab_mag):
            continue
        x_col = m158.ab_mag - m213.ab_mag
        if m062.is_detection and m062.ab_mag is not None:
            y_col = m062.ab_mag - m158.ab_mag
        elif m062.upper_limit_ab_mag is not None:
            y_col = m062.upper_limit_ab_mag - m158.ab_mag
        else:
            continue
        color, marker, lbl = class_style.get(sed.sed_class, (OKABE_GRAY, "o", "Other"))
        use_lbl = lbl if sed.sed_class not in plotted_classes else None
        plotted_classes.add(sed.sed_class)
        ax2.scatter(x_col, y_col, c=color, marker=marker, s=26, alpha=0.80, label=use_lbl)

    ax2.axhline(1.0, color="#888888", ls=":", lw=1.0)
    ax2.axvline(0.0, color="#888888", ls=":", lw=1.0)
    ax2.set_xlabel("F158 - F213 [AB mag] (1.58 vs 2.13 um)", fontsize=9.5)
    ax2.set_ylabel("F062 - F158 [AB mag] (0.62 vs 1.58 um)", fontsize=9.5)
    ax2.set_title(
        "(c) Roman WFI Color-Color Triage\n(Optical-IR Break vs Near-IR Slope)",
        fontsize=10.0,
        fontweight="bold",
    )
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True)
    ax2.grid(alpha=0.25)

    fig.suptitle(
        "Nancy Grace Roman WFI First Light — "
        "Quantitative Calibration, Latent Space & Color Diagnostics",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)


def _write_markdown_report(
    ordered_mosaics: list[BandMosaic],
    n_detected: int,
    n_modeled: int,
    n_clean: int,
    n_spikes: int,
    n_edges: int,
    l4_total: int,
    l4_matched_n: int,
    delta_median: float,
    delta_mad: float,
    loss_start: float,
    loss_end: float,
    top_candidates: list[object],
    top_indices: list[int],
    seds: list[CandidateSED],
    photozs: list[PhotoZEstimate],
    l4_matches: list[tuple[object | None, float | None]],
    total_wall_s: float,
) -> None:
    """Write the curated Phase 6 scientific report to ``docs/reports/``."""
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    ref_hdr = ordered_mosaics[3].header  # F158
    n_known = sum(1 for c in top_candidates if c.best_match is not None)  # type: ignore[attr-defined]
    n_uncat = len(top_candidates) - n_known
    n_dropouts = sum(1 for s in seds if s.sed_class == SEDClass.DROPOUT_CANDIDATE)
    n_eros = sum(1 for s in seds if s.sed_class == SEDClass.EXTREMELY_RED_OBJECT)

    lines = [
        "# Nancy Grace Roman Space Telescope (WFI) First Light — Abell 3128 5-Band Analysis",
        "",
        "## 1. Observation & Dataset Provenance",
        "",
        "- **Telescope & Instrument:** NASA Nancy Grace Roman Space Telescope — "
        "Wide Field Instrument (`WFI`)",
        f"- **Program:** `PID {PROGRAM_ID}` "
        "(`CAR 169.3: Mosaics and Dithers - BOXGAP9 and SUB4/2, Imaging and Spectroscopy`)",
        f"- **Target Field:** Abell 3128 Galaxy Cluster Core — Level-3 Skycell `{SKYCELL_ID}`",
        "- **Skycell Footprint:** `5000 x 5000 px` (`0.055\"/px`, `~4.6' x 4.6'`), "
        f"`PIXAR_SR = {float(ref_hdr['PIXAR_SR']):.4e} sr`",
        "- **Calibrated Bands Loaded:** `F062` (`0.620 um`), `F106` (`1.060 um`), "
        "`F146` (`1.464 um`), `F158` (`1.577 um`), `F213` (`2.125 um`) — "
        "**125.0 Megapixels total**",
        f"- **Total Wall-Clock Runtime:** `{total_wall_s:.1f} s` on `{get_device()}`",
        "",
        "## 2. Pipeline & Photometric Calibration Validation",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Co-added `F158+F213` Sources Detected (`5σ`) | **{n_detected:,}** |",
        f"| Spatially Distinct Interior Sources Modeled (GPU CAE) | **{n_modeled}** |",
        "| Multi-Band CAE Reconstruction Loss (`40` epochs) | "
        f"`{loss_start:.5f} -> {loss_end:.5f}` |",
        f"| Automated Chromatic Artifact Vetting | **{n_clean}** `CLEAN_ASTRO`, "
        f"**{n_spikes}** `SPIKE`, **{n_edges}** `EDGE` |",
        f"| Official STScI L4 `romancal 1.2.0` Catalog (`F158`) | **{l4_total:,}** sources |",
        f'| `roman_lab` vs STScI L4 Cross-Matched Sources (`<= 0.5"`) | '
        f"**{l4_matched_n}/{n_modeled}** |",
        f'| `F158` AB Calibration Residual (`r=0.35"` vs L4 `r=0.40"`) | '
        f"**Median `Δm = {delta_median:+.3f} mag`**, **`σ_MAD = {delta_mad:.3f} mag`** |",
        f"| Extreme Red / Optical-Dropout Population (`CLEAN_ASTRO`) | "
        f"**{n_dropouts}** `DROPOUT_CANDIDATE`, **{n_eros}** `EXTREMELY_RED_OBJECT` |",
        f"| Top 16 `CLEAN_ASTRO` Anomalies Live NED Cross-Match | "
        f"**{n_known} KNOWN**, **{n_uncat} UNCATALOGED** |",
        "",
        "> **Calibration Integrity Check:** Our independent first-principles "
        "`MJy/sr -> µJy -> m_AB` aperture photometry on the native Roman ASDF/GWCS "
        "mosaics agrees with NASA/STScI's official `romancal 1.2.0` Level-4 Parquet "
        f"catalog to a median offset of **`{delta_median:+.3f} mag`** "
        '(expected slight positive sign because `r=0.35"` encloses slightly less PSF '
        f"wing than STScI's `r=0.40\"` aperture) with **`σ_MAD = {delta_mad:.3f} mag`**.",
        "",
        "## 3. Top 16 `CLEAN_ASTRO` Roman WFI Anomalies & Multi-Band SEDs",
        "",
        "| Rank | RA (ICRS) | Dec (ICRS) | `F062` | `F106` | `F158` | `F213` | "
        "`z_phot` (68% CI) | SED Class | STScI L4? | NED Literature Cross-Match |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- | :---: | :--- |",
    ]

    def _fmt_band(sed: CandidateSED, b: str) -> str:
        m = sed.bands[b]
        if m.is_detection and m.ab_mag is not None:
            return f"{m.ab_mag:.2f}"
        if m.upper_limit_ab_mag is not None:
            return f">{m.upper_limit_ab_mag:.1f}"
        return "—"

    for cand, idx in zip(top_candidates, top_indices, strict=True):
        sed = seds[idx]
        pz = photozs[idx]
        l4_src, l4_sep = l4_matches[idx]
        l4_cell = (
            f'Yes ({l4_sep:.2f}")'
            if (l4_src is not None and l4_sep is not None)
            else "**No (New!)**"
        )
        bm = cand.best_match  # type: ignore[attr-defined]
        if bm is not None:
            z_lit = f", z={bm.redshift:.4f}" if bm.redshift is not None else ""
            lit_cell = f'`{bm.object_id}` ({bm.separation_arcsec:.2f}"{z_lit})'
        else:
            lit_cell = "**UNCATALOGED (NED)**"
        lines.append(
            f"| {cand.rank} | {sed.ra_deg:.5f} | {sed.dec_deg:.5f} | "  # type: ignore[attr-defined]
            f"{_fmt_band(sed, 'F062')} | {_fmt_band(sed, 'F106')} | "
            f"{_fmt_band(sed, 'F158')} | {_fmt_band(sed, 'F213')} | "
            f"{pz.z_best:.2f} [{pz.z_low_68:.2f}, {pz.z_high_68:.2f}] | "
            f"`{sed.sed_class.value}` | {l4_cell} | {lit_cell} |"
        )

    lines.extend(
        [
            "",
            "## 4. Curated Figures",
            "",
            "- [Full-Field Abell 3128 25-MP Roman WFI Lupton RGB & Top 16 Anomalies]"
            "(../figures/roman_abell3128_first_light_rgb.png)",
            "- [5-Band Roman WFI Stamp Dossier, Calibrated uJy SEDs & Bayesian P(z)]"
            "(../figures/roman_abell3128_top12_gallery_sed.png)",
            "- [STScI L4 Calibration Audit, 32-D CAE Manifold & Color-Color Triage]"
            "(../figures/roman_abell3128_calibration_diagnostics.png)",
            "",
        ]
    )
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Execute the full 5-band Nancy Grace Roman WFI First Light experiment on Abell 3128."""
    t_start = time.perf_counter()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    device = get_device()
    print(f"=== Nancy Grace Roman WFI First Light: Abell 3128 ({PROGRAM_ID}/{SKYCELL_ID}) ===")
    print(f"Active Compute Device: {device}", flush=True)

    # 1) Fetch & load all 5 co-aligned Roman L3 ASDF coadds (125 MP) + official L4 Parquet
    t0 = time.perf_counter()
    paths_by_band = download_roman_skycell(
        PROGRAM_ID,
        SKYCELL_ID,
        DATA_DIR,
        bands=ROMAN_5BANDS,
    )
    ordered_mosaics = [load_roman_asdf_band(paths_by_band[b], band=b) for b in ROMAN_5BANDS]
    mosaics_by_band = {m.band: m for m in ordered_mosaics}
    total_mp = sum(m.sci.size for m in ordered_mosaics) / 1e6
    print(
        f"[Stage 1] Loaded {len(ordered_mosaics)} Roman L3 ASDF bands ({total_mp:.1f} MP) "
        f"in {time.perf_counter() - t0:.1f} s",
        flush=True,
    )

    l4_parquet_path = _download_l4_parquet(PROGRAM_ID, SKYCELL_ID, "F158", DATA_DIR)
    l4_sources = load_roman_parquet_catalog(l4_parquet_path, flux_column="aper04_flux")
    print(
        f"[Stage 1] Loaded official STScI L4 F158 catalog: {len(l4_sources):,} sources", flush=True
    )

    # 2) Compose 25-MP Lupton RGB (F213 / F158 / F062) and detect sources on F158+F213
    t0 = time.perf_counter()
    f062, f158, f213 = mosaics_by_band["F062"], mosaics_by_band["F158"], mosaics_by_band["F213"]
    rgb_full = compose_false_color_rgb(
        f213.sci, f158.sci, f062.sci, stretch=0.35, q=8.0, device=device
    )
    det_stack = 0.5 * (f158.sci + f213.sci)
    catalog = detect_astronomical_sources(det_stack, fwhm=3.2, threshold_sigma=5.0)
    coords = _select_interior_distinct_sources(
        catalog,
        det_stack.shape,
        max_sources=MAX_CAE_SOURCES,
        border_px=44,
        min_dist_px=22.0,
    )
    print(
        f"[Stage 2] RGB composed & {len(catalog):,} sources detected -> "
        f"{len(coords)} distinct interior targets selected ({time.perf_counter() - t0:.1f} s)",
        flush=True,
    )

    # 3) Multi-Band GPU Convolutional Autoencoder + Vectorized Chromatic Spike Vetting
    t0 = time.perf_counter()
    f062_chips = extract_cutouts(f062.sci, coords=coords, size=64)
    f158_chips = extract_cutouts(f158.sci, coords=coords, size=64)
    f213_chips = extract_cutouts(f213.sci, coords=coords, size=64)
    f158_wht_chips = extract_cutouts(f158.wht, coords=coords, size=64)

    raw_cubes = np.stack([f062_chips, f158_chips, f213_chips], axis=1)
    norm_cubes = preprocess_multiband_cutouts(raw_cubes)
    mb_model, loss_history = train_multiband_autoencoder(
        norm_cubes,
        latent_dim=32,
        epochs=40,
        batch_size=64,
        seed=SEED,
        device=device,
    )
    mb_scores = score_multiband_anomalies(mb_model, norm_cubes, device=device)
    anomaly_scores = mb_scores["anomaly_score"]
    pca_xy, pca_var = project_latent_pca_2d(mb_scores["embeddings"])
    print(
        f"[Stage 3] MultiBandCAE trained on {norm_cubes.shape} ({device}): "
        f"loss {loss_history[0]:.5f} -> {loss_history[-1]:.5f} ({time.perf_counter() - t0:.1f} s)",
        flush=True,
    )

    t0 = time.perf_counter()
    vetting_results = vet_multiband_cutout_batch(
        {"F062": f062_chips, "F158": f158_chips, "F213": f213_chips},
        valid_masks=(f158_wht_chips > 0),
    )
    n_clean = sum(v.verdict == VettingVerdict.CLEAN_ASTRO for v in vetting_results)
    n_spikes = sum(v.verdict == VettingVerdict.SPIKE_CONTAMINATED for v in vetting_results)
    n_edges = sum(v.verdict == VettingVerdict.EDGE_OR_ARTIFACT for v in vetting_results)
    print(
        f"[Stage 3] Vectorized 3-band vetting done in {time.perf_counter() - t0:.1f} s: "
        f"{n_clean} CLEAN_ASTRO | {n_spikes} SPIKE | {n_edges} EDGE",
        flush=True,
    )

    # 4) 5-Band Forced WCS AB Photometry + STScI L4 Calibration Audit
    t0 = time.perf_counter()
    sky_coords = pixels_to_sky_coords(coords, f158.header)
    ap_cfg = ApertureConfig(
        radius_arcsec=0.35,
        annulus_r_in_arcsec=0.65,
        annulus_r_out_arcsec=1.05,
        snr_detection_threshold=3.0,
    )
    seds = measure_multiband_seds(ordered_mosaics, sky_coords, config=ap_cfg)
    l4_matches = crossmatch_roman_l4_catalog(sky_coords, l4_sources, max_sep_arcsec=0.5)

    our_mags_list: list[float] = []
    stsci_mags_list: list[float] = []
    for sed, (l4_src, _sep) in zip(seds, l4_matches, strict=True):
        f158_m = sed.bands["F158"]
        if (
            l4_src is not None
            and l4_src.flux_ujy is not None
            and l4_src.flux_ujy > 0.0
            and f158_m.is_detection
            and f158_m.ab_mag is not None
            and f158_m.snr >= 10.0
        ):
            stsci_ap_mag = ujy_to_ab_mag(l4_src.flux_ujy)
            if stsci_ap_mag is not None and 15.0 <= stsci_ap_mag <= 24.5:
                our_mags_list.append(f158_m.ab_mag)
                stsci_mags_list.append(stsci_ap_mag)

    our_f158_arr = np.asarray(our_mags_list, dtype=np.float64)
    stsci_f158_arr = np.asarray(stsci_mags_list, dtype=np.float64)
    deltas = our_f158_arr - stsci_f158_arr
    delta_median = float(np.median(deltas)) if deltas.size > 0 else 0.0
    delta_mad = float(1.4826 * np.median(np.abs(deltas - delta_median))) if deltas.size > 0 else 0.0
    l4_matched_n = sum(1 for m, _ in l4_matches if m is not None)
    print(
        f"[Stage 4] 5-band photometry ({len(seds)}x5) in {time.perf_counter() - t0:.1f} s | "
        f"L4 matched={l4_matched_n}/{len(seds)} | "
        f"dMag(F158)={delta_median:+.3f} +/- {delta_mad:.3f} (N={len(deltas)})",
        flush=True,
    )

    # 5) 5-Band Bayesian Photo-z & Live NED/SIMBAD Cross-Match for Top 16 CLEAN_ASTRO Anomalies
    t0 = time.perf_counter()
    pz_cfg = PhotoZConfig(
        z_min=0.05,
        z_max=10.0,
        z_step=0.05,
        sys_err_fraction=0.05,
        high_z_threshold=5.0,
    )
    photozs = estimate_photoz_batch(seds, config=pz_cfg)

    clean_indices = [
        i for i, v in enumerate(vetting_results) if v.verdict == VettingVerdict.CLEAN_ASTRO
    ]
    clean_coords = [coords[i] for i in clean_indices]
    clean_scores = np.array([float(anomaly_scores[i]) for i in clean_indices], dtype=np.float64)
    clean_order = np.argsort(clean_scores)[::-1]
    picked_local = select_spatially_distinct_indices(
        ranked_indices=clean_order,
        coords=clean_coords,
        max_count=min(TOP_ANOMALIES, len(clean_indices)),
        min_separation_px=55.0,
    )
    top_indices = [clean_indices[int(j)] for j in picked_local]

    simbad_ok = _probe_simbad_available()
    print(
        f"[Stage 5] Photo-z done in {time.perf_counter() - t0:.1f} s | "
        f"Cross-matching top {len(top_indices)} CLEAN_ASTRO anomalies "
        f"(NED=True, SIMBAD={simbad_ok})...",
        flush=True,
    )
    top_candidates = crossmatch_candidates(
        coords_px=[coords[i] for i in top_indices],
        sky_coords_deg=[sky_coords[i] for i in top_indices],
        anomaly_scores=[float(anomaly_scores[i]) for i in top_indices],
        radius_arcsec=3.0,
        query_simbad=simbad_ok,
        query_ned=True,
    )

    for cand, idx in zip(top_candidates, top_indices, strict=True):
        sed = seds[idx]
        pz = photozs[idx]
        bm = cand.best_match
        tag = f"{bm.catalog}:{bm.object_id}" if bm is not None else "UNCATALOGED"
        f158_str = f"{sed.bands['F158'].ab_mag:.2f}" if sed.bands["F158"].ab_mag else "ND"
        print(
            f"  #{cand.rank:02d} score={cand.anomaly_score:5.2f} F158={f158_str} "
            f"z_phot={pz.z_best:4.2f} {sed.sed_class.value:<20} -> {tag}",
            flush=True,
        )

    # 6) Export reports & render all 3 publication-grade figures
    export_candidates_report(
        top_candidates,
        json_path=OUTPUT_DIR / "roman_abell3128_candidates.json",
        markdown_path=OUTPUT_DIR / "roman_abell3128_candidates.md",
        title="Roman WFI Abell 3128 First Light — Top 16 Anomalies",
    )
    export_triage_report(
        top_candidates,
        [vetting_results[i] for i in top_indices],
        [seds[i] for i in top_indices],
        json_path=OUTPUT_DIR / "roman_abell3128_triage.json",
        markdown_path=OUTPUT_DIR / "roman_abell3128_triage.md",
        title="Roman WFI Abell 3128 First Light — 5-Band Triage Dossier",
    )

    # Also cross-match any CLEAN_ASTRO F062 optical-dropout candidates across the full sample
    dropout_indices = [
        i
        for i in clean_indices
        if seds[i].sed_class == SEDClass.DROPOUT_CANDIDATE and i not in top_indices
    ]
    dropout_indices.sort(
        key=lambda i: (seds[i].bands["F213"].snr, photozs[i].z_best),
        reverse=True,
    )
    dropout_candidates = (
        crossmatch_candidates(
            coords_px=[coords[i] for i in dropout_indices[:4]],
            sky_coords_deg=[sky_coords[i] for i in dropout_indices[:4]],
            anomaly_scores=[float(anomaly_scores[i]) for i in dropout_indices[:4]],
            radius_arcsec=3.0,
            query_simbad=simbad_ok,
            query_ned=True,
        )
        if dropout_indices
        else []
    )
    for d_cand, d_idx in zip(dropout_candidates, dropout_indices[:4], strict=True):
        sed = seds[d_idx]
        pz = photozs[d_idx]
        bm = d_cand.best_match
        tag = f"{bm.catalog}:{bm.object_id}" if bm is not None else "UNCATALOGED"
        f062_lim = sed.bands["F062"].upper_limit_ab_mag or 27.0
        f213_m = sed.bands["F213"].ab_mag or 99.0
        print(
            f"  [F062-DROPOUT] src={d_idx:03d} RA={sed.ra_deg:.5f} Dec={sed.dec_deg:.5f} | "
            f"F062>{f062_lim:.2f} -> F213={f213_m:.2f} | z_phot={pz.z_best:.2f} -> {tag}",
            flush=True,
        )

    # Build 6-row dossier: top 4 distinct anomalies + up to 2 F062 dropouts (or extreme-red objects)
    showcase_rows: list[tuple[int, object, CandidateSED, PhotoZEstimate, str]] = []
    used_idx: set[int] = set()
    for cand, idx in zip(top_candidates[:3], top_indices[:3], strict=True):
        role = "Top Anomaly" if cand.best_match is None else "Cluster/Arc"
        showcase_rows.append((idx, cand, seds[idx], photozs[idx], role))
        used_idx.add(idx)

    # Feature uncataloged ERO (#9 or best uncataloged ERO from top 16)
    for cand, idx in zip(top_candidates, top_indices, strict=True):
        if (
            idx not in used_idx
            and cand.best_match is None
            and seds[idx].sed_class == SEDClass.EXTREMELY_RED_OBJECT
        ):
            showcase_rows.append((idx, cand, seds[idx], photozs[idx], "Uncat ERO"))
            used_idx.add(idx)
            break

    # Feature real F062 optical-dropout galaxies discovered in the Abell 3128 field
    for d_cand, d_idx in zip(dropout_candidates[:2], dropout_indices[:2], strict=True):
        if d_idx not in used_idx and len(showcase_rows) < 6:
            showcase_rows.append((d_idx, d_cand, seds[d_idx], photozs[d_idx], "F062 Dropout"))
            used_idx.add(d_idx)

    for cand, idx in zip(top_candidates, top_indices, strict=True):
        if len(showcase_rows) >= 6:
            break
        if idx not in used_idx:
            role = "Uncataloged" if cand.best_match is None else "Known NED"
            showcase_rows.append((idx, cand, seds[idx], photozs[idx], role))
            used_idx.add(idx)

    fig1_path = FIGURES_DIR / "roman_abell3128_first_light_rgb.png"
    fig2_path = FIGURES_DIR / "roman_abell3128_top12_gallery_sed.png"
    fig3_path = FIGURES_DIR / "roman_abell3128_calibration_diagnostics.png"

    print("[Stage 6] Rendering publication figures...", flush=True)
    _render_full_field_rgb_figure(rgb_full, f158.header, top_candidates, fig1_path)
    _render_multiband_dossier_figure(ordered_mosaics, rgb_full, showcase_rows, fig2_path)
    _render_calibration_and_manifold_figure(
        our_f158_arr,
        stsci_f158_arr,
        delta_median,
        delta_mad,
        pca_xy,
        pca_var,
        anomaly_scores,
        top_indices,
        seds,
        vetting_results,
        fig3_path,
    )

    total_wall_s = time.perf_counter() - t_start
    _write_markdown_report(
        ordered_mosaics=ordered_mosaics,
        n_detected=len(catalog),
        n_modeled=len(coords),
        n_clean=n_clean,
        n_spikes=n_spikes,
        n_edges=n_edges,
        l4_total=len(l4_sources),
        l4_matched_n=l4_matched_n,
        delta_median=delta_median,
        delta_mad=delta_mad,
        loss_start=loss_history[0],
        loss_end=loss_history[-1],
        top_candidates=top_candidates,
        top_indices=top_indices,
        seds=seds,
        photozs=photozs,
        l4_matches=l4_matches,
        total_wall_s=total_wall_s,
    )
    print(f"\n=== DONE in {total_wall_s:.1f} s ===")
    print(f"  Figure 1 -> {fig1_path}")
    print(f"  Figure 2 -> {fig2_path}")
    print(f"  Figure 3 -> {fig3_path}")
    print(f"  Report   -> {REPORT_MD}")


if __name__ == "__main__":
    main()
