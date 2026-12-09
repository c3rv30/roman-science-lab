"""Phase 4: Automated diffraction-spike vetting & 3-band JWST NIRCam AB photometry on SMACS 0723.

Executes a publication-style candidate triage pipeline across Webb's First Deep Field:
1. Loads all 3 real NASA JWST NIRCam Long-Wavelength mosaics (`F277W`, `F356W`, `F444W`).
2. Loads the 16 distinct SMACS 0723 anomaly candidates (5 KNOWN + 11 UNCATALOGED from Phase 3).
3. Runs quantitative diffraction-spike & coverage vetting (`vet_cutout_batch`).
4. Measures WCS-aligned forced sky-aperture AB photometry (`r = 0.35"`, annulus `0.65"-1.05"`)
   with exact `PIXAR_SR` `MJy/sr -> uJy -> m_AB` calibration and quadrature `ERR` uncertainties.
5. Renders:
   - `outputs/smacs0723_multiband_rgb_triage.png`: 4x4 true 3-band Lupton RGB cutout board
     (`R=F444W, G=F356W, B=F277W`) with physical `1"` scale bars, `0.35"` aperture circles,
     and vetting/catalog badges.
   - `outputs/smacs0723_nircam_color_sed.png`: NIRCam Color-Color diagram (`F277W-F356W` vs
     `F356W-F444W`) + Multi-Band AB SED curves with 1-sigma error bars.
6. Exports structured JSON + Markdown triage report to `docs/reports/smacs0723_multiband_triage.md`.
"""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from urllib.request import urlretrieve

import astropy.units as u
import matplotlib
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.visualization import make_lupton_rgb
from astropy.wcs import WCS
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from roman_lab import (
    AnomalyCandidate,
    ApertureConfig,
    ArtifactVettingResult,
    BandMosaic,
    CandidateSED,
    CatalogMatch,
    VettingVerdict,
    export_triage_report,
    extract_cutouts,
    measure_multiband_seds,
    vet_multiband_cutout_batch,
)
from roman_lab.catalog_matcher import build_aladin_url, build_esasky_url

STSCI_SMACS_BASE = "https://stpubdata.s3.amazonaws.com/jwst/public/jw02736/L3/t/o001/"
SMACS_BANDS: tuple[tuple[str, str], ...] = (
    ("F277W", "jw02736-o001_t001_nircam_clear-f277w_i2d.fits"),
    ("F356W", "jw02736-o001_t001_nircam_clear-f356w_i2d.fits"),
    ("F444W", "jw02736-o001_t001_nircam_clear-f444w_i2d.fits"),
)
DATA_DIR = Path("data/smacs0723")
OUTPUT_DIR = Path("outputs")
DISCOVERY_JSON = OUTPUT_DIR / "smacs0723_discovery_report.json"
DISCOVERY_MD = Path("docs/reports/smacs0723_discovery_report.md")
TRIAGE_JSON = OUTPUT_DIR / "smacs0723_multiband_triage.json"
TRIAGE_MD = Path("docs/reports/smacs0723_multiband_triage.md")
CUTOUT_SIZE = 64
FIGURE_DPI = 200

# Colorblind-safe Okabe-Ito palette
OKABE_TEAL = "#009E73"
OKABE_ORANGE = "#E69F00"
OKABE_VERMILION = "#D55E00"
OKABE_BLUE = "#0072B2"
OKABE_PURPLE = "#CC79A7"
OKABE_SKY = "#56B4E9"


def ensure_smacs_band_fits(band: str, s3_filename: str) -> Path:
    """Ensure the calibrated SMACS 0723 NIRCam mosaic for ``band`` exists locally."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    local_path = DATA_DIR / f"jw02736_nircam_{band.lower()}_i2d.fits"
    if not local_path.is_file():
        print(f"Downloading {band} from STScI AWS S3 -> {local_path}...", flush=True)
        urlretrieve(f"{STSCI_SMACS_BASE}{s3_filename}", local_path)
    return local_path


def load_band_mosaic(band: str, fits_path: Path) -> BandMosaic:
    """Load memory-mapped SCI, ERR, WHT extensions and WCS header into a BandMosaic."""
    with fits.open(fits_path, memmap=True) as hdul:
        sci = np.asarray(hdul["SCI"].data, dtype=np.float32)
        err = np.asarray(hdul["ERR"].data, dtype=np.float32)
        wht = np.asarray(hdul["WHT"].data, dtype=np.float32)
        header = hdul["SCI"].header.copy()
    return BandMosaic(
        band=band,
        sci=np.nan_to_num(sci, nan=0.0, posinf=0.0, neginf=0.0),
        err=np.nan_to_num(err, nan=0.0, posinf=0.0, neginf=0.0),
        wht=np.nan_to_num(wht, nan=0.0, posinf=0.0, neginf=0.0),
        header=header,
    )


def _load_candidates_from_markdown(
    md_path: Path, f356w_header: fits.Header
) -> list[AnomalyCandidate]:
    """Parse tracked Phase 3 Markdown report as a portable fallback when JSON cache is absent."""
    wcs = WCS(f356w_header).celestial
    candidates: list[AnomalyCandidate] = []
    row_pattern = re.compile(r"^\|\s*#(\d+)\s*\|(.+)\|$")
    for line in md_path.read_text(encoding="utf-8").splitlines():
        match = row_pattern.match(line.strip())
        if not match:
            continue
        rank = int(match.group(1))
        cells = [c.strip() for c in match.group(2).split("|")]
        status = cells[0].replace("**", "").strip()
        ra_deg = float(cells[1])
        dec_deg = float(cells[2])
        score = float(cells[3])
        best_match_raw = cells[4]
        obj_type = cells[5]
        z_raw = cells[6]
        sep_raw = cells[7]

        best_match: CatalogMatch | None = None
        if best_match_raw != "None":
            cat_m = re.match(r"\[(\w+)\]\s+(.+)", best_match_raw)
            catalog = cat_m.group(1) if cat_m else "NED"
            obj_id = cat_m.group(2) if cat_m else best_match_raw
            redshift = float(z_raw) if z_raw not in ("—", "-") else None
            sep = float(sep_raw) if sep_raw not in ("—", "-") else 0.0
            best_match = CatalogMatch(catalog, obj_id, obj_type, sep, redshift=redshift)

        sky = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
        x_px, y_px = wcs.world_to_pixel(sky)
        candidates.append(
            AnomalyCandidate(
                rank=rank,
                ra_deg=ra_deg,
                dec_deg=dec_deg,
                x_px=float(x_px),
                y_px=float(y_px),
                anomaly_score=score,
                status=status,
                best_match=best_match,
                matches=(best_match,) if best_match is not None else (),
                esasky_url=build_esasky_url(ra_deg, dec_deg),
                aladin_url=build_aladin_url(ra_deg, dec_deg),
            )
        )
    return candidates


def load_phase3_candidates(f356w_header: fits.Header) -> list[AnomalyCandidate]:
    """Load the 16 SMACS 0723 candidates from Phase 3 JSON or tracked Markdown report."""
    if DISCOVERY_JSON.is_file():
        raw_rows = json.loads(DISCOVERY_JSON.read_text(encoding="utf-8"))
        candidates: list[AnomalyCandidate] = []
        for row in raw_rows:
            bm_raw = row.get("best_match")
            bm = CatalogMatch(**bm_raw) if bm_raw is not None else None
            matches = tuple(CatalogMatch(**m) for m in row.get("matches", []))
            candidates.append(
                AnomalyCandidate(
                    rank=int(row["rank"]),
                    ra_deg=float(row["ra_deg"]),
                    dec_deg=float(row["dec_deg"]),
                    x_px=float(row["x_px"]),
                    y_px=float(row["y_px"]),
                    anomaly_score=float(row["anomaly_score"]),
                    status=str(row["status"]),
                    best_match=bm,
                    matches=matches,
                    esasky_url=str(row["esasky_url"]),
                    aladin_url=str(row["aladin_url"]),
                )
            )
        return candidates
    return _load_candidates_from_markdown(DISCOVERY_MD, f356w_header)


def extract_wcs_band_cutouts(
    mosaic: BandMosaic,
    sky_coords_deg: list[tuple[float, float]],
    size: int = CUTOUT_SIZE,
) -> np.ndarray:
    """Extract ``(N, size, size)`` cutouts centered on ICRS sky coordinates via WCS."""
    wcs = WCS(mosaic.header).celestial
    sky = SkyCoord(
        ra=[c[0] for c in sky_coords_deg] * u.deg,
        dec=[c[1] for c in sky_coords_deg] * u.deg,
        frame="icrs",
    )
    xs, ys = wcs.world_to_pixel(sky)
    coords_px = [(float(x), float(y)) for x, y in zip(xs, ys, strict=True)]
    return extract_cutouts(mosaic.sci, coords=coords_px, size=size)


def _make_stamp_lupton_rgb(
    r_cut: np.ndarray,
    g_cut: np.ndarray,
    b_cut: np.ndarray,
) -> np.ndarray:
    """Build a locally background-subtracted Lupton asinh RGB stamp (R=F444W, G=F356W, B=F277W)."""
    r_bg = float(np.percentile(r_cut, 25.0))
    g_bg = float(np.percentile(g_cut, 25.0))
    b_bg = float(np.percentile(b_cut, 25.0))
    r_sub = np.clip(r_cut - r_bg, 0.0, None)
    g_sub = np.clip(g_cut - g_bg, 0.0, None)
    b_sub = np.clip(b_cut - b_bg, 0.0, None)

    stacked = np.concatenate([r_sub.ravel(), g_sub.ravel(), b_sub.ravel()])
    stretch = max(float(np.percentile(stacked, 98.0)) * 0.45, 0.05)
    return make_lupton_rgb(r_sub, g_sub, b_sub, Q=6.0, stretch=stretch)


def save_multiband_rgb_triage_board(
    cutouts_by_band: dict[str, np.ndarray],
    candidates: list[AnomalyCandidate],
    vetting_results: list[ArtifactVettingResult],
    seds: list[CandidateSED],
    pixel_scale_arcsec: float,
    aperture_radius_arcsec: float,
    output_path: Path,
) -> None:
    """Render a 4x4 true 3-band JWST NIRCam RGB cutout triage gallery with scale bars & badges."""
    fig, axes = plt.subplots(4, 4, figsize=(13.2, 13.8), dpi=FIGURE_DPI, layout="constrained")
    ap_radius_px = aperture_radius_arcsec / pixel_scale_arcsec
    scale_bar_px = 1.0 / pixel_scale_arcsec
    center_px = (CUTOUT_SIZE - 1) * 0.5

    for idx, ax in enumerate(axes.flat):
        if idx >= len(candidates):
            ax.axis("off")
            continue

        cand = candidates[idx]
        vet = vetting_results[idx]
        sed = seds[idx]

        rgb = _make_stamp_lupton_rgb(
            cutouts_by_band["F444W"][idx],
            cutouts_by_band["F356W"][idx],
            cutouts_by_band["F277W"][idx],
        )
        ax.imshow(rgb, origin="lower")

        # Draw forced photometric sky-aperture circle (0.35" radius).
        ap_circle = Circle(
            (center_px, center_px),
            radius=ap_radius_px,
            fill=False,
            edgecolor="#FFFFFF",
            linewidth=1.1,
            linestyle="--",
            alpha=0.85,
        )
        ax.add_patch(ap_circle)

        # Draw 1.0" physical scale bar at bottom-left.
        bar_x0, bar_y0 = 4.0, 5.0
        ax.plot(
            [bar_x0, bar_x0 + scale_bar_px],
            [bar_y0, bar_y0],
            color="#FFFFFF",
            linewidth=2.0,
        )
        ax.text(
            bar_x0 + scale_bar_px * 0.5,
            bar_y0 + 2.2,
            '1"',
            color="#FFFFFF",
            fontsize=7.0,
            fontweight="bold",
            ha="center",
            va="bottom",
        )

        # Color + linestyle redundant encoding for accessibility.
        if vet.verdict == VettingVerdict.SPIKE_CONTAMINATED:
            border_color = OKABE_VERMILION
            line_style = "--"
            badge = f"SPIKE ({vet.dominant_angle_deg:.0f}°)"
            title_color = "#8B2500"
        elif cand.best_match is not None:
            border_color = OKABE_TEAL
            line_style = "-"
            z_tag = (
                f" z={cand.best_match.redshift:.2f}" if cand.best_match.redshift is not None else ""
            )
            badge = f"KNOWN {cand.best_match.object_type}{z_tag}"
            title_color = "#005A40"
        else:
            border_color = OKABE_ORANGE
            line_style = "-"
            badge = "UNCATALOGED CLEAN"
            title_color = "#7A4F00"

        f356 = sed.bands["F356W"]
        mag_str = (
            f"F356W={f356.ab_mag:.2f}"
            if f356.ab_mag is not None
            else f"F356W>{f356.upper_limit_ab_mag:.1f}"
        )
        c_277_444 = sed.colors.get("F277W-F444W")
        color_str = f"277-444={c_277_444:+.2f}" if c_277_444 is not None else "277-444=N/A"
        short_class = sed.sed_class.value.replace("EXTREMELY_RED_OBJECT", "ERO").replace(
            "DROPOUT_CANDIDATE", "DROPOUT"
        )

        ax.set_title(
            f"#{cand.rank} {badge}\n{mag_str} | {color_str} [{short_class}]",
            fontsize=7.6,
            color=title_color,
            fontweight="bold",
        )
        for spine in ax.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linestyle(line_style)
            spine.set_linewidth(2.6)
        ax.set_xticks([])
        ax.set_yticks([])

    clean_n = sum(1 for v in vetting_results if v.verdict == VettingVerdict.CLEAN_ASTRO)
    spike_n = sum(1 for v in vetting_results if v.verdict == VettingVerdict.SPIKE_CONTAMINATED)
    fig.suptitle(
        "SMACS 0723 Deep Field — 3-Band JWST NIRCam RGB (R=F444W, G=F356W, B=F277W) "
        "& Automated Vetting\n"
        f"Solid Teal = Known NED | Solid Amber = Uncataloged Clean ({clean_n} total clean) | "
        f'Dashed Vermilion = Spike Flagged ({spike_n}) | White Dashed = 0.35" Aperture',
        fontsize=11.0,
        fontweight="bold",
    )
    fig.savefig(output_path)
    plt.close(fig)


def save_color_and_sed_diagnostics(
    candidates: list[AnomalyCandidate],
    vetting_results: list[ArtifactVettingResult],
    seds: list[CandidateSED],
    output_path: Path,
) -> None:
    """Render publication-ready NIRCam Color-Color diagram and multi-band AB SED panel."""
    fig, (ax_cc, ax_sed) = plt.subplots(
        1, 2, figsize=(13.5, 5.8), dpi=FIGURE_DPI, layout="constrained"
    )

    # Panel A: NIRCam Color-Color Diagram (F277W-F356W vs F356W-F444W)
    xs_all: list[float] = []
    ys_all: list[float] = []
    for sed in seds:
        c1 = sed.colors.get("F277W-F356W")
        c2 = sed.colors.get("F356W-F444W")
        if c1 is not None and c2 is not None:
            xs_all.append(c1)
            ys_all.append(c2)

    x_lo = min(-0.8, min(xs_all, default=-0.5) - 0.35)
    x_hi = max(1.4, max(xs_all, default=1.0) + 0.35)
    y_lo = min(-0.8, min(ys_all, default=-0.5) - 0.35)
    y_hi = max(1.4, max(ys_all, default=1.0) + 0.35)

    # Diagonal regime lines where (F277W-F356W) + (F356W-F444W) = F277W - F444W = const.
    grid_x = np.linspace(x_lo, x_hi, 200)
    ax_cc.fill_between(
        grid_x,
        1.0 - grid_x,
        y_hi,
        color="#FCE4D6",
        alpha=0.45,
        zorder=0,
        label="Extremely Red (F277W−F444W ≥ 1.0)",
    )
    ax_cc.plot(grid_x, 1.0 - grid_x, color=OKABE_VERMILION, linestyle="--", linewidth=1.2, zorder=1)
    ax_cc.plot(
        grid_x,
        0.3 - grid_x,
        color="#666666",
        linestyle=":",
        linewidth=1.1,
        zorder=1,
        label="Red Galaxy boundary (≥ 0.3)",
    )
    ax_cc.axhline(0.0, color="#CCCCCC", linewidth=0.8, zorder=0)
    ax_cc.axvline(0.0, color="#CCCCCC", linewidth=0.8, zorder=0)

    for cand, vet, sed in zip(candidates, vetting_results, seds, strict=True):
        c1 = sed.colors.get("F277W-F356W")
        c2 = sed.colors.get("F356W-F444W")
        e1 = sed.color_errs.get("F277W-F356W") or 0.0
        e2 = sed.color_errs.get("F356W-F444W") or 0.0
        if c1 is None or c2 is None:
            continue

        if vet.verdict == VettingVerdict.SPIKE_CONTAMINATED:
            color, marker, ms = OKABE_VERMILION, "X", 8.5
        elif cand.best_match is not None:
            color, marker, ms = OKABE_TEAL, "o", 7.8
        else:
            color, marker, ms = OKABE_BLUE, "D", 7.5

        ax_cc.errorbar(
            c1,
            c2,
            xerr=e1,
            yerr=e2,
            fmt=marker,
            color=color,
            ecolor=color,
            markersize=ms,
            markeredgecolor="#111111",
            markeredgewidth=0.7,
            elinewidth=1.0,
            capsize=2.5,
            zorder=4,
        )
        z_suffix = (
            f" (z={cand.best_match.redshift:.2f})"
            if cand.best_match is not None and cand.best_match.redshift is not None
            else ""
        )
        label_offsets: dict[int, tuple[int, int]] = {
            1: (7, -11),
            2: (7, -4),
            3: (-20, -14),
            4: (7, 3),
            5: (-18, 10),
            6: (7, 4),
            7: (6, 9),
            8: (-24, 6),
            9: (-52, 8),
            10: (7, -8),
            11: (8, -11),
            12: (9, 2),
            13: (-24, 6),
            14: (8, -2),
            15: (7, 4),
            16: (8, 8),
        }
        dx_pt, dy_pt = label_offsets.get(cand.rank, (6, 4))
        ax_cc.annotate(
            f"#{cand.rank}{z_suffix}",
            xy=(c1, c2),
            xytext=(dx_pt, dy_pt),
            textcoords="offset points",
            fontsize=7.3,
            fontweight="bold",
            color="#222222",
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.6}
            if abs(dx_pt) > 15 or abs(dy_pt) > 9
            else None,
        )

    ax_cc.set_xlim(x_lo, x_hi)
    ax_cc.set_ylim(y_lo, y_hi)
    ax_cc.set_xlabel("F277W − F356W (AB mag)", fontsize=10.5, fontweight="bold")
    ax_cc.set_ylabel("F356W − F444W (AB mag)", fontsize=10.5, fontweight="bold")
    ax_cc.set_title(
        "JWST NIRCam LW Color-Color Diagram (1σ errors)", fontsize=11.0, fontweight="bold"
    )
    ax_cc.grid(True, linestyle="--", alpha=0.25)

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=OKABE_TEAL,
            markeredgecolor="#111111",
            markersize=7.5,
            label="Known NED (Clean)",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            color="w",
            markerfacecolor=OKABE_BLUE,
            markeredgecolor="#111111",
            markersize=7.0,
            label="Uncataloged (Clean)",
        ),
        Line2D(
            [0],
            [0],
            marker="X",
            color="w",
            markerfacecolor=OKABE_VERMILION,
            markeredgecolor="#111111",
            markersize=8.0,
            label="Spike-Contaminated",
        ),
        Line2D(
            [0],
            [0],
            color=OKABE_VERMILION,
            linestyle="--",
            linewidth=1.3,
            label="ERO cut (F277W−F444W ≥ 1.0)",
        ),
    ]
    ax_cc.legend(handles=legend_handles, loc="upper left", fontsize=8.0, framealpha=0.92)

    # Panel B: Multi-Band AB Magnitude SEDs for top clean uncataloged candidates + z=3.23 reference
    ordered_bands = ["F277W", "F356W", "F444W"]
    wavelengths = [seds[0].bands[b].wavelength_um for b in ordered_bands]

    # Pick reddest clean uncataloged candidates (up to 5) + known z=3.23 G_Lens (#9) as benchmark.
    clean_uncat_indices = [
        i
        for i, (c, v) in enumerate(zip(candidates, vetting_results, strict=True))
        if c.best_match is None and v.verdict == VettingVerdict.CLEAN_ASTRO
    ]
    clean_uncat_indices.sort(
        key=lambda i: (
            seds[i].colors.get("F277W-F444W")
            if seds[i].colors.get("F277W-F444W") is not None
            else -99.0
        ),
        reverse=True,
    )
    selected_indices = clean_uncat_indices[:5]
    # Add highest-z known lens reference (#9, z=3.230) if present.
    known_ref = [
        i
        for i, c in enumerate(candidates)
        if c.best_match is not None and (c.best_match.redshift or 0.0) >= 3.0
    ]
    for k_idx in known_ref[:1]:
        if k_idx not in selected_indices:
            selected_indices.append(k_idx)

    sed_palette = [OKABE_BLUE, OKABE_ORANGE, OKABE_PURPLE, OKABE_SKY, "#444444", OKABE_TEAL]
    sed_markers = ["D", "s", "^", "v", "P", "o"]

    for slot, idx in enumerate(selected_indices):
        cand = candidates[idx]
        sed = seds[idx]
        color = OKABE_TEAL if cand.best_match is not None else sed_palette[slot % len(sed_palette)]
        marker = "o" if cand.best_match is not None else sed_markers[slot % len(sed_markers)]
        ls = "--" if cand.best_match is not None else "-"

        xs_det: list[float] = []
        ys_det: list[float] = []
        yerrs_det: list[float] = []
        for wl, bname in zip(wavelengths, ordered_bands, strict=True):
            meas = sed.bands[bname]
            if meas.is_detection and meas.ab_mag is not None:
                xs_det.append(wl)
                ys_det.append(meas.ab_mag)
                yerrs_det.append(meas.ab_mag_err or 0.0)
            elif meas.upper_limit_ab_mag is not None:
                ax_sed.errorbar(
                    wl,
                    meas.upper_limit_ab_mag,
                    yerr=0.35,
                    lolims=True,
                    fmt="none",
                    ecolor=color,
                    elinewidth=1.4,
                    capsize=3.0,
                )

        c277_444 = sed.colors.get("F277W-F444W")
        c_tag = f" (277−444={c277_444:+.2f})" if c277_444 is not None else ""
        if cand.best_match is not None and cand.best_match.redshift is not None:
            label = f"#{cand.rank} KNOWN G_Lens z={cand.best_match.redshift:.2f}{c_tag}"
        else:
            label = f"#{cand.rank} Uncat [{sed.sed_class.value}]{c_tag}"

        if xs_det:
            ax_sed.errorbar(
                xs_det,
                ys_det,
                yerr=yerrs_det,
                fmt=marker,
                linestyle=ls,
                linewidth=1.8,
                markersize=7.0,
                color=color,
                markeredgecolor="#111111",
                markeredgewidth=0.6,
                capsize=3.0,
                label=label,
            )

    ax_sed.invert_yaxis()
    y_bot, y_top = ax_sed.get_ylim()
    ax_sed.set_ylim(y_bot + 0.05, y_top - 0.34)
    ax_sed.set_xticks(wavelengths)
    ax_sed.set_xticklabels(
        [f"{b}\n({w:.2f} µm)" for b, w in zip(ordered_bands, wavelengths, strict=True)]
    )
    ax_sed.set_xlabel("JWST NIRCam Filter Pivot Wavelength", fontsize=10.5, fontweight="bold")
    ax_sed.set_ylabel("Forced Aperture AB Magnitude (brighter ↑)", fontsize=10.5, fontweight="bold")
    ax_sed.set_title(
        "Multi-Band AB SEDs: Top Clean Uncataloged vs. z=3.23 Lens",
        fontsize=11.0,
        fontweight="bold",
    )
    ax_sed.grid(True, linestyle="--", alpha=0.25)
    ax_sed.legend(loc="upper center", ncol=2, fontsize=7.0, framealpha=0.95)

    fig.suptitle(
        "SMACS 0723 Deep Field — Calibrated JWST NIRCam Forced AB Photometry & Color Diagnostics\n"
        'WCS SkyCircularAperture (r = 0.35") with local sigma-clipped sky annulus (0.65"–1.05") '
        "& FITS PIXAR_SR calibration",
        fontsize=11.2,
        fontweight="bold",
    )
    fig.savefig(output_path)
    plt.close(fig)


def run_candidate_triage() -> None:
    """Execute automated diffraction-spike vetting and 3-band NIRCam AB photometry on SMACS 0723."""
    t0 = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    mosaics: list[BandMosaic] = []
    for band, s3_filename in SMACS_BANDS:
        fits_path = ensure_smacs_band_fits(band, s3_filename)
        mosaic = load_band_mosaic(band, fits_path)
        mosaics.append(mosaic)
        print(
            f"Loaded {band}: shape={mosaic.sci.shape} | "
            f"PIXAR_SR={mosaic.header.get('PIXAR_SR'):.3e}"
        )

    mosaic_by_band = {m.band: m for m in mosaics}
    f356w = mosaic_by_band["F356W"]
    candidates = load_phase3_candidates(f356w.header)
    sky_coords = [(c.ra_deg, c.dec_deg) for c in candidates]
    print(f"Loaded {len(candidates)} Phase 3 SMACS 0723 candidates for multi-band triage.")

    # Extract WCS-centered cutouts in all 3 bands + WHT mask on F356W for artifact vetting.
    cutouts_by_band = {
        m.band: extract_wcs_band_cutouts(m, sky_coords, size=CUTOUT_SIZE) for m in mosaics
    }
    wht_pos = (f356w.wht > 0.0) if f356w.wht is not None else np.ones_like(f356w.sci, dtype=bool)
    f356w_wcs = WCS(f356w.header).celestial
    sky_obj = SkyCoord(
        ra=[c[0] for c in sky_coords] * u.deg,
        dec=[c[1] for c in sky_coords] * u.deg,
        frame="icrs",
    )
    xs_f356, ys_f356 = f356w_wcs.world_to_pixel(sky_obj)
    f356_px = [(float(x), float(y)) for x, y in zip(xs_f356, ys_f356, strict=True)]
    valid_cutouts = (
        extract_cutouts(wht_pos.astype(np.float32), coords=f356_px, size=CUTOUT_SIZE) > 0.5
    )

    vetting_results = vet_multiband_cutout_batch(cutouts_by_band, valid_masks=valid_cutouts)

    ap_config = ApertureConfig(
        radius_arcsec=0.35,
        annulus_r_in_arcsec=0.65,
        annulus_r_out_arcsec=1.05,
        snr_detection_threshold=3.0,
    )
    seds = measure_multiband_seds(mosaics, sky_coords, config=ap_config)

    print("\n--- SMACS 0723 Candidate Vetting & 3-Band NIRCam AB Photometry ---")
    for cand, vet, sed in zip(candidates, vetting_results, seds, strict=True):
        m277 = sed.bands["F277W"]
        m356 = sed.bands["F356W"]
        m444 = sed.bands["F444W"]
        s277 = (
            f"{m277.ab_mag:.2f}" if m277.ab_mag is not None else f">{m277.upper_limit_ab_mag:.2f}"
        )
        s356 = (
            f"{m356.ab_mag:.2f}" if m356.ab_mag is not None else f">{m356.upper_limit_ab_mag:.2f}"
        )
        s444 = (
            f"{m444.ab_mag:.2f}" if m444.ab_mag is not None else f">{m444.upper_limit_ab_mag:.2f}"
        )
        c277_444 = sed.colors.get("F277W-F444W")
        c_str = f"{c277_444:+.2f}" if c277_444 is not None else "  N/A"
        print(
            f"  #{cand.rank:2d} [{cand.status[:5]:5s}] {vet.verdict.value:18s} "
            f"(lin={vet.spike_linearity_score:4.2f}, brd={vet.border_continuation_ratio:4.2f}, "
            f"occ={vet.chord_occupancy:4.2f}, ang={vet.dominant_angle_deg:5.1f}°) | "
            f"F277W={s277:>6s} F356W={s356:>6s} F444W={s444:>6s} | "
            f"277-444={c_str} | {sed.sed_class.value}"
        )

    export_triage_report(
        candidates,
        vetting_results,
        seds,
        json_path=TRIAGE_JSON,
        markdown_path=TRIAGE_MD,
        title=(
            "SMACS 0723 Deep Field — Automated Spike Vetting & 3-Band JWST NIRCam AB Triage Report"
        ),
    )

    pixar_a2 = float(f356w.header.get("PIXAR_A2", 0.003957))
    pixel_scale_arcsec = math.sqrt(pixar_a2)

    rgb_board_path = OUTPUT_DIR / "smacs0723_multiband_rgb_triage.png"
    save_multiband_rgb_triage_board(
        cutouts_by_band=cutouts_by_band,
        candidates=candidates,
        vetting_results=vetting_results,
        seds=seds,
        pixel_scale_arcsec=pixel_scale_arcsec,
        aperture_radius_arcsec=ap_config.radius_arcsec,
        output_path=rgb_board_path,
    )

    diag_path = OUTPUT_DIR / "smacs0723_nircam_color_sed.png"
    save_color_and_sed_diagnostics(
        candidates=candidates,
        vetting_results=vetting_results,
        seds=seds,
        output_path=diag_path,
    )

    print(f"\nCompleted Phase 4 multi-band triage in {time.perf_counter() - t0:.2f}s:")
    print(f"  - JSON report: {TRIAGE_JSON}")
    print(f"  - Markdown report: {TRIAGE_MD}")
    print(f"  - 3-band RGB board: {rgb_board_path}")
    print(f"  - Color-Color + SED figure: {diag_path}")


if __name__ == "__main__":
    run_candidate_triage()
