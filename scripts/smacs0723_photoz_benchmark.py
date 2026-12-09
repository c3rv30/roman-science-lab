"""Phase 5: Real 6-band JWST NIRCam early-universe (z = 1.08 to 8.50) photo-z benchmark.

Combines locally cached NIRCam Long-Wavelength mosaics (`F277W`, `F356W`, `F444W`) with
zero-disk HTTP Range byte-streamed sub-mosaics from STScI's 1.68 GB Short-Wavelength
mosaics (`F090W`, `F150W`, `F200W`) to measure true 6-band (`0.90 um -> 4.42 um`) forced
sky-aperture AB SEDs and Bayesian photometric redshifts across 8 spectroscopically
confirmed SMACS 0723 galaxies up to `z_spec = 8.496` (~13.1 Gyr lookback time).
"""

from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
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

from roman_lab import (
    ApertureConfig,
    BandMosaic,
    CandidateSED,
    PhotoZConfig,
    PhotoZEstimate,
    RemoteFITSIndex,
    estimate_candidate_photoz,
    index_remote_fits,
    measure_multiband_seds,
    stream_remote_band_submosaic,
)

STSCI_SMACS_BASE = "https://stpubdata.s3.amazonaws.com/jwst/public/jw02736/L3/t/o001/"
SMACS_BANDS: tuple[tuple[str, str], ...] = (
    ("F277W", "jw02736-o001_t001_nircam_clear-f277w_i2d.fits"),
    ("F356W", "jw02736-o001_t001_nircam_clear-f356w_i2d.fits"),
    ("F444W", "jw02736-o001_t001_nircam_clear-f444w_i2d.fits"),
)
SW_REMOTE_BANDS: tuple[tuple[str, str], ...] = (
    ("F090W", f"{STSCI_SMACS_BASE}jw02736-o001_t001_nircam_clear-f090w_i2d.fits"),
    ("F150W", f"{STSCI_SMACS_BASE}jw02736-o001_t001_nircam_clear-f150w_i2d.fits"),
    ("F200W", f"{STSCI_SMACS_BASE}jw02736-o001_t001_nircam_clear-f200w_i2d.fits"),
)
ALL_6_BANDS: tuple[str, ...] = ("F090W", "F150W", "F200W", "F277W", "F356W", "F444W")
DATA_DIR = Path("data/smacs0723")
OUTPUT_DIR = Path("outputs")
REPORT_MD = Path("docs/reports/smacs0723_photoz_benchmark.md")
FIGURE_DPI = 200


def ensure_smacs_band_fits(band: str, s3_filename: str) -> Path:
    """Ensure the calibrated SMACS 0723 NIRCam LW mosaic for ``band`` exists locally."""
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


OKABE_TEAL = "#009E73"
OKABE_BLUE = "#0072B2"
OKABE_VERMILION = "#D55E00"
OKABE_ORANGE = "#E69F00"
OKABE_PURPLE = "#CC79A7"


@dataclass(frozen=True)
class SpectroscopicTarget:
    """Published JWST/MUSE spectroscopic galaxy inside Webb's First Deep Field."""

    label: str
    ned_name: str
    z_spec: float
    ra_deg: float
    dec_deg: float
    aperture_arcsec: float = 0.22


BENCHMARK_TARGETS: tuple[SpectroscopicTarget, ...] = (
    SpectroscopicTarget(
        "JWST ERO 04590",
        "[DMD2023] 34086 (NIRSpec)",
        8.4959,
        110.859375,
        -73.449147,
        0.22,
    ),
    SpectroscopicTarget(
        "JWST ERO 06355",
        "[BIO2023] S0723 Z-3226926062 (NIRSpec)",
        7.6636,
        110.844625,
        -73.435058,
        0.22,
    ),
    SpectroscopicTarget(
        "JWST ERO 10612",
        "[BIO2023] S0723 Z-3201526042 (NIRSpec)",
        7.6588,
        110.834000,
        -73.434514,
        0.22,
    ),
    SpectroscopicTarget(
        "JWST ERO 05144",
        "SMACS J0723:[NDA2023] 07261 (NIRSpec)",
        6.3787,
        110.839671,
        -73.445358,
        0.22,
    ),
    SpectroscopicTarget(
        "SMACS #9 G_Lens",
        "SMACS J0723-73:[MJR2023] 013.4",
        3.2300,
        110.832372,
        -73.454470,
        0.25,
    ),
    SpectroscopicTarget(
        "SMACS WDF-C-2420",
        "[MS2023] WDF-C-2420 (NIRSpec)",
        2.7412,
        110.858167,
        -73.444417,
        0.28,
    ),
    SpectroscopicTarget(
        "SMACS #5 Giant Arc",
        "SMACS J0723-7327:[ICR2022] 321",
        1.5000,
        110.799133,
        -73.448069,
        0.35,
    ),
    SpectroscopicTarget(
        "SMACS #1 Stretch",
        "SMACS J0723:[NDA2023] 00680.3",
        1.0819,
        110.871246,
        -73.455320,
        0.35,
    ),
)


def refine_sky_peak_on_f356w(
    f356w: BandMosaic,
    ra_deg: float,
    dec_deg: float,
    search_radius_px: int = 4,
) -> tuple[float, float]:
    """Snap literature catalog coordinates onto the local high-pass F356W knot peak."""
    from scipy.ndimage import gaussian_filter

    wcs = WCS(f356w.header).celestial
    px, py = wcs.world_to_pixel(SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs"))
    cx = int(round(float(px)))
    cy = int(round(float(py)))
    pad = search_radius_px + 10
    y0 = max(0, cy - pad)
    y1 = min(f356w.sci.shape[0], cy + pad + 1)
    x0 = max(0, cx - pad)
    x1 = min(f356w.sci.shape[1], cx + pad + 1)
    patch = f356w.sci[y0:y1, x0:x1]
    hp_patch = patch - gaussian_filter(patch, sigma=2.5)

    sy0 = max(0, (cy - search_radius_px) - y0)
    sy1 = min(hp_patch.shape[0], (cy + search_radius_px + 1) - y0)
    sx0 = max(0, (cx - search_radius_px) - x0)
    sx1 = min(hp_patch.shape[1], (cx + search_radius_px + 1) - x0)
    sub = hp_patch[sy0:sy1, sx0:sx1]
    dy, dx = np.unravel_index(int(np.argmax(sub)), sub.shape)
    sky = wcs.pixel_to_world(float(x0 + sx0 + dx), float(y0 + sy0 + dy))
    return float(sky.ra.deg), float(sky.dec.deg)


def crop_local_submosaic(
    mosaic: BandMosaic,
    ra_deg: float,
    dec_deg: float,
    half_size_arcsec: float = 1.6,
) -> np.ndarray:
    """Extract a local sky-centered stamp of physical half-width ``half_size_arcsec``."""
    wcs = WCS(mosaic.header).celestial
    pixar_a2 = float(mosaic.header.get("PIXAR_A2", 0.003957))
    scale = math.sqrt(pixar_a2)
    half_px = max(6, int(round(half_size_arcsec / scale)))
    px, py = wcs.world_to_pixel(SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs"))
    cx, cy = int(round(float(px))), int(round(float(py)))
    h, w = mosaic.sci.shape
    stamp = np.zeros((2 * half_px + 1, 2 * half_px + 1), dtype=np.float32)
    for sy, iy in enumerate(range(cy - half_px, cy + half_px + 1)):
        if 0 <= iy < h:
            for sx, ix in enumerate(range(cx - half_px, cx + half_px + 1)):
                if 0 <= ix < w:
                    stamp[sy, sx] = mosaic.sci[iy, ix]
    return stamp


def save_early_universe_dropout_figure(
    targets: list[SpectroscopicTarget],
    stamps_by_target: list[dict[str, np.ndarray]],
    seds_6band: list[CandidateSED],
    pzs_6band: list[PhotoZEstimate],
    output_path: Path,
) -> None:
    """Render 6-filter JWST dropout stamps + calibrated AB SED + Bayesian P(z) for 4 galaxies."""
    showcase_indices = [0, 1, 3, 6]  # z=8.50, z=7.66, z=6.38, and z=1.50 giant arc contrast
    fig = plt.figure(figsize=(14.5, 11.2), dpi=FIGURE_DPI, layout="constrained")
    gs = fig.add_gridspec(len(showcase_indices), 8, width_ratios=[1, 1, 1, 1, 1, 1, 2.3, 1.9])

    for row_i, idx in enumerate(showcase_indices):
        tgt = targets[idx]
        stamps = stamps_by_target[idx]
        sed = seds_6band[idx]
        pz = pzs_6band[idx]

        # Joint robust background subtraction & scaling across the 6 stamps so dropouts look true!
        sub_stamps: dict[str, np.ndarray] = {}
        ref_peaks: list[float] = []
        for bname in ALL_6_BANDS:
            raw = stamps[bname]
            med = float(np.median(raw))
            mad_sig = max(1.4826 * float(np.median(np.abs(raw - med))), 1e-4)
            # Normalize in units of local sky sigma so SW and LW depths compare fairly!
            snr_map = (raw - med) / mad_sig
            sub_stamps[bname] = snr_map
            h, w = snr_map.shape
            core = snr_map[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3]
            ref_peaks.append(float(np.percentile(core, 96.0)))
        vmax_snr = max(8.0, min(28.0, max(ref_peaks) * 0.85))

        for col_b, bname in enumerate(ALL_6_BANDS):
            ax_st = fig.add_subplot(gs[row_i, col_b])
            ax_st.imshow(
                np.arcsinh(np.clip(sub_stamps[bname], -1.5, vmax_snr) / 2.5),
                origin="lower",
                cmap="inferno",
                vmin=-0.4,
                vmax=float(np.arcsinh(vmax_snr / 2.5)),
            )
            meas = sed.bands[bname]
            is_drop = not meas.is_detection
            border_c = OKABE_VERMILION if is_drop else OKABE_TEAL
            for sp in ax_st.spines.values():
                sp.set_edgecolor(border_c)
                sp.set_linewidth(2.2)
                sp.set_linestyle("--" if is_drop else "-")
            snr_label = f"S/N={meas.snr:.1f}" if meas.is_detection else "DROPOUT (<3σ)"
            top_hdr = f"{bname}\n" if row_i == 0 else ""
            ax_st.set_title(
                f"{top_hdr}{snr_label}",
                fontsize=7.4,
                fontweight="bold",
                color=OKABE_VERMILION if is_drop else "#111111",
            )
            if col_b == 0:
                ax_st.set_ylabel(
                    f"{tgt.label}\n(z_spec = {tgt.z_spec:.3f})",
                    fontsize=8.3,
                    fontweight="bold",
                )
            ax_st.set_xticks([])
            ax_st.set_yticks([])

        # Column 6: Observed 6-band uJy SED + best-fit redshifted template
        ax_sed = fig.add_subplot(gs[row_i, 6])
        waves = [sed.bands[b].wavelength_um for b in ALL_6_BANDS]
        obs_f = [sed.bands[b].flux_ujy for b in ALL_6_BANDS]
        obs_e = [sed.bands[b].flux_err_ujy for b in ALL_6_BANDS]
        mod_f = [pz.model_fluxes_ujy[b] for b in ALL_6_BANDS]

        ax_sed.axhline(0.0, color="#BBBBBB", linestyle=":", linewidth=0.9)
        ax_sed.plot(
            waves,
            mod_f,
            color=OKABE_BLUE,
            linewidth=1.8,
            marker="s",
            markersize=4.2,
            alpha=0.85,
            label=f"Model (z={pz.z_best:.2f})",
        )
        ax_sed.errorbar(
            waves,
            obs_f,
            yerr=obs_e,
            fmt="o",
            color=OKABE_VERMILION,
            ecolor="#333333",
            markersize=5.5,
            markeredgecolor="#111111",
            markeredgewidth=0.6,
            capsize=2.5,
            label="JWST 6-band F_ν",
        )
        if row_i == 0:
            ax_sed.set_title("6-Band Calibrated SED (µJy)", fontsize=9.2, fontweight="bold")
        if row_i == len(showcase_indices) - 1:
            ax_sed.set_xlabel("Wavelength (µm)", fontsize=8.5, fontweight="bold")
        ax_sed.set_ylabel("F_ν (µJy)", fontsize=8.0)
        ax_sed.tick_params(labelsize=7.5)
        ax_sed.grid(True, linestyle="--", alpha=0.25)
        ax_sed.legend(loc="upper left", fontsize=6.8, framealpha=0.9)

        # Column 7: Bayesian P(z) posterior vs. true NIRSpec spectroscopic redshift
        ax_pz = fig.add_subplot(gs[row_i, 7])
        zg = np.array(pz.z_grid)
        post = np.array(pz.posterior)
        ax_pz.fill_between(zg, 0.0, post, color=OKABE_BLUE, alpha=0.28)
        ax_pz.plot(zg, post, color=OKABE_BLUE, linewidth=1.6, label=f"z_phot={pz.z_best:.2f}")
        ax_pz.axvline(
            tgt.z_spec,
            color=OKABE_VERMILION,
            linestyle="--",
            linewidth=1.8,
            label=f"z_spec={tgt.z_spec:.2f}",
        )
        ax_pz.set_xlim(0.0, 12.5)
        if row_i == 0:
            ax_pz.set_title("Bayesian Photo-z P(z)", fontsize=9.2, fontweight="bold")
        if row_i == len(showcase_indices) - 1:
            ax_pz.set_xlabel("Redshift z", fontsize=8.5, fontweight="bold")
        ax_pz.set_yticks([])
        ax_pz.tick_params(labelsize=7.5)
        ax_pz.grid(True, linestyle="--", alpha=0.25)
        ax_pz.legend(loc="upper right", fontsize=6.8, framealpha=0.9)

    fig.suptitle(
        "Webb's First Deep Field (SMACS 0723) — Real 6-Band JWST NIRCam Lyman-Break Dropouts "
        "(z_spec = 6.38 to 8.50) vs. z = 1.50 Giant Lensing Arc\n"
        "Zero-Disk Cloud S3 Byte-Streamed SW (F090W/F150W/F200W) + Local LW (F277W/F356W/F444W) "
        "| Forced WCS Aperture SEDs & Bayesian Photo-z",
        fontsize=11.0,
        fontweight="bold",
    )
    fig.savefig(output_path)
    plt.close(fig)


def save_photoz_validation_figure(
    targets: list[SpectroscopicTarget],
    pzs_3band: list[PhotoZEstimate],
    pzs_6band: list[PhotoZEstimate],
    output_path: Path,
) -> None:
    """Render z_phot vs. z_spec validation plot + 3-band vs. 6-band P(z) collapse comparison."""
    fig, (ax_val, ax_cmp) = plt.subplots(
        1, 2, figsize=(13.2, 5.6), dpi=FIGURE_DPI, layout="constrained"
    )

    z_specs = np.array([t.z_spec for t in targets])
    z_phots = np.array([p.z_best for p in pzs_6band])
    dz_norm = (z_phots - z_specs) / (1.0 + z_specs)
    nmad = 1.4826 * float(np.median(np.abs(dz_norm - np.median(dz_norm))))
    outlier_frac = float(np.mean(np.abs(dz_norm) > 0.15)) * 100.0

    z_line = np.linspace(0.0, 10.0, 200)
    ax_val.plot(z_line, z_line, color="#222222", linewidth=1.4, label="1:1 Exact (z_phot = z_spec)")
    ax_val.fill_between(
        z_line,
        z_line - 0.15 * (1.0 + z_line),
        z_line + 0.15 * (1.0 + z_line),
        color=OKABE_TEAL,
        alpha=0.14,
        label="±0.15(1 + z) standard envelope",
    )

    for tgt, pz in zip(targets, pzs_6band, strict=True):
        yerr_lo = max(0.0, pz.z_best - pz.z_low_68)
        yerr_hi = max(0.0, pz.z_high_68 - pz.z_best)
        is_highz = tgt.z_spec >= 5.0
        color = OKABE_VERMILION if is_highz else OKABE_BLUE
        marker = "D" if is_highz else "o"
        ax_val.errorbar(
            tgt.z_spec,
            pz.z_best,
            yerr=[[yerr_lo], [yerr_hi]],
            fmt=marker,
            color=color,
            ecolor=color,
            markersize=7.8,
            markeredgecolor="#111111",
            markeredgewidth=0.7,
            elinewidth=1.3,
            capsize=3.0,
            zorder=4,
        )
        short = tgt.label.replace("JWST ", "").replace("SMACS ", "")
        label_offsets: dict[str, tuple[int, int]] = {
            "ERO 04590": (7, 7),
            "ERO 06355": (-58, 8),
            "ERO 10612": (-58, -11),
            "ERO 05144": (7, -9),
            "#9 G_Lens": (7, 6),
            "WDF-C-2420": (-62, 8),
            "#5 Giant Arc": (7, -10),
            "#1 Stretch": (-10, -14),
        }
        offset = label_offsets.get(short, (6, 5))
        ax_val.annotate(
            short,
            xy=(tgt.z_spec, pz.z_best),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.5,
            fontweight="bold",
        )

    ax_val.set_xlim(0.4, 9.8)
    ax_val.set_ylim(0.2, 10.6)
    ax_val.set_xlabel(
        "Spectroscopic Redshift z_spec (JWST NIRSpec / MUSE)", fontsize=10.2, fontweight="bold"
    )
    ax_val.set_ylabel(
        "6-Band JWST NIRCam Photometric Redshift z_phot", fontsize=10.2, fontweight="bold"
    )
    ax_val.set_title(
        f"6-Band Photo-z Accuracy: σ_NMAD = {nmad:.3f} | Outliers = {outlier_frac:.0f}%",
        fontsize=10.8,
        fontweight="bold",
    )
    ax_val.grid(True, linestyle="--", alpha=0.25)
    ax_val.legend(loc="upper left", fontsize=8.2, framealpha=0.92)

    # Panel B: 3-Band LW-only vs. 6-Band SW+LW Posterior Collapse on z=8.496 & z=1.500
    zg = np.array(pzs_6band[0].z_grid)
    # Example 1: ERO 04590 (z_spec = 8.496)
    ax_cmp.plot(
        zg,
        np.array(pzs_3band[0].posterior) / max(pzs_3band[0].posterior),
        color=OKABE_VERMILION,
        linestyle=":",
        linewidth=1.6,
        label="ERO 04590: 3-Band LW only (broad)",
    )
    ax_cmp.plot(
        zg,
        np.array(pzs_6band[0].posterior) / max(pzs_6band[0].posterior),
        color=OKABE_VERMILION,
        linestyle="-",
        linewidth=2.1,
        label="ERO 04590: 6-Band SW+LW (z_spec=8.50)",
    )
    ax_cmp.axvline(targets[0].z_spec, color=OKABE_VERMILION, linestyle="--", alpha=0.6)

    # Example 2: Giant Lensing Arc #5 (z_spec = 1.500, index 6)
    arc_idx = 6
    ax_cmp.plot(
        zg,
        np.array(pzs_3band[arc_idx].posterior) / max(pzs_3band[arc_idx].posterior),
        color=OKABE_BLUE,
        linestyle=":",
        linewidth=1.6,
        label="Arc #5: 3-Band LW only (degenerate)",
    )
    ax_cmp.plot(
        zg,
        np.array(pzs_6band[arc_idx].posterior) / max(pzs_6band[arc_idx].posterior),
        color=OKABE_BLUE,
        linestyle="-",
        linewidth=2.1,
        label="Arc #5: 6-Band SW+LW (z_spec=1.50)",
    )
    ax_cmp.axvline(targets[arc_idx].z_spec, color=OKABE_BLUE, linestyle="--", alpha=0.6)

    ax_cmp.set_xlim(0.0, 13.0)
    ax_cmp.set_ylim(0.0, 1.12)
    ax_cmp.set_xlabel("Redshift z", fontsize=10.2, fontweight="bold")
    ax_cmp.set_ylabel("Peak-Normalized Posterior P(z) / P_max", fontsize=10.2, fontweight="bold")
    ax_cmp.set_title(
        "Why 6-Band SW+LW (Colab A100) Breaks the Redshift Degeneracy",
        fontsize=10.8,
        fontweight="bold",
    )
    ax_cmp.grid(True, linestyle="--", alpha=0.25)
    ax_cmp.legend(loc="upper right", fontsize=7.8, framealpha=0.93)

    fig.suptitle(
        "roman-science-lab Photo-z Validation on Real NASA JWST SMACS 0723 Spectroscopic Galaxies",
        fontsize=11.4,
        fontweight="bold",
    )
    fig.savefig(output_path)
    plt.close(fig)


def write_benchmark_markdown(
    targets: list[SpectroscopicTarget],
    seds_6band: list[CandidateSED],
    pzs_6band: list[PhotoZEstimate],
    output_path: Path,
) -> None:
    """Export publication-style Markdown validation table for the 6-band photo-z benchmark."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    z_specs = np.array([t.z_spec for t in targets])
    z_phots = np.array([p.z_best for p in pzs_6band])
    dz_norm = (z_phots - z_specs) / (1.0 + z_specs)
    nmad = 1.4826 * float(np.median(np.abs(dz_norm - np.median(dz_norm))))
    outliers = int(np.sum(np.abs(dz_norm) > 0.15))

    lines = [
        "# SMACS 0723 Real 6-Band JWST NIRCam (`0.90–4.42 µm`) Photo-z Spectroscopic Benchmark",
        "",
        f"- **Spectroscopic Galaxies Evaluated (`z_spec = 1.08 – 8.50`):** {len(targets)}",
        f"- **Normalized Median Absolute Deviation (`σ_NMAD`):** `{nmad:.4f}`",
        (
            f"- **Catastrophic Outliers (`|Δz| / (1 + z_spec) > 0.15`):** "
            f"`{outliers} / {len(targets)}`"
        ),
        "",
        '> Short-Wavelength bands (`F090W`, `F150W`, `F200W` — `0.031"/px`, '
        "`1.68 GB` each on STScI S3) "
        "were streamed live via zero-disk HTTP 206 Range sub-mosaics (`roman_lab.remote_fits`), "
        'combined with local Long-Wavelength mosaics (`F277W`, `F356W`, `F444W` — `0.063"/px`), '
        "and measured with WCS-aligned `SkyCircularAperture` forced AB photometry.",
        "",
        (
            "| Target | NASA NED Reference | z_spec | z_phot (68% CI) | |Δz|/(1+z) | P(z≥6) | "
            "F090W (AB) | F150W (AB) | F444W (AB) | SED Class | Best Template |"
        ),
        "| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]

    def _fmt(sed: CandidateSED, b: str) -> str:
        m = sed.bands[b]
        if m.is_detection and m.ab_mag is not None:
            return f"{m.ab_mag:.2f}"
        if m.upper_limit_ab_mag is not None:
            return f">{m.upper_limit_ab_mag:.2f}"
        return "—"

    for tgt, sed, pz in zip(targets, seds_6band, pzs_6band, strict=True):
        err_norm = abs(pz.z_best - tgt.z_spec) / (1.0 + tgt.z_spec)
        lines.append(
            f"| **{tgt.label}** | `{tgt.ned_name}` | **{tgt.z_spec:.3f}** | "
            f"**{pz.z_best:.2f}** (`[{pz.z_low_68:.2f}, {pz.z_high_68:.2f}]`) | "
            f"`{err_norm:.3f}` | `{pz.p_high_z:.2f}` | "
            f"{_fmt(sed, 'F090W')} | {_fmt(sed, 'F150W')} | {_fmt(sed, 'F444W')} | "
            f"`{sed.sed_class.value}` | `{pz.best_template.value}` |"
        )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_benchmark() -> None:
    """Execute live 6-band JWST NIRCam spectroscopic photo-z validation."""
    t0 = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    lw_mosaics = [load_band_mosaic(b, ensure_smacs_band_fits(b, fn)) for b, fn in SMACS_BANDS]
    lw_by_band = {m.band: m for m in lw_mosaics}

    print("Indexing remote 1.68 GB STScI S3 NIRCam Short-Wavelength FITS headers via HTTP Range...")
    with ThreadPoolExecutor(max_workers=3) as pool:
        sw_indices_list = list(
            pool.map(lambda item: (item[0], index_remote_fits(item[1])), SW_REMOTE_BANDS)
        )
    sw_indices: dict[str, RemoteFITSIndex] = dict(sw_indices_list)
    elapsed_idx = time.perf_counter() - t0
    print(f"Indexed {len(sw_indices)} remote SW mosaics in {elapsed_idx:.2f}s (0 MB disk).")

    refined_targets: list[SpectroscopicTarget] = []
    for tgt in BENCHMARK_TARGETS:
        ra_ref, dec_ref = refine_sky_peak_on_f356w(lw_by_band["F356W"], tgt.ra_deg, tgt.dec_deg)
        refined_targets.append(
            SpectroscopicTarget(
                tgt.label, tgt.ned_name, tgt.z_spec, ra_ref, dec_ref, tgt.aperture_arcsec
            )
        )

    seds_3band: list[CandidateSED] = []
    seds_6band: list[CandidateSED] = []
    pzs_3band: list[PhotoZEstimate] = []
    pzs_6band: list[PhotoZEstimate] = []
    stamps_by_target: list[dict[str, np.ndarray]] = []
    pz_cfg = PhotoZConfig(z_min=0.05, z_max=14.0, z_step=0.05)

    print("\n--- Live 6-Band JWST NIRCam (0.90–4.42 µm) Spectroscopic Photo-z Benchmark ---")
    for tgt in refined_targets:
        ra_t, dec_t = tgt.ra_deg, tgt.dec_deg
        with ThreadPoolExecutor(max_workers=3) as pool:
            sw_subs = list(
                pool.map(
                    lambda b, ra=ra_t, dec=dec_t: stream_remote_band_submosaic(
                        b, sw_indices[b], ra, dec, half_size_arcsec=2.4
                    ),
                    ("F090W", "F150W", "F200W"),
                )
            )

        ap_cfg = ApertureConfig(
            radius_arcsec=tgt.aperture_arcsec,
            annulus_r_in_arcsec=max(0.50, tgt.aperture_arcsec + 0.28),
            annulus_r_out_arcsec=max(0.90, tgt.aperture_arcsec + 0.68),
            snr_detection_threshold=3.0,
        )
        sed3 = measure_multiband_seds(lw_mosaics, [(tgt.ra_deg, tgt.dec_deg)], config=ap_cfg)[0]
        sed6 = measure_multiband_seds(
            sw_subs + lw_mosaics, [(tgt.ra_deg, tgt.dec_deg)], config=ap_cfg
        )[0]
        pz3 = estimate_candidate_photoz(sed3, config=pz_cfg)
        pz6 = estimate_candidate_photoz(sed6, config=pz_cfg)

        seds_3band.append(sed3)
        seds_6band.append(sed6)
        pzs_3band.append(pz3)
        pzs_6band.append(pz6)

        stamps = {m.band: crop_local_submosaic(m, tgt.ra_deg, tgt.dec_deg, 1.4) for m in sw_subs}
        for m in lw_mosaics:
            stamps[m.band] = crop_local_submosaic(m, tgt.ra_deg, tgt.dec_deg, 1.4)
        stamps_by_target.append(stamps)

        dz = abs(pz6.z_best - tgt.z_spec) / (1.0 + tgt.z_spec)
        print(
            f"  {tgt.label:18s} | z_spec={tgt.z_spec:6.3f} | "
            f"6-band z_phot={pz6.z_best:5.2f} [{pz6.z_low_68:5.2f}, {pz6.z_high_68:5.2f}] | "
            f"|dz|/(1+z)={dz:.3f} | P(z>=6)={pz6.p_high_z:.2f} | {sed6.sed_class.value}"
        )

    drop_fig = OUTPUT_DIR / "smacs0723_early_universe_6band_dropouts.png"
    save_early_universe_dropout_figure(
        refined_targets, stamps_by_target, seds_6band, pzs_6band, drop_fig
    )

    val_fig = OUTPUT_DIR / "smacs0723_photoz_validation.png"
    save_photoz_validation_figure(refined_targets, pzs_3band, pzs_6band, val_fig)

    write_benchmark_markdown(refined_targets, seds_6band, pzs_6band, REPORT_MD)
    print(f"\nCompleted 6-band JWST photo-z benchmark in {time.perf_counter() - t0:.2f}s:")
    print(f"  - Early-universe 6-band dropouts figure: {drop_fig}")
    print(f"  - Photo-z validation figure: {val_fig}")
    print(f"  - Markdown report: {REPORT_MD}")


if __name__ == "__main__":
    run_benchmark()
