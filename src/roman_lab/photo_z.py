"""Analytical SED template grid and Bayesian photometric redshift (photo-z) estimation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from roman_lab.sed_photometry import CandidateSED

LYMAN_ALPHA_UM = 0.121567
LYMAN_LIMIT_UM = 0.091175
BALMER_BREAK_UM = 0.3750
STELLAR_BUMP_UM = 1.6000
OIII_HBETA_UM = 0.4980
HALPHA_UM = 0.6563


class TemplateFamily(StrEnum):
    """Broad astrophysical spectral energy distribution template categories."""

    LYMAN_BREAK_STARBURST = "LYMAN_BREAK_STARBURST"
    NEBULAR_EMISSION_GALAXY = "NEBULAR_EMISSION_GALAXY"
    BLUE_CONTINUUM = "BLUE_CONTINUUM"
    BALMER_BREAK_EVOLVED = "BALMER_BREAK_EVOLVED"
    DUSTY_STAR_FORMING = "DUSTY_STAR_FORMING"


@dataclass(frozen=True)
class PhotoZConfig:
    """Redshift grid, systematic error floor, and high-z probability threshold."""

    z_min: float = 0.05
    z_max: float = 14.0
    z_step: float = 0.05
    sys_err_fraction: float = 0.05
    high_z_threshold: float = 6.0


@dataclass(frozen=True)
class PhotoZEstimate:
    """Marginalized photometric redshift estimate and best-fit template diagnostics."""

    z_best: float
    z_low_68: float
    z_high_68: float
    best_template: TemplateFamily
    chi2_reduced: float
    p_high_z: float
    z_grid: tuple[float, ...]
    posterior: tuple[float, ...]
    model_fluxes_ujy: dict[str, float]


@dataclass(frozen=True)
class _TemplateParams:
    """Internal physical SED shape parameters for one analytical galaxy template."""

    family: TemplateFamily
    uv_beta: float
    balmer_break_amp: float
    bump_1p6um_amp: float
    dust_tau_v: float
    nebular_ew_boost: float


TEMPLATE_LIBRARY: tuple[_TemplateParams, ...] = (
    # Very young, metal-poor early-universe Lyman-break starburst (steep blue UV slope)
    _TemplateParams(TemplateFamily.LYMAN_BREAK_STARBURST, -2.35, 1.15, 0.05, 0.02, 0.25),
    # High-EW [OIII]+Hbeta + Halpha extreme emission-line galaxy (classic JWST z=6-9 source)
    _TemplateParams(TemplateFamily.NEBULAR_EMISSION_GALAXY, -2.10, 1.25, 0.08, 0.05, 0.75),
    # Normal star-forming blue disk / irregular continuum
    _TemplateParams(TemplateFamily.BLUE_CONTINUUM, -1.75, 1.55, 0.20, 0.15, 0.20),
    # Moderately evolved star-forming + Balmer break + 1.6 um H- stellar bump
    _TemplateParams(TemplateFamily.BALMER_BREAK_EVOLVED, -1.10, 2.60, 0.85, 0.30, 0.05),
    # Quiescent / passive evolved stellar population (strong 4000 A break & 1.6 um bump)
    _TemplateParams(TemplateFamily.BALMER_BREAK_EVOLVED, -0.40, 3.80, 1.35, 0.25, 0.00),
    # Dusty star-forming / sub-mm / ERO galaxy
    _TemplateParams(TemplateFamily.DUSTY_STAR_FORMING, -1.30, 2.00, 0.70, 1.35, 0.15),
    # Heavily dust-obscured HST-dark submillimeter galaxy (A_V ~ 3.4, prevents z>12 false alarms)
    _TemplateParams(TemplateFamily.DUSTY_STAR_FORMING, -0.90, 2.35, 1.05, 3.15, 0.10),
)


def _igm_transmission(rest_um: np.ndarray, redshift: float) -> np.ndarray:
    """Compute Madau-inspired redshift-dependent IGM transmission below Lyman-alpha."""
    transmission = np.ones_like(rest_um, dtype=np.float64)
    if redshift <= 0.0:
        return transmission

    # Smooth filter-broadened Lyman-alpha forest attenuation below 1216 A (~0.008 um kernel).
    lya_mask = rest_um < (LYMAN_ALPHA_UM + 0.012)
    if np.any(lya_mask):
        tau_lya = 0.0036 * ((1.0 + redshift) ** 3.46)
        step_lya = 0.5 * (1.0 + np.tanh((LYMAN_ALPHA_UM - rest_um[lya_mask]) / 0.006))
        transmission[lya_mask] *= np.exp(-tau_lya * step_lya)

    # Photoelectric Lyman-continuum absorption below 912 A.
    lyc_mask = rest_um < (LYMAN_LIMIT_UM + 0.010)
    if np.any(lyc_mask):
        tau_lyc = 0.25 * ((1.0 + redshift) ** 2.5) + 4.0
        step_lyc = 0.5 * (1.0 + np.tanh((LYMAN_LIMIT_UM - rest_um[lyc_mask]) / 0.005))
        transmission[lyc_mask] *= np.exp(-tau_lyc * step_lyc)

    return transmission


def _evaluate_params_fnu(
    obs_wavelengths_um: np.ndarray,
    redshift: float,
    params: _TemplateParams,
) -> np.ndarray:
    """Evaluate unnormalized observed-frame flux density F_nu (arbitrary uJy scale)."""
    rest_um = np.asarray(obs_wavelengths_um, dtype=np.float64) / (1.0 + redshift)
    safe_rest = np.maximum(rest_um, 0.02)

    # Rest-UV/optical power law F_lambda ~ lambda^beta => F_nu ~ lambda^(beta + 2),
    # rolling over smoothly into Rayleigh-Jeans F_nu ~ lambda^(-1.6) longward of 2.0 um.
    uv_opt = (safe_rest / 0.25) ** (params.uv_beta + 2.0)
    ir_rollover = 1.0 / (1.0 + (safe_rest / 1.8) ** (params.uv_beta + 3.4))
    continuum = uv_opt * ir_rollover

    # Smooth Balmer / 4000 A break transition centered at 0.375 um.
    balmer_step = 0.5 * (1.0 + np.tanh((safe_rest - BALMER_BREAK_UM) / 0.045))
    balmer_factor = 1.0 + (params.balmer_break_amp - 1.0) * balmer_step

    # Evolved cool-star H- opacity minimum bump centered near 1.6 um.
    log_bump_dist = np.log(safe_rest / STELLAR_BUMP_UM)
    stellar_bump = 1.0 + params.bump_1p6um_amp * np.exp(-0.5 * (log_bump_dist / 0.38) ** 2)

    # Wide-filter convolved nebular emission boosts ([OIII]+Hbeta at 0.498 um, Halpha at 0.656 um).
    nebular = 1.0
    if params.nebular_ew_boost > 0.0:
        oiii_profile = np.exp(-0.5 * ((safe_rest - OIII_HBETA_UM) / 0.042) ** 2)
        ha_profile = 0.55 * np.exp(-0.5 * ((safe_rest - HALPHA_UM) / 0.050) ** 2)
        nebular = 1.0 + params.nebular_ew_boost * (oiii_profile + ha_profile)

    # Calzetti-like UV/optical dust attenuation.
    dust = np.exp(-params.dust_tau_v * ((0.55 / np.maximum(safe_rest, 0.08)) ** 0.75))

    igm = _igm_transmission(safe_rest, redshift)
    fnu = continuum * balmer_factor * stellar_bump * nebular * dust * igm
    peak = float(np.max(fnu))
    return fnu / peak if peak > 0.0 else fnu


def evaluate_rest_template_fnu(
    obs_wavelengths_um: np.ndarray,
    redshift: float,
    family: TemplateFamily = TemplateFamily.LYMAN_BREAK_STARBURST,
) -> np.ndarray:
    """Evaluate a representative observed-frame $F_\\nu$ SED template at ``redshift``.

    Args:
        obs_wavelengths_um: 1D array of filter pivot wavelengths in microns.
        redshift: Cosmological redshift ``z >= 0``.
        family: :class:`TemplateFamily` selecting the galaxy spectral archetype.

    Returns:
        1D ``float64`` array of relative $F_\\nu$ flux densities normalized to unit peak.
    """
    if redshift < 0.0:
        raise ValueError(f"redshift must be >= 0, got {redshift}")
    waves = np.asarray(obs_wavelengths_um, dtype=np.float64)
    if waves.ndim != 1 or waves.size == 0:
        raise ValueError("obs_wavelengths_um must be a non-empty 1D array")

    matching = next((t for t in TEMPLATE_LIBRARY if t.family == family), TEMPLATE_LIBRARY[0])
    return _evaluate_params_fnu(waves, redshift=redshift, params=matching)


def build_template_grid(
    obs_wavelengths_um: np.ndarray,
    config: PhotoZConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[TemplateFamily, ...]]:
    """Precompute ``(N_templates, N_z, N_bands)`` model flux grid across ``z_grid``.

    Returns:
        Tuple ``(z_grid, model_cube, template_families)``.
    """
    cfg = config if config is not None else PhotoZConfig()
    waves = np.asarray(obs_wavelengths_um, dtype=np.float64)
    if waves.ndim != 1 or waves.size == 0:
        raise ValueError("obs_wavelengths_um must be a non-empty 1D array")

    n_steps = int(round((cfg.z_max - cfg.z_min) / cfg.z_step)) + 1
    z_grid = np.linspace(cfg.z_min, cfg.z_max, max(2, n_steps), dtype=np.float64)

    n_templates = len(TEMPLATE_LIBRARY)
    cube = np.empty((n_templates, z_grid.size, waves.size), dtype=np.float64)
    for t_idx, params in enumerate(TEMPLATE_LIBRARY):
        for z_idx, z_val in enumerate(z_grid):
            cube[t_idx, z_idx] = _evaluate_params_fnu(waves, float(z_val), params)

    families = tuple(t.family for t in TEMPLATE_LIBRARY)
    return z_grid, cube, families


def _credible_interval_68(z_grid: np.ndarray, posterior: np.ndarray) -> tuple[float, float]:
    """Compute the 16th-to-84th percentile credible interval from a discrete posterior."""
    cdf = np.cumsum(posterior)
    if cdf[-1] <= 0.0:
        return float(z_grid[0]), float(z_grid[-1])
    cdf /= cdf[-1]
    z_low = float(np.interp(0.16, cdf, z_grid))
    z_high = float(np.interp(0.84, cdf, z_grid))
    return z_low, z_high


def estimate_candidate_photoz(
    sed: CandidateSED,
    config: PhotoZConfig | None = None,
    precomputed_grid: tuple[np.ndarray, np.ndarray, tuple[TemplateFamily, ...]] | None = None,
) -> PhotoZEstimate:
    """Fit a multi-band :class:`CandidateSED` in linear ``uJy`` space to estimate ``photo-z``.

    Uses analytical inverse-variance template normalization across all valid filters
    (including low-S/N or negative-flux non-detection bands, which provide essential
    Lyman-break upper-limit constraints).
    """
    cfg = config if config is not None else PhotoZConfig()
    valid_bands = sorted(
        (
            m
            for m in sed.bands.values()
            if math.isfinite(m.wavelength_um)
            and m.wavelength_um > 0.0
            and math.isfinite(m.flux_ujy)
            and math.isfinite(m.flux_err_ujy)
            and m.flux_err_ujy > 0.0
        ),
        key=lambda m: m.wavelength_um,
    )

    if not valid_bands:
        fallback_z = (cfg.z_min, cfg.z_max)
        return PhotoZEstimate(
            z_best=0.0,
            z_low_68=cfg.z_min,
            z_high_68=cfg.z_max,
            best_template=TemplateFamily.BLUE_CONTINUUM,
            chi2_reduced=float("nan"),
            p_high_z=0.0,
            z_grid=fallback_z,
            posterior=(0.5, 0.5),
            model_fluxes_ujy={},
        )

    band_names = [m.band for m in valid_bands]
    waves = np.array([m.wavelength_um for m in valid_bands], dtype=np.float64)
    flux = np.array([m.flux_ujy for m in valid_bands], dtype=np.float64)
    obs_err = np.array([m.flux_err_ujy for m in valid_bands], dtype=np.float64)
    sys_err = cfg.sys_err_fraction * np.maximum(flux, 0.0)
    var = obs_err**2 + sys_err**2
    inv_var = 1.0 / var

    if precomputed_grid is not None:
        z_grid, cube, families = precomputed_grid
    else:
        z_grid, cube, families = build_template_grid(waves, config=cfg)

    # Vectorized optimal linear scale factor s*(T, z) >= 0 over (N_T, N_z, N_bands).
    numerator = np.sum(cube * (flux * inv_var)[None, None, :], axis=2)
    denominator = np.sum((cube**2) * inv_var[None, None, :], axis=2)
    scale = np.where(denominator > 0.0, np.maximum(0.0, numerator / denominator), 0.0)

    residuals = flux[None, None, :] - scale[:, :, None] * cube
    chi2_grid = np.sum((residuals**2) * inv_var[None, None, :], axis=2)

    flat_best = int(np.argmin(chi2_grid))
    best_t_idx, best_z_idx = np.unravel_index(flat_best, chi2_grid.shape)
    min_chi2 = float(chi2_grid[best_t_idx, best_z_idx])

    dof = max(1, len(valid_bands) - 1)
    chi2_reduced = min_chi2 / float(dof)

    # Marginalize likelihood exp(-0.5 * (chi2 - min_chi2)) across templates.
    rel_likelihood = np.exp(-0.5 * np.clip(chi2_grid - min_chi2, 0.0, 200.0))
    raw_posterior = np.sum(rel_likelihood, axis=0)
    total_prob = float(np.sum(raw_posterior))
    if total_prob > 0.0:
        posterior = raw_posterior / total_prob
    else:
        posterior = np.full_like(z_grid, 1.0 / float(z_grid.size))

    z_best = float(z_grid[best_z_idx])
    z_low_68, z_high_68 = _credible_interval_68(z_grid, posterior)
    p_high_z = float(np.sum(posterior[z_grid >= cfg.high_z_threshold]))

    best_model = scale[best_t_idx, best_z_idx] * cube[best_t_idx, best_z_idx]
    model_flux_map = {bname: float(val) for bname, val in zip(band_names, best_model, strict=True)}

    return PhotoZEstimate(
        z_best=z_best,
        z_low_68=z_low_68,
        z_high_68=z_high_68,
        best_template=families[best_t_idx],
        chi2_reduced=chi2_reduced,
        p_high_z=p_high_z,
        z_grid=tuple(float(z) for z in z_grid),
        posterior=tuple(float(p) for p in posterior),
        model_fluxes_ujy=model_flux_map,
    )


def estimate_photoz_batch(
    seds: list[CandidateSED],
    config: PhotoZConfig | None = None,
) -> list[PhotoZEstimate]:
    """Estimate photometric redshifts for a batch of :class:`CandidateSED` records.

    Precomputes the ``(N_templates, N_z, N_bands)`` grid once whenever candidates share
    the same filter set for fast vectorized evaluation over thousands of sources.
    """
    if not seds:
        return []
    cfg = config if config is not None else PhotoZConfig()

    cached_key: tuple[float, ...] | None = None
    cached_grid: tuple[np.ndarray, np.ndarray, tuple[TemplateFamily, ...]] | None = None

    results: list[PhotoZEstimate] = []
    for sed in seds:
        waves_key = tuple(
            sorted(
                m.wavelength_um
                for m in sed.bands.values()
                if math.isfinite(m.wavelength_um)
                and m.wavelength_um > 0.0
                and math.isfinite(m.flux_ujy)
                and math.isfinite(m.flux_err_ujy)
                and m.flux_err_ujy > 0.0
            )
        )
        if waves_key and waves_key != cached_key:
            cached_key = waves_key
            cached_grid = build_template_grid(np.array(waves_key, dtype=np.float64), config=cfg)
        grid_to_use = cached_grid if waves_key else None
        results.append(estimate_candidate_photoz(sed, config=cfg, precomputed_grid=grid_to_use))
    return results
