# Design: Photometric Redshift (`photo-z`) Engine & 6-Band Colab A100 High-z Hunter

## Context

In `v0.4.0`, 3-band LW NIRCam forced photometry (`2.79–4.42 µm`) proved clean artifact vetting (`16/16`) and physical AB calibration, while showing why hunting `z = 6–14` Lyman-break dropouts requires combining Short-Wavelength (`F090W` `0.90 µm`, `F150W` `1.50 µm`, `F200W` `1.99 µm` — `46 MP` / `1.68 GB` each) and Long-Wavelength (`F277W`, `F356W`, `F444W` — `11.6 MP` / `311 MB` each) mosaics on a high-disk, high-VRAM runtime (Google Colab NVIDIA A100) paired with a quantitative `photo-z` SED template fitter.

## Decisions

### 1. Analytical SED Template Grid & Vectorized $\chi^2(z)$ Fitter (`src/roman_lab/photo_z.py`)
- Rather than adding heavy external C/Fortran photo-z dependencies (`EAZY` / `LePhare`) or gigabyte template tarballs, we construct a clean, zero-extra-dependency analytical SED basis over rest-frame wavelength $\lambda_{\text{rest}} = \lambda_{\text{obs}} / (1 + z)$:
  1. **IGM Transmission $T_{\text{IGM}}(\lambda_{\text{rest}}, z)$**: Madau-inspired redshift-dependent optical depth suppressing flux below Lyman-alpha (`0.1216 µm`, $\tau_{\text{eff}}(z) = 0.0036\,(1+z)^{3.46}$) and near-complete Gunn-Peterson/Lyman-continuum absorption below `0.0912 µm`.
  2. **Continuum + Breaks + 1.6 µm Stellar Bump**: Power-law UV/optical continuum $F_\nu \propto \lambda_{\text{rest}}^{\beta + 2}$ modulated by a smooth sigmoid Balmer/`4000 Å` break at `0.38 µm`, a log-Gaussian `1.6 µm` H⁻ opacity stellar peak (prominent in evolved galaxies like SMACS `#5` at `z = 1.50`), and Calzetti-like UV dust attenuation $\exp(-\tau_V (0.55 / \lambda_{\text{rest}})^{0.7})$.
  3. **Optimal Linear Flux Scaling in $F_\nu$ (`µJy`)**: By fitting directly in linear flux density `flux_ujy` with `flux_err_ujy` (including negative or low-S/N non-detection fluxes rather than discarding them!), the optimal template normalization at every `(template, z)` grid point has the closed-form weighted least-squares solution:
     $$s^*(T, z) = \max\!\left(0,\; \frac{\sum_b F_b\,M_b(T,z) / \sigma_b^2}{\sum_b M_b(T,z)^2 / \sigma_b^2}\right)$$
     Fitting in linear `µJy` naturally incorporates non-detections (`S/N < 3`) without ad-hoc magnitude upper-limit heuristics—the standard Bayesian photo-z practice used by `EAZY`.
  4. **Marginalized Posterior $P(z)$**: Summing $\exp(-\frac{1}{2}(\chi^2(T, z) - \chi^2_{\min}))$ across templates (with a mild luminosity/volume flatness prior) yields a normalized posterior $P(z)$ on `z_grid` (`0.05..14.0`, step `0.05`), `z_best`, `68%` cumulative credible interval (`z_low_68`, `z_high_68`), and high-redshift probability `p_high_z` ($P(z \ge 6.0)$).

### 2. Google Colab Pro (NVIDIA A100) 6-Band Discovery Notebook (`notebooks/colab_a100_highz_hunter.ipynb`)
- Scaffolded with `.agents/skills/jupyter-notebook/scripts/new_notebook.py` (`--kind experiment`) and populated programmatically to guarantee pristine nbformat v4 JSON.
- **Dual-Mode Execution (`RUN_PROFILE = "FULL_6BAND_A100"` default on CUDA, `"FAST_SMOKE"` fallback)**:
  - Streams all 6 calibrated SMACS 0723 NIRCam mosaics (`F090W`, `F150W`, `F200W`, `F277W`, `F356W`, `F444W` — `~6.0 GB` total) concurrently from STScI's public AWS S3 bucket (`stpubdata`) using `ThreadPoolExecutor` with progress reporting.
  - **Branch A (GPU Deep-Learning Morphological + Chromatic Hunt)**: Trains `MultiBandCutoutAutoencoder` (`in_channels=3`, `latent_dim=32`, mixed/TF32-accelerated on NVIDIA A100) on thousands of interior `F277W+F356W+F444W` cutouts.
  - **Branch B (Dedicated High-Redshift Lyman-Break Dropout Hunt)**: Detects faint `F356W`/`F444W` sources (`S/N >= 6`, down to `~27.8 mag AB`), measures forced WCS `SkyCircularAperture` (`r = 0.25"`) photometry across all 6 SW+LW mosaics (handling `0.031"/px` SW and `0.063"/px` LW native scales seamlessly via WCS!), filters with 6-band chromatic spike vetting (`vet_multiband_cutout_batch`), fits `estimate_photoz_batch` ($z = 0..14$), and cross-matches top `z >= 6` candidates live against SIMBAD + NASA NED.
  - Exports publication-ready 6-band stamp + SED + $P(z)$ diagnostic panels and bundles all figures + Markdown/JSON reports into `/content/roman_science_lab_a100_results.zip` (with `google.colab.files.download` auto-trigger when running in Colab).

## Risks / Trade-offs
- **Broadband Degeneracy (`Balmer 4000 Å` at `z ~ 1.5–2.5` vs. `Lyman 1216 Å` at `z ~ 7–10`)**: With 3 LW bands alone (`2.8–4.4 µm`), a blue high-z galaxy has a flat rest-UV slope degenerate with lower-z blue galaxies; our `P(z)` posterior honestly reflects broad uncertainty (`z_high_68 - z_low_68`) when only 3 LW bands are provided, and collapses sharply to a single peak once the 6 SW+LW bands (`0.90–4.42 µm`) bracket the Lyman break on Colab A100!
