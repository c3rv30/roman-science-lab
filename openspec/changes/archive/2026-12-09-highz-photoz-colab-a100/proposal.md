# Change: Photometric Redshift (`photo-z`) Engine & 6-Band JWST Colab A100 High-z Hunter (Phase 5)

## Why

Phase 4 (`v0.4.0`) demonstrated across 34.9 MP of SMACS 0723 NIRCam LW mosaics (`F277W`, `F356W`, `F444W`) that hunting early-universe Lyman-break galaxies (`z = 6–14`) and deriving quantitative distance estimates requires two capabilities designed for high-VRAM cloud GPUs (Google Colab NVIDIA A100):

1. **Physical Template Photometric Redshift (`photo-z`) Estimation**: Multi-band AB photometry (`µJy` + `3σ` upper limits) needs a physically grounded SED template fitter modeling the Lyman-alpha / IGM break (`1216 Å`), Balmer / `4000 Å` break, `1.6 µm` evolved stellar bump, and dust attenuation to compute $P(z)$, `z_best`, `68%` credible bounds, and $\chi^2_\nu$.
2. **6-Band (`~175 MP`, `~6 GB`) Google Colab A100 Discovery Notebook**: Streaming all 6 calibrated SMACS 0723 NIRCam filters (`F090W`, `F150W`, `F200W`, `F277W`, `F356W`, `F444W`) on Colab A100 enables faint (`25–28.5 mag AB`) `F090W`/`F150W` dropout discovery, GPU multi-band CAE anomaly hunting, 6-band spike vetting, forced WCS AB photometry, `photo-z` posteriors, live SIMBAD/NED cross-matching, and 1-click evidence ZIP export.

## What Changes

- Add `src/roman_lab/photo_z.py`:
  - `TemplateFamily` enum (`LYMAN_BREAK_STARBURST`, `BALMER_BREAK_EVOLVED`, `DUSTY_STAR_FORMING`, `BLUE_CONTINUUM`).
  - `PhotoZConfig` and `PhotoZEstimate` frozen dataclasses (`z_best`, `z_low_68`, `z_high_68`, `best_template`, `chi2_reduced`, `p_high_z`, `z_grid`, `posterior`, `model_fluxes_ujy`).
  - `evaluate_rest_template_fnu`, `build_template_grid`, `estimate_candidate_photoz`, and `estimate_photoz_batch` supporting exact linear optimal scale factor $s^*$ and upper-limit / negative-flux $\chi^2$ treatment across arbitrary Roman/JWST filter wavelengths.
- Export all new `photo_z` symbols from `src/roman_lab/__init__.py`.
- Add `notebooks/colab_a100_highz_hunter.ipynb` (scaffolded via `new_notebook.py`) orchestrating the 6-band (`F090W`..`F444W`, `~175 MP`) SMACS 0723 high-redshift dropout + GPU CAE + 6-band spike vetting + WCS forced AB photometry + `photo-z` + live SIMBAD/NED + downloadable `colab_a100_evidence.zip` workflow on Google Colab Pro (NVIDIA A100).
- Upgrade `notebooks/colab_a100_runner.ipynb` with optional end-to-end Stages 6–8 (GPU CAE anomaly detection, live SIMBAD/NED cross-matching, and artifact vetting + AB SED `photo-z`) while preserving Stages 1–5.
- Add `scripts/smacs0723_photoz_benchmark.py` validating `photo_z` locally on our 3-band + published 6-band SMACS 0723 high-redshift benchmarks (including JWST Early Release Science spectroscopic galaxies up to `z = 8.5` alongside our Phase 4 SEDs) and archiving curated diagnostic figures under `docs/figures/` and `docs/reports/`.
- Add offline unit tests in `tests/test_photo_z.py` and expand `tests/test_notebook.py` to validate both Colab notebooks.

## Impact

- Affected specs: New `photometric-redshift-estimation` spec; delta update to `colab-a100-orchestration`.
- Affected code: `src/roman_lab/photo_z.py`, `src/roman_lab/__init__.py`, `notebooks/colab_a100_highz_hunter.ipynb`, `notebooks/colab_a100_runner.ipynb`, `scripts/smacs0723_photoz_benchmark.py`, `tests/test_photo_z.py`, `tests/test_notebook.py`.
- Backward compatibility: Purely additive; all 46 existing exports and 101 existing tests remain intact.
