## 1. Core `photo-z` & Cloud FITS Range-Streaming Engine Implementation
- [x] 1.1 Implement `src/roman_lab/photo_z.py` (`TemplateFamily`, `PhotoZConfig`, `PhotoZEstimate`, `evaluate_rest_template_fnu`, `build_template_grid`, `estimate_candidate_photoz`, `estimate_photoz_batch`) and `src/roman_lab/remote_fits.py` (`RemoteHDUEntry`, `RemoteFITSIndex`, `index_remote_fits`, `stream_remote_band_submosaic`)
- [x] 1.2 Export all new `photo_z` and `remote_fits` symbols from `src/roman_lab/__init__.py`
- [x] 1.3 Add offline unit tests in `tests/test_photo_z.py` and `tests/test_remote_fits.py` covering Lyman-alpha IGM break physics, `z = 8.5` 6-band dropout recovery, `z = 1.5` `1.6 µm` stellar bump recovery, batch ordering, WCS `CRPIX` sub-mosaic byte streaming, and out-of-footprint rejection

## 2. Google Colab Pro (NVIDIA A100) 6-Band High-z Discovery Notebooks
- [x] 2.1 Scaffold and build `notebooks/colab_a100_highz_hunter.ipynb` orchestrating parallel 6-band STScI S3 streaming (`F090W`..`F444W`, `~175 MP`), A100 TF32/CUDA `MultiBandCutoutAutoencoder` training, faint Lyman-break dropout scanning, 6-band chromatic spike vetting, WCS forced AB photometry, `photo-z` $P(z)$ fitting, live SIMBAD/NED cross-matching, 6-band stamp + SED + $P(z)$ panels, and 1-click ZIP export
- [x] 2.2 Upgrade `notebooks/colab_a100_runner.ipynb` with end-to-end Stages 6–8 showcasing PyTorch CAE anomaly hunting, artifact vetting + AB SED `photo-z`, and live SIMBAD/NED catalog cross-matching
- [x] 2.3 Expand `tests/test_notebook.py` to validate nbformat v4 structure, Python cell compilation, AST call signatures, and `roman_lab.__all__` symbol integrity across both Colab notebooks

## 3. Real JWST Benchmark Verification & Curated Documentation
- [x] 3.1 Implement and run `scripts/smacs0723_photoz_benchmark.py` verifying 6-band (`F090W`..`F444W`) `photo-z` posteriors live on 8 spectroscopically confirmed SMACS 0723 galaxies (`z_spec = 1.08–8.50`), generating curated diagnostic figures `docs/figures/smacs0723_early_universe_6band_dropouts.png` & `docs/figures/smacs0723_photoz_validation.png` and `docs/reports/smacs0723_photoz_benchmark.md`
- [x] 3.2 Update `README.md` (with direct "Open in Colab" badges for both A100 notebooks), `docs/LEARNING_GUIDE.md`, and the learning guide artifact

## 4. Verification, OpenSpec Sync & Gitflow Integration
- [x] 4.1 Run `uv run pytest`, `uv run ruff check .`, `uv run ruff format --check .`, and `openspec validate --all`
- [x] 4.2 Archive `highz-photoz-colab-a100`, fill main spec `Purpose`, and commit/merge `--no-ff` into `develop`
