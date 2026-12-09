## ADDED Requirements

### Requirement: Six-band JWST high-redshift Colab A100 discovery notebook
The system SHALL provide a valid nbformat v4 Jupyter notebook at `notebooks/colab_a100_highz_hunter.ipynb` written in English that orchestrates a 6-band (`F090W`, `F150W`, `F200W`, `F277W`, `F356W`, `F444W`, `~175 MP`) high-redshift dropout and morphological anomaly discovery workflow on Google Colab Pro (NVIDIA A100) using public `roman_lab` APIs.

#### Scenario: High-z Colab notebook validity, compilation, and public API conformance
- **WHEN** `notebooks/colab_a100_highz_hunter.ipynb` is parsed as JSON and its Python cells are stripped of IPython magics
- **THEN** every code cell compiles cleanly under `ast.parse`, conforms to nbformat v4, references valid `roman_lab.__all__` symbols (including multi-band CAE, artifact vetting, forced sky-aperture AB photometry, `photo-z` estimation, and live SIMBAD/NED cross-matching), and packages generated figures and reports into an exportable ZIP archive
