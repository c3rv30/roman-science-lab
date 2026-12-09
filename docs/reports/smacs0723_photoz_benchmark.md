# SMACS 0723 Real 6-Band JWST NIRCam (`0.90–4.42 µm`) Photo-z Spectroscopic Benchmark

- **Spectroscopic Galaxies Evaluated (`z_spec = 1.08 – 8.50`):** 8
- **Normalized Median Absolute Deviation (`σ_NMAD`):** `0.1065`
- **Catastrophic Outliers (`|Δz| / (1 + z_spec) > 0.15`):** `3 / 8`

> Short-Wavelength bands (`F090W`, `F150W`, `F200W` — `0.031"/px`, `1.68 GB` each on STScI S3) were streamed live via zero-disk HTTP 206 Range sub-mosaics (`roman_lab.remote_fits`), combined with local Long-Wavelength mosaics (`F277W`, `F356W`, `F444W` — `0.063"/px`), and measured with WCS-aligned `SkyCircularAperture` forced AB photometry.

| Target | NASA NED Reference | z_spec | z_phot (68% CI) | |Δz|/(1+z) | P(z≥6) | F090W (AB) | F150W (AB) | F444W (AB) | SED Class | Best Template |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **JWST ERO 04590** | `[DMD2023] 34086 (NIRSpec)` | **8.496** | **7.90** (`[7.76, 8.26]`) | `0.063` | `1.00` | >28.83 | 27.28 | 26.36 | `DROPOUT_CANDIDATE` | `NEBULAR_EMISSION_GALAXY` |
| **JWST ERO 06355** | `[BIO2023] S0723 Z-3226926062 (NIRSpec)` | **7.664** | **8.35** (`[8.15, 8.57]`) | `0.079` | `1.00` | >29.12 | 26.49 | 24.98 | `DROPOUT_CANDIDATE` | `BLUE_CONTINUUM` |
| **JWST ERO 10612** | `[BIO2023] S0723 Z-3201526042 (NIRSpec)` | **7.659** | **8.15** (`[7.92, 8.29]`) | `0.057` | `1.00` | >29.11 | 26.89 | 26.24 | `DROPOUT_CANDIDATE` | `NEBULAR_EMISSION_GALAXY` |
| **JWST ERO 05144** | `SMACS J0723:[NDA2023] 07261 (NIRSpec)` | **6.379** | **6.20** (`[6.15, 6.22]`) | `0.024` | `1.00` | 27.99 | 27.23 | 26.90 | `EXTREMELY_RED_OBJECT` | `NEBULAR_EMISSION_GALAXY` |
| **SMACS #9 G_Lens** | `SMACS J0723-73:[MJR2023] 013.4` | **3.230** | **2.35** (`[1.77, 2.49]`) | `0.208` | `0.00` | 26.26 | 25.60 | 25.57 | `RED_GALAXY` | `BLUE_CONTINUUM` |
| **SMACS WDF-C-2420** | `[MS2023] WDF-C-2420 (NIRSpec)` | **2.741** | **4.00** (`[3.85, 4.05]`) | `0.336` | `0.00` | >28.84 | 28.63 | 23.38 | `DROPOUT_CANDIDATE` | `DUSTY_STAR_FORMING` |
| **SMACS #5 Giant Arc** | `SMACS J0723-7327:[ICR2022] 321` | **1.500** | **1.50** (`[1.38, 1.62]`) | `0.000` | `0.00` | 25.95 | 24.73 | 23.18 | `EXTREMELY_RED_OBJECT` | `DUSTY_STAR_FORMING` |
| **SMACS #1 Stretch** | `SMACS J0723:[NDA2023] 00680.3` | **1.082** | **1.40** (`[1.34, 6.16]`) | `0.153` | `0.24` | 24.82 | 24.32 | 24.56 | `BLUE_OR_FLAT` | `BLUE_CONTINUUM` |
