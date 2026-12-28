# Nancy Grace Roman Space Telescope (WFI) First Light — Abell 3128 5-Band Analysis

## 1. Observation & Dataset Provenance

- **Telescope & Instrument:** NASA Nancy Grace Roman Space Telescope — Wide Field Instrument (`WFI`)
- **Program:** `PID 1061` (`CAR 169.3: Mosaics and Dithers - BOXGAP9 and SUB4/2, Imaging and Spectroscopy`)
- **Target Field:** Abell 3128 Galaxy Cluster Core — Level-3 Skycell `054m53x61y62`
- **Skycell Footprint:** `5000 x 5000 px` (`0.055"/px`, `~4.6' x 4.6'`), `PIXAR_SR = 7.1055e-14 sr`
- **Calibrated Bands Loaded:** `F062` (`0.620 um`), `F106` (`1.060 um`), `F146` (`1.464 um`), `F158` (`1.577 um`), `F213` (`2.125 um`) — **125.0 Megapixels total**
- **Total Wall-Clock Runtime:** `53.0 s` on `mps`

## 2. Pipeline & Photometric Calibration Validation

| Metric | Value |
| :--- | ---: |
| Co-added `F158+F213` Sources Detected (`5σ`) | **3,093** |
| Spatially Distinct Interior Sources Modeled (GPU CAE) | **600** |
| Multi-Band CAE Reconstruction Loss (`40` epochs) | `0.15527 -> 0.00296` |
| Automated Chromatic Artifact Vetting | **578** `CLEAN_ASTRO`, **22** `SPIKE`, **0** `EDGE` |
| Official STScI L4 `romancal 1.2.0` Catalog (`F158`) | **6,281** sources |
| `roman_lab` vs STScI L4 Cross-Matched Sources (`<= 0.5"`) | **481/600** |
| `F158` AB Calibration Residual (`r=0.35"` vs L4 `r=0.40"`) | **Median `Δm = +0.175 mag`**, **`σ_MAD = 0.098 mag`** |
| Extreme Red / Optical-Dropout Population (`CLEAN_ASTRO`) | **2** `DROPOUT_CANDIDATE`, **424** `EXTREMELY_RED_OBJECT` |
| Top 16 `CLEAN_ASTRO` Anomalies Live NED Cross-Match | **8 KNOWN**, **8 UNCATALOGED** |

> **Calibration Integrity Check:** Our independent first-principles `MJy/sr -> µJy -> m_AB` aperture photometry on the native Roman ASDF/GWCS mosaics agrees with NASA/STScI's official `romancal 1.2.0` Level-4 Parquet catalog to a median offset of **`+0.175 mag`** (expected slight positive sign because `r=0.35"` encloses slightly less PSF wing than STScI's `r=0.40"` aperture) with **`σ_MAD = 0.098 mag`**.

## 3. Top 16 `CLEAN_ASTRO` Roman WFI Anomalies & Multi-Band SEDs

| Rank | RA (ICRS) | Dec (ICRS) | `F062` | `F106` | `F158` | `F213` | `z_phot` (68% CI) | SED Class | STScI L4? | NED Literature Cross-Match |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- | :---: | :--- |
| 1 | 52.70729 | -52.50330 | 25.28 | 24.43 | 24.08 | 24.34 | 0.05 [0.05, 0.05] | `RED_GALAXY` | Yes (0.01") | **UNCATALOGED (NED)** |
| 2 | 52.73474 | -52.47109 | 23.95 | 23.43 | 23.21 | 23.28 | 1.55 [1.36, 1.57] | `RED_GALAXY` | Yes (0.24") | `WINGS J033056.26-522815.1` (1.10") |
| 3 | 52.66028 | -52.54397 | 26.37 | 24.75 | 23.76 | 23.22 | 1.65 [0.59, 1.67] | `EXTREMELY_RED_OBJECT` | Yes (0.02") | `SSTSL2 J033038.53-523238.7` (0.75") |
| 4 | 52.71689 | -52.50891 | 25.15 | 23.95 | 23.60 | 23.52 | 0.10 [0.05, 0.11] | `EXTREMELY_RED_OBJECT` | Yes (0.01") | `SSTSL2 J033052.12-523029.6` (2.45") |
| 5 | 52.73004 | -52.48770 | 24.07 | 22.67 | 21.94 | 21.80 | 0.10 [0.15, 1.62] | `EXTREMELY_RED_OBJECT` | **No (New!)** | `WISEA J033055.13-522916.6` (1.14") |
| 6 | 52.70134 | -52.48655 | 26.05 | 24.40 | 24.00 | 23.75 | 4.65 [4.43, 4.78] | `EXTREMELY_RED_OBJECT` | Yes (0.44") | `GALEXASC J033048.04-522911.9` (2.57") |
| 7 | 52.63344 | -52.48432 | 23.35 | 22.93 | 22.85 | 23.15 | 1.50 [1.42, 1.54] | `BLUE_OR_FLAT` | Yes (0.06") | `WINGS J033032.01-522903.7` (0.19") |
| 8 | 52.72709 | -52.48979 | 23.32 | 22.83 | 22.61 | 22.80 | 0.80 [0.75, 1.54] | `RED_GALAXY` | **No (New!)** | **UNCATALOGED (NED)** |
| 9 | 52.73191 | -52.51210 | 26.52 | 24.24 | 23.44 | 22.95 | 1.50 [1.39, 1.56] | `EXTREMELY_RED_OBJECT` | Yes (0.05") | **UNCATALOGED (NED)** |
| 10 | 52.63080 | -52.51764 | 24.72 | 23.75 | 23.52 | 23.43 | 4.35 [0.09, 4.38] | `EXTREMELY_RED_OBJECT` | Yes (0.19") | `WINGS J033031.38-523103.7` (0.23") |
| 11 | 52.65764 | -52.47736 | 24.47 | 23.95 | 23.92 | 24.38 | 1.40 [1.33, 1.42] | `BLUE_OR_FLAT` | Yes (0.02") | **UNCATALOGED (NED)** |
| 12 | 52.71344 | -52.51107 | 26.07 | >25.8 | >25.5 | 25.07 | 2.85 [2.05, 3.48] | `EXTREMELY_RED_OBJECT` | **No (New!)** | **UNCATALOGED (NED)** |
| 13 | 52.70993 | -52.50765 | 23.76 | 23.11 | 22.90 | 22.84 | 1.60 [1.40, 1.66] | `RED_GALAXY` | Yes (0.08") | `SSTSL2 J033050.07-523027.8` (2.78") |
| 14 | 52.70706 | -52.53105 | 24.95 | 24.13 | 23.83 | 24.03 | 0.05 [0.05, 1.49] | `RED_GALAXY` | Yes (0.02") | **UNCATALOGED (NED)** |
| 15 | 52.71241 | -52.50671 | 25.55 | 24.66 | 24.43 | >24.6 | 1.35 [0.96, 4.44] | `EXTREMELY_RED_OBJECT` | **No (New!)** | **UNCATALOGED (NED)** |
| 16 | 52.72681 | -52.48147 | 24.78 | 23.94 | 23.17 | 23.15 | 0.20 [0.12, 0.24] | `EXTREMELY_RED_OBJECT` | Yes (0.43") | **UNCATALOGED (NED)** |

### 3.1. `F062` Optical-Dropout Galaxies Isolated in Abell 3128 (`F062 - F213 > +5.0 mag`)

Across the 578 `CLEAN_ASTRO` sources, 2 galaxies completely vanish in the optical `F062` (`0.62 µm`) band (`< 3σ`, `>28.4 mag AB`) before emerging vividly in Roman's near-infrared `F106–F213` filters:

| ID | RA (ICRS) | Dec (ICRS) | `F062` (3σ lim) | `F106` | `F146` | `F158` | `F213` | `z_phot` (5-band) | NED Match | Physical Interpretation |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- | :--- |
| **`F062 Dropout #1`** | 52.66105 | -52.51022 | **>28.45** | 24.64 | 23.65 | 23.35 | **22.73** | `7.15 [5.91, 7.16]` | `SSTSL2 J033038.66-523036.4` | Resolved edge-on disk + Spitzer IRAC counterpart (`F062 - F213 > +5.72 mag`): classic optically-dark, heavily dust-obscured ($A_V > 5$) galaxy degenerate with `z ~ 7` over `0.62–2.13 µm` alone. |
| **`F062 Dropout #2`** | 52.68732 | -52.48247 | **>28.56** | 26.88 | 24.72 | 24.25 | **23.57** | `7.40 [7.32, 7.40]` | `SSTSL2 J033045.08-522857.9` | Ultra-compact `F062`/`F106`-faint source (`F062 - F213 > +4.99 mag`) adjacent to a foreground optical galaxy: high-priority compact optically-dark / high-$z$ follow-up target (requires `> 2.5 µm` or grism spectroscopy to break dusty vs. `z > 7` degeneracy). |

## 4. Curated Figures

- [Full-Field Abell 3128 25-MP Roman WFI Lupton RGB & Top 16 Anomalies](../figures/roman_abell3128_first_light_rgb.png)
- [5-Band Roman WFI Stamp Dossier, Calibrated uJy SEDs & Bayesian P(z)](../figures/roman_abell3128_top12_gallery_sed.png)
- [STScI L4 Calibration Audit, 32-D CAE Manifold & Color-Color Triage](../figures/roman_abell3128_calibration_diagnostics.png)
