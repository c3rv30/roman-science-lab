# roman-asdf-ingestion Specification

## Purpose
Provide native Nancy Grace Roman Space Telescope Wide Field Instrument (WFI) ASDF (`_coadd.asdf` / `_cal.asdf`), GWCS-to-FITS-SIP WCS bridging, public STScI AWS S3 skycell discovery and download, and official Level-4 Parquet source catalog ingestion and KD-tree cross-matching.

## Requirements

### Requirement: Roman GWCS to Calibrated FITS-SIP Header Conversion
The system SHALL convert Roman `gwcs.WCS` objects into Astropy-compatible FITS-SIP headers (`gwcs_to_fits_header`) preserving sub-milliarcsecond astrometry and recording exact `PIXAR_SR`, `TELESCOP`, `INSTRUME`, `FILTER`, `SKYCELL`, and `EXPTIME` metadata.

#### Scenario: Tangent-plane Roman GWCS roundtrips through FITS-SIP header
- **WHEN** `gwcs_to_fits_header` converts a tangent-plane Roman `gwcs.WCS` with known pixel scale and shape
- **THEN** the resulting FITS header yields sky coordinates agreeing within `< 1e-4 arcsec` and exact `PIXAR_SR`

### Requirement: Native Roman WFI ASDF Band Loading
The system SHALL load calibrated Roman Level-3 (`_coadd.asdf`, `MosaicModel`) and Level-2 (`_cal.asdf`, `ImageModel`) ASDF products via `load_roman_asdf_band` into calibrated `BandMosaic` instances with finite `float32` science, error, and weight arrays ready for forced AB photometry and GPU computer vision.

#### Scenario: Calibrated Roman L3 and L2 ASDF models recover exact microjansky flux
- **WHEN** `load_roman_asdf_band` opens a Roman L3 mosaic or L2 calibrated image containing a synthetic `MJy/sr` point source and NaN border pixels
- **THEN** non-finite pixels are sanitized to `0.0`, filter wavelength and `PIXAR_SR` are resolved automatically, and `measure_sky_aperture_band` recovers the injected microjansky flux within `3%`

### Requirement: Public STScI S3 Roman Skycell Discovery and Caching
The system SHALL enumerate public Roman products under `s3://stpubdata/roman/public/{program_id}/{level}/` with pagination (`list_roman_s3_products`) and download wavelength-ordered multi-band L3 `_coadd.asdf` skycells while reusing already-cached local files (`download_roman_skycell`).

#### Scenario: Multi-page S3 listing and cached skycell download
- **WHEN** `download_roman_skycell` fetches a multi-band skycell whose `F062` file already exists on disk
- **THEN** it returns local paths ordered by pivot wavelength (`F062`, `F158`, `F213`) and downloads only missing bands

### Requirement: Official STScI Level-4 Parquet Catalog Loading and Cross-Matching
The system SHALL load Roman Level-4 `*_cat.parquet` catalogs (`load_roman_parquet_catalog`), converting nanojansky (`nJy`) fluxes into microjanskys (`µJy`) and AB magnitudes, and cross-match detected coordinates via KD-tree (`crossmatch_roman_l4_catalog`).

#### Scenario: L4 Parquet unit conversion and sky cross-matching
- **WHEN** `load_roman_parquet_catalog` reads an L4 Parquet table and `crossmatch_roman_l4_catalog` queries positions within `0.5 arcsec`
- **THEN** fluxes are converted from `nJy` to `µJy` (`/ 1000.0`), missing `kron_abmag` falls back to `ujy_to_ab_mag`, and matched records return the nearest `RomanCatalogSource` with angular separation in arcseconds
