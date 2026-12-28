# transient-mover-hunting Specification

## Purpose
Provide scalable, multi-skycell differential discovery hunting over Nancy Grace Roman Space Telescope Level-4 Parquet catalogs by pairing optical (`F062`) and near-infrared (`F158`) detections, bulk-crossmatching entire skycells against historical optical and Gaia catalogs via KD-tree, screening Solar System asteroids, classifying supernova and proper-motion dipole candidates, and escalating finalists into Phase 7 forensic verification.

## Requirements

### Requirement: Rich Roman Level-4 Parquet Quality Loading and Compact Source Filtering
The system SHALL load official STScI Roman Level-4 Parquet catalogs with flux, error, PSF/morphology, and warning/image flag columns, defensively filtering out non-finite values, flagged detector artifacts, mosaic-border objects, and diffuse extended sources.

#### Scenario: Clean bright compact F062 sources pass quality cuts
- **WHEN** an L4 Parquet catalog contains a mix of clean bright compact sources (`warning_flags == 0`, `is_extended == False`, high SNR, `ab_mag <= max_ab_mag`), flagged edge artifacts, non-finite fluxes, and extended galaxies
- **THEN** only clean, interior, high-SNR compact sources within the configured magnitude and FWHM/ellipticity bounds are retained

#### Scenario: Missing optional quality columns degrade gracefully
- **WHEN** a minimal L4 Parquet catalog provides only `ra`, `dec`, `x_centroid`, `y_centroid`, and `aper04_flux` without optional `warning_flags` or `ellipticity` columns
- **THEN** the loader defaults missing quality flags cleanly without raising a `KeyError` and computes AB magnitudes from finite microjansky fluxes

### Requirement: Dual-Band Level-4 Co-Detection Self-Vetoing
The system SHALL cross-match optical (`F062`) L4 compact candidates against co-aligned near-infrared (`F158`) L4 sources via sky KD-tree to self-veto single-band cosmic rays, hot pixels, and transient detector glitches before querying external archives.

#### Scenario: Real astrophysical source confirmed in both F062 and F158
- **WHEN** a compact `F062` candidate matches a finite `F158` L4 source within the configured dual-band match radius
- **THEN** the pair is retained with its `F062 - F158` color and astrometric separation in arcseconds

#### Scenario: Single-band F062 cosmic ray rejected when dual-band confirmation is required
- **WHEN** an `F062` candidate has no `F158` L4 counterpart within the dual-band radius and `require_dual_band = True`
- **THEN** the candidate is rejected locally without issuing external network queries

### Requirement: Bulk Per-Skycell Historical Reference Catalog Retrieval
The system SHALL retrieve bulk reference catalogs covering an entire Roman skycell footprint (automatically selecting **DES DR2** for `Dec < -30 deg` or **Pan-STARRS DR1** for `Dec >= -30 deg`, paired with **Gaia DR3**) via resilient VizieR mirror fallback rather than per-source queries.

#### Scenario: Southern skycell fetches DES DR2 and Gaia DR3 in bulk
- **WHEN** bulk reference retrieval is invoked for a skycell at `Dec = -52.5 deg`
- **THEN** the system queries `DES_DR2` and `Gaia_DR3` over the skycell radius with mirror fallback and returns parsed reference records with positions, magnitudes, and stellarity

#### Scenario: Equatorial or northern skycell selects Pan-STARRS DR1 and Gaia DR3
- **WHEN** bulk reference retrieval is invoked for a COSMOS skycell at `Dec = +1.9 deg`
- **THEN** the system queries `PS1_DR1` and `Gaia_DR3` and falls back gracefully if one upstream catalog fails while recording the unavailable survey

#### Scenario: Invalid skycell radius raises ValueError
- **WHEN** `radius_arcmin <= 0`
- **THEN** the bulk reference fetcher raises a `ValueError`

### Requirement: Differential Orphan, Supernova Host, and Blink-Dipole Mover Classification
The system SHALL cross-match dual-band Roman candidates against the bulk historical reference catalog via KD-tree, flagging Roman-only orphans absent within the match radius and classifying them as `SUPERNOVA_CANDIDATE`, `HIGH_PM_MOVER_CANDIDATE`, or `ORPHAN_OPTICAL_TRANSIENT`.

#### Scenario: Optical orphan offset from a historical galaxy classified as SUPERNOVA_CANDIDATE
- **WHEN** a bright compact Roman dual-band source has no reference match within `2.0 arcsec` yet lies within `2.0–15.0 arcsec` of an extended historical galaxy (`stellarity < 0.5`)
- **THEN** the hunter classifies it as `SUPERNOVA_CANDIDATE` and records the host galaxy identifier, separation, and magnitude

#### Scenario: Orphan paired with a vanished nearby historical point source classified as HIGH_PM_MOVER_CANDIDATE
- **WHEN** a Roman orphan has a nearby historical point source (`2.0–12.0 arcsec` away) that has vanished from the Roman L4 catalog (no Roman detection within `1.5 arcsec` of the historical position)
- **THEN** the hunter classifies it as `HIGH_PM_MOVER_CANDIDATE`, recording the implied ~10-year displacement and estimated proper motion in `arcsec/yr`

#### Scenario: Isolated bright orphan without nearby host or dipole classified as ORPHAN_OPTICAL_TRANSIENT
- **WHEN** a Roman orphan has no historical match within `2.0 arcsec`, no nearby vanished dipole partner, and no nearby extended host galaxy
- **THEN** the hunter classifies it as `ORPHAN_OPTICAL_TRANSIENT`

### Requirement: Solar System Asteroid Screening and L2 Astrometric Drift Measurement
The system SHALL screen orphan candidates against the IMCCE SkyBoT asteroid ephemeris service at the Roman observation epoch and measure inter-exposure sky drift across Level-2 dithers to separate Solar System movers from stationary extragalactic transients.

#### Scenario: Known asteroid returned by SkyBoT classified as KNOWN_SOLAR_SYSTEM
- **WHEN** SkyBoT returns a Solar System body within the match cone at the observation epoch
- **THEN** the candidate is tagged `KNOWN_SOLAR_SYSTEM` with the asteroid name and angular separation

#### Scenario: Empty SkyBoT response (HTTP 204) or outage handled safely
- **WHEN** SkyBoT returns HTTP `204 No Content` or encounters a network timeout
- **THEN** no exception is raised and stationary transient classification proceeds unimpeded

#### Scenario: Inter-exposure L2 astrometric drift flags fast movers
- **WHEN** centroid positions measured across timestamped Level-2 exposures shift monotonically above the astrometric drift threshold
- **THEN** the drift analyzer reports the measured angular rate in `arcsec/hr` and flags `is_moving_in_l2 = True`

### Requirement: Multi-Skycell Hunt Orchestration and Structured Dossier Export
The system SHALL orchestrate bulk scanning across multiple Roman skycells and programs with local caching, optionally escalate surviving finalists into Phase 7 forensic verification, and export machine-readable JSON and Markdown discovery hunter reports.

#### Scenario: Multi-skycell scan aggregates candidates and exports hunter dossier
- **WHEN** the hunter scans a batch of paired skycells and exports JSON and Markdown reports
- **THEN** total scanned sources, dual-band survivors, and classified transient/mover candidates are recorded accurately in valid JSON and formatted Markdown tables
