# catalog-cross-matching Specification

## Purpose
Provide WCS sky-coordinate conversion, resilient live astronomical catalog cross-matching against SIMBAD (IVOA TAP with mirror fallback) and NASA/IPAC NED, `KNOWN` vs. `UNCATALOGED CANDIDATE` classification with ESASky/Aladin links, and structured discovery report export.

## Requirements

### Requirement: WCS pixel-to-sky ICRS coordinate conversion
The system SHALL provide `pixels_to_sky_coords(coords: list[tuple[float, float]], header: fits.Header) -> list[tuple[float, float]]` in `roman_lab.catalog_matcher` converting pixel `(x, y)` coordinates into `(ra_deg, dec_deg)` in ICRS degrees using `astropy.wcs.WCS`.

#### Scenario: Valid TAN-projected FITS header conversion
- **WHEN** `pixels_to_sky_coords` converts the reference pixel `(CRPIX1 - 1, CRPIX2 - 1)` of a valid celestial FITS header
- **THEN** it returns `(CRVAL1, CRVAL2)` within `1e-4` degrees

### Requirement: Resilient SIMBAD IVOA TAP cone search with mirror fallback
The system SHALL provide `query_simbad_cone(ra_deg: float, dec_deg: float, radius_arcsec: float = 3.0, timeout: float = 12.0, mirrors: tuple[str, ...] = ("simbad.cfa.harvard.edu", "simbad.cds.unistra.fr")) -> list[CatalogMatch]` executing an ADQL JSON cone search against the configured SIMBAD TAP mirrors in order.

#### Scenario: First mirror succeeds and returns sorted CatalogMatch entries
- **WHEN** the primary SIMBAD TAP mirror returns valid JSON match rows
- **THEN** `query_simbad_cone` returns `CatalogMatch` objects with `catalog="SIMBAD"`, exact `separation_arcsec`, and optional `redshift`, sorted by ascending separation

#### Scenario: Primary mirror fails and fallback mirror succeeds
- **WHEN** the first SIMBAD mirror raises an HTTP or network error and the second mirror returns valid JSON
- **THEN** `query_simbad_cone` seamlessly falls back to the second mirror and returns parsed matches

#### Scenario: Invalid cone search radius
- **WHEN** `radius_arcsec <= 0`
- **THEN** `query_simbad_cone` raises a `ValueError`

### Requirement: NASA/IPAC NED cone search compatibility
The system SHALL provide `query_ned_cone(ra_deg: float, dec_deg: float, radius_arcsec: float = 3.0) -> list[CatalogMatch]` querying `astroquery.ipac.ned.Ned.query_region`, handling both `astroquery 0.4.12+` column names (`Phys Type`, `Redshift (z)`) and legacy names (`Type`, `Redshift`), and returning an empty list when no extragalactic objects match.

#### Scenario: NED returns extragalactic match with redshift
- **WHEN** `Ned.query_region` returns a table containing `Object Name`, `RA`, `Dec`, `Phys Type`, and `Redshift (z)`
- **THEN** `query_ned_cone` parses `CatalogMatch` objects with `catalog="NED"` and accurate `separation_arcsec`

#### Scenario: NED finds no objects in cone
- **WHEN** `Ned.query_region` returns an empty table or raises a no-result error
- **THEN** `query_ned_cone` returns an empty list `[]`

### Requirement: Dual-catalog candidate classification and discovery report export
The system SHALL provide `crossmatch_candidates(...) -> list[AnomalyCandidate]` and `export_candidates_report(candidates: list[AnomalyCandidate], json_path: Path, markdown_path: Path | None = None) -> None` in `roman_lab.catalog_matcher`.

#### Scenario: Candidates with zero matches are flagged as UNCATALOGED CANDIDATE
- **WHEN** both SIMBAD and NED return empty match lists for a candidate's sky position
- **THEN** `crossmatch_candidates` creates an `AnomalyCandidate` with `status="UNCATALOGED CANDIDATE"`, `best_match=None`, and valid `esasky_url` and `aladin_url` links

#### Scenario: Candidates with catalog matches are flagged as KNOWN
- **WHEN** either SIMBAD or NED returns one or more matches
- **THEN** `crossmatch_candidates` marks `status="KNOWN"` and selects the closest match by `separation_arcsec` as `best_match`

#### Scenario: Exporting machine-readable JSON and Markdown reports
- **WHEN** `export_candidates_report` writes `json_path` and `markdown_path`
- **THEN** `json_path` contains valid JSON serializing all candidates and `markdown_path` contains a formatted summary table with status, coordinates, best match, and ESASky links
