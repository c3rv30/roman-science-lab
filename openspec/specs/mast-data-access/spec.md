# mast-data-access Specification

## Purpose
Enable querying Nancy Grace Roman Space Telescope calibrated image observations from the MAST public archive, strictly filtering and downloading calibrated science FITS products, and activating AWS S3 cloud streaming for cloud-native execution environments.

## Requirements

### Requirement: Query Roman calibrated image observations from MAST
The system SHALL provide `search_roman_observations(target_name: str | None = None, max_rows: int = 25) -> Table` in `roman_lab.mast_client` to query `astroquery.mast.Observations.query_criteria` restricted to `obs_collection="ROMAN"`, `dataproduct_type="image"`, and `calib_level=[2, 3]`, returning at most `max_rows` rows.

#### Scenario: Query observations without a target filter
- **WHEN** `search_roman_observations(max_rows=10)` is called with `target_name=None`
- **THEN** `Observations.query_criteria` is invoked with `obs_collection="ROMAN"`, `dataproduct_type="image"`, and `calib_level=[2, 3]` without an `objectname` filter, and the returned Astropy `Table` contains at most 10 rows

#### Scenario: Query observations filtered by target name
- **WHEN** `search_roman_observations(target_name="NGC 1234", max_rows=25)` is called
- **THEN** `Observations.query_criteria` includes `objectname="NGC 1234"` in addition to the Roman image criteria, and returns at most 25 rows

#### Scenario: Invalid max_rows parameter
- **WHEN** `search_roman_observations(max_rows=0)` or a negative `max_rows` is passed
- **THEN** the function raises a `ValueError`

### Requirement: Filter and download calibrated science FITS products
The system SHALL provide `download_science_fits(obs_table: Table, output_dir: Path, max_files: int = 3) -> list[Path]` in `roman_lab.mast_client` that retrieves observation products, filters strictly for calibrated science FITS files (`productType="SCIENCE"`, `extension="fits"`, `mrp_only=False`), limits downloads to at most `max_files`, downloads flat into `output_dir`, and returns existing local `Path` objects.

#### Scenario: Download calibrated science FITS files into a target directory
- **WHEN** `download_science_fits(obs_table, output_dir, max_files=3)` is called with a non-empty observation table containing at least 3 matching science FITS products
- **THEN** `output_dir` is created if it does not exist, `Observations.get_product_list` and `Observations.filter_products` are invoked with `productType="SCIENCE"`, `extension="fits"`, and `mrp_only=False`, at most 3 products are passed to `Observations.download_products(..., download_dir=str(output_dir), flat=True)`, and the function returns the list of downloaded local `Path` objects

#### Scenario: Empty observation table or no matching science FITS products
- **WHEN** `obs_table` has zero rows or product filtering yields zero matching FITS products
- **THEN** `Observations.download_products` is not called and the function returns an empty list `[]`

#### Scenario: Invalid max_files parameter
- **WHEN** `download_science_fits` is called with `max_files <= 0`
- **THEN** the function raises a `ValueError`

### Requirement: Enable AWS S3 cloud streaming
The system SHALL provide `enable_s3_streaming() -> None` in `roman_lab.mast_client` to enable direct cloud dataset access via `Observations.enable_cloud_dataset(provider="AWS", profile="default")` for cloud environments such as Google Colab.

#### Scenario: Activate MAST AWS cloud dataset streaming
- **WHEN** `enable_s3_streaming()` is called
- **THEN** `Observations.enable_cloud_dataset(provider="AWS", profile="default")` is invoked without requiring local file downloads
