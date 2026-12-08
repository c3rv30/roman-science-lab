# photometric-source-extraction Specification

## Purpose
Estimate 2D sky background, detect point and extended astronomical sources into an Astropy photometric catalog, and extract boundary-safe cutout batches suitable for downstream PyTorch vision models.

## Requirements

### Requirement: 2D background estimation and astronomical source detection
The system SHALL provide `detect_astronomical_sources(band: np.ndarray, fwhm: float = 3.0, threshold_sigma: float = 5.0) -> Table` in `roman_lab.source_detector`. It MUST estimate 2D sky background via `Background2D` (`MedianBackground`), detect sources via `DAOStarFinder`, and return a flux-descending Astropy `Table` with `xcentroid`, `ycentroid`, `flux`, and `mag`.

#### Scenario: Detect synthetic Gaussian stars in a noisy background
- **WHEN** `detect_astronomical_sources` is called on a 2D image containing synthetic Gaussian point sources embedded in Gaussian sky noise
- **THEN** the returned Astropy `Table` contains columns `xcentroid`, `ycentroid`, `flux`, and `mag`, detects the injected sources near their true centroids, and is sorted in descending order of `flux`

#### Scenario: Blank noise-only image yields an empty structured catalog
- **WHEN** `detect_astronomical_sources` is called on a 2D image containing only uniform sky noise with no peaks above `threshold_sigma`
- **THEN** the function returns an empty Astropy `Table` with the expected schema columns (`xcentroid`, `ycentroid`, `flux`, `mag`) rather than returning `None`

#### Scenario: Small image dimensions adjust Background2D box size safely
- **WHEN** `detect_astronomical_sources` is called on a small 2D array (e.g., `64x64`) smaller than standard large-frame box sizes
- **THEN** the background box size adapts safely to the image dimensions so `Background2D` succeeds without error

#### Scenario: Non-2D or invalid parameters
- **WHEN** `band.ndim != 2`, `band.size == 0`, `fwhm <= 0`, or `threshold_sigma <= 0`
- **THEN** `detect_astronomical_sources` raises a `ValueError`

### Requirement: Boundary-safe astronomical cutout batch extraction
The system SHALL provide `extract_cutouts(band: np.ndarray, coords: list[tuple[float, float]], size: int = 128) -> np.ndarray` in `roman_lab.source_detector` that extracts a `(N, size, size)` `np.float32` batch of image cutouts centered on each `(x, y)` coordinate, zero-padding seamlessly when a cutout extends beyond the image boundaries.

#### Scenario: Extract cutouts for interior source coordinates
- **WHEN** `extract_cutouts(band, coords, size=32)` is called with `N` coordinates well inside the image boundaries
- **THEN** it returns a `np.float32` array of shape `(N, 32, 32)` where each cutout is centered at the corresponding `(x, y)` coordinate

#### Scenario: Extract cutouts near or on image edges
- **WHEN** `extract_cutouts(band, coords=[(1.0, 1.0), (W - 1.0, H - 1.0)], size=32)` is called with coordinates whose cutout windows extend past image borders
- **THEN** the function returns a valid `np.float32` array of shape `(2, 32, 32)` with out-of-bounds pixels filled with `0.0` and without raising an index error

#### Scenario: Empty coordinate list
- **WHEN** `extract_cutouts(band, coords=[], size=64)` is called
- **THEN** it returns an empty `np.float32` array of shape `(0, 64, 64)`

#### Scenario: Invalid cutout size or non-2D band
- **WHEN** `band.ndim != 2` or `size <= 0`
- **THEN** `extract_cutouts` raises a `ValueError`
