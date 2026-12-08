# fits-gpu-imaging Specification

## Purpose
Provide hardware-accelerated FITS band ingestion, memory-safe percentile and hyperbolic `asinh` normalization across CUDA, Apple Silicon MPS, and CPU devices, and calibrated Lupton false-color RGB composition for Nancy Grace Roman infrared imagery.

## Requirements

### Requirement: Automatic PyTorch accelerator selection
The system SHALL provide `get_device() -> torch.device` in `roman_lab.image_pipeline` that detects the best available compute backend in strict priority order: `cuda`, then `mps`, then `cpu`.

#### Scenario: CUDA GPU available
- **WHEN** `torch.cuda.is_available()` returns `True`
- **THEN** `get_device()` returns `torch.device("cuda")`

#### Scenario: Apple Silicon MPS available without CUDA
- **WHEN** `torch.cuda.is_available()` is `False` and `torch.backends.mps.is_available()` is `True`
- **THEN** `get_device()` returns `torch.device("mps")`

#### Scenario: CPU fallback when no GPU accelerator is available
- **WHEN** neither CUDA nor MPS is available
- **THEN** `get_device()` returns `torch.device("cpu")`

### Requirement: Memory-mapped FITS band loading with 2D HDU fallback and sanitization
The system SHALL provide `load_fits_band(fits_path: Path, ext: int = 1) -> tuple[np.ndarray, fits.Header]` in `roman_lab.image_pipeline` that opens FITS files with `memmap=True`, extracts the requested 2D science extension (defaulting to index `1` / `SCI` and dynamically falling back to the first valid 2D HDU if the requested extension is missing or not 2D), converts pixel data to `np.float32`, and replaces `NaN`, `+Inf`, and `-Inf` values using `np.nan_to_num`.

#### Scenario: Standard multi-extension FITS with SCI at index 1
- **WHEN** `load_fits_band(path, ext=1)` opens a FITS file whose HDU index `1` contains a 2D image array
- **THEN** the file is opened with `memmap=True`, the returned array has dtype `np.float32`, matches the 2D shape of HDU `1`, contains only finite values, and the corresponding `fits.Header` is returned

#### Scenario: Primary-HDU-only FITS or non-2D requested extension triggers dynamic fallback
- **WHEN** `load_fits_band(path, ext=1)` opens a FITS file where HDU `1` does not exist or has no 2D image data, while HDU `0` (or another HDU) contains a valid 2D array
- **THEN** the loader falls back to the first valid 2D HDU in the file and returns its sanitized `np.float32` array and header

#### Scenario: FITS array containing NaN and infinite values
- **WHEN** the selected 2D FITS extension contains `np.nan`, `np.inf`, or `-np.inf` pixels
- **THEN** all non-finite pixels are sanitized via `np.nan_to_num` so `np.isfinite(band).all()` is `True`

#### Scenario: Missing file or FITS without any 2D image extension
- **WHEN** `fits_path` does not exist or contains no 2D image HDU
- **THEN** `load_fits_band` raises `FileNotFoundError` (for missing path) or `ValueError` (when no valid 2D extension exists)

### Requirement: GPU-accelerated stratified-quantile asinh band normalization
The system SHALL provide `normalize_band_gpu(band: np.ndarray, low_pct: float = 0.5, high_pct: float = 99.7, device: torch.device | None = None) -> np.ndarray` in `roman_lab.image_pipeline`. It MUST estimate quantiles on at most `2_000_000` stratified pixels, apply background subtraction and `torch.asinh` stretch on the target device, and return a finite `np.float32` array in `[0.0, 1.0]`.

#### Scenario: Standard astronomical band normalization
- **WHEN** `normalize_band_gpu` is called on a 2D float array with sky background and bright point sources
- **THEN** the returned array is a `np.float32` NumPy array with the same 2D shape, all values finite and within `[0.0, 1.0]`, preserving faint background structure while compressing bright peaks

#### Scenario: Large array exceeding 2,000,000 pixels uses stratified sampling
- **WHEN** `normalize_band_gpu` receives an image with more than `2_000_000` pixels
- **THEN** quantile estimation subsamples at most `2_000_000` strided/stratified elements before invoking `torch.quantile`, avoiding memory overflow while returning a full-resolution `[0.0, 1.0]` normalized output

#### Scenario: Constant, zero, or NaN-containing band input
- **WHEN** `normalize_band_gpu` receives a constant array (where upper percentile equals lower percentile) or an array containing `NaN`/`Inf`
- **THEN** the function does not divide by zero or emit `NaN`, returning a finite `np.float32` array of zeros in `[0.0, 1.0]` for constant inputs

#### Scenario: Invalid percentile bounds or non-2D input
- **WHEN** `band.ndim != 2`, `band.size == 0`, or `not (0.0 <= low_pct < high_pct <= 100.0)`
- **THEN** `normalize_band_gpu` raises a `ValueError`

### Requirement: Calibrated Lupton false-color RGB composition
The system SHALL provide `compose_false_color_rgb(red_band: np.ndarray, green_band: np.ndarray, blue_band: np.ndarray, stretch: float = 0.4, q: float = 8.0, device: torch.device | None = None) -> np.ndarray` in `roman_lab.image_pipeline` that normalizes each infrared band via `normalize_band_gpu` and combines them using `astropy.visualization.make_lupton_rgb`.

#### Scenario: Compose three co-aligned infrared bands
- **WHEN** `compose_false_color_rgb` is called with three 2D arrays of identical shape `(H, W)`
- **THEN** each band is normalized on the active device and `make_lupton_rgb` produces an `(H, W, 3)` `uint8` RGB image array

#### Scenario: Mismatched band shapes
- **WHEN** the three input bands do not share the exact same 2D shape
- **THEN** `compose_false_color_rgb` raises a `ValueError`
