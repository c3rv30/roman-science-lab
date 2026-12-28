"""Native Nancy Grace Roman Space Telescope ASDF, GWCS, S3, and L4 Parquet ingestion."""

from __future__ import annotations

import math
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
import pyarrow.parquet as pq
import roman_datamodels as rdm
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_area

from roman_lab.sed_photometry import (
    FILTER_PIVOT_MICRONS,
    STERADIANS_PER_SQ_DEG,
    BandMosaic,
    ujy_to_ab_mag,
)

STSCI_ROMAN_S3_BASE = "https://stpubdata.s3.amazonaws.com"
S3_XML_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
NJY_PER_UJY = 1000.0
DEFAULT_S3_TIMEOUT = 15.0
DEFAULT_MAX_LIST_PAGES = 20
DEFAULT_SIP_DEGREE = 3
DEFAULT_SIP_MAX_INV_ERROR = 0.05
DEFAULT_DOWNLOAD_WORKERS = 3

ROMAN_SKYCELL_PATTERN = re.compile(
    r"_(\d{3}[pm]\d{2}x\d{2}y\d{2})_(f\d{3}|grism|prism)_([a-z0-9]+)\.(?:asdf|parquet|json|png)$",
    re.IGNORECASE,
)
ROMAN_L2_PATTERN = re.compile(
    r"_(wfi\d{2})_(f\d{3}|grism|prism)_([a-z0-9]+)\.(?:asdf|parquet|png)$",
    re.IGNORECASE,
)

XmlFetcher = Callable[[str], bytes]
FileDownloader = Callable[[str, Path], Path]


@dataclass(frozen=True)
class RomanProductInfo:
    """Metadata and public HTTPS URL for one Roman product in STScI's AWS S3 bucket."""

    key: str
    url: str
    program_id: str
    level: str
    skycell: str | None
    band: str
    product_suffix: str
    size_bytes: int


@dataclass(frozen=True)
class RomanCatalogSource:
    """Single source record loaded from an official STScI Roman L4 Parquet source catalog."""

    label: int
    ra_deg: float
    dec_deg: float
    x_px: float
    y_px: float
    flux_ujy: float | None
    ab_mag: float | None
    fwhm_px: float | None
    is_extended: bool | None


def _default_xml_fetch(url: str) -> bytes:
    """Fetch raw XML bytes from the public STScI S3 ListObjectsV2 endpoint."""
    with urllib.request.urlopen(url, timeout=DEFAULT_S3_TIMEOUT) as response:
        return response.read()


def _default_file_download(url: str, destination: Path) -> Path:
    """Download a remote HTTPS object to ``destination`` via atomic temporary staging."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".part")
    urllib.request.urlretrieve(url, tmp_path)  # noqa: S310 - public STScI HTTPS S3 bucket
    tmp_path.replace(destination)
    return destination


def _parse_roman_s3_key(key: str, size_bytes: int) -> RomanProductInfo | None:
    """Parse program, level, skycell, filter, and product suffix from a Roman S3 key."""
    parts = key.split("/")
    if len(parts) < 5 or parts[0] != "roman" or parts[1] != "public":
        return None
    program_id = parts[2]
    level = parts[3].upper()
    filename = parts[-1]

    skycell_match = ROMAN_SKYCELL_PATTERN.search(filename)
    if skycell_match is not None:
        skycell = skycell_match.group(1)
        band = skycell_match.group(2).upper()
        suffix = skycell_match.group(3).lower()
    else:
        l2_match = ROMAN_L2_PATTERN.search(filename)
        if l2_match is None:
            return None
        skycell = None
        band = l2_match.group(2).upper()
        suffix = l2_match.group(3).lower()

    return RomanProductInfo(
        key=key,
        url=f"{STSCI_ROMAN_S3_BASE}/{key}",
        program_id=program_id,
        level=level,
        skycell=skycell,
        band=band,
        product_suffix=suffix,
        size_bytes=size_bytes,
    )


def _extract_attr_or_key(obj: Any, name: str, default: Any = None) -> Any:
    """Safely read an attribute or mapping key from a Roman DataModel metadata node."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    try:
        return getattr(obj, name)
    except AttributeError:
        try:
            return obj[name]
        except (KeyError, TypeError, IndexError):
            return default


def _to_finite_float32(array: Any) -> np.ndarray:
    """Convert a 2D science/error/weight array into a finite ``np.float32`` NumPy array."""
    arr = np.asarray(array, dtype=np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _to_optional_float(value: Any) -> float | None:
    """Convert a scalar Parquet/metadata value to a finite Python ``float`` or ``None``."""
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def gwcs_to_fits_header(
    gwcs_obj: Any,
    shape: tuple[int, int],
    metadata: dict[str, Any] | None = None,
) -> fits.Header:
    """Convert a Roman ``gwcs.WCS`` into a calibrated FITS-SIP ``Header`` with ``PIXAR_SR``.

    Roman Level-3 skycell mosaics lie on a pure tangent-plane (``TAN``) projection, so
    ``to_fits_sip`` matches the native ``gwcs`` to sub-microarcsecond accuracy while enabling
    seamless interop with ``astropy.wcs.WCS``, ``photutils``, and :class:`BandMosaic`.

    Args:
        gwcs_obj: Roman ``gwcs.WCS`` (or already-constructed ``astropy.wcs.WCS`` / ``Header``).
        shape: Image array shape ``(height, width)``.
        metadata: Optional dictionary with calibration hints (``pixel_scale_deg``, ``pixar_sr``,
            ``band``, ``skycell``, ``program_id``, ``exptime``).

    Returns:
        Calibrated :class:`astropy.io.fits.Header` containing WCS, ``NAXIS*``, and ``PIXAR_SR``.

    Raises:
        ValueError: If ``shape`` is not a positive 2D ``(height, width)`` tuple.
    """
    if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
        raise ValueError(f"shape must be a positive (height, width) tuple, got {shape}.")
    height, width = int(shape[0]), int(shape[1])
    meta = metadata or {}

    if isinstance(gwcs_obj, fits.Header):
        header = gwcs_obj.copy()
    elif isinstance(gwcs_obj, WCS):
        header = gwcs_obj.to_header()
    elif hasattr(gwcs_obj, "to_fits_sip"):
        bbox = ((0, width), (0, height))
        try:
            header = gwcs_obj.to_fits_sip(
                bounding_box=bbox,
                degree=DEFAULT_SIP_DEGREE,
                max_inv_pix_error=DEFAULT_SIP_MAX_INV_ERROR,
            )
        except Exception:  # noqa: BLE001 - fallback for steep distortion grids
            header = gwcs_obj.to_fits_sip(bounding_box=bbox, degree=2)
    else:
        raise TypeError(f"Unsupported WCS object type: {type(gwcs_obj).__name__}")

    header["NAXIS"] = 2
    header["NAXIS1"] = width
    header["NAXIS2"] = height
    header["TELESCOP"] = str(meta.get("telescope", "ROMAN"))
    header["INSTRUME"] = str(meta.get("instrument", "WFI"))
    header["BUNIT"] = str(meta.get("bunit", "MJy/sr"))

    if meta.get("band"):
        header["FILTER"] = str(meta["band"]).upper()
    if meta.get("skycell"):
        header["SKYCELL"] = str(meta["skycell"])
    if meta.get("program_id") is not None:
        header["PROGRAM"] = str(meta["program_id"])
    if meta.get("exptime") is not None and math.isfinite(float(meta["exptime"])):
        header["EXPTIME"] = float(meta["exptime"])

    pixar_sr = _to_optional_float(meta.get("pixar_sr"))
    if pixar_sr is None or pixar_sr <= 0.0:
        scale_deg = _to_optional_float(meta.get("pixel_scale_deg"))
        if scale_deg is not None and scale_deg > 0.0:
            pixar_sr = math.radians(scale_deg) ** 2
        else:
            awcs = WCS(header).celestial
            pixar_sr = float(proj_plane_pixel_area(awcs)) * STERADIANS_PER_SQ_DEG
    header["PIXAR_SR"] = float(pixar_sr)
    return header


def load_roman_asdf_band(
    asdf_path: Path,
    band: str | None = None,
) -> BandMosaic:
    """Load a calibrated Roman WFI L3 (``_coadd.asdf``) or L2 (``_cal.asdf``) ASDF file.

    Args:
        asdf_path: Path to a local Roman ``.asdf`` file.
        band: Optional filter override (e.g., ``"F158"``). Auto-resolved from
            ``meta.instrument.optical_element`` when omitted.

    Returns:
        Calibrated :class:`BandMosaic` with finite ``float32`` ``sci``, ``err``, ``wht`` arrays
        and a FITS-SIP WCS header carrying exact ``PIXAR_SR`` for AB photometry.

    Raises:
        FileNotFoundError: If ``asdf_path`` does not exist.
        ValueError: If the ASDF file does not expose a 2D ``data`` array or valid ``meta.wcs``.
    """
    path = Path(asdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"Roman ASDF file not found: {path}")

    with rdm.open(path) as dm:
        raw_data = _extract_attr_or_key(dm, "data")
        if raw_data is None or getattr(raw_data, "ndim", 0) != 2:
            raise ValueError(f"Roman ASDF file lacks a 2D data array: {path}")
        sci = _to_finite_float32(raw_data)

        raw_err = _extract_attr_or_key(dm, "err")
        err = _to_finite_float32(raw_err) if raw_err is not None else None

        raw_weight = _extract_attr_or_key(dm, "weight")
        if raw_weight is not None:
            wht = _to_finite_float32(raw_weight)
        else:
            raw_dq = _extract_attr_or_key(dm, "dq")
            if raw_dq is not None:
                wht = (np.asarray(raw_dq) == 0).astype(np.float32)
            else:
                wht = np.isfinite(np.asarray(raw_data)).astype(np.float32)

        meta = _extract_attr_or_key(dm, "meta")
        wcs_obj = _extract_attr_or_key(meta, "wcs")
        if wcs_obj is None:
            raise ValueError(f"Roman ASDF file lacks meta.wcs: {path}")

        instrument = _extract_attr_or_key(meta, "instrument")
        optical_element = _extract_attr_or_key(instrument, "optical_element")
        resolved_band = (band or str(optical_element or "")).strip().upper()
        if not resolved_band:
            raise ValueError(f"Unable to determine optical filter from {path}; pass band=...")

        wcsinfo = _extract_attr_or_key(meta, "wcsinfo")
        coadd_info = _extract_attr_or_key(meta, "coadd_info")
        exposure = _extract_attr_or_key(meta, "exposure")
        observation = _extract_attr_or_key(meta, "observation")
        photometry = _extract_attr_or_key(meta, "photometry")

        exptime = _extract_attr_or_key(coadd_info, "exposure_time")
        if exptime is None:
            exptime = _extract_attr_or_key(exposure, "effective_exposure_time")

        header_meta = {
            "telescope": _extract_attr_or_key(meta, "telescope", "ROMAN"),
            "instrument": _extract_attr_or_key(instrument, "name", "WFI"),
            "band": resolved_band,
            "skycell": _extract_attr_or_key(wcsinfo, "skycell_name"),
            "program_id": _extract_attr_or_key(observation, "program"),
            "exptime": exptime,
            "pixel_scale_deg": _extract_attr_or_key(wcsinfo, "pixel_scale"),
            "pixar_sr": _extract_attr_or_key(photometry, "pixel_area"),
        }
        header = gwcs_to_fits_header(wcs_obj, sci.shape, metadata=header_meta)

    return BandMosaic(
        band=resolved_band,
        sci=sci,
        header=header,
        err=err,
        wht=wht,
        wavelength_um=FILTER_PIVOT_MICRONS.get(resolved_band),
    )


def list_roman_s3_products(
    program_id: str,
    level: str = "L3",
    skycell: str | None = None,
    fetcher: XmlFetcher | None = None,
) -> list[RomanProductInfo]:
    """List public Roman science products for a program directly from STScI AWS S3.

    Args:
        program_id: Numeric Roman program ID string (e.g., ``"1061"`` for Abell 3128).
        level: Calibration product level (``"L2"``, ``"L3"``, or ``"L4"``).
        skycell: Optional skycell identifier filter (e.g., ``"054m53x61y62"``).
        fetcher: Optional injectable XML byte fetcher for offline unit testing.

    Returns:
        List of :class:`RomanProductInfo` entries matching the query criteria.

    Raises:
        ValueError: If ``program_id`` is empty or ``level`` is unsupported.
    """
    clean_pid = str(program_id).strip()
    clean_level = level.strip().upper()
    if not clean_pid:
        raise ValueError("program_id must be a non-empty string.")
    if clean_level not in {"L1", "L2", "L3", "L4"}:
        raise ValueError(f"level must be one of L1/L2/L3/L4, got {level!r}.")

    fetch_fn = fetcher if fetcher is not None else _default_xml_fetch
    prefix = f"roman/public/{clean_pid}/{clean_level}/"
    products: list[RomanProductInfo] = []
    continuation_token: str | None = None

    for _ in range(DEFAULT_MAX_LIST_PAGES):
        query = f"list-type=2&prefix={urllib.parse.quote(prefix, safe='/')}&max-keys=1000"
        if continuation_token is not None:
            query += f"&continuation-token={urllib.parse.quote(continuation_token, safe='')}"
        root = ET.fromstring(fetch_fn(f"{STSCI_ROMAN_S3_BASE}/?{query}"))

        for entry in root.findall("s3:Contents", S3_XML_NS):
            key = entry.findtext("s3:Key", default="", namespaces=S3_XML_NS)
            size_text = entry.findtext("s3:Size", default="0", namespaces=S3_XML_NS)
            parsed = _parse_roman_s3_key(key, int(size_text))
            if parsed is None:
                continue
            if skycell is not None and parsed.skycell != skycell:
                continue
            products.append(parsed)

        continuation_token = root.findtext(
            "s3:NextContinuationToken", default=None, namespaces=S3_XML_NS
        )
        if not continuation_token:
            break

    return products


def download_roman_skycell(
    program_id: str,
    skycell: str,
    output_dir: Path,
    bands: tuple[str, ...] | None = None,
    fetcher: XmlFetcher | None = None,
    downloader: FileDownloader | None = None,
) -> dict[str, Path]:
    """Download co-aligned Level-3 ``_coadd.asdf`` files for a Roman skycell from S3.

    Already-present local files of matching filename are reused without re-downloading.

    Args:
        program_id: Roman program ID string (e.g., ``"1061"``).
        skycell: Roman skycell name (e.g., ``"054m53x61y62"``).
        output_dir: Local directory where ASDF files are cached.
        bands: Optional tuple of filter names to fetch (e.g., ``("F062", "F158", "F213")``).
        fetcher: Optional injectable S3 XML fetcher for tests.
        downloader: Optional injectable file downloader ``(url, dest) -> Path`` for tests.

    Returns:
        Dictionary mapping filter code to local ``Path``, ordered by ascending wavelength.
    """
    products = list_roman_s3_products(program_id, level="L3", skycell=skycell, fetcher=fetcher)
    wanted = {b.strip().upper() for b in bands} if bands is not None else None

    by_band: dict[str, RomanProductInfo] = {}
    for prod in products:
        if prod.product_suffix != "coadd" or not prod.key.endswith(".asdf"):
            continue
        if wanted is not None and prod.band not in wanted:
            continue
        existing = by_band.get(prod.band)
        if existing is None or prod.size_bytes > existing.size_bytes:
            by_band[prod.band] = prod

    if not by_band:
        return {}

    dest_dir = Path(output_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    download_fn = downloader if downloader is not None else _default_file_download

    def _fetch_one(prod: RomanProductInfo) -> tuple[str, Path]:
        local_path = dest_dir / Path(prod.key).name
        if not local_path.is_file():
            download_fn(prod.url, local_path)
        return prod.band, local_path

    ordered_prods = sorted(
        by_band.values(),
        key=lambda p: (FILTER_PIVOT_MICRONS.get(p.band, 99.0), p.band),
    )
    downloaded: dict[str, Path] = {}
    with ThreadPoolExecutor(max_workers=DEFAULT_DOWNLOAD_WORKERS) as pool:
        for band_name, path in pool.map(_fetch_one, ordered_prods):
            downloaded[band_name] = path

    return {
        b: downloaded[b]
        for b in sorted(downloaded, key=lambda name: (FILTER_PIVOT_MICRONS.get(name, 99.0), name))
    }


def load_roman_parquet_catalog(
    parquet_path: Path,
    flux_column: str = "aper04_flux",
) -> list[RomanCatalogSource]:
    """Load an official STScI Roman Level-4 ``*_cat.parquet`` source catalog.

    STScI ``romancal`` Parquet catalogs report aperture and Kron fluxes in nanojanskys
    (``nJy``); this loader converts ``flux_column`` to microjanskys (``uJy``) for direct
    comparison against :func:`roman_lab.sed_photometry.measure_sky_aperture_band`.

    Args:
        parquet_path: Local path to a Roman L4 ``.parquet`` file.
        flux_column: Flux column in ``nJy`` to convert to ``uJy`` (default ``"aper04_flux"``).

    Returns:
        List of :class:`RomanCatalogSource` rows with finite sky coordinates.

    Raises:
        FileNotFoundError: If ``parquet_path`` does not exist.
        ValueError: If required columns (``ra``, ``dec``, ``x_centroid``, ``y_centroid``)
            are absent.
    """
    path = Path(parquet_path)
    if not path.is_file():
        raise FileNotFoundError(f"Roman Parquet catalog not found: {path}")

    table = pq.read_table(path)
    cols = set(table.column_names)
    required = {"ra", "dec", "x_centroid", "y_centroid"}
    missing = sorted(required - cols)
    if missing:
        raise ValueError(f"Roman Parquet catalog missing required columns {missing}: {path}")

    n_rows = table.num_rows
    labels = table["label"].to_pylist() if "label" in cols else list(range(1, n_rows + 1))
    ras = table["ra"].to_pylist()
    decs = table["dec"].to_pylist()
    xs = table["x_centroid"].to_pylist()
    ys = table["y_centroid"].to_pylist()
    fluxes = table[flux_column].to_pylist() if flux_column in cols else [None] * n_rows
    abmags = table["kron_abmag"].to_pylist() if "kron_abmag" in cols else [None] * n_rows
    fwhms = table["fwhm"].to_pylist() if "fwhm" in cols else [None] * n_rows
    ext_flags = table["is_extended"].to_pylist() if "is_extended" in cols else [None] * n_rows

    sources: list[RomanCatalogSource] = []
    for idx in range(n_rows):
        ra = _to_optional_float(ras[idx])
        dec = _to_optional_float(decs[idx])
        x_px = _to_optional_float(xs[idx])
        y_px = _to_optional_float(ys[idx])
        if ra is None or dec is None or x_px is None or y_px is None:
            continue
        raw_njy = _to_optional_float(fluxes[idx])
        flux_ujy = (raw_njy / NJY_PER_UJY) if raw_njy is not None else None
        ab_mag = _to_optional_float(abmags[idx])
        if ab_mag is None and flux_ujy is not None:
            ab_mag = ujy_to_ab_mag(flux_ujy)
        is_ext = bool(ext_flags[idx]) if ext_flags[idx] is not None else None
        sources.append(
            RomanCatalogSource(
                label=int(labels[idx]),
                ra_deg=ra,
                dec_deg=dec,
                x_px=x_px,
                y_px=y_px,
                flux_ujy=flux_ujy,
                ab_mag=ab_mag,
                fwhm_px=_to_optional_float(fwhms[idx]),
                is_extended=is_ext,
            )
        )
    return sources


def crossmatch_roman_l4_catalog(
    sky_coords_deg: list[tuple[float, float]],
    l4_sources: list[RomanCatalogSource],
    max_sep_arcsec: float = 0.5,
) -> list[tuple[RomanCatalogSource | None, float | None]]:
    """Cross-match sky positions against an STScI Roman L4 Parquet catalog via KD-tree.

    Args:
        sky_coords_deg: Query ``(ra_deg, dec_deg)`` ICRS positions.
        l4_sources: Reference :class:`RomanCatalogSource` list from
            :func:`load_roman_parquet_catalog`.
        max_sep_arcsec: Maximum angular separation in arcseconds for a valid match.

    Returns:
        List matching ``sky_coords_deg`` order of ``(source, separation_arcsec)`` or
        ``(None, None)`` when no L4 catalog entry lies within ``max_sep_arcsec``.

    Raises:
        ValueError: If ``max_sep_arcsec <= 0``.
    """
    if max_sep_arcsec <= 0.0:
        raise ValueError(f"max_sep_arcsec must be positive, got {max_sep_arcsec}.")
    if not sky_coords_deg:
        return []
    if not l4_sources:
        return [(None, None) for _ in sky_coords_deg]

    query_sky = SkyCoord(
        ra=[c[0] for c in sky_coords_deg] * u.deg,
        dec=[c[1] for c in sky_coords_deg] * u.deg,
        frame="icrs",
    )
    ref_sky = SkyCoord(
        ra=[s.ra_deg for s in l4_sources] * u.deg,
        dec=[s.dec_deg for s in l4_sources] * u.deg,
        frame="icrs",
    )
    match_idx, sep2d, _ = query_sky.match_to_catalog_sky(ref_sky)
    sep_arcsec = sep2d.to(u.arcsec).value

    results: list[tuple[RomanCatalogSource | None, float | None]] = []
    for idx, sep in zip(match_idx, sep_arcsec, strict=True):
        if float(sep) <= max_sep_arcsec:
            results.append((l4_sources[int(idx)], float(sep)))
        else:
            results.append((None, None))
    return results
