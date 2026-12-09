"""Zero-disk HTTP Range byte-streaming of calibrated sub-mosaics from cloud FITS archives."""

from __future__ import annotations

import math
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

from roman_lab.sed_photometry import BandMosaic, resolve_pixar_sr

FITS_BLOCK_BYTES = 2880
HEADER_CHUNK_BYTES = 10 * FITS_BLOCK_BYTES
DEFAULT_RANGE_TIMEOUT = 20.0

RangeFetcher = Callable[[str, int, int], bytes]


@dataclass(frozen=True)
class RemoteHDUEntry:
    """Header metadata and exact byte offset of an uncompressed FITS extension."""

    extname: str
    header: fits.Header
    data_offset: int
    bitpix: int


@dataclass(frozen=True)
class RemoteFITSIndex:
    """Cached byte-offset directory for ``SCI``, ``ERR``, and ``WHT`` HDUs of a remote FITS URL."""

    url: str
    hdus: dict[str, RemoteHDUEntry]


def _http_fetch_range(url: str, start_byte: int, end_byte: int) -> bytes:
    """Fetch an inclusive byte range ``[start_byte, end_byte]`` via HTTP 206 Partial Content."""
    request = urllib.request.Request(
        url,
        headers={"Range": f"bytes={start_byte}-{end_byte}"},
    )
    with urllib.request.urlopen(request, timeout=DEFAULT_RANGE_TIMEOUT) as response:
        return response.read()


def _bitpix_to_numpy_dtype(bitpix: int) -> np.dtype:
    """Map standard FITS big-endian BITPIX code to NumPy dtype."""
    mapping = {
        8: np.dtype(">u1"),
        16: np.dtype(">i2"),
        32: np.dtype(">i4"),
        64: np.dtype(">i8"),
        -32: np.dtype(">f4"),
        -64: np.dtype(">f8"),
    }
    if bitpix not in mapping:
        raise ValueError(f"Unsupported FITS BITPIX={bitpix}")
    return mapping[bitpix]


def index_remote_fits(
    url: str,
    target_extensions: tuple[str, ...] = ("SCI", "ERR", "WHT"),
    fetcher: RangeFetcher | None = None,
) -> RemoteFITSIndex:
    """Index HDU headers and binary byte offsets of a remote FITS file via tiny Range reads."""
    fetch_fn = fetcher if fetcher is not None else _http_fetch_range
    wanted = {ext.upper() for ext in target_extensions}
    found: dict[str, RemoteHDUEntry] = {}
    offset = 0

    while len(found) < len(wanted):
        header_bytes = b""
        while True:
            chunk = fetch_fn(url, offset, offset + HEADER_CHUNK_BYTES - 1)
            if not chunk:
                break
            end_card_pos: int | None = None
            for card_start in range(0, len(chunk), 80):
                if chunk[card_start : card_start + 8] == b"END     ":
                    end_card_pos = card_start
                    break
            if end_card_pos is not None:
                used_bytes = ((end_card_pos // FITS_BLOCK_BYTES) + 1) * FITS_BLOCK_BYTES
                header_bytes += chunk[:used_bytes]
                offset += used_bytes
                break
            header_bytes += chunk
            offset += len(chunk)

        if not header_bytes:
            break

        header = fits.Header.fromstring(header_bytes.decode("ascii", errors="ignore"))
        extname = str(header.get("EXTNAME", "PRIMARY")).strip().upper()
        bitpix = int(header.get("BITPIX", 8))
        naxis = int(header.get("NAXIS", 0))

        data_bytes = 0
        if naxis > 0:
            elem_count = 1
            for axis_idx in range(1, naxis + 1):
                elem_count *= int(header[f"NAXIS{axis_idx}"])
            data_bytes = elem_count * (abs(bitpix) // 8)

        if extname in wanted and extname not in found:
            found[extname] = RemoteHDUEntry(
                extname=extname,
                header=header,
                data_offset=offset,
                bitpix=bitpix,
            )

        padded_data = ((data_bytes + FITS_BLOCK_BYTES - 1) // FITS_BLOCK_BYTES) * FITS_BLOCK_BYTES
        offset += padded_data

    if "SCI" not in found:
        raise ValueError(f"Remote FITS at {url} did not contain a SCI image extension")
    return RemoteFITSIndex(url=url, hdus=found)


def stream_remote_band_submosaic(
    band: str,
    index: RemoteFITSIndex,
    ra_deg: float,
    dec_deg: float,
    half_size_arcsec: float = 2.5,
    fetcher: RangeFetcher | None = None,
) -> BandMosaic:
    """Stream a WCS-calibrated sub-mosaic centered on ``(ra_deg, dec_deg)`` with zero disk I/O."""
    if half_size_arcsec <= 0.0:
        raise ValueError(f"half_size_arcsec must be > 0, got {half_size_arcsec}")

    fetch_fn = fetcher if fetcher is not None else _http_fetch_range
    sci_entry = index.hdus["SCI"]
    sci_hdr = sci_entry.header
    wcs = WCS(sci_hdr).celestial
    nx = int(sci_hdr["NAXIS1"])
    ny = int(sci_hdr["NAXIS2"])

    pixar_sr = resolve_pixar_sr(sci_hdr, wcs)
    pixel_scale_arcsec = math.degrees(math.sqrt(pixar_sr)) * 3600.0
    half_px = max(4, int(round(half_size_arcsec / pixel_scale_arcsec)))

    px, py = wcs.world_to_pixel(SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs"))
    px_f, py_f = float(px), float(py)
    if not (math.isfinite(px_f) and math.isfinite(py_f)):
        raise ValueError(
            f"Target ({ra_deg:.5f}, {dec_deg:.5f}) falls outside remote FITS footprint"
        )
    cx = int(round(px_f))
    cy = int(round(py_f))

    x0 = max(0, cx - half_px)
    x1 = min(nx, cx + half_px + 1)
    y0 = max(0, cy - half_px)
    y1 = min(ny, cy + half_px + 1)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(
            f"Target ({ra_deg:.5f}, {dec_deg:.5f}) falls outside remote FITS footprint"
        )

    def _read_subarray(ext: str) -> np.ndarray | None:
        entry = index.hdus.get(ext)
        if entry is None:
            return None
        dtype = _bitpix_to_numpy_dtype(entry.bitpix)
        bytes_per_px = dtype.itemsize
        row_bytes = nx * bytes_per_px
        start = entry.data_offset + y0 * row_bytes
        end = entry.data_offset + y1 * row_bytes - 1
        raw = fetch_fn(index.url, start, end)
        slab = np.frombuffer(raw, dtype=dtype).reshape(y1 - y0, nx)
        cropped = np.asarray(slab[:, x0:x1], dtype=np.float32)
        return np.nan_to_num(cropped, nan=0.0, posinf=0.0, neginf=0.0)

    sci_sub = _read_subarray("SCI")
    assert sci_sub is not None
    err_sub = _read_subarray("ERR")
    wht_sub = _read_subarray("WHT")

    sub_hdr = sci_hdr.copy()
    sub_hdr["CRPIX1"] = float(sci_hdr["CRPIX1"]) - float(x0)
    sub_hdr["CRPIX2"] = float(sci_hdr["CRPIX2"]) - float(y0)
    sub_hdr["NAXIS1"] = int(x1 - x0)
    sub_hdr["NAXIS2"] = int(y1 - y0)

    return BandMosaic(
        band=band,
        sci=sci_sub,
        err=err_sub,
        wht=wht_sub,
        header=sub_hdr,
    )
