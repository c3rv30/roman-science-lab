"""Offline unit tests for zero-disk HTTP Range FITS sub-mosaic streaming."""

from __future__ import annotations

import io
import math

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from roman_lab.remote_fits import index_remote_fits, stream_remote_band_submosaic
from roman_lab.sed_photometry import ApertureConfig, measure_sky_aperture_band


def _build_in_memory_fits_bytes(
    ra_deg: float = 110.859375,
    dec_deg: float = -73.449147,
    size: int = 121,
    pixel_scale_arcsec: float = 0.031,
    injected_flux_ujy: float = 2.5,
) -> bytes:
    """Serialize a multi-extension JWST-like FITS file (PRIMARY + SCI + ERR + WHT) to bytes."""
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [size / 2.0 + 0.5, size / 2.0 + 0.5]
    wcs.wcs.crval = [ra_deg, dec_deg]
    deg_per_px = pixel_scale_arcsec / 3600.0
    wcs.wcs.cdelt = [-deg_per_px, deg_per_px]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    hdr = wcs.to_header()
    pixar_sr = math.radians(deg_per_px) ** 2
    hdr["PIXAR_SR"] = pixar_sr

    yy, xx = np.mgrid[0:size, 0:size]
    center = size / 2.0 - 0.5
    psf = np.exp(-0.5 * (((xx - center) ** 2 + (yy - center) ** 2) / (1.8**2)))
    psf /= np.sum(psf)
    total_mjysr = injected_flux_ujy / (1e12 * pixar_sr)

    sci = (0.04 + total_mjysr * psf).astype(np.float32)
    err = np.full((size, size), 0.002, dtype=np.float32)
    wht = np.ones((size, size), dtype=np.float32)

    hdul = fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.ImageHDU(data=sci, header=hdr, name="SCI"),
            fits.ImageHDU(data=err, header=hdr, name="ERR"),
            fits.ImageHDU(data=wht, header=hdr, name="WHT"),
        ]
    )
    buf = io.BytesIO()
    hdul.writeto(buf)
    return buf.getvalue()


def test_index_and_stream_remote_submosaic_recovers_exact_wcs_flux() -> None:
    """Byte-range streaming must shift CRPIX accurately and recover exact uJy photometry."""
    ra_deg, dec_deg = 110.859375, -73.449147
    fits_blob = _build_in_memory_fits_bytes(
        ra_deg=ra_deg,
        dec_deg=dec_deg,
        size=141,
        pixel_scale_arcsec=0.031,
        injected_flux_ujy=3.2,
    )

    bytes_transferred = 0

    def fake_range_fetcher(_url: str, start: int, end: int) -> bytes:
        nonlocal bytes_transferred
        chunk = fits_blob[start : end + 1]
        bytes_transferred += len(chunk)
        return chunk

    idx = index_remote_fits("https://example.org/f090w.fits", fetcher=fake_range_fetcher)
    assert set(idx.hdus.keys()) == {"SCI", "ERR", "WHT"}

    sub = stream_remote_band_submosaic(
        "F090W",
        idx,
        ra_deg=ra_deg,
        dec_deg=dec_deg,
        half_size_arcsec=1.2,
        fetcher=fake_range_fetcher,
    )
    assert sub.sci.shape[0] < 141
    assert bytes_transferred < len(fits_blob)

    meas = measure_sky_aperture_band(
        sub,
        [(ra_deg, dec_deg)],
        ApertureConfig(radius_arcsec=0.35, annulus_r_in_arcsec=0.60, annulus_r_out_arcsec=0.95),
    )[0]
    assert meas.is_detection is True
    assert meas.flux_ujy == pytest.approx(3.2, rel=0.03)


def test_stream_remote_band_submosaic_rejects_out_of_footprint_coords() -> None:
    """Requesting coordinates far outside the remote mosaic footprint must raise ValueError."""
    fits_blob = _build_in_memory_fits_bytes()

    def fake_fetcher(_url: str, start: int, end: int) -> bytes:
        return fits_blob[start : end + 1]

    idx = index_remote_fits("https://example.org/f090w.fits", fetcher=fake_fetcher)
    with pytest.raises(ValueError, match="outside"):
        stream_remote_band_submosaic(
            "F090W",
            idx,
            ra_deg=10.0,
            dec_deg=20.0,
            fetcher=fake_fetcher,
        )
