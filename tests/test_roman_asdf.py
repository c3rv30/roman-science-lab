"""Offline unit tests for Nancy Grace Roman WFI ASDF, GWCS, S3, and L4 Parquet ingestion."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import astropy.units as u
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from astropy.coordinates import ICRS, SkyCoord
from astropy.modeling import models
from astropy.wcs import WCS
from gwcs import coordinate_frames as cf
from gwcs.wcs import WCS as GWCS

from roman_lab.roman_asdf import (
    RomanCatalogSource,
    crossmatch_roman_l4_catalog,
    download_roman_skycell,
    gwcs_to_fits_header,
    list_roman_s3_products,
    load_roman_asdf_band,
    load_roman_parquet_catalog,
)
from roman_lab.sed_photometry import ApertureConfig, measure_sky_aperture_band


def _make_synthetic_gwcs(
    ra_deg: float = 52.675,
    dec_deg: float = -52.507,
    pixel_scale_arcsec: float = 0.055,
    size: int = 128,
) -> GWCS:
    """Build a tangent-plane Roman-like ``gwcs.WCS`` centered on ``(ra_deg, dec_deg)``."""
    scale_deg = pixel_scale_arcsec / 3600.0
    center = (size - 1) / 2.0
    shift = models.Shift(-center) & models.Shift(-center)
    scale = models.Scale(-scale_deg) & models.Scale(scale_deg)
    tan = models.Pix2Sky_TAN()
    rot = models.RotateNative2Celestial(ra_deg, dec_deg, 180.0)
    forward = shift | scale | tan | rot

    detector_frame = cf.Frame2D(name="detector", axes_names=("x", "y"), unit=(u.pix, u.pix))
    sky_frame = cf.CelestialFrame(reference_frame=ICRS(), name="icrs", unit=(u.deg, u.deg))
    return GWCS([(detector_frame, forward), (sky_frame, None)])


def _build_s3_xml(entries: list[tuple[str, int]], next_token: str | None = None) -> bytes:
    """Construct a valid AWS S3 ListObjectsV2 XML payload for offline unit tests."""
    items = "".join(
        f"<Contents><Key>{key}</Key><Size>{size}</Size></Contents>" for key, size in entries
    )
    token_xml = f"<NextContinuationToken>{next_token}</NextContinuationToken>" if next_token else ""
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        f"{items}{token_xml}"
        "</ListBucketResult>"
    )
    return xml.encode("utf-8")


def test_gwcs_to_fits_header_preserves_astrometry_and_pixar_sr() -> None:
    """FITS-SIP conversion of a Roman TAN GWCS must preserve coordinates and PIXAR_SR."""
    gwcs_obj = _make_synthetic_gwcs(ra_deg=52.675, dec_deg=-52.507, pixel_scale_arcsec=0.055)
    scale_deg = 0.055 / 3600.0
    header = gwcs_to_fits_header(
        gwcs_obj,
        shape=(128, 128),
        metadata={
            "band": "f158",
            "skycell": "054m53x61y62",
            "program_id": 1061,
            "exptime": 2567.7,
            "pixel_scale_deg": scale_deg,
        },
    )

    assert header["TELESCOP"] == "ROMAN"
    assert header["INSTRUME"] == "WFI"
    assert header["FILTER"] == "F158"
    assert header["SKYCELL"] == "054m53x61y62"
    assert header["PROGRAM"] == "1061"
    assert header["EXPTIME"] == pytest.approx(2567.7)
    assert header["PIXAR_SR"] == pytest.approx(math.radians(scale_deg) ** 2, rel=1e-6)

    awcs = WCS(header)
    sc_gwcs = gwcs_obj.pixel_to_world(64.0, 64.0)
    sc_fits = awcs.pixel_to_world(64.0, 64.0)
    assert sc_gwcs.separation(sc_fits).to(u.arcsec).value < 1e-4

    with pytest.raises(ValueError, match="positive"):
        gwcs_to_fits_header(gwcs_obj, shape=(0, 128))


class _FakeDataModel(SimpleNamespace):
    """Minimal context-manager wrapper mimicking ``roman_datamodels`` open handles."""

    def __enter__(self) -> _FakeDataModel:
        return self

    def __exit__(self, *_args: object) -> None:
        return None


def test_load_roman_asdf_band_l3_and_l2_recover_calibrated_flux(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Loading mocked Roman L3 MosaicModel and L2 ImageModel recovers exact AB flux."""
    ra_deg, dec_deg = 52.675, -52.507
    scale_arcsec = 0.055
    size = 128
    gwcs_obj = _make_synthetic_gwcs(ra_deg, dec_deg, pixel_scale_arcsec=scale_arcsec, size=size)

    # Inject a 10.0 uJy point source in MJy/sr at image center, plus NaN edge pixels.
    pixar_sr = math.radians(scale_arcsec / 3600.0) ** 2
    target_flux_ujy = 10.0
    total_mjysr = target_flux_ujy / (1e12 * pixar_sr)
    yy, xx = np.mgrid[0:size, 0:size]
    center = (size - 1) / 2.0
    psf = np.exp(-0.5 * (((xx - center) ** 2 + (yy - center) ** 2) / (1.8**2)))
    psf /= psf.sum()
    sci = (0.15 + total_mjysr * psf).astype(np.float32)
    sci[0, 0] = np.nan
    err = np.full((size, size), 0.005, dtype=np.float32)
    weight = np.ones((size, size), dtype=np.float32)
    weight[0, 0] = 0.0

    fake_l3 = _FakeDataModel(
        data=sci,
        err=err,
        weight=weight,
        meta=SimpleNamespace(
            telescope="ROMAN",
            instrument=SimpleNamespace(name="WFI", optical_element="F158"),
            wcs=gwcs_obj,
            wcsinfo=SimpleNamespace(skycell_name="054m53x61y62", pixel_scale=scale_arcsec / 3600.0),
            coadd_info=SimpleNamespace(exposure_time=2567.7),
            observation=SimpleNamespace(program=1061),
        ),
    )
    l3_file = tmp_path / "r01061_054m53x61y62_f158_coadd.asdf"
    l3_file.write_bytes(b"placeholder")
    monkeypatch.setattr("roman_lab.roman_asdf.rdm.open", lambda _p: fake_l3)

    mosaic = load_roman_asdf_band(l3_file)
    assert mosaic.band == "F158"
    assert mosaic.wavelength_um == pytest.approx(1.577)
    assert mosaic.sci.dtype == np.float32
    assert np.all(np.isfinite(mosaic.sci))

    meas = measure_sky_aperture_band(
        mosaic,
        [(ra_deg, dec_deg)],
        ApertureConfig(radius_arcsec=0.35, annulus_r_in_arcsec=0.65, annulus_r_out_arcsec=1.05),
    )[0]
    assert meas.is_detection
    assert meas.flux_ujy == pytest.approx(target_flux_ujy, rel=0.03)

    # Also verify L2 ImageModel path using dq bitmask instead of weight array.
    dq = np.zeros((size, size), dtype=np.uint32)
    dq[:4, :] = 1
    fake_l2 = _FakeDataModel(
        data=sci,
        err=err,
        dq=dq,
        meta=SimpleNamespace(
            telescope="ROMAN",
            instrument=SimpleNamespace(name="WFI", optical_element="F213"),
            wcs=gwcs_obj,
            exposure=SimpleNamespace(effective_exposure_time=140.0),
            photometry=SimpleNamespace(pixel_area=pixar_sr),
            observation=SimpleNamespace(program=1061),
        ),
    )
    monkeypatch.setattr("roman_lab.roman_asdf.rdm.open", lambda _p: fake_l2)
    l2_mosaic = load_roman_asdf_band(l3_file)
    assert l2_mosaic.band == "F213"
    assert l2_mosaic.wht is not None
    assert float(l2_mosaic.wht[0, 0]) == 0.0
    assert float(l2_mosaic.wht[64, 64]) == 1.0

    with pytest.raises(FileNotFoundError):
        load_roman_asdf_band(tmp_path / "missing.asdf")


def test_list_and_download_roman_skycell_handles_pagination_and_caching(tmp_path: Path) -> None:
    """S3 product listing handles multi-page XML and downloads bands in wavelength order."""
    page1 = _build_s3_xml(
        [
            ("roman/public/1061/L3/r01061_p_v01_054m53x61y62_f213_coadd.asdf", 507_600_000),
            ("roman/public/1061/L3/r01061_p_v01_054m53x61y62_f213_preview.png", 900_000),
            ("roman/public/1061/L3/r01061_p_v01_054m53x99y99_f158_coadd.asdf", 500_000_000),
        ],
        next_token="tok2",
    )
    page2 = _build_s3_xml(
        [
            ("roman/public/1061/L3/r01061_p_v01_054m53x61y62_f062_coadd.asdf", 516_000_000),
            ("roman/public/1061/L3/r01061_p_v01_054m53x61y62_f158_coadd.asdf", 507_500_000),
        ],
    )

    def fake_fetch(url: str) -> bytes:
        return page2 if "continuation-token=tok2" in url else page1

    prods = list_roman_s3_products("1061", level="L3", skycell="054m53x61y62", fetcher=fake_fetch)
    assert len(prods) == 4
    assert all(p.skycell == "054m53x61y62" for p in prods)

    # Pre-seed F062 on disk so it should be reused without triggering downloader.
    cached_f062 = tmp_path / "r01061_p_v01_054m53x61y62_f062_coadd.asdf"
    cached_f062.write_bytes(b"cached")
    fetched_urls: list[str] = []

    def fake_download(url: str, dest: Path) -> Path:
        fetched_urls.append(url)
        dest.write_bytes(b"downloaded")
        return dest

    paths = download_roman_skycell(
        "1061",
        "054m53x61y62",
        tmp_path,
        fetcher=fake_fetch,
        downloader=fake_download,
    )
    assert list(paths.keys()) == ["F062", "F158", "F213"]
    assert len(fetched_urls) == 2
    assert all("f062" not in u_str for u_str in fetched_urls)

    with pytest.raises(ValueError, match="level"):
        list_roman_s3_products("1061", level="L9", fetcher=fake_fetch)


def test_load_roman_parquet_catalog_and_crossmatch_kdtree(tmp_path: Path) -> None:
    """L4 Parquet loader converts nJy -> uJy and KD-tree cross-match resolves nearby sources."""
    cat_path = tmp_path / "r01061_054m53x61y62_f158_cat.parquet"
    table = pa.table(
        {
            "label": [1, 2, 3],
            "ra": [52.6750, 52.6800, float("nan")],
            "dec": [-52.5070, -52.5100, -52.5150],
            "x_centroid": [2500.0, 2700.0, 100.0],
            "y_centroid": [2500.0, 2300.0, 100.0],
            "aper04_flux": [5422000.0, 10000.0, 5000.0],  # nJy -> 5422.0 uJy, 10.0 uJy
            "kron_abmag": [14.55, float("nan"), 21.0],
            "fwhm": [3.2, 4.1, 2.5],
            "is_extended": [False, True, False],
        }
    )
    pq.write_table(table, cat_path)

    sources = load_roman_parquet_catalog(cat_path)
    assert len(sources) == 2
    assert isinstance(sources[0], RomanCatalogSource)
    assert sources[0].flux_ujy == pytest.approx(5422.0)
    assert sources[0].ab_mag == pytest.approx(14.55)
    assert sources[1].flux_ujy == pytest.approx(10.0)
    # Missing kron_abmag falls back to Oke & Gunn AB magnitude from flux_ujy (10 uJy = 21.40 AB).
    assert sources[1].ab_mag == pytest.approx(21.40)
    assert sources[1].is_extended is True

    # Query one offset by 0.2" (match) and one far away (no match).
    near_sky = SkyCoord(52.6750 * u.deg, -52.5070 * u.deg).directional_offset_by(
        0.0 * u.deg, 0.2 * u.arcsec
    )
    matches = crossmatch_roman_l4_catalog(
        [(float(near_sky.ra.deg), float(near_sky.dec.deg)), (52.7100, -52.4900)],
        sources,
        max_sep_arcsec=0.5,
    )
    assert matches[0][0] is not None and matches[0][0].label == 1
    assert matches[0][1] is not None and matches[0][1] == pytest.approx(0.2, abs=0.02)
    assert matches[1] == (None, None)

    with pytest.raises(ValueError, match="positive"):
        crossmatch_roman_l4_catalog([(52.675, -52.507)], sources, max_sep_arcsec=0.0)
