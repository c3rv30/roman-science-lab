"""Offline unit tests for the roman_lab.verification forensic discovery engine."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import asdf
import numpy as np
import pytest
from astropy.io import fits
from roman_datamodels import dqflags

import roman_lab
from roman_lab.verification import (
    DeepSurveyMatch,
    DeepSurveyQueryResult,
    HistoricalCutoutResult,
    L2ExposureCheck,
    L2ProvenanceAudit,
    L3ForensicMetrics,
    L3ForensicPlanes,
    VerificationConfig,
    VerificationVerdict,
    audit_l2_exposures_for_candidate,
    audit_l3_variance_psf,
    decode_context_members,
    decode_roman_dq_flags,
    export_verification_dossier,
    fetch_l2_wcs_metadata,
    fetch_legacy_survey_cutout,
    load_l3_forensic_planes,
    measure_historical_optical_cutout,
    measure_l2_exposure_cutout,
    parse_vizier_asu_tsv,
    query_deep_surveys,
    select_diverse_l2_members,
    synthesize_verification_verdict,
)


class _FakeDataModel(SimpleNamespace):
    """Context-manager stub mimicking ``roman_datamodels.open``."""

    def __enter__(self) -> _FakeDataModel:
        return self

    def __exit__(self, *args: object) -> None:
        return None


class _FakeLinearWCS:
    """Deterministic WCS stub mapping ``(ra, dec)`` to a fixed detector pixel coordinate."""

    def __init__(
        self,
        pixel_xy: tuple[float, float],
        x_hi: float = 4087.5,
        y_hi: float = 4087.5,
    ) -> None:
        self._xy = pixel_xy
        self.bounding_box = SimpleNamespace(
            intervals={
                "x": SimpleNamespace(lower=-0.5, upper=x_hi),
                "y": SimpleNamespace(lower=-0.5, upper=y_hi),
            }
        )

    def world_to_pixel_values(self, ra: float, dec: float) -> tuple[float, float]:
        del ra, dec
        return self._xy


def _make_gaussian_image(
    shape: tuple[int, int],
    cx: float,
    cy: float,
    amplitude: float,
    sigma: float,
    bg: float = 1.2,
    noise_sigma: float = 0.02,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.indices(shape, dtype=np.float64)
    img = rng.normal(bg, noise_sigma, size=shape)
    img += amplitude * np.exp(-0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / (sigma**2))
    return img.astype(np.float32)


def _make_fits_bytes(cube: np.ndarray, bands: tuple[str, ...] = ("g", "r", "i", "z")) -> bytes:
    hdu = fits.PrimaryHDU(data=cube.astype(np.float32))
    for i, b in enumerate(bands):
        hdu.header[f"BAND{i}"] = b
    hdu.header["BANDS"] = "".join(bands)
    buf = io.BytesIO()
    hdu.writeto(buf)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. Context bitmask decoding & L3 variance / PSF forensics
# ---------------------------------------------------------------------------


def test_context_multi_plane_bitmask_decoding() -> None:
    members = tuple(f"r01061_{i:04d}_wfi01_f213_cal.asdf" for i in range(46))
    ctx = np.zeros((2, 16, 16), dtype=np.uint32)
    # Plane 0 bits 0 and 31 -> members 0 and 31; Plane 1 bits 0, 13, and out-of-range 15.
    ctx[0, 8, 7] = np.uint32((1 << 0) | (1 << 31))
    ctx[1, 8, 7] = np.uint32((1 << 0) | (1 << 13) | (1 << 15))

    decoded = decode_context_members(ctx, members, x_px=7.0, y_px=8.0)
    assert decoded == [members[0], members[31], members[32], members[45]]

    # Zero context at border pixel returns empty list.
    assert decode_context_members(ctx, members, x_px=0.0, y_px=0.0) == []
    # Out-of-bounds coordinates safely return empty list.
    assert decode_context_members(ctx, members, x_px=-2.0, y_px=8.0) == []


def test_context_2d_and_invalid_ndim() -> None:
    members = ("exp_0.asdf", "exp_1.asdf", "exp_2.asdf")
    ctx_2d = np.zeros((10, 10), dtype=np.uint32)
    ctx_2d[4, 5] = np.uint32(0b101)
    assert decode_context_members(ctx_2d, members, 5.0, 4.0) == ["exp_0.asdf", "exp_2.asdf"]

    with pytest.raises(ValueError, match="context must have shape"):
        decode_context_members(np.zeros((1, 1, 4, 4), dtype=np.uint32), members, 1.0, 1.0)


def test_l3_audit_detects_single_exposure_cosmic_ray_var_poisson_spike() -> None:
    # Reproduce Colab L4 #1 physics: 1.18 MJy/sr sky, +0.78 MJy/sr 2x2 CR block, 120x var_poisson.
    rng = np.random.default_rng(7)
    data = rng.normal(1.18, 0.02, size=(64, 64)).astype(np.float32)
    data[32:34, 32:34] += 0.78
    var_poisson = rng.normal(0.0009, 0.00005, size=(64, 64)).astype(np.float32)
    var_poisson[32:34, 32:34] = 0.1088

    members = tuple(f"r01061_{i:04d}_wfi01_f213_cal.asdf" for i in range(14))
    ctx = np.zeros((1, 64, 64), dtype=np.uint32)
    ctx[0, 32, 32] = np.uint32((1 << 14) - 1)

    planes = L3ForensicPlanes(
        band="F213",
        data=data,
        var_poisson=var_poisson,
        context=ctx,
        members=members,
    )
    metrics = audit_l3_variance_psf(planes, x_px=32.0, y_px=32.0)

    assert metrics.is_variance_spike is True
    assert metrics.is_sub_psf_spike is True
    assert metrics.var_poisson_ratio is not None and metrics.var_poisson_ratio > 100.0
    assert metrics.variance_to_flux_excess is not None and metrics.variance_to_flux_excess > 50.0
    assert metrics.peak_concentration > 0.85
    assert metrics.n_contributing_exposures == 14


def test_l3_audit_passes_genuine_galaxy_and_bright_star() -> None:
    # Resolved galaxy: var_poisson scales linearly with signal.
    data = _make_gaussian_image((64, 64), cx=32.0, cy=32.0, amplitude=3.5, sigma=2.4, bg=1.2)
    var_poisson = (0.0009 * (data / 1.2)).astype(np.float32)
    planes = L3ForensicPlanes(band="F158", data=data, var_poisson=var_poisson)
    gal = audit_l3_variance_psf(planes, x_px=32.0, y_px=32.0)
    assert gal.is_variance_spike is False
    assert gal.is_sub_psf_spike is False

    # Bright genuine star (35x sky flux, 38x var_poisson -> ratio/contrast ~ 1.1 -> NOT a CR).
    star_data = _make_gaussian_image((64, 64), cx=32.0, cy=32.0, amplitude=42.0, sigma=1.6, bg=1.2)
    star_vp = (0.0009 * (star_data / 1.2) * 1.08).astype(np.float32)
    star = audit_l3_variance_psf(
        L3ForensicPlanes(band="F213", data=star_data, var_poisson=star_vp),
        x_px=32.0,
        y_px=32.0,
    )
    assert star.is_variance_spike is False
    assert star.is_sub_psf_spike is False


def test_l3_audit_boundary_nan_and_missing_auxiliary_planes() -> None:
    data = _make_gaussian_image((32, 32), cx=1.0, cy=1.0, amplitude=1.0, sigma=1.5, bg=1.0)
    data[0, 0] = np.nan
    data[2, 2] = np.inf
    planes = L3ForensicPlanes(band="F062", data=data, var_poisson=None, context=None)

    metrics = audit_l3_variance_psf(planes, x_px=1.0, y_px=1.0)
    assert metrics.var_poisson_ratio is None
    assert metrics.n_contributing_exposures is None
    assert metrics.is_variance_spike is False
    assert np.isfinite(metrics.peak_data)

    with pytest.raises(ValueError, match="outside image shape"):
        audit_l3_variance_psf(planes, x_px=50.0, y_px=1.0)


# ---------------------------------------------------------------------------
# 2. L2 exposure selection, DQ flags, and L2 cutout measurement
# ---------------------------------------------------------------------------


def test_select_diverse_l2_members_prioritizes_detectors_and_dithers() -> None:
    members = [
        "r01061_0001_wfi01_f213_cal.asdf",
        "r01061_0002_wfi01_f213_cal.asdf",
        "r01061_0003_wfi01_f213_cal.asdf",
        "r01061_0004_wfi01_f213_cal.asdf",
        "r01061_0005_wfi02_f213_cal.asdf",
        "r01061_0006_wfi03_f213_cal.asdf",
    ]
    selected = select_diverse_l2_members(members, max_exposures=4)
    assert len(selected) == 4
    # All 3 unique detectors must be represented.
    assert any("wfi01" in m for m in selected)
    assert any("wfi02" in m for m in selected)
    assert any("wfi03" in m for m in selected)

    with pytest.raises(ValueError, match="max_exposures must be >= 1"):
        select_diverse_l2_members(members, max_exposures=0)


def test_l2_cutout_clean_detection_vs_cosmic_ray_dq_and_oob() -> None:
    data = _make_gaussian_image((64, 64), cx=30.0, cy=30.0, amplitude=2.0, sigma=1.4, bg=1.0)
    err = np.full((64, 64), 0.05, dtype=np.float32)
    dq_clean = np.zeros((64, 64), dtype=np.uint32)

    clean = measure_l2_exposure_cutout(
        data, err, dq_clean, x_px=30.0, y_px=30.0, member_name="exp1.asdf", detector="WFI01"
    )
    assert clean.in_bounds is True
    assert clean.is_clean_detection is True
    assert clean.has_cosmic_ray_dq is False
    assert clean.snr is not None and clean.snr > 20.0
    assert clean.dq_flag_names == ()

    dq_cr = np.zeros((64, 64), dtype=np.uint32)
    dq_cr[30, 30] = np.uint32(int(dqflags.pixel.JUMP_DET | dqflags.pixel.OUTLIER))
    flagged = measure_l2_exposure_cutout(data, err, dq_cr, x_px=30.0, y_px=30.0)
    assert flagged.is_clean_detection is False
    assert flagged.has_cosmic_ray_dq is True
    assert set(flagged.dq_flag_names) >= {"JUMP_DET", "OUTLIER"}
    assert decode_roman_dq_flags(0) == ()

    oob = measure_l2_exposure_cutout(data, err, dq_clean, x_px=0.0, y_px=30.0)
    assert oob.in_bounds is False
    assert oob.is_clean_detection is False


# ---------------------------------------------------------------------------
# 3. VizieR ASU-TSV parsing & resilient deep-survey cross-matching
# ---------------------------------------------------------------------------

SAMPLE_DES_TSV = """# VizieR Astronomical Server
_r\tDES\tRA_ICRS\tDE_ICRS\tgmag\trmag\timag\tzmag\tS/Gg
arcsec\t\tdeg\tdeg\tmag\tmag\tmag\tmag\t
-----\t---\t---\t---\t---\t---\t---\t---\t---
0.982\tDES J033056.29-522815.0\t52.734562\t-52.470840\t21.210\t20.508\t20.083\t19.770\t0.025
"""

SAMPLE_CATWISE_TSV = """# VizieR CatWISE
_r\tName\tRA_ICRS\tDE_ICRS\tW1mproPM\tW2mproPM\tpmRA\tpmDE
arcsec\t\tdeg\tdeg\tmag\tmag\tarcsec/yr\tarcsec/yr
-----\t---\t---\t---\t---\t---\t---\t---
0.771\tJ033038.57-523036.3\t52.660768\t-52.510092\t18.844\t17.929\t-0.248\t0.157
"""


def test_vizier_parse_des_and_catwise_proper_motion_units() -> None:
    des = parse_vizier_asu_tsv(SAMPLE_DES_TSV, "DES_DR2", 52.73474, -52.47109)
    assert len(des) == 1
    assert des[0].object_id == "DES J033056.29-522815.0"
    assert des[0].magnitudes["g"] == pytest.approx(21.21, abs=1e-3)
    assert des[0].stellarity == pytest.approx(0.025, abs=1e-3)
    assert des[0].separation_arcsec < 1.2

    catwise = parse_vizier_asu_tsv(SAMPLE_CATWISE_TSV, "CatWISE2020", 52.66105, -52.51022)
    assert len(catwise) == 1
    assert catwise[0].magnitudes["W1"] == pytest.approx(18.844, abs=1e-3)
    assert catwise[0].magnitudes["W2"] == pytest.approx(17.929, abs=1e-3)
    # CatWISE proper motion in arcsec/yr converts to mas/yr.
    assert catwise[0].pm_ra_mas_yr == pytest.approx(-248.0, abs=0.5)
    assert catwise[0].pm_dec_mas_yr == pytest.approx(157.0, abs=0.5)


def test_query_deep_surveys_mirror_fallback_and_partial_outage() -> None:
    calls: list[str] = []

    def fake_fetcher(url: str, params: dict[str, str]) -> str:
        calls.append(url)
        source = params.get("-source", "")
        if "mirror-bad" in url:
            raise TimeoutError("Primary mirror timed out")
        if source == "II/371/des_dr2":
            return SAMPLE_DES_TSV
        if source == "II/365/catwise":
            raise ConnectionError("CatWISE catalog down")
        if "gea.esac.esa.int" in url:
            return json.dumps({"data": [[1234567890, 52.73475, -52.47108, 19.42, 1.5, -2.1]]})
        raise RuntimeError("VizieR Gaia unavailable")

    result = query_deep_surveys(
        ra_deg=52.73474,
        dec_deg=-52.47109,
        radius_arcsec=3.0,
        surveys=("DES_DR2", "Gaia_DR3", "CatWISE2020"),
        mirrors=("mirror-bad.example", "mirror-ok.example"),
        fetcher=fake_fetcher,
    )
    assert any(m.survey == "DES_DR2" for m in result.matches)
    assert any(m.survey == "Gaia_DR3" and m.object_id == "1234567890" for m in result.matches)
    assert "CatWISE2020" in result.unavailable_surveys
    assert "DES_DR2" not in result.unavailable_surveys
    # Matches must be sorted by ascending separation.
    seps = [m.separation_arcsec for m in result.matches]
    assert seps == sorted(seps)


def test_query_deep_surveys_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="radius_arcsec must be positive"):
        query_deep_surveys(52.7, -52.5, radius_arcsec=0.0)
    with pytest.raises(ValueError, match="Unknown survey"):
        query_deep_surveys(52.7, -52.5, surveys=("FAKE_SURVEY",))


# ---------------------------------------------------------------------------
# 4. Historical optical cutout measurement & fetcher
# ---------------------------------------------------------------------------


def test_historical_cutout_3d_cube_2d_layout_and_blank_footprint() -> None:
    g = _make_gaussian_image(
        (64, 64), 31.5, 31.5, amplitude=0.0, sigma=2.0, bg=0.0, noise_sigma=0.01
    )
    r = _make_gaussian_image(
        (64, 64), 31.5, 31.5, amplitude=0.3, sigma=2.0, bg=0.0, noise_sigma=0.01
    )
    i = _make_gaussian_image(
        (64, 64), 31.5, 31.5, amplitude=0.5, sigma=2.0, bg=0.0, noise_sigma=0.01
    )
    z = _make_gaussian_image(
        (64, 64), 31.5, 31.5, amplitude=0.7, sigma=2.0, bg=0.0, noise_sigma=0.01
    )
    z[0, 0] = np.nan
    z[1, 1] = np.inf
    cube = np.stack([g, r, i, z], axis=0)

    res = measure_historical_optical_cutout(cube, 52.73474, -52.47109, bands=("g", "r", "i", "z"))
    assert res.has_coverage is True
    assert res.is_detected is True
    assert res.peak_snr is not None and res.peak_snr > 20.0
    assert set(res.band_snrs.keys()) == {"g", "r", "i", "z"}

    # 2D layout also works cleanly.
    res_2d = measure_historical_optical_cutout(z, 52.73474, -52.47109, bands=("z",))
    assert res_2d.has_coverage is True
    assert res_2d.is_detected is True

    # All-zero blank footprint -> no coverage.
    blank = measure_historical_optical_cutout(np.zeros((4, 32, 32)), 52.7, -52.5)
    assert blank.has_coverage is False
    assert blank.is_detected is False
    assert blank.peak_snr is None


def test_fetch_legacy_survey_cutout_caching_and_error_degradation(tmp_path: Path) -> None:
    cube = np.stack(
        [
            _make_gaussian_image((32, 32), 15.5, 15.5, 0.4, 2.0, bg=0.0, noise_sigma=0.01)
            for _ in range(4)
        ],
        axis=0,
    )
    fits_payload = _make_fits_bytes(cube)
    fetch_count = {"n": 0}

    def fake_fetch(url: str) -> bytes:
        fetch_count["n"] += 1
        if "cutout.jpg" in url:
            return b"\xff\xd8\xff\xe0FAKEJPEG"
        return fits_payload

    first = fetch_legacy_survey_cutout(
        52.73474, -52.47109, size_px=32, cache_dir=tmp_path, fetcher=fake_fetch
    )
    assert first.has_coverage is True
    assert first.is_detected is True
    assert first.fits_path is not None and Path(first.fits_path).is_file()
    assert first.jpeg_path is not None and Path(first.jpeg_path).is_file()
    assert fetch_count["n"] == 2

    # Second call reuses cached files without extra network fetches.
    second = fetch_legacy_survey_cutout(
        52.73474, -52.47109, size_px=32, cache_dir=tmp_path, fetcher=fake_fetch
    )
    assert second.peak_snr == first.peak_snr
    assert fetch_count["n"] == 2

    # Upstream outage degrades gracefully without raising.
    def broken_fetch(url: str) -> bytes:
        del url
        raise ConnectionError("DR10 viewer offline")

    offline = fetch_legacy_survey_cutout(52.73474, -52.47109, size_px=32, fetcher=broken_fetch)
    assert offline.has_coverage is False
    assert offline.is_detected is False
    assert "unavailable" in offline.note.lower()

    with pytest.raises(ValueError, match="size_px must be >= 8"):
        fetch_legacy_survey_cutout(52.7, -52.5, size_px=4, fetcher=fake_fetch)


# ---------------------------------------------------------------------------
# 5. Mocked L3 ASDF loader, L2 WCS/cal audit, verdict tree, and dossier export
# ---------------------------------------------------------------------------


def test_load_l3_forensic_planes_and_l2_audit_mocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    l3_file = tmp_path / "r01061_f213_coadd.asdf"
    l3_file.write_bytes(b"placeholder")
    fake_l3 = _FakeDataModel(
        data=np.ones((32, 32), dtype=np.float32),
        var_poisson=np.full((32, 32), 0.001, dtype=np.float32),
        weight=np.ones((32, 32), dtype=np.float32),
        context=np.ones((1, 32, 32), dtype=np.uint32),
        meta=SimpleNamespace(
            instrument=SimpleNamespace(optical_element="F213"),
            wcs=None,
            resample=SimpleNamespace(members=["r01061_0001_wfi01_f213_cal.asdf"]),
        ),
    )
    monkeypatch.setattr("roman_lab.verification.rdm.open", lambda _p: fake_l3)
    planes = load_l3_forensic_planes(l3_file)
    assert planes.band == "F213"
    assert planes.members == ("r01061_0001_wfi01_f213_cal.asdf",)

    # Mock fetch_l2_wcs_metadata + _cal.asdf opening across 3 exposures (2 in-bounds clean, 1 OOB).
    members = [
        "r01061_0001_wfi01_f213_cal.asdf",
        "r01061_0002_wfi02_f213_cal.asdf",
        "r01061_0003_wfi03_f213_cal.asdf",
    ]
    wcs_map = {
        members[0]: _FakeLinearWCS((25.0, 25.0), x_hi=63.0, y_hi=63.0),
        members[1]: _FakeLinearWCS((35.0, 35.0), x_hi=63.0, y_hi=63.0),
        members[2]: _FakeLinearWCS((5000.0, 5000.0), x_hi=63.0, y_hi=63.0),  # OOB -> skipped!
    }

    def fake_wcs_meta(
        program_id: str,
        member_name: str,
        cache_dir: Path | None = None,
        fetcher: Any = None,
    ) -> Any:
        del program_id, cache_dir, fetcher
        return roman_lab.L2WCSMetadata(
            member_name=member_name,
            detector="WFI01" if "wfi01" in member_name else "WFI02",
            start_time="2026-10-26T21:00:00",
            wcs_l2=wcs_map[member_name],
            x_bounds=(-0.5, 63.0),
            y_bounds=(-0.5, 63.0),
        )

    def fake_download(url: str, dest: Path) -> Path:
        del url
        dest.write_bytes(b"cal")
        return dest

    def fake_rdm_open(path: Path) -> _FakeDataModel:
        cx = 25.0 if "0001" in path.name else 35.0
        img = _make_gaussian_image((64, 64), cx=cx, cy=cx, amplitude=2.5, sigma=1.4, bg=1.0)
        return _FakeDataModel(
            data=img,
            err=np.full((64, 64), 0.05, dtype=np.float32),
            dq=np.zeros((64, 64), dtype=np.uint32),
        )

    monkeypatch.setattr("roman_lab.verification.fetch_l2_wcs_metadata", fake_wcs_meta)
    monkeypatch.setattr("roman_lab.verification.rdm.open", fake_rdm_open)

    audit = audit_l2_exposures_for_candidate(
        program_id="1061",
        band="F213",
        ra_deg=52.73474,
        dec_deg=-52.47109,
        contributing_members=members,
        cache_dir=tmp_path / "l2",
        max_exposures=3,
        cal_downloader=fake_download,
    )
    assert audit.n_checked_exposures == 2
    assert audit.n_clean_detections == 2
    assert audit.is_multi_exposure_confirmed is True
    assert set(audit.unique_detectors) == {"WFI01", "WFI02"}


def test_fetch_l2_wcs_metadata_parses_asdf_bytes(tmp_path: Path) -> None:
    tree = {
        "roman": {
            "wcs_l2": {"placeholder": True},
            "meta": {
                "instrument": {"detector": "WFI07"},
                "exposure": {"start_time": "2026-10-26T21:01:45.493"},
            },
        }
    }
    buf = io.BytesIO()
    asdf.AsdfFile(tree).write_to(buf)
    payload = buf.getvalue()

    meta = fetch_l2_wcs_metadata(
        program_id="1061",
        member_name="r01061_0001_wfi07_f213_cal.asdf",
        cache_dir=tmp_path,
        fetcher=lambda _url: payload,
    )
    assert meta.detector == "WFI07"
    assert meta.start_time == "2026-10-26T21:01:45.493"
    assert (tmp_path / "r01061_0001_wfi07_f213_wcs.asdf").is_file()


def test_verdict_synthesis_all_branches_and_dossier_export(tmp_path: Path) -> None:
    l3_clean = L3ForensicMetrics(
        band="F213",
        x_px=100.0,
        y_px=100.0,
        peak_data=3.0,
        bg_data_median=1.2,
        flux_contrast_ratio=2.5,
        peak_var_poisson=0.002,
        bg_var_poisson_median=0.001,
        var_poisson_ratio=2.0,
        variance_to_flux_excess=0.8,
        peak_concentration=0.5,
        n_contributing_exposures=14,
        contributing_members=(),
        is_variance_spike=False,
        is_sub_psf_spike=False,
        note="Clean",
    )
    l3_cr = L3ForensicMetrics(
        band="F213",
        x_px=754.0,
        y_px=2859.0,
        peak_data=1.96,
        bg_data_median=1.18,
        flux_contrast_ratio=1.66,
        peak_var_poisson=0.1088,
        bg_var_poisson_median=0.0009,
        var_poisson_ratio=120.9,
        variance_to_flux_excess=72.8,
        peak_concentration=0.95,
        n_contributing_exposures=14,
        contributing_members=(),
        is_variance_spike=True,
        is_sub_psf_spike=True,
        note="120.9x var_poisson spike",
    )

    def _l2_check(clean: bool, cr_dq: bool = False) -> L2ExposureCheck:
        return L2ExposureCheck(
            member_name="m.asdf",
            detector="WFI01",
            start_time="2026-10-26",
            x_px=10.0,
            y_px=10.0,
            in_bounds=True,
            aperture_flux=1.0 if clean else 0.0,
            flux_err=0.1,
            snr=10.0 if clean else 0.1,
            center_dq=4 if cr_dq else 0,
            core_dq_mask=4 if cr_dq else 0,
            dq_flag_names=("JUMP_DET",) if cr_dq else (),
            is_clean_detection=clean,
            has_cosmic_ray_dq=cr_dq,
        )

    l2_ok = L2ProvenanceAudit(
        band="F213",
        n_total_contributing=14,
        n_checked_exposures=4,
        n_clean_detections=4,
        n_flagged_exposures=0,
        unique_detectors=("WFI01", "WFI02"),
        is_multi_exposure_confirmed=True,
        checks=(_l2_check(True), _l2_check(True)),
        note="Confirmed",
    )
    l2_single = L2ProvenanceAudit(
        band="F213",
        n_total_contributing=14,
        n_checked_exposures=4,
        n_clean_detections=1,
        n_flagged_exposures=0,
        unique_detectors=("WFI01",),
        is_multi_exposure_confirmed=False,
        checks=(_l2_check(True), _l2_check(False)),
        note="Single exposure",
    )

    hist_absent = HistoricalCutoutResult(
        layer="ls-dr10",
        ra_deg=52.7,
        dec_deg=-52.5,
        has_coverage=True,
        bands=("g", "r", "i", "z"),
        band_snrs={"g": 0.2, "r": 0.5, "i": 0.1, "z": -0.3},
        peak_snr=0.5,
        is_detected=False,
    )
    empty_surveys = DeepSurveyQueryResult(
        ra_deg=52.7,
        dec_deg=-52.5,
        radius_arcsec=2.5,
        matches=(),
        queried_surveys=("DES_DR2", "Gaia_DR3"),
    )
    matched_surveys = DeepSurveyQueryResult(
        ra_deg=52.7,
        dec_deg=-52.5,
        radius_arcsec=2.5,
        matches=(
            DeepSurveyMatch(
                survey="DES_DR2",
                object_id="DES J0330",
                ra_deg=52.7,
                dec_deg=-52.5,
                separation_arcsec=0.4,
                magnitudes={"r": 20.5},
            ),
        ),
        queried_surveys=("DES_DR2",),
    )

    d_cr = synthesize_verification_verdict("cr1", 52.7, -52.5, l3_metrics=l3_cr)
    assert d_cr.verdict == VerificationVerdict.ARTIFACT_COSMIC_RAY

    d_single = synthesize_verification_verdict(
        "single1", 52.7, -52.5, l3_metrics=l3_clean, l2_audit=l2_single
    )
    assert d_single.verdict == VerificationVerdict.ARTIFACT_SINGLE_EXPOSURE

    # Single-exposure 0/1 clean HOT pixel MUST be rejected as ARTIFACT_COSMIC_RAY even with 2 bands!
    l2_single_hot = L2ProvenanceAudit(
        band="F062",
        n_total_contributing=1,
        n_checked_exposures=1,
        n_clean_detections=0,
        n_flagged_exposures=1,
        unique_detectors=("WFI18",),
        is_multi_exposure_confirmed=False,
        checks=(_l2_check(False, cr_dq=True),),
        note="Only 0/1 clean DQ=0 L2 detections (flagged=1)",
    )
    d_single_hot = synthesize_verification_verdict(
        "hot_wfi18",
        150.1404,
        1.7754,
        l3_metrics=l3_clean,
        l2_audit=l2_single_hot,
        deep_surveys=empty_surveys,
        historical_optical=hist_absent,
        roman_f062_ab_mag=21.97,
        n_roman_bands_detected=2,
    )
    assert d_single_hot.verdict == VerificationVerdict.ARTIFACT_COSMIC_RAY

    d_astro = synthesize_verification_verdict(
        "arc2",
        52.73474,
        -52.47109,
        l3_metrics=l3_clean,
        l2_audit=l2_ok,
        deep_surveys=matched_surveys,
        n_roman_bands_detected=5,
    )
    assert d_astro.verdict == VerificationVerdict.VERIFIED_ASTRO

    # Optically-dark F062-dropout galaxy MUST be VERIFIED_ASTRO, NOT transient!
    d_dropout = synthesize_verification_verdict(
        "dropout1",
        52.66105,
        -52.51022,
        l3_metrics=l3_clean,
        l2_audit=l2_ok,
        deep_surveys=empty_surveys,
        historical_optical=hist_absent,
        roman_f062_ab_mag=None,
        n_roman_bands_detected=4,
    )
    assert d_dropout.verdict == VerificationVerdict.VERIFIED_ASTRO

    # Bright optical F062 source absent in deep historical optical imaging -> transient/mover!
    d_transient = synthesize_verification_verdict(
        "sn_cand",
        52.7,
        -52.5,
        l3_metrics=l3_clean,
        l2_audit=l2_ok,
        deep_surveys=empty_surveys,
        historical_optical=hist_absent,
        roman_f062_ab_mag=21.2,
        n_roman_bands_detected=5,
        config=VerificationConfig(),
    )
    assert d_transient.verdict == VerificationVerdict.TRANSIENT_OR_MOVER_CANDIDATE

    d_inc = synthesize_verification_verdict(
        "inc1", 52.7, -52.5, l3_metrics=l3_clean, n_roman_bands_detected=1
    )
    assert d_inc.verdict == VerificationVerdict.INCONCLUSIVE

    json_out = tmp_path / "dossier.json"
    md_out = tmp_path / "dossier.md"
    export_verification_dossier(
        [d_cr, d_single, d_astro, d_transient, d_inc],
        json_path=json_out,
        markdown_path=md_out,
    )
    parsed = json.loads(json_out.read_text(encoding="utf-8"))
    assert len(parsed) == 5
    md_text = md_out.read_text(encoding="utf-8")
    assert "ARTIFACT_COSMIC_RAY" in md_text
    assert "TRANSIENT_OR_MOVER_CANDIDATE" in md_text
    assert "VERIFIED_ASTRO" in md_text


def test_public_api_exports_verification_symbols() -> None:
    expected = {
        "VerificationVerdict",
        "VerificationConfig",
        "L3ForensicPlanes",
        "L3ForensicMetrics",
        "L2WCSMetadata",
        "L2ExposureCheck",
        "L2ProvenanceAudit",
        "DeepSurveyMatch",
        "DeepSurveyQueryResult",
        "HistoricalCutoutResult",
        "CandidateVerificationDossier",
        "decode_context_members",
        "decode_roman_dq_flags",
        "audit_l3_variance_psf",
        "select_diverse_l2_members",
        "measure_l2_exposure_cutout",
        "parse_vizier_asu_tsv",
        "measure_historical_optical_cutout",
        "synthesize_verification_verdict",
        "load_l3_forensic_planes",
        "fetch_l2_wcs_metadata",
        "audit_l2_exposures_for_candidate",
        "query_deep_surveys",
        "fetch_legacy_survey_cutout",
        "export_verification_dossier",
    }
    assert expected.issubset(set(roman_lab.__all__))
