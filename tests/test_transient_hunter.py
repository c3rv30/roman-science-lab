"""Offline unit tests for roman_lab.transient_hunter discovery hunting primitives."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from astropy.io import fits

import roman_lab
from roman_lab.roman_asdf import RomanProductInfo
from roman_lab.transient_hunter import (
    DiscoveryClass,
    HuntConfig,
    ReferenceCatalogSource,
    RichL4Source,
    classify_skycell_orphans,
    discover_paired_l4_skycells,
    escalate_candidates_to_forensics,
    export_hunt_dossier,
    fetch_bulk_skycell_reference,
    filter_compact_l4_sources,
    hunt_skycell_transients,
    load_rich_roman_l4_parquet,
    match_dual_band_l4_sources,
    measure_l2_astrometric_drift,
    parse_bulk_reference_tsv,
    parse_skybot_response,
    query_skybot_cone,
)


def _src(
    label: int,
    ra: float,
    dec: float,
    ab_mag: float = 20.5,
    x_px: float = 2500.0,
    y_px: float = 2500.0,
    snr: float = 40.0,
    fwhm: float = 2.6,
    ellip: float = 0.08,
    is_ext: bool = False,
    warn: int = 0,
    img_flag: int = 0,
) -> RichL4Source:
    flux_ujy = 10.0 ** ((23.9 - ab_mag) / 2.5)
    return RichL4Source(
        label=label,
        ra_deg=ra,
        dec_deg=dec,
        x_px=x_px,
        y_px=y_px,
        flux_ujy=flux_ujy,
        flux_err_ujy=flux_ujy / snr,
        snr=snr,
        ab_mag=ab_mag,
        fwhm_px=fwhm,
        ellipticity=ellip,
        is_extended=is_ext,
        warning_flags=warn,
        image_flags=img_flag,
    )


def _write_synthetic_parquet(path: Path, rows: list[dict[str, object]]) -> Path:
    cols = {k: [r[k] for r in rows] for k in rows[0]}
    pq.write_table(pa.table(cols), path)
    return path


def _make_fits_cube_bytes(amplitude: float) -> bytes:
    rng = np.random.default_rng(11)
    yy, xx = np.indices((64, 64), dtype=np.float64)
    planes = []
    for _ in range(4):
        img = rng.normal(0.0, 0.01, size=(64, 64))
        img += amplitude * np.exp(-0.5 * ((xx - 31.5) ** 2 + (yy - 31.5) ** 2) / 4.0)
        planes.append(img.astype(np.float32))
    hdu = fits.PrimaryHDU(data=np.stack(planes, axis=0))
    for i, b in enumerate(("g", "r", "i", "z")):
        hdu.header[f"BAND{i}"] = b
    buf = io.BytesIO()
    hdu.writeto(buf)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. L4 Parquet loading, quality cuts, and dual-band F062 <-> F158 self-veto
# ---------------------------------------------------------------------------


def test_filter_compact_l4_sources_rejects_flags_borders_extended_and_faint() -> None:
    sources = [
        _src(1, 52.70, -52.50, ab_mag=20.2),  # clean bright compact -> KEEP
        _src(2, 52.71, -52.50, ab_mag=20.2, warn=4),  # warning flag -> DROP
        _src(3, 52.72, -52.50, ab_mag=20.2, img_flag=1),  # image flag -> DROP
        _src(4, 52.73, -52.50, ab_mag=20.2, is_ext=True),  # extended galaxy -> DROP
        _src(5, 52.74, -52.50, ab_mag=20.2, x_px=12.0),  # border -> DROP
        _src(6, 52.75, -52.50, ab_mag=25.0),  # too faint -> DROP
        _src(7, 52.76, -52.50, ab_mag=20.2, fwhm=9.5),  # too broad -> DROP
        _src(8, 52.77, -52.50, ab_mag=20.2, ellip=0.75),  # too elongated -> DROP
        _src(9, 52.78, -52.50, ab_mag=20.2, snr=4.0),  # low SNR -> DROP
        _src(10, 52.79, -52.50, ab_mag=21.9, fwhm=0.21),  # sub-PSF WFI HOT pixel -> DROP
        RichL4Source(
            label=11,
            ra_deg=52.80,
            dec_deg=-52.50,
            x_px=2500.0,
            y_px=2500.0,
            flux_ujy=None,  # masked gap NaN aperture -> DROP
            flux_err_ujy=None,
            snr=None,
            ab_mag=21.6,
            fwhm_px=0.65,
            ellipticity=0.1,
            is_extended=False,
            warning_flags=0,
            image_flags=0,
        ),
    ]
    kept = filter_compact_l4_sources(sources, config=HuntConfig())
    assert [s.label for s in kept] == [1]


def test_load_rich_roman_l4_parquet_full_and_minimal_schemas(tmp_path: Path) -> None:
    minimal_path = _write_synthetic_parquet(
        tmp_path / "min_cat.parquet",
        [
            {
                "ra": 52.70,
                "dec": -52.50,
                "x_centroid": 1200.0,
                "y_centroid": 1500.0,
                "aper04_flux": 36307.8,  # 36.3078 uJy -> 20.00 mag AB
            },
            {
                "ra": float("nan"),
                "dec": -52.50,
                "x_centroid": 100.0,
                "y_centroid": 100.0,
                "aper04_flux": 1000.0,
            },
        ],
    )
    loaded = load_rich_roman_l4_parquet(minimal_path)
    assert len(loaded) == 1
    assert loaded[0].ab_mag == pytest.approx(20.0, abs=0.01)
    assert loaded[0].warning_flags == 0
    assert loaded[0].is_extended is None

    bad_path = _write_synthetic_parquet(tmp_path / "bad.parquet", [{"ra": 52.7, "dec": -52.5}])
    with pytest.raises(ValueError, match="missing required columns"):
        load_rich_roman_l4_parquet(bad_path)


def test_dual_band_l4_self_vetoing_rejects_single_band_cosmic_ray() -> None:
    f062 = [
        _src(1, 52.70000, -52.50000, ab_mag=21.0),  # real star/transient in both bands
        _src(2, 52.72000, -52.51000, ab_mag=20.5),  # F062-only cosmic ray
    ]
    f158 = [
        _src(10, 52.70003, -52.50002, ab_mag=20.4),  # 0.1" offset from label 1
    ]

    strict_pairs = match_dual_band_l4_sources(f062, f158, config=HuntConfig(require_dual_band=True))
    assert len(strict_pairs) == 1
    assert strict_pairs[0].f062.label == 1
    assert strict_pairs[0].color_f062_f158 == pytest.approx(0.6, abs=0.01)

    loose_pairs = match_dual_band_l4_sources(f062, f158, config=HuntConfig(require_dual_band=False))
    assert len(loose_pairs) == 2
    assert loose_pairs[1].f158 is None


# ---------------------------------------------------------------------------
# 2. Orphan, Supernova Host, Blink-Dipole Proper-Motion & SkyBoT / L2 Drift
# ---------------------------------------------------------------------------


def test_orphan_classification_supernova_dipole_and_isolated() -> None:
    # Candidate 1: Known star matched at 0.3" -> excluded
    # Candidate 2: Supernova offset 4.0" from an extended DES galaxy -> SUPERNOVA_CANDIDATE
    # Candidate 3: Blink-dipole mover 5.0" from a vanished 2015 point star -> HIGH_PM_MOVER
    # Candidate 4: Isolated orphan -> ORPHAN_OPTICAL_TRANSIENT
    f062_cands = [
        _src(1, 52.7000, -52.5000, ab_mag=19.5),
        _src(2, 52.7500, -52.5000, ab_mag=21.2),
        _src(3, 52.8000, -52.5000, ab_mag=20.8),
        _src(4, 52.8500, -52.5000, ab_mag=21.8),
    ]
    f158_cands = [
        _src(10 + s.label, s.ra_deg, s.dec_deg, ab_mag=s.ab_mag - 0.3) for s in f062_cands
    ]
    pairs = match_dual_band_l4_sources(f062_cands, f158_cands)

    ref_sources = [
        # Exact match for label 1 (0.1")
        ReferenceCatalogSource("DES_DR2", "DES_STAR_1", 52.70003, -52.50000, 19.5, 0.98, False),
        # Extended galaxy 4.0" north of label 2 (still present in Roman? doesn't matter for host!)
        ReferenceCatalogSource(
            "DES_DR2", "DES_HOST_GAL", 52.7500, -52.5000 + 4.0 / 3600.0, 19.8, 0.03, True
        ),
        # Vanished 2015 point star 5.0" north of label 3 (absent in Roman f062_cands!)
        ReferenceCatalogSource(
            "DES_DR2", "DES_MOVER_2015", 52.8000, -52.5000 + 5.0 / 3600.0, 20.9, 0.97, False
        ),
    ]

    orphans = classify_skycell_orphans(
        program_id="1061",
        skycell="054m53x61y62",
        pairs=pairs,
        all_roman_sources=f062_cands,
        ref_sources=ref_sources,
        config=HuntConfig(),
    )
    by_id = {c.candidate_id: c for c in orphans}
    assert "P1061_054m53x61y62_L1" not in by_id  # known star excluded
    assert by_id["P1061_054m53x61y62_L2"].discovery_class == DiscoveryClass.SUPERNOVA_CANDIDATE
    assert by_id["P1061_054m53x61y62_L2"].host_match is not None
    assert by_id["P1061_054m53x61y62_L2"].host_match.object_id == "DES_HOST_GAL"

    mover = by_id["P1061_054m53x61y62_L3"]
    assert mover.discovery_class == DiscoveryClass.HIGH_PM_MOVER_CANDIDATE
    assert mover.dipole_partner is not None
    assert mover.dipole_partner.object_id == "DES_MOVER_2015"
    assert mover.implied_pm_arcsec_yr == pytest.approx(0.5, abs=0.02)

    assert by_id["P1061_054m53x61y62_L4"].discovery_class == DiscoveryClass.ORPHAN_OPTICAL_TRANSIENT


def test_parse_bulk_reference_des_ps1_and_gaia() -> None:
    ps1_tsv = (
        "# PS1\n"
        "objID\tRAJ2000\tDEJ2000\tgmag\trmag\timag\tiKmag\tzmag\n"
        "\tdeg\tdeg\tmag\tmag\tmag\tmag\tmag\n"
        "---\t---\t---\t---\t---\t---\t---\t---\n"
        "1001\t150.5300\t1.9100\t21.2\t20.8\t20.5\t20.49\t20.4\n"
        "1002\t150.5400\t1.9150\t20.5\t19.9\t19.7\t19.20\t19.0\n"
    )
    rows = parse_bulk_reference_tsv(ps1_tsv, "PS1_DR1")
    assert len(rows) == 2
    assert rows[0].is_extended is False  # i_psf - i_kron = 0.01 -> star
    assert rows[1].is_extended is True  # i_psf - i_kron = 0.50 -> galaxy


def test_skybot_parsing_204_and_l2_astrometric_drift() -> None:
    sb_text = (
        "# Flag: 1 | Ticket: 123\n"
        "Num | Name | RA(h) | DE(deg) | Class | Mv | Err(arcsec) | d(arcsec)\n"
        "433 | Eros | 10 02 07.2 | +01 54 36 | NEA | 16.4 | 0.1 | 2.84\n"
    )
    parsed = parse_skybot_response(sb_text)
    assert len(parsed) == 1
    assert parsed[0].name == "Eros"
    assert parsed[0].separation_arcsec == pytest.approx(2.84, abs=1e-2)

    assert query_skybot_cone(150.5, 1.9, fetcher=lambda _u, _p: (204, "")) == []
    hit = query_skybot_cone(150.5, 1.9, fetcher=lambda _u, _p: (200, sb_text))
    assert len(hit) == 1 and hit[0].name == "Eros"

    # Moving TNO/asteroid shifting 3.0 arcsec over 1.0 hour -> moving!
    moving = measure_l2_astrometric_drift(
        ["2026-10-26T21:00:00", "2026-10-26T21:30:00", "2026-10-26T22:00:00"],
        [(150.5000, 1.9000), (150.5000, 1.9000 + 1.5 / 3600.0), (150.5000, 1.9000 + 3.0 / 3600.0)],
        threshold_arcsec_hr=1.5,
    )
    assert moving.is_moving_in_l2 is True
    assert moving.rate_arcsec_per_hr == pytest.approx(3.0, abs=0.05)

    # Stationary supernova (0.02" jitter over 1 hour) -> NOT moving!
    fixed = measure_l2_astrometric_drift(
        ["2026-10-26T21:00:00", "2026-10-26T22:00:00"],
        [(150.5000, 1.9000), (150.500005, 1.900002)],
        threshold_arcsec_hr=1.5,
    )
    assert fixed.is_moving_in_l2 is False


# ---------------------------------------------------------------------------
# 3. Bulk Hemisphere Fetcher, Skycell Hunt, Phase 7 Escalation & Dossier Export
# ---------------------------------------------------------------------------


def test_fetch_bulk_skycell_reference_hemisphere_routing_and_fallback() -> None:
    seen_sources: list[str] = []

    def fake_fetch(url: str, params: dict[str, str]) -> str:
        if "bad-mirror" in url:
            raise TimeoutError("down")
        seen_sources.append(params["-source"])
        if params["-source"] == "II/349/ps1":
            return (
                "# PS1\nobjID\tRAJ2000\tDEJ2000\trmag\timag\tiKmag\n"
                "\tdeg\tdeg\tmag\tmag\tmag\n---\t---\t---\t---\t---\t---\n"
                "1\t150.53\t1.91\t20.1\t20.0\t20.0\n"
            )
        raise ConnectionError("Gaia down")

    refs, unavail, trunc = fetch_bulk_skycell_reference(
        150.53,
        1.91,
        radius_arcmin=3.4,
        mirrors=("bad-mirror.example", "ok-mirror.example"),
        fetcher=fake_fetch,
    )
    assert "II/349/ps1" in seen_sources
    assert len(refs) == 1
    assert "Gaia_DR3" in unavail
    assert trunc is False

    with pytest.raises(ValueError, match="radius_arcmin must be positive"):
        fetch_bulk_skycell_reference(52.7, -52.5, radius_arcmin=0.0)


def test_end_to_end_skycell_hunt_escalation_and_dossier_export(tmp_path: Path) -> None:
    # Build paired F062 & F158 synthetic Parquets with 1 known star + 1 real orphan transient.
    f062_pq = _write_synthetic_parquet(
        tmp_path / "f062.parquet",
        [
            {
                "label": 1,
                "ra": 52.7000,
                "dec": -52.5000,
                "x_centroid": 2000.0,
                "y_centroid": 2000.0,
                "aper04_flux": 36307.8,
                "aper04_flux_err": 500.0,
                "fwhm": 2.4,
                "ellipticity": 0.05,
                "is_extended": False,
                "warning_flags": 0,
                "image_flags": 0,
            },
            {
                "label": 2,
                "ra": 52.7500,
                "dec": -52.5100,
                "x_centroid": 2600.0,
                "y_centroid": 2600.0,
                "aper04_flux": 22000.0,
                "aper04_flux_err": 400.0,
                "fwhm": 2.5,
                "ellipticity": 0.06,
                "is_extended": False,
                "warning_flags": 0,
                "image_flags": 0,
            },
        ],
    )
    f158_pq = _write_synthetic_parquet(
        tmp_path / "f158.parquet",
        [
            {
                "label": 11,
                "ra": 52.7000,
                "dec": -52.5000,
                "x_centroid": 2000.0,
                "y_centroid": 2000.0,
                "aper04_flux": 40000.0,
                "aper04_flux_err": 500.0,
            },
            {
                "label": 12,
                "ra": 52.75001,
                "dec": -52.51001,
                "x_centroid": 2600.0,
                "y_centroid": 2600.0,
                "aper04_flux": 25000.0,
                "aper04_flux_err": 400.0,
            },
        ],
    )
    p_opt = RomanProductInfo(
        "roman/public/1061/L4/f062.parquet",
        "https://ex/f062",
        "1061",
        "L4",
        "054m53x61y62",
        "F062",
        "cat",
        1000,
    )
    p_ir = RomanProductInfo(
        "roman/public/1061/L4/f158.parquet",
        "https://ex/f158",
        "1061",
        "L4",
        "054m53x61y62",
        "F158",
        "cat",
        1000,
    )

    def fake_dl(url: str, dest: Path) -> Path:
        src = f062_pq if "f062" in url else f158_pq
        dest.write_bytes(src.read_bytes())
        return dest

    des_tsv = (
        "# DES\nDES\tRA_ICRS\tDE_ICRS\tgmag\trmag\timag\tzmag\tS/Gg\n"
        "\tdeg\tdeg\tmag\tmag\tmag\tmag\t\n---\t---\t---\t---\t---\t---\t---\t---\n"
        "DES_KNOWN\t52.7000\t-52.5000\t20.0\t20.0\t20.0\t20.0\t0.99\n"
    )
    summary = hunt_skycell_transients(
        "1061",
        "054m53x61y62",
        p_opt,
        p_ir,
        cache_dir=tmp_path / "cache",
        downloader=fake_dl,
        ref_fetcher=lambda _u, p: des_tsv if p["-source"] == "II/371/des_dr2" else "# empty\n",
    )
    assert summary.n_f062_total == 2
    assert summary.n_dual_band == 2
    assert summary.n_orphans == 1
    assert summary.candidates[0].candidate_id == "P1061_054m53x61y62_L2"
    assert summary.candidates[0].l4_product_key == p_opt.key

    # Escalate with blank ~2015 DR10 cube -> remains genuine TRANSIENT_OR_MOVER_CANDIDATE!
    blank_cube = _make_fits_cube_bytes(amplitude=0.0)
    esc = escalate_candidates_to_forensics(
        summary.candidates,
        cache_dir=tmp_path / "esc",
        cutout_fetcher=lambda url: b"\xff\xd8JPG" if "jpg" in url else blank_cube,
        survey_fetcher=lambda _u, _p: "# empty\n",
        skybot_fetcher=lambda _u, _p: (204, ""),
    )
    assert len(esc) == 1
    assert esc[0].discovery_class == DiscoveryClass.ORPHAN_OPTICAL_TRANSIENT
    assert esc[0].forensic_dossier is not None
    assert (
        esc[0].forensic_dossier.verdict
        == roman_lab.VerificationVerdict.TRANSIENT_OR_MOVER_CANDIDATE
    )

    # Export JSON + Markdown
    json_out = tmp_path / "hunt.json"
    md_out = tmp_path / "hunt.md"
    export_hunt_dossier([summary], esc, json_out, md_out)
    parsed = json.loads(json_out.read_text(encoding="utf-8"))
    assert parsed["totals"]["n_skycells"] == 1
    assert "ORPHAN_OPTICAL_TRANSIENT" in md_out.read_text(encoding="utf-8")


def test_discover_paired_l4_skycells_and_public_api_exports() -> None:
    xml_body = (
        b'<?xml version="1.0" encoding="UTF-8"?>'
        b'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        b"<Contents><Key>roman/public/1061/L4/r01061_p_v1_054m53x61y62_f062_cat.parquet</Key>"
        b"<Size>5000000</Size></Contents>"
        b"<Contents><Key>roman/public/1061/L4/r01061_p_v1_054m53x61y62_f158_cat.parquet</Key>"
        b"<Size>6000000</Size></Contents>"
        b"<Contents><Key>roman/public/1061/L4/r01061_p_v1_054m53x99y99_f062_cat.parquet</Key>"
        b"<Size>1000000</Size></Contents>"
        b"</ListBucketResult>"
    )
    paired = discover_paired_l4_skycells("1061", fetcher=lambda _u: xml_body)
    assert len(paired) == 1
    assert paired[0][0] == "054m53x61y62"

    expected = {
        "DiscoveryClass",
        "HuntConfig",
        "RichL4Source",
        "DualBandL4Pair",
        "ReferenceCatalogSource",
        "SkyBotMatch",
        "L2DriftResult",
        "TransientCandidate",
        "SkycellHuntSummary",
        "filter_compact_l4_sources",
        "match_dual_band_l4_sources",
        "classify_skycell_orphans",
        "parse_bulk_reference_tsv",
        "parse_skybot_response",
        "measure_l2_astrometric_drift",
        "load_rich_roman_l4_parquet",
        "discover_paired_l4_skycells",
        "fetch_bulk_skycell_reference",
        "query_skybot_cone",
        "hunt_skycell_transients",
        "escalate_candidates_to_forensics",
        "export_hunt_dossier",
    }
    assert expected.issubset(set(roman_lab.__all__))
