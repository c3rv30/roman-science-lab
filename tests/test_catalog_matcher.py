"""Offline mocked unit tests for roman_lab.catalog_matcher."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import MaskedColumn, Table

from roman_lab import catalog_matcher
from roman_lab.catalog_matcher import (
    CatalogMatch,
    crossmatch_candidates,
    export_candidates_report,
    pixels_to_sky_coords,
    query_ned_cone,
    query_simbad_cone,
)


def _make_tan_header(ra_deg: float = 110.8, dec_deg: float = -73.45) -> fits.Header:
    """Create a valid minimal TAN-projected celestial FITS header."""
    header = fits.Header()
    header["NAXIS"] = 2
    header["NAXIS1"] = 100
    header["NAXIS2"] = 100
    header["CTYPE1"] = "RA---TAN"
    header["CTYPE2"] = "DEC--TAN"
    header["CRPIX1"] = 50.0
    header["CRPIX2"] = 50.0
    header["CRVAL1"] = ra_deg
    header["CRVAL2"] = dec_deg
    header["CDELT1"] = -1.0 / 3600.0
    header["CDELT2"] = 1.0 / 3600.0
    header["CUNIT1"] = "deg"
    header["CUNIT2"] = "deg"
    return header


def test_pixels_to_sky_coords_converts_reference_pixel() -> None:
    """Reference pixel (CRPIX1-1, CRPIX2-1) maps cleanly back to (CRVAL1, CRVAL2)."""
    header = _make_tan_header(ra_deg=339.015, dec_deg=33.976)
    sky = pixels_to_sky_coords([(49.0, 49.0)], header)
    assert len(sky) == 1
    assert sky[0][0] == pytest.approx(339.015, abs=1e-4)
    assert sky[0][1] == pytest.approx(33.976, abs=1e-4)
    assert pixels_to_sky_coords([], header) == []


def test_query_simbad_cone_parses_and_falls_back_across_mirrors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Primary mirror failure falls back seamlessly to secondary mirror and sorts matches."""
    attempted: list[str] = []

    def fake_fetch(url: str, timeout: float) -> dict[str, Any]:
        attempted.append(url)
        if "mirror1.test" in url:
            raise OSError("404 simulated mirror outage")
        return {
            "data": [
                ["Far Object", "G", 339.0155, 33.9760, 0.05],
                ["NGC 7319", "Sy2", 339.01501, 33.97588, 0.02257],
            ]
        }

    monkeypatch.setattr(catalog_matcher, "_fetch_json_url", fake_fetch)
    matches = query_simbad_cone(
        ra_deg=339.0150,
        dec_deg=33.9759,
        radius_arcsec=5.0,
        mirrors=("mirror1.test", "mirror2.test"),
    )
    assert len(attempted) == 2
    assert len(matches) == 2
    assert matches[0].catalog == "SIMBAD"
    assert matches[0].object_id == "NGC 7319"
    assert matches[0].object_type == "Sy2"
    assert matches[0].redshift == pytest.approx(0.02257)
    assert matches[0].separation_arcsec < matches[1].separation_arcsec


def test_query_simbad_cone_validates_args_and_raises_when_all_mirrors_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid radius/mirrors raise ValueError; total outage raises RuntimeError."""
    with pytest.raises(ValueError, match="radius_arcsec"):
        query_simbad_cone(10.0, 10.0, radius_arcsec=0.0)
    with pytest.raises(ValueError, match="mirrors"):
        query_simbad_cone(10.0, 10.0, mirrors=())

    def always_fail(url: str, timeout: float) -> dict[str, Any]:
        raise OSError("offline")

    monkeypatch.setattr(catalog_matcher, "_fetch_json_url", always_fail)
    with pytest.raises(RuntimeError, match="All SIMBAD TAP mirrors failed"):
        query_simbad_cone(10.0, 10.0, mirrors=("bad.test",))


def test_query_ned_cone_handles_modern_schema_and_empty_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Modern astroquery 0.4.12 NED columns parse cleanly and empty queries return []."""
    mock_table = Table(
        {
            "Object Name": ["NGC 7319", "WISEA J223603"],
            "RA": [339.01501, 339.01540],
            "Dec": [33.97589, 33.97620],
            "Phys Type": MaskedColumn(["G", ""], mask=[False, True]),
            "Redshift (z)": MaskedColumn([0.022507, 0.0], mask=[False, True]),
        }
    )
    monkeypatch.setattr(catalog_matcher.Ned, "query_region", lambda coord, radius: mock_table)

    matches = query_ned_cone(339.0150, 33.9759, radius_arcsec=5.0)
    assert len(matches) == 2
    assert matches[0].catalog == "NED"
    assert matches[0].object_id == "NGC 7319"
    assert matches[0].redshift == pytest.approx(0.022507)
    assert matches[1].redshift is None
    assert matches[1].object_type == "ExtGal"

    def raise_empty(coord: Any, radius: Any) -> Table:
        raise RuntimeError("No object found")

    monkeypatch.setattr(catalog_matcher.Ned, "query_region", raise_empty)
    assert query_ned_cone(0.0, 0.0, radius_arcsec=3.0) == []


def test_crossmatch_candidates_and_export_report(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Known objects and uncataloged candidates classify cleanly and export JSON + Markdown."""

    def fake_simbad(
        ra_deg: float, dec_deg: float, radius_arcsec: float = 3.0
    ) -> list[CatalogMatch]:
        if ra_deg > 200.0:
            return [
                CatalogMatch(
                    catalog="SIMBAD",
                    object_id="NGC 7319",
                    object_type="Sy2",
                    separation_arcsec=0.42,
                    redshift=0.02257,
                )
            ]
        return []

    def fake_ned(ra_deg: float, dec_deg: float, radius_arcsec: float = 3.0) -> list[CatalogMatch]:
        return []

    monkeypatch.setattr(catalog_matcher, "query_simbad_cone", fake_simbad)
    monkeypatch.setattr(catalog_matcher, "query_ned_cone", fake_ned)

    candidates = crossmatch_candidates(
        coords_px=[(766.4, 528.7), (120.0, 240.0)],
        sky_coords_deg=[(339.015, 33.9759), (110.812, -73.451)],
        anomaly_scores=np.array([4.12, 3.45], dtype=np.float32),
        radius_arcsec=3.0,
    )
    assert len(candidates) == 2
    assert candidates[0].status == "KNOWN"
    assert candidates[0].best_match is not None
    assert candidates[0].best_match.object_id == "NGC 7319"
    assert candidates[1].status == "UNCATALOGED CANDIDATE"
    assert candidates[1].best_match is None
    assert "sky.esa.int/esasky" in candidates[1].esasky_url
    assert "aladin.cds.unistra.fr" in candidates[1].aladin_url

    json_path = tmp_path / "report.json"
    md_path = tmp_path / "report.md"
    export_candidates_report(candidates, json_path=json_path, markdown_path=md_path)

    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(parsed) == 2
    assert parsed[0]["status"] == "KNOWN"
    assert parsed[1]["status"] == "UNCATALOGED CANDIDATE"

    md_text = md_path.read_text(encoding="utf-8")
    assert "NGC 7319" in md_text
    assert "UNCATALOGED CANDIDATE" in md_text
    assert "ESASky" in md_text
