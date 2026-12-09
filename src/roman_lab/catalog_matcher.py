"""Astronomical WCS sky conversion and live SIMBAD / NASA NED catalog cross-matching."""

from __future__ import annotations

import contextlib
import json
import math
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from astroquery.ipac.ned import Ned

DEFAULT_SIMBAD_MIRRORS: tuple[str, ...] = (
    "simbad.cfa.harvard.edu",
    "simbad.cds.unistra.fr",
)
DEFAULT_CONE_RADIUS_ARCSEC = 3.0
DEFAULT_HTTP_TIMEOUT = 12.0


@dataclass(frozen=True)
class CatalogMatch:
    """Single cross-matched astronomical catalog record from SIMBAD or NASA/IPAC NED."""

    catalog: str
    object_id: str
    object_type: str
    separation_arcsec: float
    redshift: float | None = None


@dataclass(frozen=True)
class AnomalyCandidate:
    """Ranked unsupervised anomaly enriched with sky coordinates and catalog cross-match status."""

    rank: int
    ra_deg: float
    dec_deg: float
    x_px: float
    y_px: float
    anomaly_score: float
    status: str
    best_match: CatalogMatch | None
    matches: tuple[CatalogMatch, ...]
    esasky_url: str
    aladin_url: str


def build_esasky_url(ra_deg: float, dec_deg: float, fov_deg: float = 0.015) -> str:
    """Build a direct ESASky deep link centered on ``(ra_deg, dec_deg)``."""
    target = urllib.parse.quote(f"{ra_deg:.6f} {dec_deg:.6f}")
    return f"https://sky.esa.int/esasky/?target={target}&fov={fov_deg:.4f}&cooframe=J2000"


def build_aladin_url(ra_deg: float, dec_deg: float, fov_deg: float = 0.015) -> str:
    """Build a direct CDS Aladin Lite deep link centered on ``(ra_deg, dec_deg)``."""
    target = urllib.parse.quote(f"{ra_deg:.6f} {dec_deg:.6f}")
    return f"https://aladin.cds.unistra.fr/AladinLite/?target={target}&fov={fov_deg:.4f}"


def pixels_to_sky_coords(
    coords: list[tuple[float, float]],
    header: fits.Header,
) -> list[tuple[float, float]]:
    """Convert pixel ``(x, y)`` centroids into ICRS ``(ra_deg, dec_deg)`` via FITS WCS.

    Args:
        coords: List of ``(x, y)`` 0-indexed pixel coordinates.
        header: Calibrated FITS ``SCI`` header containing celestial WCS keywords.

    Returns:
        List of ``(ra_deg, dec_deg)`` tuples in ICRS degrees.
    """
    if not coords:
        return []
    wcs = WCS(header)
    xs = np.array([c[0] for c in coords], dtype=np.float64)
    ys = np.array([c[1] for c in coords], dtype=np.float64)
    sky = wcs.pixel_to_world(xs, ys)
    ra_vals = np.atleast_1d(sky.ra.deg)
    dec_vals = np.atleast_1d(sky.dec.deg)
    return [(float(ra), float(dec)) for ra, dec in zip(ra_vals, dec_vals, strict=True)]


def _fetch_json_url(url: str, timeout: float) -> dict[str, Any]:
    """Fetch and parse a JSON payload from an HTTP/HTTPS endpoint."""
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _safe_float(value: Any) -> float | None:
    """Convert a potentially masked or null catalog numeric value to ``float | None``."""
    if value is None or np.ma.is_masked(value):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def query_simbad_cone(
    ra_deg: float,
    dec_deg: float,
    radius_arcsec: float = DEFAULT_CONE_RADIUS_ARCSEC,
    timeout: float = DEFAULT_HTTP_TIMEOUT,
    mirrors: tuple[str, ...] = DEFAULT_SIMBAD_MIRRORS,
) -> list[CatalogMatch]:
    """Run a resilient SIMBAD IVOA ADQL/TAP cone search with automatic mirror fallback.

    Args:
        ra_deg: Right Ascension in ICRS degrees.
        dec_deg: Declination in ICRS degrees.
        radius_arcsec: Cone search radius in arcseconds (must be > 0).
        timeout: Per-mirror HTTP timeout in seconds.
        mirrors: Ordered tuple of SIMBAD mirror hostnames to try sequentially.

    Returns:
        List of :class:`CatalogMatch` records sorted by ascending ``separation_arcsec``.

    Raises:
        ValueError: If ``radius_arcsec <= 0`` or ``mirrors`` is empty.
        RuntimeError: If every configured SIMBAD mirror fails.
    """
    if radius_arcsec <= 0.0:
        raise ValueError(f"radius_arcsec must be positive, got {radius_arcsec}.")
    if not mirrors:
        raise ValueError("mirrors must contain at least one SIMBAD hostname.")

    radius_deg = radius_arcsec / 3600.0
    adql = (
        "SELECT TOP 10 main_id, otype, ra, dec, rvz_redshift "
        "FROM basic "
        f"WHERE CONTAINS(POINT('ICRS', ra, dec), "
        f"CIRCLE('ICRS', {ra_deg:.8f}, {dec_deg:.8f}, {radius_deg:.8f})) = 1"
    )
    params = urllib.parse.urlencode(
        {"request": "doQuery", "lang": "adql", "format": "json", "query": adql}
    )

    payload: dict[str, Any] | None = None
    last_error: Exception | None = None
    for host in mirrors:
        url = f"https://{host}/simbad/sim-tap/sync?{params}"
        try:
            payload = _fetch_json_url(url, timeout=timeout)
            break
        except Exception as exc:  # noqa: BLE001 - intentional multi-mirror fallback
            last_error = exc

    if payload is None:
        raise RuntimeError(f"All SIMBAD TAP mirrors failed: {last_error}") from last_error

    target = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    matches: list[CatalogMatch] = []
    for row in payload.get("data", []):
        if len(row) < 5:
            continue
        obj_id = str(row[0]).strip()
        obj_type = str(row[1] or "").strip() or "Unknown"
        row_ra = _safe_float(row[2])
        row_dec = _safe_float(row[3])
        redshift = _safe_float(row[4])
        if row_ra is None or row_dec is None:
            continue
        sep = float(target.separation(SkyCoord(row_ra * u.deg, row_dec * u.deg)).to(u.arcsec).value)
        matches.append(
            CatalogMatch(
                catalog="SIMBAD",
                object_id=obj_id,
                object_type=obj_type,
                separation_arcsec=round(sep, 3),
                redshift=redshift,
            )
        )

    matches.sort(key=lambda m: m.separation_arcsec)
    return matches


def query_ned_cone(
    ra_deg: float,
    dec_deg: float,
    radius_arcsec: float = DEFAULT_CONE_RADIUS_ARCSEC,
) -> list[CatalogMatch]:
    """Query the NASA/IPAC Extragalactic Database (NED) around ``(ra_deg, dec_deg)``.

    Supports both ``astroquery >= 0.4.12`` column names (``Phys Type``, ``Redshift (z)``)
    and legacy schemas (``Type``, ``Redshift``). Returns an empty list on no-match queries.

    Args:
        ra_deg: Right Ascension in ICRS degrees.
        dec_deg: Declination in ICRS degrees.
        radius_arcsec: Cone search radius in arcseconds (must be > 0).

    Returns:
        List of :class:`CatalogMatch` records sorted by ascending ``separation_arcsec``.

    Raises:
        ValueError: If ``radius_arcsec <= 0``.
    """
    if radius_arcsec <= 0.0:
        raise ValueError(f"radius_arcsec must be positive, got {radius_arcsec}.")

    target = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    try:
        table = Ned.query_region(target, radius=radius_arcsec * u.arcsec)
    except Exception:  # noqa: BLE001 - NED raises RemoteServiceError on zero matches
        return []

    if table is None or len(table) == 0:
        return []

    colnames = set(table.colnames)
    type_col = "Phys Type" if "Phys Type" in colnames else ("Type" if "Type" in colnames else None)
    z_col = (
        "Redshift (z)"
        if "Redshift (z)" in colnames
        else ("Redshift" if "Redshift" in colnames else None)
    )

    matches: list[CatalogMatch] = []
    for row in table:
        obj_id = str(row["Object Name"]).strip()
        raw_type = row[type_col] if type_col is not None else ""
        obj_type = "" if np.ma.is_masked(raw_type) else str(raw_type).strip()
        obj_type = obj_type or "ExtGal"
        redshift = _safe_float(row[z_col]) if z_col is not None else None
        row_ra = _safe_float(row["RA"])
        row_dec = _safe_float(row["Dec"])
        if row_ra is None or row_dec is None:
            continue
        sep = float(target.separation(SkyCoord(row_ra * u.deg, row_dec * u.deg)).to(u.arcsec).value)
        matches.append(
            CatalogMatch(
                catalog="NED",
                object_id=obj_id,
                object_type=obj_type,
                separation_arcsec=round(sep, 3),
                redshift=redshift,
            )
        )

    matches.sort(key=lambda m: m.separation_arcsec)
    return matches


def crossmatch_candidates(
    coords_px: list[tuple[float, float]],
    sky_coords_deg: list[tuple[float, float]],
    anomaly_scores: np.ndarray | list[float],
    radius_arcsec: float = DEFAULT_CONE_RADIUS_ARCSEC,
    query_simbad: bool = True,
    query_ned: bool = True,
) -> list[AnomalyCandidate]:
    """Cross-match ranked anomaly candidates against SIMBAD and NASA/IPAC NED.

    Args:
        coords_px: List of ``(x, y)`` pixel coordinates in descending anomaly rank order.
        sky_coords_deg: Matching list of ICRS ``(ra_deg, dec_deg)`` sky coordinates.
        anomaly_scores: Matching anomaly score sequence.
        radius_arcsec: Cone-search match radius in arcseconds.
        query_simbad: Whether to query SIMBAD TAP mirrors.
        query_ned: Whether to query NASA/IPAC NED.

    Returns:
        List of enriched :class:`AnomalyCandidate` objects tagged ``"KNOWN"`` or
        ``"UNCATALOGED CANDIDATE"``.

    Raises:
        ValueError: If input sequence lengths mismatch or ``radius_arcsec <= 0``.
    """
    scores_list = [float(s) for s in anomaly_scores]
    if not (len(coords_px) == len(sky_coords_deg) == len(scores_list)):
        raise ValueError(
            "coords_px, sky_coords_deg, and anomaly_scores must have identical lengths."
        )
    if radius_arcsec <= 0.0:
        raise ValueError(f"radius_arcsec must be positive, got {radius_arcsec}.")

    candidates: list[AnomalyCandidate] = []
    for rank, ((x_px, y_px), (ra_deg, dec_deg), score) in enumerate(
        zip(coords_px, sky_coords_deg, scores_list, strict=True),
        start=1,
    ):
        found: list[CatalogMatch] = []
        if query_simbad:
            with contextlib.suppress(RuntimeError):
                found.extend(query_simbad_cone(ra_deg, dec_deg, radius_arcsec=radius_arcsec))
        if query_ned:
            found.extend(query_ned_cone(ra_deg, dec_deg, radius_arcsec=radius_arcsec))

        found.sort(key=lambda m: m.separation_arcsec)
        best = found[0] if found else None
        status = "KNOWN" if best is not None else "UNCATALOGED CANDIDATE"

        candidates.append(
            AnomalyCandidate(
                rank=rank,
                ra_deg=round(ra_deg, 6),
                dec_deg=round(dec_deg, 6),
                x_px=round(x_px, 2),
                y_px=round(y_px, 2),
                anomaly_score=round(score, 4),
                status=status,
                best_match=best,
                matches=tuple(found),
                esasky_url=build_esasky_url(ra_deg, dec_deg),
                aladin_url=build_aladin_url(ra_deg, dec_deg),
            )
        )

    return candidates


def export_candidates_report(
    candidates: list[AnomalyCandidate],
    json_path: Path,
    markdown_path: Path | None = None,
    title: str = "Astronomical Anomaly Cross-Match Report",
) -> None:
    """Export cross-matched anomaly candidates to JSON and optional Markdown summary table.

    Args:
        candidates: List of :class:`AnomalyCandidate` records.
        json_path: Destination path for structured JSON output.
        markdown_path: Optional destination path for human-readable Markdown report.
        title: Report heading used in the Markdown file.
    """
    json_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(candidate) for candidate in candidates]
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if markdown_path is not None:
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        known_count = sum(1 for c in candidates if c.status == "KNOWN")
        uncataloged_count = len(candidates) - known_count

        header_row = (
            "| Rank | Status | RA (deg) | Dec (deg) | Score | "
            'Best Match | Type | z | Sep (") | Inspect |'
        )
        lines = [
            f"# {title}",
            "",
            f"- **Total Candidates:** {len(candidates)}",
            f"- **Known Cataloged Objects (SIMBAD / NED):** {known_count}",
            f"- **Uncataloged Candidates:** {uncataloged_count}",
            "",
            header_row,
            "| ---: | :--- | ---: | ---: | ---: | :--- | :--- | ---: | ---: | :--- |",
        ]
        for c in candidates:
            if c.best_match is not None:
                m = c.best_match
                best_str = f"[{m.catalog}] {m.object_id}"
                type_str = m.object_type
                z_str = f"{m.redshift:.4f}" if m.redshift is not None else "—"
                sep_str = f"{m.separation_arcsec:.2f}"
            else:
                best_str, type_str, z_str, sep_str = "None", "—", "—", "—"
            inspect = f"[ESASky]({c.esasky_url}) · [Aladin]({c.aladin_url})"
            lines.append(
                f"| #{c.rank} | **{c.status}** | {c.ra_deg:.5f} | {c.dec_deg:.5f} | "
                f"{c.anomaly_score:.2f} | {best_str} | {type_str} | {z_str} | {sep_str} | "
                f"{inspect} |"
            )

        markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
