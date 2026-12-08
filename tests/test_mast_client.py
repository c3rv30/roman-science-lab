"""Unit tests for roman_lab.mast_client using mocked MAST archive responses."""

from pathlib import Path
from unittest.mock import patch

import pytest
from astropy.table import Table

from roman_lab.mast_client import (
    download_science_fits,
    enable_s3_streaming,
    search_roman_observations,
)


def _make_sample_observations(count: int) -> Table:
    """Build a synthetic MAST observation Table with ``count`` rows."""
    return Table(
        {
            "obs_id": [f"roman_obs_{index:03d}" for index in range(count)],
            "target_name": [f"TARGET_{index}" for index in range(count)],
            "filters": ["F158"] * count,
        }
    )


def _make_sample_products(count: int) -> Table:
    """Build a synthetic MAST data-product Table with ``count`` science FITS entries."""
    return Table(
        {
            "productFilename": [f"roman_sci_{index:03d}.fits" for index in range(count)],
            "productType": ["SCIENCE"] * count,
        }
    )


def test_search_roman_observations_without_target_applies_default_criteria_and_row_limit() -> None:
    mock_table = _make_sample_observations(count=15)

    with patch(
        "roman_lab.mast_client.Observations.query_criteria", return_value=mock_table
    ) as mock_query:
        result = search_roman_observations(max_rows=5)

    mock_query.assert_called_once_with(
        obs_collection="ROMAN",
        dataproduct_type="image",
        calib_level=[2, 3],
    )
    assert len(result) == 5
    assert list(result["obs_id"]) == [f"roman_obs_{i:03d}" for i in range(5)]


def test_search_roman_observations_with_target_passes_objectname() -> None:
    mock_table = _make_sample_observations(count=3)

    with patch(
        "roman_lab.mast_client.Observations.query_criteria", return_value=mock_table
    ) as mock_query:
        result = search_roman_observations(target_name="  NGC 1234  ", max_rows=25)

    mock_query.assert_called_once_with(
        obs_collection="ROMAN",
        dataproduct_type="image",
        calib_level=[2, 3],
        objectname="NGC 1234",
    )
    assert len(result) == 3


@pytest.mark.parametrize("invalid_max_rows", [0, -1, -50])
def test_search_roman_observations_invalid_max_rows_raises_value_error(
    invalid_max_rows: int,
) -> None:
    with pytest.raises(ValueError, match="max_rows"):
        search_roman_observations(max_rows=invalid_max_rows)


def test_download_science_fits_filters_caps_and_returns_local_paths(tmp_path: Path) -> None:
    obs_table = _make_sample_observations(count=2)
    all_products = _make_sample_products(count=6)
    filtered_products = _make_sample_products(count=5)
    output_dir = tmp_path / "fits_downloads"
    manifest = Table(
        {
            "Local Path": [
                str(output_dir / "roman_sci_000.fits"),
                str(output_dir / "roman_sci_001.fits"),
                str(output_dir / "roman_sci_002.fits"),
            ],
            "Status": ["COMPLETE", "COMPLETE", "COMPLETE"],
        }
    )

    with (
        patch(
            "roman_lab.mast_client.Observations.get_product_list", return_value=all_products
        ) as mock_list,
        patch(
            "roman_lab.mast_client.Observations.filter_products", return_value=filtered_products
        ) as mock_filter,
        patch(
            "roman_lab.mast_client.Observations.download_products", return_value=manifest
        ) as mock_download,
    ):
        paths = download_science_fits(obs_table=obs_table, output_dir=output_dir, max_files=3)

    mock_list.assert_called_once_with(obs_table)
    mock_filter.assert_called_once_with(
        all_products,
        productType="SCIENCE",
        extension="fits",
        mrp_only=False,
    )
    selected_arg = mock_download.call_args.args[0]
    assert len(selected_arg) == 3
    assert mock_download.call_args.kwargs == {"download_dir": str(output_dir), "flat": True}
    assert output_dir.is_dir()
    assert paths == [
        output_dir / "roman_sci_000.fits",
        output_dir / "roman_sci_001.fits",
        output_dir / "roman_sci_002.fits",
    ]


def test_download_science_fits_skips_failed_manifest_entries(tmp_path: Path) -> None:
    obs_table = _make_sample_observations(count=1)
    products = _make_sample_products(count=2)
    manifest = Table(
        {
            "Local Path": [str(tmp_path / "ok.fits"), str(tmp_path / "failed.fits")],
            "Status": ["COMPLETE", "ERROR"],
        }
    )

    with (
        patch("roman_lab.mast_client.Observations.get_product_list", return_value=products),
        patch("roman_lab.mast_client.Observations.filter_products", return_value=products),
        patch("roman_lab.mast_client.Observations.download_products", return_value=manifest),
    ):
        paths = download_science_fits(obs_table=obs_table, output_dir=tmp_path, max_files=2)

    assert paths == [tmp_path / "ok.fits"]


def test_download_science_fits_empty_observations_returns_empty_without_network_calls(
    tmp_path: Path,
) -> None:
    empty_obs = _make_sample_observations(count=0)

    with (
        patch("roman_lab.mast_client.Observations.get_product_list") as mock_list,
        patch("roman_lab.mast_client.Observations.download_products") as mock_download,
    ):
        paths = download_science_fits(obs_table=empty_obs, output_dir=tmp_path)

    assert paths == []
    mock_list.assert_not_called()
    mock_download.assert_not_called()


def test_download_science_fits_no_matching_products_skips_download(tmp_path: Path) -> None:
    obs_table = _make_sample_observations(count=2)
    all_products = _make_sample_products(count=3)
    empty_filtered = _make_sample_products(count=0)

    with (
        patch("roman_lab.mast_client.Observations.get_product_list", return_value=all_products),
        patch("roman_lab.mast_client.Observations.filter_products", return_value=empty_filtered),
        patch("roman_lab.mast_client.Observations.download_products") as mock_download,
    ):
        paths = download_science_fits(obs_table=obs_table, output_dir=tmp_path)

    assert paths == []
    mock_download.assert_not_called()


@pytest.mark.parametrize("invalid_max_files", [0, -3])
def test_download_science_fits_invalid_max_files_raises_value_error(
    tmp_path: Path,
    invalid_max_files: int,
) -> None:
    obs_table = _make_sample_observations(count=1)

    with pytest.raises(ValueError, match="max_files"):
        download_science_fits(obs_table=obs_table, output_dir=tmp_path, max_files=invalid_max_files)


def test_enable_s3_streaming_enables_aws_cloud_dataset() -> None:
    with patch("roman_lab.mast_client.Observations.enable_cloud_dataset") as mock_cloud:
        enable_s3_streaming()

    mock_cloud.assert_called_once_with(provider="AWS", profile="default")
