"""Validation tests for Google Colab Pro (NVIDIA A100) notebooks structure, syntax, and APIs."""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path

import pytest

import roman_lab

NOTEBOOKS_DIR = Path(__file__).resolve().parents[1] / "notebooks"
RUNNER_NB_PATH = NOTEBOOKS_DIR / "colab_a100_runner.ipynb"
HIGHZ_NB_PATH = NOTEBOOKS_DIR / "colab_a100_highz_hunter.ipynb"
ROMAN_FIRST_LIGHT_NB_PATH = NOTEBOOKS_DIR / "colab_a100_roman_first_light.ipynb"

RUNNER_EXPECTED_SYMBOLS: tuple[str, ...] = (
    "get_device",
    "search_roman_observations",
    "download_science_fits",
    "load_fits_band",
    "normalize_band_gpu",
    "compose_false_color_rgb",
    "detect_astronomical_sources",
    "extract_cutouts",
    "train_cutout_autoencoder",
    "score_cutout_anomalies",
    "vet_cutout_batch",
    "measure_multiband_seds",
    "estimate_photoz_batch",
    "pixels_to_sky_coords",
    "crossmatch_candidates",
    "export_candidates_report",
    "export_triage_report",
)

ROMAN_FIRST_LIGHT_EXPECTED_SYMBOLS: tuple[str, ...] = (
    "get_device",
    "download_roman_skycell",
    "list_roman_s3_products",
    "load_roman_asdf_band",
    "load_roman_parquet_catalog",
    "compose_false_color_rgb",
    "detect_astronomical_sources",
    "extract_cutouts",
    "preprocess_multiband_cutouts",
    "train_multiband_autoencoder",
    "score_multiband_anomalies",
    "project_latent_pca_2d",
    "select_spatially_distinct_indices",
    "ApertureConfig",
    "VettingVerdict",
    "vet_multiband_cutout_batch",
    "measure_multiband_seds",
    "crossmatch_roman_l4_catalog",
    "PhotoZConfig",
    "SEDClass",
    "estimate_photoz_batch",
    "crossmatch_candidates",
    "export_candidates_report",
    "export_triage_report",
)

HIGHZ_EXPECTED_SYMBOLS: tuple[str, ...] = (
    "get_device",
    "BandMosaic",
    "index_remote_fits",
    "stream_remote_band_submosaic",
    "align_multiband_arrays",
    "compose_false_color_rgb",
    "detect_astronomical_sources",
    "extract_cutouts",
    "preprocess_multiband_cutouts",
    "train_multiband_autoencoder",
    "score_multiband_anomalies",
    "project_latent_pca_2d",
    "ApertureConfig",
    "VettingVerdict",
    "vet_multiband_cutout_batch",
    "measure_multiband_seds",
    "PhotoZConfig",
    "SEDClass",
    "estimate_photoz_batch",
    "crossmatch_candidates",
    "export_candidates_report",
    "export_triage_report",
)

ROMAN_FIRST_LIGHT_EXPECTED_SYMBOLS: tuple[str, ...] = (
    "get_device",
    "download_roman_skycell",
    "list_roman_s3_products",
    "load_roman_asdf_band",
    "load_roman_parquet_catalog",
    "compose_false_color_rgb",
    "detect_astronomical_sources",
    "extract_cutouts",
    "preprocess_multiband_cutouts",
    "train_multiband_autoencoder",
    "score_multiband_anomalies",
    "project_latent_pca_2d",
    "select_spatially_distinct_indices",
    "ApertureConfig",
    "VettingVerdict",
    "vet_multiband_cutout_batch",
    "measure_multiband_seds",
    "crossmatch_roman_l4_catalog",
    "PhotoZConfig",
    "SEDClass",
    "estimate_photoz_batch",
    "crossmatch_candidates",
    "export_candidates_report",
    "export_triage_report",
)


def _strip_ipython_magics(source: str) -> str:
    """Replace IPython magic/shell lines with placeholders for ``ast.parse`` validation."""
    cleaned_lines: list[str] = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("%", "!")):
            indent = line[: len(line) - len(stripped)]
            cleaned_lines.append(f"{indent}pass  # magic: {stripped}")
        else:
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


@pytest.mark.parametrize(
    ("nb_path", "min_code_cells", "min_md_cells"),
    [
        (RUNNER_NB_PATH, 8, 8),
        (HIGHZ_NB_PATH, 8, 8),
        (ROMAN_FIRST_LIGHT_NB_PATH, 8, 8),
    ],
)
def test_colab_notebooks_are_valid_nbformat_v4_with_a100_gpu_metadata(
    nb_path: Path, min_code_cells: int, min_md_cells: int
) -> None:
    assert nb_path.is_file(), f"Notebook missing at {nb_path}"
    notebook = json.loads(nb_path.read_text(encoding="utf-8"))

    assert notebook["nbformat"] == 4
    assert notebook["metadata"].get("accelerator") == "GPU"
    assert notebook["metadata"].get("colab", {}).get("gpuType") == "A100"
    assert isinstance(notebook["cells"], list)

    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    markdown_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "markdown"]

    assert len(code_cells) >= min_code_cells
    assert len(markdown_cells) >= min_md_cells

    for cell in code_cells:
        assert cell.get("execution_count") is None
        assert cell.get("outputs") == []


@pytest.mark.parametrize("nb_path", [RUNNER_NB_PATH, HIGHZ_NB_PATH, ROMAN_FIRST_LIGHT_NB_PATH])
def test_colab_notebooks_code_cells_compile_and_match_call_signatures(nb_path: Path) -> None:
    notebook = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    exported = set(roman_lab.__all__)

    for index, cell in enumerate(code_cells):
        raw_source = "".join(cell["source"])
        python_source = _strip_ipython_magics(raw_source)
        try:
            tree = ast.parse(python_source)
        except SyntaxError as exc:
            raise AssertionError(
                f"Syntax error in {nb_path.name} code cell {index}: {exc}"
            ) from exc

        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                fn_name = node.func.id
                if fn_name in exported:
                    target = getattr(roman_lab, fn_name)
                    sig = inspect.signature(target)
                    pos_args = [object() for a in node.args if not isinstance(a, ast.Starred)]
                    kw_args = {kw.arg: object() for kw in node.keywords if kw.arg is not None}
                    try:
                        sig.bind(*pos_args, **kw_args)
                    except TypeError as exc:
                        raise AssertionError(
                            f"Signature mismatch calling {fn_name} in {nb_path.name} "
                            f"cell {index}: {exc}"
                        ) from exc


@pytest.mark.parametrize(
    ("nb_path", "expected_symbols"),
    [
        (RUNNER_NB_PATH, RUNNER_EXPECTED_SYMBOLS),
        (HIGHZ_NB_PATH, HIGHZ_EXPECTED_SYMBOLS),
        (ROMAN_FIRST_LIGHT_NB_PATH, ROMAN_FIRST_LIGHT_EXPECTED_SYMBOLS),
    ],
)
def test_colab_notebooks_reference_valid_roman_lab_public_api(
    nb_path: Path, expected_symbols: tuple[str, ...]
) -> None:
    notebook = json.loads(nb_path.read_text(encoding="utf-8"))
    all_code = "\n".join(
        "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"
    )

    for symbol in expected_symbols:
        assert symbol in all_code, f"Expected symbol {symbol!r} not used in {nb_path.name}"
        assert symbol in roman_lab.__all__, f"{symbol!r} missing from roman_lab.__all__"
        assert hasattr(roman_lab, symbol), f"{symbol!r} not exported by roman_lab"


def test_highz_hunter_notebook_packages_colab_zip_bundle() -> None:
    notebook = json.loads(HIGHZ_NB_PATH.read_text(encoding="utf-8"))
    all_code = "\n".join(
        "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"
    )
    assert "roman_science_lab_a100_results.zip" in all_code
    assert "allow_tf32" in all_code


@pytest.mark.parametrize("nb_path", [RUNNER_NB_PATH, HIGHZ_NB_PATH, ROMAN_FIRST_LIGHT_NB_PATH])
def test_colab_notebooks_unpack_tuple_returning_apis(nb_path: Path) -> None:
    """Calls to 2-tuple returning APIs must unpack both elements to prevent runtime TypeErrors."""
    tuple_apis = {
        "project_latent_pca_2d": 2,
        "train_cutout_autoencoder": 2,
        "train_multiband_autoencoder": 2,
    }
    notebook = json.loads(nb_path.read_text(encoding="utf-8"))
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse(_strip_ipython_magics("".join(cell["source"])))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Assign)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id in tuple_apis
            ):
                expected_len = tuple_apis[node.value.func.id]
                target = node.targets[0]
                assert isinstance(target, ast.Tuple) and len(target.elts) == expected_len, (
                    f"{node.value.func.id} in {nb_path.name} cell {index} must unpack "
                    f"{expected_len} values"
                )


@pytest.mark.parametrize("nb_path", [RUNNER_NB_PATH, HIGHZ_NB_PATH, ROMAN_FIRST_LIGHT_NB_PATH])
def test_colab_notebooks_register_src_on_sys_path_after_editable_install(nb_path: Path) -> None:
    """Editable hatchling installs write .pth files ignored by live Colab kernels until restart."""
    notebook = json.loads(nb_path.read_text(encoding="utf-8"))
    first_code = next(cell for cell in notebook["cells"] if cell["cell_type"] == "code")
    source = "".join(first_code["source"])
    assert "sys.path.insert" in source, f"{nb_path.name} Cell 1 must register src on sys.path"
    assert "importlib.invalidate_caches()" in source, (
        f"{nb_path.name} Cell 1 must call importlib.invalidate_caches()"
    )
