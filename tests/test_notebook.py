"""Validation tests for notebooks/colab_a100_runner.ipynb structure and syntax."""

import ast
import json
from pathlib import Path

import roman_lab

NOTEBOOK_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "colab_a100_runner.ipynb"

EXPECTED_PUBLIC_SYMBOLS: tuple[str, ...] = (
    "get_device",
    "search_roman_observations",
    "download_science_fits",
    "load_fits_band",
    "normalize_band_gpu",
    "compose_false_color_rgb",
    "detect_astronomical_sources",
    "extract_cutouts",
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


def test_colab_notebook_is_valid_nbformat_v4_with_expected_stages() -> None:
    assert NOTEBOOK_PATH.is_file(), f"Notebook missing at {NOTEBOOK_PATH}"
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))

    assert notebook["nbformat"] == 4
    assert isinstance(notebook["cells"], list)

    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    markdown_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "markdown"]

    assert len(code_cells) >= 5
    assert len(markdown_cells) >= 5


def test_colab_notebook_code_cells_compile_cleanly() -> None:
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]

    for index, cell in enumerate(code_cells):
        raw_source = "".join(cell["source"])
        python_source = _strip_ipython_magics(raw_source)
        try:
            ast.parse(python_source)
        except SyntaxError as exc:
            raise AssertionError(f"Syntax error in code cell {index}: {exc}") from exc


def test_colab_notebook_references_valid_roman_lab_public_api() -> None:
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    all_code = "\n".join(
        "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"
    )

    for symbol in EXPECTED_PUBLIC_SYMBOLS:
        assert symbol in all_code, f"Expected symbol {symbol!r} not used in Colab notebook"
        assert symbol in roman_lab.__all__, f"{symbol!r} missing from roman_lab.__all__"
        assert hasattr(roman_lab, symbol), f"{symbol!r} not exported by roman_lab"
