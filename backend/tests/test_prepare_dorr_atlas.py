from __future__ import annotations

from pathlib import Path

import pytest

from tools.prepare_dorr_atlas import load_region_mapping


def write_mapping(path: Path, rows: list[str]) -> None:
    path.write_text(
        "Structure,right label,left label\n" + "\n".join(rows) + "\n",
        encoding="utf-8",
    )


def test_mapping_expands_bilateral_ids_and_keeps_midline_id(tmp_path: Path) -> None:
    path = tmp_path / "mapping.csv"
    write_mapping(
        path,
        [
            "1,amygdala,51,151",
            "2,cerebral aqueduct,119,119",
        ],
    )

    regions = load_region_mapping(path)

    assert regions[0].name == "Background"
    assert regions[51].name == "amygdala (right)"
    assert regions[151].name == "amygdala (left)"
    assert regions[119].name == "cerebral aqueduct"


def test_mapping_rejects_unexpected_rows(tmp_path: Path) -> None:
    path = tmp_path / "mapping.csv"
    write_mapping(path, ["1,amygdala,51"])

    with pytest.raises(ValueError, match="four columns"):
        load_region_mapping(path)
