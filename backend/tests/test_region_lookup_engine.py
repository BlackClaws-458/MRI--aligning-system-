from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

from app.engines.atlas_loader_engine import AtlasRegionRecord
from app.engines.region_lookup_engine import (
    InvalidRegionLookupInputError,
    RegionLabelReadError,
    RegionLookupDependencyError,
    RegionLookupEngine,
)


class FakeDataObject:
    def __init__(self, values: dict[tuple[int, int, int], Any]) -> None:
        self.values = values
        self.requested_indices: list[tuple[int, int, int]] = []

    def __getitem__(self, index: tuple[int, int, int]) -> Any:
        self.requested_indices.append(index)
        return self.values[index]


class FakeLabelImage:
    def __init__(
        self,
        *,
        shape: tuple[int, ...] = (10, 20, 30),
        values: dict[tuple[int, int, int], Any] | None = None,
    ) -> None:
        self.shape = shape
        self.dataobj = FakeDataObject(values or {(2, 4, 6): 1089})
        self.uncached = False

    def uncache(self) -> None:
        self.uncached = True


class FakeNibabel:
    def __init__(self, image: FakeLabelImage) -> None:
        self.image = image
        self.loaded_paths: list[str] = []
        self.loaded_mmap_values: list[bool] = []

    def load(self, path: str, mmap: bool = False) -> FakeLabelImage:
        self.loaded_paths.append(path)
        self.loaded_mmap_values.append(mmap)
        return self.image


class FakeCaseLabelPathRepository:
    def __init__(self, path_by_case_id: dict[str, str]) -> None:
        self.path_by_case_id = path_by_case_id

    def get_transformed_labels_path(self, *, case_id: str) -> str | None:
        return self.path_by_case_id.get(case_id)


class FakeRegionRepository:
    def __init__(self, records: dict[int, Any]) -> None:
        self.records = records

    def get_region_by_id(self, *, region_id: int) -> Any:
        return self.records.get(region_id)


def make_label_file(tmp_path: Path, name: str = "transformed_labels.nii.gz") -> Path:
    path = tmp_path / name
    path.write_bytes(b"labels")
    return path


def test_lookup_region_reads_single_label_voxel_and_returns_region_metadata(tmp_path: Path) -> None:
    label_path = make_label_file(tmp_path)
    fake_image = FakeLabelImage(values={(2, 4, 6): 1089})
    fake_nibabel = FakeNibabel(fake_image)
    engine = RegionLookupEngine(
        regions={
            1089: AtlasRegionRecord(
                region_id=1089,
                name="Hippocampal formation",
                acronym="HPF",
                parent="Cerebrum",
                color="#00ff00",
            )
        },
        nibabel_module=fake_nibabel,
    )

    result = engine.lookup_region(
        case_id="abc",
        transformed_labels_path=label_path,
        voxel_x=2,
        voxel_y=4,
        voxel_z=6,
    )

    assert fake_nibabel.loaded_paths == [str(label_path)]
    assert fake_nibabel.loaded_mmap_values == [True]
    assert fake_image.dataobj.requested_indices == [(2, 4, 6)]
    assert fake_image.uncached is True
    assert result.found is True
    assert result.region_id == 1089
    assert result.name == "Hippocampal formation"
    assert result.acronym == "HPF"
    assert result.parent == "Cerebrum"
    assert result.color == "#00ff00"
    assert result.to_dict()["voxel_coordinate"] == {"x": 2, "y": 4, "z": 6}


def test_lookup_region_can_get_label_path_from_case_repository(tmp_path: Path) -> None:
    label_path = make_label_file(tmp_path)
    engine = RegionLookupEngine(
        regions={1: AtlasRegionRecord(region_id=1, name="Cortex")},
        case_label_path_repository=FakeCaseLabelPathRepository({"abc": str(label_path)}),
        nibabel_module=FakeNibabel(FakeLabelImage(values={(2, 4, 6): 1})),
    )

    result = engine.lookup_region(case_id="abc", voxel_x=2, voxel_y=4, voxel_z=6)

    assert result.found is True
    assert result.name == "Cortex"


def test_lookup_region_can_get_region_from_repository(tmp_path: Path) -> None:
    label_path = make_label_file(tmp_path)
    engine = RegionLookupEngine(
        region_repository=FakeRegionRepository(
            {
                42: {
                    "id": "42",
                    "region_name": "Thalamus",
                    "abbr": "TH",
                    "parent_region": "Cerebrum",
                    "hex_color": "#123456",
                }
            }
        ),
        nibabel_module=FakeNibabel(FakeLabelImage(values={(2, 4, 6): 42})),
    )

    result = engine.lookup_region(
        case_id="abc",
        transformed_labels_path=label_path,
        voxel_x=2,
        voxel_y=4,
        voxel_z=6,
    )

    assert result.found is True
    assert result.region_id == 42
    assert result.name == "Thalamus"
    assert result.acronym == "TH"
    assert result.parent == "Cerebrum"
    assert result.color == "#123456"


def test_lookup_region_rejects_invalid_region_record_from_repository(tmp_path: Path) -> None:
    label_path = make_label_file(tmp_path)
    engine = RegionLookupEngine(
        region_repository=FakeRegionRepository({42: {"id": "-42", "region_name": "Bad"}}),
        nibabel_module=FakeNibabel(FakeLabelImage(values={(2, 4, 6): 42})),
    )

    with pytest.raises(RegionLabelReadError):
        engine.lookup_region(
            case_id="abc",
            transformed_labels_path=label_path,
            voxel_x=2,
            voxel_y=4,
            voxel_z=6,
        )


def test_lookup_region_returns_not_found_when_label_id_has_no_region_record(tmp_path: Path) -> None:
    label_path = make_label_file(tmp_path)
    engine = RegionLookupEngine(
        regions={1: AtlasRegionRecord(region_id=1, name="Cortex")},
        nibabel_module=FakeNibabel(FakeLabelImage(values={(2, 4, 6): 999})),
    )

    result = engine.lookup_region(
        case_id="abc",
        transformed_labels_path=label_path,
        voxel_x=2,
        voxel_y=4,
        voxel_z=6,
    )

    assert result.found is False
    assert result.region_id == 999
    assert result.name is None


def test_lookup_region_rejects_missing_label_path_without_repository() -> None:
    engine = RegionLookupEngine(nibabel_module=FakeNibabel(FakeLabelImage()))

    with pytest.raises(InvalidRegionLookupInputError):
        engine.lookup_region(case_id="abc", voxel_x=2, voxel_y=4, voxel_z=6)


def test_lookup_region_rejects_missing_label_file(tmp_path: Path) -> None:
    engine = RegionLookupEngine(nibabel_module=FakeNibabel(FakeLabelImage()))

    with pytest.raises(InvalidRegionLookupInputError):
        engine.lookup_region(
            case_id="abc",
            transformed_labels_path=tmp_path / "missing.nii.gz",
            voxel_x=2,
            voxel_y=4,
            voxel_z=6,
        )


def test_lookup_region_rejects_unsupported_label_extension(tmp_path: Path) -> None:
    label_path = make_label_file(tmp_path, "transformed_labels.zip")
    engine = RegionLookupEngine(nibabel_module=FakeNibabel(FakeLabelImage()))

    with pytest.raises(InvalidRegionLookupInputError):
        engine.lookup_region(
            case_id="abc",
            transformed_labels_path=label_path,
            voxel_x=2,
            voxel_y=4,
            voxel_z=6,
        )


def test_lookup_region_rejects_unsafe_case_id(tmp_path: Path) -> None:
    label_path = make_label_file(tmp_path)
    engine = RegionLookupEngine(nibabel_module=FakeNibabel(FakeLabelImage()))

    with pytest.raises(InvalidRegionLookupInputError):
        engine.lookup_region(
            case_id="../abc",
            transformed_labels_path=label_path,
            voxel_x=2,
            voxel_y=4,
            voxel_z=6,
        )


def test_lookup_region_rejects_out_of_bounds_coordinate(tmp_path: Path) -> None:
    label_path = make_label_file(tmp_path)
    engine = RegionLookupEngine(nibabel_module=FakeNibabel(FakeLabelImage()))

    with pytest.raises(InvalidRegionLookupInputError):
        engine.lookup_region(
            case_id="abc",
            transformed_labels_path=label_path,
            voxel_x=10,
            voxel_y=4,
            voxel_z=6,
        )


def test_lookup_region_rejects_fractional_coordinate(tmp_path: Path) -> None:
    label_path = make_label_file(tmp_path)
    engine = RegionLookupEngine(nibabel_module=FakeNibabel(FakeLabelImage()))

    with pytest.raises(InvalidRegionLookupInputError):
        engine.lookup_region(
            case_id="abc",
            transformed_labels_path=label_path,
            voxel_x=2.5,  # type: ignore[arg-type]
            voxel_y=4,
            voxel_z=6,
        )


def test_lookup_region_rejects_non_3d_label_volume(tmp_path: Path) -> None:
    label_path = make_label_file(tmp_path)
    engine = RegionLookupEngine(nibabel_module=FakeNibabel(FakeLabelImage(shape=(10, 20, 30, 2))))

    with pytest.raises(RegionLabelReadError):
        engine.lookup_region(
            case_id="abc",
            transformed_labels_path=label_path,
            voxel_x=2,
            voxel_y=4,
            voxel_z=6,
        )


def test_lookup_region_rejects_non_integer_label_value(tmp_path: Path) -> None:
    label_path = make_label_file(tmp_path)
    engine = RegionLookupEngine(nibabel_module=FakeNibabel(FakeLabelImage(values={(2, 4, 6): 1.25})))

    with pytest.raises(RegionLabelReadError):
        engine.lookup_region(
            case_id="abc",
            transformed_labels_path=label_path,
            voxel_x=2,
            voxel_y=4,
            voxel_z=6,
        )


def test_lookup_region_rejects_non_finite_label_value(tmp_path: Path) -> None:
    label_path = make_label_file(tmp_path)
    engine = RegionLookupEngine(nibabel_module=FakeNibabel(FakeLabelImage(values={(2, 4, 6): math.nan})))

    with pytest.raises(RegionLabelReadError):
        engine.lookup_region(
            case_id="abc",
            transformed_labels_path=label_path,
            voxel_x=2,
            voxel_y=4,
            voxel_z=6,
        )


def test_lookup_region_reports_missing_nibabel_dependency(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    label_path = make_label_file(tmp_path)

    def fake_import_module(module_name: str) -> object:
        raise ModuleNotFoundError(module_name)

    monkeypatch.setattr("app.engines.region_lookup_engine.import_module", fake_import_module)
    engine = RegionLookupEngine()

    with pytest.raises(RegionLookupDependencyError):
        engine.lookup_region(
            case_id="abc",
            transformed_labels_path=label_path,
            voxel_x=2,
            voxel_y=4,
            voxel_z=6,
        )
