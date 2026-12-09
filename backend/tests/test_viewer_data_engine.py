from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

from app.engines.atlas_loader_engine import AtlasRegionRecord
from app.engines.viewer_data_engine import (
    InvalidViewerDataInputError,
    ViewerDataDependencyError,
    ViewerDataEngine,
    ViewerDataReadError,
)


class FakeArray2D:
    def __init__(self, values: list[list[Any]]) -> None:
        self.values = values

    def tolist(self) -> list[list[Any]]:
        return self.values


class FakeDataObject:
    def __init__(self, volume: list[list[list[Any]]]) -> None:
        self.volume = volume
        self.requested_indices: list[tuple[Any, Any, Any]] = []

    def __getitem__(self, index: tuple[Any, Any, Any]) -> FakeArray2D:
        self.requested_indices.append(index)
        x_index, y_index, z_index = index
        x_range = self._range_for_index(x_index, len(self.volume))
        y_range = self._range_for_index(y_index, len(self.volume[0]))
        z_range = self._range_for_index(z_index, len(self.volume[0][0]))

        values: list[list[Any]] = []
        if isinstance(x_index, int):
            for y in y_range:
                values.append([self.volume[x_index][y][z] for z in z_range])
        elif isinstance(y_index, int):
            for x in x_range:
                values.append([self.volume[x][y_index][z] for z in z_range])
        else:
            for x in x_range:
                values.append([self.volume[x][y][z_index] for y in y_range])

        return FakeArray2D(values)

    def _range_for_index(self, index: Any, length: int) -> range:
        if isinstance(index, int):
            return range(index, index + 1)
        return range(length)


class FakeImage:
    def __init__(self, volume: list[list[list[Any]]], *, shape: tuple[int, ...] | None = None) -> None:
        self.shape = shape or (len(volume), len(volume[0]), len(volume[0][0]))
        self.dataobj = FakeDataObject(volume)
        self.uncached = False

    def uncache(self) -> None:
        self.uncached = True


class FakeNibabel:
    def __init__(self, image_by_path: dict[str, FakeImage]) -> None:
        self.image_by_path = image_by_path
        self.loaded_paths: list[str] = []
        self.loaded_mmap_values: list[bool] = []

    def load(self, path: str, mmap: bool = False) -> FakeImage:
        self.loaded_paths.append(path)
        self.loaded_mmap_values.append(mmap)
        return self.image_by_path[path]


class FakeCaseViewerPathRepository:
    def __init__(self, paths: dict[str, str | None]) -> None:
        self.paths = paths

    def get_viewer_file_paths(self, *, case_id: str) -> dict[str, str | None]:
        return self.paths


def make_volume(
    x_size: int = 3,
    y_size: int = 4,
    z_size: int = 2,
    *,
    offset: int = 0,
) -> list[list[list[int]]]:
    return [
        [
            [offset + x * 100 + y * 10 + z for z in range(z_size)]
            for y in range(y_size)
        ]
        for x in range(x_size)
    ]


def make_label_volume() -> list[list[list[int]]]:
    return [
        [[0, 1], [2, 2], [3, 3], [0, 1]],
        [[1, 1], [2, 2], [3, 3], [0, 0]],
        [[3, 3], [2, 2], [1, 1], [0, 0]],
    ]


def make_file(tmp_path: Path, name: str) -> Path:
    path = tmp_path / name
    path.write_bytes(b"nifti")
    return path


def test_get_slice_returns_mri_and_label_overlay_for_axial_plane(tmp_path: Path) -> None:
    mri_path = make_file(tmp_path, "preprocessed_mri.nii.gz")
    labels_path = make_file(tmp_path, "transformed_labels.nii.gz")
    mri_image = FakeImage(make_volume())
    label_image = FakeImage(make_label_volume())
    fake_nibabel = FakeNibabel({str(mri_path): mri_image, str(labels_path): label_image})
    engine = ViewerDataEngine(
        regions={
            1: AtlasRegionRecord(region_id=1, name="Cortex", color="#ff0000"),
            2: AtlasRegionRecord(region_id=2, name="Hippocampus", color="#00ff00"),
            3: AtlasRegionRecord(region_id=3, name="Thalamus", color="#0000ff"),
        },
        nibabel_module=fake_nibabel,
    )

    result = engine.get_slice(
        case_id="abc",
        mri_file_path=mri_path,
        transformed_labels_path=labels_path,
        plane="axial",
        slice_index=1,
    )

    assert fake_nibabel.loaded_paths == [str(mri_path), str(labels_path)]
    assert fake_nibabel.loaded_mmap_values == [True, True]
    assert mri_image.dataobj.requested_indices == [(slice(None), slice(None), 1)]
    assert label_image.dataobj.requested_indices == [(slice(None), slice(None), 1)]
    assert mri_image.uncached is True
    assert label_image.uncached is True
    assert result.current_slice.axis == 2
    assert result.current_slice.max_slice_index == 1
    assert result.display_orientation == {"top": "A", "bottom": "P", "left": "L", "right": "R"}
    assert result.mri_slice.width == 3
    assert result.mri_slice.height == 4
    assert result.mri_slice.source_min == 1.0
    assert result.mri_slice.source_max == 231.0
    assert min(value for row in result.mri_slice.values for value in row) == 0
    assert max(value for row in result.mri_slice.values for value in row) == 255
    assert result.label_overlay_slice is not None
    assert result.label_overlay_slice.label_ids == [
        [1, 0, 0],
        [3, 3, 1],
        [2, 2, 2],
        [1, 1, 3],
    ]
    assert result.label_overlay_slice.color_table[2] == "#00ff00"
    assert result.label_overlay_slice.region_names[3] == "Thalamus"
    assert result.overlay_available is True
    assert result.to_dict()["label_overlay_slice"]["color_table"]["1"] == "#ff0000"
    assert result.to_dict()["display_orientation"]["top"] == "A"


def test_get_slice_can_return_mri_only_without_overlay(tmp_path: Path) -> None:
    mri_path = make_file(tmp_path, "preprocessed_mri.nii.gz")
    fake_nibabel = FakeNibabel({str(mri_path): FakeImage(make_volume())})
    engine = ViewerDataEngine(nibabel_module=fake_nibabel)

    result = engine.get_slice(
        case_id="abc",
        mri_file_path=mri_path,
        plane="coronal",
        slice_index=2,
    )

    assert result.current_slice.axis == 1
    assert result.display_orientation == {"top": "D", "bottom": "V", "left": "L", "right": "R"}
    assert result.mri_slice.height == 2
    assert result.mri_slice.width == 3
    assert result.label_overlay_slice is None
    assert result.overlay_available is False


def test_get_slice_supports_sagittal_plane(tmp_path: Path) -> None:
    mri_path = make_file(tmp_path, "preprocessed_mri.nii.gz")
    fake_nibabel = FakeNibabel({str(mri_path): FakeImage(make_volume())})
    engine = ViewerDataEngine(nibabel_module=fake_nibabel)

    result = engine.get_slice(
        case_id="abc",
        mri_file_path=mri_path,
        plane="sagittal",
        slice_index=1,
    )

    assert result.current_slice.axis == 0
    assert result.display_orientation == {"top": "D", "bottom": "V", "left": "A", "right": "P"}
    assert result.mri_slice.height == 2
    assert result.mri_slice.width == 4


def test_get_slice_can_load_paths_from_repository(tmp_path: Path) -> None:
    mri_path = make_file(tmp_path, "preprocessed_mri.nii.gz")
    labels_path = make_file(tmp_path, "transformed_labels.nii.gz")
    fake_nibabel = FakeNibabel(
        {
            str(mri_path): FakeImage(make_volume()),
            str(labels_path): FakeImage(make_label_volume()),
        }
    )
    engine = ViewerDataEngine(
        case_viewer_path_repository=FakeCaseViewerPathRepository(
            {
                "preprocessed_mri_path": str(mri_path),
                "transformed_labels_path": str(labels_path),
            }
        ),
        nibabel_module=fake_nibabel,
    )

    result = engine.get_slice(case_id="abc", plane="axial", slice_index=0)

    assert result.mri_file_path == str(mri_path)
    assert result.transformed_labels_path == str(labels_path)
    assert result.overlay_available is True


def test_get_slice_uses_override_regions(tmp_path: Path) -> None:
    mri_path = make_file(tmp_path, "preprocessed_mri.nii.gz")
    labels_path = make_file(tmp_path, "transformed_labels.nii.gz")
    engine = ViewerDataEngine(
        regions={1: AtlasRegionRecord(region_id=1, name="Old", color="#000000")},
        nibabel_module=FakeNibabel(
            {
                str(mri_path): FakeImage(make_volume()),
                str(labels_path): FakeImage(make_label_volume()),
            }
        ),
    )

    result = engine.get_slice(
        case_id="abc",
        mri_file_path=mri_path,
        transformed_labels_path=labels_path,
        plane="axial",
        slice_index=0,
        regions={1: AtlasRegionRecord(region_id=1, name="Override", color="#ffffff")},
    )

    assert result.label_overlay_slice is not None
    assert result.label_overlay_slice.region_names[1] == "Override"
    assert result.label_overlay_slice.color_table[1] == "#ffffff"


def test_get_slice_handles_constant_mri_slice(tmp_path: Path) -> None:
    mri_path = make_file(tmp_path, "preprocessed_mri.nii.gz")
    constant_volume = [[[5 for _ in range(2)] for _ in range(4)] for _ in range(3)]
    engine = ViewerDataEngine(nibabel_module=FakeNibabel({str(mri_path): FakeImage(constant_volume)}))

    result = engine.get_slice(
        case_id="abc",
        mri_file_path=mri_path,
        plane="axial",
        slice_index=0,
    )

    assert result.mri_slice.source_min == 5.0
    assert result.mri_slice.source_max == 5.0
    assert all(value == 0 for row in result.mri_slice.values for value in row)


def test_get_slice_rejects_missing_mri_path_without_repository() -> None:
    engine = ViewerDataEngine(nibabel_module=FakeNibabel({}))

    with pytest.raises(InvalidViewerDataInputError):
        engine.get_slice(case_id="abc", plane="axial", slice_index=0)


def test_get_slice_rejects_missing_file(tmp_path: Path) -> None:
    engine = ViewerDataEngine(nibabel_module=FakeNibabel({}))

    with pytest.raises(InvalidViewerDataInputError):
        engine.get_slice(
            case_id="abc",
            mri_file_path=tmp_path / "missing.nii.gz",
            plane="axial",
            slice_index=0,
        )


def test_get_slice_rejects_unsafe_case_id(tmp_path: Path) -> None:
    mri_path = make_file(tmp_path, "preprocessed_mri.nii.gz")
    engine = ViewerDataEngine(nibabel_module=FakeNibabel({str(mri_path): FakeImage(make_volume())}))

    with pytest.raises(InvalidViewerDataInputError):
        engine.get_slice(
            case_id="../abc",
            mri_file_path=mri_path,
            plane="axial",
            slice_index=0,
        )


def test_get_slice_rejects_unknown_plane(tmp_path: Path) -> None:
    mri_path = make_file(tmp_path, "preprocessed_mri.nii.gz")
    engine = ViewerDataEngine(nibabel_module=FakeNibabel({str(mri_path): FakeImage(make_volume())}))

    with pytest.raises(InvalidViewerDataInputError):
        engine.get_slice(
            case_id="abc",
            mri_file_path=mri_path,
            plane="diagonal",
            slice_index=0,
        )


def test_get_slice_rejects_fractional_slice_index(tmp_path: Path) -> None:
    mri_path = make_file(tmp_path, "preprocessed_mri.nii.gz")
    engine = ViewerDataEngine(nibabel_module=FakeNibabel({str(mri_path): FakeImage(make_volume())}))

    with pytest.raises(InvalidViewerDataInputError):
        engine.get_slice(
            case_id="abc",
            mri_file_path=mri_path,
            plane="axial",
            slice_index=0.5,  # type: ignore[arg-type]
        )


def test_get_slice_rejects_out_of_range_slice_index(tmp_path: Path) -> None:
    mri_path = make_file(tmp_path, "preprocessed_mri.nii.gz")
    engine = ViewerDataEngine(nibabel_module=FakeNibabel({str(mri_path): FakeImage(make_volume())}))

    with pytest.raises(InvalidViewerDataInputError):
        engine.get_slice(
            case_id="abc",
            mri_file_path=mri_path,
            plane="axial",
            slice_index=2,
        )


def test_get_slice_rejects_non_3d_mri(tmp_path: Path) -> None:
    mri_path = make_file(tmp_path, "preprocessed_mri.nii.gz")
    engine = ViewerDataEngine(
        nibabel_module=FakeNibabel({str(mri_path): FakeImage(make_volume(), shape=(3, 4, 2, 1))})
    )

    with pytest.raises(ViewerDataReadError):
        engine.get_slice(
            case_id="abc",
            mri_file_path=mri_path,
            plane="axial",
            slice_index=0,
        )


def test_get_slice_rejects_label_dimension_mismatch(tmp_path: Path) -> None:
    mri_path = make_file(tmp_path, "preprocessed_mri.nii.gz")
    labels_path = make_file(tmp_path, "transformed_labels.nii.gz")
    engine = ViewerDataEngine(
        nibabel_module=FakeNibabel(
            {
                str(mri_path): FakeImage(make_volume()),
                str(labels_path): FakeImage(make_label_volume(), shape=(3, 4, 3)),
            }
        )
    )

    with pytest.raises(ViewerDataReadError):
        engine.get_slice(
            case_id="abc",
            mri_file_path=mri_path,
            transformed_labels_path=labels_path,
            plane="axial",
            slice_index=0,
        )


def test_get_slice_rejects_non_integer_label_values(tmp_path: Path) -> None:
    mri_path = make_file(tmp_path, "preprocessed_mri.nii.gz")
    labels_path = make_file(tmp_path, "transformed_labels.nii.gz")
    bad_labels = make_label_volume()
    bad_labels[0][0][0] = 1.25
    engine = ViewerDataEngine(
        nibabel_module=FakeNibabel(
            {
                str(mri_path): FakeImage(make_volume()),
                str(labels_path): FakeImage(bad_labels),
            }
        )
    )

    with pytest.raises(ViewerDataReadError):
        engine.get_slice(
            case_id="abc",
            mri_file_path=mri_path,
            transformed_labels_path=labels_path,
            plane="axial",
            slice_index=0,
        )


def test_get_slice_rejects_non_2d_slice_data(tmp_path: Path) -> None:
    mri_path = make_file(tmp_path, "preprocessed_mri.nii.gz")
    image = FakeImage(make_volume())
    image.dataobj = {"not": "a 2d slice"}  # type: ignore[assignment]
    engine = ViewerDataEngine(nibabel_module=FakeNibabel({str(mri_path): image}))

    with pytest.raises(ViewerDataReadError):
        engine.get_slice(
            case_id="abc",
            mri_file_path=mri_path,
            plane="axial",
            slice_index=0,
        )


def test_get_slice_rejects_non_finite_mri_slice(tmp_path: Path) -> None:
    mri_path = make_file(tmp_path, "preprocessed_mri.nii.gz")
    bad_volume = [[[math.nan for _ in range(2)] for _ in range(4)] for _ in range(3)]
    engine = ViewerDataEngine(nibabel_module=FakeNibabel({str(mri_path): FakeImage(bad_volume)}))

    with pytest.raises(ViewerDataReadError):
        engine.get_slice(
            case_id="abc",
            mri_file_path=mri_path,
            plane="axial",
            slice_index=0,
        )


def test_get_slice_reports_missing_nibabel_dependency(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    mri_path = make_file(tmp_path, "preprocessed_mri.nii.gz")

    def fake_import_module(module_name: str) -> object:
        raise ModuleNotFoundError(module_name)

    monkeypatch.setattr("app.engines.viewer_data_engine.import_module", fake_import_module)
    engine = ViewerDataEngine()

    with pytest.raises(ViewerDataDependencyError):
        engine.get_slice(
            case_id="abc",
            mri_file_path=mri_path,
            plane="axial",
            slice_index=0,
        )
