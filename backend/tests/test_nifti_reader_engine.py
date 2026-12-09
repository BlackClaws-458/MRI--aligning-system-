from __future__ import annotations

from pathlib import Path

import pytest

from app.engines.nifti_reader_engine import (
    InvalidNiftiPathError,
    NiftiDependencyError,
    NiftiFileNotFoundError,
    NiftiReaderEngine,
    NiftiReaderError,
)


class FakeScalar:
    def __init__(self, value: object) -> None:
        self.value = value

    def item(self) -> object:
        return self.value


class FakeHeader:
    def __init__(self, *, zooms: tuple[float, ...] = (0.032, 0.032, 0.032)) -> None:
        self.zooms = zooms
        self.values = {
            "qform_code": FakeScalar(1),
            "sform_code": FakeScalar(2),
            "intent_code": FakeScalar(0),
            "descrip": b"Ma/NITRC atlas subject\x00",
        }

    def get_zooms(self) -> tuple[float, ...]:
        return self.zooms

    def get_xyzt_units(self) -> tuple[str, str]:
        return "mm", "sec"

    def get_data_dtype(self) -> str:
        return "float32"

    def __getitem__(self, key: str) -> object:
        return self.values[key]


class FakeAffine:
    def __init__(self, matrix: list[list[float]]) -> None:
        self.matrix = matrix

    def tolist(self) -> list[list[float]]:
        return self.matrix


class FakeImage:
    def __init__(
        self,
        *,
        shape: tuple[int, ...] = (160, 200, 120),
        affine: list[list[float]] | None = None,
        header: FakeHeader | None = None,
    ) -> None:
        self.shape = shape
        self.affine = FakeAffine(
            affine
            or [
                [0.032, 0.0, 0.0, -2.56],
                [0.0, 0.032, 0.0, -3.2],
                [0.0, 0.0, 0.032, -1.92],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        self.header = header or FakeHeader()
        self.uncached = False

    def uncache(self) -> None:
        self.uncached = True


class FakeNibabel:
    def __init__(self, image: FakeImage) -> None:
        self.image = image
        self.loaded_path: str | None = None
        self.loaded_mmap: bool | None = None

    def load(self, path: str, mmap: bool = False) -> FakeImage:
        self.loaded_path = path
        self.loaded_mmap = mmap
        return self.image

    def aff2axcodes(self, affine: list[list[float]]) -> tuple[str, str, str]:
        return ("R", "A", "S")


def test_read_metadata_returns_geometry_without_loading_voxels(tmp_path: Path) -> None:
    nifti_file = tmp_path / "original.nii.gz"
    nifti_file.write_bytes(b"fake-nifti")
    image = FakeImage()
    fake_nibabel = FakeNibabel(image)
    engine = NiftiReaderEngine(nibabel_module=fake_nibabel)

    result = engine.read_metadata(nifti_file)

    assert fake_nibabel.loaded_path == str(nifti_file)
    assert fake_nibabel.loaded_mmap is True
    assert result.file_path == str(nifti_file)
    assert result.file_name == "original.nii.gz"
    assert result.file_size_bytes == len(b"fake-nifti")
    assert result.dimensions == (160, 200, 120)
    assert result.spacing == (0.032, 0.032, 0.032)
    assert result.orientation == ("R", "A", "S")
    assert result.affine_matrix[0][0] == 0.032
    assert result.metadata["reader"] == "nibabel"
    assert result.metadata["data_dtype"] == "float32"
    assert result.metadata["voxel_units"] == "mm"
    assert result.metadata["descrip"] == "Ma/NITRC atlas subject"
    assert image.uncached is True


def test_read_metadata_accepts_uncompressed_nii(tmp_path: Path) -> None:
    nifti_file = tmp_path / "original.nii"
    nifti_file.write_bytes(b"fake-nifti")
    engine = NiftiReaderEngine(nibabel_module=FakeNibabel(FakeImage()))

    result = engine.read_metadata(nifti_file)

    assert result.file_name == "original.nii"


def test_read_metadata_rejects_unsupported_extension(tmp_path: Path) -> None:
    bad_file = tmp_path / "original.zip"
    bad_file.write_bytes(b"fake")
    engine = NiftiReaderEngine(nibabel_module=FakeNibabel(FakeImage()))

    with pytest.raises(InvalidNiftiPathError):
        engine.read_metadata(bad_file)


def test_read_metadata_rejects_missing_file(tmp_path: Path) -> None:
    engine = NiftiReaderEngine(nibabel_module=FakeNibabel(FakeImage()))

    with pytest.raises(NiftiFileNotFoundError):
        engine.read_metadata(tmp_path / "missing.nii.gz")


def test_read_metadata_rejects_directory_even_if_name_matches(tmp_path: Path) -> None:
    directory = tmp_path / "folder.nii.gz"
    directory.mkdir()
    engine = NiftiReaderEngine(nibabel_module=FakeNibabel(FakeImage()))

    with pytest.raises(InvalidNiftiPathError):
        engine.read_metadata(directory)


def test_read_metadata_requires_4_by_4_affine(tmp_path: Path) -> None:
    nifti_file = tmp_path / "original.nii.gz"
    nifti_file.write_bytes(b"fake-nifti")
    image = FakeImage(affine=[[1.0, 0.0], [0.0, 1.0]])
    engine = NiftiReaderEngine(nibabel_module=FakeNibabel(image))

    with pytest.raises(NiftiReaderError):
        engine.read_metadata(nifti_file)


def test_read_metadata_reports_missing_nibabel_dependency(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    nifti_file = tmp_path / "original.nii.gz"
    nifti_file.write_bytes(b"fake-nifti")

    def fake_import_module(module_name: str) -> object:
        raise ModuleNotFoundError(module_name)

    monkeypatch.setattr("app.engines.nifti_reader_engine.import_module", fake_import_module)
    engine = NiftiReaderEngine()

    with pytest.raises(NiftiDependencyError):
        engine.read_metadata(nifti_file)
