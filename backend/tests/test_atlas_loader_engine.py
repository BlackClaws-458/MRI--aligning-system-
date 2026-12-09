from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from app.engines.atlas_loader_engine import (
    AtlasCompatibilityError,
    AtlasFileNotFoundError,
    AtlasLoaderError,
    AtlasRegionRecord,
    AtlasRegionTableError,
    MaInVivoMultiAtlasLoaderEngine,
    ReferenceAtlasLoaderEngine,
)
from app.engines.nifti_reader_engine import NiftiMetadataResult


class FakeNiftiReader:
    def __init__(self, metadata_by_path: dict[str, NiftiMetadataResult]) -> None:
        self.metadata_by_path = metadata_by_path
        self.read_paths: list[str] = []

    def read_metadata(self, nifti_path: str | Path) -> NiftiMetadataResult:
        path = str(nifti_path)
        self.read_paths.append(path)
        return self.metadata_by_path[path]


class FakeRegionRepository:
    def __init__(self, records: list[dict[str, Any] | AtlasRegionRecord]) -> None:
        self.records = records

    def list_regions(self) -> list[dict[str, Any] | AtlasRegionRecord]:
        return self.records


def make_metadata(
    file_path: str,
    *,
    dimensions: tuple[int, ...] = (160, 200, 120),
    spacing: tuple[float, ...] = (0.032, 0.032, 0.032),
    orientation: tuple[str, ...] = ("R", "A", "S"),
    affine_matrix: list[list[float]] | None = None,
) -> NiftiMetadataResult:
    matrix = affine_matrix or [
        [0.032, 0.0, 0.0, -2.56],
        [0.0, 0.032, 0.0, -3.2],
        [0.0, 0.0, 0.032, -1.92],
        [0.0, 0.0, 0.0, 1.0],
    ]

    return NiftiMetadataResult(
        file_path=file_path,
        file_name=Path(file_path).name,
        file_size_bytes=1024,
        metadata={"data_dtype": "float32"},
        dimensions=dimensions,
        spacing=spacing,
        affine_matrix=matrix,
        orientation=orientation,
    )


def write_regions_csv(path: Path, rows: list[str]) -> None:
    path.write_text("\n".join(rows), encoding="utf-8")


def make_engine(
    tmp_path: Path,
    *,
    label_dimensions: tuple[int, ...] = (160, 200, 120),
    label_spacing: tuple[float, ...] = (0.032, 0.032, 0.032),
    label_orientation: tuple[str, ...] = ("R", "A", "S"),
    label_affine_matrix: list[list[float]] | None = None,
    region_repository: FakeRegionRepository | None = None,
) -> tuple[ReferenceAtlasLoaderEngine, Path, Path, Path]:
    reference_path = tmp_path / "reference_mri.nii.gz"
    labels_path = tmp_path / "atlas_labels.nii.gz"
    regions_path = tmp_path / "regions.csv"
    reference_path.write_bytes(b"reference")
    labels_path.write_bytes(b"labels")
    write_regions_csv(
        regions_path,
        [
            "region_id,name,acronym,parent,color",
            "1,Cortex,CTX,Cerebrum,#ff0000",
            "2,Hippocampal formation,HPF,Cerebrum,#00ff00",
        ],
    )

    fake_reader = FakeNiftiReader(
        {
            str(reference_path): make_metadata(str(reference_path)),
            str(labels_path): make_metadata(
                str(labels_path),
                dimensions=label_dimensions,
                spacing=label_spacing,
                orientation=label_orientation,
                affine_matrix=label_affine_matrix,
            ),
        }
    )
    engine = ReferenceAtlasLoaderEngine(
        reference_mri_path=reference_path,
        atlas_labels_path=labels_path,
        regions_csv_path=None if region_repository is not None else regions_path,
        region_repository=region_repository,
        nifti_reader=fake_reader,  # type: ignore[arg-type]
    )
    return engine, reference_path, labels_path, regions_path


def test_load_atlas_returns_reference_labels_and_regions_from_csv(tmp_path: Path) -> None:
    engine, reference_path, labels_path, regions_path = make_engine(tmp_path)

    result = engine.load_atlas()

    assert result.compatible is True
    assert result.reference_mri_path == str(reference_path)
    assert result.atlas_labels_path == str(labels_path)
    assert result.regions_source == str(regions_path)
    assert result.reference_metadata.dimensions == (160, 200, 120)
    assert result.label_metadata.spacing == (0.032, 0.032, 0.032)
    assert result.regions[1].name == "Cortex"
    assert result.regions[2].acronym == "HPF"
    assert result.warnings == []


def test_load_atlas_can_read_regions_from_repository(tmp_path: Path) -> None:
    repository = FakeRegionRepository(
        [
            {"id": "10", "region_name": "Thalamus", "abbr": "TH", "parent_region": "Cerebrum"},
            AtlasRegionRecord(region_id=11, name="Midbrain", acronym="MB"),
        ]
    )
    engine, _, _, _ = make_engine(tmp_path, region_repository=repository)

    result = engine.load_atlas()

    assert result.regions_source == "database"
    assert result.regions[10].name == "Thalamus"
    assert result.regions[11].acronym == "MB"


def test_loader_requires_region_source(tmp_path: Path) -> None:
    reference_path = tmp_path / "reference_mri.nii.gz"
    labels_path = tmp_path / "atlas_labels.nii.gz"

    with pytest.raises(AtlasRegionTableError):
        ReferenceAtlasLoaderEngine(reference_mri_path=reference_path, atlas_labels_path=labels_path)


def test_load_atlas_rejects_missing_region_csv(tmp_path: Path) -> None:
    reference_path = tmp_path / "reference_mri.nii.gz"
    labels_path = tmp_path / "atlas_labels.nii.gz"
    regions_path = tmp_path / "missing_regions.csv"
    fake_reader = FakeNiftiReader(
        {
            str(reference_path): make_metadata(str(reference_path)),
            str(labels_path): make_metadata(str(labels_path)),
        }
    )
    engine = ReferenceAtlasLoaderEngine(
        reference_mri_path=reference_path,
        atlas_labels_path=labels_path,
        regions_csv_path=regions_path,
        nifti_reader=fake_reader,  # type: ignore[arg-type]
    )

    with pytest.raises(AtlasFileNotFoundError):
        engine.load_atlas()


def test_load_atlas_rejects_empty_region_table(tmp_path: Path) -> None:
    engine, _, _, regions_path = make_engine(tmp_path)
    regions_path.write_text("region_id,name\n", encoding="utf-8")

    with pytest.raises(AtlasRegionTableError):
        engine.load_atlas()


def test_load_atlas_rejects_duplicate_region_ids(tmp_path: Path) -> None:
    engine, _, _, regions_path = make_engine(tmp_path)
    write_regions_csv(regions_path, ["region_id,name", "1,Cortex", "1,Duplicate Cortex"])

    with pytest.raises(AtlasRegionTableError):
        engine.load_atlas()


def test_load_atlas_rejects_invalid_region_id(tmp_path: Path) -> None:
    engine, _, _, regions_path = make_engine(tmp_path)
    write_regions_csv(regions_path, ["region_id,name", "abc,Cortex"])

    with pytest.raises(AtlasRegionTableError):
        engine.load_atlas()


def test_load_atlas_rejects_negative_region_id(tmp_path: Path) -> None:
    engine, _, _, regions_path = make_engine(tmp_path)
    write_regions_csv(regions_path, ["region_id,name", "-1,Cortex"])

    with pytest.raises(AtlasRegionTableError):
        engine.load_atlas()


def test_load_atlas_rejects_empty_region_name_from_repository(tmp_path: Path) -> None:
    repository = FakeRegionRepository([AtlasRegionRecord(region_id=1, name="")])
    engine, _, _, _ = make_engine(tmp_path, region_repository=repository)

    with pytest.raises(AtlasRegionTableError):
        engine.load_atlas()


def test_load_atlas_rejects_dimension_mismatch(tmp_path: Path) -> None:
    engine, _, _, _ = make_engine(tmp_path, label_dimensions=(160, 200, 121))

    with pytest.raises(AtlasCompatibilityError):
        engine.load_atlas()


def test_load_atlas_rejects_spacing_mismatch(tmp_path: Path) -> None:
    engine, _, _, _ = make_engine(tmp_path, label_spacing=(0.032, 0.032, 0.064))

    with pytest.raises(AtlasCompatibilityError):
        engine.load_atlas()


def test_load_atlas_warns_when_orientation_differs(tmp_path: Path) -> None:
    engine, _, _, _ = make_engine(tmp_path, label_orientation=("L", "A", "S"))

    result = engine.load_atlas()

    assert result.compatible is True
    assert any("orientation" in warning for warning in result.warnings)


def test_load_atlas_warns_when_affine_differs(tmp_path: Path) -> None:
    engine, _, _, _ = make_engine(
        tmp_path,
        label_affine_matrix=[
            [0.032, 0.0, 0.0, -2.0],
            [0.0, 0.032, 0.0, -3.2],
            [0.0, 0.0, 0.032, -1.92],
            [0.0, 0.0, 0.0, 1.0],
        ],
    )

    result = engine.load_atlas()

    assert result.compatible is True
    assert any("affine" in warning for warning in result.warnings)


def write_ma_pair(root: Path, subject_id: str, *, anatomy_name: str | None = None) -> tuple[Path, Path]:
    anatomy_path = root / (anatomy_name or f"C57_{subject_id}_invivo.nii")
    labels_path = root / f"Atlas_{subject_id}_invivo.nii"
    anatomy_path.write_bytes(b"mri")
    labels_path.write_bytes(b"labels")
    return anatomy_path, labels_path


def test_load_ma_multi_atlas_pairs_subjects_case_insensitively(tmp_path: Path) -> None:
    package_root = tmp_path / "ma"
    package_root.mkdir()
    first_mri, first_labels = write_ma_pair(package_root, "Xe2")
    second_mri, second_labels = write_ma_pair(package_root, "y81", anatomy_name="C57_y81_Invivo.nii")
    fake_reader = FakeNiftiReader(
        {
            str(first_mri): make_metadata(str(first_mri), spacing=(0.1, 0.1, 0.1)),
            str(first_labels): make_metadata(str(first_labels), spacing=(0.1, 0.1, 0.1)),
            str(second_mri): make_metadata(str(second_mri), spacing=(0.1, 0.1, 0.1)),
            str(second_labels): make_metadata(str(second_labels), spacing=(0.1, 0.1, 0.1)),
        }
    )
    engine = MaInVivoMultiAtlasLoaderEngine(
        package_root=package_root,
        expected_subject_count=2,
        nifti_reader=fake_reader,  # type: ignore[arg-type]
    )

    result = engine.load_package()

    assert result.subject_count == 2
    assert {subject.subject_id for subject in result.subjects} == {"Xe2", "y81"}
    assert result.warnings == []


def test_load_ma_multi_atlas_rejects_missing_label_pair(tmp_path: Path) -> None:
    package_root = tmp_path / "ma"
    package_root.mkdir()
    (package_root / "C57_Xe2_invivo.nii").write_bytes(b"mri")
    engine = MaInVivoMultiAtlasLoaderEngine(package_root=package_root, expected_subject_count=1)

    with pytest.raises(AtlasFileNotFoundError):
        engine.load_package()


def test_load_ma_multi_atlas_rejects_subject_geometry_mismatch(tmp_path: Path) -> None:
    package_root = tmp_path / "ma"
    package_root.mkdir()
    anatomy_path, labels_path = write_ma_pair(package_root, "Xe2")
    fake_reader = FakeNiftiReader(
        {
            str(anatomy_path): make_metadata(str(anatomy_path), dimensions=(10, 10, 10)),
            str(labels_path): make_metadata(str(labels_path), dimensions=(10, 10, 11)),
        }
    )
    engine = MaInVivoMultiAtlasLoaderEngine(
        package_root=package_root,
        expected_subject_count=1,
        nifti_reader=fake_reader,  # type: ignore[arg-type]
    )

    with pytest.raises(AtlasCompatibilityError):
        engine.load_package()
