from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.engines.label_transformation_engine import (
    LABEL_INTERPOLATOR,
    LABEL_TRANSFORMATION_COMPLETED_STATUS,
    LABEL_TRANSFORMATION_FAILED_STATUS,
    TRANSFORMING_LABELS_STATUS,
    AtlasLabelTransformationEngine,
    InvalidLabelTransformationInputError,
    LabelTransformationBackendError,
    LabelTransformationDependencyError,
)


class FakeAntsImage:
    def __init__(self, name: str, values: np.ndarray | None = None) -> None:
        self.name = name
        self.values = np.asarray(values) if values is not None else np.zeros((1, 1, 1), dtype=np.float32)

    def numpy(self) -> np.ndarray:
        return self.values.copy()

    def new_image_like(self, values: np.ndarray) -> "FakeAntsImage":
        return FakeAntsImage(f"{self.name}_remapped", values)


class FakeAnts:
    def __init__(
        self,
        *,
        fail_apply: bool = False,
        fail_write: bool = False,
        return_none: bool = False,
        transformed_values: np.ndarray | None = None,
    ) -> None:
        self.fail_apply = fail_apply
        self.fail_write = fail_write
        self.return_none = return_none
        self.transformed_values = transformed_values
        self.read_paths: list[str] = []
        self.apply_calls: list[dict[str, Any]] = []
        self.write_calls: list[dict[str, Any]] = []

    def image_read(self, path: str) -> FakeAntsImage:
        self.read_paths.append(path)
        return FakeAntsImage(Path(path).name)

    def apply_transforms(self, **kwargs: Any) -> FakeAntsImage | None:
        self.apply_calls.append(kwargs)
        if self.fail_apply:
            raise RuntimeError("apply failed")
        if self.return_none:
            return None
        return FakeAntsImage("transformed_labels", self.transformed_values)

    def image_write(self, image: FakeAntsImage, path: str) -> None:
        self.write_calls.append({"image": image, "path": path})
        if self.fail_write:
            raise RuntimeError("write failed")
        Path(path).write_text(f"labels:{image.name}", encoding="utf-8")


class FakeLabelRepository:
    def __init__(self, *, fail_on_save: bool = False) -> None:
        self.fail_on_save = fail_on_save
        self.status_updates: list[dict[str, Any]] = []
        self.saved_results: list[dict[str, Any]] = []

    def update_label_transformation_status(self, **update: Any) -> None:
        self.status_updates.append(update)

    def save_transformed_labels_result(self, **result: Any) -> None:
        if self.fail_on_save:
            raise RuntimeError("database unavailable")
        self.saved_results.append(result)


def make_file(tmp_path: Path, name: str, content: bytes = b"data") -> Path:
    path = tmp_path / name
    path.write_bytes(content)
    return path


def test_transform_labels_uses_inverse_transforms_and_nearest_neighbor(tmp_path: Path) -> None:
    atlas_labels_path = make_file(tmp_path, "atlas_labels.nii.gz")
    target_mri_path = make_file(tmp_path, "preprocessed_mri.nii.gz")
    inverse_transform_path = make_file(tmp_path, "affine_inverse.mat")
    fake_ants = FakeAnts()
    repository = FakeLabelRepository()
    engine = AtlasLabelTransformationEngine(
        results_root=tmp_path / "results",
        label_repository=repository,
        antspy_module=fake_ants,
    )

    result = engine.transform_labels(
        case_id="abc",
        atlas_labels_path=atlas_labels_path,
        target_mri_path=target_mri_path,
        inverse_transform_paths=[inverse_transform_path],
    )

    output_path = Path(result.transformed_labels_path)
    assert result.case_id == "abc"
    assert result.status == LABEL_TRANSFORMATION_COMPLETED_STATUS
    assert result.interpolation == LABEL_INTERPOLATOR
    assert result.transform_paths == [str(inverse_transform_path)]
    assert output_path.name == "transformed_labels.nii.gz"
    assert output_path.parent.name == "case_abc"
    assert output_path.read_text(encoding="utf-8") == "labels:transformed_labels"
    assert fake_ants.read_paths == [str(target_mri_path), str(atlas_labels_path)]
    assert fake_ants.apply_calls[0]["fixed"].name == "preprocessed_mri.nii.gz"
    assert fake_ants.apply_calls[0]["moving"].name == "atlas_labels.nii.gz"
    assert fake_ants.apply_calls[0]["transformlist"] == [str(inverse_transform_path)]
    assert fake_ants.apply_calls[0]["interpolator"] == LABEL_INTERPOLATOR
    assert repository.status_updates[0]["status"] == TRANSFORMING_LABELS_STATUS
    assert repository.saved_results[0]["status"] == LABEL_TRANSFORMATION_COMPLETED_STATUS


def test_transform_labels_accepts_multiple_inverse_transforms(tmp_path: Path) -> None:
    atlas_labels_path = make_file(tmp_path, "atlas_labels.nii.gz")
    target_mri_path = make_file(tmp_path, "preprocessed_mri.nii.gz")
    inverse_transform_paths = [
        make_file(tmp_path, "syn_inverse_warp.nii.gz"),
        make_file(tmp_path, "affine_inverse.mat"),
    ]
    fake_ants = FakeAnts()
    engine = AtlasLabelTransformationEngine(results_root=tmp_path / "results", antspy_module=fake_ants)

    result = engine.transform_labels(
        case_id="abc",
        atlas_labels_path=atlas_labels_path,
        target_mri_path=target_mri_path,
        inverse_transform_paths=inverse_transform_paths,
    )

    assert result.transform_paths == [str(path) for path in inverse_transform_paths]
    assert fake_ants.apply_calls[0]["transformlist"] == [str(path) for path in inverse_transform_paths]


def test_transform_labels_can_collapse_derived_ids_to_trusted_parents(tmp_path: Path) -> None:
    atlas_labels_path = make_file(tmp_path, "atlas_labels.nii.gz")
    target_mri_path = make_file(tmp_path, "preprocessed_mri.nii.gz")
    inverse_transform_path = make_file(tmp_path, "affine_inverse.mat")
    fake_ants = FakeAnts(
        transformed_values=np.asarray([[[0, 14, 1002, 1003]]], dtype=np.float32)
    )
    engine = AtlasLabelTransformationEngine(results_root=tmp_path / "results", antspy_module=fake_ants)

    result = engine.transform_labels(
        case_id="abc",
        atlas_labels_path=atlas_labels_path,
        target_mri_path=target_mri_path,
        inverse_transform_paths=[inverse_transform_path],
        label_id_mapping={1002: 14, 1003: 14},
        detail_level="trusted_regions_only",
    )

    written_image = fake_ants.write_calls[0]["image"]
    assert written_image.values.tolist() == [[[0.0, 14.0, 14.0, 14.0]]]
    assert result.transformation_summary["detail_level"] == "trusted_regions_only"
    assert result.transformation_summary["label_id_mapping_applied"] is True
    assert result.transformation_summary["remapped_voxel_count"] == 2


def test_transform_labels_rejects_missing_transform_paths(tmp_path: Path) -> None:
    atlas_labels_path = make_file(tmp_path, "atlas_labels.nii.gz")
    target_mri_path = make_file(tmp_path, "preprocessed_mri.nii.gz")
    engine = AtlasLabelTransformationEngine(results_root=tmp_path / "results", antspy_module=FakeAnts())

    with pytest.raises(InvalidLabelTransformationInputError):
        engine.transform_labels(
            case_id="abc",
            atlas_labels_path=atlas_labels_path,
            target_mri_path=target_mri_path,
            inverse_transform_paths=[],
        )


def test_transform_labels_rejects_missing_atlas_labels_file(tmp_path: Path) -> None:
    target_mri_path = make_file(tmp_path, "preprocessed_mri.nii.gz")
    inverse_transform_path = make_file(tmp_path, "affine_inverse.mat")
    engine = AtlasLabelTransformationEngine(results_root=tmp_path / "results", antspy_module=FakeAnts())

    with pytest.raises(InvalidLabelTransformationInputError):
        engine.transform_labels(
            case_id="abc",
            atlas_labels_path=tmp_path / "missing_labels.nii.gz",
            target_mri_path=target_mri_path,
            inverse_transform_paths=[inverse_transform_path],
        )


def test_transform_labels_rejects_unsupported_label_extension(tmp_path: Path) -> None:
    atlas_labels_path = make_file(tmp_path, "atlas_labels.zip")
    target_mri_path = make_file(tmp_path, "preprocessed_mri.nii.gz")
    inverse_transform_path = make_file(tmp_path, "affine_inverse.mat")
    engine = AtlasLabelTransformationEngine(results_root=tmp_path / "results", antspy_module=FakeAnts())

    with pytest.raises(InvalidLabelTransformationInputError):
        engine.transform_labels(
            case_id="abc",
            atlas_labels_path=atlas_labels_path,
            target_mri_path=target_mri_path,
            inverse_transform_paths=[inverse_transform_path],
        )


def test_transform_labels_rejects_unsafe_case_id(tmp_path: Path) -> None:
    atlas_labels_path = make_file(tmp_path, "atlas_labels.nii.gz")
    target_mri_path = make_file(tmp_path, "preprocessed_mri.nii.gz")
    inverse_transform_path = make_file(tmp_path, "affine_inverse.mat")
    engine = AtlasLabelTransformationEngine(results_root=tmp_path / "results", antspy_module=FakeAnts())

    with pytest.raises(InvalidLabelTransformationInputError):
        engine.transform_labels(
            case_id="../abc",
            atlas_labels_path=atlas_labels_path,
            target_mri_path=target_mri_path,
            inverse_transform_paths=[inverse_transform_path],
        )


def test_transform_labels_reports_missing_antspy_dependency(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    atlas_labels_path = make_file(tmp_path, "atlas_labels.nii.gz")
    target_mri_path = make_file(tmp_path, "preprocessed_mri.nii.gz")
    inverse_transform_path = make_file(tmp_path, "affine_inverse.mat")

    def fake_import_module(module_name: str) -> object:
        raise ModuleNotFoundError(module_name)

    monkeypatch.setattr("app.engines.label_transformation_engine.import_module", fake_import_module)
    engine = AtlasLabelTransformationEngine(results_root=tmp_path / "results")

    with pytest.raises(LabelTransformationDependencyError):
        engine.transform_labels(
            case_id="abc",
            atlas_labels_path=atlas_labels_path,
            target_mri_path=target_mri_path,
            inverse_transform_paths=[inverse_transform_path],
        )


def test_transform_labels_updates_failed_status_when_backend_fails(tmp_path: Path) -> None:
    atlas_labels_path = make_file(tmp_path, "atlas_labels.nii.gz")
    target_mri_path = make_file(tmp_path, "preprocessed_mri.nii.gz")
    inverse_transform_path = make_file(tmp_path, "affine_inverse.mat")
    repository = FakeLabelRepository()
    engine = AtlasLabelTransformationEngine(
        results_root=tmp_path / "results",
        label_repository=repository,
        antspy_module=FakeAnts(fail_apply=True),
    )

    with pytest.raises(LabelTransformationBackendError):
        engine.transform_labels(
            case_id="abc",
            atlas_labels_path=atlas_labels_path,
            target_mri_path=target_mri_path,
            inverse_transform_paths=[inverse_transform_path],
        )

    assert repository.status_updates[0]["status"] == TRANSFORMING_LABELS_STATUS
    assert repository.status_updates[-1]["status"] == LABEL_TRANSFORMATION_FAILED_STATUS
    assert not (tmp_path / "results" / "case_abc" / "transformed_labels.nii.gz").exists()


def test_transform_labels_rejects_none_backend_result(tmp_path: Path) -> None:
    atlas_labels_path = make_file(tmp_path, "atlas_labels.nii.gz")
    target_mri_path = make_file(tmp_path, "preprocessed_mri.nii.gz")
    inverse_transform_path = make_file(tmp_path, "affine_inverse.mat")
    engine = AtlasLabelTransformationEngine(
        results_root=tmp_path / "results",
        antspy_module=FakeAnts(return_none=True),
    )

    with pytest.raises(LabelTransformationBackendError):
        engine.transform_labels(
            case_id="abc",
            atlas_labels_path=atlas_labels_path,
            target_mri_path=target_mri_path,
            inverse_transform_paths=[inverse_transform_path],
        )


def test_transform_labels_cleans_output_when_repository_save_fails(tmp_path: Path) -> None:
    atlas_labels_path = make_file(tmp_path, "atlas_labels.nii.gz")
    target_mri_path = make_file(tmp_path, "preprocessed_mri.nii.gz")
    inverse_transform_path = make_file(tmp_path, "affine_inverse.mat")
    engine = AtlasLabelTransformationEngine(
        results_root=tmp_path / "results",
        label_repository=FakeLabelRepository(fail_on_save=True),
        antspy_module=FakeAnts(),
    )

    with pytest.raises(RuntimeError):
        engine.transform_labels(
            case_id="abc",
            atlas_labels_path=atlas_labels_path,
            target_mri_path=target_mri_path,
            inverse_transform_paths=[inverse_transform_path],
        )

    assert not (tmp_path / "results" / "case_abc" / "transformed_labels.nii.gz").exists()
