from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.engines.atlas_loader_engine import AtlasSubjectRecord
from app.engines.multi_atlas_fusion_engine import (
    FUSION_METHOD,
    FUSING_LABELS_STATUS,
    InvalidMultiAtlasFusionInputError,
    MultiAtlasFusionOptions,
    MultiAtlasFusionQualityError,
    MultiAtlasRegistrationFusionEngine,
    PRIMARY_SINGLE_ATLAS_METHOD,
)
from app.engines.nifti_reader_engine import NiftiMetadataResult
from app.engines.registration_engine import REGISTERING_STATUS, RegistrationOptions


class FakeAntsImage:
    def __init__(self, name: str) -> None:
        self.name = name


class FakeAnts:
    def __init__(self) -> None:
        self.read_paths: list[str] = []
        self.registration_calls: list[dict[str, Any]] = []
        self.apply_calls: list[dict[str, Any]] = []
        self.write_calls: list[dict[str, Any]] = []

    def image_read(self, path: str) -> FakeAntsImage:
        self.read_paths.append(path)
        return FakeAntsImage(Path(path).name)

    def registration(self, **kwargs: Any) -> dict[str, Any]:
        self.registration_calls.append(kwargs)
        output_prefix = Path(kwargs["outprefix"])
        forward_path = Path(f"{output_prefix}0GenericAffine.mat")
        inverse_path = Path(f"{output_prefix}0GenericInverse.mat")
        forward_path.write_text("forward", encoding="utf-8")
        inverse_path.write_text("inverse", encoding="utf-8")
        return {
            "warpedmovout": FakeAntsImage(f"{kwargs['type_of_transform']}_warped"),
            "fwdtransforms": [str(forward_path)],
            "invtransforms": [str(inverse_path)],
        }

    def apply_transforms(self, **kwargs: Any) -> FakeAntsImage:
        self.apply_calls.append(kwargs)
        return FakeAntsImage("warped_labels")

    def image_write(self, image: FakeAntsImage, path: str) -> None:
        self.write_calls.append({"image": image, "path": path})
        Path(path).write_text(image.name, encoding="utf-8")

    def image_similarity(self, fixed_image: FakeAntsImage, moving_image: FakeAntsImage, metric_type: str) -> float:
        return 0.5


class FakeSitkImage:
    def __init__(self, name: str) -> None:
        self.name = name

    def GetSize(self) -> tuple[int, int, int]:
        return (4, 4, 4)

    def GetSpacing(self) -> tuple[float, float, float]:
        return (0.1, 0.1, 0.1)

    def GetOrigin(self) -> tuple[float, float, float]:
        return (0.0, 0.0, 0.0)

    def GetDirection(self) -> tuple[float, ...]:
        return (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)


class FakeSimpleITK:
    sitkUInt16 = 16

    def __init__(self) -> None:
        self.read_paths: list[str] = []
        self.staple_calls: list[dict[str, Any]] = []
        self.write_calls: list[dict[str, Any]] = []

    def ReadImage(self, path: str) -> FakeSitkImage:
        self.read_paths.append(path)
        return FakeSitkImage(Path(path).name)

    def Cast(self, image: FakeSitkImage, _pixel_id: int) -> FakeSitkImage:
        return image

    def MultiLabelSTAPLE(
        self,
        images: list[FakeSitkImage],
        label_for_undecided_pixels: int,
        termination_update_threshold: float,
        maximum_number_of_iterations: int,
    ) -> FakeSitkImage:
        self.staple_calls.append(
            {
                "count": len(images),
                "label_for_undecided_pixels": label_for_undecided_pixels,
                "termination_update_threshold": termination_update_threshold,
                "maximum_number_of_iterations": maximum_number_of_iterations,
            }
        )
        return FakeSitkImage("fused")

    def WriteImage(self, image: FakeSitkImage, path: str, _use_compression: bool) -> None:
        self.write_calls.append({"image": image, "path": path})
        Path(path).write_text(f"fused:{image.name}", encoding="utf-8")

    def GetArrayViewFromImage(self, _image: FakeSitkImage) -> np.ndarray:
        return np.array([[[0, 1], [2, 2]]], dtype=np.uint16)


class LowAgreementSimpleITK(FakeSimpleITK):
    def GetArrayViewFromImage(self, image: FakeSitkImage) -> np.ndarray:
        if image.name == "fused":
            return np.array([[[1, 1], [1, 1]]], dtype=np.uint16)
        if image.name == "brain_mask.nii.gz":
            return np.array([[[1, 1], [1, 1]]], dtype=np.uint16)
        if image.name.startswith("transformed_labels"):
            return np.array([[[2, 2], [2, 2]]], dtype=np.uint16)
        return np.array([[[0, 0], [0, 0]]], dtype=np.uint16)


class FakeRepository:
    def __init__(self, *, fail_label_save: bool = False) -> None:
        self.fail_label_save = fail_label_save
        self.registration_status_updates: list[dict[str, Any]] = []
        self.label_status_updates: list[dict[str, Any]] = []
        self.saved_registration_results: list[dict[str, Any]] = []
        self.saved_label_results: list[dict[str, Any]] = []

    def update_registration_status(self, **update: Any) -> None:
        self.registration_status_updates.append(update)

    def save_registration_result(self, **result: Any) -> None:
        self.saved_registration_results.append(result)

    def update_label_transformation_status(self, **update: Any) -> None:
        self.label_status_updates.append(update)

    def save_transformed_labels_result(self, **result: Any) -> None:
        if self.fail_label_save:
            raise RuntimeError("database unavailable")
        self.saved_label_results.append(result)


def make_metadata(file_path: str) -> NiftiMetadataResult:
    return NiftiMetadataResult(
        file_path=file_path,
        file_name=Path(file_path).name,
        file_size_bytes=16,
        metadata={},
        dimensions=(4, 4, 4),
        spacing=(0.1, 0.1, 0.1),
        affine_matrix=[
            [0.1, 0.0, 0.0, 0.0],
            [0.0, 0.1, 0.0, 0.0],
            [0.0, 0.0, 0.1, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        orientation=("R", "A", "S"),
    )


def make_subjects(tmp_path: Path, subject_ids: list[str]) -> tuple[AtlasSubjectRecord, ...]:
    subjects: list[AtlasSubjectRecord] = []
    for subject_id in subject_ids:
        reference_path = tmp_path / f"C57_{subject_id}_invivo.nii"
        labels_path = tmp_path / f"Atlas_{subject_id}_invivo.nii"
        reference_path.write_bytes(b"mri")
        labels_path.write_bytes(b"labels")
        subjects.append(
            AtlasSubjectRecord(
                subject_id=subject_id,
                reference_mri_path=str(reference_path),
                atlas_labels_path=str(labels_path),
                reference_metadata=make_metadata(str(reference_path)),
                label_metadata=make_metadata(str(labels_path)),
            )
        )
    return tuple(subjects)


def test_multi_atlas_registers_each_subject_and_writes_one_fused_result(tmp_path: Path) -> None:
    target_path = tmp_path / "preprocessed_mri.nii.gz"
    moving_mask_path = tmp_path / "brain_mask.nii.gz"
    target_path.write_bytes(b"target")
    moving_mask_path.write_bytes(b"mask")
    subjects = make_subjects(tmp_path, ["ab1", "Xe2", "yj1"])
    fake_ants = FakeAnts()
    fake_sitk = FakeSimpleITK()
    repository = FakeRepository()
    engine = MultiAtlasRegistrationFusionEngine(
        results_root=tmp_path / "results",
        registration_repository=repository,
        label_repository=repository,
        antspy_module=fake_ants,
        simpleitk_module=fake_sitk,
    )

    result = engine.register_and_fuse(
        case_id="case123",
        preprocessed_mri_path=target_path,
        moving_mask_path=moving_mask_path,
        atlas_subjects=subjects,
        registration_options=RegistrationOptions(include_deformable=True),
        fusion_options=MultiAtlasFusionOptions(minimum_atlas_count=3, primary_subject_id="Xe2"),
    )

    final_path = Path(result.transformed_labels_path)
    assert result.fusion_method == FUSION_METHOD
    assert result.atlas_count == 3
    assert result.representative_subject_id == "Xe2"
    assert final_path.name == "transformed_labels.nii.gz"
    assert final_path.parent.name == "case_case123"
    assert final_path.read_text(encoding="utf-8") == "fused:fused"
    assert len(fake_ants.registration_calls) == 9
    assert len(fake_ants.apply_calls) == 3
    assert all(call["interpolator"] == "nearestNeighbor" for call in fake_ants.apply_calls)
    assert fake_sitk.staple_calls == [
        {
            "count": 3,
            "label_for_undecided_pixels": 0,
            "termination_update_threshold": 1e-05,
            "maximum_number_of_iterations": 100,
        }
    ]
    assert repository.registration_status_updates[0]["status"] == REGISTERING_STATUS
    assert repository.label_status_updates[0]["status"] == FUSING_LABELS_STATUS
    assert repository.saved_registration_results[0]["registration_summary"]["mode"] == "multi_atlas"
    assert repository.saved_registration_results[0]["registered_mri_path"] == result.representative_registered_mri_path
    assert repository.saved_label_results[0]["transformed_labels_path"] == str(final_path)
    assert repository.saved_label_results[0]["transformation_summary"]["label_ids"] == [0, 1, 2]
    assert repository.saved_label_results[0]["transformation_summary"]["final_label_method"] == FUSION_METHOD


def test_multi_atlas_rejects_too_few_subjects(tmp_path: Path) -> None:
    target_path = tmp_path / "preprocessed_mri.nii.gz"
    target_path.write_bytes(b"target")
    subjects = make_subjects(tmp_path, ["Xe2"])
    engine = MultiAtlasRegistrationFusionEngine(
        results_root=tmp_path / "results",
        antspy_module=FakeAnts(),
        simpleitk_module=FakeSimpleITK(),
    )

    with pytest.raises(InvalidMultiAtlasFusionInputError):
        engine.register_and_fuse(
            case_id="case123",
            preprocessed_mri_path=target_path,
            atlas_subjects=subjects,
            fusion_options=MultiAtlasFusionOptions(minimum_atlas_count=2),
        )


def test_multi_atlas_cleans_final_output_when_label_save_fails(tmp_path: Path) -> None:
    target_path = tmp_path / "preprocessed_mri.nii.gz"
    moving_mask_path = tmp_path / "brain_mask.nii.gz"
    target_path.write_bytes(b"target")
    moving_mask_path.write_bytes(b"mask")
    subjects = make_subjects(tmp_path, ["ab1", "Xe2"])
    repository = FakeRepository(fail_label_save=True)
    engine = MultiAtlasRegistrationFusionEngine(
        results_root=tmp_path / "results",
        registration_repository=repository,
        label_repository=repository,
        antspy_module=FakeAnts(),
        simpleitk_module=FakeSimpleITK(),
    )

    with pytest.raises(RuntimeError):
        engine.register_and_fuse(
            case_id="case123",
            preprocessed_mri_path=target_path,
            moving_mask_path=moving_mask_path,
            atlas_subjects=subjects,
            fusion_options=MultiAtlasFusionOptions(minimum_atlas_count=2),
        )

    assert not (tmp_path / "results" / "case_case123" / "transformed_labels.nii.gz").exists()


def test_multi_atlas_falls_back_to_primary_when_fusion_quality_is_low(tmp_path: Path) -> None:
    target_path = tmp_path / "preprocessed_mri.nii.gz"
    moving_mask_path = tmp_path / "brain_mask.nii.gz"
    target_path.write_bytes(b"target")
    moving_mask_path.write_bytes(b"mask")
    subjects = make_subjects(tmp_path, ["ab1", "Xe2", "yj1"])
    repository = FakeRepository()
    engine = MultiAtlasRegistrationFusionEngine(
        results_root=tmp_path / "results",
        registration_repository=repository,
        label_repository=repository,
        antspy_module=FakeAnts(),
        simpleitk_module=LowAgreementSimpleITK(),
    )

    result = engine.register_and_fuse(
        case_id="case123",
        preprocessed_mri_path=target_path,
        moving_mask_path=moving_mask_path,
        atlas_subjects=subjects,
        fusion_options=MultiAtlasFusionOptions(minimum_atlas_count=3, primary_subject_id="Xe2"),
    )

    final_path = Path(result.transformed_labels_path)
    assert result.fusion_method == PRIMARY_SINGLE_ATLAS_METHOD
    assert final_path.exists()
    assert final_path.read_text(encoding="utf-8") == "fused:transformed_labels.nii.gz"
    summary = repository.saved_label_results[0]["transformation_summary"]
    assert summary["final_label_method"] == PRIMARY_SINGLE_ATLAS_METHOD
    assert summary["final_primary_subject_id"] == "Xe2"
    assert summary["quality_control"]["passed"] is False
    assert summary["quality_control"]["failure_reasons"]


def test_multi_atlas_can_block_low_quality_fusion_when_fallback_is_disabled(tmp_path: Path) -> None:
    target_path = tmp_path / "preprocessed_mri.nii.gz"
    moving_mask_path = tmp_path / "brain_mask.nii.gz"
    target_path.write_bytes(b"target")
    moving_mask_path.write_bytes(b"mask")
    subjects = make_subjects(tmp_path, ["ab1", "Xe2", "yj1"])
    repository = FakeRepository()
    engine = MultiAtlasRegistrationFusionEngine(
        results_root=tmp_path / "results",
        registration_repository=repository,
        label_repository=repository,
        antspy_module=FakeAnts(),
        simpleitk_module=LowAgreementSimpleITK(),
    )

    with pytest.raises(MultiAtlasFusionQualityError):
        engine.register_and_fuse(
            case_id="case123",
            preprocessed_mri_path=target_path,
            moving_mask_path=moving_mask_path,
            atlas_subjects=subjects,
            fusion_options=MultiAtlasFusionOptions(minimum_atlas_count=3, fallback_to_primary_atlas=False),
        )

    assert not (tmp_path / "results" / "case_case123" / "transformed_labels.nii.gz").exists()
    assert repository.saved_label_results == []
