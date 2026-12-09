from __future__ import annotations

from typing import Any

import pytest

from app.engines.metadata_validation_engine import (
    MetadataValidationEngine,
    MetadataValidationError,
    VALIDATED_STATUS,
    VALIDATION_FAILED_STATUS,
)
from app.engines.nifti_reader_engine import NiftiMetadataResult


class FakeValidationRepository:
    def __init__(self) -> None:
        self.saved_reports: list[dict[str, Any]] = []

    def save_validation_report(self, **report: Any) -> None:
        self.saved_reports.append(report)


def make_metadata_result(
    *,
    dimensions: tuple[int, ...] = (160, 200, 120),
    spacing: tuple[float, ...] = (0.032, 0.032, 0.032),
    affine_matrix: list[list[float]] | None = None,
    orientation: tuple[str, ...] = ("R", "A", "S"),
    file_size_bytes: int = 1024,
    qform_code: int | None = 1,
    sform_code: int | None = 2,
    voxel_units: str | None = "mm",
) -> NiftiMetadataResult:
    matrix = affine_matrix or [
        [0.032, 0.0, 0.0, -2.56],
        [0.0, 0.032, 0.0, -3.2],
        [0.0, 0.0, 0.032, -1.92],
        [0.0, 0.0, 0.0, 1.0],
    ]
    metadata = {
        "voxel_units": voxel_units,
        "time_units": "sec",
        "data_dtype": "float32",
        "qform_code": qform_code,
        "sform_code": sform_code,
        "intent_code": 0,
        "descrip": "test MRI",
    }

    return NiftiMetadataResult(
        file_path="storage/uploads/case_abc/original.nii.gz",
        file_name="original.nii.gz",
        file_size_bytes=file_size_bytes,
        metadata=metadata,
        dimensions=dimensions,
        spacing=spacing,
        affine_matrix=matrix,
        orientation=orientation,
    )


def test_validate_accepts_usable_3d_nifti_metadata() -> None:
    result = MetadataValidationEngine().validate(make_metadata_result())

    assert result.valid is True
    assert result.status == VALIDATED_STATUS
    assert result.errors == []
    assert result.metadata_summary["dimensions"] == [160, 200, 120]
    assert result.metadata_summary["spacing"] == [0.032, 0.032, 0.032]


def test_validate_saves_status_when_repository_is_provided() -> None:
    repository = FakeValidationRepository()
    engine = MetadataValidationEngine(validation_repository=repository)

    result = engine.validate(make_metadata_result(), case_id="abc")

    assert result.status == VALIDATED_STATUS
    assert repository.saved_reports[0]["case_id"] == "abc"
    assert repository.saved_reports[0]["status"] == VALIDATED_STATUS
    assert repository.saved_reports[0]["validation_report"]["valid"] is True


def test_validate_requires_case_id_when_saving_to_repository() -> None:
    repository = FakeValidationRepository()
    engine = MetadataValidationEngine(validation_repository=repository)

    with pytest.raises(MetadataValidationError):
        engine.validate(make_metadata_result())


def test_validate_rejects_non_3d_volume() -> None:
    result = MetadataValidationEngine().validate(make_metadata_result(dimensions=(160, 200, 120, 2)))

    assert result.valid is False
    assert result.status == VALIDATION_FAILED_STATUS
    assert "must be a 3D volume" in result.errors[0]


def test_validate_rejects_invalid_dimensions() -> None:
    result = MetadataValidationEngine().validate(make_metadata_result(dimensions=(160, 0, 120)))

    assert result.valid is False
    assert "dimensions must all be positive" in result.errors[0]


def test_validate_warns_about_very_small_dimensions() -> None:
    result = MetadataValidationEngine().validate(make_metadata_result(dimensions=(160, 7, 120)))

    assert result.valid is True
    assert any("very small" in warning for warning in result.warnings)


def test_validate_rejects_missing_spacing() -> None:
    result = MetadataValidationEngine().validate(make_metadata_result(spacing=(0.032, 0.032)))

    assert result.valid is False
    assert "spacing must contain at least three" in result.errors[0]


def test_validate_rejects_non_positive_spacing() -> None:
    result = MetadataValidationEngine().validate(make_metadata_result(spacing=(0.032, -1.0, 0.032)))

    assert result.valid is False
    assert "spacing values must be positive finite" in result.errors[0]


def test_validate_warns_about_highly_anisotropic_spacing() -> None:
    result = MetadataValidationEngine().validate(make_metadata_result(spacing=(0.032, 0.032, 1.0)))

    assert result.valid is True
    assert any("anisotropic" in warning for warning in result.warnings)


def test_validate_warns_about_thick_low_slice_mri_for_fine_atlas_registration() -> None:
    result = MetadataValidationEngine().validate(
        make_metadata_result(
            dimensions=(180, 180, 35),
            spacing=(0.1, 0.1, 0.4),
        )
    )

    assert result.valid is True
    assert any("Fine subregions are low-confidence" in warning for warning in result.warnings)
    assert any("35 slices at 0.4 mm" in warning for warning in result.warnings)


def test_validate_rejects_non_4_by_4_affine() -> None:
    result = MetadataValidationEngine().validate(
        make_metadata_result(affine_matrix=[[1.0, 0.0], [0.0, 1.0]])
    )

    assert result.valid is False
    assert "affine matrix must be 4x4" in result.errors[0]


def test_validate_rejects_singular_affine() -> None:
    result = MetadataValidationEngine().validate(
        make_metadata_result(
            affine_matrix=[
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
    )

    assert result.valid is False
    assert "affine matrix is singular" in result.errors[0]


def test_validate_rejects_unknown_orientation() -> None:
    result = MetadataValidationEngine().validate(make_metadata_result(orientation=("R", "Unknown", "S")))

    assert result.valid is False
    assert "orientation could not be fully determined" in result.errors[0]


def test_validate_warns_about_missing_header_codes_and_units() -> None:
    result = MetadataValidationEngine().validate(
        make_metadata_result(qform_code=0, sform_code=0, voxel_units=None)
    )

    assert result.valid is True
    assert any("qform and sform" in warning for warning in result.warnings)
    assert any("voxel units are missing" in warning for warning in result.warnings)
