from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol

from app.engines.nifti_reader_engine import NiftiMetadataResult


VALIDATED_STATUS = "Validated"
VALIDATION_FAILED_STATUS = "Validation Failed"


class MetadataValidationError(Exception):
    """Base error raised by the metadata validation engine."""


class CaseValidationRepository(Protocol):
    """Database boundary used by Engine 3 to persist validation status."""

    def save_validation_report(
        self,
        *,
        case_id: str,
        status: str,
        validation_report: dict[str, Any],
        metadata_summary: dict[str, Any],
    ) -> None:
        ...


class NiftiContentValidator(Protocol):
    def validate(self, nifti_path: str) -> Any:
        ...


@dataclass(frozen=True)
class MetadataValidationResult:
    """Engine 3 output returned to the API layer."""

    valid: bool
    status: str
    errors: list[str]
    warnings: list[str]
    metadata_summary: dict[str, Any]


class MetadataValidationEngine:
    """
    Checks whether Engine 2 metadata is usable before registration.

    Receives:
        NiftiMetadataResult from Engine 2.

    Returns:
        MetadataValidationResult with valid/invalid status, warnings, errors,
        and a database-safe metadata summary. Full voxel arrays are never stored.
    """

    def __init__(
        self,
        *,
        validation_repository: CaseValidationRepository | None = None,
        content_validator: NiftiContentValidator | None = None,
        suspicious_min_dimension: int = 8,
        suspicious_spacing_anisotropy_ratio: float = 10.0,
        low_confidence_min_thick_axis_slices: int = 50,
        low_confidence_thick_slice_spacing_mm: float = 0.25,
        low_confidence_spacing_anisotropy_ratio: float = 3.0,
    ) -> None:
        self.validation_repository = validation_repository
        self.content_validator = content_validator
        self.suspicious_min_dimension = suspicious_min_dimension
        self.suspicious_spacing_anisotropy_ratio = suspicious_spacing_anisotropy_ratio
        self.low_confidence_min_thick_axis_slices = low_confidence_min_thick_axis_slices
        self.low_confidence_thick_slice_spacing_mm = low_confidence_thick_slice_spacing_mm
        self.low_confidence_spacing_anisotropy_ratio = low_confidence_spacing_anisotropy_ratio

        if self.suspicious_min_dimension <= 0:
            raise ValueError("suspicious_min_dimension must be greater than zero")
        if self.suspicious_spacing_anisotropy_ratio < 1:
            raise ValueError("suspicious_spacing_anisotropy_ratio must be at least 1")
        if self.low_confidence_min_thick_axis_slices <= 0:
            raise ValueError("low_confidence_min_thick_axis_slices must be greater than zero")
        if self.low_confidence_thick_slice_spacing_mm <= 0:
            raise ValueError("low_confidence_thick_slice_spacing_mm must be greater than zero")
        if self.low_confidence_spacing_anisotropy_ratio < 1:
            raise ValueError("low_confidence_spacing_anisotropy_ratio must be at least 1")

    def validate(
        self,
        metadata_result: NiftiMetadataResult,
        *,
        case_id: str | None = None,
    ) -> MetadataValidationResult:
        errors: list[str] = []
        warnings: list[str] = []

        self._validate_file_metadata(metadata_result, errors)
        self._validate_dimensions(metadata_result.dimensions, errors, warnings)
        self._validate_spacing(metadata_result.spacing, errors, warnings)
        self._warn_about_low_confidence_resolution(
            metadata_result.dimensions,
            metadata_result.spacing,
            warnings,
        )
        self._validate_affine(metadata_result.affine_matrix, errors, warnings)
        self._validate_orientation(metadata_result.orientation, errors, warnings)
        self._validate_header_hints(metadata_result.metadata, warnings)
        content_summary = None
        if self.content_validator is not None:
            content_result = self.content_validator.validate(metadata_result.file_path)
            errors.extend(content_result.errors)
            warnings.extend(content_result.warnings)
            content_summary = content_result.summary

        valid = not errors
        status = VALIDATED_STATUS if valid else VALIDATION_FAILED_STATUS
        metadata_summary = self._build_metadata_summary(metadata_result)
        if content_summary is not None:
            metadata_summary["voxel_content"] = content_summary
        result = MetadataValidationResult(
            valid=valid,
            status=status,
            errors=errors,
            warnings=warnings,
            metadata_summary=metadata_summary,
        )

        if self.validation_repository is not None:
            if case_id is None:
                raise MetadataValidationError("case_id is required when saving validation status")

            self.validation_repository.save_validation_report(
                case_id=case_id,
                status=result.status,
                validation_report={
                    "valid": result.valid,
                    "errors": result.errors,
                    "warnings": result.warnings,
                },
                metadata_summary=result.metadata_summary,
            )

        return result

    def _validate_file_metadata(self, metadata_result: NiftiMetadataResult, errors: list[str]) -> None:
        if not metadata_result.file_path:
            errors.append("NIfTI file path is missing")
        if not metadata_result.file_name:
            errors.append("NIfTI file name is missing")
        if metadata_result.file_size_bytes <= 0:
            errors.append("NIfTI file is empty")

    def _validate_dimensions(
        self,
        dimensions: tuple[int, ...],
        errors: list[str],
        warnings: list[str],
    ) -> None:
        if len(dimensions) != 3:
            errors.append(f"NIfTI image must be a 3D volume; found {len(dimensions)} dimensions")
            return

        invalid_dimensions = [dimension for dimension in dimensions if dimension <= 0]
        if invalid_dimensions:
            errors.append("NIfTI dimensions must all be positive integers")
            return

        if min(dimensions) < self.suspicious_min_dimension:
            warnings.append(
                "NIfTI dimensions are very small for a 3D mouse brain MRI; verify the upload"
            )

    def _validate_spacing(
        self,
        spacing: tuple[float, ...],
        errors: list[str],
        warnings: list[str],
    ) -> None:
        if len(spacing) < 3:
            errors.append("NIfTI voxel spacing must contain at least three spatial values")
            return

        spatial_spacing = spacing[:3]
        invalid_spacing = [
            value for value in spatial_spacing if not math.isfinite(value) or value <= 0
        ]
        if invalid_spacing:
            errors.append("NIfTI voxel spacing values must be positive finite numbers")
            return

        largest_spacing = max(spatial_spacing)
        smallest_spacing = min(spatial_spacing)
        if largest_spacing / smallest_spacing > self.suspicious_spacing_anisotropy_ratio:
            warnings.append(
                "NIfTI voxel spacing is highly anisotropic; registration quality may be affected"
            )

    def _warn_about_low_confidence_resolution(
        self,
        dimensions: tuple[int, ...],
        spacing: tuple[float, ...],
        warnings: list[str],
    ) -> None:
        if len(dimensions) != 3 or len(spacing) < 3:
            return

        spatial_spacing = spacing[:3]
        if any(not math.isfinite(value) or value <= 0 for value in spatial_spacing):
            return
        if any(dimension <= 0 for dimension in dimensions):
            return

        largest_spacing = max(spatial_spacing)
        smallest_spacing = min(spatial_spacing)
        thick_axis_index = spatial_spacing.index(largest_spacing)
        thick_axis_slices = dimensions[thick_axis_index]
        anisotropy_ratio = largest_spacing / smallest_spacing
        spacing_text = " x ".join(f"{value:.3g}" for value in spatial_spacing)

        if (
            largest_spacing >= self.low_confidence_thick_slice_spacing_mm
            and anisotropy_ratio >= self.low_confidence_spacing_anisotropy_ratio
        ):
            warnings.append(
                "NIfTI voxel spacing is thick/anisotropic for 3D atlas registration "
                f"({spacing_text} mm). Fine subregions are low-confidence; use macro-regions only "
                "or provide higher-resolution near-isotropic T2 MRI."
            )

        if (
            largest_spacing >= self.low_confidence_thick_slice_spacing_mm
            and thick_axis_slices <= self.low_confidence_min_thick_axis_slices
        ):
            warnings.append(
                "NIfTI has limited slices through the thick axis "
                f"({thick_axis_slices} slices at {largest_spacing:.3g} mm). "
                "3D atlas registration should be treated as low-confidence."
            )

    def _validate_affine(
        self,
        affine_matrix: list[list[float]],
        errors: list[str],
        warnings: list[str],
    ) -> None:
        if len(affine_matrix) != 4 or any(len(row) != 4 for row in affine_matrix):
            errors.append("NIfTI affine matrix must be 4x4")
            return

        if any(not math.isfinite(value) for row in affine_matrix for value in row):
            errors.append("NIfTI affine matrix contains non-finite values")
            return

        spatial_determinant = self._determinant_3x3([row[:3] for row in affine_matrix[:3]])
        if math.isclose(spatial_determinant, 0.0, abs_tol=1e-12):
            errors.append("NIfTI affine matrix is singular and cannot map voxel to physical space")
            return

        if affine_matrix[3] != [0.0, 0.0, 0.0, 1.0]:
            warnings.append("NIfTI affine last row is unusual; verify coordinate mapping")

    def _validate_orientation(
        self,
        orientation: tuple[str, ...],
        errors: list[str],
        warnings: list[str],
    ) -> None:
        if len(orientation) != 3:
            errors.append("NIfTI orientation must describe three spatial axes")
            return

        if any(axis == "Unknown" or not axis for axis in orientation):
            errors.append("NIfTI orientation could not be fully determined from affine metadata")
            return

        expected_axis_codes = {"L", "R", "P", "A", "I", "S"}
        unexpected_axis_codes = [axis for axis in orientation if axis not in expected_axis_codes]
        if unexpected_axis_codes:
            warnings.append("NIfTI orientation contains unexpected axis codes")

    def _validate_header_hints(self, metadata: dict[str, Any], warnings: list[str]) -> None:
        qform_code = metadata.get("qform_code")
        sform_code = metadata.get("sform_code")

        if qform_code in (None, 0) and sform_code in (None, 0):
            warnings.append("NIfTI qform and sform codes are missing or unset")
        if not metadata.get("voxel_units"):
            warnings.append("NIfTI voxel units are missing")

    def _build_metadata_summary(self, metadata_result: NiftiMetadataResult) -> dict[str, Any]:
        source_metadata = metadata_result.metadata

        return {
            "file_path": metadata_result.file_path,
            "file_name": metadata_result.file_name,
            "file_size_bytes": metadata_result.file_size_bytes,
            "dimensions": list(metadata_result.dimensions),
            "spacing": list(metadata_result.spacing),
            "affine_matrix": metadata_result.affine_matrix,
            "orientation": list(metadata_result.orientation),
            "dimension_count": len(metadata_result.dimensions),
            "voxel_units": source_metadata.get("voxel_units"),
            "time_units": source_metadata.get("time_units"),
            "data_dtype": source_metadata.get("data_dtype"),
            "qform_code": source_metadata.get("qform_code"),
            "sform_code": source_metadata.get("sform_code"),
            "intent_code": source_metadata.get("intent_code"),
            "descrip": source_metadata.get("descrip"),
        }

    def _determinant_3x3(self, matrix: list[list[float]]) -> float:
        return (
            matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
            - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
            + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0])
        )
