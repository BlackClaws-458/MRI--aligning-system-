from __future__ import annotations

import re
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np

from app.engines.atlas_loader_engine import AtlasSubjectRecord
from app.engines.label_transformation_engine import (
    LABEL_INTERPOLATOR,
    LABEL_TRANSFORMATION_COMPLETED_STATUS,
    LABEL_TRANSFORMATION_FAILED_STATUS,
    AtlasLabelTransformationEngine,
    CaseLabelTransformationRepository,
    LabelTransformationDependencyError,
    LabelTransformationError,
    LabelTransformationResult,
)
from app.engines.registration_engine import (
    REGISTRATION_COMPLETED_STATUS,
    REGISTRATION_FAILED_STATUS,
    REGISTERING_STATUS,
    CaseRegistrationRepository,
    RegistrationEngine,
    RegistrationOptions,
    RegistrationResult,
)


FUSION_METHOD = "MultiLabelSTAPLE"
PRIMARY_SINGLE_ATLAS_METHOD = "PrimarySingleAtlas"
FUSING_LABELS_STATUS = "Fusing Multi-Atlas Labels"
ALLOWED_NIFTI_EXTENSIONS = (".nii", ".nii.gz")


class MultiAtlasFusionError(LabelTransformationError):
    """Base error raised by the multi-atlas registration/fusion engine."""


class MultiAtlasFusionDependencyError(LabelTransformationDependencyError, MultiAtlasFusionError):
    """Raised when SimpleITK is not available for STAPLE fusion."""


class InvalidMultiAtlasFusionInputError(MultiAtlasFusionError):
    """Raised when multi-atlas fusion receives invalid paths or atlas subjects."""


class MultiAtlasFusionBackendError(MultiAtlasFusionError):
    """Raised when registration, label warping, or STAPLE fusion fails."""


class MultiAtlasFusionQualityError(MultiAtlasFusionBackendError):
    """Raised when fused labels fail automatic multi-atlas quality gates."""


@dataclass(frozen=True)
class MultiAtlasFusionOptions:
    """Controls final label estimation from multiple transformed atlas labels."""

    minimum_atlas_count: int = 2
    primary_subject_id: str = "Xe2"
    label_for_undecided_pixels: int = 0
    termination_update_threshold: float = 1e-5
    maximum_number_of_iterations: int = 100
    geometry_tolerance: float = 1e-5
    fail_on_low_quality: bool = True
    fallback_to_primary_atlas: bool = True
    minimum_mean_foreground_agreement: float = 0.45
    minimum_majority_agreement_fraction: float = 0.25
    minimum_label_brain_mask_dice: float = 0.70


@dataclass(frozen=True)
class MultiAtlasSubjectResult:
    """Internal result for one atlas subject."""

    subject_id: str
    registration: RegistrationResult
    label_transformation: LabelTransformationResult


@dataclass(frozen=True)
class MultiAtlasFusionResult:
    """One public result produced from many internal atlas registrations."""

    case_id: str
    transformed_labels_path: str
    representative_registered_mri_path: str
    atlas_count: int
    representative_subject_id: str
    fusion_method: str
    status: str
    registration_summary: dict[str, Any]
    transformation_summary: dict[str, Any]


class MultiAtlasRegistrationFusionEngine:
    """
    Registers every labelled atlas subject to the uploaded MRI, then fuses labels.

    The 11 registrations and 11 warped label maps remain internal provenance. The
    case database receives one representative registered MRI path and one final
    fused transformed_labels.nii.gz path.
    """

    def __init__(
        self,
        *,
        results_root: str | Path,
        registration_repository: CaseRegistrationRepository | None = None,
        label_repository: CaseLabelTransformationRepository | None = None,
        antspy_module: Any | None = None,
        simpleitk_module: Any | None = None,
    ) -> None:
        self.results_root = Path(results_root)
        self.registration_repository = registration_repository
        self.label_repository = label_repository
        self._antspy_module = antspy_module
        self._simpleitk_module = simpleitk_module

    def register_and_fuse(
        self,
        *,
        case_id: str,
        preprocessed_mri_path: str | Path,
        atlas_subjects: tuple[AtlasSubjectRecord, ...] | list[AtlasSubjectRecord],
        moving_mask_path: str | Path | None = None,
        registration_options: RegistrationOptions | None = None,
        fusion_options: MultiAtlasFusionOptions | None = None,
    ) -> MultiAtlasFusionResult:
        clean_case_id = self._validated_case_id(case_id)
        target_path = self._validated_nifti_path(preprocessed_mri_path, "preprocessed MRI")
        clean_moving_mask_path = self._optional_nifti_path(moving_mask_path, "moving mask")
        active_registration_options = registration_options or RegistrationOptions()
        active_fusion_options = fusion_options or MultiAtlasFusionOptions()
        subjects = self._validated_subjects(atlas_subjects, active_fusion_options.minimum_atlas_count)

        case_results_dir = self.results_root / f"case_{clean_case_id}"
        output_path = case_results_dir / "transformed_labels.nii.gz"
        temporary_output_path = case_results_dir / ".transformed_labels.writing.nii.gz"
        case_results_dir_existed = case_results_dir.exists()
        output_path_existed = output_path.exists()
        output_path_written = False
        stage = "registration"

        self._update_registration_status(clean_case_id, REGISTERING_STATUS)

        try:
            case_results_dir.mkdir(parents=True, exist_ok=True)
            subject_results = self._register_and_transform_subjects(
                case_id=clean_case_id,
                target_path=target_path,
                moving_mask_path=clean_moving_mask_path,
                atlas_subjects=subjects,
                registration_options=active_registration_options,
            )
            representative = self._representative_subject_result(
                subject_results,
                active_fusion_options.primary_subject_id,
            )
            registration_summary = self._build_registration_summary(
                subject_results=subject_results,
                representative=representative,
                registration_options=active_registration_options,
            )
            self._save_registration_result(clean_case_id, representative, registration_summary)

            stage = "label_fusion"
            self._update_label_status(clean_case_id, FUSING_LABELS_STATUS)
            fused_label_image, quality_summary = self._fuse_labels(
                label_paths=[
                    result.label_transformation.transformed_labels_path
                    for result in subject_results
                ],
                brain_mask_path=clean_moving_mask_path,
                options=active_fusion_options,
            )
            quality_passed = self._enforce_quality_gates(quality_summary, active_fusion_options)
            final_method = FUSION_METHOD
            final_subject_id: str | None = None
            if quality_passed:
                final_label_image = fused_label_image
            elif active_fusion_options.fallback_to_primary_atlas:
                final_label_image = self._read_label_image(representative.label_transformation.transformed_labels_path)
                final_method = PRIMARY_SINGLE_ATLAS_METHOD
                final_subject_id = representative.subject_id
            else:
                raise MultiAtlasFusionQualityError(
                    "Multi-atlas label fusion failed automatic quality control: "
                    + "; ".join(quality_summary.get("failure_reasons", []))
                )

            label_ids = self._label_ids(final_label_image)
            self._write_fused_labels(final_label_image, temporary_output_path)
            temporary_output_path.replace(output_path)
            output_path_written = True

            transformation_summary = self._build_transformation_summary(
                subject_results=subject_results,
                output_path=output_path,
                target_path=target_path,
                fusion_options=active_fusion_options,
                label_ids=label_ids,
                quality_summary=quality_summary,
                final_method=final_method,
                final_subject_id=final_subject_id,
                primary_label_path=representative.label_transformation.transformed_labels_path,
            )
            self._save_label_result(clean_case_id, output_path, transformation_summary)

            return MultiAtlasFusionResult(
                case_id=clean_case_id,
                transformed_labels_path=str(output_path),
                representative_registered_mri_path=representative.registration.registered_mri_path,
                atlas_count=len(subject_results),
                representative_subject_id=representative.subject_id,
                fusion_method=final_method,
                status=LABEL_TRANSFORMATION_COMPLETED_STATUS,
                registration_summary=registration_summary,
                transformation_summary=transformation_summary,
            )
        except Exception as exc:
            self._cleanup_failed_fusion(
                temporary_output_path=temporary_output_path,
                output_path=output_path,
                output_path_written=output_path_written,
                output_path_existed=output_path_existed,
                case_results_dir=case_results_dir,
                case_results_dir_existed=case_results_dir_existed,
            )
            if stage == "registration":
                self._update_registration_failed_status(clean_case_id, str(exc))
            else:
                self._update_label_failed_status(clean_case_id, str(exc))
            raise

    def _register_and_transform_subjects(
        self,
        *,
        case_id: str,
        target_path: Path,
        moving_mask_path: Path | None,
        atlas_subjects: tuple[AtlasSubjectRecord, ...],
        registration_options: RegistrationOptions,
    ) -> list[MultiAtlasSubjectResult]:
        subject_results: list[MultiAtlasSubjectResult] = []
        for subject in atlas_subjects:
            internal_case_id = self._internal_case_id(case_id, subject.subject_id)
            registration = RegistrationEngine(
                results_root=self.results_root,
                registration_repository=None,
                antspy_module=self._antspy_module,
            ).run_registration(
                case_id=internal_case_id,
                preprocessed_mri_path=target_path,
                reference_mri_path=subject.reference_mri_path,
                reference_mask_path=subject.atlas_labels_path,
                moving_mask_path=moving_mask_path,
                options=registration_options,
            )
            labels = AtlasLabelTransformationEngine(
                results_root=self.results_root,
                label_repository=None,
                antspy_module=self._antspy_module,
            ).transform_labels(
                case_id=internal_case_id,
                atlas_labels_path=subject.atlas_labels_path,
                target_mri_path=target_path,
                inverse_transform_paths=registration.inverse_transform_paths,
            )
            subject_results.append(
                MultiAtlasSubjectResult(
                    subject_id=subject.subject_id,
                    registration=registration,
                    label_transformation=labels,
                )
            )

        return subject_results

    def _fuse_labels(
        self,
        *,
        label_paths: list[str],
        brain_mask_path: Path | None,
        options: MultiAtlasFusionOptions,
    ) -> tuple[Any, dict[str, Any]]:
        sitk = self._simpleitk()
        label_images = []
        reference_image = None
        for label_path in label_paths:
            try:
                image = sitk.ReadImage(str(label_path))
                image = sitk.Cast(image, sitk.sitkUInt16)
            except Exception as exc:
                raise MultiAtlasFusionBackendError(f"SimpleITK could not read transformed labels: {label_path}") from exc

            if reference_image is None:
                reference_image = image
            else:
                self._ensure_same_grid(reference_image, image, options.geometry_tolerance)
            label_images.append(image)

        try:
            fused = sitk.MultiLabelSTAPLE(
                label_images,
                int(options.label_for_undecided_pixels),
                float(options.termination_update_threshold),
                int(options.maximum_number_of_iterations),
            )
            fused = sitk.Cast(fused, sitk.sitkUInt16)
        except Exception as exc:
            raise MultiAtlasFusionBackendError("SimpleITK MultiLabelSTAPLE fusion failed") from exc

        quality_summary = self._quality_summary(
            label_images=label_images,
            fused_label_image=fused,
            brain_mask_path=brain_mask_path,
            geometry_tolerance=options.geometry_tolerance,
        )
        return fused, quality_summary

    def _read_label_image(self, label_path: str | Path) -> Any:
        sitk = self._simpleitk()
        try:
            return sitk.Cast(sitk.ReadImage(str(label_path)), sitk.sitkUInt16)
        except Exception as exc:
            raise MultiAtlasFusionBackendError(f"SimpleITK could not read primary atlas labels: {label_path}") from exc

    def _write_fused_labels(self, label_image: Any, output_path: Path) -> None:
        sitk = self._simpleitk()
        try:
            sitk.WriteImage(label_image, str(output_path), True)
        except Exception as exc:
            raise MultiAtlasFusionBackendError("SimpleITK could not write fused labels") from exc

        if not output_path.exists():
            raise MultiAtlasFusionBackendError("Fused label output was not written")

    def _save_registration_result(
        self,
        case_id: str,
        representative: MultiAtlasSubjectResult,
        registration_summary: dict[str, Any],
    ) -> None:
        if self.registration_repository is None:
            return

        self.registration_repository.save_registration_result(
            case_id=case_id,
            registered_mri_path=representative.registration.registered_mri_path,
            forward_transform_paths=representative.registration.forward_transform_paths,
            inverse_transform_paths=representative.registration.inverse_transform_paths,
            status=REGISTRATION_COMPLETED_STATUS,
            registration_summary=registration_summary,
            similarity_metric=registration_summary["similarity_metric"],
        )

    def _save_label_result(
        self,
        case_id: str,
        output_path: Path,
        transformation_summary: dict[str, Any],
    ) -> None:
        if self.label_repository is None:
            return

        self.label_repository.save_transformed_labels_result(
            case_id=case_id,
            transformed_labels_path=str(output_path),
            status=LABEL_TRANSFORMATION_COMPLETED_STATUS,
            transformation_summary=transformation_summary,
        )

    def _build_registration_summary(
        self,
        *,
        subject_results: list[MultiAtlasSubjectResult],
        representative: MultiAtlasSubjectResult,
        registration_options: RegistrationOptions,
    ) -> dict[str, Any]:
        similarity_values = [
            result.registration.similarity_metric
            for result in subject_results
            if result.registration.similarity_metric is not None
        ]
        return {
            "backend": "antspy",
            "mode": "multi_atlas",
            "atlas_family": "Ma/NITRC BNL_NHMFL in-vivo C57BL/6J",
            "atlas_count": len(subject_results),
            "representative_atlas_id": representative.subject_id,
            "fusion_method": FUSION_METHOD,
            "stages": representative.registration.stages,
            "similarity_metric": fmean(similarity_values) if similarity_values else None,
            "options": {
                "rigid_transform": registration_options.rigid_transform,
                "affine_transform": registration_options.affine_transform,
                "include_deformable": registration_options.include_deformable,
                "deformable_transform": registration_options.deformable_transform,
                "use_masks": registration_options.use_masks,
                "mask_all_stages": registration_options.mask_all_stages,
            },
            "note": (
                "The backend ran one registration per atlas subject. Only the representative "
                "registered MRI and the final STAPLE-fused labels are exposed as case artifacts."
            ),
        }

    def _build_transformation_summary(
        self,
        *,
        subject_results: list[MultiAtlasSubjectResult],
        output_path: Path,
        target_path: Path,
        fusion_options: MultiAtlasFusionOptions,
        label_ids: list[int],
        quality_summary: dict[str, Any],
        final_method: str,
        final_subject_id: str | None,
        primary_label_path: str,
    ) -> dict[str, Any]:
        return {
            "backend": "antspy+simpleitk",
            "mode": "hybrid_single_primary_with_multi_atlas_qc",
            "fusion_method": FUSION_METHOD,
            "final_label_method": final_method,
            "final_primary_subject_id": final_subject_id,
            "atlas_family": "Ma/NITRC BNL_NHMFL in-vivo C57BL/6J",
            "atlas_count": len(subject_results),
            "target_mri_path": str(target_path),
            "transformed_labels_path": str(output_path),
            "primary_label_path": primary_label_path,
            "interpolation": LABEL_INTERPOLATOR,
            "label_for_undecided_pixels": fusion_options.label_for_undecided_pixels,
            "termination_update_threshold": fusion_options.termination_update_threshold,
            "maximum_number_of_iterations": fusion_options.maximum_number_of_iterations,
            "quality_control": quality_summary,
            "label_ids": label_ids,
            "note": (
                "Each atlas label map was warped into the uploaded/preprocessed MRI space with "
                "nearest-neighbor interpolation. MultiLabelSTAPLE is used when its automatic QC "
                "passes; otherwise the final user-visible label map falls back to the primary "
                "Ma/NITRC atlas subject while preserving 11-atlas QC evidence."
            ),
        }

    def _representative_subject_result(
        self,
        subject_results: list[MultiAtlasSubjectResult],
        primary_subject_id: str,
    ) -> MultiAtlasSubjectResult:
        primary_key = primary_subject_id.casefold()
        for result in subject_results:
            if result.subject_id.casefold() == primary_key:
                return result
        return subject_results[0]

    def _label_ids(self, label_image: Any) -> list[int]:
        sitk = self._simpleitk()
        get_array = getattr(sitk, "GetArrayViewFromImage", None) or getattr(sitk, "GetArrayFromImage", None)
        if get_array is None:
            return []

        try:
            return [int(value) for value in np.unique(get_array(label_image)).tolist()]
        except Exception:
            return []

    def _quality_summary(
        self,
        *,
        label_images: list[Any],
        fused_label_image: Any,
        brain_mask_path: Path | None,
        geometry_tolerance: float,
    ) -> dict[str, Any]:
        sitk = self._simpleitk()
        fused = self._image_array(sitk, fused_label_image).astype(np.uint16)
        label_stack = np.stack(
            [self._image_array(sitk, label_image).astype(np.uint16) for label_image in label_images],
            axis=0,
        )
        agreement = (label_stack == fused).mean(axis=0)
        fused_foreground = fused > 0

        brain_mask = None
        if brain_mask_path is not None:
            try:
                mask_image = sitk.ReadImage(str(brain_mask_path))
                self._ensure_same_grid(fused_label_image, mask_image, geometry_tolerance)
                brain_mask = self._image_array(sitk, mask_image) > 0
            except Exception as exc:
                raise MultiAtlasFusionBackendError("Could not read or compare moving brain mask for QC") from exc

        brain_overlap = fused_foreground if brain_mask is None else (fused_foreground & brain_mask)
        majority_threshold = (len(label_images) // 2 + 1) / len(label_images)
        summary = {
            "atlas_label_maps": len(label_images),
            "mean_agreement_all_fused_foreground": (
                float(np.mean(agreement[fused_foreground])) if np.any(fused_foreground) else None
            ),
            "median_agreement_all_fused_foreground": (
                float(np.median(agreement[fused_foreground])) if np.any(fused_foreground) else None
            ),
            "mean_agreement_inside_brain_mask_and_fused": (
                float(np.mean(agreement[brain_overlap])) if np.any(brain_overlap) else None
            ),
            "fraction_fused_foreground_with_majority_agreement": (
                float(np.mean(agreement[fused_foreground] >= majority_threshold)) if np.any(fused_foreground) else None
            ),
            "majority_vote_threshold": majority_threshold,
            "fused_foreground_voxels": int(np.count_nonzero(fused_foreground)),
            "brain_mask_voxels": int(np.count_nonzero(brain_mask)) if brain_mask is not None else None,
            "label_vs_brain_mask_dice": (
                self._dice(fused_foreground, brain_mask) if brain_mask is not None else None
            ),
        }
        summary["passed"] = self._quality_passed(summary)
        return summary

    def _image_array(self, sitk: Any, image: Any) -> np.ndarray:
        get_array = getattr(sitk, "GetArrayViewFromImage", None) or getattr(sitk, "GetArrayFromImage", None)
        if get_array is None:
            raise MultiAtlasFusionDependencyError("SimpleITK array conversion is required for multi-atlas QC")

        try:
            return np.asarray(get_array(image))
        except Exception as exc:
            raise MultiAtlasFusionBackendError("Could not convert SimpleITK image to array for QC") from exc

    def _dice(self, first: np.ndarray, second: np.ndarray) -> float | None:
        first_count = int(np.count_nonzero(first))
        second_count = int(np.count_nonzero(second))
        if first_count + second_count == 0:
            return None
        overlap = int(np.count_nonzero(first & second))
        return float(2.0 * overlap / (first_count + second_count))

    def _quality_passed(self, summary: dict[str, Any]) -> bool:
        required_values = (
            summary.get("mean_agreement_all_fused_foreground"),
            summary.get("fraction_fused_foreground_with_majority_agreement"),
            summary.get("label_vs_brain_mask_dice"),
        )
        return all(value is not None for value in required_values)

    def _enforce_quality_gates(
        self,
        quality_summary: dict[str, Any],
        options: MultiAtlasFusionOptions,
    ) -> bool:
        mean_agreement = quality_summary.get("mean_agreement_all_fused_foreground")
        majority_fraction = quality_summary.get("fraction_fused_foreground_with_majority_agreement")
        brain_mask_dice = quality_summary.get("label_vs_brain_mask_dice")

        failed_reasons: list[str] = []
        if mean_agreement is None or mean_agreement < options.minimum_mean_foreground_agreement:
            failed_reasons.append(
                "mean foreground atlas agreement "
                f"{mean_agreement} is below {options.minimum_mean_foreground_agreement}"
            )
        if majority_fraction is None or majority_fraction < options.minimum_majority_agreement_fraction:
            failed_reasons.append(
                "majority-agreement foreground fraction "
                f"{majority_fraction} is below {options.minimum_majority_agreement_fraction}"
            )
        if brain_mask_dice is None or brain_mask_dice < options.minimum_label_brain_mask_dice:
            failed_reasons.append(
                f"label-vs-brain-mask Dice {brain_mask_dice} is below {options.minimum_label_brain_mask_dice}"
            )

        quality_summary["passed"] = not failed_reasons
        quality_summary["failure_reasons"] = failed_reasons
        quality_summary["thresholds"] = {
            "minimum_mean_foreground_agreement": options.minimum_mean_foreground_agreement,
            "minimum_majority_agreement_fraction": options.minimum_majority_agreement_fraction,
            "minimum_label_brain_mask_dice": options.minimum_label_brain_mask_dice,
        }
        if failed_reasons and options.fail_on_low_quality and not options.fallback_to_primary_atlas:
            raise MultiAtlasFusionQualityError(
                "Multi-atlas label fusion failed automatic quality control: "
                + "; ".join(failed_reasons)
            )
        return not failed_reasons

    def _ensure_same_grid(self, reference_image: Any, image: Any, tolerance: float) -> None:
        if image.GetSize() != reference_image.GetSize():
            raise MultiAtlasFusionBackendError("Transformed atlas labels do not share the same voxel grid")

        for method_name in ("GetSpacing", "GetOrigin", "GetDirection"):
            first = tuple(float(value) for value in getattr(reference_image, method_name)())
            second = tuple(float(value) for value in getattr(image, method_name)())
            if len(first) != len(second):
                raise MultiAtlasFusionBackendError("Transformed atlas label geometry is inconsistent")
            if any(abs(a - b) > tolerance for a, b in zip(first, second)):
                raise MultiAtlasFusionBackendError("Transformed atlas labels do not share the same geometry")

    def _validated_subjects(
        self,
        atlas_subjects: tuple[AtlasSubjectRecord, ...] | list[AtlasSubjectRecord],
        minimum_atlas_count: int,
    ) -> tuple[AtlasSubjectRecord, ...]:
        if minimum_atlas_count <= 0:
            raise InvalidMultiAtlasFusionInputError("minimum_atlas_count must be greater than zero")

        subjects = tuple(atlas_subjects)
        if len(subjects) < minimum_atlas_count:
            raise InvalidMultiAtlasFusionInputError(
                f"At least {minimum_atlas_count} atlas subjects are required; received {len(subjects)}"
            )

        seen: set[str] = set()
        for subject in subjects:
            subject_id = str(subject.subject_id).strip()
            if not subject_id:
                raise InvalidMultiAtlasFusionInputError("Atlas subject ID must not be empty")
            if subject_id.casefold() in seen:
                raise InvalidMultiAtlasFusionInputError(f"Duplicate atlas subject ID: {subject_id}")
            seen.add(subject_id.casefold())
            self._validated_nifti_path(subject.reference_mri_path, f"atlas subject {subject_id} MRI")
            self._validated_nifti_path(subject.atlas_labels_path, f"atlas subject {subject_id} labels")

        return subjects

    def _validated_case_id(self, case_id: str) -> str:
        clean_case_id = str(case_id).strip()
        if not clean_case_id:
            raise InvalidMultiAtlasFusionInputError("case_id is required")
        if any(separator in clean_case_id for separator in ("\\", "/", "..")):
            raise InvalidMultiAtlasFusionInputError("case_id must not contain path separators")

        return clean_case_id

    def _validated_nifti_path(self, nifti_path: str | Path, label: str) -> Path:
        path = Path(nifti_path)
        lower_name = path.name.lower()

        if not any(lower_name.endswith(extension) for extension in ALLOWED_NIFTI_EXTENSIONS):
            raise InvalidMultiAtlasFusionInputError(f"{label} must be a .nii or .nii.gz file")
        if not path.exists():
            raise InvalidMultiAtlasFusionInputError(f"{label} does not exist: {path}")
        if not path.is_file():
            raise InvalidMultiAtlasFusionInputError(f"{label} path is not a file: {path}")

        return path

    def _optional_nifti_path(self, nifti_path: str | Path | None, label: str) -> Path | None:
        if nifti_path is None:
            return None
        return self._validated_nifti_path(nifti_path, label)

    def _internal_case_id(self, case_id: str, subject_id: str) -> str:
        clean_subject_id = re.sub(r"[^A-Za-z0-9_-]+", "_", subject_id).strip("_")
        if not clean_subject_id:
            raise InvalidMultiAtlasFusionInputError("Atlas subject ID cannot be converted to a safe path name")
        return f"{case_id}_atlas_{clean_subject_id}"

    def _simpleitk(self) -> Any:
        if self._simpleitk_module is not None:
            return self._simpleitk_module

        try:
            self._simpleitk_module = import_module("SimpleITK")
        except ModuleNotFoundError as exc:
            raise MultiAtlasFusionDependencyError(
                "SimpleITK is required for multi-atlas STAPLE fusion."
            ) from exc

        return self._simpleitk_module

    def _update_registration_status(self, case_id: str, status: str) -> None:
        if self.registration_repository is not None:
            self.registration_repository.update_registration_status(
                case_id=case_id,
                status=status,
                message=None,
            )

    def _update_label_status(self, case_id: str, status: str) -> None:
        if self.label_repository is not None:
            self.label_repository.update_label_transformation_status(
                case_id=case_id,
                status=status,
                message=None,
            )

    def _update_registration_failed_status(self, case_id: str, message: str) -> None:
        if self.registration_repository is None:
            return

        try:
            self.registration_repository.update_registration_status(
                case_id=case_id,
                status=REGISTRATION_FAILED_STATUS,
                message=message,
            )
        except Exception:
            return

    def _update_label_failed_status(self, case_id: str, message: str) -> None:
        if self.label_repository is None:
            return

        try:
            self.label_repository.update_label_transformation_status(
                case_id=case_id,
                status=LABEL_TRANSFORMATION_FAILED_STATUS,
                message=message,
            )
        except Exception:
            return

    def _cleanup_failed_fusion(
        self,
        *,
        temporary_output_path: Path,
        output_path: Path,
        output_path_written: bool,
        output_path_existed: bool,
        case_results_dir: Path,
        case_results_dir_existed: bool,
    ) -> None:
        if temporary_output_path.exists():
            temporary_output_path.unlink()
        if output_path_written and not output_path_existed and output_path.exists():
            output_path.unlink()
        if not case_results_dir_existed and case_results_dir.exists() and not any(case_results_dir.iterdir()):
            case_results_dir.rmdir()
