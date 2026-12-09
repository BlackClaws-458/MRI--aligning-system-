from __future__ import annotations

import math
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, Protocol

import numpy as np


PREPROCESSED_STATUS = "Preprocessed"
ALLOWED_NIFTI_EXTENSIONS = (".nii", ".nii.gz")
AUTO_BRAIN_EXTRACTION = "auto"
FORCE_BRAIN_EXTRACTION = "force"
SKIP_BRAIN_EXTRACTION = "skip"
SUPPORTED_BRAIN_EXTRACTION_MODES = {
    AUTO_BRAIN_EXTRACTION,
    FORCE_BRAIN_EXTRACTION,
    SKIP_BRAIN_EXTRACTION,
}


class PreprocessingError(Exception):
    """Base error raised by the preprocessing engine."""


class PreprocessingDependencyError(PreprocessingError):
    """Raised when SimpleITK is not installed in the runtime environment."""


class InvalidPreprocessingInputError(PreprocessingError):
    """Raised when preprocessing receives invalid paths or parameters."""


class CasePreprocessingRepository(Protocol):
    """Database boundary used by Engine 5 to persist preprocessing output paths."""

    def save_preprocessed_result(
        self,
        *,
        case_id: str,
        preprocessed_file_path: str,
        status: str,
        preprocessing_summary: dict[str, Any],
    ) -> None:
        ...


@dataclass(frozen=True)
class PreprocessingOptions:
    """Configurable preprocessing operations for the uploaded MRI."""

    reorient_to: str | None = "RAS"
    normalize_intensity: bool = True
    resample_to_spacing: tuple[float, float, float] | None = None
    crop_background: bool = False
    brain_extraction: str = AUTO_BRAIN_EXTRACTION


@dataclass(frozen=True)
class PreprocessingResult:
    """Engine 5 output passed to registration and database logging."""

    case_id: str
    original_mri_path: str
    preprocessed_mri_path: str
    brain_mask_path: str | None
    status: str
    operations: list[str]
    preprocessing_summary: dict[str, Any]


class PreprocessingEngine:
    """
    Prepares an uploaded MRI for registration.

    Receives:
        case_id and saved uploaded MRI path from earlier engines.

    Returns:
        PreprocessingResult with the saved preprocessed MRI path and operation summary.
        The output is written to storage/results/case_<id>/preprocessed_mri.nii.gz.
    """

    def __init__(
        self,
        *,
        results_root: str | Path,
        preprocessing_repository: CasePreprocessingRepository | None = None,
        simpleitk_module: Any | None = None,
        default_options: PreprocessingOptions | None = None,
    ) -> None:
        self.results_root = Path(results_root)
        self.preprocessing_repository = preprocessing_repository
        self._simpleitk_module = simpleitk_module
        self.default_options = default_options or PreprocessingOptions()

    def preprocess(
        self,
        *,
        case_id: str,
        input_mri_path: str | Path,
        external_brain_mask_path: str | Path | None = None,
        options: PreprocessingOptions | None = None,
        harmonization_summary: dict[str, Any] | None = None,
    ) -> PreprocessingResult:
        clean_case_id = self._validated_case_id(case_id)
        input_path = self._validated_input_path(input_mri_path)
        external_mask_path = (
            self._validated_input_path(external_brain_mask_path)
            if external_brain_mask_path is not None
            else None
        )
        active_options = options or self.default_options
        sitk = self._simpleitk()

        case_results_dir = self.results_root / f"case_{clean_case_id}"
        output_path = case_results_dir / "preprocessed_mri.nii.gz"
        temporary_output_path = case_results_dir / ".preprocessed_mri.writing.nii.gz"
        brain_mask_path = case_results_dir / "brain_mask.nii.gz"
        temporary_brain_mask_path = case_results_dir / ".brain_mask.writing.nii.gz"
        case_results_dir_existed = case_results_dir.exists()
        case_results_dir_created = False
        output_path_existed = output_path.exists()
        brain_mask_path_existed = brain_mask_path.exists()
        output_path_written = False
        brain_mask_path_written = False
        operations: list[str] = []

        try:
            case_results_dir.mkdir(parents=True, exist_ok=True)
            case_results_dir_created = not case_results_dir_existed

            image = sitk.ReadImage(str(input_path))
            original_summary = self._image_summary(image)

            image = self._reorient_if_requested(sitk, image, active_options, operations)
            image = self._normalize_if_requested(sitk, image, active_options, operations)
            image = self._resample_if_requested(sitk, image, active_options, operations)
            image = self._crop_if_requested(sitk, image, active_options, operations)
            if external_mask_path is not None:
                image, brain_mask_path_text, brain_extraction_summary = self._apply_external_brain_mask(
                    sitk=sitk,
                    image=image,
                    external_mask_path=external_mask_path,
                    operations=operations,
                    output_path=brain_mask_path,
                    temporary_output_path=temporary_brain_mask_path,
                )
            else:
                image, brain_mask_path_text, brain_extraction_summary = self._brain_extract_if_requested(
                    sitk=sitk,
                    image=image,
                    options=active_options,
                    operations=operations,
                    output_path=brain_mask_path,
                    temporary_output_path=temporary_brain_mask_path,
                )
            brain_mask_path_written = brain_mask_path_text is not None

            processed_summary = self._image_summary(image)
            sitk.WriteImage(image, str(temporary_output_path), True)
            temporary_output_path.replace(output_path)
            output_path_written = True

            summary = {
                "original": original_summary,
                "preprocessed": processed_summary,
                "operations": operations,
                "options": self._options_summary(active_options),
                "brain_extraction": brain_extraction_summary,
                "harmonization": harmonization_summary,
            }
            result = PreprocessingResult(
                case_id=clean_case_id,
                original_mri_path=str(input_path),
                preprocessed_mri_path=str(output_path),
                brain_mask_path=brain_mask_path_text,
                status=PREPROCESSED_STATUS,
                operations=operations,
                preprocessing_summary=summary,
            )

            if self.preprocessing_repository is not None:
                self.preprocessing_repository.save_preprocessed_result(
                    case_id=result.case_id,
                    preprocessed_file_path=result.preprocessed_mri_path,
                    status=result.status,
                    preprocessing_summary=result.preprocessing_summary,
                )

            return result
        except Exception:
            if temporary_output_path.exists():
                temporary_output_path.unlink()
            if temporary_brain_mask_path.exists():
                temporary_brain_mask_path.unlink()
            if output_path_written and not output_path_existed and output_path.exists():
                output_path.unlink()
            if brain_mask_path_written and not brain_mask_path_existed and brain_mask_path.exists():
                brain_mask_path.unlink()
            if case_results_dir_created and case_results_dir.exists() and not any(case_results_dir.iterdir()):
                case_results_dir.rmdir()
            raise

    def _validated_case_id(self, case_id: str) -> str:
        clean_case_id = str(case_id).strip()
        if not clean_case_id:
            raise InvalidPreprocessingInputError("case_id is required")
        if any(separator in clean_case_id for separator in ("\\", "/", "..")):
            raise InvalidPreprocessingInputError("case_id must not contain path separators")

        return clean_case_id

    def _validated_input_path(self, input_mri_path: str | Path) -> Path:
        path = Path(input_mri_path)
        lower_name = path.name.lower()

        if not any(lower_name.endswith(extension) for extension in ALLOWED_NIFTI_EXTENSIONS):
            raise InvalidPreprocessingInputError("Only .nii and .nii.gz files can be preprocessed")
        if not path.exists():
            raise InvalidPreprocessingInputError(f"Input MRI file does not exist: {path}")
        if not path.is_file():
            raise InvalidPreprocessingInputError(f"Input MRI path is not a file: {path}")

        return path

    def _simpleitk(self) -> Any:
        if self._simpleitk_module is not None:
            return self._simpleitk_module

        try:
            self._simpleitk_module = import_module("SimpleITK")
        except ModuleNotFoundError as exc:
            raise PreprocessingDependencyError(
                "SimpleITK is required for Engine 5. Install it with the backend dependencies."
            ) from exc

        return self._simpleitk_module

    def _reorient_if_requested(
        self,
        sitk: Any,
        image: Any,
        options: PreprocessingOptions,
        operations: list[str],
    ) -> Any:
        if not options.reorient_to:
            return image

        try:
            reoriented_image = sitk.DICOMOrient(image, options.reorient_to)
        except AttributeError as exc:
            raise PreprocessingDependencyError("SimpleITK DICOMOrient is required for reorientation") from exc
        except Exception as exc:
            raise PreprocessingError(f"Could not reorient MRI to {options.reorient_to}") from exc

        operations.append(f"reoriented_to_{options.reorient_to}")
        return reoriented_image

    def _normalize_if_requested(
        self,
        sitk: Any,
        image: Any,
        options: PreprocessingOptions,
        operations: list[str],
    ) -> Any:
        if not options.normalize_intensity:
            return image

        try:
            float_image = sitk.Cast(image, sitk.sitkFloat32)
            normalized_image = sitk.RescaleIntensity(float_image, 0.0, 1.0)
        except AttributeError as exc:
            raise PreprocessingDependencyError(
                "SimpleITK RescaleIntensity and Cast are required for normalization"
            ) from exc
        except Exception as exc:
            raise PreprocessingError("Could not normalize MRI intensity") from exc

        operations.append("intensity_rescaled_0_1_float32")
        return normalized_image

    def _resample_if_requested(
        self,
        sitk: Any,
        image: Any,
        options: PreprocessingOptions,
        operations: list[str],
    ) -> Any:
        if options.resample_to_spacing is None:
            return image

        target_spacing = self._validated_spacing(options.resample_to_spacing)
        original_spacing = tuple(float(value) for value in image.GetSpacing()[:3])
        original_size = tuple(int(value) for value in image.GetSize()[:3])
        target_size = tuple(
            max(1, int(round(size * spacing / target)))
            for size, spacing, target in zip(original_size, original_spacing, target_spacing)
        )

        try:
            resampled_image = sitk.Resample(
                image,
                list(target_size),
                sitk.Transform(),
                sitk.sitkLinear,
                image.GetOrigin(),
                target_spacing,
                image.GetDirection(),
                0.0,
                image.GetPixelID(),
            )
        except AttributeError as exc:
            raise PreprocessingDependencyError("SimpleITK Resample is required for resampling") from exc
        except Exception as exc:
            raise PreprocessingError("Could not resample MRI to requested spacing") from exc

        operations.append(f"resampled_to_spacing_{target_spacing[0]}_{target_spacing[1]}_{target_spacing[2]}")
        return resampled_image

    def _crop_if_requested(
        self,
        sitk: Any,
        image: Any,
        options: PreprocessingOptions,
        operations: list[str],
    ) -> Any:
        if not options.crop_background:
            return image

        try:
            mask = sitk.OtsuThreshold(image, 0, 1, 128)
            shape_filter = sitk.LabelShapeStatisticsImageFilter()
            shape_filter.Execute(mask)
            if not shape_filter.HasLabel(1):
                operations.append("background_crop_skipped_no_foreground")
                return image

            bounding_box = shape_filter.GetBoundingBox(1)
            index = [int(value) for value in bounding_box[:3]]
            size = [int(value) for value in bounding_box[3:6]]
            cropped_image = sitk.RegionOfInterest(image, size, index)
        except AttributeError as exc:
            raise PreprocessingDependencyError(
                "SimpleITK OtsuThreshold, LabelShapeStatisticsImageFilter, and RegionOfInterest "
                "are required for background cropping"
            ) from exc
        except Exception as exc:
            raise PreprocessingError("Could not crop MRI background") from exc

        operations.append("cropped_empty_background")
        return cropped_image

    def _brain_extract_if_requested(
        self,
        *,
        sitk: Any,
        image: Any,
        options: PreprocessingOptions,
        operations: list[str],
        output_path: Path,
        temporary_output_path: Path,
    ) -> tuple[Any, str | None, dict[str, Any]]:
        mode = self._validated_brain_extraction_mode(options.brain_extraction)
        summary: dict[str, Any] = {
            "mode": mode,
            "decision": None,
            "input_kind": None,
            "brain_mask_path": None,
            "input_profile": None,
            "mask_profile": None,
        }
        if mode == SKIP_BRAIN_EXTRACTION:
            summary["decision"] = "skipped_by_request"
            operations.append("brain_extraction_skipped_by_request")
            return image, None, summary

        intensity_profile = self._image_intensity_profile(sitk, image)
        summary["input_profile"] = intensity_profile
        if intensity_profile is None:
            summary["decision"] = "skipped_no_array_access"
            return image, None, summary

        looks_stripped = self._looks_skull_stripped(intensity_profile)
        summary["input_kind"] = "skull_stripped" if looks_stripped else "whole_head_or_background_signal"

        if looks_stripped and mode == AUTO_BRAIN_EXTRACTION:
            mask = self._existing_brain_mask(sitk, image)
            mask_profile = self._mask_profile(sitk, mask)
            summary["mask_profile"] = mask_profile
            if not self._mask_is_usable(mask_profile):
                summary["decision"] = "skipped_existing_mask_low_confidence"
                operations.append("brain_extraction_skipped_low_confidence")
                return image, None, summary

            self._write_mask(sitk, mask, temporary_output_path, output_path)
            summary["decision"] = "kept_existing_skull_stripped_image"
            summary["brain_mask_path"] = str(output_path)
            operations.append("brain_mask_saved_from_existing_skull_stripped_scan")
            return image, str(output_path), summary

        mask = self._estimated_foreground_mask(sitk, image)
        mask_profile = self._mask_profile(sitk, mask)
        summary["mask_profile"] = mask_profile
        if not self._mask_is_usable(mask_profile):
            summary["decision"] = "skipped_estimated_mask_low_confidence"
            operations.append("brain_extraction_skipped_low_confidence")
            return image, None, summary

        try:
            masked_image = sitk.Mask(image, mask, outsideValue=0.0)
        except AttributeError as exc:
            raise PreprocessingDependencyError("SimpleITK Mask is required for brain extraction") from exc
        except Exception as exc:
            raise PreprocessingError("Could not apply estimated brain mask") from exc

        self._write_mask(sitk, mask, temporary_output_path, output_path)
        summary["decision"] = "applied_estimated_brain_mask"
        summary["brain_mask_path"] = str(output_path)
        operations.append("brain_extraction_mask_applied")
        return masked_image, str(output_path), summary

    def _apply_external_brain_mask(
        self,
        *,
        sitk: Any,
        image: Any,
        external_mask_path: Path,
        operations: list[str],
        output_path: Path,
        temporary_output_path: Path,
    ) -> tuple[Any, str, dict[str, Any]]:
        summary: dict[str, Any] = {
            "mode": "external",
            "decision": "applied_external_brain_mask",
            "input_kind": "user_uploaded_brain_mask",
            "source_path": str(external_mask_path),
            "brain_mask_path": None,
            "input_profile": None,
            "mask_profile": None,
            "mask_alignment": "nearest_neighbor_resampled_to_preprocessed_mri_grid",
        }
        try:
            source_mask = sitk.ReadImage(str(external_mask_path))
            aligned_mask = sitk.Resample(
                source_mask,
                list(image.GetSize()),
                sitk.Transform(),
                sitk.sitkNearestNeighbor,
                image.GetOrigin(),
                image.GetSpacing(),
                image.GetDirection(),
                0.0,
                source_mask.GetPixelID(),
            )
            binary_mask = sitk.NotEqual(aligned_mask, 0)
            binary_mask = sitk.Cast(binary_mask, sitk.sitkUInt8)
        except AttributeError as exc:
            raise PreprocessingDependencyError(
                "SimpleITK Resample, NotEqual, and Cast are required for external mask use"
            ) from exc
        except Exception as exc:
            raise PreprocessingError("Could not align uploaded brain mask to the preprocessed MRI") from exc

        mask_profile = self._mask_profile(sitk, binary_mask)
        summary["mask_profile"] = mask_profile
        if not self._mask_is_usable(mask_profile):
            summary["decision"] = "rejected_external_mask_low_confidence"
            raise PreprocessingError("Uploaded brain mask foreground fraction is not usable")

        try:
            masked_image = sitk.Mask(image, binary_mask, outsideValue=0.0)
        except AttributeError as exc:
            raise PreprocessingDependencyError("SimpleITK Mask is required for external mask use") from exc
        except Exception as exc:
            raise PreprocessingError("Could not apply uploaded brain mask") from exc

        self._write_mask(sitk, binary_mask, temporary_output_path, output_path)
        summary["brain_mask_path"] = str(output_path)
        operations.append("external_brain_mask_aligned_to_preprocessed_mri_grid")
        operations.append("external_brain_mask_applied")
        return masked_image, str(output_path), summary

    def _validated_brain_extraction_mode(self, mode: str) -> str:
        clean_mode = str(mode).strip().lower()
        if clean_mode not in SUPPORTED_BRAIN_EXTRACTION_MODES:
            raise InvalidPreprocessingInputError(
                "brain_extraction must be one of: auto, force, skip"
            )
        return clean_mode

    def _image_intensity_profile(self, sitk: Any, image: Any) -> dict[str, Any] | None:
        array = self._image_array(sitk, image)
        if array is None:
            return None

        finite = np.isfinite(array)
        if not finite.any():
            return {
                "finite_fraction": 0.0,
                "zero_fraction": 0.0,
                "border_zero_fraction": 0.0,
                "border_p95": None,
            }

        finite_values = array[finite]
        border_values = self._border_values(array)
        finite_border = border_values[np.isfinite(border_values)]
        zero_epsilon = 1.0e-6
        return {
            "finite_fraction": float(finite.mean()),
            "zero_fraction": float(np.mean(np.abs(finite_values) <= zero_epsilon)),
            "border_zero_fraction": float(np.mean(np.abs(finite_border) <= zero_epsilon))
            if finite_border.size
            else 0.0,
            "border_p95": float(np.percentile(finite_border, 95)) if finite_border.size else None,
        }

    def _image_array(self, sitk: Any, image: Any) -> np.ndarray | None:
        get_array = getattr(sitk, "GetArrayViewFromImage", None) or getattr(sitk, "GetArrayFromImage", None)
        if get_array is None:
            return None

        try:
            return np.asarray(get_array(image), dtype=np.float32)
        except Exception:
            return None

    def _border_values(self, array: np.ndarray) -> np.ndarray:
        if array.ndim < 3:
            return array.ravel()

        faces = (
            array[0, :, :],
            array[-1, :, :],
            array[:, 0, :],
            array[:, -1, :],
            array[:, :, 0],
            array[:, :, -1],
        )
        return np.concatenate([face.ravel() for face in faces])

    def _looks_skull_stripped(self, profile: dict[str, Any]) -> bool:
        border_p95 = profile.get("border_p95")
        if border_p95 is None:
            return False

        return (
            float(profile.get("zero_fraction", 0.0)) >= 0.03
            and float(profile.get("border_zero_fraction", 0.0)) >= 0.50
        ) or float(border_p95) <= 0.03

    def _existing_brain_mask(self, sitk: Any, image: Any) -> Any:
        try:
            mask = sitk.BinaryThreshold(
                image,
                lowerThreshold=1.0e-6,
                upperThreshold=1.0e9,
                insideValue=1,
                outsideValue=0,
            )
            return sitk.Cast(mask, sitk.sitkUInt8)
        except AttributeError as exc:
            raise PreprocessingDependencyError(
                "SimpleITK BinaryThreshold and Cast are required for existing brain-mask generation"
            ) from exc
        except Exception as exc:
            raise PreprocessingError("Could not create mask from skull-stripped MRI") from exc

    def _estimated_foreground_mask(self, sitk: Any, image: Any) -> Any:
        try:
            mask = sitk.OtsuThreshold(image, 0, 1, 128)
            connected_components = sitk.ConnectedComponent(mask)
            relabelled_components = sitk.RelabelComponent(connected_components)
            largest_component = sitk.Equal(relabelled_components, 1)
            return sitk.Cast(largest_component, sitk.sitkUInt8)
        except AttributeError as exc:
            raise PreprocessingDependencyError(
                "SimpleITK OtsuThreshold, ConnectedComponent, RelabelComponent, Equal, "
                "and Cast are required for automatic brain extraction"
            ) from exc
        except Exception as exc:
            raise PreprocessingError("Could not estimate a foreground brain mask") from exc

    def _mask_profile(self, sitk: Any, mask: Any) -> dict[str, Any] | None:
        array = self._image_array(sitk, mask)
        if array is None:
            return None

        foreground = np.isfinite(array) & (array > 0)
        return {
            "foreground_fraction": float(foreground.mean()),
            "foreground_voxels": int(foreground.sum()),
            "total_voxels": int(foreground.size),
        }

    def _mask_is_usable(self, profile: dict[str, Any] | None) -> bool:
        if profile is None:
            return False

        foreground_fraction = float(profile.get("foreground_fraction", 0.0))
        return 0.001 <= foreground_fraction <= 0.95

    def _write_mask(self, sitk: Any, mask: Any, temporary_output_path: Path, output_path: Path) -> None:
        try:
            sitk.WriteImage(mask, str(temporary_output_path), True)
            temporary_output_path.replace(output_path)
        except Exception as exc:
            raise PreprocessingError("Could not write brain mask output") from exc

    def _validated_spacing(self, spacing: tuple[float, float, float]) -> tuple[float, float, float]:
        if len(spacing) != 3:
            raise InvalidPreprocessingInputError("resample_to_spacing must contain exactly 3 values")

        clean_spacing = tuple(float(value) for value in spacing)
        if any(not math.isfinite(value) or value <= 0 for value in clean_spacing):
            raise InvalidPreprocessingInputError("resample_to_spacing values must be positive finite numbers")

        return clean_spacing

    def _image_summary(self, image: Any) -> dict[str, Any]:
        return {
            "size": list(image.GetSize()),
            "spacing": [float(value) for value in image.GetSpacing()],
            "origin": [float(value) for value in image.GetOrigin()],
            "direction": [float(value) for value in image.GetDirection()],
            "pixel_id": self._pixel_id(image),
        }

    def _pixel_id(self, image: Any) -> str | int | None:
        if hasattr(image, "GetPixelIDTypeAsString"):
            return image.GetPixelIDTypeAsString()
        if hasattr(image, "GetPixelID"):
            return image.GetPixelID()

        return None

    def _options_summary(self, options: PreprocessingOptions) -> dict[str, Any]:
        return {
            "reorient_to": options.reorient_to,
            "normalize_intensity": options.normalize_intensity,
            "resample_to_spacing": list(options.resample_to_spacing)
            if options.resample_to_spacing is not None
            else None,
            "crop_background": options.crop_background,
            "brain_extraction": options.brain_extraction,
        }
