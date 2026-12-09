from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, Mapping, Protocol

import numpy as np


TRANSFORMING_LABELS_STATUS = "Transforming Labels"
LABEL_TRANSFORMATION_COMPLETED_STATUS = "Label Transformation Completed"
LABEL_TRANSFORMATION_FAILED_STATUS = "Label Transformation Failed"
LABEL_INTERPOLATOR = "nearestNeighbor"
ALLOWED_NIFTI_EXTENSIONS = (".nii", ".nii.gz")


class LabelTransformationError(Exception):
    """Base error raised by the atlas label transformation engine."""


class LabelTransformationDependencyError(LabelTransformationError):
    """Raised when ANTsPy is not installed in the runtime environment."""


class InvalidLabelTransformationInputError(LabelTransformationError):
    """Raised when label transformation receives invalid paths or parameters."""


class LabelTransformationBackendError(LabelTransformationError):
    """Raised when ANTsPy fails or returns incomplete output."""


class CaseLabelTransformationRepository(Protocol):
    """Database boundary used by Engine 7 to persist transformed label outputs."""

    def update_label_transformation_status(
        self,
        *,
        case_id: str,
        status: str,
        message: str | None = None,
    ) -> None:
        ...

    def save_transformed_labels_result(
        self,
        *,
        case_id: str,
        transformed_labels_path: str,
        status: str,
        transformation_summary: dict[str, Any],
    ) -> None:
        ...


@dataclass(frozen=True)
class LabelTransformationResult:
    """Engine 7 output passed to viewer and region lookup engines."""

    case_id: str
    atlas_labels_path: str
    target_mri_path: str
    transformed_labels_path: str
    transform_paths: list[str]
    interpolation: str
    status: str
    transformation_summary: dict[str, Any]


class AtlasLabelTransformationEngine:
    """
    Maps atlas label IDs from reference space onto the uploaded/preprocessed MRI space.

    Receives:
        atlas_labels_path: label/annotation volume in reference atlas space.
        target_mri_path: MRI volume whose voxel grid should receive labels.
        inverse_transform_paths: transforms from reference space back to target MRI space.

    Returns:
        LabelTransformationResult with transformed_labels.nii.gz path.

    Scientific restriction:
        Label images are transformed with nearest-neighbor interpolation only,
        so integer anatomical region IDs are preserved.
    """

    def __init__(
        self,
        *,
        results_root: str | Path,
        label_repository: CaseLabelTransformationRepository | None = None,
        antspy_module: Any | None = None,
    ) -> None:
        self.results_root = Path(results_root)
        self.label_repository = label_repository
        self._antspy_module = antspy_module

    def transform_labels(
        self,
        *,
        case_id: str,
        atlas_labels_path: str | Path,
        target_mri_path: str | Path,
        inverse_transform_paths: list[str | Path],
        label_id_mapping: Mapping[int, int] | None = None,
        detail_level: str = "full",
    ) -> LabelTransformationResult:
        clean_case_id = self._validated_case_id(case_id)
        labels_path = self._validated_nifti_path(atlas_labels_path, "atlas labels")
        target_path = self._validated_nifti_path(target_mri_path, "target MRI")
        transform_paths = self._validated_transform_paths(inverse_transform_paths)
        ants = self._antspy()

        case_results_dir = self.results_root / f"case_{clean_case_id}"
        output_path = case_results_dir / "transformed_labels.nii.gz"
        temporary_output_path = case_results_dir / ".transformed_labels.writing.nii.gz"
        case_results_dir_existed = case_results_dir.exists()
        output_path_existed = output_path.exists()
        output_path_written = False

        self._update_status(clean_case_id, TRANSFORMING_LABELS_STATUS)

        try:
            case_results_dir.mkdir(parents=True, exist_ok=True)

            target_image = ants.image_read(str(target_path))
            label_image = ants.image_read(str(labels_path))
            transformed_label_image = self._apply_inverse_transforms(
                ants=ants,
                target_image=target_image,
                label_image=label_image,
                transform_paths=transform_paths,
            )
            remapped_voxel_count = 0
            if label_id_mapping:
                transformed_label_image, remapped_voxel_count = self._remap_label_ids(
                    transformed_label_image,
                    label_id_mapping,
                )
            self._write_transformed_labels(ants, transformed_label_image, temporary_output_path)
            temporary_output_path.replace(output_path)
            output_path_written = True

            summary = {
                "backend": "antspy",
                "atlas_labels_path": str(labels_path),
                "target_mri_path": str(target_path),
                "transform_paths": transform_paths,
                "interpolation": LABEL_INTERPOLATOR,
                "detail_level": detail_level,
                "label_id_mapping_applied": bool(label_id_mapping),
                "remapped_voxel_count": remapped_voxel_count,
                "note": (
                    "Transforms are inverse registration transforms, mapping reference atlas space "
                    "back to uploaded/preprocessed MRI space. Nearest-neighbor interpolation preserves "
                    "integer region IDs."
                ),
            }
            result = LabelTransformationResult(
                case_id=clean_case_id,
                atlas_labels_path=str(labels_path),
                target_mri_path=str(target_path),
                transformed_labels_path=str(output_path),
                transform_paths=transform_paths,
                interpolation=LABEL_INTERPOLATOR,
                status=LABEL_TRANSFORMATION_COMPLETED_STATUS,
                transformation_summary=summary,
            )

            if self.label_repository is not None:
                self.label_repository.save_transformed_labels_result(
                    case_id=result.case_id,
                    transformed_labels_path=result.transformed_labels_path,
                    status=result.status,
                    transformation_summary=result.transformation_summary,
                )

            return result
        except Exception as exc:
            self._cleanup_failed_transformation(
                temporary_output_path=temporary_output_path,
                output_path=output_path,
                output_path_written=output_path_written,
                output_path_existed=output_path_existed,
                case_results_dir=case_results_dir,
                case_results_dir_existed=case_results_dir_existed,
            )
            self._update_failed_status(clean_case_id, str(exc))
            raise

    def _validated_case_id(self, case_id: str) -> str:
        clean_case_id = str(case_id).strip()
        if not clean_case_id:
            raise InvalidLabelTransformationInputError("case_id is required")
        if any(separator in clean_case_id for separator in ("\\", "/", "..")):
            raise InvalidLabelTransformationInputError("case_id must not contain path separators")

        return clean_case_id

    def _validated_nifti_path(self, nifti_path: str | Path, label: str) -> Path:
        path = Path(nifti_path)
        lower_name = path.name.lower()

        if not any(lower_name.endswith(extension) for extension in ALLOWED_NIFTI_EXTENSIONS):
            raise InvalidLabelTransformationInputError(f"{label} must be a .nii or .nii.gz file")
        if not path.exists():
            raise InvalidLabelTransformationInputError(f"{label} does not exist: {path}")
        if not path.is_file():
            raise InvalidLabelTransformationInputError(f"{label} path is not a file: {path}")

        return path

    def _validated_transform_paths(self, transform_paths: list[str | Path]) -> list[str]:
        if not transform_paths:
            raise InvalidLabelTransformationInputError(
                "inverse_transform_paths is required for atlas label transformation"
            )

        clean_paths: list[str] = []
        for transform_path in transform_paths:
            path = Path(transform_path)
            if not path.exists():
                raise InvalidLabelTransformationInputError(f"Transform file does not exist: {path}")
            if not path.is_file():
                raise InvalidLabelTransformationInputError(f"Transform path is not a file: {path}")
            clean_paths.append(str(path))

        return clean_paths

    def _antspy(self) -> Any:
        if self._antspy_module is not None:
            return self._antspy_module

        try:
            self._antspy_module = import_module("ants")
        except ModuleNotFoundError as exc:
            raise LabelTransformationDependencyError(
                "ANTsPy is required for Engine 7. Install antspyx with the backend dependencies."
            ) from exc

        return self._antspy_module

    def _apply_inverse_transforms(
        self,
        *,
        ants: Any,
        target_image: Any,
        label_image: Any,
        transform_paths: list[str],
    ) -> Any:
        try:
            transformed_label_image = ants.apply_transforms(
                fixed=target_image,
                moving=label_image,
                transformlist=transform_paths,
                interpolator=LABEL_INTERPOLATOR,
            )
        except Exception as exc:
            raise LabelTransformationBackendError("ANTsPy could not transform atlas labels") from exc

        if transformed_label_image is None:
            raise LabelTransformationBackendError("ANTsPy did not return transformed label image")

        return transformed_label_image

    def _remap_label_ids(
        self,
        label_image: Any,
        label_id_mapping: Mapping[int, int],
    ) -> tuple[Any, int]:
        clean_mapping: dict[int, int] = {}
        for source_id, target_id in label_id_mapping.items():
            source = int(source_id)
            target = int(target_id)
            if source <= 0 or target <= 0:
                raise InvalidLabelTransformationInputError(
                    "Label ID mappings must contain positive source and target IDs"
                )
            clean_mapping[source] = target

        try:
            values = np.rint(np.asarray(label_image.numpy())).astype(np.int32)
            remapped = values.copy()
            remapped_voxel_count = 0
            for source_id, target_id in clean_mapping.items():
                source_mask = values == source_id
                remapped_voxel_count += int(np.count_nonzero(source_mask))
                remapped[source_mask] = target_id
            return label_image.new_image_like(remapped.astype(np.float32)), remapped_voxel_count
        except InvalidLabelTransformationInputError:
            raise
        except Exception as exc:
            raise LabelTransformationBackendError(
                "ANTsPy could not restrict transformed labels to trusted parent regions"
            ) from exc

    def _write_transformed_labels(self, ants: Any, label_image: Any, output_path: Path) -> None:
        try:
            ants.image_write(label_image, str(output_path))
        except Exception as exc:
            raise LabelTransformationBackendError("ANTsPy could not write transformed labels") from exc

        if not output_path.exists():
            raise LabelTransformationBackendError("Transformed label output was not written")

    def _update_status(self, case_id: str, status: str) -> None:
        if self.label_repository is not None:
            self.label_repository.update_label_transformation_status(
                case_id=case_id,
                status=status,
                message=None,
            )

    def _update_failed_status(self, case_id: str, message: str) -> None:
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

    def _cleanup_failed_transformation(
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
