from __future__ import annotations

import math
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, Mapping, Protocol

from app.engines.atlas_loader_engine import AtlasRegionRecord
from app.engines.coordinate_mapping_engine import PLANE_TO_AXIS, SUPPORTED_PLANES, SliceInfo


ALLOWED_NIFTI_EXTENSIONS = (".nii", ".nii.gz")
DISPLAY_ORIENTATIONS = {
    "axial": {"top": "A", "bottom": "P", "left": "L", "right": "R"},
    "coronal": {"top": "D", "bottom": "V", "left": "L", "right": "R"},
    "sagittal": {"top": "D", "bottom": "V", "left": "A", "right": "P"},
}


class ViewerDataError(Exception):
    """Base error raised by the viewer data engine."""


class ViewerDataDependencyError(ViewerDataError):
    """Raised when NiBabel is not installed in the runtime environment."""


class InvalidViewerDataInputError(ViewerDataError):
    """Raised when viewer data receives invalid paths or slice parameters."""


class ViewerDataReadError(ViewerDataError):
    """Raised when MRI or label slice data cannot be read safely."""


class CaseViewerPathRepository(Protocol):
    """Database boundary used when viewer file paths are loaded by case_id."""

    def get_viewer_file_paths(self, *, case_id: str) -> Mapping[str, str | None]:
        ...


@dataclass(frozen=True)
class ImageSlicePayload:
    """Normalized 2D MRI slice payload for frontend rendering."""

    values: list[list[int]]
    width: int
    height: int
    source_min: float
    source_max: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "values": self.values,
            "width": self.width,
            "height": self.height,
            "source_min": self.source_min,
            "source_max": self.source_max,
        }


@dataclass(frozen=True)
class LabelOverlayPayload:
    """2D transformed-label slice payload for frontend overlay rendering."""

    label_ids: list[list[int]]
    width: int
    height: int
    color_table: dict[int, str | None]
    region_names: dict[int, str | None]

    def to_dict(self) -> dict[str, Any]:
        return {
            "label_ids": self.label_ids,
            "width": self.width,
            "height": self.height,
            "color_table": {str(label_id): color for label_id, color in self.color_table.items()},
            "region_names": {str(label_id): name for label_id, name in self.region_names.items()},
        }


@dataclass(frozen=True)
class ViewerSliceResult:
    """Engine 10 output returned to the frontend/API layer."""

    case_id: str
    plane: str
    slice_index: int
    current_slice: SliceInfo
    mri_slice: ImageSlicePayload
    label_overlay_slice: LabelOverlayPayload | None
    mri_file_path: str
    transformed_labels_path: str | None
    overlay_available: bool
    display_orientation: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "plane": self.plane,
            "slice_index": self.slice_index,
            "current_slice": self.current_slice.to_dict(),
            "mri_slice": self.mri_slice.to_dict(),
            "label_overlay_slice": self.label_overlay_slice.to_dict()
            if self.label_overlay_slice is not None
            else None,
            "mri_file_path": self.mri_file_path,
            "transformed_labels_path": self.transformed_labels_path,
            "overlay_available": self.overlay_available,
            "display_orientation": self.display_orientation,
        }


class ViewerDataEngine:
    """
    Prepares lightweight 2D MRI and atlas-overlay slice data for the frontend.

    Receives:
        case_id, MRI path, optional transformed labels path, plane, and slice index.

    Returns:
        ViewerSliceResult with normalized MRI slice data and optional label overlay data.
        Full 3D MRI/label arrays are never returned.
    """

    def __init__(
        self,
        *,
        regions: Mapping[int, AtlasRegionRecord] | None = None,
        case_viewer_path_repository: CaseViewerPathRepository | None = None,
        nibabel_module: Any | None = None,
    ) -> None:
        self.regions = dict(regions or {})
        self.case_viewer_path_repository = case_viewer_path_repository
        self._nibabel_module = nibabel_module

    def get_slice(
        self,
        *,
        case_id: str,
        plane: str,
        slice_index: int,
        mri_file_path: str | Path | None = None,
        transformed_labels_path: str | Path | None = None,
        regions: Mapping[int, AtlasRegionRecord] | None = None,
    ) -> ViewerSliceResult:
        clean_case_id = self._validated_case_id(case_id)
        clean_plane = self._validated_plane(plane)
        clean_slice_index = self._coerce_index(slice_index, "slice_index")
        mri_path, labels_path = self._resolve_viewer_paths(
            case_id=clean_case_id,
            mri_file_path=mri_file_path,
            transformed_labels_path=transformed_labels_path,
        )
        nib = self._nibabel()

        mri_image = None
        label_image = None
        try:
            mri_image = nib.load(str(mri_path), mmap=True)
            mri_dimensions = self._image_dimensions(mri_image, "MRI image")
            current_slice = self._slice_info(clean_plane, clean_slice_index, mri_dimensions)
            mri_slice_values = self._extract_2d_slice(mri_image.dataobj, clean_plane, clean_slice_index)
            mri_slice = self._build_mri_slice_payload(mri_slice_values)

            label_overlay_slice = None
            if labels_path is not None:
                label_image = nib.load(str(labels_path), mmap=True)
                label_dimensions = self._image_dimensions(label_image, "transformed label image")
                if label_dimensions != mri_dimensions:
                    raise ViewerDataReadError(
                        "MRI image and transformed labels must have matching dimensions for viewer overlay"
                    )

                label_slice_values = self._extract_2d_slice(
                    label_image.dataobj,
                    clean_plane,
                    clean_slice_index,
                )
                label_overlay_slice = self._build_label_overlay_payload(
                    label_slice_values,
                    regions if regions is not None else self.regions,
                )

            return ViewerSliceResult(
                case_id=clean_case_id,
                plane=clean_plane,
                slice_index=clean_slice_index,
                current_slice=current_slice,
                mri_slice=mri_slice,
                label_overlay_slice=label_overlay_slice,
                mri_file_path=str(mri_path),
                transformed_labels_path=str(labels_path) if labels_path is not None else None,
                overlay_available=label_overlay_slice is not None,
                display_orientation=DISPLAY_ORIENTATIONS[clean_plane],
            )
        finally:
            if mri_image is not None and hasattr(mri_image, "uncache"):
                mri_image.uncache()
            if label_image is not None and hasattr(label_image, "uncache"):
                label_image.uncache()

    def _resolve_viewer_paths(
        self,
        *,
        case_id: str,
        mri_file_path: str | Path | None,
        transformed_labels_path: str | Path | None,
    ) -> tuple[Path, Path | None]:
        if mri_file_path is None:
            if self.case_viewer_path_repository is None:
                raise InvalidViewerDataInputError(
                    "mri_file_path is required when no case repository is configured"
                )

            paths = self.case_viewer_path_repository.get_viewer_file_paths(case_id=case_id)
            mri_file_path = paths.get("mri_file_path") or paths.get("preprocessed_mri_path")
            transformed_labels_path = transformed_labels_path or paths.get("transformed_labels_path")

        if mri_file_path is None:
            raise InvalidViewerDataInputError(f"No MRI file path is available for case_id: {case_id}")

        mri_path = self._validated_nifti_path(mri_file_path, "MRI file")
        labels_path = (
            self._validated_nifti_path(transformed_labels_path, "transformed labels")
            if transformed_labels_path is not None
            else None
        )

        return mri_path, labels_path

    def _validated_case_id(self, case_id: str) -> str:
        clean_case_id = str(case_id).strip()
        if not clean_case_id:
            raise InvalidViewerDataInputError("case_id is required")
        if any(separator in clean_case_id for separator in ("\\", "/", "..")):
            raise InvalidViewerDataInputError("case_id must not contain path separators")

        return clean_case_id

    def _validated_nifti_path(self, nifti_path: str | Path, label: str) -> Path:
        path = Path(nifti_path)
        lower_name = path.name.lower()

        if not any(lower_name.endswith(extension) for extension in ALLOWED_NIFTI_EXTENSIONS):
            raise InvalidViewerDataInputError(f"{label} must be a .nii or .nii.gz file")
        if not path.exists():
            raise InvalidViewerDataInputError(f"{label} does not exist: {path}")
        if not path.is_file():
            raise InvalidViewerDataInputError(f"{label} path is not a file: {path}")

        return path

    def _nibabel(self) -> Any:
        if self._nibabel_module is not None:
            return self._nibabel_module

        try:
            self._nibabel_module = import_module("nibabel")
        except ModuleNotFoundError as exc:
            raise ViewerDataDependencyError(
                "NiBabel is required for Engine 10. Install it with the backend dependencies."
            ) from exc

        return self._nibabel_module

    def _image_dimensions(self, image: Any, label: str) -> tuple[int, int, int]:
        shape = getattr(image, "shape", None)
        if shape is None:
            raise ViewerDataReadError(f"{label} shape could not be read")
        if len(shape) != 3:
            raise ViewerDataReadError(f"{label} must be 3D; found {len(shape)} dimensions")

        dimensions = tuple(int(value) for value in shape)
        if any(value <= 0 for value in dimensions):
            raise ViewerDataReadError(f"{label} dimensions must be positive")

        return dimensions[0], dimensions[1], dimensions[2]

    def _slice_info(
        self,
        plane: str,
        slice_index: int,
        dimensions: tuple[int, int, int],
    ) -> SliceInfo:
        axis = PLANE_TO_AXIS[plane]
        max_slice_index = dimensions[axis] - 1
        if slice_index < 0 or slice_index > max_slice_index:
            raise InvalidViewerDataInputError(
                f"{plane} slice_index must be between 0 and {max_slice_index}"
            )

        return SliceInfo(
            plane=plane,
            axis=axis,
            slice_index=slice_index,
            max_slice_index=max_slice_index,
        )

    def _extract_2d_slice(self, data_object: Any, plane: str, slice_index: int) -> list[list[Any]]:
        try:
            if plane == "sagittal":
                raw_slice = data_object[slice_index, :, :]
            elif plane == "coronal":
                raw_slice = data_object[:, slice_index, :]
            else:
                raw_slice = data_object[:, :, slice_index]
        except Exception as exc:
            raise ViewerDataReadError(f"Could not read {plane} slice {slice_index}") from exc

        slice_values = self._to_nested_list(raw_slice)
        slice_values = self._to_standard_display_orientation(slice_values, plane)
        self._validate_2d_slice(slice_values)
        return slice_values

    def _to_standard_display_orientation(
        self,
        slice_values: list[list[Any]],
        plane: str,
    ) -> list[list[Any]]:
        """
        Convert raw NIfTI matrix order into anatomical viewer order.

        This changes only the 2D display payload. MRI and labels receive the
        same operation, while saved registration artifacts stay untouched.
        """
        self._validate_2d_slice(slice_values)
        transposed = [list(row) for row in zip(*slice_values)]
        dorsal_or_anterior_first = list(reversed(transposed))
        if plane == "sagittal":
            return [list(reversed(row)) for row in dorsal_or_anterior_first]

        return dorsal_or_anterior_first

    def _build_mri_slice_payload(self, slice_values: list[list[Any]]) -> ImageSlicePayload:
        numeric_values = self._to_float_grid(slice_values, "MRI slice")
        finite_values = [
            value
            for row in numeric_values
            for value in row
            if math.isfinite(value)
        ]
        if not finite_values:
            raise ViewerDataReadError("MRI slice contains no finite values")

        source_min = min(finite_values)
        source_max = max(finite_values)
        if math.isclose(source_min, source_max):
            normalized = [
                [0 if math.isfinite(value) else 0 for value in row]
                for row in numeric_values
            ]
        else:
            scale = 255.0 / (source_max - source_min)
            normalized = [
                [
                    self._clamp_uint8((value - source_min) * scale)
                    if math.isfinite(value)
                    else 0
                    for value in row
                ]
                for row in numeric_values
            ]

        height = len(normalized)
        width = len(normalized[0])
        return ImageSlicePayload(
            values=normalized,
            width=width,
            height=height,
            source_min=source_min,
            source_max=source_max,
        )

    def _build_label_overlay_payload(
        self,
        slice_values: list[list[Any]],
        regions: Mapping[int, AtlasRegionRecord],
    ) -> LabelOverlayPayload:
        label_ids = self._to_label_grid(slice_values)
        present_label_ids = sorted({label_id for row in label_ids for label_id in row})
        color_table = {
            label_id: regions[label_id].color if label_id in regions else None
            for label_id in present_label_ids
        }
        region_names = {
            label_id: regions[label_id].name if label_id in regions else None
            for label_id in present_label_ids
        }

        height = len(label_ids)
        width = len(label_ids[0])
        return LabelOverlayPayload(
            label_ids=label_ids,
            width=width,
            height=height,
            color_table=color_table,
            region_names=region_names,
        )

    def _to_nested_list(self, value: Any) -> list[list[Any]]:
        if hasattr(value, "tolist"):
            value = value.tolist()

        if not isinstance(value, list):
            value = list(value)

        value = [row if isinstance(row, list) else list(row) for row in value]

        return value

    def _validate_2d_slice(self, slice_values: list[list[Any]]) -> None:
        if not slice_values or not all(isinstance(row, list) for row in slice_values):
            raise ViewerDataReadError("Slice data must be a non-empty 2D array")

        width = len(slice_values[0])
        if width == 0:
            raise ViewerDataReadError("Slice data must not have empty rows")
        if any(len(row) != width for row in slice_values):
            raise ViewerDataReadError("Slice rows must all have the same length")

    def _to_float_grid(self, slice_values: list[list[Any]], label: str) -> list[list[float]]:
        try:
            return [[float(value) for value in row] for row in slice_values]
        except (TypeError, ValueError) as exc:
            raise ViewerDataReadError(f"{label} contains non-numeric values") from exc

    def _to_label_grid(self, slice_values: list[list[Any]]) -> list[list[int]]:
        label_grid: list[list[int]] = []
        for row in slice_values:
            label_row: list[int] = []
            for value in row:
                try:
                    numeric_value = float(value)
                except (TypeError, ValueError) as exc:
                    raise ViewerDataReadError(f"Label overlay contains non-numeric value: {value}") from exc

                if not math.isfinite(numeric_value):
                    raise ViewerDataReadError("Label overlay contains non-finite value")
                rounded_value = int(round(numeric_value))
                if not math.isclose(numeric_value, float(rounded_value), abs_tol=1e-6):
                    raise ViewerDataReadError(
                        "Label overlay contains non-integer value; verify nearest-neighbor label transformation"
                    )
                if rounded_value < 0:
                    raise ViewerDataReadError("Label overlay must not contain negative label IDs")

                label_row.append(rounded_value)
            label_grid.append(label_row)

        return label_grid

    def _validated_plane(self, plane: str) -> str:
        clean_plane = str(plane).strip().lower()
        if clean_plane not in SUPPORTED_PLANES:
            raise InvalidViewerDataInputError(
                f"Plane must be one of: {', '.join(SUPPORTED_PLANES)}"
            )

        return clean_plane

    def _coerce_index(self, value: Any, label: str) -> int:
        if isinstance(value, bool):
            raise InvalidViewerDataInputError(f"{label} must be an integer")
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            if not math.isfinite(value) or not value.is_integer():
                raise InvalidViewerDataInputError(f"{label} must be an integer")
            return int(value)
        if isinstance(value, str):
            clean_value = value.strip()
            if not clean_value:
                raise InvalidViewerDataInputError(f"{label} must be an integer")
            try:
                return int(clean_value)
            except ValueError as exc:
                raise InvalidViewerDataInputError(f"{label} must be an integer") from exc

        raise InvalidViewerDataInputError(f"{label} must be an integer")

    def _clamp_uint8(self, value: float) -> int:
        return max(0, min(255, int(round(value))))
