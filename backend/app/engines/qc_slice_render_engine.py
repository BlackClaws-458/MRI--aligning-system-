from __future__ import annotations

import math
from dataclasses import dataclass
from importlib import import_module
from io import BytesIO
from pathlib import Path
from typing import Any, Mapping, Protocol

from app.engines.atlas_loader_engine import AtlasRegionRecord
from app.engines.coordinate_mapping_engine import PLANE_TO_AXIS, SUPPORTED_PLANES


ALLOWED_NIFTI_EXTENSIONS = (".nii", ".nii.gz")
DEFAULT_LABEL_OPACITY = 0.24


class QCSliceRenderError(Exception):
    """Base error raised when a scientific QC slice cannot be rendered."""


class QCSliceRenderDependencyError(QCSliceRenderError):
    """Raised when a rendering dependency is missing."""


class InvalidQCSliceInputError(QCSliceRenderError):
    """Raised when a QC render request contains invalid input."""


class QCSliceRenderReadError(QCSliceRenderError):
    """Raised when MRI or label data cannot be read for QC rendering."""


class CaseQCSlicePathRepository(Protocol):
    """Database boundary used when QC render file paths are loaded by case_id."""

    def get_viewer_file_paths(self, *, case_id: str) -> Mapping[str, str | None]:
        ...


@dataclass(frozen=True)
class RenderedQCSlice:
    """PNG image bytes for a frontend scientific QC slice."""

    case_id: str
    plane: str
    slice_index: int
    png_bytes: bytes


class QCSliceRenderEngine:
    """
    Renders the same style of MRI + label overlay used by backend QC tools.

    The frontend uses this PNG for scientific visual judgment. Numeric viewer
    slice data remains available separately for navigation and region lookup.
    """

    def __init__(
        self,
        *,
        regions: Mapping[int, AtlasRegionRecord] | None = None,
        case_viewer_path_repository: CaseQCSlicePathRepository | None = None,
    ) -> None:
        self.regions = dict(regions or {})
        self.case_viewer_path_repository = case_viewer_path_repository

    def render_slice(
        self,
        *,
        case_id: str,
        plane: str,
        slice_index: int,
        mri_file_path: str | Path | None = None,
        transformed_labels_path: str | Path | None = None,
        show_labels: bool = True,
        label_opacity: float = DEFAULT_LABEL_OPACITY,
    ) -> RenderedQCSlice:
        np = self._numpy()
        nib = self._nibabel()
        clean_case_id = self._validated_case_id(case_id)
        clean_plane = self._validated_plane(plane)
        clean_slice_index = self._coerce_index(slice_index, "slice_index")
        opacity = self._coerce_opacity(label_opacity)
        mri_path, labels_path = self._resolve_viewer_paths(
            case_id=clean_case_id,
            mri_file_path=mri_file_path,
            transformed_labels_path=transformed_labels_path,
        )
        axis_index = PLANE_TO_AXIS[clean_plane]

        mri_image = None
        label_image = None
        try:
            mri_image = nib.load(str(mri_path), mmap=True)
            anatomy = self._load_float_array(np, mri_image, "MRI image")
            spacing = self._image_spacing(mri_image)
            self._validate_slice_index(clean_plane, clean_slice_index, anatomy.shape)
            anatomy = self._normalize(np, anatomy)
            anatomy_slice = self._plane_slice(np, anatomy, axis_index, clean_slice_index)

            label_slice = None
            if labels_path is not None and show_labels:
                label_image = nib.load(str(labels_path), mmap=True)
                labels = self._load_label_array(np, label_image)
                if labels.shape != anatomy.shape:
                    raise QCSliceRenderReadError(
                        "MRI image and transformed labels must have matching dimensions for QC rendering"
                    )
                label_slice = self._plane_slice(np, labels, axis_index, clean_slice_index)

            png_bytes = self._render_png(
                np,
                anatomy_slice,
                label_slice,
                spacing=self._plane_spacing(spacing, axis_index),
                label_opacity=opacity,
            )
            return RenderedQCSlice(
                case_id=clean_case_id,
                plane=clean_plane,
                slice_index=clean_slice_index,
                png_bytes=png_bytes,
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
                raise InvalidQCSliceInputError(
                    "mri_file_path is required when no case repository is configured"
                )
            paths = self.case_viewer_path_repository.get_viewer_file_paths(case_id=case_id)
            mri_file_path = paths.get("mri_file_path") or paths.get("preprocessed_mri_path")
            transformed_labels_path = transformed_labels_path or paths.get("transformed_labels_path")

        if mri_file_path is None:
            raise InvalidQCSliceInputError(f"No MRI file path is available for case_id: {case_id}")

        mri_path = self._validated_nifti_path(mri_file_path, "MRI file")
        labels_path = (
            self._validated_nifti_path(transformed_labels_path, "transformed labels")
            if transformed_labels_path is not None
            else None
        )
        return mri_path, labels_path

    def _render_png(
        self,
        np: Any,
        anatomy: Any,
        labels: Any | None,
        *,
        spacing: tuple[float, float],
        label_opacity: float,
    ) -> bytes:
        Figure, FigureCanvas = self._matplotlib()
        anatomy, labels = self._crop_pair(np, anatomy, labels)
        height, width = anatomy.shape
        col_spacing, row_spacing = spacing
        physical_width = max(float(width) * col_spacing, 1.0e-6)
        physical_height = max(float(height) * row_spacing, 1.0e-6)
        aspect_ratio = physical_width / physical_height
        max_inches = 7.2
        if aspect_ratio >= 1.0:
            figure_size = (max_inches, max_inches / aspect_ratio)
        else:
            figure_size = (max_inches * aspect_ratio, max_inches)

        figure = Figure(figsize=figure_size, dpi=220, facecolor="black")
        FigureCanvas(figure)
        axis = figure.add_axes([0.0, 0.0, 1.0, 1.0])
        axis.set_facecolor("black")
        extent = [0.0, physical_width, 0.0, physical_height]
        axis.imshow(
            anatomy,
            cmap="gray",
            origin="lower",
            interpolation="bicubic",
            extent=extent,
            vmin=0.0,
            vmax=1.0,
        )
        if labels is not None:
            axis.imshow(
                self._label_rgba(np, labels, label_opacity),
                origin="lower",
                interpolation="nearest",
                extent=extent,
            )
            axis.imshow(
                self._boundary_rgba(np, labels),
                origin="lower",
                interpolation="nearest",
                extent=extent,
            )

        axis.set_xlim(0.0, physical_width)
        axis.set_ylim(0.0, physical_height)
        axis.set_aspect("equal")
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_axis_off()
        buffer = BytesIO()
        figure.savefig(buffer, format="png", dpi=220, facecolor="black", pad_inches=0)
        return buffer.getvalue()

    def _label_rgba(self, np: Any, labels: Any, label_opacity: float) -> Any:
        overlay = np.zeros((*labels.shape, 4), dtype=np.float32)
        for label_id in np.unique(labels):
            clean_label_id = int(label_id)
            if clean_label_id <= 0:
                continue
            red, green, blue = self._region_color(clean_label_id)
            mask = labels == clean_label_id
            overlay[mask, 0] = red
            overlay[mask, 1] = green
            overlay[mask, 2] = blue
            overlay[mask, 3] = label_opacity
        return overlay

    def _boundary_rgba(self, np: Any, labels: Any) -> Any:
        boundaries = self._label_boundaries(np, labels)
        overlay = np.zeros((*labels.shape, 4), dtype=np.float32)
        overlay[..., :3] = 1.0
        overlay[..., 3] = boundaries.astype(np.float32) * 0.45
        return overlay

    def _label_boundaries(self, np: Any, labels: Any) -> Any:
        boundaries = np.zeros(labels.shape, dtype=bool)
        for axis_index in (0, 1):
            first = [slice(None), slice(None)]
            second = [slice(None), slice(None)]
            first[axis_index] = slice(0, -1)
            second[axis_index] = slice(1, None)
            changed = labels[tuple(first)] != labels[tuple(second)]
            visible = (labels[tuple(first)] > 0) | (labels[tuple(second)] > 0)
            edge = changed & visible
            boundaries[tuple(first)] |= edge
            boundaries[tuple(second)] |= edge
        return boundaries

    def _crop_pair(self, np: Any, anatomy: Any, labels: Any | None, *, padding: int = 12) -> tuple[Any, Any | None]:
        crop_source = labels > 0 if labels is not None else anatomy > 0
        coordinates = np.argwhere(crop_source)
        if coordinates.size == 0:
            return anatomy, labels

        row_min, col_min = coordinates.min(axis=0)
        row_max, col_max = coordinates.max(axis=0)
        row_min = max(0, int(row_min) - padding)
        col_min = max(0, int(col_min) - padding)
        row_max = min(anatomy.shape[0] - 1, int(row_max) + padding)
        col_max = min(anatomy.shape[1] - 1, int(col_max) + padding)
        anatomy_crop = anatomy[row_min : row_max + 1, col_min : col_max + 1]
        labels_crop = labels[row_min : row_max + 1, col_min : col_max + 1] if labels is not None else None
        return anatomy_crop, labels_crop

    def _load_float_array(self, np: Any, image: Any, label: str) -> Any:
        try:
            data = np.nan_to_num(np.asanyarray(image.dataobj), nan=0.0, posinf=0.0, neginf=0.0)
        except Exception as exc:
            raise QCSliceRenderReadError(f"Could not read {label}") from exc
        while data.ndim > 3:
            data = data[..., 0]
        if data.ndim != 3:
            raise QCSliceRenderReadError(f"{label} must be 3D; found {data.ndim} dimensions")
        return data.astype(np.float32)

    def _load_label_array(self, np: Any, image: Any) -> Any:
        data = self._load_float_array(np, image, "transformed labels")
        return np.rint(data).astype(np.uint16)

    def _normalize(self, np: Any, data: Any) -> Any:
        finite_nonzero = data[np.isfinite(data) & (data != 0)]
        if finite_nonzero.size == 0:
            return np.zeros(data.shape, dtype=np.float32)
        low, high = np.percentile(finite_nonzero, (1, 99))
        if high <= low:
            high = low + 1.0
        return np.clip((data - low) / (high - low), 0.0, 1.0).astype(np.float32)

    def _plane_slice(self, np: Any, volume: Any, axis_index: int, slice_index: int) -> Any:
        return np.rot90(np.take(volume, slice_index, axis=axis_index))

    def _plane_spacing(self, spacing: tuple[float, float, float], axis_index: int) -> tuple[float, float]:
        if axis_index == 0:
            return spacing[1], spacing[2]
        if axis_index == 1:
            return spacing[0], spacing[2]
        return spacing[0], spacing[1]

    def _image_spacing(self, image: Any) -> tuple[float, float, float]:
        zooms = getattr(getattr(image, "header", None), "get_zooms", lambda: ())()
        spacing = tuple(float(value) for value in zooms[:3])
        if len(spacing) != 3 or any(value <= 0 or not math.isfinite(value) for value in spacing):
            return 1.0, 1.0, 1.0
        return spacing

    def _validate_slice_index(self, plane: str, slice_index: int, dimensions: tuple[int, int, int]) -> None:
        axis_index = PLANE_TO_AXIS[plane]
        max_slice_index = dimensions[axis_index] - 1
        if slice_index < 0 or slice_index > max_slice_index:
            raise InvalidQCSliceInputError(
                f"{plane} slice_index must be between 0 and {max_slice_index}"
            )

    def _region_color(self, label_id: int) -> tuple[float, float, float]:
        region = self.regions.get(label_id)
        if region is not None and region.color:
            return self._parse_hex_color(region.color)
        hue = (label_id * 0.61803398875) % 1.0
        return self._hsv_to_rgb(hue, 0.58, 0.94)

    def _parse_hex_color(self, color: str) -> tuple[float, float, float]:
        clean = color.strip().lstrip("#")
        if len(clean) != 6:
            return self._hsv_to_rgb(0.56, 0.58, 0.94)
        try:
            return (
                int(clean[0:2], 16) / 255.0,
                int(clean[2:4], 16) / 255.0,
                int(clean[4:6], 16) / 255.0,
            )
        except ValueError:
            return self._hsv_to_rgb(0.56, 0.58, 0.94)

    def _hsv_to_rgb(self, hue: float, saturation: float, value: float) -> tuple[float, float, float]:
        chroma = value * saturation
        sector = (hue * 6.0) % 6.0
        x = chroma * (1.0 - abs(sector % 2.0 - 1.0))
        if 0.0 <= sector < 1.0:
            red, green, blue = chroma, x, 0.0
        elif 1.0 <= sector < 2.0:
            red, green, blue = x, chroma, 0.0
        elif 2.0 <= sector < 3.0:
            red, green, blue = 0.0, chroma, x
        elif 3.0 <= sector < 4.0:
            red, green, blue = 0.0, x, chroma
        elif 4.0 <= sector < 5.0:
            red, green, blue = x, 0.0, chroma
        else:
            red, green, blue = chroma, 0.0, x
        match = value - chroma
        return red + match, green + match, blue + match

    def _validated_case_id(self, case_id: str) -> str:
        clean_case_id = str(case_id).strip()
        if not clean_case_id:
            raise InvalidQCSliceInputError("case_id is required")
        if any(separator in clean_case_id for separator in ("\\", "/", "..")):
            raise InvalidQCSliceInputError("case_id must not contain path separators")
        return clean_case_id

    def _validated_plane(self, plane: str) -> str:
        clean_plane = str(plane).strip().lower()
        if clean_plane not in SUPPORTED_PLANES:
            raise InvalidQCSliceInputError(
                f"Plane must be one of: {', '.join(SUPPORTED_PLANES)}"
            )
        return clean_plane

    def _validated_nifti_path(self, nifti_path: str | Path, label: str) -> Path:
        path = Path(nifti_path)
        lower_name = path.name.lower()
        if not any(lower_name.endswith(extension) for extension in ALLOWED_NIFTI_EXTENSIONS):
            raise InvalidQCSliceInputError(f"{label} must be a .nii or .nii.gz file")
        if not path.exists():
            raise InvalidQCSliceInputError(f"{label} does not exist: {path}")
        if not path.is_file():
            raise InvalidQCSliceInputError(f"{label} path is not a file: {path}")
        return path

    def _coerce_index(self, value: Any, label: str) -> int:
        if isinstance(value, bool):
            raise InvalidQCSliceInputError(f"{label} must be an integer")
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            if not math.isfinite(value) or not value.is_integer():
                raise InvalidQCSliceInputError(f"{label} must be an integer")
            return int(value)
        if isinstance(value, str):
            clean_value = value.strip()
            if not clean_value:
                raise InvalidQCSliceInputError(f"{label} must be an integer")
            try:
                return int(clean_value)
            except ValueError as exc:
                raise InvalidQCSliceInputError(f"{label} must be an integer") from exc
        raise InvalidQCSliceInputError(f"{label} must be an integer")

    def _coerce_opacity(self, value: Any) -> float:
        try:
            opacity = float(value)
        except (TypeError, ValueError) as exc:
            raise InvalidQCSliceInputError("label_opacity must be numeric") from exc
        if not math.isfinite(opacity):
            raise InvalidQCSliceInputError("label_opacity must be finite")
        return max(0.0, min(1.0, opacity))

    def _numpy(self) -> Any:
        try:
            return import_module("numpy")
        except ModuleNotFoundError as exc:
            raise QCSliceRenderDependencyError(
                "NumPy is required to render QC slices. Install the backend dependencies."
            ) from exc

    def _nibabel(self) -> Any:
        try:
            return import_module("nibabel")
        except ModuleNotFoundError as exc:
            raise QCSliceRenderDependencyError(
                "NiBabel is required to render QC slices. Install the backend dependencies."
            ) from exc

    def _matplotlib(self) -> tuple[Any, Any]:
        try:
            matplotlib = import_module("matplotlib")
            matplotlib.use("Agg", force=True)
            return (
                import_module("matplotlib.figure").Figure,
                import_module("matplotlib.backends.backend_agg").FigureCanvasAgg,
            )
        except ModuleNotFoundError as exc:
            raise QCSliceRenderDependencyError(
                "Matplotlib is required to render scientific QC slices. Install the backend dependencies."
            ) from exc
