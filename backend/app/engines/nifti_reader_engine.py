from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any


ALLOWED_NIFTI_EXTENSIONS = (".nii", ".nii.gz")


class NiftiReaderError(Exception):
    """Base error raised by the NIfTI reading engine."""


class NiftiFileNotFoundError(NiftiReaderError):
    """Raised when the requested NIfTI file does not exist."""


class InvalidNiftiPathError(NiftiReaderError):
    """Raised when the path is not a supported NIfTI file path."""


class NiftiDependencyError(NiftiReaderError):
    """Raised when NiBabel is not installed in the runtime environment."""


@dataclass(frozen=True)
class NiftiMetadataResult:
    """Engine 2 output returned to the validation/API layer."""

    file_path: str
    file_name: str
    file_size_bytes: int
    metadata: dict[str, Any]
    dimensions: tuple[int, ...]
    spacing: tuple[float, ...]
    affine_matrix: list[list[float]]
    orientation: tuple[str, ...]


class NiftiReaderEngine:
    """
    Reads NIfTI header/geometry metadata without loading the full voxel array.

    Receives:
        Path to a saved .nii or .nii.gz file from Engine 1.

    Returns:
        NiftiMetadataResult containing dimensions, spacing, affine, orientation,
        and JSON-friendly metadata summary for later database storage.
    """

    def __init__(self, *, nibabel_module: Any | None = None) -> None:
        self._nibabel_module = nibabel_module

    def read_metadata(self, nifti_path: str | Path) -> NiftiMetadataResult:
        path = self._validated_path(nifti_path)
        nib = self._nibabel()

        try:
            image = nib.load(str(path), mmap=True)
        except Exception as exc:
            raise NiftiReaderError(f"Could not read NIfTI file: {path}") from exc

        try:
            header = image.header
            dimensions = self._read_dimensions(image)
            spacing = self._read_spacing(header, len(dimensions))
            affine_matrix = self._read_affine_matrix(image)
            orientation = self._read_orientation(nib, affine_matrix)
            metadata = self._build_metadata(
                path=path,
                image=image,
                header=header,
                dimensions=dimensions,
                spacing=spacing,
                orientation=orientation,
            )

            return NiftiMetadataResult(
                file_path=str(path),
                file_name=path.name,
                file_size_bytes=path.stat().st_size,
                metadata=metadata,
                dimensions=dimensions,
                spacing=spacing,
                affine_matrix=affine_matrix,
                orientation=orientation,
            )
        finally:
            if hasattr(image, "uncache"):
                image.uncache()

    def _validated_path(self, nifti_path: str | Path) -> Path:
        path = Path(nifti_path)
        lower_name = path.name.lower()

        if not any(lower_name.endswith(extension) for extension in ALLOWED_NIFTI_EXTENSIONS):
            raise InvalidNiftiPathError("Only .nii and .nii.gz files can be read")
        if not path.exists():
            raise NiftiFileNotFoundError(f"NIfTI file does not exist: {path}")
        if not path.is_file():
            raise InvalidNiftiPathError(f"NIfTI path is not a file: {path}")

        return path

    def _nibabel(self) -> Any:
        if self._nibabel_module is not None:
            return self._nibabel_module

        try:
            self._nibabel_module = import_module("nibabel")
        except ModuleNotFoundError as exc:
            raise NiftiDependencyError(
                "NiBabel is required for Engine 2. Install it with the backend dependencies."
            ) from exc

        return self._nibabel_module

    def _read_dimensions(self, image: Any) -> tuple[int, ...]:
        shape = getattr(image, "shape", None)
        if shape is None:
            raise NiftiReaderError("NIfTI image shape could not be read")

        try:
            dimensions = tuple(int(value) for value in shape)
        except (TypeError, ValueError) as exc:
            raise NiftiReaderError("NIfTI image dimensions are invalid") from exc

        if not dimensions:
            raise NiftiReaderError("NIfTI image dimensions are empty")

        return dimensions

    def _read_spacing(self, header: Any, dimension_count: int) -> tuple[float, ...]:
        try:
            zooms = tuple(float(value) for value in header.get_zooms())
        except Exception as exc:
            raise NiftiReaderError("NIfTI voxel spacing could not be read") from exc

        return zooms[:dimension_count]

    def _read_affine_matrix(self, image: Any) -> list[list[float]]:
        affine = getattr(image, "affine", None)
        if affine is None:
            raise NiftiReaderError("NIfTI affine matrix could not be read")

        try:
            rows = affine.tolist()
        except AttributeError:
            rows = affine

        try:
            matrix = [[float(value) for value in row] for row in rows]
        except (TypeError, ValueError) as exc:
            raise NiftiReaderError("NIfTI affine matrix contains invalid values") from exc

        if len(matrix) != 4 or any(len(row) != 4 for row in matrix):
            raise NiftiReaderError("NIfTI affine matrix must be 4x4")

        return matrix

    def _read_orientation(self, nib: Any, affine_matrix: list[list[float]]) -> tuple[str, ...]:
        try:
            axis_codes = nib.aff2axcodes(affine_matrix)
        except Exception as exc:
            raise NiftiReaderError("NIfTI orientation could not be read from affine") from exc

        return tuple(str(code) if code is not None else "Unknown" for code in axis_codes)

    def _build_metadata(
        self,
        *,
        path: Path,
        image: Any,
        header: Any,
        dimensions: tuple[int, ...],
        spacing: tuple[float, ...],
        orientation: tuple[str, ...],
    ) -> dict[str, Any]:
        voxel_units, time_units = self._xyzt_units(header)

        return {
            "file_name": path.name,
            "file_size_bytes": path.stat().st_size,
            "reader": "nibabel",
            "image_class": image.__class__.__name__,
            "dimension_count": len(dimensions),
            "dimensions": list(dimensions),
            "spacing": list(spacing),
            "orientation": list(orientation),
            "voxel_units": voxel_units,
            "time_units": time_units,
            "data_dtype": self._string_or_none(self._call_header_method(header, "get_data_dtype")),
            "qform_code": self._header_scalar(header, "qform_code"),
            "sform_code": self._header_scalar(header, "sform_code"),
            "intent_code": self._header_scalar(header, "intent_code"),
            "descrip": self._decoded_header_text(header, "descrip"),
        }

    def _xyzt_units(self, header: Any) -> tuple[str | None, str | None]:
        try:
            voxel_units, time_units = header.get_xyzt_units()
        except Exception:
            return None, None

        return self._string_or_none(voxel_units), self._string_or_none(time_units)

    def _call_header_method(self, header: Any, method_name: str) -> Any:
        method = getattr(header, method_name, None)
        if method is None:
            return None

        try:
            return method()
        except Exception:
            return None

    def _header_scalar(self, header: Any, key: str) -> int | float | str | None:
        try:
            value = header[key]
        except Exception:
            return None

        if hasattr(value, "item"):
            value = value.item()
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace").strip("\x00").strip()
        if isinstance(value, (int, float, str)):
            return value

        return self._string_or_none(value)

    def _decoded_header_text(self, header: Any, key: str) -> str | None:
        try:
            value = header[key]
        except Exception:
            return None

        if hasattr(value, "item"):
            value = value.item()
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace").strip("\x00").strip() or None

        return self._string_or_none(value)

    def _string_or_none(self, value: Any) -> str | None:
        if value is None:
            return None

        text = str(value).strip()
        return text or None
