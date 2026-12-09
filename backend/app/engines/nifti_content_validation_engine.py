from __future__ import annotations

import math
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any


class NiftiContentValidationError(Exception):
    """Raised when NIfTI voxel content cannot be inspected safely."""


@dataclass(frozen=True)
class NiftiContentValidationResult:
    errors: list[str]
    warnings: list[str]
    summary: dict[str, Any]


class NiftiContentValidationEngine:
    """Validate voxel values expected from a raw structural magnitude MRI."""

    PROCESSED_DESCRIPTION_MARKERS = (
        "spm",
        "realign",
        "normalized",
        "normalised",
        "warped",
        "component",
        "statistical",
    )
    DERIVED_FILENAME_MARKERS = (
        "component",
        "comp1",
        "comp2",
        "tmap",
        "zmap",
        "statmap",
    )

    def __init__(
        self,
        *,
        nibabel_module: Any | None = None,
        numpy_module: Any | None = None,
        require_nonnegative: bool = False,
        reject_processed_signatures: bool = True,
    ) -> None:
        self._nibabel_module = nibabel_module
        self._numpy_module = numpy_module
        self.require_nonnegative = require_nonnegative
        self.reject_processed_signatures = reject_processed_signatures

    def validate(self, nifti_path: str | Path) -> NiftiContentValidationResult:
        path = Path(nifti_path)
        nib, np = self._dependencies()
        try:
            image = nib.load(str(path), mmap=True)
        except Exception as exc:
            raise NiftiContentValidationError(f"Could not inspect NIfTI voxel content: {path}") from exc

        errors: list[str] = []
        warnings: list[str] = []
        try:
            shape = tuple(int(value) for value in image.shape)
            if len(shape) != 3:
                return NiftiContentValidationResult(
                    errors=["Raw structural MRI voxel validation requires a 3D volume"],
                    warnings=[],
                    summary={"shape": list(shape)},
                )

            total_voxels = math.prod(shape)
            finite_voxels = 0
            negative_voxels = 0
            nonzero_voxels = 0
            minimum: float | None = None
            maximum: float | None = None

            for slice_index in range(shape[2]):
                values = np.asarray(image.dataobj[:, :, slice_index], dtype=np.float64)
                finite_mask = np.isfinite(values)
                finite_values = values[finite_mask]
                finite_voxels += int(finite_values.size)
                if finite_values.size == 0:
                    continue
                negative_voxels += int(np.count_nonzero(finite_values < 0))
                nonzero_voxels += int(np.count_nonzero(finite_values))
                slice_minimum = float(np.min(finite_values))
                slice_maximum = float(np.max(finite_values))
                minimum = slice_minimum if minimum is None else min(minimum, slice_minimum)
                maximum = slice_maximum if maximum is None else max(maximum, slice_maximum)

            nonfinite_voxels = total_voxels - finite_voxels
            if finite_voxels == 0:
                errors.append("NIfTI volume contains no finite voxel values")
            if nonfinite_voxels:
                errors.append(
                    f"NIfTI volume contains {nonfinite_voxels} non-finite voxel values"
                )
            if minimum is not None and maximum is not None and math.isclose(minimum, maximum):
                errors.append("NIfTI volume is constant and contains no usable anatomical contrast")
            if negative_voxels:
                message = (
                    "MRI contains negative voxel values; "
                    f"found {negative_voxels}. Intensities will be rescaled during preprocessing."
                )
                if self.require_nonnegative:
                    errors.append(message)
                else:
                    warnings.append(message)

            description = self._header_text(image.header, "descrip")
            processed_markers = self._matched_markers(description.casefold())
            filename_markers = [
                marker for marker in self.DERIVED_FILENAME_MARKERS if marker in path.name.casefold()
            ]
            if processed_markers or filename_markers:
                message = "NIfTI appears to be a processed or derived image"
                if self.reject_processed_signatures:
                    errors.append(message)
                else:
                    warnings.append(message)

            summary = {
                "total_voxels": total_voxels,
                "finite_voxels": finite_voxels,
                "nonfinite_voxels": nonfinite_voxels,
                "negative_voxels": negative_voxels,
                "nonzero_voxels": nonzero_voxels,
                "minimum": minimum,
                "maximum": maximum,
                "description": description or None,
                "processed_markers": processed_markers,
                "filename_markers": filename_markers,
            }
            return NiftiContentValidationResult(errors=errors, warnings=warnings, summary=summary)
        finally:
            if hasattr(image, "uncache"):
                image.uncache()

    def _dependencies(self) -> tuple[Any, Any]:
        try:
            nib = self._nibabel_module or import_module("nibabel")
            np = self._numpy_module or import_module("numpy")
        except ModuleNotFoundError as exc:
            raise NiftiContentValidationError(
                "NiBabel and NumPy are required for NIfTI voxel validation"
            ) from exc
        return nib, np

    def _header_text(self, header: Any, key: str) -> str:
        try:
            value = header[key]
        except Exception:
            return ""
        if hasattr(value, "item"):
            value = value.item()
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace").strip("\x00").strip()
        return str(value).strip()

    def _matched_markers(self, description: str) -> list[str]:
        return [marker for marker in self.PROCESSED_DESCRIPTION_MARKERS if marker in description]
