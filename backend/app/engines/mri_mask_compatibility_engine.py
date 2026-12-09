from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from app.engines.nifti_reader_engine import NiftiMetadataResult, NiftiReaderEngine


class MriMaskCompatibilityError(Exception):
    """Raised when an MRI/mask pair cannot be inspected safely."""


@dataclass(frozen=True)
class MriMaskCompatibilityPolicy:
    spacing_tolerance_mm: float = 1.0e-4
    maximum_corner_displacement_voxels: float = 0.1
    minimum_foreground_fraction: float = 0.001
    maximum_foreground_fraction: float = 0.95
    minimum_mri_nonzero_fraction_inside_mask: float = 0.01

    def __post_init__(self) -> None:
        if self.spacing_tolerance_mm < 0 or not math.isfinite(self.spacing_tolerance_mm):
            raise ValueError("spacing_tolerance_mm must be finite and non-negative")
        if (
            self.maximum_corner_displacement_voxels <= 0
            or not math.isfinite(self.maximum_corner_displacement_voxels)
        ):
            raise ValueError("maximum_corner_displacement_voxels must be finite and positive")
        if not 0 < self.minimum_foreground_fraction < self.maximum_foreground_fraction < 1:
            raise ValueError("Mask foreground limits must increase and remain between zero and one")
        if not 0 <= self.minimum_mri_nonzero_fraction_inside_mask <= 1:
            raise ValueError("MRI nonzero fraction threshold must be between zero and one")


@dataclass(frozen=True)
class MriMaskCompatibilityResult:
    compatible: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    mask_file_name: str
    dimensions: tuple[int, ...]
    spacing: tuple[float, ...]
    orientation: tuple[str, ...]
    is_binary: bool
    shape_matches_mri: bool
    spacing_matches_mri: bool
    orientation_matches_mri: bool
    handedness_matches_mri: bool
    affine_matches_mri: bool
    max_abs_affine_difference: float
    max_corner_displacement_mm: float
    corner_displacement_tolerance_mm: float
    mask_profile: dict[str, Any]
    mri_support: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "gateway_version": 1,
            "compatible": self.compatible,
            "is_valid_mask": self.compatible,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "file_name": self.mask_file_name,
            "dimensions": list(self.dimensions),
            "spacing": list(self.spacing),
            "orientation": list(self.orientation),
            "is_binary": self.is_binary,
            "binary_conversion": "nonzero_to_one",
            "shape_matches_mri": self.shape_matches_mri,
            "spacing_matches_mri": self.spacing_matches_mri,
            "orientation_matches_mri": self.orientation_matches_mri,
            "handedness_matches_mri": self.handedness_matches_mri,
            "affine_matches_mri": self.affine_matches_mri,
            "max_abs_affine_difference": self.max_abs_affine_difference,
            "max_corner_displacement_mm": self.max_corner_displacement_mm,
            "corner_displacement_tolerance_mm": self.corner_displacement_tolerance_mm,
            "foreground_fraction": self.mask_profile["foreground_fraction"],
            "foreground_voxels": self.mask_profile["foreground_voxels"],
            "total_voxels": self.mask_profile["total_voxels"],
            "finite_voxels": self.mask_profile["finite_voxels"],
            "nonfinite_voxels": self.mask_profile["nonfinite_voxels"],
            "value_min": self.mask_profile["value_min"],
            "value_max": self.mask_profile["value_max"],
            "foreground_bounding_box": self.mask_profile["foreground_bounding_box"],
            "foreground_touches_boundary_axes": self.mask_profile[
                "foreground_touches_boundary_axes"
            ],
            "mri_support": dict(self.mri_support),
            "orientation_confirmation_required": self.compatible,
        }


class MriMaskCompatibilityEngine:
    """Proves that a user MRI and mask share one usable physical voxel grid."""

    def __init__(
        self,
        *,
        policy: MriMaskCompatibilityPolicy | None = None,
        nifti_reader: NiftiReaderEngine | None = None,
    ) -> None:
        self.policy = policy or MriMaskCompatibilityPolicy()
        self.nifti_reader = nifti_reader or NiftiReaderEngine()

    def validate(
        self,
        *,
        mri_path: str | Path,
        mask_path: str | Path,
        mri_metadata: NiftiMetadataResult | None = None,
        mask_metadata: NiftiMetadataResult | None = None,
    ) -> MriMaskCompatibilityResult:
        mri = mri_metadata or self.nifti_reader.read_metadata(mri_path)
        mask = mask_metadata or self.nifti_reader.read_metadata(mask_path)
        errors: list[str] = []
        warnings: list[str] = []

        mri_shape = tuple(int(value) for value in mri.dimensions)
        mask_shape = tuple(int(value) for value in mask.dimensions)
        if len(mri_shape) != 3:
            errors.append("MRI must be a three-dimensional NIfTI volume")
        if len(mask_shape) != 3:
            errors.append("Brain mask must be a three-dimensional NIfTI volume")

        shape_matches = len(mri_shape) == 3 and mri_shape == mask_shape
        spacing_matches = self._vectors_close(mri.spacing[:3], mask.spacing[:3])
        orientation_matches = tuple(mri.orientation[:3]) == tuple(mask.orientation[:3])
        mri_handedness = self._handedness(mri.affine_matrix)
        mask_handedness = self._handedness(mask.affine_matrix)
        handedness_matches = mri_handedness != 0 and mri_handedness == mask_handedness
        max_affine_difference = self._max_abs_difference(
            mri.affine_matrix, mask.affine_matrix
        )
        corner_tolerance = self._corner_tolerance(mri.spacing[:3])
        corner_displacement = self._maximum_corner_displacement(
            mri.affine_matrix,
            mri_shape,
            mask.affine_matrix,
            mask_shape,
        )
        affine_matches = handedness_matches and corner_displacement <= corner_tolerance

        if not shape_matches:
            errors.append("Brain mask dimensions do not match the MRI dimensions")
        if not spacing_matches:
            errors.append("Brain mask voxel spacing does not match the MRI voxel spacing")
        if not orientation_matches:
            errors.append("Brain mask orientation does not match the MRI orientation")
        if not handedness_matches:
            errors.append("Brain mask and MRI physical grids have different handedness")
        if not affine_matches:
            errors.append(
                "Brain mask affine/physical space does not match the MRI "
                f"(maximum corner displacement {corner_displacement:.6g} mm; "
                f"allowed {corner_tolerance:.6g} mm)"
            )

        mask_profile = self._mask_profile(mask.file_path, mask_shape)
        if mask_profile["nonfinite_voxels"]:
            errors.append("Brain mask contains non-finite voxel values")
        if not mask_profile["foreground_usable"]:
            errors.append("Brain mask foreground fraction is not usable for registration")
        if not mask_profile["is_binary"]:
            warnings.append(
                "Brain mask is not binary; every finite nonzero voxel will be treated as brain"
            )
        touching_axes = mask_profile["foreground_touches_boundary_axes"]
        if touching_axes:
            axes = ", ".join(str(value) for value in touching_axes)
            warnings.append(
                f"Brain mask touches the image boundary on axis/axes {axes}; "
                "verify that the brain is not cropped"
            )

        mri_support = self._empty_mri_support()
        if shape_matches:
            mri_support = self._mri_support_profile(
                mri_path=mri.file_path,
                mask_path=mask.file_path,
                dimensions=mri_shape,
            )
            if mri_support["nonfinite_voxels_inside_mask"]:
                errors.append("MRI contains non-finite voxel values inside the supplied brain mask")
            if mri_support["finite_voxels_inside_mask"] == 0:
                errors.append("MRI contains no finite voxels inside the supplied brain mask")
            elif self._constant_support(mri_support):
                errors.append("MRI has no usable anatomical intensity range inside the brain mask")
            if (
                mri_support["finite_voxels_inside_mask"] > 0
                and mri_support["nonzero_fraction_inside_mask"]
                < self.policy.minimum_mri_nonzero_fraction_inside_mask
            ):
                errors.append("MRI contains too little nonzero signal inside the supplied brain mask")

        return MriMaskCompatibilityResult(
            compatible=not errors,
            errors=tuple(errors),
            warnings=tuple(warnings),
            mask_file_name=mask.file_name,
            dimensions=mask.dimensions,
            spacing=mask.spacing,
            orientation=mask.orientation,
            is_binary=bool(mask_profile["is_binary"]),
            shape_matches_mri=shape_matches,
            spacing_matches_mri=spacing_matches,
            orientation_matches_mri=orientation_matches,
            handedness_matches_mri=handedness_matches,
            affine_matches_mri=affine_matches,
            max_abs_affine_difference=max_affine_difference,
            max_corner_displacement_mm=corner_displacement,
            corner_displacement_tolerance_mm=corner_tolerance,
            mask_profile=mask_profile,
            mri_support=mri_support,
        )

    def _mask_profile(self, path: str, dimensions: tuple[int, ...]) -> dict[str, Any]:
        try:
            image = nib.load(path, mmap=True)
        except Exception as exc:
            raise MriMaskCompatibilityError(f"Could not inspect brain mask: {path}") from exc

        total_voxels = math.prod(dimensions) if len(dimensions) == 3 else 0
        finite_voxels = 0
        foreground_voxels = 0
        minimum: float | None = None
        maximum: float | None = None
        unique_values: set[float] = set()
        too_many_unique_values = False
        lower: list[int | None] = [None, None, None]
        upper: list[int | None] = [None, None, None]
        try:
            if len(dimensions) == 3:
                for z_index in range(dimensions[2]):
                    values = np.asarray(image.dataobj[:, :, z_index], dtype=np.float64)
                    finite = np.isfinite(values)
                    finite_values = values[finite]
                    finite_voxels += int(finite_values.size)
                    if finite_values.size == 0:
                        continue
                    foreground = finite & (values != 0)
                    foreground_voxels += int(np.count_nonzero(foreground))
                    if np.any(foreground):
                        coordinates = np.argwhere(foreground)
                        candidates_lower = (
                            int(coordinates[:, 0].min()),
                            int(coordinates[:, 1].min()),
                            z_index,
                        )
                        candidates_upper = (
                            int(coordinates[:, 0].max()),
                            int(coordinates[:, 1].max()),
                            z_index,
                        )
                        for axis in range(3):
                            lower[axis] = (
                                candidates_lower[axis]
                                if lower[axis] is None
                                else min(int(lower[axis]), candidates_lower[axis])
                            )
                            upper[axis] = (
                                candidates_upper[axis]
                                if upper[axis] is None
                                else max(int(upper[axis]), candidates_upper[axis])
                            )
                    slice_minimum = float(np.min(finite_values))
                    slice_maximum = float(np.max(finite_values))
                    minimum = slice_minimum if minimum is None else min(minimum, slice_minimum)
                    maximum = slice_maximum if maximum is None else max(maximum, slice_maximum)
                    if not too_many_unique_values:
                        unique_values.update(float(value) for value in np.unique(finite_values))
                        too_many_unique_values = len(unique_values) > 16
        finally:
            if hasattr(image, "uncache"):
                image.uncache()

        fraction = foreground_voxels / total_voxels if total_voxels else 0.0
        is_binary = (
            not too_many_unique_values
            and bool(unique_values)
            and all(
                math.isclose(value, 0.0, abs_tol=1.0e-6)
                or math.isclose(value, 1.0, abs_tol=1.0e-6)
                for value in unique_values
            )
        )
        bounding_box = None
        if all(value is not None for value in (*lower, *upper)):
            bounding_box = [
                [int(start), int(stop)] for start, stop in zip(lower, upper)
            ]
        touching_axes = []
        if bounding_box is not None and len(dimensions) == 3:
            touching_axes = [
                axis
                for axis, ((start, stop), size) in enumerate(zip(bounding_box, dimensions))
                if start == 0 or stop == size - 1
            ]
        return {
            "finite_voxels": finite_voxels,
            "nonfinite_voxels": max(0, total_voxels - finite_voxels),
            "foreground_voxels": foreground_voxels,
            "total_voxels": total_voxels,
            "foreground_fraction": fraction,
            "foreground_usable": (
                self.policy.minimum_foreground_fraction
                <= fraction
                <= self.policy.maximum_foreground_fraction
            ),
            "is_binary": is_binary,
            "value_min": minimum,
            "value_max": maximum,
            "foreground_bounding_box": bounding_box,
            "foreground_touches_boundary_axes": touching_axes,
        }

    def _mri_support_profile(
        self,
        *,
        mri_path: str,
        mask_path: str,
        dimensions: tuple[int, int, int],
    ) -> dict[str, Any]:
        try:
            mri_image = nib.load(mri_path, mmap=True)
            mask_image = nib.load(mask_path, mmap=True)
        except Exception as exc:
            raise MriMaskCompatibilityError("Could not inspect MRI signal under the mask") from exc
        finite_count = nonfinite_count = nonzero_count = 0
        minimum: float | None = None
        maximum: float | None = None
        try:
            for z_index in range(dimensions[2]):
                mri_values = np.asarray(mri_image.dataobj[:, :, z_index], dtype=np.float64)
                mask_values = np.asarray(mask_image.dataobj[:, :, z_index], dtype=np.float64)
                support = np.isfinite(mask_values) & (mask_values != 0)
                supported = mri_values[support]
                finite = np.isfinite(supported)
                finite_values = supported[finite]
                finite_count += int(finite_values.size)
                nonfinite_count += int(supported.size - finite_values.size)
                if finite_values.size:
                    nonzero_count += int(np.count_nonzero(finite_values))
                    slice_minimum = float(np.min(finite_values))
                    slice_maximum = float(np.max(finite_values))
                    minimum = slice_minimum if minimum is None else min(minimum, slice_minimum)
                    maximum = slice_maximum if maximum is None else max(maximum, slice_maximum)
        finally:
            if hasattr(mri_image, "uncache"):
                mri_image.uncache()
            if hasattr(mask_image, "uncache"):
                mask_image.uncache()
        return {
            "finite_voxels_inside_mask": finite_count,
            "nonfinite_voxels_inside_mask": nonfinite_count,
            "nonzero_fraction_inside_mask": nonzero_count / finite_count if finite_count else 0.0,
            "value_min_inside_mask": minimum,
            "value_max_inside_mask": maximum,
        }

    def _vectors_close(self, first: tuple[float, ...], second: tuple[float, ...]) -> bool:
        return len(first) == len(second) == 3 and all(
            math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=self.policy.spacing_tolerance_mm)
            for a, b in zip(first, second)
        )

    def _handedness(self, affine: list[list[float]]) -> int:
        try:
            determinant = float(np.linalg.det(np.asarray(affine, dtype=np.float64)[:3, :3]))
        except Exception:
            return 0
        if math.isclose(determinant, 0.0, abs_tol=1.0e-12):
            return 0
        return 1 if determinant > 0 else -1

    def _max_abs_difference(self, first: list[list[float]], second: list[list[float]]) -> float:
        try:
            difference = np.asarray(first, dtype=np.float64) - np.asarray(second, dtype=np.float64)
        except Exception:
            return float("inf")
        return float(np.max(np.abs(difference))) if difference.shape == (4, 4) else float("inf")

    def _corner_tolerance(self, spacing: tuple[float, ...]) -> float:
        valid = [float(value) for value in spacing[:3] if math.isfinite(value) and value > 0]
        return min(valid) * self.policy.maximum_corner_displacement_voxels if len(valid) == 3 else 0.0

    def _maximum_corner_displacement(
        self,
        first_affine: list[list[float]],
        first_shape: tuple[int, ...],
        second_affine: list[list[float]],
        second_shape: tuple[int, ...],
    ) -> float:
        if len(first_shape) != 3 or len(second_shape) != 3:
            return float("inf")
        try:
            first = np.asarray(first_affine, dtype=np.float64)
            second = np.asarray(second_affine, dtype=np.float64)
            if first.shape != (4, 4) or second.shape != (4, 4):
                return float("inf")
            distances = []
            for bits in product((0, 1), repeat=3):
                first_voxel = np.asarray(
                    [size - 1 if bit else 0 for size, bit in zip(first_shape, bits)] + [1.0]
                )
                second_voxel = np.asarray(
                    [size - 1 if bit else 0 for size, bit in zip(second_shape, bits)] + [1.0]
                )
                distances.append(float(np.linalg.norm((first @ first_voxel)[:3] - (second @ second_voxel)[:3])))
            return max(distances)
        except Exception:
            return float("inf")

    def _empty_mri_support(self) -> dict[str, Any]:
        return {
            "finite_voxels_inside_mask": 0,
            "nonfinite_voxels_inside_mask": 0,
            "nonzero_fraction_inside_mask": 0.0,
            "value_min_inside_mask": None,
            "value_max_inside_mask": None,
        }

    def _constant_support(self, profile: dict[str, Any]) -> bool:
        minimum = profile["value_min_inside_mask"]
        maximum = profile["value_max_inside_mask"]
        return minimum is None or maximum is None or math.isclose(
            float(minimum), float(maximum), rel_tol=0.0, abs_tol=1.0e-12
        )
