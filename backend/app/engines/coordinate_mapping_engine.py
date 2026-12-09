from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from app.engines.nifti_reader_engine import NiftiMetadataResult


SUPPORTED_PLANES = ("axial", "coronal", "sagittal")
PLANE_TO_AXIS = {
    "sagittal": 0,
    "coronal": 1,
    "axial": 2,
}


class CoordinateMappingError(Exception):
    """Base error raised by the coordinate mapping engine."""


class InvalidCoordinateError(CoordinateMappingError):
    """Raised when coordinates, planes, or affine metadata are invalid."""


@dataclass(frozen=True)
class VoxelCoordinate:
    """Integer x/y/z voxel coordinate."""

    x: int
    y: int
    z: int

    def to_tuple(self) -> tuple[int, int, int]:
        return self.x, self.y, self.z

    def to_dict(self) -> dict[str, int]:
        return {"x": self.x, "y": self.y, "z": self.z}


@dataclass(frozen=True)
class ContinuousVoxelCoordinate:
    """Floating-point x/y/z voxel coordinate before rounding to a discrete voxel."""

    x: float
    y: float
    z: float

    def to_tuple(self) -> tuple[float, float, float]:
        return self.x, self.y, self.z

    def to_dict(self) -> dict[str, float]:
        return {"x": self.x, "y": self.y, "z": self.z}


@dataclass(frozen=True)
class PhysicalCoordinate:
    """Physical/world x/y/z coordinate from a NIfTI affine."""

    x: float
    y: float
    z: float

    def to_tuple(self) -> tuple[float, float, float]:
        return self.x, self.y, self.z

    def to_dict(self) -> dict[str, float]:
        return {"x": self.x, "y": self.y, "z": self.z}


@dataclass(frozen=True)
class SliceInfo:
    """Plane navigation information for the frontend viewer."""

    plane: str
    axis: int
    slice_index: int
    max_slice_index: int

    def to_dict(self) -> dict[str, int | str]:
        return {
            "plane": self.plane,
            "axis": self.axis,
            "slice_index": self.slice_index,
            "max_slice_index": self.max_slice_index,
        }


@dataclass(frozen=True)
class CoordinateMappingResult:
    """Engine 8 output for frontend coordinate/slice navigation."""

    voxel_coordinate: VoxelCoordinate
    continuous_voxel_coordinate: ContinuousVoxelCoordinate
    physical_coordinate: PhysicalCoordinate
    current_slice: SliceInfo
    orientation: tuple[str, ...]
    dimensions: tuple[int, int, int]
    atlas_voxel_coordinate: VoxelCoordinate | None = None
    atlas_continuous_voxel_coordinate: ContinuousVoxelCoordinate | None = None
    atlas_physical_coordinate: PhysicalCoordinate | None = None
    warnings: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "voxel_coordinate": self.voxel_coordinate.to_dict(),
            "continuous_voxel_coordinate": self.continuous_voxel_coordinate.to_dict(),
            "physical_coordinate": self.physical_coordinate.to_dict(),
            "current_slice": self.current_slice.to_dict(),
            "orientation": list(self.orientation),
            "dimensions": list(self.dimensions),
            "atlas_voxel_coordinate": self.atlas_voxel_coordinate.to_dict()
            if self.atlas_voxel_coordinate is not None
            else None,
            "atlas_continuous_voxel_coordinate": self.atlas_continuous_voxel_coordinate.to_dict()
            if self.atlas_continuous_voxel_coordinate is not None
            else None,
            "atlas_physical_coordinate": self.atlas_physical_coordinate.to_dict()
            if self.atlas_physical_coordinate is not None
            else None,
            "warnings": self.warnings or [],
        }


class CoordinateMappingEngine:
    """
    Converts between voxel coordinates, physical NIfTI coordinates, and optional atlas coordinates.

    Receives:
        NifTI metadata from Engine 2, plus x/y/z voxel or physical coordinates.

    Returns:
        CoordinateMappingResult with voxel, physical, current plane/slice, and optional atlas coordinates.
    """

    def map_voxel_to_physical(
        self,
        *,
        image_metadata: NiftiMetadataResult,
        voxel_x: int,
        voxel_y: int,
        voxel_z: int,
        plane: str = "axial",
        atlas_metadata: NiftiMetadataResult | None = None,
    ) -> CoordinateMappingResult:
        dimensions = self._spatial_dimensions(image_metadata)
        voxel_coordinate = self._validated_voxel_coordinate(
            voxel_x,
            voxel_y,
            voxel_z,
            dimensions,
            coordinate_name="voxel",
        )
        continuous_voxel_coordinate = ContinuousVoxelCoordinate(
            float(voxel_coordinate.x),
            float(voxel_coordinate.y),
            float(voxel_coordinate.z),
        )
        physical_coordinate = self._voxel_to_physical(
            image_metadata.affine_matrix,
            continuous_voxel_coordinate,
        )
        current_slice = self.slice_info_for_voxel(
            image_metadata=image_metadata,
            plane=plane,
            voxel_coordinate=voxel_coordinate,
        )
        atlas_coordinates = self._optional_atlas_coordinates(
            physical_coordinate=physical_coordinate,
            atlas_metadata=atlas_metadata,
        )

        return CoordinateMappingResult(
            voxel_coordinate=voxel_coordinate,
            continuous_voxel_coordinate=continuous_voxel_coordinate,
            physical_coordinate=physical_coordinate,
            current_slice=current_slice,
            orientation=image_metadata.orientation,
            dimensions=dimensions,
            atlas_voxel_coordinate=atlas_coordinates["voxel"],
            atlas_continuous_voxel_coordinate=atlas_coordinates["continuous_voxel"],
            atlas_physical_coordinate=atlas_coordinates["physical"],
            warnings=atlas_coordinates["warnings"],
        )

    def map_physical_to_voxel(
        self,
        *,
        image_metadata: NiftiMetadataResult,
        physical_x: float,
        physical_y: float,
        physical_z: float,
        plane: str = "axial",
        atlas_metadata: NiftiMetadataResult | None = None,
    ) -> CoordinateMappingResult:
        dimensions = self._spatial_dimensions(image_metadata)
        physical_coordinate = self._validated_physical_coordinate(physical_x, physical_y, physical_z)
        continuous_voxel_coordinate = self._physical_to_continuous_voxel(
            image_metadata.affine_matrix,
            physical_coordinate,
        )
        voxel_coordinate = self._round_and_validate_continuous_voxel(
            continuous_voxel_coordinate,
            dimensions,
            coordinate_name="physical coordinate mapped to voxel",
        )
        current_slice = self.slice_info_for_voxel(
            image_metadata=image_metadata,
            plane=plane,
            voxel_coordinate=voxel_coordinate,
        )
        atlas_coordinates = self._optional_atlas_coordinates(
            physical_coordinate=physical_coordinate,
            atlas_metadata=atlas_metadata,
        )

        return CoordinateMappingResult(
            voxel_coordinate=voxel_coordinate,
            continuous_voxel_coordinate=continuous_voxel_coordinate,
            physical_coordinate=physical_coordinate,
            current_slice=current_slice,
            orientation=image_metadata.orientation,
            dimensions=dimensions,
            atlas_voxel_coordinate=atlas_coordinates["voxel"],
            atlas_continuous_voxel_coordinate=atlas_coordinates["continuous_voxel"],
            atlas_physical_coordinate=atlas_coordinates["physical"],
            warnings=atlas_coordinates["warnings"],
        )

    def slice_info_for_index(
        self,
        *,
        image_metadata: NiftiMetadataResult,
        plane: str,
        slice_index: int,
    ) -> SliceInfo:
        dimensions = self._spatial_dimensions(image_metadata)
        clean_plane = self._validated_plane(plane)
        axis = PLANE_TO_AXIS[clean_plane]
        max_slice_index = dimensions[axis] - 1

        clean_slice_index = self._coerce_index(slice_index, "slice_index")
        if clean_slice_index < 0 or clean_slice_index > max_slice_index:
            raise InvalidCoordinateError(
                f"{clean_plane} slice_index must be between 0 and {max_slice_index}"
            )

        return SliceInfo(
            plane=clean_plane,
            axis=axis,
            slice_index=clean_slice_index,
            max_slice_index=max_slice_index,
        )

    def slice_info_for_voxel(
        self,
        *,
        image_metadata: NiftiMetadataResult,
        plane: str,
        voxel_coordinate: VoxelCoordinate,
    ) -> SliceInfo:
        clean_plane = self._validated_plane(plane)
        axis = PLANE_TO_AXIS[clean_plane]
        slice_index = voxel_coordinate.to_tuple()[axis]

        return self.slice_info_for_index(
            image_metadata=image_metadata,
            plane=clean_plane,
            slice_index=slice_index,
        )

    def _spatial_dimensions(self, metadata: NiftiMetadataResult) -> tuple[int, int, int]:
        if len(metadata.dimensions) < 3:
            raise InvalidCoordinateError("Image metadata must contain at least three spatial dimensions")

        dimensions = tuple(int(value) for value in metadata.dimensions[:3])
        if any(value <= 0 for value in dimensions):
            raise InvalidCoordinateError("Image dimensions must be positive")

        return dimensions[0], dimensions[1], dimensions[2]

    def _validated_voxel_coordinate(
        self,
        x: int,
        y: int,
        z: int,
        dimensions: tuple[int, int, int],
        *,
        coordinate_name: str,
    ) -> VoxelCoordinate:
        voxel = VoxelCoordinate(
            self._coerce_index(x, "voxel x"),
            self._coerce_index(y, "voxel y"),
            self._coerce_index(z, "voxel z"),
        )

        for axis_name, value, dimension in zip(("x", "y", "z"), voxel.to_tuple(), dimensions):
            if value < 0 or value >= dimension:
                raise InvalidCoordinateError(
                    f"{coordinate_name} {axis_name} must be between 0 and {dimension - 1}"
                )

        return voxel

    def _validated_physical_coordinate(self, x: float, y: float, z: float) -> PhysicalCoordinate:
        values = (float(x), float(y), float(z))
        if any(not math.isfinite(value) for value in values):
            raise InvalidCoordinateError("Physical coordinates must be finite numbers")

        return PhysicalCoordinate(*values)

    def _round_and_validate_continuous_voxel(
        self,
        continuous_voxel: ContinuousVoxelCoordinate,
        dimensions: tuple[int, int, int],
        *,
        coordinate_name: str,
    ) -> VoxelCoordinate:
        rounded = tuple(self._round_half_up(value) for value in continuous_voxel.to_tuple())
        return self._validated_voxel_coordinate(
            rounded[0],
            rounded[1],
            rounded[2],
            dimensions,
            coordinate_name=coordinate_name,
        )

    def _voxel_to_physical(
        self,
        affine_matrix: list[list[float]],
        voxel_coordinate: ContinuousVoxelCoordinate,
    ) -> PhysicalCoordinate:
        self._validate_affine_matrix(affine_matrix)
        x, y, z = voxel_coordinate.to_tuple()
        physical = self._multiply_matrix_vector(affine_matrix, [x, y, z, 1.0])

        return PhysicalCoordinate(physical[0], physical[1], physical[2])

    def _physical_to_continuous_voxel(
        self,
        affine_matrix: list[list[float]],
        physical_coordinate: PhysicalCoordinate,
    ) -> ContinuousVoxelCoordinate:
        self._validate_affine_matrix(affine_matrix)
        inverse_affine = self._inverse_4x4(affine_matrix)
        x, y, z = physical_coordinate.to_tuple()
        voxel = self._multiply_matrix_vector(inverse_affine, [x, y, z, 1.0])

        return ContinuousVoxelCoordinate(voxel[0], voxel[1], voxel[2])

    def _optional_atlas_coordinates(
        self,
        *,
        physical_coordinate: PhysicalCoordinate,
        atlas_metadata: NiftiMetadataResult | None,
    ) -> dict[str, Any]:
        if atlas_metadata is None:
            return {
                "voxel": None,
                "continuous_voxel": None,
                "physical": None,
                "warnings": [],
            }

        warnings: list[str] = []
        atlas_dimensions = self._spatial_dimensions(atlas_metadata)
        atlas_continuous_voxel = self._physical_to_continuous_voxel(
            atlas_metadata.affine_matrix,
            physical_coordinate,
        )

        try:
            atlas_voxel = self._round_and_validate_continuous_voxel(
                atlas_continuous_voxel,
                atlas_dimensions,
                coordinate_name="atlas voxel",
            )
            atlas_physical = self._voxel_to_physical(
                atlas_metadata.affine_matrix,
                ContinuousVoxelCoordinate(
                    float(atlas_voxel.x),
                    float(atlas_voxel.y),
                    float(atlas_voxel.z),
                ),
            )
        except InvalidCoordinateError:
            atlas_voxel = None
            atlas_physical = None
            warnings.append("Physical coordinate maps outside the atlas/reference volume")

        return {
            "voxel": atlas_voxel,
            "continuous_voxel": atlas_continuous_voxel,
            "physical": atlas_physical,
            "warnings": warnings,
        }

    def _validated_plane(self, plane: str) -> str:
        clean_plane = str(plane).strip().lower()
        if clean_plane not in SUPPORTED_PLANES:
            raise InvalidCoordinateError(
                f"Plane must be one of: {', '.join(SUPPORTED_PLANES)}"
            )

        return clean_plane

    def _coerce_index(self, value: Any, label: str) -> int:
        if isinstance(value, bool):
            raise InvalidCoordinateError(f"{label} must be an integer")
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            if not math.isfinite(value) or not value.is_integer():
                raise InvalidCoordinateError(f"{label} must be an integer")
            return int(value)
        if isinstance(value, str):
            clean_value = value.strip()
            if not clean_value:
                raise InvalidCoordinateError(f"{label} must be an integer")
            try:
                return int(clean_value)
            except ValueError as exc:
                raise InvalidCoordinateError(f"{label} must be an integer") from exc

        raise InvalidCoordinateError(f"{label} must be an integer")

    def _round_half_up(self, value: float) -> int:
        return int(math.floor(value + 0.5))

    def _validate_affine_matrix(self, affine_matrix: list[list[float]]) -> None:
        if len(affine_matrix) != 4 or any(len(row) != 4 for row in affine_matrix):
            raise InvalidCoordinateError("Affine matrix must be 4x4")
        if any(not math.isfinite(float(value)) for row in affine_matrix for value in row):
            raise InvalidCoordinateError("Affine matrix values must be finite")

    def _multiply_matrix_vector(self, matrix: list[list[float]], vector: list[float]) -> list[float]:
        return [
            sum(float(matrix[row][column]) * vector[column] for column in range(4))
            for row in range(4)
        ]

    def _inverse_4x4(self, matrix: list[list[float]]) -> list[list[float]]:
        self._validate_affine_matrix(matrix)
        augmented = [
            [float(value) for value in row] + [1.0 if row_index == column_index else 0.0 for column_index in range(4)]
            for row_index, row in enumerate(matrix)
        ]

        for pivot_index in range(4):
            pivot_row = max(
                range(pivot_index, 4),
                key=lambda row_index: abs(augmented[row_index][pivot_index]),
            )
            pivot_value = augmented[pivot_row][pivot_index]
            if math.isclose(pivot_value, 0.0, abs_tol=1e-12):
                raise InvalidCoordinateError("Affine matrix is singular and cannot be inverted")

            if pivot_row != pivot_index:
                augmented[pivot_index], augmented[pivot_row] = augmented[pivot_row], augmented[pivot_index]

            pivot_value = augmented[pivot_index][pivot_index]
            augmented[pivot_index] = [value / pivot_value for value in augmented[pivot_index]]

            for row_index in range(4):
                if row_index == pivot_index:
                    continue

                factor = augmented[row_index][pivot_index]
                augmented[row_index] = [
                    value - factor * augmented[pivot_index][column_index]
                    for column_index, value in enumerate(augmented[row_index])
                ]

        return [row[4:] for row in augmented]
