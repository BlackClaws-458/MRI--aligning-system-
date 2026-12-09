from __future__ import annotations

import math
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, Mapping, Protocol

from app.engines.atlas_loader_engine import AtlasRegionRecord
from app.engines.coordinate_mapping_engine import VoxelCoordinate


ALLOWED_NIFTI_EXTENSIONS = (".nii", ".nii.gz")


class RegionLookupError(Exception):
    """Base error raised by the region lookup engine."""


class RegionLookupDependencyError(RegionLookupError):
    """Raised when NiBabel is not installed in the runtime environment."""


class InvalidRegionLookupInputError(RegionLookupError):
    """Raised when lookup receives invalid paths, case IDs, or coordinates."""


class RegionLabelReadError(RegionLookupError):
    """Raised when the transformed label volume cannot be read safely."""


class CaseLabelPathRepository(Protocol):
    """Database boundary used when transformed label paths are loaded by case_id."""

    def get_transformed_labels_path(self, *, case_id: str) -> str | None:
        ...


class RegionRecordRepository(Protocol):
    """Database boundary used when region metadata is loaded by label ID."""

    def get_region_by_id(self, *, region_id: int) -> Mapping[str, Any] | AtlasRegionRecord | None:
        ...


@dataclass(frozen=True)
class RegionLookupResult:
    """Engine 9 output returned to the frontend/API layer."""

    case_id: str
    voxel_coordinate: VoxelCoordinate
    transformed_labels_path: str
    region_id: int
    found: bool
    name: str | None = None
    acronym: str | None = None
    parent: str | None = None
    color: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "voxel_coordinate": self.voxel_coordinate.to_dict(),
            "transformed_labels_path": self.transformed_labels_path,
            "region_id": self.region_id,
            "found": self.found,
            "name": self.name,
            "acronym": self.acronym,
            "parent": self.parent,
            "color": self.color,
        }


class RegionLookupEngine:
    """
    Looks up anatomical region information for a voxel in transformed atlas labels.

    Receives:
        case_id, transformed_labels.nii.gz path, x/y/z voxel coordinate,
        and a region table from cached atlas data or database access.

    Returns:
        RegionLookupResult with label ID and anatomical region metadata.
        Only the requested label voxel is read from storage.
    """

    def __init__(
        self,
        *,
        regions: Mapping[int, AtlasRegionRecord] | None = None,
        case_label_path_repository: CaseLabelPathRepository | None = None,
        region_repository: RegionRecordRepository | None = None,
        nibabel_module: Any | None = None,
    ) -> None:
        self.regions = dict(regions or {})
        self.case_label_path_repository = case_label_path_repository
        self.region_repository = region_repository
        self._nibabel_module = nibabel_module

    def lookup_region(
        self,
        *,
        case_id: str,
        voxel_x: int,
        voxel_y: int,
        voxel_z: int,
        transformed_labels_path: str | Path | None = None,
        regions: Mapping[int, AtlasRegionRecord] | None = None,
    ) -> RegionLookupResult:
        clean_case_id = self._validated_case_id(case_id)
        label_path = self._resolve_transformed_labels_path(
            case_id=clean_case_id,
            transformed_labels_path=transformed_labels_path,
        )
        nib = self._nibabel()

        try:
            label_image = nib.load(str(label_path), mmap=True)
        except Exception as exc:
            raise RegionLabelReadError(f"Could not read transformed labels: {label_path}") from exc

        try:
            dimensions = self._label_dimensions(label_image)
            voxel_coordinate = self._validated_voxel_coordinate(
                voxel_x,
                voxel_y,
                voxel_z,
                dimensions,
            )
            region_id = self._read_label_id(label_image, voxel_coordinate)
            region_record = self._lookup_region_record(region_id, regions)

            return self._build_result(
                case_id=clean_case_id,
                voxel_coordinate=voxel_coordinate,
                transformed_labels_path=label_path,
                region_id=region_id,
                region_record=region_record,
            )
        finally:
            if "label_image" in locals() and hasattr(label_image, "uncache"):
                label_image.uncache()

    def _validated_case_id(self, case_id: str) -> str:
        clean_case_id = str(case_id).strip()
        if not clean_case_id:
            raise InvalidRegionLookupInputError("case_id is required")
        if any(separator in clean_case_id for separator in ("\\", "/", "..")):
            raise InvalidRegionLookupInputError("case_id must not contain path separators")

        return clean_case_id

    def _resolve_transformed_labels_path(
        self,
        *,
        case_id: str,
        transformed_labels_path: str | Path | None,
    ) -> Path:
        if transformed_labels_path is None:
            if self.case_label_path_repository is None:
                raise InvalidRegionLookupInputError(
                    "transformed_labels_path is required when no case repository is configured"
                )

            transformed_labels_path = self.case_label_path_repository.get_transformed_labels_path(
                case_id=case_id
            )
            if transformed_labels_path is None:
                raise InvalidRegionLookupInputError(
                    f"No transformed label path is available for case_id: {case_id}"
                )

        path = Path(transformed_labels_path)
        lower_name = path.name.lower()

        if not any(lower_name.endswith(extension) for extension in ALLOWED_NIFTI_EXTENSIONS):
            raise InvalidRegionLookupInputError("Transformed labels must be a .nii or .nii.gz file")
        if not path.exists():
            raise InvalidRegionLookupInputError(f"Transformed labels file does not exist: {path}")
        if not path.is_file():
            raise InvalidRegionLookupInputError(f"Transformed labels path is not a file: {path}")

        return path

    def _nibabel(self) -> Any:
        if self._nibabel_module is not None:
            return self._nibabel_module

        try:
            self._nibabel_module = import_module("nibabel")
        except ModuleNotFoundError as exc:
            raise RegionLookupDependencyError(
                "NiBabel is required for Engine 9. Install it with the backend dependencies."
            ) from exc

        return self._nibabel_module

    def _label_dimensions(self, label_image: Any) -> tuple[int, int, int]:
        shape = getattr(label_image, "shape", None)
        if shape is None:
            raise RegionLabelReadError("Transformed label image shape could not be read")
        if len(shape) != 3:
            raise RegionLabelReadError(f"Transformed label image must be 3D; found {len(shape)} dimensions")

        dimensions = tuple(int(value) for value in shape)
        if any(value <= 0 for value in dimensions):
            raise RegionLabelReadError("Transformed label image dimensions must be positive")

        return dimensions[0], dimensions[1], dimensions[2]

    def _validated_voxel_coordinate(
        self,
        x: int,
        y: int,
        z: int,
        dimensions: tuple[int, int, int],
    ) -> VoxelCoordinate:
        voxel = VoxelCoordinate(
            self._coerce_index(x, "voxel x"),
            self._coerce_index(y, "voxel y"),
            self._coerce_index(z, "voxel z"),
        )

        for axis_name, value, dimension in zip(("x", "y", "z"), voxel.to_tuple(), dimensions):
            if value < 0 or value >= dimension:
                raise InvalidRegionLookupInputError(
                    f"voxel {axis_name} must be between 0 and {dimension - 1}"
                )

        return voxel

    def _read_label_id(self, label_image: Any, voxel_coordinate: VoxelCoordinate) -> int:
        try:
            label_value = label_image.dataobj[voxel_coordinate.to_tuple()]
        except Exception as exc:
            raise RegionLabelReadError("Could not read label ID at requested voxel") from exc

        try:
            numeric_value = float(label_value)
        except (TypeError, ValueError) as exc:
            raise RegionLabelReadError(f"Label ID is not numeric: {label_value}") from exc

        if not math.isfinite(numeric_value):
            raise RegionLabelReadError("Label ID must be finite")

        rounded_value = int(round(numeric_value))
        if not math.isclose(numeric_value, float(rounded_value), abs_tol=1e-6):
            raise RegionLabelReadError(
                "Label ID is not an integer value; verify nearest-neighbor label transformation"
            )
        if rounded_value < 0:
            raise RegionLabelReadError("Label ID must be zero or a positive integer")

        return rounded_value

    def _lookup_region_record(
        self,
        region_id: int,
        override_regions: Mapping[int, AtlasRegionRecord] | None,
    ) -> AtlasRegionRecord | None:
        active_regions = override_regions if override_regions is not None else self.regions
        if region_id in active_regions:
            return active_regions[region_id]

        if self.region_repository is None:
            return None

        record = self.region_repository.get_region_by_id(region_id=region_id)
        if record is None:
            return None
        if isinstance(record, AtlasRegionRecord):
            self._validate_region_record(record)
            return record

        region = self._region_from_mapping(record)
        self._validate_region_record(region)
        return region

    def _region_from_mapping(self, record: Mapping[str, Any]) -> AtlasRegionRecord:
        normalized = {str(key).strip().lower(): value for key, value in record.items()}
        region_id_value = self._first_present(normalized, ("region_id", "id", "label_id"))
        name_value = self._first_present(normalized, ("name", "region_name", "label_name"))

        if region_id_value is None or str(region_id_value).strip() == "":
            raise RegionLabelReadError("Region record is missing region_id")
        if name_value is None or str(name_value).strip() == "":
            raise RegionLabelReadError("Region record is missing name")

        try:
            region_id = int(str(region_id_value).strip())
        except ValueError as exc:
            raise RegionLabelReadError(f"Region ID must be an integer: {region_id_value}") from exc

        return AtlasRegionRecord(
            region_id=region_id,
            name=str(name_value).strip(),
            acronym=self._optional_text(self._first_present(normalized, ("acronym", "abbr"))),
            parent=self._optional_text(self._first_present(normalized, ("parent", "parent_region"))),
            color=self._optional_text(self._first_present(normalized, ("color", "hex_color"))),
        )

    def _validate_region_record(self, record: AtlasRegionRecord) -> None:
        if record.region_id < 0:
            raise RegionLabelReadError("Region ID must be zero or a positive integer")
        if not record.name.strip():
            raise RegionLabelReadError("Region name must not be empty")

    def _build_result(
        self,
        *,
        case_id: str,
        voxel_coordinate: VoxelCoordinate,
        transformed_labels_path: Path,
        region_id: int,
        region_record: AtlasRegionRecord | None,
    ) -> RegionLookupResult:
        if region_record is None:
            return RegionLookupResult(
                case_id=case_id,
                voxel_coordinate=voxel_coordinate,
                transformed_labels_path=str(transformed_labels_path),
                region_id=region_id,
                found=False,
            )

        return RegionLookupResult(
            case_id=case_id,
            voxel_coordinate=voxel_coordinate,
            transformed_labels_path=str(transformed_labels_path),
            region_id=region_record.region_id,
            found=True,
            name=region_record.name,
            acronym=region_record.acronym,
            parent=region_record.parent,
            color=region_record.color,
        )

    def _first_present(self, record: Mapping[str, Any], keys: tuple[str, ...]) -> Any:
        for key in keys:
            if key in record:
                return record[key]

        return None

    def _optional_text(self, value: Any) -> str | None:
        if value is None:
            return None

        text = str(value).strip()
        return text or None

    def _coerce_index(self, value: Any, label: str) -> int:
        if isinstance(value, bool):
            raise InvalidRegionLookupInputError(f"{label} must be an integer")
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            if not math.isfinite(value) or not value.is_integer():
                raise InvalidRegionLookupInputError(f"{label} must be an integer")
            return int(value)
        if isinstance(value, str):
            clean_value = value.strip()
            if not clean_value:
                raise InvalidRegionLookupInputError(f"{label} must be an integer")
            try:
                return int(clean_value)
            except ValueError as exc:
                raise InvalidRegionLookupInputError(f"{label} must be an integer") from exc

        raise InvalidRegionLookupInputError(f"{label} must be an integer")
