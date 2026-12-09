from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Protocol

from app.engines.nifti_reader_engine import NiftiMetadataResult, NiftiReaderEngine


class AtlasLoaderError(Exception):
    """Base error raised by the reference atlas loader engine."""


class AtlasFileNotFoundError(AtlasLoaderError):
    """Raised when an atlas file or region table cannot be found."""


class AtlasRegionTableError(AtlasLoaderError):
    """Raised when region records are missing or malformed."""


class AtlasCompatibilityError(AtlasLoaderError):
    """Raised when reference MRI and atlas labels are not geometrically compatible."""


class AtlasRegionRepository(Protocol):
    """Database boundary used when regions come from SQL instead of regions.csv."""

    def list_regions(self) -> Iterable[Mapping[str, Any] | "AtlasRegionRecord"]:
        ...


@dataclass(frozen=True)
class AtlasRegionRecord:
    """One anatomical label record from regions.csv or the regions database table."""

    region_id: int
    name: str
    acronym: str | None = None
    parent: str | None = None
    color: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "region_id": self.region_id,
            "name": self.name,
            "acronym": self.acronym,
            "parent": self.parent,
            "color": self.color,
        }


@dataclass(frozen=True)
class AtlasLoadResult:
    """Engine 4 output passed to registration and label transformation engines."""

    reference_mri_path: str
    atlas_labels_path: str
    regions_source: str
    reference_metadata: NiftiMetadataResult
    label_metadata: NiftiMetadataResult
    regions: dict[int, AtlasRegionRecord]
    compatible: bool
    warnings: list[str]


@dataclass(frozen=True)
class AtlasSubjectRecord:
    """One manually labelled atlas subject in a multi-atlas package."""

    subject_id: str
    reference_mri_path: str
    atlas_labels_path: str
    reference_metadata: NiftiMetadataResult
    label_metadata: NiftiMetadataResult


@dataclass(frozen=True)
class MultiAtlasLoadResult:
    """Validated collection of labelled MRI subjects used for multi-atlas fusion."""

    package_root: str
    subjects: tuple[AtlasSubjectRecord, ...]
    expected_subject_count: int
    warnings: list[str]

    @property
    def subject_count(self) -> int:
        return len(self.subjects)


class ReferenceAtlasLoaderEngine:
    """
    Loads one 3D MRI reference atlas package.

    Receives:
        reference_mri_path: reference MRI NIfTI.
        atlas_labels_path: label/annotation NIfTI in the same atlas space.
        regions_csv_path or region_repository: label IDs and anatomical names.

    Returns:
        AtlasLoadResult with paths, NIfTI metadata, region table, and compatibility checks.
        The full 3D voxel arrays are not loaded or stored by this engine.
    """

    def __init__(
        self,
        *,
        reference_mri_path: str | Path,
        atlas_labels_path: str | Path,
        regions_csv_path: str | Path | None = None,
        region_repository: AtlasRegionRepository | None = None,
        nifti_reader: NiftiReaderEngine | None = None,
        spacing_tolerance: float = 1e-6,
        affine_tolerance: float = 1e-5,
    ) -> None:
        self.reference_mri_path = Path(reference_mri_path)
        self.atlas_labels_path = Path(atlas_labels_path)
        self.regions_csv_path = Path(regions_csv_path) if regions_csv_path is not None else None
        self.region_repository = region_repository
        self.nifti_reader = nifti_reader or NiftiReaderEngine()
        self.spacing_tolerance = spacing_tolerance
        self.affine_tolerance = affine_tolerance

        if self.regions_csv_path is None and self.region_repository is None:
            raise AtlasRegionTableError("Either regions_csv_path or region_repository is required")
        if self.spacing_tolerance < 0:
            raise ValueError("spacing_tolerance must be zero or greater")
        if self.affine_tolerance < 0:
            raise ValueError("affine_tolerance must be zero or greater")

    def load_atlas(self) -> AtlasLoadResult:
        """
        Read atlas metadata, load region names, and verify atlas-label compatibility.
        """
        reference_metadata = self.nifti_reader.read_metadata(self.reference_mri_path)
        label_metadata = self.nifti_reader.read_metadata(self.atlas_labels_path)
        regions, regions_source = self._load_regions()
        warnings = self._check_compatibility(reference_metadata, label_metadata)

        return AtlasLoadResult(
            reference_mri_path=str(self.reference_mri_path),
            atlas_labels_path=str(self.atlas_labels_path),
            regions_source=regions_source,
            reference_metadata=reference_metadata,
            label_metadata=label_metadata,
            regions=regions,
            compatible=True,
            warnings=warnings,
        )

    def _load_regions(self) -> tuple[dict[int, AtlasRegionRecord], str]:
        if self.region_repository is not None:
            regions = self._records_to_region_map(self.region_repository.list_regions())
            return regions, "database"

        if self.regions_csv_path is None:
            raise AtlasRegionTableError("regions_csv_path is required when no repository is configured")
        if not self.regions_csv_path.exists():
            raise AtlasFileNotFoundError(f"Region table does not exist: {self.regions_csv_path}")
        if not self.regions_csv_path.is_file():
            raise AtlasRegionTableError(f"Region table path is not a file: {self.regions_csv_path}")

        with self.regions_csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            if reader.fieldnames is None:
                raise AtlasRegionTableError("Region CSV must include a header row")

            regions = self._records_to_region_map(reader)

        return regions, str(self.regions_csv_path)

    def _records_to_region_map(
        self,
        records: Iterable[Mapping[str, Any] | AtlasRegionRecord],
    ) -> dict[int, AtlasRegionRecord]:
        region_map: dict[int, AtlasRegionRecord] = {}

        for record in records:
            region = record if isinstance(record, AtlasRegionRecord) else self._region_from_mapping(record)
            self._validate_region_record(region)
            if region.region_id in region_map:
                raise AtlasRegionTableError(f"Duplicate region_id in region table: {region.region_id}")

            region_map[region.region_id] = region

        if not region_map:
            raise AtlasRegionTableError("Region table must contain at least one region")

        return region_map

    def _region_from_mapping(self, row: Mapping[str, Any]) -> AtlasRegionRecord:
        normalized_row = {str(key).strip().lower(): value for key, value in row.items()}
        region_id_value = self._first_present(normalized_row, ("region_id", "id", "label_id"))
        name_value = self._first_present(normalized_row, ("name", "region_name", "label_name"))

        if region_id_value is None or str(region_id_value).strip() == "":
            raise AtlasRegionTableError("Each region must include region_id, id, or label_id")
        if name_value is None or str(name_value).strip() == "":
            raise AtlasRegionTableError("Each region must include name, region_name, or label_name")

        try:
            region_id = int(str(region_id_value).strip())
        except ValueError as exc:
            raise AtlasRegionTableError(f"Region ID must be an integer: {region_id_value}") from exc

        return AtlasRegionRecord(
            region_id=region_id,
            name=str(name_value).strip(),
            acronym=self._optional_text(self._first_present(normalized_row, ("acronym", "abbr"))),
            parent=self._optional_text(self._first_present(normalized_row, ("parent", "parent_region"))),
            color=self._optional_text(self._first_present(normalized_row, ("color", "hex_color"))),
        )

    def _validate_region_record(self, region: AtlasRegionRecord) -> None:
        if region.region_id < 0:
            raise AtlasRegionTableError("Region ID must be zero or a positive integer")
        if not region.name.strip():
            raise AtlasRegionTableError("Region name must not be empty")

    def _first_present(self, row: Mapping[str, Any], keys: tuple[str, ...]) -> Any:
        for key in keys:
            if key in row:
                return row[key]
        return None

    def _optional_text(self, value: Any) -> str | None:
        if value is None:
            return None

        text = str(value).strip()
        return text or None

    def _check_compatibility(
        self,
        reference_metadata: NiftiMetadataResult,
        label_metadata: NiftiMetadataResult,
    ) -> list[str]:
        warnings: list[str] = []

        if reference_metadata.dimensions != label_metadata.dimensions:
            raise AtlasCompatibilityError(
                "Reference MRI and atlas label volume dimensions must match exactly"
            )

        reference_spacing = reference_metadata.spacing[:3]
        label_spacing = label_metadata.spacing[:3]
        if len(reference_spacing) < 3 or len(label_spacing) < 3:
            raise AtlasCompatibilityError(
                "Reference MRI and atlas label volume must both include 3D spacing"
            )
        if not self._vectors_close(reference_spacing, label_spacing, self.spacing_tolerance):
            raise AtlasCompatibilityError(
                "Reference MRI and atlas label volume spacing must match"
            )

        if reference_metadata.orientation != label_metadata.orientation:
            warnings.append("Reference MRI and atlas labels have different orientation codes")

        if not self._matrices_close(
            reference_metadata.affine_matrix,
            label_metadata.affine_matrix,
            self.affine_tolerance,
        ):
            warnings.append("Reference MRI and atlas labels have different affine matrices")

        return warnings

    def _vectors_close(
        self,
        first: tuple[float, ...],
        second: tuple[float, ...],
        tolerance: float,
    ) -> bool:
        return all(math.isclose(a, b, rel_tol=0.0, abs_tol=tolerance) for a, b in zip(first, second))

    def _matrices_close(
        self,
        first: list[list[float]],
        second: list[list[float]],
        tolerance: float,
    ) -> bool:
        if len(first) != len(second):
            return False

        for first_row, second_row in zip(first, second):
            if len(first_row) != len(second_row):
                return False
            if not self._vectors_close(tuple(first_row), tuple(second_row), tolerance):
                return False

        return True


class MaInVivoMultiAtlasLoaderEngine:
    """
    Discovers the Ma/NITRC BNL_NHMFL in-vivo C57BL/6J atlas package.

    The package stores one T2 MRI and one manual label volume per mouse subject:
    C57_<subject>_invivo.nii and Atlas_<subject>_invivo.nii.
    """

    ANATOMY_PATTERN = re.compile(r"^C57_(?P<subject_id>.+)_invivo\.nii(?:\.gz)?$", re.IGNORECASE)
    LABEL_PATTERN = re.compile(r"^Atlas_(?P<subject_id>.+)_invivo\.nii(?:\.gz)?$", re.IGNORECASE)

    def __init__(
        self,
        *,
        package_root: str | Path,
        nifti_reader: NiftiReaderEngine | None = None,
        expected_subject_count: int = 11,
        spacing_tolerance: float = 1e-6,
        affine_tolerance: float = 1e-5,
    ) -> None:
        self.package_root = Path(package_root)
        self.nifti_reader = nifti_reader or NiftiReaderEngine()
        self.expected_subject_count = expected_subject_count
        self.spacing_tolerance = spacing_tolerance
        self.affine_tolerance = affine_tolerance

        if self.expected_subject_count <= 0:
            raise ValueError("expected_subject_count must be greater than zero")
        if self.spacing_tolerance < 0:
            raise ValueError("spacing_tolerance must be zero or greater")
        if self.affine_tolerance < 0:
            raise ValueError("affine_tolerance must be zero or greater")

    def load_package(self) -> MultiAtlasLoadResult:
        if not self.package_root.exists():
            raise AtlasFileNotFoundError(f"Multi-atlas package root does not exist: {self.package_root}")
        if not self.package_root.is_dir():
            raise AtlasFileNotFoundError(f"Multi-atlas package root is not a directory: {self.package_root}")

        anatomy_paths = self._matching_paths(self.ANATOMY_PATTERN)
        label_paths = self._matching_paths(self.LABEL_PATTERN)
        missing_labels = sorted(set(anatomy_paths) - set(label_paths))
        missing_anatomy = sorted(set(label_paths) - set(anatomy_paths))
        if missing_labels:
            raise AtlasFileNotFoundError(
                "Missing Ma/NITRC label files for subjects: " + ", ".join(missing_labels)
            )
        if missing_anatomy:
            raise AtlasFileNotFoundError(
                "Missing Ma/NITRC MRI files for subjects: " + ", ".join(missing_anatomy)
            )

        subject_keys = sorted(anatomy_paths, key=str.casefold)
        if len(subject_keys) != self.expected_subject_count:
            raise AtlasCompatibilityError(
                f"Ma/NITRC multi-atlas package must contain exactly {self.expected_subject_count} "
                f"paired subjects; found {len(subject_keys)}"
            )

        warnings: list[str] = []
        subjects: list[AtlasSubjectRecord] = []
        for subject_key in subject_keys:
            subject_id, reference_path = anatomy_paths[subject_key]
            _, labels_path = label_paths[subject_key]
            reference_metadata = self.nifti_reader.read_metadata(reference_path)
            label_metadata = self.nifti_reader.read_metadata(labels_path)
            warnings.extend(self._check_subject_compatibility(subject_id, reference_metadata, label_metadata))
            subjects.append(
                AtlasSubjectRecord(
                    subject_id=subject_id,
                    reference_mri_path=str(reference_path),
                    atlas_labels_path=str(labels_path),
                    reference_metadata=reference_metadata,
                    label_metadata=label_metadata,
                )
            )

        return MultiAtlasLoadResult(
            package_root=str(self.package_root),
            subjects=tuple(subjects),
            expected_subject_count=self.expected_subject_count,
            warnings=warnings,
        )

    def _matching_paths(self, pattern: re.Pattern[str]) -> dict[str, tuple[str, Path]]:
        paths: dict[str, tuple[str, Path]] = {}
        for path in self.package_root.iterdir():
            if not path.is_file():
                continue

            match = pattern.match(path.name)
            if match is None:
                continue

            subject_id = match.group("subject_id")
            key = subject_id.casefold()
            if key in paths:
                raise AtlasCompatibilityError(f"Duplicate Ma/NITRC subject ID in package: {subject_id}")
            paths[key] = (subject_id, path)

        return paths

    def _check_subject_compatibility(
        self,
        subject_id: str,
        reference_metadata: NiftiMetadataResult,
        label_metadata: NiftiMetadataResult,
    ) -> list[str]:
        warnings: list[str] = []
        if reference_metadata.dimensions != label_metadata.dimensions:
            raise AtlasCompatibilityError(
                f"Ma/NITRC subject {subject_id} MRI and labels must have matching dimensions"
            )

        reference_spacing = reference_metadata.spacing[:3]
        label_spacing = label_metadata.spacing[:3]
        if len(reference_spacing) < 3 or len(label_spacing) < 3:
            raise AtlasCompatibilityError(
                f"Ma/NITRC subject {subject_id} MRI and labels must both include 3D spacing"
            )
        if not self._vectors_close(reference_spacing, label_spacing, self.spacing_tolerance):
            raise AtlasCompatibilityError(
                f"Ma/NITRC subject {subject_id} MRI and labels must have matching spacing"
            )

        if reference_metadata.orientation != label_metadata.orientation:
            warnings.append(f"Ma/NITRC subject {subject_id} MRI and labels have different orientation codes")

        if not self._matrices_close(
            reference_metadata.affine_matrix,
            label_metadata.affine_matrix,
            self.affine_tolerance,
        ):
            warnings.append(f"Ma/NITRC subject {subject_id} MRI and labels have different affine matrices")

        return warnings

    def _vectors_close(
        self,
        first: tuple[float, ...],
        second: tuple[float, ...],
        tolerance: float,
    ) -> bool:
        return all(math.isclose(a, b, rel_tol=0.0, abs_tol=tolerance) for a, b in zip(first, second))

    def _matrices_close(
        self,
        first: list[list[float]],
        second: list[list[float]],
        tolerance: float,
    ) -> bool:
        if len(first) != len(second):
            return False

        for first_row, second_row in zip(first, second):
            if len(first_row) != len(second_row):
                return False
            if not self._vectors_close(tuple(first_row), tuple(second_row), tolerance):
                return False

        return True
