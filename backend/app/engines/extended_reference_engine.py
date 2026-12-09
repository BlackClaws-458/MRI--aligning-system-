from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np


class ExtendedReferenceError(Exception):
    """Base error raised while building a Ma-anchored extended reference."""


class ExtendedReferenceDependencyError(ExtendedReferenceError):
    """Raised when a required scientific image library is unavailable."""


class InvalidExtendedReferenceInputError(ExtendedReferenceError):
    """Raised when atlas inputs or mapping tables are incomplete or inconsistent."""


class ExtendedReferenceBackendError(ExtendedReferenceError):
    """Raised when registration or NIfTI output generation fails."""


@dataclass(frozen=True)
class DetailedRegionMapping:
    source_label_id: int
    source_name: str
    parent_ma_id: int
    parent_ma_name: str
    output_label_id: int
    notes: str | None = None


@dataclass(frozen=True)
class ExtendedReferenceBuildOptions:
    source_affine_scale: float = 0.1
    registration_transform: str = "SyNRA"
    label_interpolator: str = "genericLabel"
    mask_all_stages: bool = False
    minimum_kept_fraction: float = 0.25
    minimum_kept_voxels: int = 100


@dataclass(frozen=True)
class ExtendedReferenceBuildResult:
    output_dir: str
    reference_mri_path: str
    trusted_ma_labels_path: str
    detailed_labels_in_ma_raw_path: str
    derived_subregions_path: str
    extended_labels_path: str
    regions_csv_path: str
    manifest_path: str
    registration_forward_transform_paths: list[str]
    registration_inverse_transform_paths: list[str]
    summary: dict[str, Any]


class MaAnchoredExtendedReferenceBuilder:
    """
    Builds one Ma/NITRC-space reference with derived MouseX/Allen subregions.

    The Ma label volume remains the boundary authority. Detailed source labels are
    kept only where their configured Ma parent label is present.
    """

    def __init__(
        self,
        *,
        antspy_module: Any | None = None,
        nibabel_module: Any | None = None,
    ) -> None:
        self._antspy_module = antspy_module
        self._nibabel_module = nibabel_module

    def build(
        self,
        *,
        ma_reference_mri_path: str | Path,
        ma_labels_path: str | Path,
        detailed_reference_mri_path: str | Path,
        detailed_labels_path: str | Path,
        ma_regions_csv_path: str | Path,
        parent_mapping_csv_path: str | Path,
        output_dir: str | Path,
        options: ExtendedReferenceBuildOptions | None = None,
    ) -> ExtendedReferenceBuildResult:
        active_options = options or ExtendedReferenceBuildOptions()
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        working_dir = output_path / "working"
        transform_dir = output_path / "transforms"
        working_dir.mkdir(parents=True, exist_ok=True)
        transform_dir.mkdir(parents=True, exist_ok=True)

        ma_reference = self._validated_file(ma_reference_mri_path, "Ma/NITRC reference MRI")
        ma_labels = self._validated_file(ma_labels_path, "Ma/NITRC labels")
        detailed_reference = self._validated_file(detailed_reference_mri_path, "detailed reference MRI")
        detailed_labels = self._validated_file(detailed_labels_path, "detailed labels")

        prepared_ma_reference = output_path / "reference_mri.nii.gz"
        prepared_ma_labels = output_path / "trusted_ma_labels.nii.gz"
        prepared_detailed_reference = working_dir / "detailed_reference_native_scale.nii.gz"
        prepared_detailed_labels = working_dir / "detailed_labels_native_scale.nii.gz"

        self._prepare_ma_reference(ma_reference, ma_labels, prepared_ma_reference, prepared_ma_labels)
        self._scaled_source_copy(
            detailed_reference,
            prepared_detailed_reference,
            scale=active_options.source_affine_scale,
            is_label=False,
        )
        self._scaled_source_copy(
            detailed_labels,
            prepared_detailed_labels,
            scale=active_options.source_affine_scale,
            is_label=True,
        )

        ants = self._ants()
        try:
            fixed = ants.image_read(str(prepared_ma_reference))
            moving = ants.image_read(str(prepared_detailed_reference))
            fixed_label_image = ants.image_read(str(prepared_ma_labels))
            moving_label_image = ants.image_read(str(prepared_detailed_labels))
            fixed_mask = ants.threshold_image(fixed_label_image, 0, 0, 0, 1)
            moving_mask = ants.threshold_image(moving_label_image, 0, 0, 0, 1)
            registration = ants.registration(
                fixed=fixed,
                moving=moving,
                type_of_transform=active_options.registration_transform,
                outprefix=str(transform_dir / "detailed_to_ma_"),
                mask=fixed_mask,
                moving_mask=moving_mask,
                mask_all_stages=active_options.mask_all_stages,
            )
            forward_transforms = self._string_list(registration.get("fwdtransforms"))
            inverse_transforms = self._string_list(registration.get("invtransforms"))
            if not forward_transforms:
                raise ExtendedReferenceBackendError("Detailed-to-Ma registration returned no forward transforms")

            registered_detailed = registration.get("warpedmovout")
            if registered_detailed is not None:
                ants.image_write(registered_detailed, str(output_path / "detailed_reference_in_ma_space.nii.gz"))

            detailed_labels_in_ma = ants.apply_transforms(
                fixed=fixed,
                moving=moving_label_image,
                transformlist=forward_transforms,
                interpolator=active_options.label_interpolator,
            )
            raw_labels_path = output_path / "detailed_labels_in_ma_space_raw.nii.gz"
            ants.image_write(detailed_labels_in_ma, str(raw_labels_path))
        except ExtendedReferenceError:
            raise
        except Exception as exc:
            raise ExtendedReferenceBackendError("Could not register detailed atlas into Ma/NITRC space") from exc

        return self.create_derived_outputs(
            ma_reference_mri_path=prepared_ma_reference,
            ma_labels_path=prepared_ma_labels,
            detailed_labels_in_ma_path=raw_labels_path,
            ma_regions_csv_path=ma_regions_csv_path,
            parent_mapping_csv_path=parent_mapping_csv_path,
            output_dir=output_path,
            minimum_kept_fraction=active_options.minimum_kept_fraction,
            minimum_kept_voxels=active_options.minimum_kept_voxels,
            manifest_extra={
                "registration": {
                    "backend": "ANTsPy",
                    "transform": active_options.registration_transform,
                    "label_interpolator": active_options.label_interpolator,
                    "forward_transforms": forward_transforms,
                    "inverse_transforms": inverse_transforms,
                    "source_affine_scale": active_options.source_affine_scale,
                    "mask_all_stages": active_options.mask_all_stages,
                }
            },
        )

    def create_derived_outputs(
        self,
        *,
        ma_reference_mri_path: str | Path,
        ma_labels_path: str | Path,
        detailed_labels_in_ma_path: str | Path,
        ma_regions_csv_path: str | Path,
        parent_mapping_csv_path: str | Path,
        output_dir: str | Path,
        minimum_kept_fraction: float = 0.25,
        minimum_kept_voxels: int = 100,
        manifest_extra: dict[str, Any] | None = None,
    ) -> ExtendedReferenceBuildResult:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        reference_output = output_path / "reference_mri.nii.gz"
        ma_labels_output = output_path / "trusted_ma_labels.nii.gz"
        raw_output = output_path / "detailed_labels_in_ma_space_raw.nii.gz"
        derived_output = output_path / "derived_subregions.nii.gz"
        extended_output = output_path / "extended_labels.nii.gz"
        regions_output = output_path / "regions.csv"
        manifest_output = output_path / "manifest.json"

        ma_reference = self._validated_file(ma_reference_mri_path, "Ma/NITRC reference MRI")
        ma_labels = self._validated_file(ma_labels_path, "Ma/NITRC labels")
        detailed_labels = self._validated_file(detailed_labels_in_ma_path, "detailed labels in Ma space")
        ma_regions_path = self._validated_file(ma_regions_csv_path, "Ma/NITRC region table")
        mapping_path = self._validated_file(parent_mapping_csv_path, "parent mapping table")

        self._copy_image_if_needed(ma_reference, reference_output, is_label=False)
        self._copy_image_if_needed(ma_labels, ma_labels_output, is_label=True)
        self._copy_image_if_needed(detailed_labels, raw_output, is_label=True)

        nib = self._nibabel()
        ma_image = nib.load(str(ma_labels_output))
        detailed_image = nib.load(str(raw_output))
        ma_data = self._label_data(ma_image)
        detailed_data = self._label_data(detailed_image)
        if ma_data.shape != detailed_data.shape:
            raise InvalidExtendedReferenceInputError(
                "Ma labels and detailed labels in Ma space must have the same voxel dimensions"
            )
        if not np.allclose(ma_image.affine, detailed_image.affine, atol=1e-4):
            raise InvalidExtendedReferenceInputError(
                "Ma labels and detailed labels in Ma space must share the same affine"
            )
        if minimum_kept_fraction < 0 or minimum_kept_fraction > 1:
            raise InvalidExtendedReferenceInputError("minimum_kept_fraction must be between 0 and 1")
        if minimum_kept_voxels < 1:
            raise InvalidExtendedReferenceInputError("minimum_kept_voxels must be at least 1")

        base_regions = self._read_region_rows(ma_regions_path)
        ma_region_names = {int(row["region_id"]): row["name"] for row in base_regions}
        mappings = self._read_parent_mappings(mapping_path, ma_region_names)

        derived = np.zeros(ma_data.shape, dtype=np.uint16)
        combined = ma_data.astype(np.uint16, copy=True)
        included_mappings: list[DetailedRegionMapping] = []
        label_quality: list[dict[str, Any]] = []
        for mapping in mappings:
            raw_mask = detailed_data == mapping.source_label_id
            parent_mask = ma_data == mapping.parent_ma_id
            kept_mask = raw_mask & parent_mask
            kept_voxels = int(np.count_nonzero(kept_mask))
            raw_voxels = int(np.count_nonzero(raw_mask))
            kept_fraction = kept_voxels / raw_voxels if raw_voxels else None
            passes_quality = (
                kept_fraction is not None
                and kept_fraction >= minimum_kept_fraction
                and kept_voxels >= minimum_kept_voxels
            )
            if passes_quality:
                derived[kept_mask] = mapping.output_label_id
                combined[kept_mask] = mapping.output_label_id
                included_mappings.append(mapping)
            exclusion_reason = None
            if not passes_quality:
                if kept_fraction is None:
                    exclusion_reason = "source label was absent after registration"
                elif kept_voxels < minimum_kept_voxels:
                    exclusion_reason = f"kept voxels below threshold {minimum_kept_voxels}"
                else:
                    exclusion_reason = f"kept fraction below threshold {minimum_kept_fraction}"
            label_quality.append(
                {
                    "source_label_id": mapping.source_label_id,
                    "output_label_id": mapping.output_label_id,
                    "name": mapping.source_name,
                    "parent_ma_id": mapping.parent_ma_id,
                    "parent_ma_name": mapping.parent_ma_name,
                    "raw_voxels": raw_voxels,
                    "kept_voxels": kept_voxels,
                    "discarded_by_parent_clip_voxels": raw_voxels - kept_voxels,
                    "kept_fraction": kept_fraction,
                    "included_in_extended_reference": passes_quality,
                    "exclusion_reason": exclusion_reason,
                }
            )

        self._save_label_image(derived, ma_image.affine, derived_output, nib)
        self._save_label_image(combined, ma_image.affine, extended_output, nib)
        self._write_extended_regions(base_regions, included_mappings, regions_output)

        summary = {
            "atlas_family": "Ma/NITRC Xe2 anchored MouseX/Allen derived reference",
            "reference_mri_path": str(reference_output),
            "trusted_ma_labels_path": str(ma_labels_output),
            "detailed_labels_in_ma_raw_path": str(raw_output),
            "derived_subregions_path": str(derived_output),
            "extended_labels_path": str(extended_output),
            "regions_csv_path": str(regions_output),
            "ma_region_count": len(base_regions),
            "configured_detailed_region_count": len(mappings),
            "included_detailed_region_count": len(included_mappings),
            "present_derived_region_count": int(np.count_nonzero(np.unique(derived))),
            "ma_foreground_voxels": int(np.count_nonzero(ma_data)),
            "derived_foreground_voxels": int(np.count_nonzero(derived)),
            "extended_foreground_voxels": int(np.count_nonzero(combined)),
            "quality_thresholds": {
                "minimum_kept_fraction": minimum_kept_fraction,
                "minimum_kept_voxels": minimum_kept_voxels,
            },
            "label_quality": label_quality,
            "scientific_note": (
                "Ma/NITRC labels remain the trusted parent boundaries. MouseX/Allen labels are "
                "derived subregions and are clipped to their configured Ma/NITRC parent region."
            ),
        }
        if manifest_extra:
            summary.update(manifest_extra)
        manifest_output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        registration = summary.get("registration") or {}
        return ExtendedReferenceBuildResult(
            output_dir=str(output_path),
            reference_mri_path=str(reference_output),
            trusted_ma_labels_path=str(ma_labels_output),
            detailed_labels_in_ma_raw_path=str(raw_output),
            derived_subregions_path=str(derived_output),
            extended_labels_path=str(extended_output),
            regions_csv_path=str(regions_output),
            manifest_path=str(manifest_output),
            registration_forward_transform_paths=list(registration.get("forward_transforms") or []),
            registration_inverse_transform_paths=list(registration.get("inverse_transforms") or []),
            summary=summary,
        )

    def _prepare_ma_reference(
        self,
        anatomy_path: Path,
        labels_path: Path,
        reference_output: Path,
        labels_output: Path,
    ) -> None:
        nib = self._nibabel()
        anatomy_image = nib.load(str(anatomy_path))
        labels_image = nib.load(str(labels_path))
        anatomy = np.nan_to_num(np.asanyarray(anatomy_image.dataobj), nan=0.0, posinf=0.0, neginf=0.0)
        labels = self._label_data(labels_image)
        if anatomy.shape != labels.shape:
            raise InvalidExtendedReferenceInputError("Ma/NITRC anatomy and labels must share voxel dimensions")
        if not np.allclose(anatomy_image.affine, labels_image.affine, atol=1e-4):
            raise InvalidExtendedReferenceInputError("Ma/NITRC anatomy and labels must share the same affine")

        masked = np.where(labels > 0, anatomy, 0.0)
        normalized = self._normalized_intensity(masked)
        self._save_float_image(normalized, anatomy_image.affine, reference_output, nib)
        self._save_label_image(labels, labels_image.affine, labels_output, nib)

    def _scaled_source_copy(self, source: Path, destination: Path, *, scale: float, is_label: bool) -> None:
        if scale <= 0 or not math.isfinite(scale):
            raise InvalidExtendedReferenceInputError("source_affine_scale must be a positive finite number")
        nib = self._nibabel()
        image = nib.load(str(source))
        affine = image.affine.copy()
        affine[:3, :] *= scale
        if is_label:
            data = self._label_data(image)
            self._save_label_image(data, affine, destination, nib)
        else:
            data = self._normalized_intensity(np.asanyarray(image.dataobj))
            self._save_float_image(data, affine, destination, nib)

    def _copy_image_if_needed(self, source: Path, destination: Path, *, is_label: bool) -> None:
        if source.resolve() == destination.resolve():
            return
        nib = self._nibabel()
        image = nib.load(str(source))
        if is_label:
            self._save_label_image(self._label_data(image), image.affine, destination, nib)
        else:
            data = np.nan_to_num(np.asanyarray(image.dataobj), nan=0.0, posinf=0.0, neginf=0.0)
            self._save_float_image(data.astype(np.float32), image.affine, destination, nib)

    def _read_parent_mappings(
        self,
        mapping_path: Path,
        ma_region_names: dict[int, str],
    ) -> list[DetailedRegionMapping]:
        mappings: list[DetailedRegionMapping] = []
        with mapping_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            if reader.fieldnames is None:
                raise InvalidExtendedReferenceInputError("Parent mapping table must include a header row")
            for row in reader:
                include = str(row.get("include", "")).strip().casefold()
                if include not in {"yes", "true", "1"}:
                    continue
                source_label_id = self._required_int(row, "source_label_id")
                parent_ma_id = self._required_int(row, "parent_ma_id")
                source_name = self._required_text(row, "source_name")
                parent_ma_name = self._required_text(row, "parent_ma_name")
                if parent_ma_id not in ma_region_names:
                    raise InvalidExtendedReferenceInputError(
                        f"Parent mapping references unknown Ma/NITRC label {parent_ma_id}"
                    )
                if ma_region_names[parent_ma_id] != parent_ma_name:
                    raise InvalidExtendedReferenceInputError(
                        f"Parent label {parent_ma_id} name mismatch: "
                        f"{parent_ma_name} != {ma_region_names[parent_ma_id]}"
                    )
                mappings.append(
                    DetailedRegionMapping(
                        source_label_id=source_label_id,
                        source_name=source_name,
                        parent_ma_id=parent_ma_id,
                        parent_ma_name=parent_ma_name,
                        output_label_id=1000 + source_label_id,
                        notes=self._optional_text(row.get("notes")),
                    )
                )

        if not mappings:
            raise InvalidExtendedReferenceInputError("Parent mapping table has no included detailed labels")
        return mappings

    def _read_region_rows(self, regions_path: Path) -> list[dict[str, str]]:
        with regions_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            if reader.fieldnames is None:
                raise InvalidExtendedReferenceInputError("Ma/NITRC region table must include a header row")
            rows = []
            for row in reader:
                region_id = self._required_int(row, "region_id")
                name = self._required_text(row, "name")
                rows.append(
                    {
                        "region_id": str(region_id),
                        "name": name,
                        "acronym": self._optional_text(row.get("acronym")) or "",
                        "parent": self._optional_text(row.get("parent")) or "",
                        "color": self._optional_text(row.get("color")) or "",
                    }
                )
        if not rows:
            raise InvalidExtendedReferenceInputError("Ma/NITRC region table is empty")
        return rows

    def _write_extended_regions(
        self,
        base_regions: list[dict[str, str]],
        mappings: list[DetailedRegionMapping],
        destination: Path,
    ) -> None:
        rows = list(base_regions)
        for mapping in mappings:
            rows.append(
                {
                    "region_id": str(mapping.output_label_id),
                    "name": f"MouseX/Allen derived {mapping.source_name}",
                    "acronym": f"MX{mapping.source_label_id}",
                    "parent": mapping.parent_ma_name,
                    "color": self._color_for_label(mapping.output_label_id),
                }
            )
        with destination.open("w", encoding="utf-8", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=["region_id", "name", "acronym", "parent", "color"])
            writer.writeheader()
            writer.writerows(rows)

    def _validated_file(self, path: str | Path, label: str) -> Path:
        clean_path = Path(path)
        if not clean_path.exists():
            raise InvalidExtendedReferenceInputError(f"{label} does not exist: {clean_path}")
        if not clean_path.is_file():
            raise InvalidExtendedReferenceInputError(f"{label} path is not a file: {clean_path}")
        return clean_path

    def _label_data(self, image: Any) -> np.ndarray:
        data = np.nan_to_num(np.asanyarray(image.dataobj), nan=0.0, posinf=0.0, neginf=0.0)
        return np.rint(data).astype(np.uint16)

    def _normalized_intensity(self, data: np.ndarray) -> np.ndarray:
        clean = np.nan_to_num(np.asarray(data, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        nonzero = clean[clean != 0]
        if nonzero.size == 0:
            raise InvalidExtendedReferenceInputError("Reference MRI contains no non-zero finite intensities")
        lower, upper = np.percentile(nonzero, (1.0, 99.0))
        if not math.isfinite(float(lower)) or not math.isfinite(float(upper)) or upper <= lower:
            raise InvalidExtendedReferenceInputError("Reference MRI intensity range is not usable")
        return np.clip((clean - lower) / (upper - lower), 0.0, 1.0).astype(np.float32)

    def _save_float_image(self, data: np.ndarray, affine: np.ndarray, destination: Path, nib: Any) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        image = nib.Nifti1Image(data.astype(np.float32), affine)
        image.set_qform(affine, code=1)
        image.set_sform(affine, code=1)
        image.header.set_xyzt_units("mm")
        nib.save(image, str(destination))

    def _save_label_image(self, data: np.ndarray, affine: np.ndarray, destination: Path, nib: Any) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        image = nib.Nifti1Image(data.astype(np.uint16), affine)
        image.set_qform(affine, code=1)
        image.set_sform(affine, code=1)
        image.header.set_xyzt_units("mm")
        nib.save(image, str(destination))

    def _required_text(self, row: dict[str, Any], key: str) -> str:
        value = self._optional_text(row.get(key))
        if value is None:
            raise InvalidExtendedReferenceInputError(f"Missing required value in mapping/region table: {key}")
        return value

    def _required_int(self, row: dict[str, Any], key: str) -> int:
        value = self._required_text(row, key)
        try:
            return int(value)
        except ValueError as exc:
            raise InvalidExtendedReferenceInputError(f"{key} must be an integer: {value}") from exc

    def _optional_text(self, value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    def _string_list(self, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, (str, Path)):
            return [str(value)]
        try:
            return [str(item) for item in value]
        except TypeError:
            return [str(value)]

    def _color_for_label(self, label_id: int) -> str:
        value = (label_id * 2654435761) & 0xFFFFFF
        return f"#{value:06x}"

    def _ants(self) -> Any:
        if self._antspy_module is not None:
            return self._antspy_module
        try:
            self._antspy_module = import_module("ants")
        except ModuleNotFoundError as exc:
            raise ExtendedReferenceDependencyError("ANTsPy is required to build the extended reference") from exc
        return self._antspy_module

    def _nibabel(self) -> Any:
        if self._nibabel_module is not None:
            return self._nibabel_module
        try:
            self._nibabel_module = import_module("nibabel")
        except ModuleNotFoundError as exc:
            raise ExtendedReferenceDependencyError("NiBabel is required to build the extended reference") from exc
        return self._nibabel_module
