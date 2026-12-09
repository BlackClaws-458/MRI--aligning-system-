from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from app.engines.nifti_reader_engine import NiftiMetadataResult


FINE_RESOLUTION_TIER = "fine"
STANDARD_RESOLUTION_TIER = "standard"
COARSE_RESOLUTION_TIER = "coarse_only"
UNSUPPORTED_RESOLUTION_TIER = "unsupported"


class AcquisitionHarmonizationError(Exception):
    """Raised when acquisition geometry cannot be profiled safely."""


@dataclass(frozen=True)
class HarmonizationPolicy:
    """Initial resolution policy; thresholds must be re-tuned from validation data."""

    fine_max_resolution_ratio: float = 1.5
    fine_max_anisotropy_ratio: float = 1.5
    standard_max_resolution_ratio: float = 2.5
    standard_max_anisotropy_ratio: float = 3.0
    coarse_max_resolution_ratio: float = 5.0
    coarse_max_anisotropy_ratio: float = 6.0
    minimum_coarse_thick_axis_slices: int = 24

    def __post_init__(self) -> None:
        numeric_values = (
            self.fine_max_resolution_ratio,
            self.fine_max_anisotropy_ratio,
            self.standard_max_resolution_ratio,
            self.standard_max_anisotropy_ratio,
            self.coarse_max_resolution_ratio,
            self.coarse_max_anisotropy_ratio,
        )
        if any(not math.isfinite(value) or value < 1.0 for value in numeric_values):
            raise ValueError("Harmonization ratios must be finite values of at least 1")
        if not (
            self.fine_max_resolution_ratio
            <= self.standard_max_resolution_ratio
            <= self.coarse_max_resolution_ratio
        ):
            raise ValueError("Resolution-ratio thresholds must increase from fine to coarse")
        if not (
            self.fine_max_anisotropy_ratio
            <= self.standard_max_anisotropy_ratio
            <= self.coarse_max_anisotropy_ratio
        ):
            raise ValueError("Anisotropy thresholds must increase from fine to coarse")
        if self.minimum_coarse_thick_axis_slices <= 0:
            raise ValueError("minimum_coarse_thick_axis_slices must be greater than zero")


@dataclass(frozen=True)
class AcquisitionHarmonizationResult:
    """Geometry profile and route recommendation shared by ANTs and future AI registration."""

    source_dimensions: tuple[int, int, int]
    source_spacing_mm: tuple[float, float, float]
    source_voxel_units: str
    source_orientation: tuple[str, str, str]
    source_physical_extent_mm: tuple[float, float, float]
    reference_dimensions: tuple[int, int, int]
    reference_spacing_mm: tuple[float, float, float]
    reference_voxel_units: str
    reference_orientation: tuple[str, str, str]
    reference_physical_extent_mm: tuple[float, float, float]
    slice_thickness_mm: float
    slice_thickness_source: str
    thick_axis_index: int
    thick_axis_slices: int
    anisotropy_ratio: float
    spacing_ratio_to_reference: tuple[float, float, float]
    effective_resolution_ratio: float
    resolution_tier: str
    confidence: str
    allowed_detail_level: str
    registration_allowed: bool
    recommended_registration_recipe: str | None
    ai_canonical_spacing_mm: tuple[float, float, float]
    warnings: tuple[str, ...]
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_status": "provisional_until_resolution_stratified_validation",
            "source": {
                "dimensions": list(self.source_dimensions),
                "spacing_mm": list(self.source_spacing_mm),
                "voxel_units": self.source_voxel_units,
                "orientation": list(self.source_orientation),
                "physical_extent_mm": list(self.source_physical_extent_mm),
            },
            "reference": {
                "dimensions": list(self.reference_dimensions),
                "spacing_mm": list(self.reference_spacing_mm),
                "voxel_units": self.reference_voxel_units,
                "orientation": list(self.reference_orientation),
                "physical_extent_mm": list(self.reference_physical_extent_mm),
            },
            "acquisition": {
                "slice_thickness_mm": self.slice_thickness_mm,
                "slice_thickness_source": self.slice_thickness_source,
                "thick_axis_index": self.thick_axis_index,
                "thick_axis_slices": self.thick_axis_slices,
                "anisotropy_ratio": self.anisotropy_ratio,
                "spacing_ratio_to_reference": list(self.spacing_ratio_to_reference),
                "effective_resolution_ratio": self.effective_resolution_ratio,
            },
            "decision": {
                "resolution_tier": self.resolution_tier,
                "confidence": self.confidence,
                "allowed_detail_level": self.allowed_detail_level,
                "registration_allowed": self.registration_allowed,
                "recommended_registration_recipe": self.recommended_registration_recipe,
                "ants_preprocessing_spacing_mm": None,
                "ai_canonical_spacing_mm": list(self.ai_canonical_spacing_mm),
            },
            "warnings": list(self.warnings),
            "reasons": list(self.reasons),
            "note": (
                "ANTs retains native physical spacing and receives the empirically selected recipe. "
                "A future AI route will use the canonical spacing while retaining this acquisition profile. "
                "Resampling never upgrades the effective anatomical resolution."
            ),
        }


class AcquisitionHarmonizationEngine:
    """
    Profiles MRI acquisition geometry before preprocessing and registration.

    The engine does not invent missing resolution. It selects a processing tier,
    an ANTs recipe, and the maximum anatomical detail that may be reported.
    """

    def __init__(self, *, policy: HarmonizationPolicy | None = None) -> None:
        self.policy = policy or HarmonizationPolicy()

    def profile(
        self,
        *,
        source_metadata: NiftiMetadataResult,
        reference_metadata: NiftiMetadataResult,
        acquisition_metadata: Mapping[str, Any] | Sequence[Any] | None = None,
    ) -> AcquisitionHarmonizationResult:
        source_dimensions = self._dimensions(source_metadata.dimensions, "source MRI")
        source_spacing, source_units, source_unit_warning = self._spacing_mm(
            source_metadata,
            "source MRI",
        )
        source_orientation = self._orientation(source_metadata.orientation, "source MRI")
        reference_dimensions = self._dimensions(reference_metadata.dimensions, "reference MRI")
        reference_spacing, reference_units, reference_unit_warning = self._spacing_mm(
            reference_metadata,
            "reference MRI",
        )
        reference_orientation = self._orientation(reference_metadata.orientation, "reference MRI")

        declared_slice_thickness, invalid_slice_thickness = self._slice_thickness(acquisition_metadata)
        largest_spacing = max(source_spacing)
        if declared_slice_thickness is None:
            slice_thickness = largest_spacing
            slice_thickness_source = "largest_nifti_spacing_proxy"
        else:
            slice_thickness = declared_slice_thickness
            slice_thickness_source = "json_SliceThickness"

        thick_axis_index = source_spacing.index(largest_spacing)
        thick_axis_slices = source_dimensions[thick_axis_index]
        anisotropy_ratio = largest_spacing / min(source_spacing)

        source_sorted = sorted(source_spacing)
        reference_sorted = sorted(reference_spacing)
        spacing_ratios = tuple(
            source_value / reference_value
            for source_value, reference_value in zip(source_sorted, reference_sorted)
        )
        effective_resolution_ratio = max(
            *spacing_ratios,
            max(slice_thickness, largest_spacing) / max(reference_spacing),
        )

        tier = self._resolution_tier(
            effective_resolution_ratio=effective_resolution_ratio,
            anisotropy_ratio=anisotropy_ratio,
            thick_axis_slices=thick_axis_slices,
        )
        confidence, detail_level, registration_allowed, recipe = self._tier_decision(tier)

        warnings = [
            warning
            for warning in (source_unit_warning, reference_unit_warning)
            if warning is not None
        ]
        reasons: list[str] = [
            f"Effective resolution is {effective_resolution_ratio:.3g}x the reference resolution",
            f"Voxel-spacing anisotropy ratio is {anisotropy_ratio:.3g}",
            f"The thick axis contains {thick_axis_slices} slices",
        ]
        if declared_slice_thickness is None:
            warnings.append(
                "JSON SliceThickness is unavailable; the largest NIfTI voxel spacing is being used "
                "as a conservative proxy."
            )
        if invalid_slice_thickness:
            warnings.append("JSON SliceThickness is present but invalid and was ignored.")
        if tier == STANDARD_RESOLUTION_TIER:
            warnings.append(
                "Acquisition resolution differs materially from the reference; fine boundaries require QC "
                "and derived subregions must not be reported."
            )
        elif tier == COARSE_RESOLUTION_TIER:
            warnings.append(
                "The acquisition supports coarse registration only; fine derived subregions must not be reported."
            )
        elif tier == UNSUPPORTED_RESOLUTION_TIER:
            warnings.append(
                "The acquisition is outside the provisional validated resolution envelope; registration is blocked."
            )

        return AcquisitionHarmonizationResult(
            source_dimensions=source_dimensions,
            source_spacing_mm=source_spacing,
            source_voxel_units=source_units,
            source_orientation=source_orientation,
            source_physical_extent_mm=self._physical_extent(source_dimensions, source_spacing),
            reference_dimensions=reference_dimensions,
            reference_spacing_mm=reference_spacing,
            reference_voxel_units=reference_units,
            reference_orientation=reference_orientation,
            reference_physical_extent_mm=self._physical_extent(reference_dimensions, reference_spacing),
            slice_thickness_mm=slice_thickness,
            slice_thickness_source=slice_thickness_source,
            thick_axis_index=thick_axis_index,
            thick_axis_slices=thick_axis_slices,
            anisotropy_ratio=anisotropy_ratio,
            spacing_ratio_to_reference=spacing_ratios,
            effective_resolution_ratio=effective_resolution_ratio,
            resolution_tier=tier,
            confidence=confidence,
            allowed_detail_level=detail_level,
            registration_allowed=registration_allowed,
            recommended_registration_recipe=recipe,
            ai_canonical_spacing_mm=reference_spacing,
            warnings=tuple(warnings),
            reasons=tuple(reasons),
        )

    def _resolution_tier(
        self,
        *,
        effective_resolution_ratio: float,
        anisotropy_ratio: float,
        thick_axis_slices: int,
    ) -> str:
        if (
            effective_resolution_ratio <= self.policy.fine_max_resolution_ratio
            and anisotropy_ratio <= self.policy.fine_max_anisotropy_ratio
        ):
            return FINE_RESOLUTION_TIER
        if (
            effective_resolution_ratio <= self.policy.standard_max_resolution_ratio
            and anisotropy_ratio <= self.policy.standard_max_anisotropy_ratio
        ):
            return STANDARD_RESOLUTION_TIER
        if (
            effective_resolution_ratio <= self.policy.coarse_max_resolution_ratio
            and anisotropy_ratio <= self.policy.coarse_max_anisotropy_ratio
            and thick_axis_slices >= self.policy.minimum_coarse_thick_axis_slices
        ):
            return COARSE_RESOLUTION_TIER
        return UNSUPPORTED_RESOLUTION_TIER

    def _tier_decision(self, tier: str) -> tuple[str, str, bool, str | None]:
        if tier == FINE_RESOLUTION_TIER:
            return "high", "full", True, "direct_syn_dense_affine"
        if tier == STANDARD_RESOLUTION_TIER:
            return "medium", "trusted_regions_only", True, "direct_syn_dense_affine"
        if tier == COARSE_RESOLUTION_TIER:
            return "low", "macro_regions_only", True, "direct_syn_dense_affine"
        return "unsupported", "none", False, None

    def _dimensions(self, values: tuple[int, ...], label: str) -> tuple[int, int, int]:
        if len(values) != 3:
            raise AcquisitionHarmonizationError(f"{label} must be a 3D volume")
        dimensions = tuple(int(value) for value in values)
        if any(value <= 0 for value in dimensions):
            raise AcquisitionHarmonizationError(f"{label} dimensions must be positive")
        return dimensions  # type: ignore[return-value]

    def _spacing(self, values: tuple[float, ...], label: str) -> tuple[float, float, float]:
        if len(values) < 3:
            raise AcquisitionHarmonizationError(f"{label} must contain three spacing values")
        spacing = tuple(float(value) for value in values[:3])
        if any(not math.isfinite(value) or value <= 0 for value in spacing):
            raise AcquisitionHarmonizationError(f"{label} spacing must contain positive finite values")
        return spacing  # type: ignore[return-value]

    def _spacing_mm(
        self,
        metadata: NiftiMetadataResult,
        label: str,
    ) -> tuple[tuple[float, float, float], str, str | None]:
        spacing = self._spacing(metadata.spacing, label)
        raw_units = metadata.metadata.get("voxel_units")
        normalized_units = str(raw_units or "").strip().casefold()
        unit_factors = {
            "mm": 1.0,
            "millimeter": 1.0,
            "millimeters": 1.0,
            "millimetre": 1.0,
            "millimetres": 1.0,
            "meter": 1000.0,
            "meters": 1000.0,
            "metre": 1000.0,
            "metres": 1000.0,
            "m": 1000.0,
            "micron": 0.001,
            "microns": 0.001,
            "micrometer": 0.001,
            "micrometers": 0.001,
            "micrometre": 0.001,
            "micrometres": 0.001,
            "um": 0.001,
        }
        if normalized_units in {"", "unknown"}:
            return (
                spacing,
                "assumed_mm",
                f"{label} voxel units are missing or unknown; spacing is provisionally assumed to be mm.",
            )
        if normalized_units not in unit_factors:
            raise AcquisitionHarmonizationError(
                f"{label} uses unsupported voxel units: {raw_units}"
            )

        factor = unit_factors[normalized_units]
        spacing_mm = tuple(value * factor for value in spacing)
        return spacing_mm, "mm", None  # type: ignore[return-value]

    def _orientation(self, values: tuple[str, ...], label: str) -> tuple[str, str, str]:
        if len(values) != 3 or any(not str(value).strip() for value in values):
            raise AcquisitionHarmonizationError(f"{label} must contain three orientation codes")
        return tuple(str(value) for value in values)  # type: ignore[return-value]

    def _physical_extent(
        self,
        dimensions: tuple[int, int, int],
        spacing: tuple[float, float, float],
    ) -> tuple[float, float, float]:
        return tuple(float(size) * value for size, value in zip(dimensions, spacing))  # type: ignore[return-value]

    def _slice_thickness(
        self,
        acquisition_metadata: Mapping[str, Any] | Sequence[Any] | None,
    ) -> tuple[float | None, bool]:
        if acquisition_metadata is None:
            return None, False

        found_value: Any | None = None
        for key, value in self._metadata_items(acquisition_metadata):
            normalized_key = "".join(character for character in key.casefold() if character.isalnum())
            if normalized_key == "slicethickness":
                found_value = value
                break

        if found_value is None:
            return None, False
        if isinstance(found_value, Sequence) and not isinstance(found_value, (str, bytes, bytearray)):
            found_value = found_value[0] if found_value else None
        try:
            thickness = float(found_value)
        except (TypeError, ValueError):
            return None, True
        if not math.isfinite(thickness) or thickness <= 0:
            return None, True
        return thickness, False

    def _metadata_items(self, value: Any) -> list[tuple[str, Any]]:
        items: list[tuple[str, Any]] = []
        if isinstance(value, Mapping):
            for key, nested_value in value.items():
                items.append((str(key), nested_value))
                items.extend(self._metadata_items(nested_value))
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            for nested_value in value:
                items.extend(self._metadata_items(nested_value))
        return items
