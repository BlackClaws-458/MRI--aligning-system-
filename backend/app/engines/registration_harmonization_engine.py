from __future__ import annotations

import itertools
import math
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter


class RegistrationHarmonizationError(Exception):
    """Raised when mask-guided registration cannot be evaluated safely."""


_ORIENTATION_FAMILIES = (
    ("a", "p"),
    ("s", "i"),
    ("l", "r"),
)
_ORIENTATION_AXIS = {
    value: family_index
    for family_index, family in enumerate(_ORIENTATION_FAMILIES)
    for value in family
}


@dataclass(frozen=True)
class NiftyRegDeformableConstraintSpec:
    """Mask and metric configuration for one constrained NiftyReg F3D run."""

    intensity_weight: float = 1.0
    mask_distance_weight: float = 0.0
    mask_distance_clip_mm: float = 2.0
    mask_support_margin_mm: float = 4.0
    intensity_timepoint: int = 0
    mask_distance_timepoint: int = 1
    apply_reference_mask: bool = True
    apply_floating_mask: bool = True

    def __post_init__(self) -> None:
        weights = (self.intensity_weight, self.mask_distance_weight)
        if not math.isfinite(self.intensity_weight) or self.intensity_weight <= 0.0:
            raise ValueError("The deformable intensity weight must be positive and finite")
        if (
            not math.isfinite(self.mask_distance_weight)
            or self.mask_distance_weight < 0.0
        ):
            raise ValueError(
                "The deformable mask-distance weight must be non-negative and finite"
            )
        if not math.isclose(sum(weights), 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("Deformable metric weights must sum to one")
        if (
            not math.isfinite(self.mask_distance_clip_mm)
            or self.mask_distance_clip_mm <= 0.0
        ):
            raise ValueError("Mask-distance clipping must be positive and finite")
        if (
            not math.isfinite(self.mask_support_margin_mm)
            or self.mask_support_margin_mm < 0.0
        ):
            raise ValueError("Deformable mask-support margin must be non-negative")
        if self.intensity_timepoint < 0 or self.mask_distance_timepoint < 0:
            raise ValueError("Deformable metric timepoints must be non-negative")
        if self.intensity_timepoint == self.mask_distance_timepoint:
            raise ValueError("Intensity and mask-distance channels must be distinct")

    @property
    def uses_mask_distance_channel(self) -> bool:
        return self.mask_distance_weight > 0.0

    def niftyreg_arguments(
        self,
        *,
        reference_mask_path: str | None,
        floating_mask_path: str | None,
    ) -> list[str]:
        if self.apply_reference_mask and not reference_mask_path:
            raise ValueError("The deformable reference mask path is required")
        if self.apply_floating_mask and not floating_mask_path:
            raise ValueError("The deformable floating mask path is required")
        arguments: list[str] = []
        if self.apply_reference_mask:
            arguments.extend(("-rmask", str(reference_mask_path)))
        if self.apply_floating_mask:
            arguments.extend(("-fmask", str(floating_mask_path)))
        if self.uses_mask_distance_channel:
            arguments.extend(
                (
                    "--nmi",
                    "-ssd",
                    str(self.mask_distance_timepoint),
                    "-nmiw",
                    str(self.intensity_timepoint),
                    f"{self.intensity_weight:.12g}",
                    "-nmiw",
                    str(self.mask_distance_timepoint),
                    "0",
                    "-ssdw",
                    str(self.mask_distance_timepoint),
                    f"{self.mask_distance_weight:.12g}",
                )
            )
        return arguments

    def to_dict(
        self,
        *,
        intensity_metric: str = "normalized_mutual_information",
    ) -> dict[str, Any]:
        return {
            "hard_mask_constraints": {
                "reference_space": "uploaded_subject",
                "floating_space": "atlas",
                "reference_mask_applied": self.apply_reference_mask,
                "floating_mask_applied": self.apply_floating_mask,
                "support_margin_mm": self.mask_support_margin_mm,
                "strategy": "physical_distance_dilation",
            },
            "intensity_channel": {
                "timepoint": self.intensity_timepoint,
                "metric": intensity_metric,
                "weight": self.intensity_weight,
            },
            "mask_distance_channel": {
                "enabled": self.uses_mask_distance_channel,
                "timepoint": self.mask_distance_timepoint,
                "metric": "normalized_sum_of_squared_differences",
                "weight": self.mask_distance_weight,
                "signed_distance_clip_mm": self.mask_distance_clip_mm,
            },
        }


@dataclass(frozen=True)
class ResolutionAwareDeformationSpec:
    """Physical deformation limits derived from the acquired, not resampled, grid."""

    native_sampling_mm: tuple[float, float, float]
    working_spacing_mm: tuple[float, float, float]
    sampling_ratio_to_working: tuple[float, float, float]
    anisotropy_ratio: float
    thick_axis_index: int
    adaptation_enabled: bool
    atlas_prefilter_sigma_mm: tuple[float, float, float]
    atlas_prefilter_sigma_voxels: tuple[float, float, float]
    control_point_spacing_mm: tuple[float, float, float]
    minimum_native_samples_per_control_point: float
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        vector_values = (
            self.native_sampling_mm,
            self.working_spacing_mm,
            self.sampling_ratio_to_working,
            self.atlas_prefilter_sigma_mm,
            self.atlas_prefilter_sigma_voxels,
            self.control_point_spacing_mm,
        )
        if any(len(values) != 3 for values in vector_values):
            raise ValueError("Resolution-aware deformation vectors must contain three values")
        if any(
            not math.isfinite(value) or value <= 0.0
            for values in (
                self.native_sampling_mm,
                self.working_spacing_mm,
                self.sampling_ratio_to_working,
                self.control_point_spacing_mm,
            )
            for value in values
        ):
            raise ValueError("Resolution-aware sampling and grid spacing must be positive")
        if any(
            not math.isfinite(value) or value < 0.0
            for values in (
                self.atlas_prefilter_sigma_mm,
                self.atlas_prefilter_sigma_voxels,
            )
            for value in values
        ):
            raise ValueError("Resolution-aware smoothing values must be non-negative")
        if not 0 <= self.thick_axis_index < 3:
            raise ValueError("Resolution-aware thick-axis index is invalid")
        if not math.isfinite(self.anisotropy_ratio) or self.anisotropy_ratio < 1.0:
            raise ValueError("Resolution-aware anisotropy ratio must be at least one")
        if (
            not math.isfinite(self.minimum_native_samples_per_control_point)
            or self.minimum_native_samples_per_control_point <= 0.0
        ):
            raise ValueError("Native samples per control point must be positive")

    def niftyreg_grid_arguments(self) -> list[str]:
        arguments: list[str] = []
        for option, spacing in zip(
            ("-sx", "-sy", "-sz"),
            self.control_point_spacing_mm,
        ):
            arguments.extend((option, f"{spacing:.12g}"))
        return arguments

    def to_dict(self) -> dict[str, Any]:
        return {
            "native_sampling_mm": list(self.native_sampling_mm),
            "working_spacing_mm": list(self.working_spacing_mm),
            "sampling_ratio_to_working": list(self.sampling_ratio_to_working),
            "anisotropy_ratio": self.anisotropy_ratio,
            "thick_axis_index": self.thick_axis_index,
            "adaptation_enabled": self.adaptation_enabled,
            "atlas_prefilter_sigma_mm": list(self.atlas_prefilter_sigma_mm),
            "atlas_prefilter_sigma_voxels": list(
                self.atlas_prefilter_sigma_voxels
            ),
            "control_point_spacing_mm": list(self.control_point_spacing_mm),
            "minimum_native_samples_per_control_point": (
                self.minimum_native_samples_per_control_point
            ),
            "labels_or_masks_smoothed": False,
            "resampling_creates_new_information": False,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class NiftyRegSimilaritySpec:
    """One bounded NiftyReg similarity candidate and its input representation."""

    name: str
    metric: str
    representation: str = "intensity"
    lncc_sigma_mm: float | None = None
    mind_offset_voxels: int | None = None
    adaptive: bool = True
    reason: str = ""

    def __post_init__(self) -> None:
        supported_metrics = {"nmi", "lncc", "mind_ssc"}
        supported_representations = {"intensity", "gradient_magnitude"}
        if not self.name.strip():
            raise ValueError("A similarity candidate requires a name")
        if self.metric not in supported_metrics:
            raise ValueError(f"Unsupported NiftyReg similarity metric: {self.metric}")
        if self.representation not in supported_representations:
            raise ValueError(
                f"Unsupported similarity input representation: {self.representation}"
            )
        if self.metric == "lncc":
            if (
                self.lncc_sigma_mm is None
                or not math.isfinite(self.lncc_sigma_mm)
                or self.lncc_sigma_mm <= 0.0
            ):
                raise ValueError("LNCC requires a positive finite kernel sigma")
        elif self.lncc_sigma_mm is not None:
            raise ValueError("Only LNCC accepts a kernel sigma")
        if self.metric == "mind_ssc":
            if self.mind_offset_voxels is None or self.mind_offset_voxels <= 0:
                raise ValueError("MIND-SSC requires a positive voxel offset")
        elif self.mind_offset_voxels is not None:
            raise ValueError("Only MIND-SSC accepts a descriptor offset")
        if self.representation == "gradient_magnitude" and self.metric != "nmi":
            raise ValueError("The validated gradient representation currently uses NMI")

    @property
    def report_name(self) -> str:
        names = {
            "nmi": "normalized_mutual_information",
            "lncc": "local_normalized_cross_correlation",
            "mind_ssc": "modality_independent_neighbourhood_descriptor_ssc",
        }
        return names[self.metric]

    def niftyreg_arguments(self) -> list[str]:
        if self.metric == "lncc":
            return [
                "--lncc",
                f"{self.lncc_sigma_mm:.12g}",
                "-nmiw",
                "0",
                "0",
                "-lnccw",
                "0",
                "1",
            ]
        if self.metric == "mind_ssc":
            return [
                "--mindssc",
                str(self.mind_offset_voxels),
                "-nmiw",
                "0",
                "0",
            ]
        return []

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "metric": self.report_name,
            "representation": self.representation,
            "lncc_sigma_mm": self.lncc_sigma_mm,
            "mind_offset_voxels": self.mind_offset_voxels,
            "adaptive": self.adaptive,
            "reason": self.reason,
            "niftyreg_arguments": self.niftyreg_arguments(),
        }


@dataclass(frozen=True)
class AdaptiveSimilarityDecision:
    """Affine-stage evidence used to bound deformable metric retries."""

    intensity_correlation: float | None
    gradient_correlation: float | None
    contrast_classification: str
    selected_candidates: tuple[NiftyRegSimilaritySpec, ...]
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "intensity_correlation": self.intensity_correlation,
            "gradient_correlation": self.gradient_correlation,
            "contrast_classification": self.contrast_classification,
            "selected_candidates": [
                candidate.to_dict() for candidate in self.selected_candidates
            ],
            "baseline_nmi_always_retained": True,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class OrientationCandidateAssessment:
    """Anatomical evidence for one proper orientation hypothesis."""

    orientation: str
    declared: bool
    relative_determinant: int
    score: float
    mask_profile_similarity: float
    aspect_ratio_similarity: float
    gradient_profile_similarity: float
    mapped_shape: tuple[int, int, int]
    mask_extent_voxels: tuple[int, int, int]

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["mapped_shape"] = list(self.mapped_shape)
        result["mask_extent_voxels"] = list(self.mask_extent_voxels)
        result["contains_reflection"] = self.relative_determinant < 0
        return result


@dataclass(frozen=True)
class OrientationVerificationDecision:
    """Result of comparing header orientation with anatomy-derived rotations."""

    declared_orientation: str
    atlas_orientation: str
    metadata_suspicious: bool
    best_hypothesis: str
    shortlisted_orientations: tuple[str, ...]
    score_gain_over_declared: float
    aspect_ratio_gain_over_declared: float
    proper_rotation_count: int
    excluded_reflection_count: int
    candidates: tuple[OrientationCandidateAssessment, ...]
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "declared_orientation": self.declared_orientation,
            "atlas_orientation": self.atlas_orientation,
            "metadata_suspicious": self.metadata_suspicious,
            "best_hypothesis": self.best_hypothesis,
            "shortlisted_orientations": list(self.shortlisted_orientations),
            "score_gain_over_declared": self.score_gain_over_declared,
            "aspect_ratio_gain_over_declared": self.aspect_ratio_gain_over_declared,
            "proper_rotation_count": self.proper_rotation_count,
            "excluded_reflection_count": self.excluded_reflection_count,
            "reflection_policy": "forbidden",
            "selection_policy": (
                "retain declared orientation unless a proper rotation has both "
                "materially stronger total anatomical evidence and aspect-ratio evidence"
            ),
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class OrientationAffineSelection:
    """Conservative final orientation choice after masked affine confirmation."""

    selected_orientation: str | None
    declared_orientation: str
    selected_affine_score: float | None
    declared_affine_score: float | None
    selected_affine_dice: float | None
    declared_affine_dice: float | None
    orientation_changed: bool
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RegistrationHarmonizationPolicy:
    """Provisional safeguards for automated mouse MRI registration."""

    minimum_mask_voxels: int = 100
    minimum_mask_axis_extent_voxels: int = 3
    maximum_affine_starts_for_deformable: int = 3
    deformable_variants_per_affine_start: int = 2
    maximum_adaptive_similarity_variants: int = 2
    maximum_orientation_hypotheses_for_affine: int = 4
    orientation_profile_samples: int = 64
    minimum_orientation_score_gain: float = 0.04
    minimum_orientation_aspect_ratio_gain: float = 0.10
    minimum_orientation_affine_score_gain: float = 0.02
    minimum_orientation_affine_dice_gain: float = 0.01
    orientation_mask_profile_weight: float = 0.60
    orientation_aspect_ratio_weight: float = 0.25
    orientation_gradient_profile_weight: float = 0.15
    resolution_adaptation_ratio: float = 1.50
    minimum_native_samples_per_control_point: float = 4.0
    maximum_control_point_spacing_factor: float = 4.0
    maximum_atlas_prefilter_sigma_mm: float = 0.50
    minimum_intensity_correlation_for_lncc: float = 0.35
    minimum_gradient_correlation_for_adaptive_metric: float = 0.10
    minimum_lncc_sigma_mm: float = 0.40
    maximum_lncc_sigma_mm: float = 1.20
    lncc_native_sampling_factor: float = 2.0
    mind_ssc_offset_voxels: int = 1
    minimum_affine_dice: float = 0.60
    minimum_affine_precision: float = 0.55
    minimum_affine_recall: float = 0.55
    minimum_final_dice: float = 0.80
    minimum_final_precision: float = 0.75
    minimum_final_recall: float = 0.75
    minimum_gradient_magnitude_correlation: float = 0.20
    minimum_affine_singular_value: float = 0.65
    maximum_affine_singular_value: float = 1.55
    maximum_affine_condition_number: float = 1.80
    minimum_affine_determinant: float = 0.50
    maximum_affine_determinant: float = 2.00
    maximum_nonpositive_jacobian_fraction: float = 0.001
    maximum_nonfinite_deformation_fraction: float = 0.0
    minimum_relative_jacobian_percentile_01: float = 0.25
    maximum_relative_jacobian_percentile_99: float = 4.0
    maximum_sd_log_jacobian: float = 0.35
    maximum_residual_displacement_p95_fraction: float = 0.20
    maximum_residual_displacement_max_fraction: float = 0.30
    minimum_inverse_consistency_p95_mm: float = 0.50
    inverse_consistency_native_sampling_factor: float = 2.0
    maximum_inverse_consistency_p95_brain_diagonal_fraction: float = 0.05
    minimum_uncertainty_candidates: int = 3
    maximum_uncertainty_candidates: int = 4
    minimum_region_majority_coverage: float = 0.50
    minimum_global_consensus_coverage: float = 0.70

    def __post_init__(self) -> None:
        probability_values = (
            self.minimum_affine_dice,
            self.minimum_affine_precision,
            self.minimum_affine_recall,
            self.minimum_final_dice,
            self.minimum_final_precision,
            self.minimum_final_recall,
            self.minimum_gradient_magnitude_correlation,
            self.maximum_nonpositive_jacobian_fraction,
            self.maximum_nonfinite_deformation_fraction,
            self.maximum_residual_displacement_p95_fraction,
            self.maximum_residual_displacement_max_fraction,
            self.maximum_inverse_consistency_p95_brain_diagonal_fraction,
            self.minimum_region_majority_coverage,
            self.minimum_global_consensus_coverage,
        )
        if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in probability_values):
            raise ValueError("Harmonization overlap thresholds must be finite values from zero to one")
        if (
            self.minimum_mask_voxels <= 0
            or self.minimum_mask_axis_extent_voxels <= 0
            or self.maximum_affine_starts_for_deformable <= 0
            or self.deformable_variants_per_affine_start <= 0
            or self.maximum_adaptive_similarity_variants <= 0
            or self.maximum_orientation_hypotheses_for_affine <= 1
            or self.orientation_profile_samples < 8
            or self.mind_ssc_offset_voxels <= 0
            or self.minimum_uncertainty_candidates < 2
            or self.maximum_uncertainty_candidates
            < self.minimum_uncertainty_candidates
        ):
            raise ValueError(
                "Mask-size, orientation, and deformable-attempt safeguards are invalid"
            )
        orientation_thresholds = (
            self.minimum_orientation_score_gain,
            self.minimum_orientation_aspect_ratio_gain,
            self.minimum_orientation_affine_score_gain,
            self.minimum_orientation_affine_dice_gain,
        )
        if any(
            not math.isfinite(value) or not 0.0 <= value <= 1.0
            for value in orientation_thresholds
        ):
            raise ValueError("Orientation suspicion thresholds must be from zero to one")
        orientation_weights = (
            self.orientation_mask_profile_weight,
            self.orientation_aspect_ratio_weight,
            self.orientation_gradient_profile_weight,
        )
        if any(not math.isfinite(value) or value < 0.0 for value in orientation_weights):
            raise ValueError("Orientation evidence weights must be non-negative and finite")
        if not math.isclose(sum(orientation_weights), 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("Orientation evidence weights must sum to one")
        resolution_values = (
            self.resolution_adaptation_ratio,
            self.minimum_native_samples_per_control_point,
            self.maximum_control_point_spacing_factor,
            self.maximum_atlas_prefilter_sigma_mm,
            self.minimum_lncc_sigma_mm,
            self.maximum_lncc_sigma_mm,
            self.lncc_native_sampling_factor,
        )
        if any(not math.isfinite(value) or value <= 0.0 for value in resolution_values):
            raise ValueError("Resolution-aware deformation safeguards must be positive")
        if self.resolution_adaptation_ratio < 1.0:
            raise ValueError("Resolution adaptation ratio must be at least one")
        if self.maximum_control_point_spacing_factor < 1.0:
            raise ValueError("Maximum control-point spacing factor must be at least one")
        if self.minimum_lncc_sigma_mm > self.maximum_lncc_sigma_mm:
            raise ValueError("LNCC kernel bounds are invalid")
        adaptive_thresholds = (
            self.minimum_intensity_correlation_for_lncc,
            self.minimum_gradient_correlation_for_adaptive_metric,
        )
        if any(
            not math.isfinite(value) or not -1.0 <= value <= 1.0
            for value in adaptive_thresholds
        ):
            raise ValueError("Adaptive similarity thresholds must be correlations")
        if not (
            0.0
            < self.minimum_affine_singular_value
            <= self.maximum_affine_singular_value
        ):
            raise ValueError("Affine singular-value bounds are invalid")
        if self.maximum_affine_condition_number < 1.0:
            raise ValueError("Affine condition-number limit must be at least one")
        if not (
            0.0
            < self.minimum_affine_determinant
            <= self.maximum_affine_determinant
        ):
            raise ValueError("Affine determinant bounds are invalid")
        if not (
            0.0
            < self.minimum_relative_jacobian_percentile_01
            <= 1.0
            <= self.maximum_relative_jacobian_percentile_99
        ):
            raise ValueError("Relative Jacobian percentile bounds are invalid")
        deformation_limits = (
            self.maximum_sd_log_jacobian,
            self.minimum_inverse_consistency_p95_mm,
            self.inverse_consistency_native_sampling_factor,
        )
        if any(
            not math.isfinite(value) or value <= 0.0
            for value in deformation_limits
        ):
            raise ValueError(
                "Deformation plausibility and inverse-consistency limits must be positive"
            )


@dataclass(frozen=True)
class MaskOverlapMetrics:
    intersection_voxels: int
    subject_voxels: int
    atlas_voxels: int
    dice: float
    jaccard: float
    precision: float
    recall: float
    atlas_to_subject_volume_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AffineGeometryMetrics:
    determinant: float
    singular_values: tuple[float, float, float]
    condition_number: float
    contains_reflection: bool

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["singular_values"] = list(self.singular_values)
        return result


@dataclass(frozen=True)
class AffineCandidateAssessment:
    name: str
    accepted: bool
    score: float
    overlap: MaskOverlapMetrics
    geometry: AffineGeometryMetrics
    rejection_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "accepted": self.accepted,
            "score": self.score,
            "overlap": self.overlap.to_dict(),
            "geometry": self.geometry.to_dict(),
            "rejection_reasons": list(self.rejection_reasons),
        }


@dataclass(frozen=True)
class AffineSelectionDecision:
    accepted: bool
    selected_candidate_name: str | None
    candidates: tuple[AffineCandidateAssessment, ...]
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "selected_candidate_name": self.selected_candidate_name,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class DeformationPlausibilityAssessment:
    accepted: bool
    evaluated_voxels: int
    nonpositive_jacobian_fraction: float
    nonfinite_deformation_fraction: float
    jacobian_percentile_01: float
    jacobian_median: float
    jacobian_percentile_99: float
    affine_determinant: float
    relative_jacobian_percentile_01: float
    relative_jacobian_percentile_99: float
    sd_log_jacobian: float
    residual_displacement_p95_mm: float
    residual_displacement_max_mm: float
    brain_diagonal_mm: float
    residual_displacement_p95_fraction: float
    residual_displacement_max_fraction: float
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["reasons"] = list(self.reasons)
        result["displacement_definition"] = (
            "nonlinear residual from the accepted affine transform"
        )
        return result


@dataclass(frozen=True)
class InverseConsistencyAssessment:
    accepted: bool
    evaluated_voxels: int
    nonfinite_fraction: float
    mean_error_mm: float
    median_error_mm: float
    percentile_95_error_mm: float
    percentile_99_error_mm: float
    maximum_error_mm: float
    allowed_percentile_95_error_mm: float
    native_sampling_mm: tuple[float, float, float]
    brain_diagonal_mm: float
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["native_sampling_mm"] = list(self.native_sampling_mm)
        result["reasons"] = list(self.reasons)
        result["method"] = (
            "independent reverse registration composed with the forward field"
        )
        return result


@dataclass(frozen=True)
class CandidatePairAgreement:
    first_candidate: str
    second_candidate: str
    voxel_agreement_fraction: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RegionConsensusAssessment:
    region_id: int
    raw_consensus_voxels: int
    released_voxels: int
    candidate_presence_count: int
    mean_vote_fraction: float
    strict_majority_coverage_fraction: float
    median_candidate_dice_to_consensus: float
    minimum_candidate_dice_to_consensus: float
    confidence: str
    released: bool
    region_confidence_qualified: bool
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["reasons"] = list(self.reasons)
        return result


@dataclass(frozen=True)
class RegistrationUncertaintyAssessment:
    accepted: bool
    candidate_names: tuple[str, ...]
    selected_candidate_name: str
    ensemble_size: int
    required_votes: int
    required_vote_fraction: float
    evaluated_voxels: int
    unanimous_voxel_fraction: float
    strict_majority_voxel_fraction: float
    raw_consensus_foreground_voxels: int
    released_foreground_voxels: int
    released_foreground_fraction: float
    suppressed_foreground_voxels: int
    pairwise_agreement: tuple[CandidatePairAgreement, ...]
    regions: tuple[RegionConsensusAssessment, ...]
    reasons: tuple[str, ...]
    consensus_labels: np.ndarray
    voxel_agreement: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "candidate_names": list(self.candidate_names),
            "selected_candidate_name": self.selected_candidate_name,
            "ensemble_size": self.ensemble_size,
            "required_votes": self.required_votes,
            "required_vote_fraction": self.required_vote_fraction,
            "evaluated_voxels": self.evaluated_voxels,
            "unanimous_voxel_fraction": self.unanimous_voxel_fraction,
            "strict_majority_voxel_fraction": self.strict_majority_voxel_fraction,
            "raw_consensus_foreground_voxels": (
                self.raw_consensus_foreground_voxels
            ),
            "released_foreground_voxels": self.released_foreground_voxels,
            "released_foreground_fraction": self.released_foreground_fraction,
            "suppressed_foreground_voxels": self.suppressed_foreground_voxels,
            "pairwise_agreement": [
                item.to_dict() for item in self.pairwise_agreement
            ],
            "regions": [region.to_dict() for region in self.regions],
            "reasons": list(self.reasons),
            "method": (
                "strict-majority fusion of separately optimized, fully QC-approved "
                "registrations; the selected candidate resolves ties only"
            ),
            "interpretation": (
                "Agreement measures stability among correlated registration candidates; "
                "it is not a calibrated probability of anatomical correctness"
            ),
            "confidence_map_definition": (
                "fraction of approved candidates supporting the selected registration's "
                "label at each voxel"
            ),
            "consensus_label_definition": (
                "strict-majority label where available; background where candidates "
                "do not reach a strict majority"
            ),
        }


@dataclass(frozen=True)
class FinalRegistrationAssessment:
    labels_released: bool
    overlap: MaskOverlapMetrics
    gradient_magnitude_correlation: float | None
    nonpositive_jacobian_fraction: float
    deformation_plausibility: DeformationPlausibilityAssessment | None
    inverse_consistency: InverseConsistencyAssessment | None
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "labels_released": self.labels_released,
            "overlap": self.overlap.to_dict(),
            "gradient_magnitude_correlation": self.gradient_magnitude_correlation,
            "nonpositive_jacobian_fraction": self.nonpositive_jacobian_fraction,
            "deformation_plausibility": (
                self.deformation_plausibility.to_dict()
                if self.deformation_plausibility is not None
                else None
            ),
            "inverse_consistency": (
                self.inverse_consistency.to_dict()
                if self.inverse_consistency is not None
                else None
            ),
            "reasons": list(self.reasons),
        }


class RegistrationHarmonizationEngine:
    """
    Automates registration choices that are normally made by an expert user.

    The caller must provide the subject MRI and its matching brain mask. This
    engine never estimates, repairs, or substitutes a missing subject mask.
    """

    def __init__(
        self,
        *,
        policy: RegistrationHarmonizationPolicy | None = None,
    ) -> None:
        self.policy = policy or RegistrationHarmonizationPolicy()

    def validate_user_mask(self, mask: np.ndarray) -> np.ndarray:
        values = np.asarray(mask)
        if values.ndim != 3:
            raise RegistrationHarmonizationError("The user-provided brain mask must be 3D")
        if not np.isfinite(values).all():
            raise RegistrationHarmonizationError(
                "The user-provided brain mask contains non-finite values"
            )
        binary = values != 0
        voxel_count = int(np.count_nonzero(binary))
        if voxel_count < self.policy.minimum_mask_voxels:
            raise RegistrationHarmonizationError(
                "The user-provided brain mask contains too few brain voxels"
            )
        coordinates = np.argwhere(binary)
        extents = coordinates.max(axis=0) - coordinates.min(axis=0) + 1
        if np.any(extents < self.policy.minimum_mask_axis_extent_voxels):
            raise RegistrationHarmonizationError(
                "The user-provided brain mask is too thin along at least one axis"
            )
        return binary

    def normalize_mri(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Robustly scales an MRI inside its supplied mask without plane-wise filtering."""

        values = np.asarray(image, dtype=np.float32)
        binary_mask = self.validate_user_mask(mask)
        if values.shape != binary_mask.shape:
            raise RegistrationHarmonizationError("MRI and user-provided mask shapes do not match")
        if not np.isfinite(values).all():
            raise RegistrationHarmonizationError("MRI contains non-finite values")

        brain_values = values[binary_mask]
        lower, upper = np.percentile(brain_values, (0.5, 99.5))
        if not np.isfinite(lower) or not np.isfinite(upper) or upper <= lower:
            raise RegistrationHarmonizationError(
                "MRI intensity range inside the user-provided mask is degenerate"
            )
        normalized = np.zeros(values.shape, dtype=np.float32)
        clipped = np.clip(values[binary_mask], lower, upper)
        normalized[binary_mask] = (clipped - lower) / (upper - lower)
        return normalized

    def verify_orientation(
        self,
        *,
        subject_mri: np.ndarray,
        subject_mask: np.ndarray,
        declared_orientation: str,
        atlas_mri: np.ndarray,
        atlas_mask: np.ndarray,
        atlas_orientation: str,
    ) -> OrientationVerificationDecision:
        """Compares the declared orientation with anatomy-supported proper rotations."""

        declared = self._validated_orientation(declared_orientation)
        atlas_space = self._validated_orientation(atlas_orientation)
        subject_binary = self.validate_user_mask(subject_mask)
        atlas_binary = self.validate_user_mask(atlas_mask)
        subject_values = self.normalize_mri(subject_mri, subject_binary)
        atlas_values = self.normalize_mri(atlas_mri, atlas_binary)
        subject_gradient = self._gradient_magnitude(subject_values)
        atlas_gradient = self._gradient_magnitude(atlas_values)

        proper_hypotheses = self.proper_orientation_hypotheses(declared)
        all_hypotheses = self._all_orientations()
        assessments: list[OrientationCandidateAssessment] = []
        for hypothesis in proper_hypotheses:
            mapped_mask = self.map_orientation(
                subject_binary,
                source_orientation=hypothesis,
                target_orientation=atlas_space,
            )
            mapped_gradient = self.map_orientation(
                subject_gradient,
                source_orientation=hypothesis,
                target_orientation=atlas_space,
            )
            assessments.append(
                self._assess_orientation_candidate(
                    orientation=hypothesis,
                    declared_orientation=declared,
                    subject_mask=mapped_mask,
                    subject_gradient=mapped_gradient,
                    atlas_mask=atlas_binary,
                    atlas_gradient=atlas_gradient,
                )
            )

        ranked = sorted(
            assessments,
            key=lambda candidate: (
                candidate.score,
                candidate.aspect_ratio_similarity,
                candidate.mask_profile_similarity,
            ),
            reverse=True,
        )
        declared_assessment = next(
            candidate for candidate in assessments if candidate.orientation == declared
        )
        best = ranked[0]
        score_gain = best.score - declared_assessment.score
        aspect_gain = (
            best.aspect_ratio_similarity - declared_assessment.aspect_ratio_similarity
        )
        suspicious = (
            best.orientation != declared
            and score_gain >= self.policy.minimum_orientation_score_gain
            and aspect_gain >= self.policy.minimum_orientation_aspect_ratio_gain
        )

        reasons: list[str] = []
        if suspicious:
            reasons.append(
                f"Anatomy supports {best.orientation} over declared {declared}: "
                f"score gain {score_gain:.3f}, aspect-ratio gain {aspect_gain:.3f}"
            )
            alternatives = [
                candidate.orientation
                for candidate in ranked
                if candidate.orientation != declared
            ][: self.policy.maximum_orientation_hypotheses_for_affine - 1]
            shortlist = tuple(
                sorted(
                    (*alternatives, declared),
                    key=lambda orientation: next(
                        candidate.score
                        for candidate in assessments
                        if candidate.orientation == orientation
                    ),
                    reverse=True,
                )
            )
        else:
            reasons.append(
                "Declared orientation retained because no proper rotation exceeded both "
                "anatomical suspicion thresholds"
            )
            shortlist = (declared,)

        return OrientationVerificationDecision(
            declared_orientation=declared,
            atlas_orientation=atlas_space,
            metadata_suspicious=suspicious,
            best_hypothesis=best.orientation,
            shortlisted_orientations=shortlist,
            score_gain_over_declared=float(score_gain),
            aspect_ratio_gain_over_declared=float(aspect_gain),
            proper_rotation_count=len(proper_hypotheses),
            excluded_reflection_count=len(all_hypotheses) - len(proper_hypotheses),
            candidates=tuple(ranked),
            reasons=tuple(reasons),
        )

    def proper_orientation_hypotheses(self, declared_orientation: str) -> tuple[str, ...]:
        """Returns every orientation reachable without a reflection."""

        declared = self._validated_orientation(declared_orientation)
        proper = tuple(
            orientation
            for orientation in self._all_orientations()
            if self.orientation_transform_determinant(declared, orientation) > 0
        )
        if len(proper) != 24:
            raise RegistrationHarmonizationError(
                "Expected exactly 24 proper three-dimensional orientation rotations"
            )
        return proper

    def select_orientation_after_affine(
        self,
        *,
        preflight: OrientationVerificationDecision,
        affine_decisions: dict[str, AffineSelectionDecision],
    ) -> OrientationAffineSelection:
        """Requires material affine evidence before overriding a declared orientation."""

        evidence: dict[str, AffineCandidateAssessment] = {}
        for orientation in preflight.shortlisted_orientations:
            decision = affine_decisions.get(orientation)
            if decision is None or not decision.accepted:
                continue
            accepted = [candidate for candidate in decision.candidates if candidate.accepted]
            if not accepted:
                continue
            evidence[orientation] = max(
                accepted,
                key=lambda candidate: (candidate.score, candidate.overlap.dice),
            )

        declared = preflight.declared_orientation
        declared_evidence = evidence.get(declared)
        alternatives = sorted(
            (
                (orientation, candidate)
                for orientation, candidate in evidence.items()
                if orientation != declared
            ),
            key=lambda item: (item[1].score, item[1].overlap.dice),
            reverse=True,
        )
        if declared_evidence is None:
            if not alternatives:
                return OrientationAffineSelection(
                    selected_orientation=None,
                    declared_orientation=declared,
                    selected_affine_score=None,
                    declared_affine_score=None,
                    selected_affine_dice=None,
                    declared_affine_dice=None,
                    orientation_changed=False,
                    reasons=("No orientation hypothesis passed masked affine QC",),
                )
            selected_orientation, selected_evidence = alternatives[0]
            return OrientationAffineSelection(
                selected_orientation=selected_orientation,
                declared_orientation=declared,
                selected_affine_score=selected_evidence.score,
                declared_affine_score=None,
                selected_affine_dice=selected_evidence.overlap.dice,
                declared_affine_dice=None,
                orientation_changed=True,
                reasons=(
                    "Declared orientation failed affine QC; selected the strongest "
                    "proper-rotation alternative that passed",
                ),
            )

        if not preflight.metadata_suspicious or not alternatives:
            return OrientationAffineSelection(
                selected_orientation=declared,
                declared_orientation=declared,
                selected_affine_score=declared_evidence.score,
                declared_affine_score=declared_evidence.score,
                selected_affine_dice=declared_evidence.overlap.dice,
                declared_affine_dice=declared_evidence.overlap.dice,
                orientation_changed=False,
                reasons=("Declared orientation passed masked affine QC and was retained",),
            )

        alternative_orientation, alternative_evidence = alternatives[0]
        score_gain = alternative_evidence.score - declared_evidence.score
        dice_gain = alternative_evidence.overlap.dice - declared_evidence.overlap.dice
        if (
            score_gain >= self.policy.minimum_orientation_affine_score_gain
            and dice_gain >= self.policy.minimum_orientation_affine_dice_gain
        ):
            return OrientationAffineSelection(
                selected_orientation=alternative_orientation,
                declared_orientation=declared,
                selected_affine_score=alternative_evidence.score,
                declared_affine_score=declared_evidence.score,
                selected_affine_dice=alternative_evidence.overlap.dice,
                declared_affine_dice=declared_evidence.overlap.dice,
                orientation_changed=True,
                reasons=(
                    f"Proper rotation {alternative_orientation} exceeded declared {declared} "
                    f"by affine score {score_gain:.3f} and Dice {dice_gain:.3f}",
                ),
            )
        return OrientationAffineSelection(
            selected_orientation=declared,
            declared_orientation=declared,
            selected_affine_score=declared_evidence.score,
            declared_affine_score=declared_evidence.score,
            selected_affine_dice=declared_evidence.overlap.dice,
            declared_affine_dice=declared_evidence.overlap.dice,
            orientation_changed=False,
            reasons=(
                "Anatomical preflight was suspicious, but no proper rotation materially "
                "outperformed the declared orientation during masked affine registration",
            ),
        )

    def orientation_transform_determinant(
        self,
        source_orientation: str,
        target_orientation: str,
    ) -> int:
        """Returns +1 for a rotation and -1 for a reflected reorientation."""

        source = self._validated_orientation(source_orientation)
        target = self._validated_orientation(target_orientation)
        source_families = tuple(_ORIENTATION_AXIS[value] for value in source)
        target_families = tuple(_ORIENTATION_AXIS[value] for value in target)
        order = tuple(source_families.index(family) for family in target_families)
        inversions = sum(
            order[left] > order[right]
            for left in range(3)
            for right in range(left + 1, 3)
        )
        flips = sum(
            source[source_axis] != target[target_axis]
            for target_axis, source_axis in enumerate(order)
        )
        return -1 if (inversions + flips) % 2 else 1

    def map_orientation(
        self,
        values: np.ndarray,
        *,
        source_orientation: str,
        target_orientation: str,
    ) -> np.ndarray:
        """Reindexes a 3D array between BrainGlobe anatomical-origin conventions."""

        array = np.asarray(values)
        if array.ndim != 3:
            raise RegistrationHarmonizationError("Orientation mapping requires a 3D array")
        source = self._validated_orientation(source_orientation)
        target = self._validated_orientation(target_orientation)
        source_families = tuple(_ORIENTATION_AXIS[value] for value in source)
        target_families = tuple(_ORIENTATION_AXIS[value] for value in target)
        order = tuple(source_families.index(family) for family in target_families)
        mapped = np.transpose(array, order)
        flip_axes = tuple(
            target_axis
            for target_axis, source_axis in enumerate(order)
            if source[source_axis] != target[target_axis]
        )
        if flip_axes:
            mapped = np.flip(mapped, axis=flip_axes)
        return mapped

    def map_axis_values(
        self,
        values: Sequence[float],
        *,
        source_orientation: str,
        target_orientation: str,
    ) -> tuple[float, float, float]:
        """Reorders axis-specific physical values without changing their signs."""

        axis_values = tuple(float(value) for value in values)
        if len(axis_values) != 3 or any(
            not math.isfinite(value) or value <= 0.0 for value in axis_values
        ):
            raise RegistrationHarmonizationError(
                "Axis-specific physical values must contain three positive numbers"
            )
        source = self._validated_orientation(source_orientation)
        target = self._validated_orientation(target_orientation)
        source_families = tuple(_ORIENTATION_AXIS[value] for value in source)
        target_families = tuple(_ORIENTATION_AXIS[value] for value in target)
        order = tuple(source_families.index(family) for family in target_families)
        return tuple(axis_values[index] for index in order)  # type: ignore[return-value]

    def plan_resolution_aware_deformation(
        self,
        *,
        native_sampling_mm: Sequence[float],
        working_spacing_mm: Sequence[float],
        base_grid_spacing: float,
    ) -> ResolutionAwareDeformationSpec:
        """Builds anisotropic smoothing and B-spline limits from native sampling."""

        native = self._validated_physical_vector(
            native_sampling_mm,
            "Native acquisition sampling",
        )
        working = self._validated_physical_vector(
            working_spacing_mm,
            "Registration working spacing",
        )
        grid_spacing = float(base_grid_spacing)
        if not math.isfinite(grid_spacing) or math.isclose(grid_spacing, 0.0):
            raise RegistrationHarmonizationError(
                "NiftyReg base grid spacing must be finite and non-zero"
            )

        sampling_ratio = tuple(
            native_value / working_value
            for native_value, working_value in zip(native, working)
        )
        anisotropy_ratio = max(native) / min(native)
        thick_axis_index = int(np.argmax(np.asarray(native)))
        adaptation_enabled = (
            max(sampling_ratio) >= self.policy.resolution_adaptation_ratio
            or anisotropy_ratio >= self.policy.resolution_adaptation_ratio
        )

        if grid_spacing < 0.0:
            base_control_spacing = tuple(
                abs(grid_spacing) * value for value in working
            )
        else:
            base_control_spacing = (grid_spacing,) * 3

        if adaptation_enabled:
            control_spacing = tuple(
                max(
                    base_value,
                    min(
                        base_value
                        * self.policy.maximum_control_point_spacing_factor,
                        native_value
                        * self.policy.minimum_native_samples_per_control_point,
                    ),
                )
                for base_value, native_value in zip(
                    base_control_spacing,
                    native,
                )
            )
            # A voxel is treated as a box aperture. Its equivalent Gaussian
            # variance is width squared divided by 12, so this only matches the
            # atlas intensity to information genuinely present in the subject.
            sigma_mm = tuple(
                min(
                    self.policy.maximum_atlas_prefilter_sigma_mm,
                    math.sqrt(max(native_value**2 - working_value**2, 0.0))
                    / math.sqrt(12.0),
                )
                for native_value, working_value in zip(native, working)
            )
            reasons = (
                "Native sampling is materially coarser or more anisotropic than the working grid",
                "Atlas intensity is resolution-matched per axis before deformable optimization",
                "Control points are kept at least four native samples apart, subject to the safety cap",
                "Masks and labels remain discrete and are never smoothed",
            )
        else:
            control_spacing = base_control_spacing
            sigma_mm = (0.0, 0.0, 0.0)
            reasons = (
                "Native sampling is sufficiently close to the working grid; validated deformation settings are retained",
            )
        sigma_voxels = tuple(
            sigma / spacing for sigma, spacing in zip(sigma_mm, working)
        )

        return ResolutionAwareDeformationSpec(
            native_sampling_mm=native,
            working_spacing_mm=working,
            sampling_ratio_to_working=sampling_ratio,
            anisotropy_ratio=float(anisotropy_ratio),
            thick_axis_index=thick_axis_index,
            adaptation_enabled=adaptation_enabled,
            atlas_prefilter_sigma_mm=sigma_mm,
            atlas_prefilter_sigma_voxels=sigma_voxels,
            control_point_spacing_mm=control_spacing,
            minimum_native_samples_per_control_point=(
                self.policy.minimum_native_samples_per_control_point
            ),
            reasons=reasons,
        )

    def resolution_match_atlas_intensity(
        self,
        atlas_mri: np.ndarray,
        atlas_mask: np.ndarray,
        *,
        specification: ResolutionAwareDeformationSpec,
    ) -> np.ndarray:
        """Matches atlas intensity bandwidth to native subject sampling per axis."""

        values = np.asarray(atlas_mri, dtype=np.float32)
        binary_mask = self.validate_user_mask(atlas_mask)
        if values.ndim != 3 or values.shape != binary_mask.shape:
            raise RegistrationHarmonizationError(
                "Atlas MRI and mask must share one three-dimensional grid"
            )
        if not np.isfinite(values).all():
            raise RegistrationHarmonizationError("Atlas MRI contains non-finite values")
        if not specification.adaptation_enabled or not any(
            value > 0.0 for value in specification.atlas_prefilter_sigma_voxels
        ):
            return values.copy()

        filtered = gaussian_filter(
            values,
            sigma=specification.atlas_prefilter_sigma_voxels,
            mode="nearest",
        ).astype(np.float32, copy=False)
        filtered[~binary_mask] = 0.0
        return self.normalize_mri(filtered, binary_mask)

    def gradient_magnitude_representation(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        *,
        spacing_mm: Sequence[float],
    ) -> np.ndarray:
        """Builds a bounded physical-gradient image for a structural NMI retry."""

        binary_mask = self.validate_user_mask(mask)
        normalized = self.normalize_mri(image, binary_mask)
        spacing = self._validated_physical_vector(
            spacing_mm,
            "Gradient representation spacing",
        )
        # Half-voxel denoising suppresses isolated MRI noise without changing
        # the physical bandwidth selected by the resolution-aware stage.
        smoothed = gaussian_filter(normalized, sigma=(0.5, 0.5, 0.5), mode="nearest")
        magnitude_squared = np.zeros(normalized.shape, dtype=np.float32)
        for component in np.gradient(smoothed, *spacing):
            magnitude_squared += np.asarray(component, dtype=np.float32) ** 2
        magnitude = np.sqrt(magnitude_squared, out=magnitude_squared)
        finite_values = magnitude[binary_mask & np.isfinite(magnitude)]
        if finite_values.size < 2:
            raise RegistrationHarmonizationError(
                "Gradient representation contains too little finite brain data"
            )
        upper = float(np.percentile(finite_values, 99.5))
        if not math.isfinite(upper) or upper <= 0.0:
            raise RegistrationHarmonizationError(
                "Gradient representation has no measurable structural variation"
            )
        result = np.zeros(normalized.shape, dtype=np.float32)
        result[binary_mask] = np.clip(magnitude[binary_mask] / upper, 0.0, 1.0)
        return result

    def plan_adaptive_similarity(
        self,
        *,
        subject_mri: np.ndarray,
        affine_registered_atlas: np.ndarray,
        comparison_mask: np.ndarray,
        spacing_mm: Sequence[float],
        resolution_spec: ResolutionAwareDeformationSpec,
    ) -> AdaptiveSimilarityDecision:
        """Selects bounded metric retries from affine-stage contrast evidence."""

        subject = np.asarray(subject_mri, dtype=np.float32)
        atlas = np.asarray(affine_registered_atlas, dtype=np.float32)
        binary_mask = self.validate_user_mask(comparison_mask)
        if subject.ndim != 3 or atlas.shape != subject.shape or binary_mask.shape != subject.shape:
            raise RegistrationHarmonizationError(
                "Adaptive similarity volumes must share one three-dimensional grid"
            )
        subject_normalized = self.normalize_mri(subject, binary_mask)
        atlas_normalized = self.normalize_mri(atlas, binary_mask)
        intensity_correlation = self._masked_pearson_correlation(
            subject_normalized,
            atlas_normalized,
            binary_mask,
        )
        subject_gradient = self.gradient_magnitude_representation(
            subject,
            binary_mask,
            spacing_mm=spacing_mm,
        )
        atlas_gradient = self.gradient_magnitude_representation(
            atlas,
            binary_mask,
            spacing_mm=spacing_mm,
        )
        internal_mask = binary_erosion(binary_mask, iterations=1)
        if np.count_nonzero(internal_mask) < self.policy.minimum_mask_voxels:
            internal_mask = binary_mask
        gradient_correlation = self._masked_pearson_correlation(
            subject_gradient,
            atlas_gradient,
            internal_mask,
        )

        candidates: list[NiftyRegSimilaritySpec] = []
        reasons: list[str] = [
            "The original intensity NMI routes remain mandatory safety baselines."
        ]
        minimum_gradient = (
            self.policy.minimum_gradient_correlation_for_adaptive_metric
        )
        if gradient_correlation is None or gradient_correlation < minimum_gradient:
            classification = "insufficient_affine_structural_evidence"
            reasons.append(
                "Affine-stage internal-edge agreement is too weak for an additional metric retry."
            )
        else:
            gradient_reason = (
                "Affine-stage internal edges agree, so NMI may also compare a bounded "
                "gradient-magnitude representation."
            )
            gradient_candidate = NiftyRegSimilaritySpec(
                name="adaptive_gradient_nmi",
                metric="nmi",
                representation="gradient_magnitude",
                reason=gradient_reason,
            )
            if (
                intensity_correlation is not None
                and intensity_correlation
                >= self.policy.minimum_intensity_correlation_for_lncc
            ):
                classification = "similar_positive_t2_contrast"
                lncc_sigma = float(
                    np.clip(
                        max(resolution_spec.native_sampling_mm)
                        * self.policy.lncc_native_sampling_factor,
                        self.policy.minimum_lncc_sigma_mm,
                        self.policy.maximum_lncc_sigma_mm,
                    )
                )
                candidates.extend(
                    (
                        NiftyRegSimilaritySpec(
                            name="adaptive_lncc",
                            metric="lncc",
                            representation="intensity",
                            lncc_sigma_mm=lncc_sigma,
                            reason=(
                                "Positive affine-stage intensity and edge agreement support "
                                "a local same-contrast metric."
                            ),
                        ),
                        gradient_candidate,
                    )
                )
                reasons.append(
                    "Positive linear intensity agreement supports LNCC at a kernel scale "
                    "derived from native sampling."
                )
            else:
                classification = "different_or_nonlinear_contrast"
                candidates.extend(
                    (
                        NiftyRegSimilaritySpec(
                            name="adaptive_mind_ssc",
                            metric="mind_ssc",
                            representation="intensity",
                            mind_offset_voxels=self.policy.mind_ssc_offset_voxels,
                            reason=(
                                "Edges agree after affine alignment but direct intensity "
                                "agreement is weak or reversed."
                            ),
                        ),
                        gradient_candidate,
                    )
                )
                reasons.append(
                    "Weak or reversed intensity agreement selects MIND-SSC instead of LNCC."
                )

        selected = tuple(
            candidates[: self.policy.maximum_adaptive_similarity_variants]
        )
        reasons.append(
            "Adaptive candidates are limited to the strongest accepted affine initialization."
        )
        return AdaptiveSimilarityDecision(
            intensity_correlation=intensity_correlation,
            gradient_correlation=gradient_correlation,
            contrast_classification=classification,
            selected_candidates=selected,
            reasons=tuple(reasons),
        )

    def _masked_pearson_correlation(
        self,
        first: np.ndarray,
        second: np.ndarray,
        mask: np.ndarray,
    ) -> float | None:
        selected = (
            np.asarray(mask, dtype=bool)
            & np.isfinite(first)
            & np.isfinite(second)
        )
        first_values = np.asarray(first, dtype=np.float64)[selected]
        second_values = np.asarray(second, dtype=np.float64)[selected]
        if (
            first_values.size < 2
            or float(np.std(first_values)) <= 1e-8
            or float(np.std(second_values)) <= 1e-8
        ):
            return None
        correlation = float(np.corrcoef(first_values, second_values)[0, 1])
        if not math.isfinite(correlation):
            return None
        return float(np.clip(correlation, -1.0, 1.0))

    def _validated_physical_vector(
        self,
        values: Sequence[float],
        label: str,
    ) -> tuple[float, float, float]:
        vector = tuple(float(value) for value in values)
        if len(vector) != 3 or any(
            not math.isfinite(value) or value <= 0.0 for value in vector
        ):
            raise RegistrationHarmonizationError(
                f"{label} must contain three positive finite values"
            )
        return vector  # type: ignore[return-value]

    def _assess_orientation_candidate(
        self,
        *,
        orientation: str,
        declared_orientation: str,
        subject_mask: np.ndarray,
        subject_gradient: np.ndarray,
        atlas_mask: np.ndarray,
        atlas_gradient: np.ndarray,
    ) -> OrientationCandidateAssessment:
        subject_profiles, subject_extent = self._axis_profiles(subject_mask)
        atlas_profiles, atlas_extent = self._axis_profiles(atlas_mask)
        mask_profile_similarity = float(
            np.mean(
                [
                    1.0 - np.mean(np.abs(subject_profile - atlas_profile))
                    for subject_profile, atlas_profile in zip(
                        subject_profiles,
                        atlas_profiles,
                    )
                ]
            )
        )

        subject_ratio = subject_extent / np.cbrt(np.prod(subject_extent))
        atlas_ratio = atlas_extent / np.cbrt(np.prod(atlas_extent))
        aspect_ratio_similarity = float(
            np.exp(-np.mean(np.abs(np.log(subject_ratio / atlas_ratio))))
        )

        subject_gradient_profiles, _ = self._axis_profiles(
            subject_mask,
            values=subject_gradient,
        )
        atlas_gradient_profiles, _ = self._axis_profiles(
            atlas_mask,
            values=atlas_gradient,
        )
        gradient_correlations: list[float] = []
        for subject_profile, atlas_profile in zip(
            subject_gradient_profiles,
            atlas_gradient_profiles,
        ):
            if np.std(subject_profile) <= 1e-8 or np.std(atlas_profile) <= 1e-8:
                gradient_correlations.append(0.0)
                continue
            correlation = float(np.corrcoef(subject_profile, atlas_profile)[0, 1])
            gradient_correlations.append(float(np.clip(correlation, 0.0, 1.0)))
        gradient_profile_similarity = float(np.mean(gradient_correlations))

        score = (
            self.policy.orientation_mask_profile_weight * mask_profile_similarity
            + self.policy.orientation_aspect_ratio_weight * aspect_ratio_similarity
            + self.policy.orientation_gradient_profile_weight
            * gradient_profile_similarity
        )
        relative_determinant = self.orientation_transform_determinant(
            declared_orientation,
            orientation,
        )
        if relative_determinant < 0:
            raise RegistrationHarmonizationError(
                "Reflected orientation hypotheses must not be assessed"
            )
        return OrientationCandidateAssessment(
            orientation=orientation,
            declared=orientation == declared_orientation,
            relative_determinant=relative_determinant,
            score=float(np.clip(score, 0.0, 1.0)),
            mask_profile_similarity=float(np.clip(mask_profile_similarity, 0.0, 1.0)),
            aspect_ratio_similarity=float(np.clip(aspect_ratio_similarity, 0.0, 1.0)),
            gradient_profile_similarity=float(
                np.clip(gradient_profile_similarity, 0.0, 1.0)
            ),
            mapped_shape=tuple(int(value) for value in subject_mask.shape),
            mask_extent_voxels=tuple(int(value) for value in subject_extent),
        )

    def _axis_profiles(
        self,
        mask: np.ndarray,
        *,
        values: np.ndarray | None = None,
    ) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
        binary = self.validate_user_mask(mask)
        coordinates = np.argwhere(binary)
        lower = coordinates.min(axis=0)
        upper = coordinates.max(axis=0) + 1
        slices = tuple(slice(int(start), int(stop)) for start, stop in zip(lower, upper))
        cropped_mask = binary[slices]
        cropped_values = None
        if values is not None:
            value_array = np.asarray(values, dtype=np.float32)
            if value_array.shape != binary.shape or not np.isfinite(value_array).all():
                raise RegistrationHarmonizationError(
                    "Orientation profile values must be finite and match the mask grid"
                )
            cropped_values = value_array[slices]

        profiles: list[np.ndarray] = []
        for axis in range(3):
            reduction_axes = tuple(index for index in range(3) if index != axis)
            if cropped_values is None:
                profile = cropped_mask.sum(axis=reduction_axes, dtype=np.float64)
                maximum = float(np.max(profile))
                if maximum > 0.0:
                    profile /= maximum
            else:
                numerator = (cropped_values * cropped_mask).sum(
                    axis=reduction_axes,
                    dtype=np.float64,
                )
                denominator = cropped_mask.sum(axis=reduction_axes, dtype=np.float64)
                profile = np.divide(
                    numerator,
                    denominator,
                    out=np.zeros_like(numerator),
                    where=denominator > 0,
                )
                positive = profile[profile > 0.0]
                if positive.size:
                    lower_value, upper_value = np.percentile(positive, (5.0, 95.0))
                    if upper_value > lower_value:
                        profile = np.clip(
                            (profile - lower_value) / (upper_value - lower_value),
                            0.0,
                            1.0,
                        )
                    else:
                        profile = np.zeros_like(profile)
            source_positions = np.linspace(0.0, 1.0, profile.size)
            target_positions = np.linspace(
                0.0,
                1.0,
                self.policy.orientation_profile_samples,
            )
            profiles.append(np.interp(target_positions, source_positions, profile))

        return (
            (profiles[0], profiles[1], profiles[2]),
            np.asarray(cropped_mask.shape, dtype=np.float64),
        )

    def _gradient_magnitude(self, values: np.ndarray) -> np.ndarray:
        image = np.asarray(values, dtype=np.float32)
        if image.ndim != 3 or not np.isfinite(image).all():
            raise RegistrationHarmonizationError(
                "Orientation gradient calculation requires a finite 3D MRI"
            )
        magnitude_squared = np.zeros(image.shape, dtype=np.float32)
        for component in np.gradient(image):
            magnitude_squared += np.asarray(component, dtype=np.float32) ** 2
        return np.sqrt(magnitude_squared, out=magnitude_squared)

    def _validated_orientation(self, value: str) -> str:
        orientation = str(value).strip().casefold()
        if len(orientation) != 3:
            raise RegistrationHarmonizationError(
                "An anatomical orientation must contain exactly three axes"
            )
        try:
            families = tuple(_ORIENTATION_AXIS[item] for item in orientation)
        except KeyError as exc:
            raise RegistrationHarmonizationError(
                f"Unsupported anatomical orientation code: {exc.args[0]}"
            ) from exc
        if len(set(families)) != 3:
            raise RegistrationHarmonizationError(
                "An anatomical orientation must contain one axis from each family"
            )
        return orientation

    def _all_orientations(self) -> tuple[str, ...]:
        return tuple(
            "".join(family[sign] for family, sign in zip(family_order, signs))
            for family_order in itertools.permutations(_ORIENTATION_FAMILIES)
            for signs in itertools.product((0, 1), repeat=3)
        )

    def signed_mask_distance_channel(
        self,
        mask: np.ndarray,
        *,
        spacing_mm: Sequence[float],
        clip_distance_mm: float,
    ) -> np.ndarray:
        """Returns a clipped physical signed-distance channel in the range [-1, 1]."""

        binary_mask = self.validate_user_mask(mask)
        spacing = tuple(float(value) for value in spacing_mm)
        if len(spacing) != 3 or any(
            not math.isfinite(value) or value <= 0.0 for value in spacing
        ):
            raise RegistrationHarmonizationError(
                "Mask-distance calculation requires three positive spacing values"
            )
        if not math.isfinite(clip_distance_mm) or clip_distance_mm <= 0.0:
            raise RegistrationHarmonizationError(
                "Mask-distance clipping must be positive and finite"
            )

        inside_distance = distance_transform_edt(binary_mask, sampling=spacing)
        outside_distance = distance_transform_edt(~binary_mask, sampling=spacing)
        signed_distance = inside_distance - outside_distance
        normalized = np.clip(
            signed_distance,
            -clip_distance_mm,
            clip_distance_mm,
        ) / clip_distance_mm
        return normalized.astype(np.float32, copy=False)

    def registration_support_mask(
        self,
        mask: np.ndarray,
        *,
        spacing_mm: Sequence[float],
        margin_mm: float,
    ) -> np.ndarray:
        """Expands a supplied mask by a physical margin for stable metric sampling."""

        binary_mask = self.validate_user_mask(mask)
        spacing = tuple(float(value) for value in spacing_mm)
        if len(spacing) != 3 or any(
            not math.isfinite(value) or value <= 0.0 for value in spacing
        ):
            raise RegistrationHarmonizationError(
                "Registration support requires three positive spacing values"
            )
        if not math.isfinite(margin_mm) or margin_mm < 0.0:
            raise RegistrationHarmonizationError(
                "Registration support margin must be non-negative and finite"
            )
        if margin_mm == 0.0:
            return binary_mask.copy()

        distance_from_mask = distance_transform_edt(~binary_mask, sampling=spacing)
        return binary_mask | (distance_from_mask <= margin_mm)

    def mask_overlap(
        self,
        *,
        subject_mask: np.ndarray,
        transformed_atlas_mask: np.ndarray,
    ) -> MaskOverlapMetrics:
        subject = self.validate_user_mask(subject_mask)
        atlas = np.asarray(transformed_atlas_mask) != 0
        if atlas.ndim != 3 or atlas.shape != subject.shape:
            raise RegistrationHarmonizationError(
                "Transformed atlas mask must be 3D and share the subject-mask grid"
            )
        subject_voxels = int(np.count_nonzero(subject))
        atlas_voxels = int(np.count_nonzero(atlas))
        if atlas_voxels == 0:
            raise RegistrationHarmonizationError("Transformed atlas mask is empty")
        intersection = int(np.count_nonzero(subject & atlas))
        union = subject_voxels + atlas_voxels - intersection
        return MaskOverlapMetrics(
            intersection_voxels=intersection,
            subject_voxels=subject_voxels,
            atlas_voxels=atlas_voxels,
            dice=(2.0 * intersection) / (subject_voxels + atlas_voxels),
            jaccard=intersection / union,
            precision=intersection / atlas_voxels,
            recall=intersection / subject_voxels,
            atlas_to_subject_volume_ratio=atlas_voxels / subject_voxels,
        )

    def affine_geometry(self, affine_matrix: np.ndarray) -> AffineGeometryMetrics:
        matrix = np.asarray(affine_matrix, dtype=np.float64)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise RegistrationHarmonizationError("Affine matrix must be finite and 4x4")
        if not np.allclose(matrix[3], (0.0, 0.0, 0.0, 1.0), rtol=0.0, atol=1e-5):
            raise RegistrationHarmonizationError("Affine matrix has an invalid homogeneous row")
        linear = matrix[:3, :3]
        determinant = float(np.linalg.det(linear))
        singular_values = tuple(
            float(value) for value in sorted(np.linalg.svd(linear, compute_uv=False), reverse=True)
        )
        smallest = singular_values[-1]
        condition_number = math.inf if smallest <= 0.0 else singular_values[0] / smallest
        return AffineGeometryMetrics(
            determinant=determinant,
            singular_values=singular_values,  # type: ignore[arg-type]
            condition_number=condition_number,
            contains_reflection=determinant <= 0.0,
        )

    def assess_affine_candidate(
        self,
        *,
        name: str,
        affine_matrix: np.ndarray,
        subject_mask: np.ndarray,
        transformed_atlas_mask: np.ndarray,
    ) -> AffineCandidateAssessment:
        overlap = self.mask_overlap(
            subject_mask=subject_mask,
            transformed_atlas_mask=transformed_atlas_mask,
        )
        geometry = self.affine_geometry(affine_matrix)
        reasons: list[str] = []
        if overlap.dice < self.policy.minimum_affine_dice:
            reasons.append(
                f"Affine mask Dice {overlap.dice:.3f} is below "
                f"{self.policy.minimum_affine_dice:.3f}"
            )
        if overlap.precision < self.policy.minimum_affine_precision:
            reasons.append(
                f"Affine mask precision {overlap.precision:.3f} is below "
                f"{self.policy.minimum_affine_precision:.3f}"
            )
        if overlap.recall < self.policy.minimum_affine_recall:
            reasons.append(
                f"Affine mask recall {overlap.recall:.3f} is below "
                f"{self.policy.minimum_affine_recall:.3f}"
            )
        if geometry.contains_reflection:
            reasons.append("Affine transform contains a reflection; laterality would be unsafe")
        if geometry.determinant < self.policy.minimum_affine_determinant:
            reasons.append("Affine determinant is below the provisional biological limit")
        if geometry.determinant > self.policy.maximum_affine_determinant:
            reasons.append("Affine determinant is above the provisional biological limit")
        if geometry.singular_values[-1] < self.policy.minimum_affine_singular_value:
            reasons.append("Affine compression is beyond the provisional biological limit")
        if geometry.singular_values[0] > self.policy.maximum_affine_singular_value:
            reasons.append("Affine expansion is beyond the provisional biological limit")
        if geometry.condition_number > self.policy.maximum_affine_condition_number:
            reasons.append("Affine directional distortion is beyond the provisional biological limit")

        distortion_penalty = min(
            0.15,
            max(0.0, geometry.condition_number - 1.0) * 0.10,
        )
        score = (
            0.60 * overlap.dice
            + 0.20 * overlap.precision
            + 0.20 * overlap.recall
            - distortion_penalty
        )
        return AffineCandidateAssessment(
            name=str(name),
            accepted=not reasons,
            score=float(score),
            overlap=overlap,
            geometry=geometry,
            rejection_reasons=tuple(reasons),
        )

    def select_affine_candidate(
        self,
        candidates: Sequence[AffineCandidateAssessment],
    ) -> AffineSelectionDecision:
        evaluated = tuple(candidates)
        if not evaluated:
            raise RegistrationHarmonizationError("No affine candidates were evaluated")
        accepted = [candidate for candidate in evaluated if candidate.accepted]
        if not accepted:
            return AffineSelectionDecision(
                accepted=False,
                selected_candidate_name=None,
                candidates=evaluated,
                reasons=(
                    "Every automatic rigid/affine initialization failed overlap or deformation QC; "
                    "atlas labels must be withheld.",
                ),
            )
        selected = max(
            accepted,
            key=lambda candidate: (candidate.score, candidate.overlap.dice),
        )
        return AffineSelectionDecision(
            accepted=True,
            selected_candidate_name=selected.name,
            candidates=evaluated,
            reasons=(
                f"Selected {selected.name} from {len(evaluated)} mask-guided candidates.",
            ),
        )

    def deformation_residual_magnitude(
        self,
        *,
        deformation_field: np.ndarray,
        subject_mask: np.ndarray,
        grid_affine: np.ndarray,
        affine_matrix: np.ndarray,
    ) -> np.ndarray:
        """Returns nonlinear displacement remaining after the affine component."""

        binary_mask = self.validate_user_mask(subject_mask)
        field = np.squeeze(np.asarray(deformation_field, dtype=np.float64))
        if field.shape != binary_mask.shape + (3,):
            raise RegistrationHarmonizationError(
                "The deformation field must match the subject grid and contain three vectors"
            )
        grid = self._validated_spatial_matrix(grid_affine, "Deformation grid affine")
        affine = self._validated_spatial_matrix(
            affine_matrix,
            "Accepted affine transformation",
        )
        coordinates = np.argwhere(binary_mask)
        world = self._apply_spatial_matrix(grid, coordinates)
        affine_world = self._apply_spatial_matrix(affine, world)
        residual_values = np.linalg.norm(field[binary_mask] - affine_world, axis=1)
        result = np.zeros(binary_mask.shape, dtype=np.float32)
        result[binary_mask] = residual_values.astype(np.float32, copy=False)
        return result

    def assess_deformation_plausibility(
        self,
        *,
        jacobian_determinant: np.ndarray,
        deformation_field: np.ndarray,
        subject_mask: np.ndarray,
        grid_affine: np.ndarray,
        affine_matrix: np.ndarray,
    ) -> DeformationPlausibilityAssessment:
        """Checks topology, local volume change, and non-affine displacement."""

        binary_mask = self.validate_user_mask(subject_mask)
        jacobian = np.squeeze(np.asarray(jacobian_determinant, dtype=np.float64))
        if jacobian.shape != binary_mask.shape:
            raise RegistrationHarmonizationError(
                "The Jacobian determinant map must match the subject mask grid"
            )
        affine = self._validated_spatial_matrix(
            affine_matrix,
            "Accepted affine transformation",
        )
        affine_determinant = float(abs(np.linalg.det(affine[:3, :3])))
        if not math.isfinite(affine_determinant) or affine_determinant <= 0.0:
            raise RegistrationHarmonizationError(
                "The accepted affine determinant is invalid"
            )

        evaluated_voxels = int(np.count_nonzero(binary_mask))
        masked_jacobian = jacobian[binary_mask]
        invalid_jacobian = ~np.isfinite(masked_jacobian) | (masked_jacobian <= 0.0)
        nonpositive_fraction = float(
            np.count_nonzero(invalid_jacobian) / evaluated_voxels
        )
        positive_jacobian = masked_jacobian[~invalid_jacobian]
        if positive_jacobian.size < self.policy.minimum_mask_voxels:
            raise RegistrationHarmonizationError(
                "Too few positive finite Jacobian values remain inside the brain"
            )
        jacobian_percentiles = np.percentile(
            positive_jacobian,
            (1.0, 50.0, 99.0),
        )
        relative_jacobian = positive_jacobian / affine_determinant
        relative_percentiles = np.percentile(relative_jacobian, (1.0, 99.0))
        sd_log_jacobian = float(np.std(np.log(relative_jacobian)))

        residual_map = self.deformation_residual_magnitude(
            deformation_field=deformation_field,
            subject_mask=binary_mask,
            grid_affine=grid_affine,
            affine_matrix=affine,
        )
        residual_values = np.asarray(residual_map, dtype=np.float64)[binary_mask]
        finite_residual = residual_values[np.isfinite(residual_values)]
        nonfinite_fraction = float(
            1.0 - (finite_residual.size / evaluated_voxels)
        )
        if finite_residual.size < self.policy.minimum_mask_voxels:
            raise RegistrationHarmonizationError(
                "Too few finite displacement values remain inside the brain"
            )
        residual_p95 = float(np.percentile(finite_residual, 95.0))
        residual_max = float(np.max(finite_residual))
        brain_diagonal = self._brain_diagonal_mm(binary_mask, grid_affine)
        residual_p95_fraction = residual_p95 / brain_diagonal
        residual_max_fraction = residual_max / brain_diagonal

        reasons: list[str] = []
        if (
            nonpositive_fraction
            > self.policy.maximum_nonpositive_jacobian_fraction
        ):
            reasons.append(
                "The deformable field contains too many non-positive or invalid Jacobians"
            )
        if (
            nonfinite_fraction
            > self.policy.maximum_nonfinite_deformation_fraction
        ):
            reasons.append(
                "The deformable field contains non-finite vectors inside the brain"
            )
        if (
            float(relative_percentiles[0])
            < self.policy.minimum_relative_jacobian_percentile_01
        ):
            reasons.append(
                "The lower relative-Jacobian percentile indicates excessive local compression"
            )
        if (
            float(relative_percentiles[1])
            > self.policy.maximum_relative_jacobian_percentile_99
        ):
            reasons.append(
                "The upper relative-Jacobian percentile indicates excessive local expansion"
            )
        if sd_log_jacobian > self.policy.maximum_sd_log_jacobian:
            reasons.append(
                "The log-Jacobian variation indicates an insufficiently smooth deformation"
            )
        if (
            residual_p95_fraction
            > self.policy.maximum_residual_displacement_p95_fraction
        ):
            reasons.append(
                "The 95th-percentile nonlinear displacement is excessive for the brain size"
            )
        if (
            residual_max_fraction
            > self.policy.maximum_residual_displacement_max_fraction
        ):
            reasons.append(
                "The maximum nonlinear displacement is excessive for the brain size"
            )

        return DeformationPlausibilityAssessment(
            accepted=not reasons,
            evaluated_voxels=evaluated_voxels,
            nonpositive_jacobian_fraction=nonpositive_fraction,
            nonfinite_deformation_fraction=nonfinite_fraction,
            jacobian_percentile_01=float(jacobian_percentiles[0]),
            jacobian_median=float(jacobian_percentiles[1]),
            jacobian_percentile_99=float(jacobian_percentiles[2]),
            affine_determinant=affine_determinant,
            relative_jacobian_percentile_01=float(relative_percentiles[0]),
            relative_jacobian_percentile_99=float(relative_percentiles[1]),
            sd_log_jacobian=sd_log_jacobian,
            residual_displacement_p95_mm=residual_p95,
            residual_displacement_max_mm=residual_max,
            brain_diagonal_mm=brain_diagonal,
            residual_displacement_p95_fraction=float(residual_p95_fraction),
            residual_displacement_max_fraction=float(residual_max_fraction),
            reasons=tuple(reasons),
        )

    def inverse_consistency_error_map(
        self,
        *,
        roundtrip_deformation_field: np.ndarray,
        subject_mask: np.ndarray,
        grid_affine: np.ndarray,
    ) -> np.ndarray:
        """Returns physical round-trip error for an independently registered inverse."""

        binary_mask = self.validate_user_mask(subject_mask)
        field = np.squeeze(
            np.asarray(roundtrip_deformation_field, dtype=np.float64)
        )
        if field.shape != binary_mask.shape + (3,):
            raise RegistrationHarmonizationError(
                "The round-trip field must match the subject grid and contain three vectors"
            )
        grid = self._validated_spatial_matrix(
            grid_affine,
            "Round-trip grid affine",
        )
        coordinates = np.argwhere(binary_mask)
        identity_world = self._apply_spatial_matrix(grid, coordinates)
        errors = np.linalg.norm(field[binary_mask] - identity_world, axis=1)
        result = np.zeros(binary_mask.shape, dtype=np.float32)
        result[binary_mask] = errors.astype(np.float32, copy=False)
        return result

    def assess_inverse_consistency(
        self,
        *,
        roundtrip_deformation_field: np.ndarray,
        subject_mask: np.ndarray,
        grid_affine: np.ndarray,
        native_sampling_mm: Sequence[float],
    ) -> InverseConsistencyAssessment:
        """Evaluates forward/reverse composition with acquisition-aware limits."""

        binary_mask = self.validate_user_mask(subject_mask)
        native_sampling = self._validated_physical_vector(
            native_sampling_mm,
            "Inverse-consistency native sampling",
        )
        error_map = self.inverse_consistency_error_map(
            roundtrip_deformation_field=roundtrip_deformation_field,
            subject_mask=binary_mask,
            grid_affine=grid_affine,
        )
        errors = np.asarray(error_map, dtype=np.float64)[binary_mask]
        finite_errors = errors[np.isfinite(errors)]
        evaluated_voxels = int(errors.size)
        nonfinite_fraction = float(1.0 - finite_errors.size / evaluated_voxels)
        if finite_errors.size < self.policy.minimum_mask_voxels:
            raise RegistrationHarmonizationError(
                "Too few finite inverse-consistency values remain inside the brain"
            )
        percentiles = np.percentile(finite_errors, (50.0, 95.0, 99.0))
        brain_diagonal = self._brain_diagonal_mm(binary_mask, grid_affine)
        resolution_limit = max(
            self.policy.minimum_inverse_consistency_p95_mm,
            self.policy.inverse_consistency_native_sampling_factor
            * max(native_sampling),
        )
        size_limit = max(
            self.policy.minimum_inverse_consistency_p95_mm,
            self.policy.maximum_inverse_consistency_p95_brain_diagonal_fraction
            * brain_diagonal,
        )
        allowed_p95 = min(resolution_limit, size_limit)
        reasons: list[str] = []
        if (
            nonfinite_fraction
            > self.policy.maximum_nonfinite_deformation_fraction
        ):
            reasons.append(
                "The composed forward/reverse field contains non-finite brain voxels"
            )
        if float(percentiles[1]) > allowed_p95:
            reasons.append(
                f"Round-trip error p95 {float(percentiles[1]):.3f} mm exceeds "
                f"the acquisition-aware limit {allowed_p95:.3f} mm"
            )
        return InverseConsistencyAssessment(
            accepted=not reasons,
            evaluated_voxels=evaluated_voxels,
            nonfinite_fraction=nonfinite_fraction,
            mean_error_mm=float(np.mean(finite_errors)),
            median_error_mm=float(percentiles[0]),
            percentile_95_error_mm=float(percentiles[1]),
            percentile_99_error_mm=float(percentiles[2]),
            maximum_error_mm=float(np.max(finite_errors)),
            allowed_percentile_95_error_mm=float(allowed_p95),
            native_sampling_mm=native_sampling,
            brain_diagonal_mm=brain_diagonal,
            reasons=tuple(reasons),
        )

    def assess_registration_uncertainty(
        self,
        *,
        candidate_labels: Sequence[np.ndarray],
        candidate_names: Sequence[str],
        selected_candidate_name: str,
        subject_mask: np.ndarray,
    ) -> RegistrationUncertaintyAssessment:
        """Fuses fully QC-approved labels and quantifies their local stability."""

        binary_mask = self.validate_user_mask(subject_mask)
        names = tuple(str(value).strip() for value in candidate_names)
        if not candidate_labels or len(candidate_labels) != len(names):
            raise RegistrationHarmonizationError(
                "Candidate labels and candidate names must have equal nonzero length"
            )
        if any(not name for name in names) or len(set(names)) != len(names):
            raise RegistrationHarmonizationError(
                "Uncertainty candidate names must be non-empty and unique"
            )
        if selected_candidate_name not in names:
            raise RegistrationHarmonizationError(
                "The selected registration is missing from the uncertainty ensemble"
            )

        labels: list[np.ndarray] = []
        for values in candidate_labels:
            array = np.squeeze(np.asarray(values))
            if array.shape != binary_mask.shape:
                raise RegistrationHarmonizationError(
                    "Every uncertainty label map must match the subject mask grid"
                )
            if not np.issubdtype(array.dtype, np.integer):
                numeric = np.asarray(array, dtype=np.float64)
                if not np.isfinite(numeric).all() or np.any(numeric < 0.0):
                    raise RegistrationHarmonizationError(
                        "Candidate label maps must contain finite non-negative IDs"
                    )
                rounded = np.rint(numeric)
                if not np.allclose(numeric, rounded, rtol=0.0, atol=1e-4):
                    raise RegistrationHarmonizationError(
                        "Candidate label maps must contain integer-valued IDs"
                    )
                array = rounded
            if np.issubdtype(array.dtype, np.signedinteger) and np.any(array < 0):
                raise RegistrationHarmonizationError(
                    "Candidate label maps must not contain negative IDs"
                )
            labels.append(np.asarray(array, dtype=np.uint32))

        ensemble_size = len(labels)
        required_votes = ensemble_size // 2 + 1
        required_vote_fraction = required_votes / ensemble_size
        selected_index = names.index(selected_candidate_name)
        selected_labels = labels[selected_index]
        selected_votes = np.zeros(binary_mask.shape, dtype=np.uint8)
        for other in labels:
            selected_votes += selected_labels == other

        best_labels = selected_labels.copy()
        best_votes = np.zeros(binary_mask.shape, dtype=np.uint8)

        # Initialize with the selected candidate so equal-vote ties are stable and
        # deterministic. Tied voxels are suppressed below because they lack a
        # strict majority.
        candidate_order = (selected_index,) + tuple(
            index for index in range(ensemble_size) if index != selected_index
        )
        for candidate_index in candidate_order:
            proposed = labels[candidate_index]
            vote_count = np.zeros(binary_mask.shape, dtype=np.uint8)
            for other in labels:
                vote_count += proposed == other
            replace = vote_count > best_votes
            best_labels[replace] = proposed[replace]
            best_votes[replace] = vote_count[replace]

        evaluated_voxels = int(np.count_nonzero(binary_mask))
        agreement = np.zeros(binary_mask.shape, dtype=np.float32)
        agreement[binary_mask] = (
            selected_votes[binary_mask].astype(np.float32) / float(ensemble_size)
        )
        strict_majority = binary_mask & (best_votes >= required_votes)
        raw_foreground = binary_mask & (best_labels != 0)
        raw_foreground_voxels = int(np.count_nonzero(raw_foreground))
        if raw_foreground_voxels < self.policy.minimum_mask_voxels:
            raise RegistrationHarmonizationError(
                "The uncertainty ensemble produced too little atlas foreground"
            )

        def count_ids(values: np.ndarray) -> dict[int, int]:
            ids, counts = np.unique(values, return_counts=True)
            return {
                int(region_id): int(count)
                for region_id, count in zip(ids.tolist(), counts.tolist())
                if int(region_id) != 0
            }

        raw_counts = count_ids(best_labels[raw_foreground])
        majority_counts = count_ids(
            best_labels[strict_majority & (best_labels != 0)]
        )
        candidate_counts = [
            count_ids(values[binary_mask & (values != 0)]) for values in labels
        ]
        intersections: list[dict[int, int]] = []
        for values in labels:
            matching = raw_foreground & (values == best_labels)
            intersections.append(count_ids(best_labels[matching]))

        agreement_sums = {region_id: 0.0 for region_id in raw_counts}
        for vote_count in range(1, ensemble_size + 1):
            vote_mask = raw_foreground & (best_votes == vote_count)
            for region_id, count in count_ids(best_labels[vote_mask]).items():
                agreement_sums[region_id] += (
                    float(vote_count) / ensemble_size
                ) * count

        region_assessments: list[RegionConsensusAssessment] = []
        for region_id in sorted(raw_counts):
            raw_count = raw_counts[region_id]
            majority_count = majority_counts.get(region_id, 0)
            majority_coverage = majority_count / raw_count
            presence_count = sum(
                counts.get(region_id, 0) > 0 for counts in candidate_counts
            )
            candidate_dice: list[float] = []
            for counts, matching_counts in zip(candidate_counts, intersections):
                denominator = raw_count + counts.get(region_id, 0)
                candidate_dice.append(
                    0.0
                    if denominator == 0
                    else 2.0 * matching_counts.get(region_id, 0) / denominator
                )
            mean_vote_fraction = agreement_sums[region_id] / raw_count
            region_reasons: list[str] = []
            if presence_count < required_votes:
                region_reasons.append(
                    "The region is not present in enough QC-approved candidates"
                )
            if (
                majority_coverage
                < self.policy.minimum_region_majority_coverage
            ):
                region_reasons.append(
                    "Too little of the region has strict-majority label agreement"
                )
            region_confidence_qualified = not region_reasons
            released = majority_count > 0
            median_dice = float(np.median(candidate_dice))
            minimum_dice = float(np.min(candidate_dice))
            if (
                region_confidence_qualified
                and majority_coverage >= 0.90
                and mean_vote_fraction >= 0.90
                and median_dice >= 0.80
            ):
                confidence = "high"
            elif region_confidence_qualified:
                confidence = "medium"
            else:
                confidence = "low"
            region_assessments.append(
                RegionConsensusAssessment(
                    region_id=region_id,
                    raw_consensus_voxels=raw_count,
                    released_voxels=majority_count,
                    candidate_presence_count=presence_count,
                    mean_vote_fraction=float(mean_vote_fraction),
                    strict_majority_coverage_fraction=float(majority_coverage),
                    median_candidate_dice_to_consensus=median_dice,
                    minimum_candidate_dice_to_consensus=minimum_dice,
                    confidence=confidence,
                    released=released,
                    region_confidence_qualified=region_confidence_qualified,
                    reasons=tuple(region_reasons),
                )
            )

        released_mask = strict_majority & (best_labels != 0)
        consensus = np.zeros(binary_mask.shape, dtype=np.uint32)
        consensus[released_mask] = best_labels[released_mask]
        released_foreground_voxels = int(np.count_nonzero(released_mask))
        released_foreground_fraction = (
            released_foreground_voxels / raw_foreground_voxels
        )

        pairwise: list[CandidatePairAgreement] = []
        for first in range(ensemble_size):
            for second in range(first + 1, ensemble_size):
                pairwise.append(
                    CandidatePairAgreement(
                        first_candidate=names[first],
                        second_candidate=names[second],
                        voxel_agreement_fraction=float(
                            np.mean(
                                labels[first][binary_mask]
                                == labels[second][binary_mask]
                            )
                        ),
                    )
                )

        reasons: list[str] = []
        if ensemble_size < self.policy.minimum_uncertainty_candidates:
            reasons.append(
                f"Only {ensemble_size} fully QC-approved candidates are available; "
                f"at least {self.policy.minimum_uncertainty_candidates} are required"
            )
        if (
            released_foreground_fraction
            < self.policy.minimum_global_consensus_coverage
        ):
            reasons.append(
                f"Consensus retains {released_foreground_fraction:.1%} of atlas "
                f"foreground, below the required "
                f"{self.policy.minimum_global_consensus_coverage:.1%}"
            )
        if released_foreground_voxels == 0:
            reasons.append("No atlas region has sufficient candidate agreement")

        return RegistrationUncertaintyAssessment(
            accepted=not reasons,
            candidate_names=names,
            selected_candidate_name=selected_candidate_name,
            ensemble_size=ensemble_size,
            required_votes=required_votes,
            required_vote_fraction=float(required_vote_fraction),
            evaluated_voxels=evaluated_voxels,
            unanimous_voxel_fraction=float(
                np.mean(best_votes[binary_mask] == ensemble_size)
            ),
            strict_majority_voxel_fraction=float(
                np.mean(best_votes[binary_mask] >= required_votes)
            ),
            raw_consensus_foreground_voxels=raw_foreground_voxels,
            released_foreground_voxels=released_foreground_voxels,
            released_foreground_fraction=float(released_foreground_fraction),
            suppressed_foreground_voxels=(
                raw_foreground_voxels - released_foreground_voxels
            ),
            pairwise_agreement=tuple(pairwise),
            regions=tuple(region_assessments),
            reasons=tuple(reasons),
            consensus_labels=consensus,
            voxel_agreement=agreement,
        )

    def _validated_spatial_matrix(
        self,
        values: np.ndarray,
        label: str,
    ) -> np.ndarray:
        matrix = np.asarray(values, dtype=np.float64)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise RegistrationHarmonizationError(
                f"{label} must be a finite 4x4 matrix"
            )
        if math.isclose(float(np.linalg.det(matrix[:3, :3])), 0.0, abs_tol=1e-12):
            raise RegistrationHarmonizationError(f"{label} is singular")
        return matrix

    def _apply_spatial_matrix(
        self,
        matrix: np.ndarray,
        coordinates: np.ndarray,
    ) -> np.ndarray:
        points = np.asarray(coordinates, dtype=np.float64)
        return points @ matrix[:3, :3].T + matrix[:3, 3]

    def _brain_diagonal_mm(
        self,
        mask: np.ndarray,
        grid_affine: np.ndarray,
    ) -> float:
        binary_mask = self.validate_user_mask(mask)
        grid = self._validated_spatial_matrix(grid_affine, "Brain grid affine")
        coordinates = np.argwhere(binary_mask)
        minimum = coordinates.min(axis=0)
        maximum = coordinates.max(axis=0)
        corners = np.asarray(
            list(itertools.product(*zip(minimum, maximum))),
            dtype=np.float64,
        )
        world_corners = self._apply_spatial_matrix(grid, corners)
        pairwise = world_corners[:, None, :] - world_corners[None, :, :]
        diagonal = float(np.max(np.linalg.norm(pairwise, axis=2)))
        if not math.isfinite(diagonal) or diagonal <= 0.0:
            raise RegistrationHarmonizationError("The physical brain extent is invalid")
        return diagonal

    def assess_final_registration(
        self,
        *,
        subject_mask: np.ndarray,
        transformed_atlas_mask: np.ndarray,
        gradient_magnitude_correlation: float | None,
        nonpositive_jacobian_fraction: float | None = None,
        deformation_plausibility: DeformationPlausibilityAssessment | None = None,
        inverse_consistency: InverseConsistencyAssessment | None = None,
        require_inverse_consistency: bool = False,
    ) -> FinalRegistrationAssessment:
        overlap = self.mask_overlap(
            subject_mask=subject_mask,
            transformed_atlas_mask=transformed_atlas_mask,
        )
        if deformation_plausibility is not None:
            folding_fraction = deformation_plausibility.nonpositive_jacobian_fraction
        elif nonpositive_jacobian_fraction is not None:
            folding_fraction = float(nonpositive_jacobian_fraction)
        else:
            raise RegistrationHarmonizationError(
                "Final registration requires deformation plausibility evidence"
            )
        if not math.isfinite(folding_fraction) or not 0.0 <= folding_fraction <= 1.0:
            raise RegistrationHarmonizationError("Jacobian folding fraction is invalid")
        reasons: list[str] = []
        if overlap.dice < self.policy.minimum_final_dice:
            reasons.append(
                f"Final mask Dice {overlap.dice:.3f} is below "
                f"{self.policy.minimum_final_dice:.3f}"
            )
        if overlap.precision < self.policy.minimum_final_precision:
            reasons.append(
                f"Final mask precision {overlap.precision:.3f} is below "
                f"{self.policy.minimum_final_precision:.3f}"
            )
        if overlap.recall < self.policy.minimum_final_recall:
            reasons.append(
                f"Final mask recall {overlap.recall:.3f} is below "
                f"{self.policy.minimum_final_recall:.3f}"
            )
        if deformation_plausibility is not None and not deformation_plausibility.accepted:
            reasons.extend(deformation_plausibility.reasons)
        elif folding_fraction > self.policy.maximum_nonpositive_jacobian_fraction:
            reasons.append(
                "The deformable field contains too many non-positive Jacobian determinants"
            )
        if inverse_consistency is not None and not inverse_consistency.accepted:
            reasons.extend(inverse_consistency.reasons)
        elif require_inverse_consistency and inverse_consistency is None:
            reasons.append(
                "Independent forward/reverse consistency was not evaluated"
            )
        if (
            gradient_magnitude_correlation is None
            or not math.isfinite(gradient_magnitude_correlation)
        ):
            reasons.append("Internal structural-edge agreement could not be measured")
        elif (
            gradient_magnitude_correlation
            < self.policy.minimum_gradient_magnitude_correlation
        ):
            reasons.append(
                f"Internal structural-edge correlation {gradient_magnitude_correlation:.3f} is below "
                f"{self.policy.minimum_gradient_magnitude_correlation:.3f}"
            )
        return FinalRegistrationAssessment(
            labels_released=not reasons,
            overlap=overlap,
            gradient_magnitude_correlation=(
                None
                if gradient_magnitude_correlation is None
                else float(gradient_magnitude_correlation)
            ),
            nonpositive_jacobian_fraction=float(folding_fraction),
            deformation_plausibility=deformation_plausibility,
            inverse_consistency=inverse_consistency,
            reasons=tuple(reasons),
        )

    def gradient_magnitude_correlation(
        self,
        *,
        subject_mri: np.ndarray,
        registered_reference: np.ndarray,
        comparison_mask: np.ndarray,
        spacing_mm: Sequence[float],
    ) -> float | None:
        subject = np.asarray(subject_mri, dtype=np.float32)
        reference = np.asarray(registered_reference, dtype=np.float32)
        mask = np.asarray(comparison_mask) != 0
        if subject.ndim != 3 or reference.shape != subject.shape or mask.shape != subject.shape:
            raise RegistrationHarmonizationError(
                "Structural-edge comparison volumes must share one 3D grid"
            )
        spacing = tuple(float(value) for value in spacing_mm)
        if len(spacing) != 3 or any(not math.isfinite(value) or value <= 0 for value in spacing):
            raise RegistrationHarmonizationError(
                "Structural-edge comparison requires three positive spacing values"
            )
        subject_gradient = np.sqrt(
            sum(component**2 for component in np.gradient(subject, *spacing))
        )
        reference_gradient = np.sqrt(
            sum(component**2 for component in np.gradient(reference, *spacing))
        )
        selected = mask & np.isfinite(subject_gradient) & np.isfinite(reference_gradient)
        first = subject_gradient[selected]
        second = reference_gradient[selected]
        if first.size < 2 or float(np.std(first)) == 0.0 or float(np.std(second)) == 0.0:
            return None
        return float(np.corrcoef(first, second)[0, 1])
