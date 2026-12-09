from __future__ import annotations

import numpy as np
import pytest

from app.engines.registration_harmonization_engine import (
    NiftyRegDeformableConstraintSpec,
    NiftyRegSimilaritySpec,
    RegistrationHarmonizationEngine,
    RegistrationHarmonizationError,
)


def brain_mask() -> np.ndarray:
    mask = np.zeros((20, 20, 20), dtype=np.uint8)
    mask[3:17, 4:16, 2:18] = 1
    return mask


def asymmetric_atlas_pair() -> tuple[np.ndarray, np.ndarray]:
    coordinates = np.indices((44, 30, 22), dtype=np.float32)
    center = np.array((21.0, 14.0, 10.0), dtype=np.float32)[:, None, None, None]
    radii = np.array((18.0, 11.0, 8.0), dtype=np.float32)[:, None, None, None]
    normalized = (coordinates - center) / radii
    mask = np.sum(normalized**2, axis=0) <= 1.0
    mask[:8, :11, :] = False
    mask[31:39, 10:23, 6:17] = True
    image = np.zeros(mask.shape, dtype=np.float32)
    image[mask] = (
        0.35 * coordinates[0][mask]
        + 0.08 * coordinates[1][mask] ** 1.4
        + 0.02 * coordinates[2][mask] ** 2
    )
    image[29:36, 8:15, 7:13] += 18.0
    return image, mask.astype(np.uint8)


def test_requires_a_real_user_supplied_3d_mask() -> None:
    engine = RegistrationHarmonizationEngine()

    with pytest.raises(RegistrationHarmonizationError):
        engine.validate_user_mask(np.zeros((20, 20), dtype=np.uint8))
    with pytest.raises(RegistrationHarmonizationError):
        engine.validate_user_mask(np.zeros((20, 20, 20), dtype=np.uint8))


def test_normalizes_only_inside_user_mask_without_plane_filtering() -> None:
    engine = RegistrationHarmonizationEngine()
    mask = brain_mask()
    image = np.arange(mask.size, dtype=np.float32).reshape(mask.shape)

    normalized = engine.normalize_mri(image, mask)

    assert normalized.shape == image.shape
    assert normalized.dtype == np.float32
    assert np.all(normalized[mask == 0] == 0)
    assert float(normalized[mask != 0].min()) == pytest.approx(0.0)
    assert float(normalized.max()) == pytest.approx(1.0)


def test_rejects_affine_with_good_overlap_but_implausible_directional_stretch() -> None:
    engine = RegistrationHarmonizationEngine()
    mask = brain_mask()
    affine = np.eye(4)
    affine[0, 0] = 1.63
    affine[2, 2] = 0.71

    assessment = engine.assess_affine_candidate(
        name="bad_affine",
        affine_matrix=affine,
        subject_mask=mask,
        transformed_atlas_mask=mask,
    )

    assert assessment.overlap.dice == pytest.approx(1.0)
    assert not assessment.accepted
    assert any("directional distortion" in reason for reason in assessment.rejection_reasons)


def test_selects_best_plausible_mask_guided_candidate() -> None:
    engine = RegistrationHarmonizationEngine()
    mask = brain_mask()
    weaker_mask = mask.copy()
    weaker_mask[3:6] = 0
    identity = np.eye(4)
    weaker = engine.assess_affine_candidate(
        name="weaker",
        affine_matrix=identity,
        subject_mask=mask,
        transformed_atlas_mask=weaker_mask,
    )
    stronger = engine.assess_affine_candidate(
        name="stronger",
        affine_matrix=identity,
        subject_mask=mask,
        transformed_atlas_mask=mask,
    )

    decision = engine.select_affine_candidate((weaker, stronger))

    assert decision.accepted
    assert decision.selected_candidate_name == "stronger"


def test_final_qc_withholds_labels_for_insufficient_coverage() -> None:
    engine = RegistrationHarmonizationEngine()
    mask = brain_mask()
    undercovered = np.zeros_like(mask)
    undercovered[3:17, 4:16, 2:11] = 1

    assessment = engine.assess_final_registration(
        subject_mask=mask,
        transformed_atlas_mask=undercovered,
        gradient_magnitude_correlation=1.0,
        nonpositive_jacobian_fraction=0.0,
    )

    assert not assessment.labels_released
    assert assessment.overlap.recall < 0.75


def test_final_qc_withholds_labels_when_deformation_folds() -> None:
    engine = RegistrationHarmonizationEngine()
    mask = brain_mask()

    assessment = engine.assess_final_registration(
        subject_mask=mask,
        transformed_atlas_mask=mask,
        gradient_magnitude_correlation=1.0,
        nonpositive_jacobian_fraction=0.01,
    )

    assert not assessment.labels_released
    assert any("Jacobian" in reason for reason in assessment.reasons)


def test_final_qc_withholds_labels_for_poor_internal_structure() -> None:
    engine = RegistrationHarmonizationEngine()
    mask = brain_mask()

    assessment = engine.assess_final_registration(
        subject_mask=mask,
        transformed_atlas_mask=mask,
        gradient_magnitude_correlation=0.05,
        nonpositive_jacobian_fraction=0.0,
    )

    assert not assessment.labels_released
    assert any("structural-edge" in reason for reason in assessment.reasons)


def test_gradient_correlation_is_high_for_matching_structures() -> None:
    engine = RegistrationHarmonizationEngine()
    mask = brain_mask()
    image = np.zeros(mask.shape, dtype=np.float32)
    image[mask != 0] = np.indices(mask.shape)[0][mask != 0]

    correlation = engine.gradient_magnitude_correlation(
        subject_mri=image,
        registered_reference=image * 2.0,
        comparison_mask=mask,
        spacing_mm=(0.1, 0.1, 0.1),
    )

    assert correlation == pytest.approx(1.0)


def test_signed_mask_distance_channel_preserves_inside_and_outside() -> None:
    engine = RegistrationHarmonizationEngine()
    mask = brain_mask()

    distance = engine.signed_mask_distance_channel(
        mask,
        spacing_mm=(0.1, 0.1, 0.2),
        clip_distance_mm=0.5,
    )

    assert distance.shape == mask.shape
    assert distance.dtype == np.float32
    assert np.all(np.isfinite(distance))
    assert float(distance[10, 10, 10]) > 0.0
    assert float(distance[0, 0, 0]) < 0.0
    assert float(distance.min()) >= -1.0
    assert float(distance.max()) <= 1.0


def test_registration_support_mask_adds_only_requested_physical_margin() -> None:
    engine = RegistrationHarmonizationEngine()
    mask = brain_mask()

    support = engine.registration_support_mask(
        mask,
        spacing_mm=(0.1, 0.1, 0.2),
        margin_mm=0.21,
    )

    assert np.all(support[mask != 0])
    assert support[2, 4, 2]
    assert support[3, 4, 1]
    assert not support[0, 0, 0]


def test_deformable_constraint_arguments_keep_mask_roles_and_metric_weights() -> None:
    specification = NiftyRegDeformableConstraintSpec(
        intensity_weight=0.85,
        mask_distance_weight=0.15,
    )

    arguments = specification.niftyreg_arguments(
        reference_mask_path="subject-mask.nii",
        floating_mask_path="atlas-mask.nii",
    )

    assert arguments[arguments.index("-rmask") + 1] == "subject-mask.nii"
    assert arguments[arguments.index("-fmask") + 1] == "atlas-mask.nii"
    assert arguments[arguments.index("-ssd") + 1] == "1"
    assert ["-nmiw", "0", "0.85"] == arguments[7:10]
    assert ["-nmiw", "1", "0"] == arguments[10:13]
    assert ["-ssdw", "1", "0.15"] == arguments[13:16]


def test_deformable_constraint_rejects_unbalanced_metric_weights() -> None:
    with pytest.raises(ValueError, match="sum to one"):
        NiftyRegDeformableConstraintSpec(
            intensity_weight=0.8,
            mask_distance_weight=0.15,
        )


def test_deformable_constraint_can_disable_unvalidated_distance_metric() -> None:
    specification = NiftyRegDeformableConstraintSpec()

    arguments = specification.niftyreg_arguments(
        reference_mask_path="subject-mask.nii",
        floating_mask_path="atlas-mask.nii",
    )

    assert not specification.uses_mask_distance_channel
    assert "-rmask" in arguments
    assert "-fmask" in arguments
    assert "-ssd" not in arguments


def test_intensity_only_variant_omits_both_hard_mask_arguments() -> None:
    specification = NiftyRegDeformableConstraintSpec(
        apply_reference_mask=False,
        apply_floating_mask=False,
    )

    arguments = specification.niftyreg_arguments(
        reference_mask_path=None,
        floating_mask_path=None,
    )

    assert "-rmask" not in arguments
    assert "-fmask" not in arguments
    assert "--nmi" not in arguments


def test_orientation_hypotheses_exclude_every_reflection() -> None:
    engine = RegistrationHarmonizationEngine()

    hypotheses = engine.proper_orientation_hypotheses("lpi")

    assert len(hypotheses) == 24
    assert "lpi" in hypotheses
    assert "rpi" not in hypotheses
    assert engine.orientation_transform_determinant("lpi", "lpi") == 1
    assert engine.orientation_transform_determinant("lpi", "rpi") == -1
    assert all(
        engine.orientation_transform_determinant("lpi", candidate) == 1
        for candidate in hypotheses
    )


def test_orientation_verification_finds_anatomical_rotation_when_header_is_wrong() -> None:
    engine = RegistrationHarmonizationEngine()
    atlas_mri, atlas_mask = asymmetric_atlas_pair()
    subject_mri = engine.map_orientation(
        atlas_mri,
        source_orientation="asr",
        target_orientation="rsa",
    )
    subject_mask = engine.map_orientation(
        atlas_mask,
        source_orientation="asr",
        target_orientation="rsa",
    )

    decision = engine.verify_orientation(
        subject_mri=subject_mri,
        subject_mask=subject_mask,
        declared_orientation="lpi",
        atlas_mri=atlas_mri,
        atlas_mask=atlas_mask,
        atlas_orientation="asr",
    )

    assert decision.metadata_suspicious
    assert decision.best_hypothesis == "rsa"
    assert decision.shortlisted_orientations[0] == "rsa"
    assert "lpi" in decision.shortlisted_orientations
    assert decision.proper_rotation_count == 24
    assert decision.excluded_reflection_count == 24
    assert all(candidate.relative_determinant == 1 for candidate in decision.candidates)


def test_orientation_verification_retains_supported_declared_orientation() -> None:
    engine = RegistrationHarmonizationEngine()
    atlas_mri, atlas_mask = asymmetric_atlas_pair()
    subject_mri = engine.map_orientation(
        atlas_mri,
        source_orientation="asr",
        target_orientation="rsa",
    )
    subject_mask = engine.map_orientation(
        atlas_mask,
        source_orientation="asr",
        target_orientation="rsa",
    )

    decision = engine.verify_orientation(
        subject_mri=subject_mri,
        subject_mask=subject_mask,
        declared_orientation="rsa",
        atlas_mri=atlas_mri,
        atlas_mask=atlas_mask,
        atlas_orientation="asr",
    )

    assert not decision.metadata_suspicious
    assert decision.best_hypothesis == "rsa"
    assert decision.shortlisted_orientations == ("rsa",)


def test_orientation_override_requires_material_affine_improvement() -> None:
    engine = RegistrationHarmonizationEngine()
    atlas_mri, atlas_mask = asymmetric_atlas_pair()
    subject_mri = engine.map_orientation(
        atlas_mri,
        source_orientation="asr",
        target_orientation="rsa",
    )
    subject_mask = engine.map_orientation(
        atlas_mask,
        source_orientation="asr",
        target_orientation="rsa",
    )
    preflight = engine.verify_orientation(
        subject_mri=subject_mri,
        subject_mask=subject_mask,
        declared_orientation="lpi",
        atlas_mri=atlas_mri,
        atlas_mask=atlas_mask,
        atlas_orientation="asr",
    )
    evaluation_mask = brain_mask()
    declared_candidate = engine.assess_affine_candidate(
        name="declared",
        affine_matrix=np.eye(4),
        subject_mask=evaluation_mask,
        transformed_atlas_mask=evaluation_mask,
    )
    nearly_equal_alternative = engine.assess_affine_candidate(
        name="alternative",
        affine_matrix=np.eye(4),
        subject_mask=evaluation_mask,
        transformed_atlas_mask=evaluation_mask,
    )

    selection = engine.select_orientation_after_affine(
        preflight=preflight,
        affine_decisions={
            "lpi": engine.select_affine_candidate((declared_candidate,)),
            "rsa": engine.select_affine_candidate((nearly_equal_alternative,)),
        },
    )

    assert selection.selected_orientation == "lpi"
    assert not selection.orientation_changed


def test_orientation_override_uses_stronger_affine_evidence() -> None:
    engine = RegistrationHarmonizationEngine()
    atlas_mri, atlas_mask = asymmetric_atlas_pair()
    subject_mri = engine.map_orientation(
        atlas_mri,
        source_orientation="asr",
        target_orientation="rsa",
    )
    subject_mask = engine.map_orientation(
        atlas_mask,
        source_orientation="asr",
        target_orientation="rsa",
    )
    preflight = engine.verify_orientation(
        subject_mri=subject_mri,
        subject_mask=subject_mask,
        declared_orientation="lpi",
        atlas_mri=atlas_mri,
        atlas_mask=atlas_mask,
        atlas_orientation="asr",
    )
    evaluation_mask = brain_mask()
    weaker_mask = evaluation_mask.copy()
    weaker_mask[3:8] = 0
    declared_candidate = engine.assess_affine_candidate(
        name="declared",
        affine_matrix=np.eye(4),
        subject_mask=evaluation_mask,
        transformed_atlas_mask=weaker_mask,
    )
    stronger_alternative = engine.assess_affine_candidate(
        name="alternative",
        affine_matrix=np.eye(4),
        subject_mask=evaluation_mask,
        transformed_atlas_mask=evaluation_mask,
    )

    selection = engine.select_orientation_after_affine(
        preflight=preflight,
        affine_decisions={
            "lpi": engine.select_affine_candidate((declared_candidate,)),
            "rsa": engine.select_affine_candidate((stronger_alternative,)),
        },
    )

    assert selection.selected_orientation == "rsa"
    assert selection.orientation_changed


def test_maps_native_sampling_with_orientation_permutation() -> None:
    engine = RegistrationHarmonizationEngine()

    mapped = engine.map_axis_values(
        (0.1, 0.1, 0.4),
        source_orientation="lpi",
        target_orientation="asr",
    )

    assert mapped == pytest.approx((0.1, 0.4, 0.1))


def test_resolution_aware_plan_restricts_thick_slice_axis() -> None:
    engine = RegistrationHarmonizationEngine()

    specification = engine.plan_resolution_aware_deformation(
        native_sampling_mm=(0.1, 0.1, 0.4),
        working_spacing_mm=(0.1, 0.1, 0.1),
        base_grid_spacing=-10.0,
    )

    assert specification.adaptation_enabled
    assert specification.thick_axis_index == 2
    assert specification.anisotropy_ratio == pytest.approx(4.0)
    assert specification.atlas_prefilter_sigma_mm[:2] == pytest.approx((0.0, 0.0))
    assert specification.atlas_prefilter_sigma_mm[2] == pytest.approx(
        np.sqrt(0.4**2 - 0.1**2) / np.sqrt(12.0)
    )
    assert specification.control_point_spacing_mm == pytest.approx((1.0, 1.0, 1.6))
    assert specification.niftyreg_grid_arguments() == [
        "-sx",
        "1",
        "-sy",
        "1",
        "-sz",
        "1.6",
    ]
    assert not specification.to_dict()["resampling_creates_new_information"]
    assert not specification.to_dict()["labels_or_masks_smoothed"]


def test_resolution_aware_plan_preserves_isotropic_validated_settings() -> None:
    engine = RegistrationHarmonizationEngine()

    specification = engine.plan_resolution_aware_deformation(
        native_sampling_mm=(0.1, 0.1, 0.1),
        working_spacing_mm=(0.1, 0.1, 0.1),
        base_grid_spacing=-10.0,
    )

    assert not specification.adaptation_enabled
    assert specification.atlas_prefilter_sigma_mm == (0.0, 0.0, 0.0)
    assert specification.control_point_spacing_mm == pytest.approx((1.0, 1.0, 1.0))


def test_resolution_matching_smooths_atlas_only_along_undersampled_axis() -> None:
    engine = RegistrationHarmonizationEngine()
    mask = brain_mask()
    atlas = np.zeros(mask.shape, dtype=np.float32)
    atlas[:, :, ::2] = 1.0
    atlas[mask == 0] = 0.0
    specification = engine.plan_resolution_aware_deformation(
        native_sampling_mm=(0.1, 0.1, 0.4),
        working_spacing_mm=(0.1, 0.1, 0.1),
        base_grid_spacing=-10.0,
    )

    matched = engine.resolution_match_atlas_intensity(
        atlas,
        mask,
        specification=specification,
    )

    assert matched.shape == atlas.shape
    assert matched.dtype == np.float32
    assert np.all(matched[mask == 0] == 0.0)
    assert float(np.var(matched[mask != 0])) < float(np.var(atlas[mask != 0]))


def test_similarity_specs_emit_one_explicit_niftyreg_metric() -> None:
    lncc = NiftyRegSimilaritySpec(
        name="adaptive_lncc",
        metric="lncc",
        lncc_sigma_mm=0.4,
    )
    mind = NiftyRegSimilaritySpec(
        name="adaptive_mind_ssc",
        metric="mind_ssc",
        mind_offset_voxels=1,
    )
    gradient_nmi = NiftyRegSimilaritySpec(
        name="adaptive_gradient_nmi",
        metric="nmi",
        representation="gradient_magnitude",
    )

    assert lncc.niftyreg_arguments() == [
        "--lncc",
        "0.4",
        "-nmiw",
        "0",
        "0",
        "-lnccw",
        "0",
        "1",
    ]
    assert mind.niftyreg_arguments() == [
        "--mindssc",
        "1",
        "-nmiw",
        "0",
        "0",
    ]
    assert gradient_nmi.niftyreg_arguments() == []
    assert gradient_nmi.to_dict()["representation"] == "gradient_magnitude"


def test_adaptive_similarity_selects_lncc_for_matching_t2_contrast() -> None:
    engine = RegistrationHarmonizationEngine()
    image, mask = asymmetric_atlas_pair()
    resolution = engine.plan_resolution_aware_deformation(
        native_sampling_mm=(0.1, 0.1, 0.1),
        working_spacing_mm=(0.1, 0.1, 0.1),
        base_grid_spacing=-10.0,
    )

    decision = engine.plan_adaptive_similarity(
        subject_mri=image,
        affine_registered_atlas=image * 1.7 + mask * 3.0,
        comparison_mask=mask,
        spacing_mm=(0.1, 0.1, 0.1),
        resolution_spec=resolution,
    )

    assert decision.contrast_classification == "similar_positive_t2_contrast"
    assert decision.intensity_correlation == pytest.approx(1.0)
    assert [candidate.metric for candidate in decision.selected_candidates] == [
        "lncc",
        "nmi",
    ]
    assert len(decision.selected_candidates) <= 2
    assert decision.to_dict()["baseline_nmi_always_retained"]


def test_adaptive_similarity_uses_mind_for_reversed_but_structural_contrast() -> None:
    engine = RegistrationHarmonizationEngine()
    image, mask = asymmetric_atlas_pair()
    inverted = np.zeros_like(image)
    inverted[mask != 0] = float(image[mask != 0].max()) - image[mask != 0]
    resolution = engine.plan_resolution_aware_deformation(
        native_sampling_mm=(0.1, 0.1, 0.4),
        working_spacing_mm=(0.1, 0.1, 0.1),
        base_grid_spacing=-10.0,
    )

    decision = engine.plan_adaptive_similarity(
        subject_mri=inverted,
        affine_registered_atlas=image,
        comparison_mask=mask,
        spacing_mm=(0.1, 0.1, 0.1),
        resolution_spec=resolution,
    )

    assert decision.contrast_classification == "different_or_nonlinear_contrast"
    assert decision.intensity_correlation == pytest.approx(-1.0)
    assert [candidate.metric for candidate in decision.selected_candidates] == [
        "mind_ssc",
        "nmi",
    ]


def test_gradient_representation_is_finite_bounded_and_masked() -> None:
    engine = RegistrationHarmonizationEngine()
    image, mask = asymmetric_atlas_pair()

    gradient = engine.gradient_magnitude_representation(
        image,
        mask,
        spacing_mm=(0.1, 0.1, 0.1),
    )

    assert gradient.dtype == np.float32
    assert np.all(np.isfinite(gradient))
    assert np.all(gradient[mask == 0] == 0.0)
    assert float(gradient.min()) >= 0.0
    assert float(gradient.max()) <= 1.0


def identity_deformation(
    shape: tuple[int, int, int],
    spacing_mm: tuple[float, float, float] = (0.1, 0.1, 0.1),
) -> tuple[np.ndarray, np.ndarray]:
    grid_affine = np.diag((*spacing_mm, 1.0))
    coordinates = np.indices(shape, dtype=np.float32)
    field = np.moveaxis(coordinates, 0, -1)
    field *= np.asarray(spacing_mm, dtype=np.float32)
    return field, grid_affine


def test_deformation_plausibility_accepts_identity_field() -> None:
    engine = RegistrationHarmonizationEngine()
    mask = brain_mask()
    field, grid_affine = identity_deformation(mask.shape)

    assessment = engine.assess_deformation_plausibility(
        jacobian_determinant=np.ones(mask.shape, dtype=np.float32),
        deformation_field=field,
        subject_mask=mask,
        grid_affine=grid_affine,
        affine_matrix=np.eye(4),
    )

    assert assessment.accepted
    assert assessment.relative_jacobian_percentile_01 == pytest.approx(1.0)
    assert assessment.relative_jacobian_percentile_99 == pytest.approx(1.0)
    assert assessment.residual_displacement_p95_mm == pytest.approx(
        0.0,
        abs=1e-6,
    )
    assert assessment.sd_log_jacobian == pytest.approx(0.0)


def test_deformation_plausibility_removes_the_global_affine_component() -> None:
    engine = RegistrationHarmonizationEngine()
    mask = brain_mask()
    world, grid_affine = identity_deformation(mask.shape)
    affine = np.asarray(
        [
            [1.20, 0.0, 0.0, 0.30],
            [0.0, 0.90, 0.0, -0.20],
            [0.0, 0.0, 1.10, 0.10],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    field = np.einsum("ij,...j->...i", affine[:3, :3], world)
    field += affine[:3, 3]
    affine_determinant = abs(float(np.linalg.det(affine[:3, :3])))

    assessment = engine.assess_deformation_plausibility(
        jacobian_determinant=np.full(
            mask.shape,
            affine_determinant,
            dtype=np.float32,
        ),
        deformation_field=field,
        subject_mask=mask,
        grid_affine=grid_affine,
        affine_matrix=affine,
    )

    assert assessment.accepted
    assert assessment.relative_jacobian_percentile_01 == pytest.approx(1.0)
    assert assessment.relative_jacobian_percentile_99 == pytest.approx(1.0)
    assert assessment.residual_displacement_p95_mm == pytest.approx(
        0.0,
        abs=1e-6,
    )


def test_deformation_plausibility_rejects_extreme_positive_expansion() -> None:
    engine = RegistrationHarmonizationEngine()
    mask = brain_mask()
    field, grid_affine = identity_deformation(
        mask.shape,
        spacing_mm=(1.0, 1.0, 1.0),
    )
    jacobian = np.ones(mask.shape, dtype=np.float32)
    jacobian[mask != 0] = 6.0

    assessment = engine.assess_deformation_plausibility(
        jacobian_determinant=jacobian,
        deformation_field=field,
        subject_mask=mask,
        grid_affine=grid_affine,
        affine_matrix=np.eye(4),
    )

    assert not assessment.accepted
    assert assessment.nonpositive_jacobian_fraction == pytest.approx(0.0)
    assert any("expansion" in reason for reason in assessment.reasons)


def test_inverse_consistency_limit_tracks_native_sampling() -> None:
    engine = RegistrationHarmonizationEngine()
    mask = brain_mask()
    field, grid_affine = identity_deformation(
        mask.shape,
        spacing_mm=(1.0, 1.0, 1.0),
    )
    shifted = field.copy()
    shifted[..., 0] += 0.7

    fine = engine.assess_inverse_consistency(
        roundtrip_deformation_field=shifted,
        subject_mask=mask,
        grid_affine=grid_affine,
        native_sampling_mm=(0.1, 0.1, 0.1),
    )
    coarse = engine.assess_inverse_consistency(
        roundtrip_deformation_field=shifted,
        subject_mask=mask,
        grid_affine=grid_affine,
        native_sampling_mm=(0.1, 0.1, 0.4),
    )

    assert not fine.accepted
    assert fine.allowed_percentile_95_error_mm == pytest.approx(0.5)
    assert coarse.accepted
    assert coarse.allowed_percentile_95_error_mm == pytest.approx(0.8)


def test_final_release_requires_inverse_consistency_when_requested() -> None:
    engine = RegistrationHarmonizationEngine()
    mask = brain_mask()
    field, grid_affine = identity_deformation(mask.shape)
    plausibility = engine.assess_deformation_plausibility(
        jacobian_determinant=np.ones(mask.shape, dtype=np.float32),
        deformation_field=field,
        subject_mask=mask,
        grid_affine=grid_affine,
        affine_matrix=np.eye(4),
    )

    assessment = engine.assess_final_registration(
        subject_mask=mask,
        transformed_atlas_mask=mask,
        gradient_magnitude_correlation=1.0,
        deformation_plausibility=plausibility,
        require_inverse_consistency=True,
    )

    assert not assessment.labels_released
    assert any("forward/reverse" in reason for reason in assessment.reasons)


def consensus_label_map(mask: np.ndarray) -> np.ndarray:
    labels = np.zeros(mask.shape, dtype=np.uint32)
    labels[mask != 0] = 1
    labels[7:13, 7:13, 7:13] = 2
    return labels


def test_registration_uncertainty_accepts_unanimous_candidates() -> None:
    engine = RegistrationHarmonizationEngine()
    mask = brain_mask()
    labels = consensus_label_map(mask)

    assessment = engine.assess_registration_uncertainty(
        candidate_labels=(labels, labels.copy(), labels.copy()),
        candidate_names=("nmi", "mind", "gradient_nmi"),
        selected_candidate_name="mind",
        subject_mask=mask,
    )

    assert assessment.accepted
    assert assessment.required_votes == 2
    assert assessment.unanimous_voxel_fraction == pytest.approx(1.0)
    assert assessment.released_foreground_fraction == pytest.approx(1.0)
    assert np.array_equal(assessment.consensus_labels, labels)
    assert all(region.released for region in assessment.regions)
    assert all(
        pair.voxel_agreement_fraction == pytest.approx(1.0)
        for pair in assessment.pairwise_agreement
    )


def test_registration_uncertainty_suppresses_a_three_way_voxel_conflict() -> None:
    engine = RegistrationHarmonizationEngine()
    mask = brain_mask()
    first = consensus_label_map(mask)
    second = first.copy()
    third = first.copy()
    coordinate = (8, 8, 8)
    first[coordinate] = 1
    second[coordinate] = 2
    third[coordinate] = 3

    assessment = engine.assess_registration_uncertainty(
        candidate_labels=(first, second, third),
        candidate_names=("selected", "second", "third"),
        selected_candidate_name="selected",
        subject_mask=mask,
    )

    assert assessment.accepted
    assert assessment.consensus_labels[coordinate] == 0
    assert assessment.voxel_agreement[coordinate] == pytest.approx(1.0 / 3.0)
    assert assessment.suppressed_foreground_voxels == 1


def test_registration_confidence_tracks_support_for_the_selected_label() -> None:
    engine = RegistrationHarmonizationEngine()
    mask = brain_mask()
    selected = consensus_label_map(mask)
    second = selected.copy()
    third = selected.copy()
    fourth = selected.copy()
    coordinate = (8, 8, 8)
    selected[coordinate] = 1
    second[coordinate] = 2
    third[coordinate] = 2
    fourth[coordinate] = 2

    assessment = engine.assess_registration_uncertainty(
        candidate_labels=(selected, second, third, fourth),
        candidate_names=("selected", "second", "third", "fourth"),
        selected_candidate_name="selected",
        subject_mask=mask,
    )

    assert assessment.consensus_labels[coordinate] == 2
    assert assessment.voxel_agreement[coordinate] == pytest.approx(0.25)


def test_registration_uncertainty_releases_only_a_locally_stable_region_core() -> None:
    engine = RegistrationHarmonizationEngine()
    mask = brain_mask()
    selected = consensus_label_map(mask)
    second = selected.copy()
    third = selected.copy()
    unstable = np.zeros(mask.shape, dtype=bool)
    unstable[7:13, 7:13, 7:13] = True
    stable_part = np.zeros(mask.shape, dtype=bool)
    stable_part[7:9, 7:13, 7:13] = True
    second[unstable & ~stable_part] = 1
    third[unstable & ~stable_part] = 3

    assessment = engine.assess_registration_uncertainty(
        candidate_labels=(selected, second, third),
        candidate_names=("selected", "second", "third"),
        selected_candidate_name="selected",
        subject_mask=mask,
    )

    region = next(item for item in assessment.regions if item.region_id == 2)
    assert region.released
    assert not region.region_confidence_qualified
    assert region.confidence == "low"
    assert np.count_nonzero(assessment.consensus_labels == 2) == np.count_nonzero(
        stable_part
    )
    assert assessment.accepted


def test_registration_uncertainty_requires_three_approved_candidates() -> None:
    engine = RegistrationHarmonizationEngine()
    mask = brain_mask()
    labels = consensus_label_map(mask)

    assessment = engine.assess_registration_uncertainty(
        candidate_labels=(labels, labels.copy()),
        candidate_names=("selected", "second"),
        selected_candidate_name="selected",
        subject_mask=mask,
    )

    assert not assessment.accepted
    assert any("at least 3" in reason for reason in assessment.reasons)
