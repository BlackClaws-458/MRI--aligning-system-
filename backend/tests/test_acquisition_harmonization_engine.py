from __future__ import annotations

from pathlib import Path

import pytest

from app.engines.acquisition_harmonization_engine import (
    COARSE_RESOLUTION_TIER,
    FINE_RESOLUTION_TIER,
    STANDARD_RESOLUTION_TIER,
    UNSUPPORTED_RESOLUTION_TIER,
    AcquisitionHarmonizationEngine,
    AcquisitionHarmonizationError,
    HarmonizationPolicy,
)
from app.engines.nifti_reader_engine import NiftiMetadataResult


def metadata(
    *,
    dimensions: tuple[int, int, int] = (128, 128, 128),
    spacing: tuple[float, float, float] = (0.1, 0.1, 0.1),
    orientation: tuple[str, str, str] = ("R", "A", "S"),
    voxel_units: str | None = "mm",
) -> NiftiMetadataResult:
    return NiftiMetadataResult(
        file_path=str(Path("scan.nii.gz")),
        file_name="scan.nii.gz",
        file_size_bytes=100,
        metadata={"voxel_units": voxel_units},
        dimensions=dimensions,
        spacing=spacing,
        affine_matrix=[
            [spacing[0], 0.0, 0.0, 0.0],
            [0.0, spacing[1], 0.0, 0.0],
            [0.0, 0.0, spacing[2], 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        orientation=orientation,
    )


def test_profiles_reference_like_scan_as_fine() -> None:
    result = AcquisitionHarmonizationEngine().profile(
        source_metadata=metadata(),
        reference_metadata=metadata(),
    )

    assert result.resolution_tier == FINE_RESOLUTION_TIER
    assert result.registration_allowed is True
    assert result.allowed_detail_level == "full"
    assert result.recommended_registration_recipe == "direct_syn_dense_affine"
    assert result.effective_resolution_ratio == pytest.approx(1.0)


def test_profiles_moderate_isotropic_resolution_as_standard() -> None:
    result = AcquisitionHarmonizationEngine().profile(
        source_metadata=metadata(dimensions=(64, 64, 64), spacing=(0.2, 0.2, 0.2)),
        reference_metadata=metadata(),
    )

    assert result.resolution_tier == STANDARD_RESOLUTION_TIER
    assert result.registration_allowed is True
    assert result.confidence == "medium"
    assert result.allowed_detail_level == "trusted_regions_only"


def test_profiles_thick_slice_scan_as_coarse_only() -> None:
    result = AcquisitionHarmonizationEngine().profile(
        source_metadata=metadata(dimensions=(128, 128, 35), spacing=(0.1, 0.1, 0.4)),
        reference_metadata=metadata(),
    )

    assert result.resolution_tier == COARSE_RESOLUTION_TIER
    assert result.registration_allowed is True
    assert result.allowed_detail_level == "macro_regions_only"
    assert result.recommended_registration_recipe == "direct_syn_dense_affine"
    assert result.anisotropy_ratio == pytest.approx(4.0)
    assert result.thick_axis_slices == 35


def test_blocks_scan_with_too_few_thick_axis_slices() -> None:
    result = AcquisitionHarmonizationEngine().profile(
        source_metadata=metadata(dimensions=(128, 128, 12), spacing=(0.1, 0.1, 0.4)),
        reference_metadata=metadata(),
    )

    assert result.resolution_tier == UNSUPPORTED_RESOLUTION_TIER
    assert result.registration_allowed is False
    assert result.recommended_registration_recipe is None


def test_json_slice_thickness_contributes_to_effective_resolution() -> None:
    result = AcquisitionHarmonizationEngine().profile(
        source_metadata=metadata(),
        reference_metadata=metadata(),
        acquisition_metadata={"Acquisition": {"SliceThickness": 0.6}},
    )

    assert result.slice_thickness_mm == pytest.approx(0.6)
    assert result.slice_thickness_source == "json_SliceThickness"
    assert result.effective_resolution_ratio == pytest.approx(6.0)
    assert result.resolution_tier == UNSUPPORTED_RESOLUTION_TIER


def test_invalid_json_slice_thickness_falls_back_with_warning() -> None:
    result = AcquisitionHarmonizationEngine().profile(
        source_metadata=metadata(),
        reference_metadata=metadata(),
        acquisition_metadata={"SliceThickness": "unknown"},
    )

    assert result.slice_thickness_source == "largest_nifti_spacing_proxy"
    assert any("invalid" in warning for warning in result.warnings)


def test_result_is_json_safe_and_records_ai_canonical_spacing() -> None:
    result = AcquisitionHarmonizationEngine().profile(
        source_metadata=metadata(),
        reference_metadata=metadata(spacing=(0.08, 0.08, 0.08)),
    ).to_dict()

    assert result["decision"]["ai_canonical_spacing_mm"] == [0.08, 0.08, 0.08]
    assert result["decision"]["ants_preprocessing_spacing_mm"] is None
    assert result["policy_status"] == "provisional_until_resolution_stratified_validation"


def test_converts_micron_spacing_to_millimeters_before_comparison() -> None:
    result = AcquisitionHarmonizationEngine().profile(
        source_metadata=metadata(spacing=(100.0, 100.0, 100.0), voxel_units="micron"),
        reference_metadata=metadata(),
    )

    assert result.source_spacing_mm == pytest.approx((0.1, 0.1, 0.1))
    assert result.source_voxel_units == "mm"
    assert result.resolution_tier == FINE_RESOLUTION_TIER


def test_warns_when_voxel_units_must_be_assumed() -> None:
    result = AcquisitionHarmonizationEngine().profile(
        source_metadata=metadata(voxel_units=None),
        reference_metadata=metadata(),
    )

    assert result.source_voxel_units == "assumed_mm"
    assert any("provisionally assumed" in warning for warning in result.warnings)


def test_rejects_unsupported_voxel_units() -> None:
    with pytest.raises(AcquisitionHarmonizationError):
        AcquisitionHarmonizationEngine().profile(
            source_metadata=metadata(voxel_units="inch"),
            reference_metadata=metadata(),
        )


def test_rejects_non_3d_source_geometry() -> None:
    source = metadata()
    invalid = NiftiMetadataResult(
        file_path=source.file_path,
        file_name=source.file_name,
        file_size_bytes=source.file_size_bytes,
        metadata=source.metadata,
        dimensions=(128, 128, 128, 2),
        spacing=(0.1, 0.1, 0.1, 1.0),
        affine_matrix=source.affine_matrix,
        orientation=source.orientation,
    )

    with pytest.raises(AcquisitionHarmonizationError):
        AcquisitionHarmonizationEngine().profile(
            source_metadata=invalid,
            reference_metadata=metadata(),
        )


def test_policy_rejects_non_monotonic_thresholds() -> None:
    with pytest.raises(ValueError):
        HarmonizationPolicy(
            fine_max_resolution_ratio=2.0,
            standard_max_resolution_ratio=1.5,
        )
