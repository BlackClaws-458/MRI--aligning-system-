from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from app.engines.acquisition_harmonization_engine import AcquisitionHarmonizationEngine
from app.engines.brainglobe_registration_engine import (
    BrainGlobePlanningError,
    BrainGlobeRegistrationEngine,
    BrainGlobeRuntimeError,
    BrainGlobeRoutePlanner,
)
from app.engines.nifti_reader_engine import NiftiMetadataResult


def metadata(
    *,
    spacing: tuple[float, float, float] = (0.1, 0.1, 0.1),
    dimensions: tuple[int, int, int] = (128, 128, 128),
    orientation: tuple[str, str, str] = ("R", "A", "S"),
) -> NiftiMetadataResult:
    return NiftiMetadataResult(
        file_path="scan.nii.gz",
        file_name="scan.nii.gz",
        file_size_bytes=1,
        metadata={"voxel_units": "mm"},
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


def plan_for(source: NiftiMetadataResult):
    reference = metadata()
    harmonization = AcquisitionHarmonizationEngine().profile(
        source_metadata=source,
        reference_metadata=reference,
    )
    return BrainGlobeRoutePlanner().create_plan(
        source_metadata=source,
        harmonization=harmonization,
    )


def test_planner_selects_100um_ccfv3_for_100um_mri() -> None:
    plan = plan_for(metadata())

    assert plan.atlas_name == "allen_mouse_100um"
    assert plan.atlas_resolution_um == 100
    assert plan.native_atlas_resolution_um == 100
    assert plan.atlas_preparation == "native"
    assert plan.atlas_orientation == "asr"
    assert plan.source_orientation == "lpi"
    assert plan.working_orientation == "lpi"
    assert plan.source_effective_sampling_um == (100.0, 100.0, 100.0)
    assert plan.native_sampling_in_working_axes_um == (100.0, 100.0, 100.0)
    assert plan.working_voxel_sizes_um == (100.0, 100.0, 100.0)


def test_planner_tolerates_nifti_float_noise_at_100um() -> None:
    plan = plan_for(metadata(spacing=(0.10000000149, 0.10000000149, 0.10000000149)))

    assert plan.atlas_name == "allen_mouse_100um"
    assert not any("finer than the effective acquired resolution" in item for item in plan.warnings)


def test_planner_selects_coarsest_non_finer_ccfv3_grid() -> None:
    plan = plan_for(metadata(spacing=(0.04, 0.04, 0.04)))

    assert plan.atlas_name == "allen_mouse_50um"
    assert plan.atlas_resolution_um == 50


def test_planner_preserves_coarse_label_suppression() -> None:
    source = metadata(spacing=(0.1, 0.1, 0.4), dimensions=(128, 128, 35))
    plan = plan_for(source)

    assert plan.atlas_name == "allen_mouse_100um"
    assert plan.allowed_detail_level == "macro_regions_only"
    assert plan.source_thick_axis_index == 2
    assert plan.working_thick_axis_index == 2
    assert plan.native_sampling_in_working_axes_um == pytest.approx(
        (100.0, 100.0, 400.0)
    )
    assert any("will not restore missing anatomy" in warning for warning in plan.warnings)


def test_planner_reorders_native_sampling_into_prepared_axes() -> None:
    source = metadata(
        spacing=(0.4, 0.1, 0.1),
        dimensions=(35, 180, 180),
        orientation=("S", "R", "A"),
    )

    plan = plan_for(source)

    assert plan.source_orientation == "ilp"
    assert plan.native_sampling_in_working_axes_um == pytest.approx(
        (100.0, 100.0, 400.0)
    )
    assert plan.working_thick_axis_index == 2


def test_planner_refuses_harmonization_block() -> None:
    source = metadata(spacing=(0.1, 0.1, 0.8), dimensions=(128, 128, 12))
    harmonization = AcquisitionHarmonizationEngine().profile(
        source_metadata=source,
        reference_metadata=metadata(),
    )

    with pytest.raises(BrainGlobePlanningError):
        BrainGlobeRoutePlanner().create_plan(
            source_metadata=source,
            harmonization=harmonization,
        )


def test_planner_rejects_invalid_orientation_axes() -> None:
    source = metadata(orientation=("R", "L", "S"))
    harmonization = AcquisitionHarmonizationEngine().profile(
        source_metadata=source,
        reference_metadata=metadata(),
    )

    with pytest.raises(BrainGlobePlanningError):
        BrainGlobeRoutePlanner().create_plan(
            source_metadata=source,
            harmonization=harmonization,
        )


def test_command_pins_official_brainglobe_parameters(tmp_path: Path) -> None:
    executable = tmp_path / "brainreg.exe"
    executable.write_bytes(b"binary")
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "bg_config.conf").write_text("[default_dirs]\n", encoding="utf-8")
    engine = BrainGlobeRegistrationEngine(
        results_root=tmp_path / "results",
        brainreg_executable=executable,
        brainglobe_config_dir=config_dir,
    )

    command = engine.build_command(
        prepared_mri_path=tmp_path / "prepared.nii.gz",
        prepared_mask_path=tmp_path / "prepared_mask.nii.gz",
        output_directory=tmp_path / "brainreg-output",
        plan=plan_for(metadata()),
    )

    assert command[0] == str(executable)
    assert command[command.index("--atlas") + 1] == "allen_mouse_100um"
    assert command[command.index("--orientation") + 1] == "lpi"
    assert command[command.index("--bending-energy-weight") + 1] == "0.95"
    assert command[command.index("--histogram-n-bins-floating") + 1] == "128"
    assert command[-2:] == ["--save-original-orientation", "--debug"]


def test_planner_harmonizes_fine_mri_atlas_to_subject_supported_grid() -> None:
    source = metadata()
    harmonization = AcquisitionHarmonizationEngine().profile(
        source_metadata=source,
        reference_metadata=metadata(),
    )

    plan = BrainGlobeRoutePlanner().create_atlas_plan(
        source_metadata=source,
        harmonization=harmonization,
        atlas_name="dorr_mouse_mri_32um",
        native_atlas_resolution_um=32,
        working_resolution_um=100,
        atlas_modality="t2_weighted_mri",
    )

    assert plan.atlas_name == "dorr_mouse_mri_32um"
    assert plan.native_atlas_resolution_um == 32
    assert plan.atlas_resolution_um == 100
    assert plan.atlas_preparation == "resampled_to_working_resolution"
    assert plan.atlas_modality == "t2_weighted_mri"
    assert plan.preprocessing == "skip"
    assert any("nearest-neighbor" in warning for warning in plan.warnings)


def test_harmonized_atlas_command_uses_isolated_brainreg_core_runner(tmp_path: Path) -> None:
    executable = tmp_path / "Scripts" / "brainreg.exe"
    executable.parent.mkdir()
    executable.write_bytes(b"binary")
    python_executable = executable.parent / "python.exe"
    python_executable.write_bytes(b"binary")
    runner = tmp_path / "run_harmonized.py"
    runner.write_text("pass\n", encoding="utf-8")
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "bg_config.conf").write_text("[default_dirs]\n", encoding="utf-8")
    source = metadata()
    harmonization = AcquisitionHarmonizationEngine().profile(
        source_metadata=source,
        reference_metadata=metadata(),
    )
    plan = BrainGlobeRoutePlanner().create_atlas_plan(
        source_metadata=source,
        harmonization=harmonization,
        atlas_name="dorr_mouse_mri_32um",
        native_atlas_resolution_um=32,
        working_resolution_um=100,
        atlas_modality="t2_weighted_mri",
    )
    engine = BrainGlobeRegistrationEngine(
        results_root=tmp_path / "results",
        brainreg_executable=executable,
        brainglobe_config_dir=config_dir,
        python_executable=python_executable,
        harmonized_runner_script=runner,
        atlas_cache_root=tmp_path / "cache",
    )

    command = engine.build_command(
        prepared_mri_path=tmp_path / "prepared.nii.gz",
        prepared_mask_path=tmp_path / "prepared_mask.nii.gz",
        output_directory=tmp_path / "brainreg-output",
        plan=plan,
    )

    assert command[:2] == [str(python_executable), str(runner)]
    assert command[command.index("--atlas") + 1] == "dorr_mouse_mri_32um"
    assert command[command.index("--working-resolution-um") + 1] == "100"
    assert command[command.index("--cache-root") + 1] == str(tmp_path / "cache")
    assert command[command.index("--brain-mask") + 1] == str(
        tmp_path / "prepared_mask.nii.gz"
    )
    sampling_index = command.index("--native-sampling-um")
    assert command[sampling_index + 1 : sampling_index + 4] == ["100", "100", "100"]


def test_approved_affine_continuation_command_is_explicit_and_cache_locked(
    tmp_path: Path,
) -> None:
    executable = tmp_path / "Scripts" / "brainreg.exe"
    executable.parent.mkdir()
    executable.write_bytes(b"binary")
    python_executable = executable.parent / "python.exe"
    python_executable.write_bytes(b"binary")
    runner = tmp_path / "run_harmonized.py"
    runner.write_text("pass\n", encoding="utf-8")
    report = tmp_path / "initial-alignment" / "registration_harmonization.json"
    report.parent.mkdir()
    report.write_text("{}", encoding="utf-8")
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "bg_config.conf").write_text("[default_dirs]\n", encoding="utf-8")
    source = metadata()
    harmonization = AcquisitionHarmonizationEngine().profile(
        source_metadata=source,
        reference_metadata=metadata(),
    )
    plan = BrainGlobeRoutePlanner().create_atlas_plan(
        source_metadata=source,
        harmonization=harmonization,
        atlas_name="perens_stereotaxic_mri_mouse_25um",
        native_atlas_resolution_um=25,
        working_resolution_um=100,
        atlas_modality="mri",
    )
    engine = BrainGlobeRegistrationEngine(
        results_root=tmp_path / "results",
        brainreg_executable=executable,
        brainglobe_config_dir=config_dir,
        python_executable=python_executable,
        harmonized_runner_script=runner,
        atlas_cache_root=tmp_path / "cache",
    )

    command = engine.build_approved_continuation_command(
        prepared_mri_path=tmp_path / "prepared.nii.gz",
        prepared_mask_path=tmp_path / "prepared_mask.nii.gz",
        output_directory=tmp_path / "brainreg-output",
        plan=plan,
        approved_initial_alignment_report=report,
        approved_affine_candidate="masked_cog_affine",
    )

    assert command[command.index("--approved-initial-alignment-report") + 1] == str(
        report.resolve()
    )
    assert command[command.index("--approved-affine-candidate") + 1] == (
        "masked_cog_affine"
    )
    assert command[-1] == "--locked-cache-only"


def test_harmonized_command_preserves_thick_slice_sampling(tmp_path: Path) -> None:
    executable = tmp_path / "Scripts" / "brainreg.exe"
    executable.parent.mkdir()
    executable.write_bytes(b"binary")
    python_executable = executable.parent / "python.exe"
    python_executable.write_bytes(b"binary")
    runner = tmp_path / "run_harmonized.py"
    runner.write_text("pass\n", encoding="utf-8")
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "bg_config.conf").write_text("[default_dirs]\n", encoding="utf-8")
    source = metadata(spacing=(0.1, 0.1, 0.4), dimensions=(180, 180, 35))
    harmonization = AcquisitionHarmonizationEngine().profile(
        source_metadata=source,
        reference_metadata=metadata(),
    )
    plan = BrainGlobeRoutePlanner().create_atlas_plan(
        source_metadata=source,
        harmonization=harmonization,
        atlas_name="perens_stereotaxic_mri_mouse_25um",
        native_atlas_resolution_um=25,
        working_resolution_um=100,
        atlas_modality="mri",
    )
    engine = BrainGlobeRegistrationEngine(
        results_root=tmp_path / "results",
        brainreg_executable=executable,
        brainglobe_config_dir=config_dir,
        python_executable=python_executable,
        harmonized_runner_script=runner,
        atlas_cache_root=tmp_path / "cache",
    )

    command = engine.build_command(
        prepared_mri_path=tmp_path / "prepared.nii.gz",
        prepared_mask_path=tmp_path / "prepared_mask.nii.gz",
        output_directory=tmp_path / "brainreg-output",
        plan=plan,
    )

    sampling_index = command.index("--native-sampling-um")
    assert command[sampling_index + 1 : sampling_index + 4] == ["100", "100", "400"]


def test_prepares_binary_masked_canonical_working_volume(tmp_path: Path) -> None:
    affine = np.diag([0.2, 0.2, 0.2, 1.0])
    data = np.ones((8, 9, 10), dtype=np.float32)
    mask = np.zeros(data.shape, dtype=np.float32)
    mask[2:6, 2:7, 2:8] = 5.0
    source_path = tmp_path / "source.nii.gz"
    mask_path = tmp_path / "mask.nii.gz"
    source_image = nib.Nifti1Image(data, affine)
    source_image.set_qform(affine, code=2)
    source_image.set_sform(affine, code=2)
    mask_image = nib.Nifti1Image(mask, affine)
    mask_image.set_qform(affine, code=2)
    mask_image.set_sform(affine, code=2)
    nib.save(source_image, str(source_path))
    nib.save(mask_image, str(mask_path))

    executable = tmp_path / "brainreg.exe"
    executable.write_bytes(b"binary")
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "bg_config.conf").write_text("[default_dirs]\n", encoding="utf-8")
    engine = BrainGlobeRegistrationEngine(
        results_root=tmp_path / "results",
        brainreg_executable=executable,
        brainglobe_config_dir=config_dir,
    )
    output_mri = tmp_path / "prepared_mri.nii.gz"
    output_mask = tmp_path / "prepared_mask.nii.gz"

    orientation = engine._prepare_working_volume(
        source_path=source_path,
        mask_path=mask_path,
        output_mri_path=output_mri,
        output_mask_path=output_mask,
        spacing_mm=(0.1, 0.1, 0.1),
    )

    prepared_mri = nib.load(str(output_mri))
    prepared_mask = nib.load(str(output_mask))
    mask_values = np.asarray(prepared_mask.dataobj)
    assert orientation == "lpi"
    assert prepared_mri.header.get_zooms()[:3] == pytest.approx((0.1, 0.1, 0.1))
    assert prepared_mri.shape == prepared_mask.shape
    assert set(np.unique(mask_values)).issubset({0, 1})
    assert np.all(np.asarray(prepared_mri.dataobj)[mask_values == 0] == 0)


def test_restores_allen_ccfv3_stack_to_subject_orientation(tmp_path: Path) -> None:
    executable = tmp_path / "brainreg.exe"
    executable.write_bytes(b"binary")
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "bg_config.conf").write_text("[default_dirs]\n", encoding="utf-8")
    engine = BrainGlobeRegistrationEngine(
        results_root=tmp_path / "results",
        brainreg_executable=executable,
        brainglobe_config_dir=config_dir,
    )
    values = np.arange(2 * 3 * 4).reshape((2, 3, 4))

    restored = engine._map_stack_orientation(
        values,
        source_orientation="asr",
        target_orientation="lpi",
    )

    expected = np.flip(np.transpose(values, (2, 0, 1)), axis=(0, 1, 2))
    assert restored.shape == (4, 2, 3)
    assert np.array_equal(restored, expected)


def test_restores_orientation_corrected_stack_to_original_voxel_grid(
    tmp_path: Path,
) -> None:
    executable = tmp_path / "brainreg.exe"
    executable.write_bytes(b"binary")
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "bg_config.conf").write_text("[default_dirs]\n", encoding="utf-8")
    engine = BrainGlobeRegistrationEngine(
        results_root=tmp_path / "results",
        brainreg_executable=executable,
        brainglobe_config_dir=config_dir,
    )
    values = np.arange(5 * 3 * 4).reshape((5, 3, 4))

    restored = engine._map_stack_orientation(
        values,
        source_orientation="asr",
        target_orientation="lsp",
    )

    expected = np.flip(np.transpose(values, (2, 1, 0)), axis=(0, 2))
    assert restored.shape == (4, 3, 5)
    assert np.array_equal(restored, expected)


def test_reports_scientific_label_withholding_separately_from_runtime_failure(
    tmp_path: Path,
) -> None:
    executable = tmp_path / "brainreg.exe"
    executable.write_bytes(b"binary")
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "bg_config.conf").write_text("[default_dirs]\n", encoding="utf-8")
    engine = BrainGlobeRegistrationEngine(
        results_root=tmp_path / "results",
        brainreg_executable=executable,
        brainglobe_config_dir=config_dir,
    )
    report_path = tmp_path / "registration_harmonization.json"
    report_path.write_text(
        json.dumps(
            {
                "status": "labels_withheld",
                "final_registration": None,
                "deformable_attempts": [
                    {
                        "assessment": {
                            "reasons": ["Internal structural-edge correlation is too low"]
                        }
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    message = engine._harmonization_qc_failure(report_path)

    assert message is not None
    assert "scientific QC withheld atlas labels" in message
    assert "structural-edge" in message


def test_reports_uncertainty_label_withholding_as_scientific_qc(
    tmp_path: Path,
) -> None:
    executable = tmp_path / "brainreg.exe"
    executable.write_bytes(b"binary")
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "bg_config.conf").write_text("[default_dirs]\n", encoding="utf-8")
    engine = BrainGlobeRegistrationEngine(
        results_root=tmp_path / "results",
        brainreg_executable=executable,
        brainglobe_config_dir=config_dir,
    )
    report_path = tmp_path / "registration_harmonization.json"
    report_path.write_text(
        json.dumps(
            {
                "status": "labels_withheld_uncertainty",
                "registration_uncertainty": {
                    "accepted": False,
                    "reasons": [
                        "Only 2 fully QC-approved candidates are available; at least 3 are required"
                    ],
                },
            }
        ),
        encoding="utf-8",
    )

    message = engine._harmonization_qc_failure(report_path)

    assert message is not None
    assert "scientific QC withheld atlas labels" in message
    assert "at least 3 are required" in message


def test_reads_only_proper_rotation_selected_by_orientation_verification(
    tmp_path: Path,
) -> None:
    executable = tmp_path / "brainreg.exe"
    executable.write_bytes(b"binary")
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "bg_config.conf").write_text("[default_dirs]\n", encoding="utf-8")
    engine = BrainGlobeRegistrationEngine(
        results_root=tmp_path / "results",
        brainreg_executable=executable,
        brainglobe_config_dir=config_dir,
    )
    report_path = tmp_path / "registration_harmonization.json"
    report_path.write_text(
        json.dumps(
            {
                "orientation_verification": {
                    "selected_orientation": "rsa",
                    "shortlisted_orientations": ["rsa", "lpi"],
                    "candidates": [
                        {
                            "orientation": "rsa",
                            "relative_determinant": 1,
                            "contains_reflection": False,
                        }
                    ],
                }
            }
        ),
        encoding="utf-8",
    )

    selected = engine._selected_subject_orientation(
        report_path=report_path,
        fallback_orientation="lpi",
    )

    assert selected == "rsa"


def test_rejects_reflected_orientation_from_registration_report(tmp_path: Path) -> None:
    executable = tmp_path / "brainreg.exe"
    executable.write_bytes(b"binary")
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "bg_config.conf").write_text("[default_dirs]\n", encoding="utf-8")
    engine = BrainGlobeRegistrationEngine(
        results_root=tmp_path / "results",
        brainreg_executable=executable,
        brainglobe_config_dir=config_dir,
    )
    report_path = tmp_path / "registration_harmonization.json"
    report_path.write_text(
        json.dumps(
            {
                "orientation_verification": {
                    "selected_orientation": "rpi",
                    "shortlisted_orientations": ["rpi", "lpi"],
                    "candidates": [
                        {
                            "orientation": "rpi",
                            "relative_determinant": -1,
                            "contains_reflection": True,
                        }
                    ],
                }
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(BrainGlobeRuntimeError, match="proper rotation"):
        engine._selected_subject_orientation(
            report_path=report_path,
            fallback_orientation="lpi",
        )

