from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from app.engines.registration_engine import (
    REGISTERING_STATUS,
    REGISTRATION_COMPLETED_STATUS,
    REGISTRATION_FAILED_STATUS,
    InvalidRegistrationInputError,
    RegistrationBackendError,
    RegistrationDependencyError,
    RegistrationEngine,
    RegistrationOptions,
)


class FakeAntsImage:
    def __init__(self, name: str) -> None:
        self.name = name


class FakeAnts:
    def __init__(
        self,
        *,
        fail_stage: str | None = None,
        missing_transform: bool = False,
        missing_inverse_transform: bool = False,
        similarity_value: float | str | None = 0.42,
    ) -> None:
        self.fail_stage = fail_stage
        self.missing_transform = missing_transform
        self.missing_inverse_transform = missing_inverse_transform
        self.similarity_value = similarity_value
        self.read_paths: list[str] = []
        self.registration_calls: list[dict[str, Any]] = []
        self.written_paths: list[str] = []

    def image_read(self, path: str) -> FakeAntsImage:
        self.read_paths.append(path)
        return FakeAntsImage(Path(path).name)

    def registration(self, **kwargs: Any) -> dict[str, Any]:
        stage = kwargs["type_of_transform"]
        self.registration_calls.append(kwargs)
        if self.fail_stage == stage:
            raise RuntimeError(f"{stage} failed")

        output_prefix = Path(kwargs["outprefix"])
        forward_path = Path(f"{output_prefix}0GenericAffine.mat")
        inverse_path = Path(f"{output_prefix}0GenericInverse.mat")
        if not self.missing_transform:
            forward_path.write_text(f"{stage} forward", encoding="utf-8")
        if not self.missing_transform and not self.missing_inverse_transform:
            inverse_path.write_text(f"{stage} inverse", encoding="utf-8")

        return {
            "warpedmovout": FakeAntsImage(f"{stage}_warped"),
            "fwdtransforms": [str(forward_path)],
            "invtransforms": [] if self.missing_inverse_transform else [str(inverse_path)],
        }

    def image_write(self, image: FakeAntsImage, path: str) -> None:
        self.written_paths.append(path)
        Path(path).write_text(f"registered:{image.name}", encoding="utf-8")

    def image_similarity(self, fixed_image: FakeAntsImage, moving_image: FakeAntsImage, metric_type: str) -> Any:
        return self.similarity_value


class FakeRegistrationRepository:
    def __init__(self, *, fail_on_save: bool = False) -> None:
        self.fail_on_save = fail_on_save
        self.status_updates: list[dict[str, Any]] = []
        self.saved_results: list[dict[str, Any]] = []

    def update_registration_status(self, **update: Any) -> None:
        self.status_updates.append(update)

    def save_registration_result(self, **result: Any) -> None:
        if self.fail_on_save:
            raise RuntimeError("database unavailable")
        self.saved_results.append(result)


def make_nifti_file(tmp_path: Path, name: str) -> Path:
    path = tmp_path / name
    path.write_bytes(b"nifti")
    return path


def test_run_registration_runs_rigid_then_affine_and_saves_outputs(tmp_path: Path) -> None:
    moving_path = make_nifti_file(tmp_path, "preprocessed_mri.nii.gz")
    fixed_path = make_nifti_file(tmp_path, "reference_mri.nii.gz")
    fake_ants = FakeAnts()
    repository = FakeRegistrationRepository()
    engine = RegistrationEngine(
        results_root=tmp_path / "results",
        registration_repository=repository,
        antspy_module=fake_ants,
    )

    result = engine.run_registration(
        case_id="abc",
        preprocessed_mri_path=moving_path,
        reference_mri_path=fixed_path,
    )

    registered_path = Path(result.registered_mri_path)
    assert result.case_id == "abc"
    assert result.status == REGISTRATION_COMPLETED_STATUS
    assert result.backend == "antspy"
    assert result.stages == ["Rigid", "Affine"]
    assert result.similarity_metric == 0.42
    assert registered_path.name == "registered_mri.nii.gz"
    assert registered_path.read_text(encoding="utf-8") == "registered:Affine_warped"
    assert all(Path(path).exists() for path in result.forward_transform_paths)
    assert all(Path(path).exists() for path in result.inverse_transform_paths)
    assert [call["type_of_transform"] for call in fake_ants.registration_calls] == ["Rigid", "Affine"]
    assert fake_ants.registration_calls[1]["initial_transform"] == result.registration_summary["stage_outputs"][0][
        "forward_transform_paths"
    ]
    assert repository.status_updates[0]["status"] == REGISTERING_STATUS
    assert repository.saved_results[0]["status"] == REGISTRATION_COMPLETED_STATUS


def test_run_registration_can_include_deformable_stage(tmp_path: Path) -> None:
    moving_path = make_nifti_file(tmp_path, "preprocessed_mri.nii.gz")
    fixed_path = make_nifti_file(tmp_path, "reference_mri.nii.gz")
    fake_ants = FakeAnts()
    engine = RegistrationEngine(results_root=tmp_path / "results", antspy_module=fake_ants)

    result = engine.run_registration(
        case_id="abc",
        preprocessed_mri_path=moving_path,
        reference_mri_path=fixed_path,
        options=RegistrationOptions(include_deformable=True),
    )

    assert result.stages == ["Rigid", "Affine", "SyN"]
    assert [call["type_of_transform"] for call in fake_ants.registration_calls] == ["Rigid", "Affine", "SyN"]


def test_run_registration_can_use_direct_syn_dense_affine_recipe(tmp_path: Path) -> None:
    moving_path = make_nifti_file(tmp_path, "preprocessed_mri.nii.gz")
    fixed_path = make_nifti_file(tmp_path, "reference_mri.nii.gz")
    fake_ants = FakeAnts()
    engine = RegistrationEngine(results_root=tmp_path / "results", antspy_module=fake_ants)

    result = engine.run_registration(
        case_id="abc",
        preprocessed_mri_path=moving_path,
        reference_mri_path=fixed_path,
        options=RegistrationOptions(registration_recipe="direct_syn_dense_affine"),
    )

    assert result.stages == ["SyN"]
    assert len(fake_ants.registration_calls) == 1
    call = fake_ants.registration_calls[0]
    assert call["type_of_transform"] == "SyN"
    assert call["aff_metric"] == "mattes"
    assert call["aff_sampling"] == 64
    assert call["aff_random_sampling_rate"] == 0.75
    assert call["syn_metric"] == "mattes"
    assert call["syn_sampling"] == 32
    assert call["reg_iterations"] == (60, 30, 10)
    assert result.registration_summary["options"]["registration_recipe"] == "direct_syn_dense_affine"


def test_run_registration_can_use_coarse_regularized_recipe_and_records_profile(tmp_path: Path) -> None:
    moving_path = make_nifti_file(tmp_path, "preprocessed_mri.nii.gz")
    fixed_path = make_nifti_file(tmp_path, "reference_mri.nii.gz")
    fake_ants = FakeAnts()
    engine = RegistrationEngine(results_root=tmp_path / "results", antspy_module=fake_ants)
    profile = {
        "decision": {
            "resolution_tier": "coarse_only",
            "allowed_detail_level": "macro_regions_only",
        }
    }

    result = engine.run_registration(
        case_id="abc",
        preprocessed_mri_path=moving_path,
        reference_mri_path=fixed_path,
        options=RegistrationOptions(
            registration_recipe="coarse_regularized_syn",
            harmonization_profile=profile,
        ),
    )

    call = fake_ants.registration_calls[0]
    assert call["type_of_transform"] == "SyN"
    assert call["reg_iterations"] == (50, 25, 0)
    assert call["flow_sigma"] == 3
    assert call["total_sigma"] == 1
    assert call["smoothing_in_mm"] is True
    assert result.registration_summary["harmonization"] == profile


def test_run_registration_can_use_reference_and_moving_masks(tmp_path: Path) -> None:
    moving_path = make_nifti_file(tmp_path, "preprocessed_mri.nii.gz")
    fixed_path = make_nifti_file(tmp_path, "reference_mri.nii.gz")
    reference_mask_path = make_nifti_file(tmp_path, "atlas_labels.nii.gz")
    moving_mask_path = make_nifti_file(tmp_path, "brain_mask.nii.gz")
    fake_ants = FakeAnts()
    engine = RegistrationEngine(results_root=tmp_path / "results", antspy_module=fake_ants)

    result = engine.run_registration(
        case_id="abc",
        preprocessed_mri_path=moving_path,
        reference_mri_path=fixed_path,
        reference_mask_path=reference_mask_path,
        moving_mask_path=moving_mask_path,
    )

    first_call = fake_ants.registration_calls[0]
    assert first_call["mask"].name == "atlas_labels.nii.gz"
    assert first_call["moving_mask"].name == "brain_mask.nii.gz"
    assert first_call["mask_all_stages"] is True
    assert result.registration_summary["masks"] == {
        "used": True,
        "reference_mask_path": str(reference_mask_path),
        "moving_mask_path": str(moving_mask_path),
        "mask_all_stages": True,
    }


def test_run_registration_rejects_missing_moving_file(tmp_path: Path) -> None:
    fixed_path = make_nifti_file(tmp_path, "reference_mri.nii.gz")
    engine = RegistrationEngine(results_root=tmp_path / "results", antspy_module=FakeAnts())

    with pytest.raises(InvalidRegistrationInputError):
        engine.run_registration(
            case_id="abc",
            preprocessed_mri_path=tmp_path / "missing.nii.gz",
            reference_mri_path=fixed_path,
        )


def test_run_registration_rejects_unsupported_reference_extension(tmp_path: Path) -> None:
    moving_path = make_nifti_file(tmp_path, "preprocessed_mri.nii.gz")
    fixed_path = make_nifti_file(tmp_path, "reference_mri.zip")
    engine = RegistrationEngine(results_root=tmp_path / "results", antspy_module=FakeAnts())

    with pytest.raises(InvalidRegistrationInputError):
        engine.run_registration(
            case_id="abc",
            preprocessed_mri_path=moving_path,
            reference_mri_path=fixed_path,
        )


def test_run_registration_rejects_unsafe_case_id(tmp_path: Path) -> None:
    moving_path = make_nifti_file(tmp_path, "preprocessed_mri.nii.gz")
    fixed_path = make_nifti_file(tmp_path, "reference_mri.nii.gz")
    engine = RegistrationEngine(results_root=tmp_path / "results", antspy_module=FakeAnts())

    with pytest.raises(InvalidRegistrationInputError):
        engine.run_registration(
            case_id="../abc",
            preprocessed_mri_path=moving_path,
            reference_mri_path=fixed_path,
        )


def test_run_registration_rejects_empty_stage_names(tmp_path: Path) -> None:
    moving_path = make_nifti_file(tmp_path, "preprocessed_mri.nii.gz")
    fixed_path = make_nifti_file(tmp_path, "reference_mri.nii.gz")
    engine = RegistrationEngine(results_root=tmp_path / "results", antspy_module=FakeAnts())

    with pytest.raises(InvalidRegistrationInputError):
        engine.run_registration(
            case_id="abc",
            preprocessed_mri_path=moving_path,
            reference_mri_path=fixed_path,
            options=RegistrationOptions(affine_transform=""),
        )


def test_run_registration_rejects_unknown_recipe(tmp_path: Path) -> None:
    moving_path = make_nifti_file(tmp_path, "preprocessed_mri.nii.gz")
    fixed_path = make_nifti_file(tmp_path, "reference_mri.nii.gz")
    engine = RegistrationEngine(results_root=tmp_path / "results", antspy_module=FakeAnts())

    with pytest.raises(InvalidRegistrationInputError):
        engine.run_registration(
            case_id="abc",
            preprocessed_mri_path=moving_path,
            reference_mri_path=fixed_path,
            options=RegistrationOptions(registration_recipe="not_real"),
        )


def test_run_registration_reports_missing_antspy_dependency(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    moving_path = make_nifti_file(tmp_path, "preprocessed_mri.nii.gz")
    fixed_path = make_nifti_file(tmp_path, "reference_mri.nii.gz")

    def fake_import_module(module_name: str) -> object:
        raise ModuleNotFoundError(module_name)

    monkeypatch.setattr("app.engines.registration_engine.import_module", fake_import_module)
    engine = RegistrationEngine(results_root=tmp_path / "results")

    with pytest.raises(RegistrationDependencyError):
        engine.run_registration(
            case_id="abc",
            preprocessed_mri_path=moving_path,
            reference_mri_path=fixed_path,
        )


def test_run_registration_updates_failed_status_when_backend_fails(tmp_path: Path) -> None:
    moving_path = make_nifti_file(tmp_path, "preprocessed_mri.nii.gz")
    fixed_path = make_nifti_file(tmp_path, "reference_mri.nii.gz")
    repository = FakeRegistrationRepository()
    engine = RegistrationEngine(
        results_root=tmp_path / "results",
        registration_repository=repository,
        antspy_module=FakeAnts(fail_stage="Affine"),
    )

    with pytest.raises(RegistrationBackendError):
        engine.run_registration(
            case_id="abc",
            preprocessed_mri_path=moving_path,
            reference_mri_path=fixed_path,
        )

    assert repository.status_updates[0]["status"] == REGISTERING_STATUS
    assert repository.status_updates[-1]["status"] == REGISTRATION_FAILED_STATUS
    assert not (tmp_path / "results" / "case_abc" / "registered_mri.nii.gz").exists()
    transform_dir = tmp_path / "results" / "case_abc" / "transforms"
    assert not any(transform_dir.glob("*")) if transform_dir.exists() else True


def test_run_registration_rejects_missing_backend_transform_file(tmp_path: Path) -> None:
    moving_path = make_nifti_file(tmp_path, "preprocessed_mri.nii.gz")
    fixed_path = make_nifti_file(tmp_path, "reference_mri.nii.gz")
    engine = RegistrationEngine(
        results_root=tmp_path / "results",
        antspy_module=FakeAnts(missing_transform=True),
    )

    with pytest.raises(RegistrationBackendError):
        engine.run_registration(
            case_id="abc",
            preprocessed_mri_path=moving_path,
            reference_mri_path=fixed_path,
        )


def test_run_registration_requires_final_inverse_transforms(tmp_path: Path) -> None:
    moving_path = make_nifti_file(tmp_path, "preprocessed_mri.nii.gz")
    fixed_path = make_nifti_file(tmp_path, "reference_mri.nii.gz")
    engine = RegistrationEngine(
        results_root=tmp_path / "results",
        antspy_module=FakeAnts(missing_inverse_transform=True),
    )

    with pytest.raises(RegistrationBackendError):
        engine.run_registration(
            case_id="abc",
            preprocessed_mri_path=moving_path,
            reference_mri_path=fixed_path,
        )


def test_run_registration_cleans_outputs_when_repository_save_fails(tmp_path: Path) -> None:
    moving_path = make_nifti_file(tmp_path, "preprocessed_mri.nii.gz")
    fixed_path = make_nifti_file(tmp_path, "reference_mri.nii.gz")
    repository = FakeRegistrationRepository(fail_on_save=True)
    engine = RegistrationEngine(
        results_root=tmp_path / "results",
        registration_repository=repository,
        antspy_module=FakeAnts(),
    )

    with pytest.raises(RuntimeError):
        engine.run_registration(
            case_id="abc",
            preprocessed_mri_path=moving_path,
            reference_mri_path=fixed_path,
        )

    case_dir = tmp_path / "results" / "case_abc"
    assert not (case_dir / "registered_mri.nii.gz").exists()
    assert not any((case_dir / "transforms").glob("*")) if (case_dir / "transforms").exists() else True
