from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.services import ApplicationServices, AtlasState


def make_settings(tmp_path: Path) -> Settings:
    return Settings(
        database_path=tmp_path / "brain_atlas.sqlite3",
        uploads_root=tmp_path / "uploads",
        results_root=tmp_path / "results",
        max_upload_bytes=1024 * 1024,
        cors_origins=(),
        multi_atlas_root=tmp_path / "ma_atlas",
        ma_nitrc_regions_csv_path=tmp_path / "atlas" / "ma_nitrc_regions.csv",
        single_atlas_reference_path=tmp_path / "atlas" / "extended" / "reference_mri.nii.gz",
        single_atlas_labels_path=tmp_path / "atlas" / "extended" / "extended_labels.nii.gz",
        single_atlas_regions_csv_path=tmp_path / "atlas" / "extended" / "regions.csv",
    )


def create_case(
    services: ApplicationServices,
    *,
    status: str = "Validated",
    user_id: str | None = None,
) -> None:
    with services.repository() as repository:
        repository.create_uploaded_case(
            case_id="case123",
            user_id=user_id,
            original_filename="mouse.nii.gz",
            stored_file_path="C:/private/storage/mouse.nii.gz",
            brain_mask_filename="mask.nii.gz",
            brain_mask_file_path="C:/private/storage/mask.nii.gz",
            uploaded_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
            status="Uploaded",
        )
        repository.update_case_status(
            case_id="case123",
            status=status,
            job_type="validation",
        )


def persist_locked_reference(services: ApplicationServices) -> None:
    with services.repository() as repository:
        repository.upsert_atlas_reference(
            reference={
                "reference_id": "gubra@3-working-100um",
                "atlas_name": "perens_stereotaxic_mri_mouse_25um",
                "atlas_version": "3.0",
                "atlas_orientation": "asr",
                "citation": "Perens et al. 2023",
                "source_resolution_um": [25.0, 25.0, 25.0],
                "working_resolution_um": [100.0, 100.0, 100.0],
                "shape": [154, 74, 114],
                "reference_path": "reference.npy",
                "annotation_path": "annotation.npy",
                "hemispheres_path": "hemispheres.npy",
                "terminology_path": "terminology.csv",
                "region_count": 840,
                "annotation_label_count": 840,
                "fingerprint_sha256": "f" * 64,
            }
        )


def make_nifti_bytes(
    tmp_path: Path,
    name: str,
    values: np.ndarray,
    affine: np.ndarray | None = None,
) -> bytes:
    path = tmp_path / name
    matrix = np.eye(4, dtype=np.float64) if affine is None else affine
    image = nib.Nifti1Image(values, matrix)
    image.set_qform(matrix, code=1)
    image.set_sform(matrix, code=1)
    nib.save(image, path)
    return path.read_bytes()


def save_nifti_file(path: Path, values: np.ndarray) -> Path:
    affine = np.eye(4, dtype=np.float64)
    image = nib.Nifti1Image(values, affine)
    image.set_qform(affine, code=1)
    image.set_sform(affine, code=1)
    nib.save(image, path)
    return path


def test_health_stays_available_when_atlas_is_missing(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    services = ApplicationServices(settings)

    with TestClient(create_app(settings=settings, services=services)) as client:
        health_response = client.get("/health")
        ready_response = client.get("/ready")

    assert health_response.status_code == 200
    assert health_response.json() == {"status": "ok"}
    assert ready_response.status_code == 503
    assert ready_response.json()["ready"] is False
    assert "does not exist" in ready_response.json()["atlas"]["error"]


def test_case_response_does_not_expose_server_file_paths(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    services = ApplicationServices(settings)
    create_case(services)

    with TestClient(create_app(settings=settings, services=services)) as client:
        response = client.get("/api/v1/cases/case123")

    assert response.status_code == 200
    payload = response.json()
    assert payload["case_id"] == "case123"
    assert "uploaded_file_path" not in payload
    assert "C:/private/storage/mouse.nii.gz" not in response.text


def test_case_list_returns_previous_cases_without_file_paths(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    services = ApplicationServices(settings)
    with services.repository() as repository:
        user = repository.create_user_account(
            name="Case Owner",
            email="case-owner@example.com",
            password="strong-password",
        )
    create_case(services, user_id=user["user_id"])

    with TestClient(create_app(settings=settings, services=services)) as client:
        missing_scope_response = client.get("/api/v1/cases")
        response = client.get(f"/api/v1/cases?user_id={user['user_id']}")

    assert missing_scope_response.status_code == 422
    assert response.status_code == 200
    payload = response.json()
    assert payload["items"][0]["case_id"] == "case123"
    assert payload["items"][0]["case_name"] == "mouse.nii.gz"
    assert "uploaded_file_path" not in payload["items"][0]
    assert "C:/private/storage/mouse.nii.gz" not in response.text


def test_case_artifact_download_returns_saved_result_file(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    services = ApplicationServices(settings)
    create_case(services)
    labels_path = tmp_path / "transformed_labels.nii.gz"
    labels_path.write_bytes(b"label-data")
    with services.repository() as repository:
        repository.save_transformed_labels_result(
            case_id="case123",
            transformed_labels_path=str(labels_path),
            status="Label Transformation Completed",
            transformation_summary={"labels": "ok"},
        )

    with TestClient(create_app(settings=settings, services=services)) as client:
        response = client.get("/api/v1/cases/case123/downloads/transformed_labels")

    assert response.status_code == 200
    assert response.content == b"label-data"
    assert response.headers["content-disposition"].startswith("attachment;")


def test_qc_slice_endpoint_returns_backend_rendered_png(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    services = ApplicationServices(settings)
    create_case(services)
    mri_values = np.zeros((8, 9, 6), dtype=np.float32)
    mri_values[2:6, 2:7, 1:5] = np.linspace(5, 100, 4 * 5 * 4, dtype=np.float32).reshape(4, 5, 4)
    label_values = np.zeros((8, 9, 6), dtype=np.uint16)
    label_values[2:5, 3:6, 2:4] = 1
    label_values[5:7, 3:6, 2:4] = 2
    mri_path = save_nifti_file(tmp_path / "preprocessed_mri.nii.gz", mri_values)
    labels_path = save_nifti_file(tmp_path / "transformed_labels.nii.gz", label_values)
    with services.repository() as repository:
        repository.save_preprocessed_result(
            case_id="case123",
            preprocessed_file_path=str(mri_path),
            status="Preprocessed",
            preprocessing_summary={"ok": True},
        )
        repository.save_transformed_labels_result(
            case_id="case123",
            transformed_labels_path=str(labels_path),
            status="Label Transformation Completed",
            transformation_summary={"ok": True},
        )

    with TestClient(create_app(settings=settings, services=services)) as client:
        response = client.get("/api/v1/cases/case123/viewer/qc-slices/coronal/4?label_opacity=0.24")

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.content.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(response.content) > 100


def test_positive_control_validation_endpoint_returns_public_score(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    services = ApplicationServices(settings)
    create_case(services)
    case_dir = settings.results_root / "case_case123"
    case_dir.mkdir(parents=True)
    (case_dir / "positive_control_score_summary.json").write_text(
        json.dumps(
            {
                "comparison": "labels vs ground truth",
                "prediction_path": "C:/private/prediction.nii.gz",
                "ground_truth_path": "C:/private/truth.nii.gz",
                "ground_truth_alignment": "direct_same_grid",
                "prediction_shape": [3, 4, 5],
                "ground_truth_shape": [3, 4, 5],
                "foreground_dice": 0.9,
                "mean_region_dice": 0.7,
                "weighted_mean_region_dice": 0.8,
                "voxel_accuracy_inside_ground_truth_foreground": 0.75,
                "per_region": {
                    "1": {"dice": 0.6, "predicted_voxels": 12, "ground_truth_voxels": 10},
                    "2": {"dice": 0.9, "predicted_voxels": 20, "ground_truth_voxels": 22},
                },
                "qc_image": "C:/private/qc.png",
            }
        ),
        encoding="utf-8",
    )

    with TestClient(create_app(settings=settings, services=services)) as client:
        response = client.get("/api/v1/cases/case123/validation/positive-control")

    assert response.status_code == 200
    payload = response.json()
    assert payload["foreground_dice"] == 0.9
    assert payload["region_count"] == 2
    assert payload["weakest_regions"][0]["region_id"] == 1
    assert payload["qc_image_available"] is True
    assert "prediction_path" not in payload
    assert "C:/private" not in response.text


def test_missing_case_returns_not_found(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    services = ApplicationServices(settings)

    with TestClient(create_app(settings=settings, services=services)) as client:
        response = client.get("/api/v1/cases/not-present")

    assert response.status_code == 404
    assert "does not exist" in response.json()["detail"]


def test_user_can_register_and_login_without_exposing_password_hash(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    services = ApplicationServices(settings)

    with TestClient(create_app(settings=settings, services=services)) as client:
        register_response = client.post(
            "/api/v1/auth/register",
            json={
                "name": "Research User",
                "email": "USER@example.com",
                "password": "strong-password",
            },
        )
        login_response = client.post(
            "/api/v1/auth/login",
            json={
                "email": "user@example.com",
                "password": "strong-password",
            },
        )

    assert register_response.status_code == 201
    assert register_response.json()["user"]["email"] == "user@example.com"
    assert "password" not in register_response.text
    assert "hash" not in register_response.text
    assert login_response.status_code == 200
    assert login_response.json()["user"]["user_id"] == register_response.json()["user"]["user_id"]


def test_login_rejects_wrong_password(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    services = ApplicationServices(settings)

    with TestClient(create_app(settings=settings, services=services)) as client:
        client.post(
            "/api/v1/auth/register",
            json={
                "name": "Research User",
                "email": "user@example.com",
                "password": "strong-password",
            },
        )
        response = client.post(
            "/api/v1/auth/login",
            json={
                "email": "user@example.com",
                "password": "wrong-password",
            },
        )

    assert response.status_code == 401
    assert response.json()["detail"] == "Email or password is incorrect"


def test_processing_requires_ready_atlas(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    services = ApplicationServices(settings)
    create_case(services)

    with TestClient(create_app(settings=settings, services=services)) as client:
        response = client.post("/api/v1/cases/case123/process", json={})

    assert response.status_code == 503
    assert response.json()["detail"] == "Ma/NITRC extended single-atlas reference is not ready"


def test_multi_atlas_processing_requires_ready_multi_atlas(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    services = ApplicationServices(settings)
    create_case(services)
    services.single_atlas = SimpleNamespace()
    services.multi_atlas = None
    services.atlas_state = AtlasState(loaded=True, name="test Ma/NITRC atlas")
    services.initialize = lambda: None

    with TestClient(create_app(settings=settings, services=services)) as client:
        response = client.post("/api/v1/cases/case123/process", json={"atlas_mode": "multi"})

    assert response.status_code == 503
    assert response.json()["detail"] == "Ma/NITRC 11-atlas reference package is not ready"


def test_processing_rejects_unknown_atlas_mode(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    services = ApplicationServices(settings)
    create_case(services)
    services.single_atlas = SimpleNamespace()
    services.atlas_state = AtlasState(loaded=True, name="test Ma/NITRC atlas")
    services.initialize = lambda: None

    with TestClient(create_app(settings=settings, services=services)) as client:
        response = client.post("/api/v1/cases/case123/process", json={"atlas_mode": "experimental"})

    assert response.status_code == 400
    assert response.json()["detail"] == "atlas_mode must be either 'single' or 'multi'"


def test_processing_requires_validated_case(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    services = ApplicationServices(settings)
    create_case(services, status="Validation Failed")
    services.single_atlas = SimpleNamespace()
    services.atlas_state = AtlasState(loaded=True, name="test Ma/NITRC atlas")
    services.initialize = lambda: None

    with TestClient(create_app(settings=settings, services=services)) as client:
        response = client.post("/api/v1/cases/case123/process", json={})

    assert response.status_code == 409
    assert "Validation Failed" in response.json()["detail"]


def test_upload_rejects_non_nifti_file(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    services = ApplicationServices(settings)

    with TestClient(create_app(settings=settings, services=services)) as client:
        response = client.post(
            "/api/v1/cases",
            data={
                "case_name": "bad upload",
                "strain": "C57BL/6J",
                "imaging_type": "T2-weighted MRI",
                "contrast_agent": "false",
                "skull_stripped": "true",
            },
            files={
                "mri_file": ("notes.txt", b"not a nifti", "text/plain"),
                "brain_mask_file": ("mask.nii.gz", b"mask", "application/gzip"),
            },
        )

    assert response.status_code == 422
    assert response.json()["detail"] == "Only .nii and .nii.gz files are accepted"


def test_case_package_upload_stores_mask_and_metadata_without_exposing_paths(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    services = ApplicationServices(settings)
    mri_bytes = make_nifti_bytes(
        tmp_path,
        "mouse.nii.gz",
        np.arange(512, dtype=np.float32).reshape(8, 8, 8),
    )
    mask_values = np.zeros((8, 8, 8), dtype=np.uint8)
    mask_values[2:6, 2:6, 2:6] = 1
    mask_bytes = make_nifti_bytes(tmp_path, "mask.nii.gz", mask_values)

    with TestClient(create_app(settings=settings, services=services)) as client:
        user_response = client.post(
            "/api/v1/auth/register",
            json={
                "name": "Research User",
                "email": "owner@example.com",
                "password": "strong-password",
            },
        )
        upload_response = client.post(
            "/api/v1/cases",
            data={
                "case_name": "mouse37 validation",
                "user_id": user_response.json()["user"]["user_id"],
                "strain": "C57BL/6J",
                "age_value": "3",
                "age_unit": "months",
                "sex": "female",
                "condition": "control",
                "imaging_type": "T2-weighted MRI",
                "contrast_agent": "false",
                "skull_stripped": "true",
            },
            files={
                "mri_file": ("mouse.nii.gz", mri_bytes, "application/gzip"),
                "brain_mask_file": ("mask.nii.gz", mask_bytes, "application/gzip"),
                "json_metadata_file": (
                    "metadata.json",
                    b'{"strain":"C57BL/6J","sequence":"T2"}',
                    "application/json",
                ),
            },
        )

        assert upload_response.status_code == 201
        payload = upload_response.json()
        orientation = payload["orientation_confirmation"]
        signature = orientation["proposal_signature"]
        orientation_response = client.get(
            f"/api/v1/cases/{payload['case_id']}/orientation"
        )
        preview_responses = [
            client.get(
                f"/api/v1/cases/{payload['case_id']}/orientation/previews/{plane}",
                params={"signature": signature},
            )
            for plane in ("axial", "coronal", "sagittal")
        ]
        confirm_response = client.post(
            f"/api/v1/cases/{payload['case_id']}/orientation/confirm",
            json={"proposal_signature": signature, "confirmed": True},
        )
        case_response = client.get(f"/api/v1/cases/{payload['case_id']}")

    assert payload["case_name"] == "mouse37 validation"
    assert payload["status"] == "Awaiting Orientation Confirmation"
    assert payload["validation"]["valid"] is True
    assert payload["mask"]["is_valid_mask"] is True
    assert payload["files"]["brain_mask"]["uploaded"] is True
    assert payload["json_metadata"]["valid"] is True
    assert orientation["status"] == "pending"
    assert orientation_response.status_code == 200
    assert all(response.status_code == 200 for response in preview_responses)
    assert all(response.headers["content-type"] == "image/png" for response in preview_responses)
    assert all(response.content.startswith(b"\x89PNG") for response in preview_responses)
    assert confirm_response.status_code == 200
    assert confirm_response.json()["status"] == "confirmed"

    assert case_response.status_code == 200
    case_payload = case_response.json()
    assert case_payload["case_name"] == "mouse37 validation"
    assert case_payload["mouse_metadata"]["strain"] == "C57BL/6J"
    assert case_payload["mask_metadata"]["is_valid_mask"] is True
    assert case_payload["status"] == "Validated"
    assert case_payload["orientation_confirmation"]["confirmed"] is True
    assert "brain_mask_file_path" not in case_response.text
    assert str(tmp_path) not in case_response.text


def test_case_upload_rejects_mask_from_different_physical_space(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    services = ApplicationServices(settings)
    mri_bytes = make_nifti_bytes(
        tmp_path,
        "mouse.nii.gz",
        np.arange(512, dtype=np.float32).reshape(8, 8, 8),
    )
    mask_values = np.zeros((8, 8, 8), dtype=np.uint8)
    mask_values[2:6, 2:6, 2:6] = 1
    shifted_affine = np.eye(4, dtype=np.float64)
    shifted_affine[0, 3] = 1.0
    mask_bytes = make_nifti_bytes(
        tmp_path,
        "shifted_mask.nii.gz",
        mask_values,
        shifted_affine,
    )

    with TestClient(create_app(settings=settings, services=services)) as client:
        response = client.post(
            "/api/v1/cases",
            data={
                "case_name": "shifted mask",
                "strain": "C57BL/6J",
                "imaging_type": "T2-weighted MRI",
                "contrast_agent": "false",
                "skull_stripped": "true",
            },
            files={
                "mri_file": ("mouse.nii.gz", mri_bytes, "application/gzip"),
                "brain_mask_file": (
                    "shifted_mask.nii.gz",
                    mask_bytes,
                    "application/gzip",
                ),
            },
        )

    assert response.status_code == 201
    payload = response.json()
    assert payload["status"] == "Validation Failed"
    assert payload["validation"]["valid"] is False
    assert payload["mask"]["affine_matches_mri"] is False
    assert any(
        "affine/physical space" in error for error in payload["validation"]["errors"]
    )


def test_validated_case_can_be_queued_for_processing(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    services = ApplicationServices(settings)
    create_case(services)
    services.single_atlas = SimpleNamespace()
    services.atlas_state = AtlasState(loaded=True, name="test Ma/NITRC atlas")
    services.initialize = lambda: None

    def finish_without_scientific_work(case_id: str, _request: object) -> None:
        services.release_case_from_processing(case_id)

    services.process_case = finish_without_scientific_work

    with TestClient(create_app(settings=settings, services=services)) as client:
        response = client.post("/api/v1/cases/case123/process", json={})

    assert response.status_code == 202
    assert response.json() == {"case_id": "case123", "status": "Processing Queued"}
    with services.repository() as repository:
        assert repository.get_case_status(case_id="case123").status == "Processing Queued"


def test_processing_requires_explicit_orientation_confirmation(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    services = ApplicationServices(settings)
    create_case(services)
    with services.repository() as repository:
        repository.save_orientation_proposal(
            case_id="case123",
            proposal={"signature": "a" * 64},
        )
    services.single_atlas = SimpleNamespace()
    services.initialize = lambda: None

    with TestClient(create_app(settings=settings, services=services)) as client:
        response = client.post("/api/v1/cases/case123/process", json={})

    assert response.status_code == 409
    assert "orientation must be confirmed" in response.json()["detail"].lower()


def test_initial_alignment_endpoint_queues_only_after_orientation_confirmation(
    tmp_path: Path,
) -> None:
    settings = make_settings(tmp_path)
    services = ApplicationServices(settings)
    create_case(services)
    persist_locked_reference(services)
    services.initialize = lambda: None
    services.locked_reference = SimpleNamespace(
        reference_id="gubra@3-working-100um",
        fingerprint_sha256="f" * 64,
    )
    fake_engine = SimpleNamespace(
        create_run_signature=lambda **_kwargs: "r" * 64,
    )
    services.initial_alignment_engine = lambda: fake_engine
    services.prepare_initial_alignment = (
        lambda case_id, _signature: services.release_case_from_processing(case_id)
    )

    with services.repository() as repository:
        repository.save_orientation_proposal(
            case_id="case123",
            proposal={"signature": "a" * 64},
        )

    with TestClient(create_app(settings=settings, services=services)) as client:
        blocked = client.post("/api/v1/cases/case123/initial-alignment")
        with services.repository() as repository:
            repository.save_orientation_confirmation(
                case_id="case123",
                proposal_signature="a" * 64,
                confirmed=True,
            )
        queued = client.post("/api/v1/cases/case123/initial-alignment")

    assert blocked.status_code == 409
    assert queued.status_code == 202
    assert queued.json()["run_signature"] == "r" * 64
    with services.repository() as repository:
        review = repository.get_initial_alignment_review(case_id="case123")
    assert review is not None
    assert review["status"] == "preparing"


def test_initial_alignment_review_hides_paths_and_accepts_selected_candidate(
    tmp_path: Path,
) -> None:
    settings = make_settings(tmp_path)
    services = ApplicationServices(settings)
    create_case(services)
    persist_locked_reference(services)
    services.initialize = lambda: None
    services.single_atlas = SimpleNamespace()
    signature = "a" * 64
    with services.repository() as repository:
        repository.save_orientation_proposal(
            case_id="case123",
            proposal={"signature": "o" * 64},
        )
        repository.save_orientation_confirmation(
            case_id="case123",
            proposal_signature="o" * 64,
            confirmed=True,
        )
        repository.start_initial_alignment_review(
            case_id="case123",
            run_signature=signature,
            reference_fingerprint="f" * 64,
        )
        repository.save_initial_alignment_result(
            case_id="case123",
            run_signature=signature,
            status="ready",
            candidates=[
                {
                    "name": "masked_cog_rigid",
                    "accepted": True,
                    "rank": 1,
                    "score": 0.9,
                    "overlap": {"dice": 0.84, "precision": 0.83, "recall": 0.85},
                    "geometry": {
                        "determinant": 1.0,
                        "condition_number": 1.1,
                        "contains_reflection": False,
                    },
                    "affine_path": "C:/private/affine.txt",
                    "registered_atlas_path": "C:/private/atlas.nii",
                    "transformed_atlas_mask_path": "C:/private/atlas_mask.nii",
                    "subject_mri_path": "C:/private/subject.nii",
                    "subject_mask_path": "C:/private/subject_mask.nii",
                    "artifact_sha256": {
                        "affine_path": "a" * 64,
                        "registered_atlas_path": "b" * 64,
                        "transformed_atlas_mask_path": "c" * 64,
                        "subject_mri_path": "d" * 64,
                        "subject_mask_path": "e" * 64,
                    },
                }
            ],
            harmonization={"resolution_tier": "high"},
            plan={"atlas_name": "perens_mri_mouse_100um"},
            output_directory="C:/private/alignment",
            report_path="C:/private/alignment/report.json",
        )

    services.locked_reference = SimpleNamespace(fingerprint_sha256="f" * 64)
    services.process_approved_initial_alignment = lambda *_args: services.release_case_from_processing(
        "case123"
    )

    with TestClient(create_app(settings=settings, services=services)) as client:
        review_response = client.get("/api/v1/cases/case123/initial-alignment")
        decision_response = client.post(
            "/api/v1/cases/case123/initial-alignment/decision",
            json={
                "run_signature": signature,
                "accepted": True,
                "candidate_name": "masked_cog_rigid",
            },
        )
        registration_response = client.post(
            "/api/v1/cases/case123/process",
            json={},
        )

    assert review_response.status_code == 200
    assert "C:/private" not in review_response.text
    assert "registered_atlas_path" not in review_response.text
    assert "artifact_sha256" not in review_response.text
    assert review_response.json()["artifact_integrity_signed"] is False
    assert decision_response.status_code == 200
    assert decision_response.json()["accepted"] is True
    assert decision_response.json()["selected_candidate_name"] == "masked_cog_rigid"
    assert decision_response.json()["artifact_integrity_signed"] is True
    assert registration_response.status_code == 202
    assert registration_response.json()["status"] == "Gubra Registration Queued"
