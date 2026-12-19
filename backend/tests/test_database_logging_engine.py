from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
import sqlite3

import pytest

from app.engines.atlas_loader_engine import AtlasRegionRecord
from app.engines.database_logging_engine import (
    CaseNotFoundError,
    DatabaseLoggingEngine,
    DatabaseLoggingError,
    DatabasePayloadTooLargeError,
    DuplicateCaseError,
    InitialAlignmentReviewError,
    OrientationConfirmationError,
)


def make_engine(tmp_path: Path, *, max_json_chars: int = 500_000) -> DatabaseLoggingEngine:
    return DatabaseLoggingEngine(database_path=tmp_path / "brain_atlas.sqlite", max_json_chars=max_json_chars)


def create_case(engine: DatabaseLoggingEngine, case_id: str = "case123") -> None:
    engine.create_uploaded_case(
        case_id=case_id,
        original_filename="mouse.nii.gz",
        stored_file_path=f"storage/uploads/case_{case_id}/original.nii.gz",
        brain_mask_filename="mask.nii.gz",
        brain_mask_file_path=f"storage/uploads/case_{case_id}/mask.nii.gz",
        uploaded_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        status="Uploaded",
    )


def locked_reference_payload() -> dict[str, object]:
    return {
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
        "region_count": 2,
        "annotation_label_count": 2,
        "fingerprint_sha256": "f" * 64,
    }


def gubra_regions() -> list[dict[str, object]]:
    return [
        {
            "ontology_identifier": 100,
            "annotation_value": 1,
            "name": "Root",
            "acronym": "RT",
            "parent_identifier": None,
            "root_identifier_path": "100",
            "color": "#ffffff",
            "present_in_annotation": True,
        },
        {
            "ontology_identifier": 101,
            "annotation_value": 2,
            "name": "Child",
            "acronym": "CH",
            "parent_identifier": 100,
            "root_identifier_path": "100/101",
            "color": "#00ff00",
            "present_in_annotation": True,
        },
    ]


def test_create_uploaded_case_stores_initial_case_and_job(tmp_path: Path) -> None:
    engine = make_engine(tmp_path)
    create_case(engine)

    status = engine.get_case_status(case_id="case123")
    results = engine.get_case_results(case_id="case123")
    jobs = engine.list_processing_jobs(case_id="case123")

    assert status.status == "Uploaded"
    assert results["original_filename"] == "mouse.nii.gz"
    assert results["uploaded_file_path"] == "storage/uploads/case_case123/original.nii.gz"
    assert results["metadata"] is None
    assert jobs[0]["job_type"] == "upload"
    assert jobs[0]["status"] == "Uploaded"


def test_create_uploaded_case_rejects_duplicate_case_id(tmp_path: Path) -> None:
    engine = make_engine(tmp_path)
    create_case(engine)

    with pytest.raises(DuplicateCaseError):
        create_case(engine)


def test_list_cases_filters_by_user_and_hides_paths(tmp_path: Path) -> None:
    engine = make_engine(tmp_path)
    user = engine.create_user_account(
        name="Scientist One",
        email="scientist-one@example.com",
        password="strong-password",
    )
    other_user = engine.create_user_account(
        name="Scientist Two",
        email="scientist-two@example.com",
        password="strong-password",
    )
    engine.create_uploaded_case(
        case_id="case-a",
        user_id=user["user_id"],
        case_name="Mouse A",
        original_filename="mouse-a.nii.gz",
        stored_file_path="C:/private/mouse-a.nii.gz",
        uploaded_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        status="Uploaded",
    )
    engine.create_uploaded_case(
        case_id="case-b",
        user_id=other_user["user_id"],
        case_name="Mouse B",
        original_filename="mouse-b.nii.gz",
        stored_file_path="C:/private/mouse-b.nii.gz",
        uploaded_at_utc=datetime(2026, 1, 2, tzinfo=UTC),
        status="Uploaded",
    )
    engine.create_uploaded_case(
        case_id="legacy-case",
        case_name="Legacy Mouse",
        original_filename="legacy.nii.gz",
        stored_file_path="C:/private/legacy.nii.gz",
        uploaded_at_utc=datetime(2025, 12, 31, tzinfo=UTC),
        status="Uploaded",
    )

    cases = engine.list_cases(user_id=user["user_id"])

    case_ids = {case["case_id"] for case in cases}
    assert case_ids == {"case-a"}
    assert "case-b" not in case_ids
    assert "legacy-case" not in case_ids
    assert all("uploaded_file_path" not in case for case in cases)
    assert all(case["artifacts"]["preprocessed_mri"] is False for case in cases)


def test_save_validation_report_updates_status_and_metadata(tmp_path: Path) -> None:
    engine = make_engine(tmp_path)
    create_case(engine)
    metadata_summary = {
        "dimensions": [160, 200, 120],
        "spacing": [0.032, 0.032, 0.032],
        "affine_matrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        "orientation": ["R", "A", "S"],
        "data_dtype": "float32",
    }

    engine.save_validation_report(
        case_id="case123",
        status="Validated",
        validation_report={"valid": True, "warnings": [], "errors": []},
        metadata_summary=metadata_summary,
    )

    results = engine.get_case_results(case_id="case123")
    jobs = engine.list_processing_jobs(case_id="case123")

    assert engine.get_case_status(case_id="case123").status == "Validated"
    assert results["metadata"]["dimensions"] == [160, 200, 120]
    assert results["validation_report"]["valid"] is True
    assert jobs[-1]["job_type"] == "validation"
    assert jobs[-1]["status"] == "Validated"


def test_orientation_proposal_requires_matching_user_decision(tmp_path: Path) -> None:
    engine = make_engine(tmp_path)
    create_case(engine)
    signature = "a" * 64

    engine.save_orientation_proposal(
        case_id="case123",
        proposal={
            "signature": signature,
            "detected_axis_codes": ["R", "A", "S"],
        },
    )

    pending = engine.get_orientation_confirmation(case_id="case123")
    assert pending is not None
    assert pending["status"] == "pending"
    assert engine.get_case_status(case_id="case123").status == (
        "Awaiting Orientation Confirmation"
    )

    with pytest.raises(OrientationConfirmationError, match="stale"):
        engine.save_orientation_confirmation(
            case_id="case123",
            proposal_signature="b" * 64,
            confirmed=True,
        )

    confirmed = engine.save_orientation_confirmation(
        case_id="case123",
        proposal_signature=signature,
        confirmed=True,
    )
    assert confirmed["confirmed"] is True
    assert confirmed["confirmed_at_utc"] is not None
    assert engine.get_case_status(case_id="case123").status == "Validated"


def test_replacing_orientation_proposal_invalidates_previous_confirmation(tmp_path: Path) -> None:
    engine = make_engine(tmp_path)
    create_case(engine)
    engine.save_orientation_proposal(
        case_id="case123",
        proposal={"signature": "a" * 64},
    )
    engine.save_orientation_confirmation(
        case_id="case123",
        proposal_signature="a" * 64,
        confirmed=True,
    )

    engine.save_orientation_proposal(
        case_id="case123",
        proposal={"signature": "b" * 64},
    )

    current = engine.get_orientation_confirmation(case_id="case123")
    assert current is not None
    assert current["confirmed"] is None
    assert current["status"] == "pending"


def test_initial_alignment_review_requires_signed_qc_approved_candidate(tmp_path: Path) -> None:
    engine = make_engine(tmp_path)
    create_case(engine)
    engine.upsert_atlas_reference(reference=locked_reference_payload())
    signature = "a" * 64
    candidate = {
        "name": "masked_cog_rigid",
        "accepted": True,
        "rank": 1,
        "score": 0.84,
        "overlap": {"dice": 0.81, "precision": 0.82, "recall": 0.80},
        "geometry": {
            "determinant": 1.0,
            "condition_number": 1.1,
            "contains_reflection": False,
        },
    }

    engine.start_initial_alignment_review(
        case_id="case123",
        run_signature=signature,
        reference_fingerprint="f" * 64,
    )
    assert engine.get_case_status(case_id="case123").status == (
        "Preparing Initial Alignment"
    )

    engine.save_initial_alignment_result(
        case_id="case123",
        run_signature=signature,
        status="ready",
        candidates=[candidate],
        harmonization={"allowed_detail_level": "macro_regions_only"},
        plan={"atlas_name": "perens_mri_mouse_100um"},
        output_directory="C:/private/alignment",
        report_path="C:/private/alignment/report.json",
    )
    assert engine.get_case_status(case_id="case123").status == (
        "Awaiting Initial Alignment Review"
    )

    with pytest.raises(InitialAlignmentReviewError, match="stale"):
        engine.save_initial_alignment_decision(
            case_id="case123",
            run_signature="b" * 64,
            accepted=True,
            candidate_name="masked_cog_rigid",
        )
    with pytest.raises(InitialAlignmentReviewError, match="not a QC-approved"):
        engine.save_initial_alignment_decision(
            case_id="case123",
            run_signature=signature,
            accepted=True,
            candidate_name="invented_candidate",
        )

    decision = engine.save_initial_alignment_decision(
        case_id="case123",
        run_signature=signature,
        accepted=True,
        candidate_name="masked_cog_rigid",
    )

    assert decision["status"] == "accepted"
    assert decision["selected_candidate_name"] == "masked_cog_rigid"
    run = engine.get_registration_run(run_id=decision["run_id"])
    assert run is not None
    file_ids = {
        item["file_role"]: item["file_id"]
        for item in engine.get_case_results(case_id="case123")["uploaded_files"]
    }
    assert run["mri_file_id"] == file_ids["MRI_NIFTI"]
    assert run["mask_file_id"] == file_ids["BRAIN_MASK"]
    assert engine.get_case_status(case_id="case123").status == (
        "Initial Alignment Approved"
    )


def test_initial_alignment_retries_preserve_separate_runs_and_reviews(
    tmp_path: Path,
) -> None:
    engine = make_engine(tmp_path)
    create_case(engine)
    engine.upsert_atlas_reference(reference=locked_reference_payload())
    signature = "a" * 64
    candidate = {"name": "centered_rigid", "accepted": True, "score": 0.75}

    first = engine.start_initial_alignment_review(
        case_id="case123",
        run_signature=signature,
        reference_fingerprint="f" * 64,
    )
    engine.save_initial_alignment_result(
        case_id="case123",
        run_signature=signature,
        status="ready",
        candidates=[candidate],
        harmonization={},
        plan={},
        output_directory="results/first",
        report_path="results/first/report.json",
    )
    engine.save_initial_alignment_decision(
        case_id="case123",
        run_signature=signature,
        accepted=False,
    )
    second = engine.start_initial_alignment_review(
        case_id="case123",
        run_signature=signature,
        reference_fingerprint="f" * 64,
    )

    assert second["run_id"] != first["run_id"]
    assert second["review_id"] != first["review_id"]
    assert [run["attempt_number"] for run in engine.list_registration_runs(
        case_id="case123"
    )] == [1, 2]
    stored_review_count = engine._connect().execute(
        "SELECT COUNT(*) AS count FROM initial_alignment_reviews"
    ).fetchone()["count"]
    assert stored_review_count == 2


def test_file_metadata_uses_uploaded_file_identity(tmp_path: Path) -> None:
    database_path = tmp_path / "brain_atlas.sqlite"
    engine = DatabaseLoggingEngine(database_path=database_path)
    create_case(engine)
    engine.save_validation_report(
        case_id="case123",
        status="Validated",
        validation_report={"valid": True},
        metadata_summary={
            "dimensions": [10, 11, 12],
            "spacing": [0.1, 0.1, 0.1],
            "affine_matrix": [],
            "orientation": ["R", "A", "S"],
        },
    )
    engine.save_mask_metadata(
        case_id="case123",
        mask_metadata={
            "is_binary": True,
            "shape_matches_mri": True,
            "spacing_matches_mri": True,
            "orientation_matches_mri": True,
            "affine_matches_mri": True,
            "foreground_fraction": 0.4,
            "is_valid_mask": True,
        },
    )
    engine.close()

    connection = sqlite3.connect(database_path)
    rows = connection.execute(
        """
        SELECT uploaded.file_role, uploaded.file_id, metadata.file_id
        FROM uploaded_files AS uploaded
        LEFT JOIN nifti_metadata AS metadata ON metadata.file_id = uploaded.file_id
        WHERE uploaded.case_id = 'case123' AND uploaded.file_role = 'MRI_NIFTI'
        UNION ALL
        SELECT uploaded.file_role, uploaded.file_id, metadata.file_id
        FROM uploaded_files AS uploaded
        LEFT JOIN mask_metadata AS metadata ON metadata.file_id = uploaded.file_id
        WHERE uploaded.case_id = 'case123' AND uploaded.file_role = 'BRAIN_MASK'
        ORDER BY file_role
        """
    ).fetchall()
    connection.close()

    assert len(rows) == 2
    assert all(uploaded_id == metadata_id for _, uploaded_id, metadata_id in rows)


def test_save_preprocessed_result_updates_viewer_mri_path(tmp_path: Path) -> None:
    engine = make_engine(tmp_path)
    create_case(engine)

    engine.save_preprocessed_result(
        case_id="case123",
        preprocessed_file_path="storage/results/case_case123/preprocessed_mri.nii.gz",
        status="Preprocessed",
        preprocessing_summary={"operations": ["reoriented_to_RAS"]},
    )

    viewer_paths = engine.get_viewer_file_paths(case_id="case123")
    results = engine.get_case_results(case_id="case123")

    assert viewer_paths["mri_file_path"] == "storage/results/case_case123/preprocessed_mri.nii.gz"
    assert results["preprocessing_summary"]["operations"] == ["reoriented_to_RAS"]
    assert engine.get_case_status(case_id="case123").status == "Preprocessed"


def test_update_case_status_records_pipeline_event(tmp_path: Path) -> None:
    engine = make_engine(tmp_path)
    create_case(engine)

    engine.update_case_status(
        case_id="case123",
        status="Preprocessing Failed",
        job_type="pipeline",
        message="SimpleITK could not read the image",
    )

    assert engine.get_case_status(case_id="case123").status == "Preprocessing Failed"
    assert engine.list_processing_jobs(case_id="case123")[-1]["message"] == (
        "SimpleITK could not read the image"
    )


def test_registration_status_and_result_are_saved(tmp_path: Path) -> None:
    engine = make_engine(tmp_path)
    create_case(engine)

    engine.update_registration_status(case_id="case123", status="Registering")
    engine.save_registration_result(
        case_id="case123",
        registered_mri_path="storage/results/case_case123/registered_mri.nii.gz",
        forward_transform_paths=["forward.mat"],
        inverse_transform_paths=["inverse.mat"],
        status="Registration Completed",
        registration_summary={"backend": "antspy"},
        similarity_metric=0.91,
    )

    results = engine.get_case_results(case_id="case123")
    jobs = engine.list_processing_jobs(case_id="case123")

    assert results["registered_mri_path"] == "storage/results/case_case123/registered_mri.nii.gz"
    assert results["forward_transform_paths"] == ["forward.mat"]
    assert results["inverse_transform_paths"] == ["inverse.mat"]
    assert results["registration_summary"]["backend"] == "antspy"
    assert results["similarity_metric"] == 0.91
    assert [job["status"] for job in jobs][-2:] == ["Registering", "Registration Completed"]


def test_label_transformation_result_exposes_region_and_viewer_paths(tmp_path: Path) -> None:
    engine = make_engine(tmp_path)
    create_case(engine)
    engine.save_transformed_labels_result(
        case_id="case123",
        transformed_labels_path="storage/results/case_case123/transformed_labels.nii.gz",
        status="Label Transformation Completed",
        transformation_summary={"interpolation": "nearestNeighbor"},
    )

    assert engine.get_transformed_labels_path(case_id="case123") == (
        "storage/results/case_case123/transformed_labels.nii.gz"
    )
    viewer_paths = engine.get_viewer_file_paths(case_id="case123")
    results = engine.get_case_results(case_id="case123")

    assert viewer_paths["transformed_labels_path"] == "storage/results/case_case123/transformed_labels.nii.gz"
    assert results["label_transformation_summary"]["interpolation"] == "nearestNeighbor"
    assert engine.get_case_status(case_id="case123").status == "Label Transformation Completed"


def test_regions_can_be_upserted_listed_and_loaded_by_id(tmp_path: Path) -> None:
    engine = make_engine(tmp_path)

    engine.upsert_regions(
        [
            AtlasRegionRecord(region_id=1, name="Cortex", acronym="CTX", parent="Cerebrum", color="#ff0000"),
            {"id": "2", "region_name": "Hippocampus", "abbr": "HPF", "parent_region": "Cerebrum"},
        ]
    )
    engine.upsert_regions([AtlasRegionRecord(region_id=1, name="Updated Cortex", acronym="CTX")])

    regions = engine.list_regions()
    region = engine.get_region_by_id(region_id=1)

    assert [record.region_id for record in regions] == [1, 2]
    assert region is not None
    assert region.name == "Updated Cortex"
    assert engine.get_region_by_id(region_id=999) is None


def test_regions_can_be_replaced_to_avoid_stale_atlas_ontology(tmp_path: Path) -> None:
    engine = make_engine(tmp_path)
    engine.upsert_regions(
        [
            AtlasRegionRecord(region_id=1, name="Previous atlas label"),
            AtlasRegionRecord(region_id=250, name="Previous-atlas-only label"),
        ]
    )

    engine.replace_regions(
        [
            AtlasRegionRecord(region_id=0, name="Background"),
            AtlasRegionRecord(region_id=1, name="Ma/NITRC label 1"),
        ]
    )

    regions = engine.list_regions()
    assert [(region.region_id, region.name) for region in regions] == [
        (0, "Background"),
        (1, "Ma/NITRC label 1"),
    ]
    assert engine.get_region_by_id(region_id=250) is None


def test_export_paths_are_saved(tmp_path: Path) -> None:
    engine = make_engine(tmp_path)
    create_case(engine)

    engine.save_export_paths(case_id="case123", export_paths={"csv": "storage/results/case_case123/report.csv"})

    assert engine.get_case_results(case_id="case123")["export_paths"] == {
        "csv": "storage/results/case_case123/report.csv"
    }


def test_missing_case_raises_clear_error(tmp_path: Path) -> None:
    engine = make_engine(tmp_path)

    with pytest.raises(CaseNotFoundError):
        engine.get_case_status(case_id="missing")

    with pytest.raises(CaseNotFoundError):
        engine.save_preprocessed_result(
            case_id="missing",
            preprocessed_file_path="preprocessed.nii.gz",
            status="Preprocessed",
            preprocessing_summary={},
        )


def test_rejects_unsafe_case_id(tmp_path: Path) -> None:
    engine = make_engine(tmp_path)

    with pytest.raises(DatabaseLoggingError):
        engine.create_uploaded_case(
            case_id="../case",
            original_filename="mouse.nii.gz",
            stored_file_path="storage/uploads/case/original.nii.gz",
            uploaded_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
            status="Uploaded",
        )


def test_rejects_missing_required_case_text(tmp_path: Path) -> None:
    engine = make_engine(tmp_path)

    with pytest.raises(DatabaseLoggingError):
        engine.create_uploaded_case(
            case_id="case123",
            original_filename=None,  # type: ignore[arg-type]
            stored_file_path="storage/uploads/case123/original.nii.gz",
            uploaded_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
            status="Uploaded",
        )


def test_rejects_large_json_payloads(tmp_path: Path) -> None:
    engine = make_engine(tmp_path, max_json_chars=20)
    create_case(engine)

    with pytest.raises(DatabasePayloadTooLargeError):
        engine.save_validation_report(
            case_id="case123",
            status="Validated",
            validation_report={"valid": True},
            metadata_summary={"dimensions": list(range(100))},
        )


def test_locked_atlas_and_hierarchy_are_persisted(tmp_path: Path) -> None:
    engine = make_engine(tmp_path)

    stored = engine.upsert_atlas_reference(reference=locked_reference_payload())
    engine.sync_atlas_regions(
        reference_id=stored["reference_id"],
        regions=gubra_regions(),
    )

    references = engine.list_atlas_references()
    regions = engine.list_atlas_regions(reference_id=stored["reference_id"])
    assert references[0]["fingerprint_sha256"] == "f" * 64
    assert references[0]["working_resolution_um"] == [100.0, 100.0, 100.0]
    assert [region["annotation_value"] for region in regions] == [1, 2]
    assert regions[1]["parent_region_key"] == regions[0]["atlas_region_key"]


def test_released_registration_run_publishes_qc_artifacts_and_regions(
    tmp_path: Path,
) -> None:
    engine = make_engine(tmp_path)
    create_case(engine)
    reference = engine.upsert_atlas_reference(reference=locked_reference_payload())
    engine.sync_atlas_regions(
        reference_id=reference["reference_id"],
        regions=gubra_regions(),
    )
    run = engine.create_registration_run(
        case_id="case123",
        reference_id=reference["reference_id"],
        route="approved_perens_gubra_affine_continuation",
        run_signature="r" * 64,
        continuation_signature="c" * 64,
        approved_affine_candidate="masked_center_affine",
        output_directory="results/run-1",
    )
    engine.replace_registration_candidates(
        run_id=run["run_id"],
        stage="deformable",
        candidates=[
            {
                "attempt_name": "masked_center_affine__adaptive_lncc",
                "variant_name": "adaptive_lncc",
                "score": 0.8,
                "status": "labels_approved",
                "assessment": {"reasons": []},
            }
        ],
    )
    report = {
        "status": "labels_approved",
        "final_registration": {
            "overlap": {
                "dice": 0.93,
                "jaccard": 0.87,
                "precision": 0.96,
                "recall": 0.90,
            },
            "gradient_magnitude_correlation": 0.52,
            "inverse_consistency": {"percentile_95_error_mm": 0.41},
            "deformation_plausibility": {
                "sd_log_jacobian": 0.06,
                "nonpositive_jacobian_fraction": 0.0,
            },
            "reasons": [],
        },
        "registration_uncertainty": {
            "selected_candidate_name": "masked_center_affine__adaptive_lncc",
            "ensemble_size": 3,
            "strict_majority_voxel_fraction": 0.89,
            "released_foreground_fraction": 0.87,
            "reasons": [],
            "regions": [
                {
                    "region_id": 2,
                    "raw_consensus_voxels": 100,
                    "released_voxels": 80,
                    "candidate_presence_count": 3,
                    "mean_vote_fraction": 0.9,
                    "strict_majority_coverage_fraction": 0.8,
                    "median_candidate_dice_to_consensus": 0.85,
                    "minimum_candidate_dice_to_consensus": 0.75,
                    "confidence": "high",
                    "released": True,
                    "region_confidence_qualified": True,
                    "reasons": [],
                }
            ],
        },
    }
    engine.save_registration_qc(
        run_id=run["run_id"],
        harmonization_report=report,
        labels_released=True,
    )
    engine.replace_case_region_results(
        run_id=run["run_id"],
        reference_id=reference["reference_id"],
        regions=report["registration_uncertainty"]["regions"],
        labels_released=True,
        voxel_volume_mm3=0.001,
    )
    engine.upsert_registration_artifact(
        run_id=run["run_id"],
        artifact_role="transformed_labels",
        file_path="results/labels.nii.gz",
        sha256="a" * 64,
        size_bytes=123,
        media_type="application/x-nifti",
        is_user_visible=True,
    )
    engine.finish_registration_run(
        run_id=run["run_id"],
        status="completed",
        labels_status="released",
        selected_deformable_candidate="masked_center_affine__adaptive_lncc",
    )
    engine.publish_registration_run(case_id="case123", run_id=run["run_id"])

    qc = engine.get_registration_qc(run_id=run["run_id"])
    candidates = engine.list_registration_candidates(run_id=run["run_id"])
    artifacts = engine.list_registration_artifacts(run_id=run["run_id"])
    region_results = engine.list_case_region_results(run_id=run["run_id"])
    case = engine.get_case_results(case_id="case123")
    assert qc is not None and qc["whole_brain_dice"] == pytest.approx(0.93)
    assert candidates[0]["accepted"] is True
    assert artifacts[0]["is_user_visible"] is True
    assert region_results[0]["volume_mm3"] == pytest.approx(0.08)
    assert region_results[0]["user_visible"] is True
    assert case["published_registration_run_id"] == run["run_id"]
    assert engine.list_processing_jobs(case_id="case123")[-1]["run_id"] == run["run_id"]


def test_withheld_registration_cannot_be_published(tmp_path: Path) -> None:
    engine = make_engine(tmp_path)
    create_case(engine)
    reference = engine.upsert_atlas_reference(reference=locked_reference_payload())
    run = engine.create_registration_run(
        case_id="case123",
        reference_id=reference["reference_id"],
        route="approved_perens_gubra_affine_continuation",
        run_signature="r" * 64,
        continuation_signature="c" * 64,
        approved_affine_candidate="masked_center_affine",
        output_directory="results/run-1",
    )
    engine.finish_registration_run(
        run_id=run["run_id"],
        status="withheld",
        labels_status="withheld",
        failure_reason="Candidate ensemble was insufficient",
    )

    with pytest.raises(DatabaseLoggingError, match="released"):
        engine.publish_registration_run(case_id="case123", run_id=run["run_id"])

    assert engine.get_case_results(case_id="case123")[
        "published_registration_run_id"
    ] is None


def test_database_can_be_reopened_from_disk(tmp_path: Path) -> None:
    database_path = tmp_path / "brain_atlas.sqlite"
    engine = DatabaseLoggingEngine(database_path=database_path)
    create_case(engine)
    engine.close()

    reopened = DatabaseLoggingEngine(database_path=database_path)

    assert reopened.get_case_status(case_id="case123").status == "Uploaded"
