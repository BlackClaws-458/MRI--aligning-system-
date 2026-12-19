from __future__ import annotations

import json
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response

from app.api_models import (
    LoginUserRequest,
    InitialAlignmentDecisionRequest,
    OrientationConfirmationRequest,
    ProcessCaseRequest,
    RegisterUserRequest,
)
from app.config import Settings
from app.engines.atlas_loader_engine import AtlasLoaderError
from app.engines.coordinate_mapping_engine import CoordinateMappingEngine, CoordinateMappingError
from app.engines.database_logging_engine import (
    AuthenticationError,
    CaseNotFoundError,
    DatabaseLoggingError,
    DuplicateUserError,
    DuplicateCaseError,
    OrientationConfirmationError as OrientationDecisionError,
    InitialAlignmentReviewError as InitialAlignmentDecisionError,
)
from app.engines.file_upload_engine import FileUploadEngine, FileUploadError
from app.engines.label_transformation_engine import (
    LabelTransformationDependencyError,
    LabelTransformationError,
)
from app.engines.initial_alignment_review_engine import InitialAlignmentReviewError
from app.engines.metadata_validation_engine import MetadataValidationEngine, MetadataValidationError
from app.engines.mri_mask_compatibility_engine import (
    MriMaskCompatibilityEngine,
    MriMaskCompatibilityError,
)
from app.engines.nifti_reader_engine import (
    NiftiDependencyError,
    NiftiReaderEngine,
    NiftiReaderError,
)
from app.engines.nifti_content_validation_engine import (
    NiftiContentValidationEngine,
    NiftiContentValidationError,
)
from app.engines.orientation_confirmation_engine import (
    OrientationConfirmationEngine,
    OrientationConfirmationError as OrientationPreviewError,
)
from app.engines.preprocessing_engine import PreprocessingDependencyError, PreprocessingError
from app.engines.qc_slice_render_engine import (
    QCSliceRenderDependencyError,
    QCSliceRenderEngine,
    QCSliceRenderError,
)
from app.engines.region_lookup_engine import (
    RegionLookupDependencyError,
    RegionLookupEngine,
    RegionLookupError,
)
from app.engines.registration_engine import RegistrationDependencyError, RegistrationError
from app.engines.viewer_data_engine import (
    ViewerDataDependencyError,
    ViewerDataEngine,
    ViewerDataError,
)
from app.services import ApplicationServices


API_PREFIX = "/api/v1"
PROCESSABLE_STATUS = "Validated"
VALIDATION_FAILED_STATUS = "Validation Failed"


def _public_case(case: dict[str, Any]) -> dict[str, Any]:
    metadata = dict(case.get("metadata") or {})
    metadata.pop("file_path", None)

    registration_summary = dict(case.get("registration_summary") or {})
    registration_summary.pop("stage_outputs", None)

    label_summary = dict(case.get("label_transformation_summary") or {})
    for key in ("atlas_labels_path", "target_mri_path", "transform_paths", "transformed_labels_path"):
        label_summary.pop(key, None)

    return {
        "case_id": case["case_id"],
        "case_name": case.get("case_name"),
        "original_filename": case["original_filename"],
        "uploaded_files": case.get("uploaded_files") or [],
        "uploaded_at_utc": case["uploaded_at_utc"],
        "status": case["status"],
        "created_at_utc": case["created_at_utc"],
        "updated_at_utc": case["updated_at_utc"],
        "mouse_metadata": case.get("mouse_metadata"),
        "metadata": metadata or None,
        "mask_metadata": _public_mask_metadata(case.get("mask_metadata")),
        "json_metadata": case.get("json_metadata"),
        "validation_report": case.get("validation_report"),
        "orientation_confirmation": case.get("orientation_confirmation"),
        "initial_alignment_review": _public_initial_alignment_review(
            case.get("initial_alignment_review")
        ),
        "preprocessing_summary": case.get("preprocessing_summary"),
        "registration_summary": registration_summary or None,
        "label_transformation_summary": label_summary or None,
        "similarity_metric": case.get("similarity_metric"),
        "artifacts": {
            "preprocessed_mri": bool(case.get("preprocessed_mri_path")),
            "registered_mri": bool(case.get("registered_mri_path")),
            "transformed_labels": bool(case.get("transformed_labels_path")),
            "exports": sorted((case.get("export_paths") or {}).keys()),
        },
    }


def _public_case_summary(case: dict[str, Any]) -> dict[str, Any]:
    metadata = dict(case.get("metadata") or {})
    metadata.pop("file_path", None)
    return {
        "case_id": case["case_id"],
        "case_name": case.get("case_name"),
        "original_filename": case["original_filename"],
        "uploaded_at_utc": case["uploaded_at_utc"],
        "status": case["status"],
        "created_at_utc": case["created_at_utc"],
        "updated_at_utc": case["updated_at_utc"],
        "mouse_metadata": case.get("mouse_metadata"),
        "metadata": metadata or None,
        "artifacts": case.get("artifacts") or {
            "preprocessed_mri": False,
            "registered_mri": False,
            "transformed_labels": False,
            "exports": [],
        },
    }


def _public_mask_metadata(mask_metadata: dict[str, Any] | None) -> dict[str, Any] | None:
    if mask_metadata is None:
        return None
    public_metadata = dict(mask_metadata)
    public_metadata.pop("file_path", None)
    return public_metadata


def _candidate_artifacts_signed(candidate: dict[str, Any] | None) -> bool:
    if not isinstance(candidate, dict):
        return False
    required_artifacts = {
        "affine_path",
        "registered_atlas_path",
        "transformed_atlas_mask_path",
        "subject_mri_path",
        "subject_mask_path",
    }
    fingerprints = candidate.get("artifact_sha256")
    if not isinstance(fingerprints, dict) or not (
        required_artifacts <= set(fingerprints)
    ):
        return False
    return all(
        isinstance(fingerprints[key], str)
        and len(fingerprints[key]) == 64
        and all(character in "0123456789abcdefABCDEF" for character in fingerprints[key])
        for key in required_artifacts
    )


def _public_initial_alignment_review(
    review: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if review is None:
        return None
    selected_candidate = next(
        (
            candidate
            for candidate in review.get("candidates") or []
            if isinstance(candidate, dict)
            and candidate.get("name") == review.get("selected_candidate_name")
        ),
        None,
    )
    artifact_integrity_signed = _candidate_artifacts_signed(selected_candidate)
    public_candidates: list[dict[str, Any]] = []
    for candidate in review.get("candidates") or []:
        if not isinstance(candidate, dict):
            continue
        public_candidates.append(
            {
                key: value
                for key, value in candidate.items()
                if key
                not in {
                    "affine_path",
                    "registered_atlas_path",
                    "transformed_atlas_mask_path",
                    "subject_mri_path",
                    "subject_mask_path",
                    "artifact_sha256",
                }
            }
        )
    return {
        "run_signature": review.get("run_signature"),
        "reference_fingerprint": review.get("reference_fingerprint"),
        "status": review.get("status"),
        "candidates": public_candidates,
        "harmonization": review.get("harmonization") or {},
        "plan": review.get("plan") or {},
        "selected_candidate_name": review.get("selected_candidate_name"),
        "accepted": review.get("accepted"),
        "artifact_integrity_signed": artifact_integrity_signed,
        "failure_reason": review.get("failure_reason"),
        "prepared_at_utc": review.get("prepared_at_utc"),
        "decided_at_utc": review.get("decided_at_utc"),
        "updated_at_utc": review.get("updated_at_utc"),
    }


def _public_positive_control_summary(summary: dict[str, Any]) -> dict[str, Any]:
    per_region = summary.get("per_region") if isinstance(summary.get("per_region"), dict) else {}
    region_rows: list[dict[str, Any]] = []
    for raw_region_id, metrics in per_region.items():
        if not isinstance(metrics, dict):
            continue
        try:
            region_id = int(raw_region_id)
        except (TypeError, ValueError):
            continue
        region_rows.append(
            {
                "region_id": region_id,
                "dice": metrics.get("dice"),
                "predicted_voxels": metrics.get("predicted_voxels"),
                "ground_truth_voxels": metrics.get("ground_truth_voxels"),
            }
        )

    weakest_regions = sorted(
        (row for row in region_rows if row["dice"] is not None),
        key=lambda row: float(row["dice"]),
    )[:5]
    return {
        "comparison": summary.get("comparison"),
        "ground_truth_alignment": summary.get("ground_truth_alignment"),
        "prediction_shape": summary.get("prediction_shape"),
        "ground_truth_shape": summary.get("ground_truth_shape"),
        "max_abs_affine_difference_original": summary.get("max_abs_affine_difference_original"),
        "foreground_dice": summary.get("foreground_dice"),
        "mean_region_dice": summary.get("mean_region_dice"),
        "weighted_mean_region_dice": summary.get("weighted_mean_region_dice"),
        "voxel_accuracy_all_voxels": summary.get("voxel_accuracy_all_voxels"),
        "voxel_accuracy_inside_ground_truth_foreground": summary.get(
            "voxel_accuracy_inside_ground_truth_foreground"
        ),
        "region_count": len(region_rows),
        "per_region": sorted(region_rows, key=lambda row: row["region_id"]),
        "weakest_regions": weakest_regions,
        "qc_image_available": bool(summary.get("qc_image")),
    }


def _clean_optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _mouse_metadata_payload(
    *,
    strain: str,
    acquisition_context: str,
    age_value: int | None,
    age_unit: str | None,
    sex: str | None,
    condition: str | None,
    imaging_type: str,
    contrast_agent: bool,
    skull_stripped: bool,
) -> dict[str, Any]:
    return {
        "strain": strain.strip(),
        "acquisition_context": acquisition_context.strip(),
        "age_value": age_value,
        "age_unit": _clean_optional_text(age_unit),
        "sex": _clean_optional_text(sex),
        "condition": _clean_optional_text(condition),
        "imaging_type": imaging_type.strip(),
        "contrast_agent": bool(contrast_agent),
        "skull_stripped": bool(skull_stripped),
    }


def _parse_json_metadata(json_file_path: str | None) -> tuple[dict[str, Any] | list[Any] | None, list[str]]:
    if json_file_path is None:
        return None, []
    try:
        with open(json_file_path, encoding="utf-8") as input_file:
            return json.load(input_file), []
    except json.JSONDecodeError as exc:
        return None, [f"Optional JSON metadata is not valid JSON: {exc.msg}"]


def create_app(
    *,
    settings: Settings | None = None,
    services: ApplicationServices | None = None,
) -> FastAPI:
    active_settings = settings or Settings.from_environment()
    active_services = services or ApplicationServices(active_settings)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        active_services.initialize()
        application.state.services = active_services
        yield

    application = FastAPI(
        title="Mouse MRI Brain Atlas API",
        version="0.1.0",
        description=(
            "Upload, validate, register, annotate, inspect, and display mouse brain MRI NIfTI cases."
        ),
        lifespan=lifespan,
    )
    application.state.services = active_services

    if active_settings.cors_origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=list(active_settings.cors_origins),
            allow_credentials=True,
            allow_methods=["GET", "POST"],
            allow_headers=["*"],
        )

    async def case_not_found_handler(_request: Any, exc: CaseNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    async def duplicate_case_handler(_request: Any, exc: DuplicateCaseError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    async def duplicate_user_handler(_request: Any, exc: DuplicateUserError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    async def authentication_handler(_request: Any, exc: AuthenticationError) -> JSONResponse:
        return JSONResponse(status_code=401, content={"detail": str(exc)})

    async def dependency_handler(_request: Any, exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    async def engine_error_handler(_request: Any, exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    application.add_exception_handler(CaseNotFoundError, case_not_found_handler)
    application.add_exception_handler(DuplicateCaseError, duplicate_case_handler)
    application.add_exception_handler(DuplicateUserError, duplicate_user_handler)
    application.add_exception_handler(AuthenticationError, authentication_handler)
    for exception_type in (
        NiftiDependencyError,
        PreprocessingDependencyError,
        RegistrationDependencyError,
        LabelTransformationDependencyError,
        RegionLookupDependencyError,
        ViewerDataDependencyError,
        QCSliceRenderDependencyError,
    ):
        application.add_exception_handler(exception_type, dependency_handler)
    for exception_type in (
        FileUploadError,
        NiftiReaderError,
        MetadataValidationError,
        AtlasLoaderError,
        PreprocessingError,
        RegistrationError,
        LabelTransformationError,
        CoordinateMappingError,
        RegionLookupError,
        ViewerDataError,
        QCSliceRenderError,
        DatabaseLoggingError,
        NiftiContentValidationError,
        MriMaskCompatibilityError,
        OrientationPreviewError,
        InitialAlignmentReviewError,
    ):
        application.add_exception_handler(exception_type, engine_error_handler)

    @application.get("/health", tags=["system"])
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.get("/ready", tags=["system"])
    def readiness() -> JSONResponse:
        atlas_state = asdict(active_services.atlas_state)
        ready = active_services.atlas_state.loaded
        return JSONResponse(
            status_code=200 if ready else 503,
            content={"ready": ready, "atlas": atlas_state},
        )

    @application.get(f"{API_PREFIX}/atlas", tags=["atlas"])
    def atlas_status() -> dict[str, Any]:
        return asdict(active_services.atlas_state)

    @application.get(f"{API_PREFIX}/reference", tags=["reference"])
    def locked_reference_status() -> dict[str, Any]:
        """Report the immutable reference selected for the new registration route."""
        return asdict(active_services.locked_reference_state)

    @application.post(
        f"{API_PREFIX}/auth/register",
        status_code=status.HTTP_201_CREATED,
        tags=["auth"],
    )
    def register_user(request: RegisterUserRequest) -> dict[str, Any]:
        with active_services.repository() as repository:
            user = repository.create_user_account(
                name=request.name,
                email=request.email,
                password=request.password,
            )
        return {"user": user}

    @application.post(f"{API_PREFIX}/auth/login", tags=["auth"])
    def login_user(request: LoginUserRequest) -> dict[str, Any]:
        with active_services.repository() as repository:
            user = repository.authenticate_user(
                email=request.email,
                password=request.password,
            )
        return {"user": user}

    @application.get(f"{API_PREFIX}/cases", tags=["cases"])
    def list_cases(
        user_id: str = Query(..., min_length=1),
        limit: int = Query(100, ge=1, le=200),
    ) -> dict[str, Any]:
        with active_services.repository() as repository:
            items = repository.list_cases(user_id=user_id, limit=limit)
        return {"items": [_public_case_summary(case) for case in items]}

    @application.post(
        f"{API_PREFIX}/cases",
        status_code=status.HTTP_201_CREATED,
        tags=["cases"],
    )
    async def upload_case(
        case_name: str = Form(...),
        user_id: str | None = Form(None),
        strain: str = Form(...),
        acquisition_context: str = Form("in_vivo"),
        imaging_type: str = Form("T2-weighted MRI"),
        contrast_agent: bool = Form(False),
        skull_stripped: bool = Form(...),
        age_value: int | None = Form(None),
        age_unit: str | None = Form(None),
        sex: str | None = Form(None),
        condition: str | None = Form(None),
        mri_file: UploadFile = File(...),
        brain_mask_file: UploadFile = File(...),
        json_metadata_file: UploadFile | None = File(None),
    ) -> dict[str, Any]:
        mouse_metadata = _mouse_metadata_payload(
            strain=strain,
            acquisition_context=acquisition_context,
            age_value=age_value,
            age_unit=age_unit,
            sex=sex,
            condition=condition,
            imaging_type=imaging_type,
            contrast_agent=contrast_agent,
            skull_stripped=skull_stripped,
        )
        with active_services.repository() as repository:
            upload_engine = FileUploadEngine(
                uploads_root=active_settings.uploads_root,
                case_repository=repository,
                max_upload_bytes=active_settings.max_upload_bytes,
            )
            try:
                upload = await upload_engine.receive_case_package(
                    case_name=case_name,
                    user_id=user_id,
                    mri_file=mri_file,
                    brain_mask_file=brain_mask_file,
                    json_metadata_file=json_metadata_file,
                    mouse_metadata=mouse_metadata,
                )
                nifti_reader = NiftiReaderEngine()
                metadata = nifti_reader.read_metadata(upload.uploaded_file_path)
                mri_validation = MetadataValidationEngine(
                    content_validator=NiftiContentValidationEngine(),
                ).validate(metadata)

                mask_metadata = nifti_reader.read_metadata(upload.brain_mask_file_path)
                mask_validation = MriMaskCompatibilityEngine().validate(
                    mri_path=upload.uploaded_file_path,
                    mask_path=upload.brain_mask_file_path,
                    mri_metadata=metadata,
                    mask_metadata=mask_metadata,
                ).to_dict()
                repository.save_mask_metadata(
                    case_id=upload.case_id,
                    mask_metadata=mask_validation,
                )

                parsed_json_metadata, json_errors = _parse_json_metadata(upload.json_metadata_file_path)
                if upload.json_metadata_file_path is not None:
                    repository.save_json_metadata(
                        case_id=upload.case_id,
                        json_file_path=upload.json_metadata_file_path,
                        is_valid_json=not json_errors,
                        extracted_fields=parsed_json_metadata,
                    )

                errors = [*mri_validation.errors, *mask_validation["errors"], *json_errors]
                warnings = [*mri_validation.warnings, *mask_validation["warnings"]]
                valid = not errors
                validation_status = mri_validation.status if valid else VALIDATION_FAILED_STATUS
                repository.save_validation_report(
                    case_id=upload.case_id,
                    status=validation_status,
                    validation_report={
                        "valid": valid,
                        "errors": errors,
                        "warnings": warnings,
                        "mask": {
                            "valid": mask_validation["is_valid_mask"],
                            "errors": mask_validation["errors"],
                            "warnings": mask_validation["warnings"],
                        },
                        "json_metadata": {
                            "provided": upload.json_metadata_file_path is not None,
                            "valid": not json_errors,
                            "errors": json_errors,
                        },
                    },
                    metadata_summary=mri_validation.metadata_summary,
                )
                orientation_confirmation = None
                if valid:
                    orientation_proposal = OrientationConfirmationEngine().create_proposal(
                        mri_path=upload.uploaded_file_path,
                        mask_path=upload.brain_mask_file_path,
                    )
                    repository.save_orientation_proposal(
                        case_id=upload.case_id,
                        proposal=orientation_proposal.to_dict(),
                    )
                    orientation_confirmation = repository.get_orientation_confirmation(
                        case_id=upload.case_id
                    )
                    validation_status = "Awaiting Orientation Confirmation"
            except (NiftiReaderError, NiftiContentValidationError) as exc:
                if "upload" in locals():
                    repository.update_case_status(
                        case_id=upload.case_id,
                        status=VALIDATION_FAILED_STATUS,
                        job_type="validation",
                        message=str(exc),
                    )
                raise
            finally:
                await mri_file.close()
                await brain_mask_file.close()
                if json_metadata_file is not None:
                    await json_metadata_file.close()

        return {
            "case_id": upload.case_id,
            "case_name": upload.case_name,
            "original_filename": upload.original_filename,
            "files": {
                "mri": {
                    "filename": upload.original_filename,
                    "required": True,
                    "uploaded": True,
                },
                "brain_mask": {
                    "filename": upload.brain_mask_filename,
                    "required": True,
                    "uploaded": True,
                },
                "json_metadata": {
                    "filename": upload.json_metadata_filename,
                    "required": False,
                    "uploaded": upload.json_metadata_filename is not None,
                },
            },
            "mouse_metadata": upload.mouse_metadata,
            "uploaded_at_utc": upload.uploaded_at_utc.isoformat(),
            "status": validation_status,
            "validation": {
                "valid": valid,
                "errors": errors,
                "warnings": warnings,
            },
            "orientation_confirmation": orientation_confirmation,
            "mask": _public_mask_metadata(mask_validation),
            "json_metadata": {
                "provided": upload.json_metadata_file_path is not None,
                "valid": not json_errors,
                "errors": json_errors,
            },
        }

    @application.post(
        f"{API_PREFIX}/cases/{{case_id}}/process",
        status_code=status.HTTP_202_ACCEPTED,
        tags=["processing"],
    )
    def process_case(
        case_id: str,
        request: ProcessCaseRequest,
        background_tasks: BackgroundTasks,
    ) -> dict[str, str]:
        atlas_mode = request.atlas_mode.strip().casefold()
        if atlas_mode not in {"single", "multi"}:
            raise HTTPException(status_code=400, detail="atlas_mode must be either 'single' or 'multi'")

        with active_services.repository() as repository:
            case_status = repository.get_case_status(case_id=case_id)
            orientation_confirmation = repository.get_orientation_confirmation(case_id=case_id)
            initial_alignment = repository.get_initial_alignment_review(case_id=case_id)
        if orientation_confirmation is not None:
            if orientation_confirmation.get("confirmed") is not True:
                raise HTTPException(
                    status_code=409,
                    detail="The displayed MRI orientation must be confirmed before processing",
                )
            if not initial_alignment or initial_alignment.get("accepted") is not True:
                raise HTTPException(
                    status_code=409,
                    detail="A user-approved Gubra initial alignment is required before deformable registration",
                )
            if active_services.locked_reference is None:
                raise HTTPException(
                    status_code=503,
                    detail="Locked Perens/Gubra reference is not ready",
                )
            candidate_name = initial_alignment.get("selected_candidate_name")
            run_signature = initial_alignment.get("run_signature")
            if not candidate_name or not run_signature:
                raise HTTPException(
                    status_code=409,
                    detail="Approved initial-alignment evidence is incomplete",
                )
            selected_candidate = next(
                (
                    candidate
                    for candidate in initial_alignment.get("candidates") or []
                    if isinstance(candidate, dict)
                    and candidate.get("name") == candidate_name
                ),
                None,
            )
            if not _candidate_artifacts_signed(selected_candidate):
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "This approval predates artifact-integrity signing; rebuild and "
                        "approve the initial alignment before registration"
                    ),
                )
            if not active_services.reserve_case_for_processing(case_id):
                raise HTTPException(status_code=409, detail="Case is already being processed")
            try:
                with active_services.repository() as repository:
                    repository.update_case_status(
                        case_id=case_id,
                        status="Gubra Registration Queued",
                        job_type="gubra_registration",
                        message=f"Approved affine candidate: {candidate_name}",
                    )
                background_tasks.add_task(
                    active_services.process_approved_initial_alignment,
                    case_id,
                    str(run_signature),
                    str(candidate_name),
                )
            except Exception:
                active_services.release_case_from_processing(case_id)
                raise
            return {"case_id": case_id, "status": "Gubra Registration Queued"}
        if atlas_mode == "single" and active_services.single_atlas is None:
            raise HTTPException(status_code=503, detail="Ma/NITRC extended single-atlas reference is not ready")
        if atlas_mode == "multi" and active_services.multi_atlas is None:
            raise HTTPException(status_code=503, detail="Ma/NITRC 11-atlas reference package is not ready")
        if case_status.status != PROCESSABLE_STATUS:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Case must have status '{PROCESSABLE_STATUS}' before processing; "
                    f"current status is '{case_status.status}'"
                ),
            )
        if not active_services.reserve_case_for_processing(case_id):
            raise HTTPException(status_code=409, detail="Case is already being processed")

        try:
            with active_services.repository() as repository:
                repository.update_case_status(
                    case_id=case_id,
                    status="Processing Queued",
                    job_type="pipeline",
                )
            background_tasks.add_task(active_services.process_case, case_id, request)
        except Exception:
            active_services.release_case_from_processing(case_id)
            raise

        return {"case_id": case_id, "status": "Processing Queued"}

    @application.get(f"{API_PREFIX}/cases/{{case_id}}", tags=["cases"])
    def get_case(case_id: str) -> dict[str, Any]:
        with active_services.repository() as repository:
            case = repository.get_case_results(case_id=case_id)
            if (
                case.get("status") == PROCESSABLE_STATUS
                and case.get("orientation_confirmation") is None
                and (case.get("validation_report") or {}).get("valid") is True
                and case.get("brain_mask_file_path")
            ):
                proposal = OrientationConfirmationEngine().create_proposal(
                    mri_path=case["uploaded_file_path"],
                    mask_path=case["brain_mask_file_path"],
                )
                repository.save_orientation_proposal(
                    case_id=case_id,
                    proposal=proposal.to_dict(),
                )
                case = repository.get_case_results(case_id=case_id)
            return _public_case(case)

    @application.get(
        f"{API_PREFIX}/cases/{{case_id}}/orientation",
        tags=["orientation"],
    )
    def get_case_orientation(case_id: str) -> dict[str, Any]:
        with active_services.repository() as repository:
            orientation = repository.get_orientation_confirmation(case_id=case_id)
        if orientation is None:
            raise HTTPException(status_code=404, detail="Orientation proposal is not available")
        return orientation

    @application.get(
        f"{API_PREFIX}/cases/{{case_id}}/orientation/previews/{{plane}}",
        tags=["orientation"],
    )
    def get_orientation_preview(
        case_id: str,
        plane: str,
        signature: str = Query(..., min_length=64, max_length=64),
    ) -> Response:
        with active_services.repository() as repository:
            case = repository.get_case_results(case_id=case_id)
            orientation = case.get("orientation_confirmation")
        if orientation is None:
            raise HTTPException(status_code=404, detail="Orientation proposal is not available")
        if orientation.get("proposal_signature") != signature:
            raise HTTPException(status_code=409, detail="Orientation proposal is stale")
        rendered = OrientationConfirmationEngine().render_preview(
            mri_path=case["uploaded_file_path"],
            mask_path=case["brain_mask_file_path"],
            plane=plane,
            expected_signature=signature,
        )
        return Response(
            content=rendered.png_bytes,
            media_type="image/png",
            headers={"Cache-Control": "no-store"},
        )

    @application.post(
        f"{API_PREFIX}/cases/{{case_id}}/orientation/confirm",
        tags=["orientation"],
    )
    def confirm_case_orientation(
        case_id: str,
        request: OrientationConfirmationRequest,
    ) -> dict[str, Any]:
        with active_services.repository() as repository:
            case = repository.get_case_results(case_id=case_id)
            orientation = case.get("orientation_confirmation")
            if orientation is None:
                raise HTTPException(status_code=404, detail="Orientation proposal is not available")
            current_proposal = OrientationConfirmationEngine().create_proposal(
                mri_path=case["uploaded_file_path"],
                mask_path=case["brain_mask_file_path"],
            )
            stored_signature = orientation.get("proposal_signature")
            if current_proposal.signature != stored_signature:
                raise HTTPException(
                    status_code=409,
                    detail="MRI or mask changed after orientation review was prepared",
                )
            try:
                return repository.save_orientation_confirmation(
                    case_id=case_id,
                    proposal_signature=request.proposal_signature,
                    confirmed=request.confirmed,
                )
            except OrientationDecisionError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc

    @application.post(
        f"{API_PREFIX}/cases/{{case_id}}/initial-alignment",
        status_code=status.HTTP_202_ACCEPTED,
        tags=["initial-alignment"],
    )
    def prepare_initial_alignment(
        case_id: str,
        background_tasks: BackgroundTasks,
    ) -> dict[str, str]:
        if active_services.locked_reference is None:
            raise HTTPException(status_code=503, detail="Locked Perens/Gubra reference is not ready")
        with active_services.repository() as repository:
            case = repository.get_case_results(case_id=case_id)
            orientation = case.get("orientation_confirmation")
            existing = case.get("initial_alignment_review")
            if not orientation or orientation.get("confirmed") is not True:
                raise HTTPException(
                    status_code=409,
                    detail="MRI orientation must be confirmed before initial alignment",
                )
            if existing and existing.get("status") == "preparing":
                raise HTTPException(status_code=409, detail="Initial alignment is already running")
            if existing and existing.get("accepted") is True:
                selected_candidate = next(
                    (
                        candidate
                        for candidate in existing.get("candidates") or []
                        if isinstance(candidate, dict)
                        and candidate.get("name")
                        == existing.get("selected_candidate_name")
                    ),
                    None,
                )
                if _candidate_artifacts_signed(selected_candidate):
                    raise HTTPException(
                        status_code=409,
                        detail="Initial alignment is already approved",
                    )
            engine = active_services.initial_alignment_engine()
            run_signature = engine.create_run_signature(
                mri_path=case["uploaded_file_path"],
                mask_path=case["brain_mask_file_path"],
                orientation_signature=orientation["proposal_signature"],
            )
        if not active_services.reserve_case_for_processing(case_id):
            raise HTTPException(status_code=409, detail="Case is already being processed")
        try:
            with active_services.repository() as repository:
                repository.start_initial_alignment_review(
                    case_id=case_id,
                    run_signature=run_signature,
                    reference_fingerprint=active_services.locked_reference.fingerprint_sha256,
                )
            background_tasks.add_task(
                active_services.prepare_initial_alignment,
                case_id,
                run_signature,
            )
        except Exception:
            active_services.release_case_from_processing(case_id)
            raise
        return {
            "case_id": case_id,
            "status": "Preparing Initial Alignment",
            "run_signature": run_signature,
        }

    @application.get(
        f"{API_PREFIX}/cases/{{case_id}}/initial-alignment",
        tags=["initial-alignment"],
    )
    def get_initial_alignment(case_id: str) -> dict[str, Any]:
        with active_services.repository() as repository:
            review = repository.get_initial_alignment_review(case_id=case_id)
        if review is None:
            raise HTTPException(status_code=404, detail="Initial-alignment review is not available")
        public = _public_initial_alignment_review(review)
        if public is None:
            raise HTTPException(status_code=404, detail="Initial-alignment review is not available")
        return public

    @application.get(
        f"{API_PREFIX}/cases/{{case_id}}/initial-alignment/candidates/{{candidate_name}}/previews/{{plane}}",
        tags=["initial-alignment"],
    )
    def get_initial_alignment_preview(
        case_id: str,
        candidate_name: str,
        plane: str,
        signature: str = Query(..., min_length=64, max_length=64),
    ) -> Response:
        with active_services.repository() as repository:
            review = repository.get_initial_alignment_review(case_id=case_id)
        if review is None or review.get("status") not in {"ready", "accepted", "rejected"}:
            raise HTTPException(status_code=404, detail="Initial-alignment candidates are not ready")
        png = active_services.initial_alignment_engine().render_preview(
            alignment_record=review,
            candidate_name=candidate_name,
            plane=plane,
            expected_signature=signature,
        )
        return Response(
            content=png,
            media_type="image/png",
            headers={"Cache-Control": "no-store"},
        )

    @application.post(
        f"{API_PREFIX}/cases/{{case_id}}/initial-alignment/decision",
        tags=["initial-alignment"],
    )
    def decide_initial_alignment(
        case_id: str,
        request: InitialAlignmentDecisionRequest,
    ) -> dict[str, Any]:
        with active_services.repository() as repository:
            try:
                result = repository.save_initial_alignment_decision(
                    case_id=case_id,
                    run_signature=request.run_signature,
                    accepted=request.accepted,
                    candidate_name=request.candidate_name,
                )
            except InitialAlignmentDecisionError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
        public = _public_initial_alignment_review(result)
        if public is None:
            raise HTTPException(status_code=500, detail="Initial-alignment decision was not stored")
        return public

    @application.get(f"{API_PREFIX}/cases/{{case_id}}/downloads/{{artifact_name}}", tags=["cases"])
    def download_case_artifact(case_id: str, artifact_name: str) -> FileResponse:
        artifact_map = {
            "preprocessed_mri": ("preprocessed_mri_path", "preprocessed_mri.nii.gz"),
            "registered_mri": ("registered_mri_path", "registered_mri.nii.gz"),
            "transformed_labels": ("transformed_labels_path", "transformed_labels.nii.gz"),
        }
        if artifact_name not in artifact_map:
            raise HTTPException(status_code=404, detail="Unknown result artifact")

        result_key, filename = artifact_map[artifact_name]
        with active_services.repository() as repository:
            case = repository.get_case_results(case_id=case_id)
        artifact_path = case.get(result_key)
        if not artifact_path:
            raise HTTPException(status_code=404, detail="Result artifact is not available")

        path = Path(artifact_path)
        if not path.exists() or not path.is_file():
            raise HTTPException(status_code=404, detail="Result artifact file is missing")

        return FileResponse(path, filename=f"{case['case_name']}_{filename}")

    @application.get(f"{API_PREFIX}/cases/{{case_id}}/validation/positive-control", tags=["validation"])
    def get_positive_control_validation(case_id: str) -> dict[str, Any]:
        with active_services.repository() as repository:
            case = repository.get_case_results(case_id=case_id)
        score_path = active_settings.results_root / f"case_{case['case_id']}" / "positive_control_score_summary.json"
        if not score_path.exists() or not score_path.is_file():
            raise HTTPException(status_code=404, detail="Positive-control validation score is not available")

        try:
            with score_path.open(encoding="utf-8") as input_file:
                summary = json.load(input_file)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=422, detail="Positive-control validation score is not valid JSON") from exc
        if not isinstance(summary, dict):
            raise HTTPException(status_code=422, detail="Positive-control validation score has invalid format")
        return _public_positive_control_summary(summary)

    @application.get(f"{API_PREFIX}/cases/{{case_id}}/validation/positive-control/qc-image", tags=["validation"])
    def get_positive_control_qc_image(case_id: str) -> FileResponse:
        with active_services.repository() as repository:
            case = repository.get_case_results(case_id=case_id)
        qc_path = active_settings.results_root / f"case_{case['case_id']}" / "positive_control_label_comparison.png"
        if not qc_path.exists() or not qc_path.is_file():
            raise HTTPException(status_code=404, detail="Positive-control QC image is not available")
        return FileResponse(
            qc_path,
            media_type="image/png",
            filename=f"{case['case_name']}_positive_control_qc.png",
        )

    @application.get(f"{API_PREFIX}/cases/{{case_id}}/jobs", tags=["cases"])
    def get_case_jobs(case_id: str) -> list[dict[str, Any]]:
        with active_services.repository() as repository:
            return repository.list_processing_jobs(case_id=case_id)

    @application.get(
        f"{API_PREFIX}/cases/{{case_id}}/viewer/slices/{{plane}}/{{slice_index}}",
        tags=["viewer"],
    )
    def get_viewer_slice(case_id: str, plane: str, slice_index: int) -> dict[str, Any]:
        with active_services.repository() as repository:
            case = repository.get_case_results(case_id=case_id)
            regions = active_services.regions_for_case(
                case=case,
                repository=repository,
            )
            result = ViewerDataEngine(
                regions=regions,
                case_viewer_path_repository=repository,
            ).get_slice(case_id=case_id, plane=plane, slice_index=slice_index)
        payload = result.to_dict()
        payload.pop("mri_file_path", None)
        payload.pop("transformed_labels_path", None)
        return payload

    @application.get(
        f"{API_PREFIX}/cases/{{case_id}}/viewer/qc-slices/{{plane}}/{{slice_index}}",
        tags=["viewer"],
    )
    def get_viewer_qc_slice(
        case_id: str,
        plane: str,
        slice_index: int,
        labels: bool = Query(True),
        label_opacity: float = Query(0.24, ge=0.0, le=1.0),
    ) -> Response:
        with active_services.repository() as repository:
            case = repository.get_case_results(case_id=case_id)
            regions = active_services.regions_for_case(
                case=case,
                repository=repository,
            )
            result = QCSliceRenderEngine(
                regions=regions,
                case_viewer_path_repository=repository,
            ).render_slice(
                case_id=case_id,
                plane=plane,
                slice_index=slice_index,
                show_labels=labels,
                label_opacity=label_opacity,
            )
        return Response(
            content=result.png_bytes,
            media_type="image/png",
            headers={"Cache-Control": "no-store"},
        )

    @application.get(f"{API_PREFIX}/cases/{{case_id}}/region", tags=["regions"])
    def lookup_region(
        case_id: str,
        x: int = Query(...),
        y: int = Query(...),
        z: int = Query(...),
    ) -> dict[str, Any]:
        with active_services.repository() as repository:
            case = repository.get_case_results(case_id=case_id)
            regions = active_services.regions_for_case(
                case=case,
                repository=repository,
            )
            result = RegionLookupEngine(
                regions=regions,
                case_label_path_repository=repository,
            ).lookup_region(case_id=case_id, voxel_x=x, voxel_y=y, voxel_z=z)
        payload = result.to_dict()
        payload.pop("transformed_labels_path", None)
        return payload

    @application.get(f"{API_PREFIX}/cases/{{case_id}}/coordinates/voxel", tags=["coordinates"])
    def map_voxel_coordinate(
        case_id: str,
        x: int = Query(...),
        y: int = Query(...),
        z: int = Query(...),
        plane: str = Query("axial"),
    ) -> dict[str, Any]:
        with active_services.repository() as repository:
            paths = repository.get_viewer_file_paths(case_id=case_id)
        metadata = NiftiReaderEngine().read_metadata(str(paths["mri_file_path"]))
        return CoordinateMappingEngine().map_voxel_to_physical(
            image_metadata=metadata,
            voxel_x=x,
            voxel_y=y,
            voxel_z=z,
            plane=plane,
        ).to_dict()

    @application.get(f"{API_PREFIX}/cases/{{case_id}}/coordinates/physical", tags=["coordinates"])
    def map_physical_coordinate(
        case_id: str,
        x: float = Query(...),
        y: float = Query(...),
        z: float = Query(...),
        plane: str = Query("axial"),
    ) -> dict[str, Any]:
        with active_services.repository() as repository:
            paths = repository.get_viewer_file_paths(case_id=case_id)
        metadata = NiftiReaderEngine().read_metadata(str(paths["mri_file_path"]))
        return CoordinateMappingEngine().map_physical_to_voxel(
            image_metadata=metadata,
            physical_x=x,
            physical_y=y,
            physical_z=z,
            plane=plane,
        ).to_dict()

    @application.get(f"{API_PREFIX}/regions", tags=["regions"])
    def list_regions(
        case_id: str | None = Query(None),
        query: str | None = Query(None, min_length=1),
        offset: int = Query(0, ge=0),
        limit: int = Query(100, ge=1, le=1000),
    ) -> dict[str, Any]:
        with active_services.repository() as repository:
            if case_id is None:
                regions = repository.list_regions()
            else:
                case = repository.get_case_results(case_id=case_id)
                regions = list(
                    active_services.regions_for_case(
                        case=case,
                        repository=repository,
                    ).values()
                )
        if query:
            normalized_query = query.casefold()
            regions = [
                region
                for region in regions
                if normalized_query in region.name.casefold()
                or (region.acronym and normalized_query in region.acronym.casefold())
            ]
        total = len(regions)
        return {
            "items": [region.to_dict() for region in regions[offset : offset + limit]],
            "total": total,
            "offset": offset,
            "limit": limit,
        }

    @application.get(f"{API_PREFIX}/regions/{{region_id}}", tags=["regions"])
    def get_region(
        region_id: int,
        case_id: str | None = Query(None),
    ) -> dict[str, Any]:
        with active_services.repository() as repository:
            if case_id is None:
                region = repository.get_region_by_id(region_id=region_id)
            else:
                case = repository.get_case_results(case_id=case_id)
                region = active_services.regions_for_case(
                    case=case,
                    repository=repository,
                ).get(region_id)
        if region is None:
            raise HTTPException(status_code=404, detail=f"Region does not exist: {region_id}")
        return region.to_dict()

    return application


app = create_app()
