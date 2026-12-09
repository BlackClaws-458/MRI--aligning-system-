from __future__ import annotations

import hashlib
import json
import csv
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, Iterator, Mapping

from app.api_models import ProcessCaseRequest
from app.config import Settings
from app.engines.acquisition_harmonization_engine import AcquisitionHarmonizationEngine
from app.engines.atlas_loader_engine import (
    AtlasLoadResult,
    AtlasLoaderError,
    AtlasRegionRecord,
    MaInVivoMultiAtlasLoaderEngine,
    MultiAtlasLoadResult,
    ReferenceAtlasLoaderEngine,
)
from app.engines.database_logging_engine import DatabaseLoggingEngine, DatabaseLoggingError
from app.engines.brainglobe_registration_engine import (
    BrainGlobeRegistrationEngine,
    BrainGlobeRuntimeError,
)
from app.engines.label_transformation_engine import AtlasLabelTransformationEngine
from app.engines.initial_alignment_review_engine import InitialAlignmentReviewEngine
from app.engines.locked_reference_engine import (
    LockedReferenceEngine,
    LockedReferenceError,
    LockedReferenceResult,
)
from app.engines.multi_atlas_fusion_engine import (
    MultiAtlasFusionOptions,
    MultiAtlasRegistrationFusionEngine,
)
from app.engines.mri_mask_compatibility_engine import MriMaskCompatibilityEngine
from app.engines.nifti_reader_engine import NiftiMetadataResult, NiftiReaderEngine, NiftiReaderError
from app.engines.preprocessing_engine import PreprocessingEngine, PreprocessingOptions
from app.engines.registration_engine import RegistrationEngine, RegistrationOptions


MA_EXTENDED_SINGLE_ATLAS_NAME = "Ma/NITRC Xe2 anchored MouseX/Allen derived single atlas"
LOCKED_REFERENCE_NAME = "Perens/Gubra Stereotaxic MRI Mouse Atlas"


@dataclass(frozen=True)
class AtlasState:
    loaded: bool
    name: str
    region_count: int = 0
    multi_atlas_loaded: bool = False
    multi_atlas_count: int = 0
    multi_atlas_reference: str | None = None
    single_atlas_loaded: bool = False
    single_atlas_reference: str | None = None
    warnings: tuple[str, ...] = ()
    error: str | None = None


@dataclass(frozen=True)
class LockedReferenceState:
    ready: bool
    name: str
    reference_id: str | None = None
    atlas_version: str | None = None
    atlas_orientation: str | None = None
    working_resolution_um: tuple[float, float, float] | None = None
    shape: tuple[int, int, int] | None = None
    region_count: int = 0
    annotation_label_count: int = 0
    fingerprint_sha256: str | None = None
    citation: str | None = None
    error: str | None = None


class ApplicationServices:
    """Owns startup state and composes the scientific engines into case workflows."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.locked_reference: LockedReferenceResult | None = None
        self.locked_regions: dict[int, AtlasRegionRecord] = {}
        self.locked_reference_state = LockedReferenceState(
            ready=False,
            name=LOCKED_REFERENCE_NAME,
            error="Locked reference startup validation has not run",
        )
        self.single_atlas: AtlasLoadResult | None = None
        self.multi_atlas: MultiAtlasLoadResult | None = None
        self.atlas_state = AtlasState(
            loaded=False,
            name=MA_EXTENDED_SINGLE_ATLAS_NAME,
            error="Atlas startup validation has not run",
        )
        self._processing_cases: set[str] = set()
        self._processing_lock = Lock()

    @contextmanager
    def repository(self) -> Iterator[DatabaseLoggingEngine]:
        repository = DatabaseLoggingEngine(database_path=self.settings.database_path)
        try:
            yield repository
        finally:
            repository.close()

    def initialize(self) -> None:
        self.settings.uploads_root.mkdir(parents=True, exist_ok=True)
        self.settings.results_root.mkdir(parents=True, exist_ok=True)

        try:
            locked_reference = LockedReferenceEngine(
                runtime_root=self.settings.locked_reference_runtime_root,
                lock_manifest_path=self.settings.locked_reference_manifest_path,
            ).validate()
            terminology_rows = self._load_locked_region_rows(
                Path(locked_reference.terminology_path)
            )
            locked_regions = self._load_locked_regions_from_rows(terminology_rows)
            with self.repository() as repository:
                repository.upsert_atlas_reference(
                    reference=locked_reference.to_dict(),
                    is_locked=True,
                    is_active=True,
                )
                repository.sync_atlas_regions(
                    reference_id=locked_reference.reference_id,
                    regions=terminology_rows,
                )
        except (
            LockedReferenceError,
            DatabaseLoggingError,
            OSError,
            RuntimeError,
            ValueError,
        ) as exc:
            self.locked_reference = None
            self.locked_regions = {}
            self.locked_reference_state = LockedReferenceState(
                ready=False,
                name=LOCKED_REFERENCE_NAME,
                error=str(exc),
            )
        else:
            self.locked_reference = locked_reference
            self.locked_regions = locked_regions
            self.locked_reference_state = LockedReferenceState(
                ready=True,
                name=LOCKED_REFERENCE_NAME,
                reference_id=locked_reference.reference_id,
                atlas_version=locked_reference.atlas_version,
                atlas_orientation=locked_reference.atlas_orientation,
                working_resolution_um=locked_reference.working_resolution_um,
                shape=locked_reference.shape,
                region_count=locked_reference.region_count,
                annotation_label_count=locked_reference.annotation_label_count,
                fingerprint_sha256=locked_reference.fingerprint_sha256,
                citation=locked_reference.citation,
            )

        try:
            single_atlas = ReferenceAtlasLoaderEngine(
                reference_mri_path=self.settings.single_atlas_reference_path,
                atlas_labels_path=self.settings.single_atlas_labels_path,
                regions_csv_path=self.settings.single_atlas_regions_csv_path,
            ).load_atlas()
            with self.repository() as repository:
                repository.replace_regions(single_atlas.regions.values())
        except (AtlasLoaderError, NiftiReaderError) as exc:
            self.single_atlas = None
            self.multi_atlas = None
            self.atlas_state = AtlasState(
                loaded=False,
                name=MA_EXTENDED_SINGLE_ATLAS_NAME,
                error=str(exc),
            )
            return

        multi_atlas: MultiAtlasLoadResult | None = None
        warnings = list(single_atlas.warnings)
        try:
            multi_atlas = MaInVivoMultiAtlasLoaderEngine(
                package_root=self.settings.multi_atlas_root,
                expected_subject_count=self.settings.multi_atlas_expected_count,
            ).load_package()
            warnings.extend(multi_atlas.warnings)
        except (AtlasLoaderError, NiftiReaderError) as exc:
            warnings.append(f"Ma/NITRC 11-atlas package is not available: {exc}")

        self.single_atlas = single_atlas
        self.multi_atlas = multi_atlas
        self.atlas_state = AtlasState(
            loaded=True,
            name=MA_EXTENDED_SINGLE_ATLAS_NAME,
            region_count=len(single_atlas.regions),
            multi_atlas_loaded=multi_atlas is not None,
            multi_atlas_count=multi_atlas.subject_count if multi_atlas is not None else 0,
            multi_atlas_reference=self.settings.multi_atlas_primary_id if multi_atlas is not None else None,
            single_atlas_loaded=True,
            single_atlas_reference=single_atlas.reference_mri_path,
            warnings=tuple(warnings),
        )

    def regions_for_case(
        self,
        *,
        case: dict[str, Any],
        repository: DatabaseLoggingEngine,
    ) -> dict[int, AtlasRegionRecord]:
        transformation = case.get("label_transformation_summary") or {}
        is_gubra_result = transformation.get("route") == (
            "approved_perens_gubra_affine_continuation"
        )
        is_pending_gubra_case = (
            case.get("orientation_confirmation") is not None
            and not case.get("transformed_labels_path")
        ) or case.get("initial_alignment_review") is not None
        if (is_gubra_result or is_pending_gubra_case) and self.locked_regions:
            return dict(self.locked_regions)
        return {region.region_id: region for region in repository.list_regions()}

    def _load_locked_region_rows(self, terminology_path: Path) -> list[dict[str, Any]]:
        with terminology_path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        normalized: list[dict[str, Any]] = []
        for row in rows:
            annotation_value = str(row.get("annotation_value") or "").strip()
            identifier = str(row.get("identifier") or "").strip()
            name = str(row.get("name") or "").strip()
            if not annotation_value or not identifier or not name:
                continue
            parent_value = str(row.get("parent_identifier") or "").strip()
            color = str(row.get("color_hex_triplet") or "").strip()
            if color and not color.startswith("#"):
                color = f"#{color}"
            normalized.append(
                {
                    "ontology_identifier": int(identifier),
                    "annotation_value": int(annotation_value),
                    "name": name,
                    "acronym": str(row.get("abbreviation") or "").strip() or None,
                    "parent_identifier": int(parent_value) if parent_value else None,
                    "root_identifier_path": (
                        str(row.get("root_identifier_path") or "").strip() or None
                    ),
                    "color": color or None,
                    "present_in_annotation": None,
                }
            )
        if not normalized:
            raise RuntimeError("Locked Perens/Gubra terminology contains no regions")
        return normalized

    def _load_locked_regions_from_rows(
        self,
        rows: list[dict[str, Any]],
    ) -> dict[int, AtlasRegionRecord]:
        names_by_identifier = {
            int(row["ontology_identifier"]): str(row["name"]).strip()
            for row in rows
        }
        regions: dict[int, AtlasRegionRecord] = {}
        for row in rows:
            region_id = int(row["annotation_value"])
            parent_identifier = row.get("parent_identifier")
            regions[region_id] = AtlasRegionRecord(
                region_id=region_id,
                name=str(row["name"]),
                acronym=row.get("acronym"),
                parent=(
                    names_by_identifier.get(int(parent_identifier))
                    if parent_identifier is not None
                    else None
                ),
                color=row.get("color"),
            )
        if not regions:
            raise RuntimeError("Locked Perens/Gubra terminology contains no regions")
        return regions

    def reserve_case_for_processing(self, case_id: str) -> bool:
        with self._processing_lock:
            if case_id in self._processing_cases:
                return False
            self._processing_cases.add(case_id)
            return True

    def release_case_from_processing(self, case_id: str) -> None:
        with self._processing_lock:
            self._processing_cases.discard(case_id)

    def initial_alignment_engine(self) -> InitialAlignmentReviewEngine:
        if self.locked_reference is None:
            raise RuntimeError("The locked Perens/Gubra reference is not ready")
        return InitialAlignmentReviewEngine(
            results_root=self.settings.results_root,
            brainreg_python_executable=self.settings.brainglobe_python_executable,
            brainglobe_config_dir=self.settings.brainglobe_config_dir,
            atlas_cache_root=(
                self.settings.locked_reference_runtime_root / "harmonized_atlases"
            ),
            locked_reference=self.locked_reference,
        )

    def prepare_initial_alignment(self, case_id: str, run_signature: str) -> None:
        try:
            engine = self.initial_alignment_engine()
            with self.repository() as repository:
                case = repository.get_case_results(case_id=case_id)
                orientation = case.get("orientation_confirmation")
                if not orientation or orientation.get("confirmed") is not True:
                    raise RuntimeError(
                        "MRI orientation must be confirmed before initial alignment"
                    )
                current_signature = engine.create_run_signature(
                    mri_path=case["uploaded_file_path"],
                    mask_path=case["brain_mask_file_path"],
                    orientation_signature=orientation["proposal_signature"],
                )
                if current_signature != run_signature:
                    raise RuntimeError(
                        "MRI, mask, orientation, or locked reference changed before alignment"
                    )
                mri_path = case["uploaded_file_path"]
                mask_path = case["brain_mask_file_path"]
                orientation_signature = orientation["proposal_signature"]
                acquisition_metadata = self._acquisition_metadata(case)

            result = engine.prepare(
                case_id=case_id,
                mri_path=mri_path,
                mask_path=mask_path,
                orientation_signature=orientation_signature,
                acquisition_metadata=acquisition_metadata,
            )
            with self.repository() as repository:
                repository.save_initial_alignment_result(
                    case_id=case_id,
                    run_signature=result.run_signature,
                    status=result.status,
                    candidates=[dict(candidate) for candidate in result.candidates],
                    harmonization=result.harmonization,
                    plan=result.plan,
                    output_directory=result.output_directory,
                    report_path=result.report_path,
                    failure_reason=result.failure_reason,
                )
        except Exception as exc:
            with self.repository() as repository:
                try:
                    repository.save_initial_alignment_failure(
                        case_id=case_id,
                        run_signature=run_signature,
                        failure_reason=str(exc),
                    )
                except Exception:
                    pass
        finally:
            self.release_case_from_processing(case_id)

    def process_approved_initial_alignment(
        self,
        case_id: str,
        run_signature: str,
        candidate_name: str,
    ) -> None:
        stage = "Gubra Registration"
        registration_run_id: str | None = None
        output_directory: Path | None = None
        try:
            review_engine = self.initial_alignment_engine()
            if self.locked_reference is None:
                raise RuntimeError("The locked Perens/Gubra reference is not ready")
            with self.repository() as repository:
                case = repository.get_case_results(case_id=case_id)
                orientation = case.get("orientation_confirmation")
                review = case.get("initial_alignment_review")
                if not orientation or orientation.get("confirmed") is not True:
                    raise RuntimeError("MRI orientation is not confirmed")
                if not review or review.get("accepted") is not True:
                    raise RuntimeError("Initial alignment is not approved")
                if review.get("run_signature") != run_signature:
                    raise RuntimeError("Initial-alignment approval is stale")
                if review.get("selected_candidate_name") != candidate_name:
                    raise RuntimeError("Selected affine candidate no longer matches approval")
                if review.get("reference_fingerprint") != self.locked_reference.fingerprint_sha256:
                    raise RuntimeError("Locked reference changed after affine approval")
                approved_run_id = str(review.get("run_id") or "")
                if not approved_run_id:
                    raise RuntimeError("Initial-alignment run identity is missing")
                registration_run_id = approved_run_id
                registration_run = repository.get_registration_run(
                    run_id=registration_run_id
                )
                if registration_run is None:
                    raise RuntimeError("Initial-alignment run no longer exists")
                uploaded_file_ids = {
                    str(item.get("file_role")): int(item["file_id"])
                    for item in case.get("uploaded_files") or []
                    if item.get("file_id") is not None
                }
                if registration_run.get("mri_file_id") != uploaded_file_ids.get(
                    "MRI_NIFTI"
                ) or registration_run.get("mask_file_id") != uploaded_file_ids.get(
                    "BRAIN_MASK"
                ):
                    raise RuntimeError(
                        "MRI or mask upload changed after the alignment run began"
                    )
                current_signature = review_engine.create_run_signature(
                    mri_path=case["uploaded_file_path"],
                    mask_path=case["brain_mask_file_path"],
                    orientation_signature=orientation["proposal_signature"],
                )
                if current_signature != run_signature:
                    raise RuntimeError(
                        "MRI, mask, orientation, or reference changed after affine approval"
                    )
                selected_candidate = next(
                    (
                        candidate
                        for candidate in review.get("candidates", ())
                        if isinstance(candidate, dict)
                        and candidate.get("name") == candidate_name
                        and candidate.get("accepted") is True
                    ),
                    None,
                )
                if selected_candidate is None:
                    raise RuntimeError("Approved affine candidate is unavailable")
                report_path = Path(str(review.get("report_path") or "")).resolve()
                evidence_root = Path(str(review.get("output_directory") or "")).resolve()
                try:
                    report_path.relative_to(evidence_root)
                except ValueError as exc:
                    raise RuntimeError(
                        "Initial-alignment report escapes its evidence folder"
                    ) from exc
                if not report_path.is_file():
                    raise RuntimeError("Initial-alignment evidence report is missing")
                acquisition_metadata = self._acquisition_metadata(case)
                _, plan = review_engine.build_plan(
                    mri_path=case["uploaded_file_path"],
                    acquisition_metadata=acquisition_metadata,
                )
                if plan.to_dict() != (review.get("plan") or {}):
                    raise RuntimeError(
                        "Registration plan changed after initial-alignment approval"
                    )
                mri_path = case["uploaded_file_path"]
                mask_path = case["brain_mask_file_path"]

            continuation_signature = hashlib.sha256(
                (
                    "gubra-brainreg-continuation-v1|"
                    + run_signature
                    + "|"
                    + candidate_name
                    + "|"
                    + self.locked_reference.fingerprint_sha256
                ).encode("utf-8")
            ).hexdigest()
            output_directory = self._next_gubra_output_directory(
                case_id=case_id,
                continuation_signature=continuation_signature,
            )
            with self.repository() as repository:
                if registration_run_id is None:
                    raise RuntimeError("Gubra registration run identity is missing")
                repository.continue_registration_run(
                    run_id=registration_run_id,
                    continuation_signature=continuation_signature,
                    approved_affine_candidate=candidate_name,
                    output_directory=str(output_directory),
                    status="Gubra Registration Running",
                )
                repository.update_case_status(
                    case_id=case_id,
                    status="Gubra Registration Running",
                    job_type="gubra_registration",
                    message=f"Continuing from approved affine candidate {candidate_name}",
                    run_id=registration_run_id,
                )
            result = BrainGlobeRegistrationEngine(
                results_root=self.settings.results_root,
                brainreg_executable=(
                    self.settings.brainglobe_python_executable.parent / "brainreg.exe"
                ),
                brainglobe_config_dir=self.settings.brainglobe_config_dir,
                python_executable=self.settings.brainglobe_python_executable,
                harmonized_runner_script=(
                    Path(__file__).resolve().parents[1]
                    / "tools"
                    / "run_harmonized_brainglobe_core.py"
                ),
                atlas_cache_root=(
                    self.settings.locked_reference_runtime_root
                    / "harmonized_atlases"
                ),
            ).run(
                case_id=case_id,
                source_mri_path=mri_path,
                brain_mask_path=mask_path,
                plan=plan,
                output_directory=output_directory,
                approved_initial_alignment_report=report_path,
                approved_affine_candidate=candidate_name,
                locked_cache_only=True,
            )
            report: dict[str, Any] = {}
            if result.harmonization_report_path:
                report = json.loads(
                    Path(result.harmonization_report_path).read_text(encoding="utf-8")
                )
            final_registration = report.get("final_registration") or {}
            overlap = final_registration.get("overlap") or {}
            similarity = overlap.get("dice")
            forward_paths = [
                result.affine_transform_path,
                result.control_point_path,
            ]
            if result.deformation_field_path:
                forward_paths.append(result.deformation_field_path)
            registration_summary = {
                "backend": "BrainReg/NiftyReg",
                "route": "approved_perens_gubra_affine_continuation",
                "reference_id": self.locked_reference.reference_id,
                "reference_fingerprint": self.locked_reference.fingerprint_sha256,
                "initial_alignment_run_signature": run_signature,
                "approved_affine_candidate": candidate_name,
                "continuation_signature": continuation_signature,
                "plan": plan.to_dict(),
                "final_registration": final_registration,
                "registration_uncertainty": report.get("registration_uncertainty"),
                "harmonization_report_path": result.harmonization_report_path,
                "summary_path": result.summary_path,
            }
            with self.repository() as repository:
                if registration_run_id is None:
                    raise RuntimeError("Gubra registration run identity is missing")
                self._save_gubra_run_evidence(
                    repository=repository,
                    run_id=registration_run_id,
                    reference_id=self.locked_reference.reference_id,
                    report=report,
                    labels_released=True,
                    voxel_volume_mm3=self._working_voxel_volume_mm3(plan),
                    artifact_paths={
                        "prepared_mri": result.prepared_mri_path,
                        "prepared_mask": result.prepared_mask_path,
                        "registered_reference": result.registered_reference_path,
                        "transformed_labels": result.transformed_labels_path,
                        "consensus_labels": result.consensus_labels_path,
                        "affine_transform": result.affine_transform_path,
                        "control_point": result.control_point_path,
                        "deformation_field": result.deformation_field_path,
                        "harmonization_report": result.harmonization_report_path,
                        "registration_confidence": result.registration_confidence_path,
                        "registration_uncertainty": result.registration_uncertainty_path,
                        "region_confidence": result.region_confidence_path,
                        "summary": result.summary_path,
                    },
                )
                selected_deformable = (
                    (report.get("registration_uncertainty") or {}).get(
                        "selected_candidate_name"
                    )
                )
                repository.finish_registration_run(
                    run_id=registration_run_id,
                    status="completed",
                    labels_status="released",
                    selected_deformable_candidate=selected_deformable,
                    harmonization_report_path=result.harmonization_report_path,
                    summary_path=result.summary_path,
                )
                repository.save_preprocessed_result(
                    case_id=case_id,
                    preprocessed_file_path=result.prepared_mri_path,
                    status="Gubra Preprocessed",
                    preprocessing_summary={
                        "route": "approved_perens_gubra_affine_continuation",
                        "brain_mask_path": result.prepared_mask_path,
                        "plan": plan.to_dict(),
                    },
                )
                repository.save_registration_result(
                    case_id=case_id,
                    registered_mri_path=result.registered_reference_path,
                    forward_transform_paths=forward_paths,
                    inverse_transform_paths=[],
                    status="Gubra Registration Completed",
                    registration_summary=registration_summary,
                    similarity_metric=(
                        float(similarity) if similarity is not None else None
                    ),
                )
                repository.save_transformed_labels_result(
                    case_id=case_id,
                    transformed_labels_path=result.transformed_labels_path,
                    status="Label Transformation Completed",
                    transformation_summary={
                        "route": "approved_perens_gubra_affine_continuation",
                        "reference_id": self.locked_reference.reference_id,
                        "interpolation": "nearest_neighbor",
                        "approved_affine_candidate": candidate_name,
                        "consensus_labels_path": result.consensus_labels_path,
                        "registration_confidence_path": result.registration_confidence_path,
                        "registration_uncertainty_path": result.registration_uncertainty_path,
                        "region_confidence_path": result.region_confidence_path,
                        "labels_released_by_qc": True,
                    },
                )
                repository.publish_registration_run(
                    case_id=case_id,
                    run_id=registration_run_id,
                )
                repository.update_case_status(
                    case_id=case_id,
                    status="Label Transformation Completed",
                    job_type="gubra_registration",
                    message="QC-approved Gubra labels were published",
                    run_id=registration_run_id,
                )
        except Exception as exc:
            withheld = isinstance(exc, BrainGlobeRuntimeError) and (
                "scientific QC withheld" in str(exc)
            )
            with self.repository() as repository:
                try:
                    report: dict[str, Any] = {}
                    report_path = (
                        output_directory / "brainreg" / "registration_harmonization.json"
                        if output_directory is not None
                        else None
                    )
                    if report_path is not None and report_path.is_file():
                        report = json.loads(report_path.read_text(encoding="utf-8"))
                    if registration_run_id is not None:
                        self._save_gubra_run_evidence(
                            repository=repository,
                            run_id=registration_run_id,
                            reference_id=self.locked_reference.reference_id,
                            report=report,
                            labels_released=False,
                            voxel_volume_mm3=(
                                self._working_voxel_volume_mm3(plan)
                                if "plan" in locals()
                                else None
                            ),
                            artifact_paths=self._withheld_artifact_paths(
                                report=report,
                                report_path=report_path,
                            ),
                        )
                        selected_deformable = (
                            (report.get("registration_uncertainty") or {}).get(
                                "selected_candidate_name"
                            )
                        )
                        repository.finish_registration_run(
                            run_id=registration_run_id,
                            status="withheld" if withheld else "failed",
                            labels_status="withheld" if withheld else "failed",
                            selected_deformable_candidate=selected_deformable,
                            harmonization_report_path=(
                                str(report_path) if report_path is not None else None
                            ),
                            failure_reason=str(exc),
                        )
                    repository.update_case_status(
                        case_id=case_id,
                        status=(
                            "Gubra Labels Withheld"
                            if withheld
                            else f"{stage} Failed"
                        ),
                        job_type="gubra_registration",
                        message=str(exc),
                        run_id=registration_run_id,
                    )
                except Exception:
                    pass
        finally:
            self.release_case_from_processing(case_id)

    def _next_gubra_output_directory(
        self,
        *,
        case_id: str,
        continuation_signature: str,
    ) -> Path:
        root = (
            self.settings.results_root
            / f"case_{case_id}"
            / "gubra_registration"
        )
        base = root / continuation_signature[:16]
        if not base.exists() or not any(base.iterdir()):
            return base
        retry = 1
        while True:
            candidate = root / f"{continuation_signature[:16]}-retry{retry}"
            if not candidate.exists() or not any(candidate.iterdir()):
                return candidate
            retry += 1

    def _save_gubra_run_evidence(
        self,
        *,
        repository: DatabaseLoggingEngine,
        run_id: str,
        reference_id: str,
        report: Mapping[str, Any],
        labels_released: bool,
        voxel_volume_mm3: float | None,
        artifact_paths: Mapping[str, str | Path | None],
    ) -> None:
        attempts = report.get("deformable_attempts") or []
        if attempts:
            repository.replace_registration_candidates(
                run_id=run_id,
                stage="deformable",
                candidates=(
                    attempt for attempt in attempts if isinstance(attempt, Mapping)
                ),
            )
        if report:
            repository.save_registration_qc(
                run_id=run_id,
                harmonization_report=report,
                labels_released=labels_released,
            )
            uncertainty = report.get("registration_uncertainty") or {}
            regions = uncertainty.get("regions") or []
            if regions:
                repository.replace_case_region_results(
                    run_id=run_id,
                    reference_id=reference_id,
                    regions=(region for region in regions if isinstance(region, Mapping)),
                    labels_released=labels_released,
                    voxel_volume_mm3=voxel_volume_mm3,
                )

        visible_roles = {
            "registered_reference",
            "transformed_labels",
            "consensus_labels",
            "registration_confidence",
            "registration_uncertainty",
            "region_confidence",
            "summary",
        }
        for role, value in artifact_paths.items():
            if value is None:
                continue
            path = Path(value).resolve()
            if not path.exists() or not path.is_file():
                continue
            repository.upsert_registration_artifact(
                run_id=run_id,
                artifact_role=role,
                file_path=str(path),
                sha256=self._sha256_file(path),
                size_bytes=path.stat().st_size,
                media_type=self._artifact_media_type(path),
                is_user_visible=labels_released and role in visible_roles,
            )

    def _withheld_artifact_paths(
        self,
        *,
        report: Mapping[str, Any],
        report_path: Path | None,
    ) -> dict[str, str | Path | None]:
        artifacts: dict[str, str | Path | None] = {
            "harmonization_report": report_path,
        }
        uncertainty = report.get("registration_uncertainty") or {}
        selected_name = uncertainty.get("selected_candidate_name")
        selected_attempt = next(
            (
                attempt
                for attempt in report.get("deformable_attempts") or []
                if isinstance(attempt, Mapping)
                and attempt.get("attempt_name") == selected_name
            ),
            None,
        )
        if selected_attempt is not None and selected_attempt.get("artifact_directory"):
            directory = Path(str(selected_attempt["artifact_directory"]))
            artifacts.update(
                {
                    "diagnostic_transformed_labels": directory / "labels.nii",
                    "diagnostic_registered_reference": directory
                    / "registered_reference.nii",
                    "diagnostic_registered_atlas_mask": directory
                    / "registered_atlas_mask.nii",
                    "control_point": directory / "control_point_file.nii",
                    "deformation_field": directory / "deformation_field.nii",
                    "jacobian_determinant": directory / "jacobian_determinant.nii",
                }
            )
        if report_path is not None:
            brainreg_directory = report_path.parent
            artifacts.update(
                {
                    "registration_confidence": brainreg_directory
                    / "niftyreg"
                    / "registration_confidence.nii",
                    "registration_uncertainty": brainreg_directory
                    / "niftyreg"
                    / "registration_uncertainty.nii",
                    "diagnostic_consensus_labels": brainreg_directory
                    / "niftyreg"
                    / "registration_consensus_labels.nii",
                    "region_confidence": brainreg_directory
                    / "uncertainty"
                    / "region_confidence.json",
                }
            )
        return artifacts

    def _working_voxel_volume_mm3(self, plan: Any) -> float | None:
        values = tuple(float(value) for value in plan.working_voxel_sizes_um)
        if len(values) != 3 or any(value <= 0 for value in values):
            return None
        return (values[0] / 1000.0) * (values[1] / 1000.0) * (values[2] / 1000.0)

    def _sha256_file(self, path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _artifact_media_type(self, path: Path) -> str:
        name = path.name.casefold()
        if name.endswith((".nii", ".nii.gz")):
            return "application/x-nifti"
        if name.endswith(".json"):
            return "application/json"
        if name.endswith(".png"):
            return "image/png"
        if name.endswith((".txt", ".log")):
            return "text/plain"
        return "application/octet-stream"

    def process_case(self, case_id: str, request: ProcessCaseRequest) -> None:
        stage = "Acquisition Harmonization"
        try:
            atlas_mode = self._atlas_mode(request)
            if atlas_mode == "single" and self.single_atlas is None:
                raise RuntimeError("The Ma/NITRC extended single-atlas reference is not available")
            if atlas_mode == "multi" and self.multi_atlas is None:
                raise RuntimeError("The Ma/NITRC 11-atlas reference package is not available")

            with self.repository() as repository:
                case = repository.get_case_results(case_id=case_id)
                repository.update_case_status(
                    case_id=case_id,
                    status="Acquisition Harmonization",
                    job_type="pipeline",
                )
                compatibility = MriMaskCompatibilityEngine().validate(
                    mri_path=case["uploaded_file_path"],
                    mask_path=case["brain_mask_file_path"],
                )
                if not compatibility.compatible:
                    raise RuntimeError(
                        "MRI/mask compatibility gateway blocked registration: "
                        + "; ".join(compatibility.errors)
                    )
                source_metadata = NiftiReaderEngine().read_metadata(case["uploaded_file_path"])
                reference_metadata = self._reference_metadata(atlas_mode)
                harmonization = AcquisitionHarmonizationEngine().profile(
                    source_metadata=source_metadata,
                    reference_metadata=reference_metadata,
                    acquisition_metadata=self._acquisition_metadata(case),
                )
                harmonization_summary = harmonization.to_dict()
                harmonization_summary["input_compatibility"] = compatibility.to_dict()
                if not harmonization.registration_allowed:
                    reasons = "; ".join(harmonization.warnings or harmonization.reasons)
                    raise RuntimeError(f"Acquisition harmonization blocked registration: {reasons}")

                stage = "Preprocessing"
                repository.update_case_status(
                    case_id=case_id,
                    status="Preprocessing",
                    job_type="pipeline",
                )
                preprocessing = PreprocessingEngine(
                    results_root=self.settings.results_root,
                    preprocessing_repository=repository,
                ).preprocess(
                    case_id=case_id,
                    input_mri_path=case["uploaded_file_path"],
                    external_brain_mask_path=case.get("brain_mask_file_path"),
                    options=PreprocessingOptions(
                        reorient_to=request.preprocessing.reorient_to,
                        normalize_intensity=request.preprocessing.normalize_intensity,
                        resample_to_spacing=request.preprocessing.resample_to_spacing,
                        crop_background=request.preprocessing.crop_background,
                        brain_extraction=request.preprocessing.brain_extraction,
                    ),
                    harmonization_summary=harmonization_summary,
                )

                stage = "Registration"
                registration_recipe = request.registration.registration_recipe
                if registration_recipe is not None and registration_recipe.strip().casefold() == "auto":
                    registration_recipe = harmonization.recommended_registration_recipe
                registration_options = RegistrationOptions(
                    registration_recipe=registration_recipe,
                    rigid_transform=request.registration.rigid_transform,
                    affine_transform=request.registration.affine_transform,
                    include_deformable=request.registration.include_deformable,
                    deformable_transform=request.registration.deformable_transform,
                    similarity_metric=request.registration.similarity_metric,
                    use_masks=request.registration.use_masks,
                    mask_all_stages=request.registration.mask_all_stages,
                    harmonization_profile=harmonization_summary,
                )

                if atlas_mode == "multi":
                    stage = "Multi-Atlas Registration and Label Fusion"
                    MultiAtlasRegistrationFusionEngine(
                        results_root=self.settings.results_root,
                        registration_repository=repository,
                        label_repository=repository,
                    ).register_and_fuse(
                        case_id=case_id,
                        preprocessed_mri_path=preprocessing.preprocessed_mri_path,
                        atlas_subjects=self.multi_atlas.subjects,
                        moving_mask_path=preprocessing.brain_mask_path,
                        registration_options=registration_options,
                        fusion_options=MultiAtlasFusionOptions(
                            minimum_atlas_count=self.settings.multi_atlas_expected_count,
                            primary_subject_id=self.settings.multi_atlas_primary_id,
                            minimum_mean_foreground_agreement=0.40,
                        ),
                    )
                    return

                stage = "Single-Atlas Registration"
                if self.single_atlas is None:
                    raise RuntimeError("The Ma/NITRC extended single-atlas reference is not available")
                registration = RegistrationEngine(
                    results_root=self.settings.results_root,
                    registration_repository=repository,
                ).run_registration(
                    case_id=case_id,
                    preprocessed_mri_path=preprocessing.preprocessed_mri_path,
                    reference_mri_path=self.single_atlas.reference_mri_path,
                    reference_mask_path=self.single_atlas.atlas_labels_path,
                    moving_mask_path=preprocessing.brain_mask_path,
                    options=registration_options,
                )

                stage = "Single-Atlas Label Transformation"
                AtlasLabelTransformationEngine(
                    results_root=self.settings.results_root,
                    label_repository=repository,
                ).transform_labels(
                    case_id=case_id,
                    atlas_labels_path=self.single_atlas.atlas_labels_path,
                    target_mri_path=preprocessing.preprocessed_mri_path,
                    inverse_transform_paths=registration.inverse_transform_paths,
                    label_id_mapping=self._label_mapping_for_detail_level(
                        harmonization.allowed_detail_level
                    ),
                    detail_level=harmonization.allowed_detail_level,
                )
        except Exception as exc:
            with self.repository() as repository:
                try:
                    repository.update_case_status(
                        case_id=case_id,
                        status=f"{stage} Failed",
                        job_type="pipeline",
                        message=str(exc),
                    )
                except Exception:
                    pass
        finally:
            self.release_case_from_processing(case_id)

    def _atlas_mode(self, request: ProcessCaseRequest) -> str:
        atlas_mode = request.atlas_mode.strip().casefold()
        if atlas_mode not in {"single", "multi"}:
            raise RuntimeError("atlas_mode must be either 'single' or 'multi'")
        return atlas_mode

    def _reference_metadata(self, atlas_mode: str) -> NiftiMetadataResult:
        if atlas_mode == "single":
            if self.single_atlas is None:
                raise RuntimeError("The Ma/NITRC extended single-atlas reference is not available")
            return self.single_atlas.reference_metadata

        if self.multi_atlas is None or not self.multi_atlas.subjects:
            raise RuntimeError("The Ma/NITRC 11-atlas reference package is not available")
        primary_id = self.settings.multi_atlas_primary_id.casefold()
        primary_subject = next(
            (
                subject
                for subject in self.multi_atlas.subjects
                if subject.subject_id.casefold() == primary_id
            ),
            self.multi_atlas.subjects[0],
        )
        return primary_subject.reference_metadata

    def _acquisition_metadata(self, case: dict[str, Any]) -> dict[str, Any] | list[Any] | None:
        json_metadata = case.get("json_metadata")
        if not isinstance(json_metadata, dict) or not json_metadata.get("is_valid_json"):
            return None
        extracted_fields = json_metadata.get("extracted_fields")
        return extracted_fields if isinstance(extracted_fields, (dict, list)) else None

    def _label_mapping_for_detail_level(self, detail_level: str) -> dict[int, int] | None:
        if detail_level == "full":
            return None
        if self.single_atlas is None:
            raise RuntimeError("The Ma/NITRC extended single-atlas reference is not available")

        trusted_by_name = {
            region.name.strip().casefold(): region_id
            for region_id, region in self.single_atlas.regions.items()
            if 0 < region_id < 1000 and region.name.strip()
        }
        mapping: dict[int, int] = {}
        missing_parents: list[str] = []
        for region_id, region in self.single_atlas.regions.items():
            if region_id < 1000:
                continue
            parent_name = (region.parent or "").strip()
            parent_id = trusted_by_name.get(parent_name.casefold())
            if parent_id is None:
                missing_parents.append(f"{region_id}:{parent_name or 'missing'}")
                continue
            mapping[region_id] = parent_id

        if missing_parents:
            raise RuntimeError(
                "Derived atlas regions are missing trusted parent mappings: "
                + ", ".join(missing_parents)
            )
        if not mapping:
            raise RuntimeError("No derived-to-trusted atlas label mappings are available")
        return mapping
