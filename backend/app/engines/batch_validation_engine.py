from __future__ import annotations

import hashlib
import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import nibabel as nib
import numpy as np

from app.engines.brainglobe_registration_engine import BrainGlobeRegistrationEngine
from app.engines.initial_alignment_review_engine import InitialAlignmentReviewEngine
from app.engines.orientation_confirmation_engine import OrientationConfirmationEngine


class BatchValidationError(Exception):
    """Raised when a validation cohort or benchmark decision is unsafe."""


@dataclass(frozen=True)
class BatchValidationCase:
    case_id: str
    subject_id: str
    mri_path: str
    mask_path: str
    annotation_mask_source_path: str
    mri_sha256: str
    annotation_mask_source_sha256: str
    shape: tuple[int, int, int]
    spacing_mm: tuple[float, float, float]
    orientation: tuple[str, str, str]
    source_nonzero_value_count: int
    foreground_voxels: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "subject_id": self.subject_id,
            "mri_path": self.mri_path,
            "mask_path": self.mask_path,
            "annotation_mask_source_path": self.annotation_mask_source_path,
            "mask_usage": "finite_nonzero_values_are_binarized; source IDs are ignored",
            "mri_sha256": self.mri_sha256,
            "annotation_mask_source_sha256": self.annotation_mask_source_sha256,
            "shape": list(self.shape),
            "spacing_mm": list(self.spacing_mm),
            "orientation": list(self.orientation),
            "source_nonzero_value_count": self.source_nonzero_value_count,
            "foreground_voxels": self.foreground_voxels,
        }


@dataclass(frozen=True)
class BatchValidationInventory:
    dataset_root: str
    dataset_fingerprint_sha256: str
    cases: tuple[BatchValidationCase, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_format_version": 1,
            "scientific_status": "published_manual_macro_labels_for_registration_benchmark",
            "dataset": {
                "name": "BNL/NHMFL in-vivo C57BL anatomical mouse brain MRI atlases",
                "repository": "NITRC",
                "repository_url": "https://www.nitrc.org/projects/c57bl_mr_atlas/",
                "release_file": "BNL_NHMFL_In-vivo.zip",
                "publication": (
                    "Ma et al. 2008, In Vivo 3D Digital Atlas Database of the Adult "
                    "C57BL/6J Mouse Brain by Magnetic Resonance Microscopy"
                ),
                "publication_url": "https://pubmed.ncbi.nlm.nih.gov/18958199/",
                "doi": "10.3389/neuro.05.001.2008",
                "license": "CC BY-NC-SA 4.0",
                "species_strain": "adult C57BL/6J mouse",
                "acquisition": "in-vivo T2-weighted 3D MRI, 9.4 T, 100 um isotropic",
                "source_annotation": (
                    "20 macro-regions reported by the publication; IDs are ignored and "
                    "only the finite nonzero footprint is binarized as a benchmark mask"
                ),
                "repository_pair_count": 11,
            },
            "dataset_root": self.dataset_root,
            "dataset_fingerprint_sha256": self.dataset_fingerprint_sha256,
            "case_count": len(self.cases),
            "cases": [case.to_dict() for case in self.cases],
            "warnings": list(self.warnings),
            "valid_endpoints": [
                "whole-brain foreground Dice, Jaccard, precision, and recall",
                "surface distances in physical millimetres",
                "registered-template structural-edge correlation",
                "deformation and inverse-consistency QC",
                "candidate uncertainty, label-withholding rate, and runtime",
            ],
            "invalid_endpoint_not_claimed": (
                "Region-wise Dice for the 840-region Perens/Gubra ontology is not claimed "
                "because this cohort has no independent expert segmentation in Gubra space."
            ),
        }


class BatchValidationEngine:
    """Runs a frozen, auditable cohort benchmark around the production route."""

    MRI_PREFIX = "c57_"
    LABEL_PREFIX = "atlas_"
    SUBJECT_SUFFIX = "_invivo"
    APPROVAL_AUTHORITIES = {
        "human_expert",
        "exploratory_top_qc_not_human_approved",
    }

    def __init__(self, *, expected_case_count: int = 11) -> None:
        if expected_case_count <= 0:
            raise ValueError("expected_case_count must be positive")
        self.expected_case_count = int(expected_case_count)

    def discover_dataset(self, dataset_root: str | Path) -> BatchValidationInventory:
        root = Path(dataset_root).resolve()
        if not root.exists() or not root.is_dir():
            raise BatchValidationError(f"Validation dataset folder does not exist: {root}")

        mri_files: dict[str, Path] = {}
        label_files: dict[str, Path] = {}
        display_ids: dict[str, str] = {}
        for path in sorted(root.iterdir(), key=lambda item: item.name.casefold()):
            if not path.is_file():
                continue
            stem = self._nifti_stem(path.name)
            if stem is None:
                continue
            lowered = stem.casefold()
            if lowered.startswith(self.MRI_PREFIX) and lowered.endswith(self.SUBJECT_SUFFIX):
                subject = stem[len(self.MRI_PREFIX) : -len(self.SUBJECT_SUFFIX)]
                self._insert_unique(mri_files, subject.casefold(), path, "MRI")
                display_ids.setdefault(subject.casefold(), subject)
            elif lowered.startswith(self.LABEL_PREFIX) and lowered.endswith(self.SUBJECT_SUFFIX):
                subject = stem[len(self.LABEL_PREFIX) : -len(self.SUBJECT_SUFFIX)]
                self._insert_unique(label_files, subject.casefold(), path, "manual label")
                display_ids.setdefault(subject.casefold(), subject)

        missing_labels = sorted(set(mri_files) - set(label_files))
        missing_mris = sorted(set(label_files) - set(mri_files))
        if missing_labels or missing_mris:
            messages = []
            if missing_labels:
                messages.append("MRI without labels: " + ", ".join(missing_labels))
            if missing_mris:
                messages.append("labels without MRI: " + ", ".join(missing_mris))
            raise BatchValidationError("Dataset pairing is incomplete; " + "; ".join(messages))
        if len(mri_files) != self.expected_case_count:
            raise BatchValidationError(
                f"Expected {self.expected_case_count} MRI/label pairs, found {len(mri_files)}"
            )

        cases = tuple(
            self._validate_pair(
                subject_id=display_ids[key],
                mri_path=mri_files[key],
                labels_path=label_files[key],
            )
            for key in sorted(mri_files)
        )
        fingerprint_payload = [
            {
                "case_id": case.case_id,
                "mri_sha256": case.mri_sha256,
                # Keep the fingerprint payload schema stable across terminology-only changes.
                "labels_sha256": case.annotation_mask_source_sha256,
            }
            for case in cases
        ]
        fingerprint = hashlib.sha256(
            json.dumps(
                fingerprint_payload,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        return BatchValidationInventory(
            dataset_root=str(root),
            dataset_fingerprint_sha256=fingerprint,
            cases=cases,
            warnings=(
                "The current NITRC release contains 11 in-vivo pairs, while the 2008 "
                "publication describes 12 individual atlases; the benchmark records the "
                "release actually tested and does not silently infer a missing subject.",
                "The published annotation IDs never enter registration or label scoring. Its "
                "finite nonzero footprint is binarized only as the required brain mask; this "
                "benchmark mask may be cleaner than a routine user mask.",
            ),
        )

    def select_cases(
        self,
        inventory: BatchValidationInventory,
        requested_case_ids: Sequence[str] | None,
    ) -> tuple[BatchValidationCase, ...]:
        if not requested_case_ids:
            return inventory.cases
        available = {case.case_id.casefold(): case for case in inventory.cases}
        by_subject = {case.subject_id.casefold(): case for case in inventory.cases}
        selected: list[BatchValidationCase] = []
        missing: list[str] = []
        seen: set[str] = set()
        for requested in requested_case_ids:
            key = str(requested).strip().casefold()
            case = available.get(key) or by_subject.get(key)
            if case is None:
                missing.append(str(requested))
                continue
            if case.case_id not in seen:
                selected.append(case)
                seen.add(case.case_id)
        if missing:
            raise BatchValidationError(
                "Unknown validation cases: " + ", ".join(sorted(missing))
            )
        return tuple(selected)

    def prepare_cases(
        self,
        *,
        cases: Sequence[BatchValidationCase],
        initial_alignment_engine: InitialAlignmentReviewEngine,
        orientation_engine: OrientationConfirmationEngine | None = None,
    ) -> list[dict[str, Any]]:
        orientation_engine = orientation_engine or OrientationConfirmationEngine()
        records: list[dict[str, Any]] = []
        for case in cases:
            self._verify_case_identity(case)
            started = time.perf_counter()
            try:
                orientation = orientation_engine.create_proposal(
                    mri_path=case.mri_path,
                    mask_path=case.mask_path,
                )
                result = initial_alignment_engine.prepare(
                    case_id=case.case_id,
                    mri_path=case.mri_path,
                    mask_path=case.mask_path,
                    orientation_signature=orientation.signature,
                    acquisition_metadata={
                        "imaging_type": "T2-weighted MRI",
                        "skull_stripped": True,
                        "contrast_agent": False,
                    },
                )
                preview_directory = Path(result.output_directory) / "review_previews"
                preview_directory.mkdir(parents=True, exist_ok=True)
                result_record = result.to_dict()
                for candidate in result.candidates:
                    candidate_name = str(candidate["name"])
                    for plane in initial_alignment_engine.PLANES:
                        preview = initial_alignment_engine.render_preview(
                            alignment_record=result_record,
                            candidate_name=candidate_name,
                            plane=plane,
                            expected_signature=result.run_signature,
                        )
                        (preview_directory / f"{candidate_name}_{plane}.png").write_bytes(
                            preview
                        )
                records.append(
                    {
                        "case": case.to_dict(),
                        "status": result.status,
                        "orientation": orientation.to_dict(),
                        "preparation": result_record,
                        "preview_directory": str(preview_directory.resolve()),
                        "duration_seconds": time.perf_counter() - started,
                        "error": None,
                    }
                )
            except Exception as exc:
                records.append(
                    {
                        "case": case.to_dict(),
                        "status": "failed",
                        "orientation": None,
                        "preparation": None,
                        "preview_directory": None,
                        "duration_seconds": time.perf_counter() - started,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
        return records

    def create_approval_template(
        self,
        preparation_records: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        cases: dict[str, Any] = {}
        for record in preparation_records:
            case = self._mapping(record.get("case"), "prepared case")
            case_id = str(case.get("case_id") or "")
            preparation = record.get("preparation")
            candidates: list[dict[str, Any]] = []
            if isinstance(preparation, Mapping):
                raw_candidates = preparation.get("candidates")
                if isinstance(raw_candidates, list):
                    for candidate in raw_candidates:
                        if not isinstance(candidate, Mapping):
                            continue
                        candidates.append(
                            {
                                "rank": candidate.get("rank"),
                                "name": candidate.get("name"),
                                "score": candidate.get("score"),
                                "overlap": candidate.get("overlap"),
                                "geometry": candidate.get("geometry"),
                            }
                        )
            cases[case_id] = {
                "decision": "pending" if candidates else "unavailable",
                "candidate_name": None,
                "selection_authority": None,
                "available_candidates": candidates,
                "review_previews": record.get("preview_directory"),
            }
        return {
            "approval_format_version": 1,
            "scientific_status": "awaiting_candidate_review",
            "instructions": (
                "Set decision to approved, choose exactly one listed candidate_name, and set "
                "selection_authority to human_expert. Automatic top-QC selection is allowed only "
                "for an explicitly exploratory run and is not scientist approval."
            ),
            "cases": cases,
        }

    def approve_top_candidates_for_exploration(
        self,
        approval_template: Mapping[str, Any],
    ) -> dict[str, Any]:
        approvals = json.loads(json.dumps(approval_template))
        cases = self._mapping(approvals.get("cases"), "approval cases")
        for value in cases.values():
            if not isinstance(value, dict):
                continue
            candidates = value.get("available_candidates")
            if not isinstance(candidates, list) or not candidates:
                continue
            ranked = sorted(
                (candidate for candidate in candidates if isinstance(candidate, dict)),
                key=lambda candidate: (
                    int(candidate.get("rank") or 10_000),
                    -float(candidate.get("score") or -math.inf),
                ),
            )
            if not ranked:
                continue
            value["decision"] = "approved"
            value["candidate_name"] = ranked[0].get("name")
            value["selection_authority"] = "exploratory_top_qc_not_human_approved"
        approvals["scientific_status"] = (
            "exploratory_automatic_selection_not_human_approved"
        )
        return approvals

    def run_approved_cases(
        self,
        *,
        preparation_records: Sequence[Mapping[str, Any]],
        approvals: Mapping[str, Any],
        initial_alignment_engine: InitialAlignmentReviewEngine,
        registration_engine: BrainGlobeRegistrationEngine,
        assessor: Callable[..., dict[str, object]],
        atlas_name: str,
    ) -> list[dict[str, Any]]:
        approval_cases = self._mapping(approvals.get("cases"), "approval cases")
        results: list[dict[str, Any]] = []
        for record in preparation_records:
            case_data = self._mapping(record.get("case"), "prepared case")
            case = self._case_from_dict(case_data)
            approval = self._mapping(
                approval_cases.get(case.case_id),
                f"approval for {case.case_id}",
            )
            decision = str(approval.get("decision") or "").casefold()
            if decision in {"skip", "unavailable"}:
                results.append(
                    {
                        "case_id": case.case_id,
                        "status": "skipped",
                        "reason": f"approval decision was {decision}",
                    }
                )
                continue
            if decision != "approved":
                raise BatchValidationError(
                    f"Case {case.case_id} has no explicit approved candidate decision"
                )
            authority = str(approval.get("selection_authority") or "")
            if authority not in self.APPROVAL_AUTHORITIES:
                raise BatchValidationError(
                    f"Case {case.case_id} has an invalid selection authority"
                )
            candidate_name = str(approval.get("candidate_name") or "")
            preparation = self._mapping(
                record.get("preparation"),
                f"preparation for {case.case_id}",
            )
            available = {
                str(candidate.get("name")): candidate
                for candidate in preparation.get("candidates", [])
                if isinstance(candidate, Mapping)
            }
            if candidate_name not in available:
                raise BatchValidationError(
                    f"Approved candidate {candidate_name!r} is unavailable for {case.case_id}"
                )
            self._verify_case_identity(case)
            cached = self._cached_case_result(
                registration_engine=registration_engine,
                case_id=case.case_id,
                signature=str(preparation.get("run_signature") or ""),
                candidate_name=candidate_name,
                selection_authority=authority,
            )
            if cached is not None:
                results.append(cached)
                continue
            results.append(
                self._run_case(
                    case=case,
                    preparation=preparation,
                    candidate_name=candidate_name,
                    selection_authority=authority,
                    initial_alignment_engine=initial_alignment_engine,
                    registration_engine=registration_engine,
                    assessor=assessor,
                    atlas_name=atlas_name,
                )
            )
        return results

    def summarize(
        self,
        case_results: Sequence[Mapping[str, Any]],
        *,
        inventory: BatchValidationInventory | None = None,
    ) -> dict[str, Any]:
        completed = [record for record in case_results if record.get("status") == "completed"]
        withheld = [record for record in case_results if record.get("status") == "withheld"]
        failed = [record for record in case_results if record.get("status") == "failed"]
        skipped = [record for record in case_results if record.get("status") == "skipped"]
        metric_names = (
            "foreground_dice",
            "foreground_jaccard",
            "foreground_precision",
            "foreground_recall",
            "mean_symmetric_surface_distance_mm",
            "hausdorff_95_mm",
            "gradient_magnitude_correlation_inside_overlap",
        )
        released_metrics: dict[str, Any] = {}
        for name in metric_names:
            values: list[float] = []
            for record in completed:
                qc = record.get("qc")
                qc_metrics = qc.get("metrics") if isinstance(qc, Mapping) else None
                value = qc_metrics.get(name) if isinstance(qc_metrics, Mapping) else None
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    numeric = float(value)
                    if math.isfinite(numeric):
                        values.append(numeric)
            if values:
                released_metrics[name] = self._numeric_summary(values)

        candidate_metric_values: dict[str, list[float]] = {
            "foreground_dice": [],
            "foreground_jaccard": [],
            "foreground_precision": [],
            "foreground_recall": [],
            "gradient_magnitude_correlation": [],
            "inverse_consistency_p95_mm": [],
            "sd_log_jacobian": [],
        }
        for record in (*completed, *withheld):
            harmonization = record.get("harmonization_qc")
            final = (
                harmonization.get("final_registration")
                if isinstance(harmonization, Mapping)
                else None
            )
            if not isinstance(final, Mapping):
                continue
            overlap = final.get("overlap")
            if isinstance(overlap, Mapping):
                for output_name, source_name in (
                    ("foreground_dice", "dice"),
                    ("foreground_jaccard", "jaccard"),
                    ("foreground_precision", "precision"),
                    ("foreground_recall", "recall"),
                ):
                    self._append_finite(
                        candidate_metric_values[output_name],
                        overlap.get(source_name),
                    )
            self._append_finite(
                candidate_metric_values["gradient_magnitude_correlation"],
                final.get("gradient_magnitude_correlation"),
            )
            inverse = final.get("inverse_consistency")
            if isinstance(inverse, Mapping):
                self._append_finite(
                    candidate_metric_values["inverse_consistency_p95_mm"],
                    inverse.get("percentile_95_error_mm"),
                )
            deformation = final.get("deformation_plausibility")
            if isinstance(deformation, Mapping):
                self._append_finite(
                    candidate_metric_values["sd_log_jacobian"],
                    deformation.get("sd_log_jacobian"),
                )
        candidate_metrics = {
            name: self._numeric_summary(values)
            for name, values in candidate_metric_values.items()
            if values
        }

        requested_count = len(case_results)
        exploratory = any(
            record.get("selection_authority")
            == "exploratory_top_qc_not_human_approved"
            for record in case_results
        )
        summary: dict[str, Any] = {
            "summary_format_version": 1,
            "scientific_status": (
                "exploratory_automatic_selection_not_human_approved"
                if exploratory
                else "reviewed_batch_benchmark_not_production_validation"
            ),
            "requested_case_count": requested_count,
            "completed_case_count": len(completed),
            "labels_withheld_case_count": len(withheld),
            "failed_case_count": len(failed),
            "skipped_case_count": len(skipped),
            "completion_fraction": (
                float(len(completed) / requested_count) if requested_count else 0.0
            ),
            "label_release_fraction": (
                float(len(completed) / (len(completed) + len(withheld) + len(failed)))
                if completed or withheld or failed
                else 0.0
            ),
            "aggregate_metrics": released_metrics,
            "aggregate_released_output_metrics": released_metrics,
            "aggregate_best_candidate_qc_metrics": candidate_metrics,
            "case_results": [self._compact_case_result(record) for record in case_results],
            "scientific_limitations": [
                "Automatic top-QC selection is not a substitute for expert visual approval."
                if exploratory
                else "Candidate choices must remain traceable to the recorded expert reviewer.",
                "Whole-brain overlap tests registration geometry, not 840-region anatomical accuracy.",
                "The source annotation IDs are intentionally ignored. Region-wise Dice requires "
                "independent expert annotations or landmarks defined for the Perens/Gubra output.",
                "The label-derived masks are cleaner than many future user-provided masks, so an "
                "external cohort remains necessary before production claims.",
                "Best-candidate QC metrics describe registration geometry before ensemble "
                "withholding; they are not equivalent to safely released regional labels.",
            ],
        }
        if inventory is not None:
            summary["dataset_fingerprint_sha256"] = inventory.dataset_fingerprint_sha256
            summary["dataset_case_count"] = len(inventory.cases)
        return summary

    def _run_case(
        self,
        *,
        case: BatchValidationCase,
        preparation: Mapping[str, Any],
        candidate_name: str,
        selection_authority: str,
        initial_alignment_engine: InitialAlignmentReviewEngine,
        registration_engine: BrainGlobeRegistrationEngine,
        assessor: Callable[..., dict[str, object]],
        atlas_name: str,
    ) -> dict[str, Any]:
        self._verify_case_identity(case)
        _, plan = initial_alignment_engine.build_plan(
            mri_path=case.mri_path,
            acquisition_metadata={
                "imaging_type": "T2-weighted MRI",
                "skull_stripped": True,
                "contrast_agent": False,
            },
        )
        saved_plan = preparation.get("plan")
        if not isinstance(saved_plan, Mapping) or dict(saved_plan) != plan.to_dict():
            raise BatchValidationError(
                f"Route plan changed after affine review for {case.case_id}"
            )
        report_path = Path(str(preparation.get("report_path") or "")).resolve()
        if not report_path.exists() or not report_path.is_file():
            raise BatchValidationError(
                f"Signed affine review report is missing for {case.case_id}"
            )
        run_signature = str(preparation.get("run_signature") or "")
        output_directory = self._registration_output_directory(
            registration_engine=registration_engine,
            case_id=case.case_id,
            signature=run_signature,
        )
        started = time.perf_counter()
        try:
            result = registration_engine.run(
                case_id=case.case_id,
                source_mri_path=case.mri_path,
                brain_mask_path=case.mask_path,
                plan=plan,
                output_directory=output_directory,
                approved_initial_alignment_report=report_path,
                approved_affine_candidate=candidate_name,
                locked_cache_only=True,
            )
            qc = assessor(
                source_mri=Path(result.prepared_mri_path),
                brain_mask=Path(result.prepared_mask_path),
                registered_reference=Path(result.registered_reference_path),
                transformed_labels=Path(result.transformed_labels_path),
                output_directory=Path(result.output_directory) / "qc",
                atlas_name=atlas_name,
                truth_mask_description=(
                    "published binary brain mask derived from the dataset annotation footprint"
                ),
                region_validation_note=(
                    "Region-wise Dice is not computed because the cohort does not provide an "
                    "independent expert segmentation in the Perens/Gubra ontology."
                ),
            )
            harmonization = self._load_optional_json(result.harmonization_report_path)
            record = {
                "case_id": case.case_id,
                "subject_id": case.subject_id,
                "status": "completed",
                "labels_status": harmonization.get("status") if harmonization else None,
                "selection_authority": selection_authority,
                "approved_affine_candidate": candidate_name,
                "duration_seconds": time.perf_counter() - started,
                "result": result.__dict__,
                "qc": qc,
                "harmonization_qc": self._harmonization_summary(harmonization),
                "brain_mask_source_path": case.annotation_mask_source_path,
                "region_wise_dice_reported": False,
                "cached": False,
                "error": None,
            }
        except Exception as exc:
            harmonization_path = output_directory / "brainreg" / "registration_harmonization.json"
            harmonization = self._load_optional_json(harmonization_path)
            report_status = str(harmonization.get("status") or "") if harmonization else ""
            record = {
                "case_id": case.case_id,
                "subject_id": case.subject_id,
                "status": "withheld" if report_status.startswith("labels_withheld") else "failed",
                "labels_status": report_status or None,
                "selection_authority": selection_authority,
                "approved_affine_candidate": candidate_name,
                "duration_seconds": time.perf_counter() - started,
                "result": None,
                "qc": None,
                "harmonization_qc": self._harmonization_summary(harmonization),
                "brain_mask_source_path": case.annotation_mask_source_path,
                "region_wise_dice_reported": False,
                "cached": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        output_directory.mkdir(parents=True, exist_ok=True)
        (output_directory / "batch_case_result.json").write_text(
            json.dumps(record, indent=2),
            encoding="utf-8",
        )
        return record

    def _validate_pair(
        self,
        *,
        subject_id: str,
        mri_path: Path,
        labels_path: Path,
    ) -> BatchValidationCase:
        try:
            mri_image = nib.load(str(mri_path), mmap=True)
            label_image = nib.load(str(labels_path), mmap=True)
            mri = np.asarray(mri_image.dataobj)
            labels = np.asarray(label_image.dataobj)
        except Exception as exc:
            raise BatchValidationError(
                f"Could not read NIfTI pair for subject {subject_id}"
            ) from exc
        if mri.ndim != 3 or labels.ndim != 3:
            raise BatchValidationError(f"Subject {subject_id} must contain two 3D volumes")
        if mri.shape != labels.shape:
            raise BatchValidationError(
                f"Subject {subject_id} MRI/labels shape mismatch: {mri.shape} vs {labels.shape}"
            )
        if not np.allclose(mri_image.affine, label_image.affine, rtol=0.0, atol=1e-4):
            raise BatchValidationError(
                f"Subject {subject_id} MRI/labels physical-space mismatch"
            )
        if not np.isfinite(mri).all() or not np.isfinite(labels).all():
            raise BatchValidationError(f"Subject {subject_id} contains nonfinite voxels")
        rounded = np.rint(labels)
        if not np.allclose(labels, rounded, rtol=0.0, atol=1e-4):
            raise BatchValidationError(
                f"Subject {subject_id} manual labels contain non-integer values"
            )
        integer_labels = rounded.astype(np.int64)
        if np.any(integer_labels < 0):
            raise BatchValidationError(f"Subject {subject_id} manual labels contain negatives")
        foreground_voxels = int(np.count_nonzero(integer_labels))
        if foreground_voxels == 0:
            raise BatchValidationError(f"Subject {subject_id} manual labels are empty")
        region_values = np.unique(integer_labels)
        source_nonzero_value_count = int(np.count_nonzero(region_values))
        spacing = tuple(float(value) for value in mri_image.header.get_zooms()[:3])
        if any(not math.isfinite(value) or value <= 0 for value in spacing):
            raise BatchValidationError(f"Subject {subject_id} has invalid voxel spacing")
        orientation = tuple(str(value) for value in nib.aff2axcodes(mri_image.affine))
        clean_subject = "".join(
            character.lower() if character.isalnum() else "_"
            for character in str(subject_id).strip()
        ).strip("_")
        if not clean_subject:
            raise BatchValidationError("A dataset subject identifier is empty or unsafe")
        return BatchValidationCase(
            case_id=f"bnl_{clean_subject}",
            subject_id=str(subject_id),
            mri_path=str(mri_path.resolve()),
            mask_path=str(labels_path.resolve()),
            annotation_mask_source_path=str(labels_path.resolve()),
            mri_sha256=self._sha256(mri_path),
            annotation_mask_source_sha256=self._sha256(labels_path),
            shape=tuple(int(value) for value in mri.shape),
            spacing_mm=spacing,
            orientation=orientation,  # type: ignore[arg-type]
            source_nonzero_value_count=source_nonzero_value_count,
            foreground_voxels=foreground_voxels,
        )

    def _verify_case_identity(self, case: BatchValidationCase) -> None:
        mri_path = Path(case.mri_path)
        mask_source_path = Path(case.annotation_mask_source_path)
        if self._sha256(mri_path) != case.mri_sha256:
            raise BatchValidationError(f"MRI fingerprint changed for {case.case_id}")
        if self._sha256(mask_source_path) != case.annotation_mask_source_sha256:
            raise BatchValidationError(f"Brain-mask source fingerprint changed for {case.case_id}")

    def _case_from_dict(self, value: Mapping[str, Any]) -> BatchValidationCase:
        try:
            annotation_mask_source_path = str(
                value.get("annotation_mask_source_path")
                or value.get("ground_truth_labels_path")
                or value["mask_path"]
            )
            annotation_mask_source_sha256 = str(
                value.get("annotation_mask_source_sha256")
                or value.get("labels_sha256")
                or ""
            )
            source_nonzero_value_count = int(
                value.get("source_nonzero_value_count")
                if value.get("source_nonzero_value_count") is not None
                else value["manual_region_count"]
            )
            return BatchValidationCase(
                case_id=str(value["case_id"]),
                subject_id=str(value["subject_id"]),
                mri_path=str(value["mri_path"]),
                mask_path=str(value["mask_path"]),
                annotation_mask_source_path=annotation_mask_source_path,
                mri_sha256=str(value["mri_sha256"]),
                annotation_mask_source_sha256=annotation_mask_source_sha256,
                shape=tuple(int(item) for item in value["shape"]),
                spacing_mm=tuple(float(item) for item in value["spacing_mm"]),
                orientation=tuple(str(item) for item in value["orientation"]),
                source_nonzero_value_count=source_nonzero_value_count,
                foreground_voxels=int(value["foreground_voxels"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise BatchValidationError("Prepared validation case record is invalid") from exc

    def _registration_output_directory(
        self,
        *,
        registration_engine: BrainGlobeRegistrationEngine,
        case_id: str,
        signature: str,
    ) -> Path:
        if len(signature) < 16:
            raise BatchValidationError(f"Initial-alignment signature is invalid for {case_id}")
        root = (
            Path(registration_engine.results_root)
            / f"case_{case_id}"
            / "registration"
        )
        base = root / signature[:16]
        if not base.exists() or not any(base.iterdir()):
            return base.resolve()
        for index in range(1, 1000):
            candidate = root / f"{signature[:16]}-retry{index}"
            if not candidate.exists() or not any(candidate.iterdir()):
                return candidate.resolve()
        raise BatchValidationError(f"Too many registration retries exist for {case_id}")

    def _cached_case_result(
        self,
        *,
        registration_engine: BrainGlobeRegistrationEngine,
        case_id: str,
        signature: str,
        candidate_name: str,
        selection_authority: str,
    ) -> dict[str, Any] | None:
        if len(signature) < 16:
            return None
        root = (
            Path(registration_engine.results_root)
            / f"case_{case_id}"
            / "registration"
        )
        if not root.exists() or not root.is_dir():
            return None
        result_paths = sorted(
            root.glob(f"{signature[:16]}*/batch_case_result.json"),
            key=lambda path: path.stat().st_mtime_ns,
            reverse=True,
        )
        for result_path in result_paths:
            record = self._load_optional_json(result_path)
            if record is None:
                continue
            if record.get("status") not in {"completed", "withheld"}:
                continue
            if record.get("case_id") != case_id:
                continue
            if record.get("approved_affine_candidate") != candidate_name:
                continue
            if record.get("selection_authority") != selection_authority:
                continue
            return {**record, "cached": True}
        return None

    def _harmonization_summary(
        self,
        report: Mapping[str, Any] | None,
    ) -> dict[str, Any] | None:
        if report is None:
            return None
        final = report.get("final_registration")
        uncertainty = report.get("registration_uncertainty")
        orientation = report.get("orientation_verification")
        attempts = report.get("deformable_attempts")
        return {
            "status": report.get("status"),
            "final_registration": self._compact_assessment(final),
            "registration_uncertainty": (
                {
                    "accepted": uncertainty.get("accepted"),
                    "candidate_names": uncertainty.get("candidate_names"),
                    "selected_candidate_name": uncertainty.get(
                        "selected_candidate_name"
                    ),
                    "ensemble_size": uncertainty.get("ensemble_size"),
                    "required_votes": uncertainty.get("required_votes"),
                    "unanimous_voxel_fraction": uncertainty.get(
                        "unanimous_voxel_fraction"
                    ),
                    "strict_majority_voxel_fraction": uncertainty.get(
                        "strict_majority_voxel_fraction"
                    ),
                    "released_foreground_fraction": uncertainty.get(
                        "released_foreground_fraction"
                    ),
                    "pairwise_agreement": uncertainty.get("pairwise_agreement"),
                    "reasons": uncertainty.get("reasons"),
                }
                if isinstance(uncertainty, Mapping)
                else None
            ),
            "deformable_attempts": [
                {
                    "attempt_name": attempt.get("attempt_name"),
                    "candidate_name": attempt.get("candidate_name"),
                    "variant_name": attempt.get("variant_name"),
                    "similarity": (
                        attempt.get("similarity", {}).get("name")
                        if isinstance(attempt.get("similarity"), Mapping)
                        else None
                    ),
                    "status": attempt.get("status"),
                    "score": attempt.get("score"),
                    "assessment": self._compact_assessment(
                        attempt.get("assessment")
                    ),
                }
                for attempt in attempts
                if isinstance(attempt, Mapping)
            ]
            if isinstance(attempts, list)
            else [],
            "orientation_selection": (
                {
                    "declared_orientation": orientation.get("declared_orientation"),
                    "selected_orientation": orientation.get("selected_orientation"),
                    "best_hypothesis": orientation.get("best_hypothesis"),
                    "score_gain_over_declared": orientation.get(
                        "score_gain_over_declared"
                    ),
                }
                if isinstance(orientation, Mapping)
                else None
            ),
        }

    def _compact_assessment(self, value: Any) -> dict[str, Any] | None:
        if not isinstance(value, Mapping):
            return None
        deformation = value.get("deformation_plausibility")
        inverse = value.get("inverse_consistency")
        return {
            "labels_released": value.get("labels_released"),
            "overlap": value.get("overlap") if isinstance(value.get("overlap"), Mapping) else None,
            "gradient_magnitude_correlation": value.get(
                "gradient_magnitude_correlation"
            ),
            "deformation_plausibility": (
                {
                    "accepted": deformation.get("accepted"),
                    "nonpositive_jacobian_fraction": deformation.get(
                        "nonpositive_jacobian_fraction"
                    ),
                    "nonfinite_deformation_fraction": deformation.get(
                        "nonfinite_deformation_fraction"
                    ),
                    "relative_jacobian_percentile_01": deformation.get(
                        "relative_jacobian_percentile_01"
                    ),
                    "relative_jacobian_percentile_99": deformation.get(
                        "relative_jacobian_percentile_99"
                    ),
                    "sd_log_jacobian": deformation.get("sd_log_jacobian"),
                    "residual_displacement_p95_mm": deformation.get(
                        "residual_displacement_p95_mm"
                    ),
                    "reasons": deformation.get("reasons"),
                }
                if isinstance(deformation, Mapping)
                else None
            ),
            "inverse_consistency": (
                {
                    "accepted": inverse.get("accepted"),
                    "mean_error_mm": inverse.get("mean_error_mm"),
                    "percentile_95_error_mm": inverse.get(
                        "percentile_95_error_mm"
                    ),
                    "allowed_percentile_95_error_mm": inverse.get(
                        "allowed_percentile_95_error_mm"
                    ),
                    "reasons": inverse.get("reasons"),
                }
                if isinstance(inverse, Mapping)
                else None
            ),
            "reasons": value.get("reasons"),
        }

    def _compact_case_result(self, record: Mapping[str, Any]) -> dict[str, Any]:
        qc = record.get("qc")
        qc_metrics = qc.get("metrics") if isinstance(qc, Mapping) else None
        harmonization = record.get("harmonization_qc")
        compact_harmonization = None
        if isinstance(harmonization, Mapping):
            compact_harmonization = {
                "status": harmonization.get("status"),
                "final_registration": self._compact_assessment(
                    harmonization.get("final_registration")
                ),
                "registration_uncertainty": None,
                "orientation_selection": harmonization.get("orientation_selection"),
                "deformable_attempts": harmonization.get("deformable_attempts", []),
            }
            uncertainty = harmonization.get("registration_uncertainty")
            if isinstance(uncertainty, Mapping):
                compact_harmonization["registration_uncertainty"] = {
                    "accepted": uncertainty.get("accepted"),
                    "candidate_names": uncertainty.get("candidate_names"),
                    "selected_candidate_name": uncertainty.get(
                        "selected_candidate_name"
                    ),
                    "ensemble_size": uncertainty.get("ensemble_size"),
                    "strict_majority_voxel_fraction": uncertainty.get(
                        "strict_majority_voxel_fraction"
                    ),
                    "released_foreground_fraction": uncertainty.get(
                        "released_foreground_fraction"
                    ),
                    "reasons": uncertainty.get("reasons"),
                }
        return {
            "case_id": record.get("case_id"),
            "subject_id": record.get("subject_id"),
            "status": record.get("status"),
            "labels_status": record.get("labels_status"),
            "selection_authority": record.get("selection_authority"),
            "approved_affine_candidate": record.get("approved_affine_candidate"),
            "duration_seconds": record.get("duration_seconds"),
            "released_output_metrics": qc_metrics,
            "harmonization_qc": compact_harmonization,
            "region_wise_dice_reported": record.get("region_wise_dice_reported"),
            "cached": record.get("cached", False),
            "error": record.get("error"),
        }

    def _numeric_summary(self, values: Sequence[float]) -> dict[str, float | int]:
        return {
            "n": len(values),
            "mean": statistics.fmean(values),
            "median": statistics.median(values),
            "minimum": min(values),
            "maximum": max(values),
            "standard_deviation": statistics.stdev(values) if len(values) > 1 else 0.0,
        }

    def _append_finite(self, destination: list[float], value: Any) -> None:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            numeric = float(value)
            if math.isfinite(numeric):
                destination.append(numeric)

    def _load_optional_json(
        self,
        path: str | Path | None,
    ) -> dict[str, Any] | None:
        if path is None:
            return None
        selected = Path(path)
        if not selected.exists() or not selected.is_file():
            return None
        try:
            value = json.loads(selected.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return value if isinstance(value, dict) else None

    def _mapping(self, value: Any, description: str) -> Mapping[str, Any]:
        if not isinstance(value, Mapping):
            raise BatchValidationError(f"{description.capitalize()} is missing or invalid")
        return value

    def _insert_unique(
        self,
        destination: dict[str, Path],
        key: str,
        path: Path,
        description: str,
    ) -> None:
        if not key:
            raise BatchValidationError(f"Dataset contains an unnamed {description} file")
        if key in destination:
            raise BatchValidationError(
                f"Dataset contains duplicate {description} files for subject {key}"
            )
        destination[key] = path

    def _nifti_stem(self, file_name: str) -> str | None:
        lowered = file_name.casefold()
        if lowered.endswith(".nii.gz"):
            return file_name[:-7]
        if lowered.endswith(".nii"):
            return file_name[:-4]
        return None

    def _sha256(self, path: Path) -> str:
        if not path.exists() or not path.is_file():
            raise BatchValidationError(f"Validation input is missing: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
