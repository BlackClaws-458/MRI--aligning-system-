from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


BACKEND_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import Settings  # noqa: E402
from app.engines.batch_validation_engine import (  # noqa: E402
    BatchValidationEngine,
    BatchValidationError,
)
from app.engines.brainglobe_registration_engine import (  # noqa: E402
    BrainGlobeRegistrationEngine,
)
from app.engines.initial_alignment_review_engine import (  # noqa: E402
    InitialAlignmentReviewEngine,
)
from app.engines.locked_reference_engine import LockedReferenceEngine  # noqa: E402
from tools.assess_brainglobe_ccfv3_proof import assess  # noqa: E402


DEFAULT_DATASET_ROOT = (
    PROJECT_ROOT
    / "references"
    / "ma-in-vivo"
    / "package"
    / "BNL_NHMFL_In-vivo"
)
DEFAULT_RESULTS_ROOT = BACKEND_ROOT / "storage" / "batch_validation" / "bnl_gubra_v1"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Inventory and batch-test the locked Perens/Gubra route on the published "
            "BNL/NHMFL in-vivo C57BL/6J MRI cohort."
        )
    )
    parser.add_argument(
        "--phase",
        choices=("inventory", "prepare", "run", "summarize", "all-exploratory"),
        default="inventory",
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument(
        "--case",
        dest="case_ids",
        action="append",
        help="Run one subject ID or case ID. Repeat to select multiple cases.",
    )
    parser.add_argument(
        "--approvals",
        type=Path,
        help="Approval JSON for the run phase. Defaults to <results-root>/approvals.json.",
    )
    parser.add_argument(
        "--allow-exploratory-auto-selection",
        action="store_true",
        help=(
            "Allow rank-1 QC candidates without a human reviewer. Results are marked "
            "exploratory and are not scientist-approved."
        ),
    )
    return parser.parse_args()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def _load_json(path: Path, description: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BatchValidationError(f"{description} is missing or invalid: {path}") from exc
    if not isinstance(value, dict):
        raise BatchValidationError(f"{description} must contain a JSON object: {path}")
    return value


def _runtime_engines(
    *,
    results_root: Path,
) -> tuple[
    InitialAlignmentReviewEngine,
    BrainGlobeRegistrationEngine,
    str,
    str,
]:
    settings = Settings.from_environment()
    locked_reference = LockedReferenceEngine(
        runtime_root=settings.locked_reference_runtime_root,
        lock_manifest_path=settings.locked_reference_manifest_path,
    ).validate()
    cache_root = settings.locked_reference_runtime_root / "harmonized_atlases"
    initial_engine = InitialAlignmentReviewEngine(
        results_root=results_root,
        brainreg_python_executable=settings.brainglobe_python_executable,
        brainglobe_config_dir=settings.brainglobe_config_dir,
        atlas_cache_root=cache_root,
        locked_reference=locked_reference,
    )
    registration_engine = BrainGlobeRegistrationEngine(
        results_root=results_root,
        brainreg_executable=(
            settings.brainglobe_python_executable.parent / "brainreg.exe"
        ),
        brainglobe_config_dir=settings.brainglobe_config_dir,
        python_executable=settings.brainglobe_python_executable,
        atlas_cache_root=cache_root,
    )
    return (
        initial_engine,
        registration_engine,
        locked_reference.atlas_name,
        locked_reference.fingerprint_sha256,
    )


def _filter_preparations(
    records: list[dict[str, Any]],
    case_ids: list[str] | None,
) -> list[dict[str, Any]]:
    if not case_ids:
        return records
    requested = {str(value).casefold() for value in case_ids}
    selected: list[dict[str, Any]] = []
    matched: set[str] = set()
    for record in records:
        case = record.get("case")
        if not isinstance(case, dict):
            continue
        identifiers = {
            str(case.get("case_id", "")).casefold(),
            str(case.get("subject_id", "")).casefold(),
        }
        matches = requested & identifiers
        if matches:
            selected.append(record)
            matched.update(matches)
    missing = sorted(requested - matched)
    if missing:
        raise BatchValidationError(
            "Requested cases are absent from the preparation file: "
            + ", ".join(missing)
        )
    return selected


def main() -> int:
    args = _parse_args()
    results_root = args.results_root.resolve()
    results_root.mkdir(parents=True, exist_ok=True)
    engine = BatchValidationEngine(expected_case_count=11)
    inventory = engine.discover_dataset(args.dataset_root)
    manifest_path = results_root / "cohort_manifest.json"
    _write_json(manifest_path, inventory.to_dict())

    if args.phase == "inventory":
        print(
            json.dumps(
                {
                    "status": "inventory_valid",
                    "case_count": len(inventory.cases),
                    "dataset_fingerprint_sha256": inventory.dataset_fingerprint_sha256,
                    "manifest": str(manifest_path),
                },
                indent=2,
            )
        )
        return 0

    preparation_path = results_root / "preparations.json"
    approval_path = (args.approvals or results_root / "approvals.json").resolve()
    case_results_path = results_root / "case_results.json"
    summary_path = results_root / "batch_summary.json"

    initial_engine, registration_engine, atlas_name, reference_fingerprint = (
        _runtime_engines(results_root=results_root)
    )

    if args.phase in {"prepare", "all-exploratory"}:
        selected_cases = engine.select_cases(inventory, args.case_ids)
        preparations = engine.prepare_cases(
            cases=selected_cases,
            initial_alignment_engine=initial_engine,
        )
        preparation_document = {
            "preparation_format_version": 1,
            "dataset_fingerprint_sha256": inventory.dataset_fingerprint_sha256,
            "reference_fingerprint_sha256": reference_fingerprint,
            "records": preparations,
        }
        _write_json(preparation_path, preparation_document)
        approvals = engine.create_approval_template(preparations)
        if args.phase == "all-exploratory":
            if not args.allow_exploratory_auto_selection:
                raise BatchValidationError(
                    "all-exploratory requires --allow-exploratory-auto-selection"
                )
            approvals = engine.approve_top_candidates_for_exploration(approvals)
        _write_json(approval_path, approvals)
        if args.phase == "prepare":
            print(
                json.dumps(
                    {
                        "status": "awaiting_candidate_review",
                        "prepared_case_count": len(preparations),
                        "preparations": str(preparation_path),
                        "approvals": str(approval_path),
                    },
                    indent=2,
                )
            )
            return 0
    else:
        preparation_document = _load_json(preparation_path, "preparation record")
        if (
            preparation_document.get("dataset_fingerprint_sha256")
            != inventory.dataset_fingerprint_sha256
        ):
            raise BatchValidationError(
                "Dataset fingerprint changed after affine preparation"
            )
        if preparation_document.get("reference_fingerprint_sha256") != reference_fingerprint:
            raise BatchValidationError(
                "Locked reference fingerprint changed after affine preparation"
            )
        raw_records = preparation_document.get("records")
        if not isinstance(raw_records, list):
            raise BatchValidationError("Preparation record does not contain a case list")
        preparations = [record for record in raw_records if isinstance(record, dict)]

    preparations = _filter_preparations(preparations, args.case_ids)

    if args.phase == "summarize":
        existing = _load_json(case_results_path, "case results")
        raw_case_results = existing.get("records")
        if not isinstance(raw_case_results, list):
            raise BatchValidationError("Case results do not contain a record list")
        case_results = [record for record in raw_case_results if isinstance(record, dict)]
    else:
        approvals = _load_json(approval_path, "candidate approvals")
        case_results = engine.run_approved_cases(
            preparation_records=preparations,
            approvals=approvals,
            initial_alignment_engine=initial_engine,
            registration_engine=registration_engine,
            assessor=assess,
            atlas_name=atlas_name,
        )
        _write_json(
            case_results_path,
            {
                "case_results_format_version": 1,
                "dataset_fingerprint_sha256": inventory.dataset_fingerprint_sha256,
                "reference_fingerprint_sha256": reference_fingerprint,
                "records": case_results,
            },
        )

    summary = engine.summarize(case_results, inventory=inventory)
    summary["reference_fingerprint_sha256"] = reference_fingerprint
    summary["atlas_name"] = atlas_name
    _write_json(summary_path, summary)
    print(
        json.dumps(
            {
                "status": "batch_complete",
                "scientific_status": summary["scientific_status"],
                "requested_case_count": summary["requested_case_count"],
                "completed_case_count": summary["completed_case_count"],
                "labels_withheld_case_count": summary["labels_withheld_case_count"],
                "failed_case_count": summary["failed_case_count"],
                "summary": str(summary_path),
                "case_results": str(case_results_path),
            },
            indent=2,
        )
    )
    return 0 if not summary["failed_case_count"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
