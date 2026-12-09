from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


BACKEND_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import Settings  # noqa: E402
from app.engines.initial_alignment_review_engine import (  # noqa: E402
    InitialAlignmentReviewEngine,
)
from app.engines.locked_reference_engine import LockedReferenceEngine  # noqa: E402
from app.engines.orientation_confirmation_engine import (  # noqa: E402
    OrientationConfirmationEngine,
)


DEFAULT_DATA_ROOT = (
    Path.home()
    / "Downloads"
    / "BNL_NHMFL_In-vivo"
    / "BNL_NHMFL_In-vivo"
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare the signed, affine-only Perens/Gubra initial-alignment review "
            "used by the web workflow."
        )
    )
    parser.add_argument(
        "--mri",
        type=Path,
        default=DEFAULT_DATA_ROOT / "C57_ab1_invivo.nii",
    )
    parser.add_argument(
        "--mask",
        type=Path,
        default=DEFAULT_DATA_ROOT / "Atlas_ab1_invivo.nii",
        help="Binary mask or label volume; every finite nonzero voxel is treated as brain.",
    )
    parser.add_argument("--case-id", default="ab1_gubra_initial_alignment_v1")
    parser.add_argument(
        "--results-root",
        type=Path,
        default=BACKEND_ROOT / "storage" / "initial_alignment_validation",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    settings = Settings.from_environment()
    locked_reference = LockedReferenceEngine(
        runtime_root=settings.locked_reference_runtime_root,
        lock_manifest_path=settings.locked_reference_manifest_path,
    ).validate()
    orientation = OrientationConfirmationEngine().create_proposal(
        mri_path=args.mri,
        mask_path=args.mask,
    )
    engine = InitialAlignmentReviewEngine(
        results_root=args.results_root,
        brainreg_python_executable=settings.brainglobe_python_executable,
        brainglobe_config_dir=settings.brainglobe_config_dir,
        atlas_cache_root=(
            settings.locked_reference_runtime_root / "harmonized_atlases"
        ),
        locked_reference=locked_reference,
    )
    result = engine.prepare(
        case_id=args.case_id,
        mri_path=args.mri,
        mask_path=args.mask,
        orientation_signature=orientation.signature,
        acquisition_metadata={
            "imaging_type": "T2-weighted MRI",
            "skull_stripped": True,
            "contrast_agent": False,
        },
    )
    preview_directory = Path(result.output_directory) / "review_previews"
    preview_directory.mkdir(parents=True, exist_ok=True)
    record = result.to_dict()
    for candidate in result.candidates:
        candidate_name = str(candidate["name"])
        for plane in engine.PLANES:
            preview = engine.render_preview(
                alignment_record=record,
                candidate_name=candidate_name,
                plane=plane,
                expected_signature=result.run_signature,
            )
            (preview_directory / f"{candidate_name}_{plane}.png").write_bytes(
                preview
            )

    summary = {
        "case_id": args.case_id,
        "status": result.status,
        "reference_id": locked_reference.reference_id,
        "reference_fingerprint": locked_reference.fingerprint_sha256,
        "orientation": orientation.to_dict(),
        "run_signature": result.run_signature,
        "candidate_count": len(result.candidates),
        "candidates": [
            {
                "rank": candidate.get("rank"),
                "name": candidate.get("name"),
                "score": candidate.get("score"),
                "mask_overlap": candidate.get("overlap"),
                "geometry": candidate.get("geometry"),
            }
            for candidate in result.candidates
        ],
        "report_path": result.report_path,
        "preview_directory": str(preview_directory.resolve()),
        "failure_reason": result.failure_reason,
    }
    summary_path = Path(result.output_directory) / "validation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if result.status == "ready" else 2


if __name__ == "__main__":
    raise SystemExit(main())
