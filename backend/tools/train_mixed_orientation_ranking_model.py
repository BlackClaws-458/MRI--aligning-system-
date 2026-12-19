from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np


BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.engines.orientation_ranking_model import (  # noqa: E402
    OrientationFeatureConfig,
    OrientationRankingModel,
    OrientationRankingModelError,
    OrientationTrainingSubject,
)
from tools.train_orientation_ranking_model import (  # noqa: E402
    evaluate_frozen_model,
    load_training_subject,
)


MOUSE_PATTERN = re.compile(r"mouse(?P<mouse_id>\d+)", re.IGNORECASE)
DEFAULT_OUTPUT_DIRECTORY = BACKEND_ROOT / "data" / "orientation_model"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train the mixed-resolution experimental orientation ranker with "
            "mouse-group-held-out validation."
        )
    )
    parser.add_argument("--bnl-mask-directory", type=Path, required=True)
    parser.add_argument("--thick-mask-directory", type=Path, required=True)
    parser.add_argument("--grid-size", type=int, default=16)
    parser.add_argument("--ridge-strength", type=float, default=5.0)
    parser.add_argument(
        "--additional-external-mask",
        type=Path,
        action="append",
        default=[],
        help="Optional mask used only for frozen-model external evaluation.",
    )
    parser.add_argument(
        "--output-model",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY / "orientation_ranker_v2.npz",
    )
    parser.add_argument(
        "--output-report",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY / "orientation_ranker_v2_report.json",
    )
    return parser.parse_args()


def _mouse_group(path: Path) -> str | None:
    match = MOUSE_PATTERN.search(path.name)
    return f"adult_mouse_{int(match.group('mouse_id'))}" if match else None


def _rank_summary(ranks: Sequence[int]) -> dict[str, Any]:
    counts = Counter(ranks)
    total = len(ranks)
    return {
        "sample_count": total,
        "top_1_accuracy": sum(rank <= 1 for rank in ranks) / total,
        "top_3_accuracy": sum(rank <= 3 for rank in ranks) / total,
        "top_5_accuracy": sum(rank <= 5 for rank in ranks) / total,
        "mean_reciprocal_rank": float(np.mean([1.0 / rank for rank in ranks])),
        "rank_histogram": {
            str(rank): counts.get(rank, 0) for rank in range(1, 25)
        },
    }


def evaluate_leave_one_mouse_group_out(
    *,
    anchor_subjects: Sequence[OrientationTrainingSubject],
    grouped_subjects: Sequence[tuple[OrientationTrainingSubject, str]],
    feature_matrices: dict[str, np.ndarray],
    feature_config: OrientationFeatureConfig,
    ridge_strength: float,
) -> dict[str, Any]:
    groups = sorted({group for _, group in grouped_subjects})
    labels_per_subject = np.arange(24, dtype=np.int64)
    all_ranks: list[int] = []
    group_results: list[dict[str, Any]] = []
    for held_out_group in groups:
        training_subjects = list(anchor_subjects) + [
            subject
            for subject, group in grouped_subjects
            if group != held_out_group
        ]
        held_out_subjects = [
            subject
            for subject, group in grouped_subjects
            if group == held_out_group
        ]
        model = OrientationRankingModel.fit_precomputed(
            np.vstack(
                [feature_matrices[subject.subject_id] for subject in training_subjects]
            ),
            np.tile(labels_per_subject, len(training_subjects)),
            feature_config=feature_config,
            ridge_strength=ridge_strength,
            solver="diagonal_centroid",
            subject_count=len(training_subjects),
            metadata={"held_out_mouse_group": held_out_group},
        )
        group_ranks: list[int] = []
        for subject in held_out_subjects:
            for expected_index, expected in enumerate(model.orientations):
                ranking = model.rank_features(
                    feature_matrices[subject.subject_id][expected_index],
                    limit=24,
                    minimum_top_probability=0.0,
                    minimum_top_two_margin=0.0,
                )
                ordered = [candidate.orientation for candidate in ranking.candidates]
                group_ranks.append(ordered.index(expected) + 1)
        all_ranks.extend(group_ranks)
        group_results.append(
            {
                "mouse_group": held_out_group,
                "scan_count": len(held_out_subjects),
                **_rank_summary(group_ranks),
            }
        )
    return {
        "split_strategy": "leave_one_identified_mouse_group_out",
        "leakage_control": (
            "All repeated scans sharing one explicit mouse number are held out together."
        ),
        "anchor_cohort_role": (
            "The 11 BNL masks remain training anchors; only thick-slice mouse groups "
            "are scored in this validation."
        ),
        "held_out_mouse_group_count": len(groups),
        **_rank_summary(all_ranks),
        "groups": group_results,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    args = _parse_args()
    bnl_paths = sorted(args.bnl_mask_directory.glob("Atlas_*invivo.nii"))
    thick_paths = sorted(args.thick_mask_directory.glob("*.nii*"))
    identified_paths = [path for path in thick_paths if _mouse_group(path) is not None]
    anonymous_paths = [path for path in thick_paths if _mouse_group(path) is None]
    if len(bnl_paths) < 8 or len(identified_paths) < 20 or not anonymous_paths:
        raise OrientationRankingModelError(
            "Mixed training requires BNL, identified thick-slice, and anonymous holdout masks"
        )

    bnl_subjects = [load_training_subject(path) for path in bnl_paths]
    thick_subjects = [load_training_subject(path) for path in identified_paths]
    anonymous_subjects = [load_training_subject(path) for path in anonymous_paths]
    grouped_subjects = [
        (subject, _mouse_group(path) or "")
        for subject, path in zip(thick_subjects, identified_paths)
    ]
    training_subjects = [*bnl_subjects, *thick_subjects]
    identifiers = [subject.subject_id for subject in training_subjects]
    if len(identifiers) != len(set(identifiers)):
        raise OrientationRankingModelError("Mixed dataset contains duplicate scan identifiers")

    feature_config = OrientationFeatureConfig(grid_size=args.grid_size)
    feature_matrices = {
        subject.subject_id: OrientationRankingModel.extract_subject_feature_matrix(
            subject,
            feature_config=feature_config,
        )
        for subject in training_subjects
    }
    grouped_evaluation = evaluate_leave_one_mouse_group_out(
        anchor_subjects=bnl_subjects,
        grouped_subjects=grouped_subjects,
        feature_matrices=feature_matrices,
        feature_config=feature_config,
        ridge_strength=args.ridge_strength,
    )
    final_model = OrientationRankingModel.fit_precomputed(
        np.vstack([feature_matrices[subject.subject_id] for subject in training_subjects]),
        np.tile(np.arange(24, dtype=np.int64), len(training_subjects)),
        feature_config=feature_config,
        ridge_strength=args.ridge_strength,
        solver="diagonal_centroid",
        subject_count=len(training_subjects),
        metadata={
            "model_generation": 2,
            "bnl_scan_count": len(bnl_subjects),
            "thick_slice_scan_count": len(thick_subjects),
            "identified_thick_slice_mouse_count": len(
                {group for _, group in grouped_subjects}
            ),
            "production_approved": False,
        },
    )
    model_path = final_model.save(args.output_model)
    anonymous_evaluation = evaluate_frozen_model(final_model, anonymous_subjects)
    additional_external_evaluation = None
    if args.additional_external_mask:
        additional_external_subjects = [
            load_training_subject(path) for path in args.additional_external_mask
        ]
        additional_external_evaluation = evaluate_frozen_model(
            final_model,
            additional_external_subjects,
        )
    additional_external_passed = (
        additional_external_evaluation is None
        or additional_external_evaluation["top_3_accuracy"] >= 0.95
    )
    deployment_decision = (
        "continue_experimental_validation"
        if grouped_evaluation["top_3_accuracy"] >= 0.95
        and anonymous_evaluation["top_3_accuracy"] >= 0.95
        and additional_external_passed
        else "do_not_integrate"
    )
    report = {
        "schema_version": 1,
        "status": "experimental_not_production_approved",
        "deployment_decision": deployment_decision,
        "model": {
            "generation": 2,
            "solver": "diagonal_centroid",
            "input": "user-supplied binary brain mask and voxel spacing",
            "output": "ranking of 24 proper rotations",
        },
        "training_data": {
            "bnl_scan_count": len(bnl_subjects),
            "identified_thick_slice_scan_count": len(thick_subjects),
            "identified_thick_slice_mouse_count": len(
                {group for _, group in grouped_subjects}
            ),
            "anonymous_masks_excluded_from_training": len(anonymous_subjects),
        },
        "grouped_evaluation": grouped_evaluation,
        "anonymous_external_evaluation": anonymous_evaluation,
        "additional_external_evaluation": additional_external_evaluation,
        "artifact": {
            "filename": model_path.name,
            "sha256": _sha256(model_path),
        },
        "limitations": [
            "The local thick-slice dataset provenance has not been independently audited.",
            "NIfTI affine canonicalization supplies experimental orientation truth.",
            "This model does not replace Gubra affine verification or user confirmation.",
            "No atlas labels may be released from model output alone.",
        ],
    }
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "deployment_decision": deployment_decision,
                "grouped_top_1": grouped_evaluation["top_1_accuracy"],
                "grouped_top_3": grouped_evaluation["top_3_accuracy"],
                "grouped_top_5": grouped_evaluation["top_5_accuracy"],
                "anonymous_top_1": anonymous_evaluation["top_1_accuracy"],
                "anonymous_top_3": anonymous_evaluation["top_3_accuracy"],
                "anonymous_top_5": anonymous_evaluation["top_5_accuracy"],
                "additional_external_top_3": (
                    additional_external_evaluation["top_3_accuracy"]
                    if additional_external_evaluation is not None
                    else None
                ),
                "report": str(args.output_report),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except OrientationRankingModelError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
