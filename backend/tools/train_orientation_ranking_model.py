from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import nibabel as nib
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
DEFAULT_OUTPUT_DIRECTORY = BACKEND_ROOT / "data" / "orientation_model"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train and subject-held-out validate the experimental 24-rotation "
            "brain-mask orientation ranker."
        )
    )
    parser.add_argument("--mask-directory", type=Path, required=True)
    parser.add_argument("--mask-pattern", default="Atlas_*invivo.nii")
    parser.add_argument(
        "--output-model",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY / "orientation_ranker_v1.npz",
    )
    parser.add_argument(
        "--output-report",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY / "orientation_ranker_v1_report.json",
    )
    parser.add_argument("--grid-size", type=int, default=16)
    parser.add_argument("--ridge-strength", type=float, default=5.0)
    parser.add_argument(
        "--solver",
        choices=("ridge_dual", "diagonal_centroid"),
        default="ridge_dual",
    )
    parser.add_argument(
        "--external-mask-directory",
        type=Path,
        help=(
            "Optional independent mask directory used only after model fitting. "
            "These subjects never enter training."
        ),
    )
    parser.add_argument("--external-mask-pattern", default="*.nii*")
    parser.add_argument(
        "--minimum-subjects",
        type=int,
        default=8,
        help="Refuse evaluation when fewer independent mice are available.",
    )
    return parser.parse_args()


def load_training_subject(path: Path) -> OrientationTrainingSubject:
    try:
        source = nib.load(str(path), mmap=True)
        canonical = nib.as_closest_canonical(source)
        values = np.asanyarray(canonical.dataobj)
        while values.ndim > 3:
            values = values[..., 0]
        binary = np.isfinite(values) & (values != 0)
        spacing = tuple(float(value) for value in canonical.header.get_zooms()[:3])
    except Exception as exc:
        raise OrientationRankingModelError(
            f"Could not load orientation training mask: {path}"
        ) from exc
    subject_id = path.name
    for suffix in (".nii.gz", ".nii"):
        if subject_id.casefold().endswith(suffix):
            subject_id = subject_id[: -len(suffix)]
            break
    if subject_id.casefold().startswith("atlas_"):
        subject_id = subject_id[6:]
    if subject_id.casefold().endswith("_invivo"):
        subject_id = subject_id[:-7]
    return OrientationTrainingSubject(
        subject_id=subject_id,
        canonical_mask=binary,
        canonical_spacing_mm=spacing,  # type: ignore[arg-type]
    )


def evaluate_leave_one_subject_out(
    subjects: Sequence[OrientationTrainingSubject],
    *,
    feature_config: OrientationFeatureConfig,
    ridge_strength: float,
    solver: str = "ridge_dual",
    feature_matrices: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    orientations = OrientationRankingModel.orientation_classes()
    rank_counts: Counter[int] = Counter()
    class_misses: Counter[str] = Counter()
    subject_results: list[dict[str, Any]] = []
    cached_features = feature_matrices or {
        subject.subject_id: OrientationRankingModel.extract_subject_feature_matrix(
            subject,
            feature_config=feature_config,
        )
        for subject in subjects
    }
    labels_per_subject = np.arange(len(orientations), dtype=np.int64)

    for held_out in subjects:
        training = [
            subject for subject in subjects if subject.subject_id != held_out.subject_id
        ]
        training_features = np.vstack(
            [cached_features[subject.subject_id] for subject in training]
        )
        training_labels = np.tile(labels_per_subject, len(training))
        model = OrientationRankingModel.fit_precomputed(
            training_features,
            training_labels,
            feature_config=feature_config,
            ridge_strength=ridge_strength,
            solver=solver,
            subject_count=len(training),
            metadata={"validation_fold_held_out_subject": held_out.subject_id},
        )
        held_out_ranks: list[int] = []
        mistakes: list[dict[str, Any]] = []
        for class_index, expected in enumerate(orientations):
            ranking = model.rank_features(
                cached_features[held_out.subject_id][class_index],
                limit=24,
                minimum_top_probability=0.0,
                minimum_top_two_margin=0.0,
            )
            ordered = [candidate.orientation for candidate in ranking.candidates]
            rank = ordered.index(expected) + 1
            held_out_ranks.append(rank)
            rank_counts[rank] += 1
            if rank > 3:
                class_misses[expected] += 1
                mistakes.append(
                    {
                        "expected": expected,
                        "rank": rank,
                        "top_candidates": ordered[:5],
                    }
                )

        sample_count = len(held_out_ranks)
        subject_results.append(
            {
                "subject_id": held_out.subject_id,
                "sample_count": sample_count,
                "top_1_accuracy": sum(rank <= 1 for rank in held_out_ranks) / sample_count,
                "top_3_accuracy": sum(rank <= 3 for rank in held_out_ranks) / sample_count,
                "top_5_accuracy": sum(rank <= 5 for rank in held_out_ranks) / sample_count,
                "mean_reciprocal_rank": float(
                    np.mean([1.0 / rank for rank in held_out_ranks])
                ),
                "top_3_mistakes": mistakes,
            }
        )

    total = sum(rank_counts.values())
    if total == 0:
        raise OrientationRankingModelError("Orientation evaluation produced no samples")
    top_1 = sum(count for rank, count in rank_counts.items() if rank <= 1) / total
    top_3 = sum(count for rank, count in rank_counts.items() if rank <= 3) / total
    top_5 = sum(count for rank, count in rank_counts.items() if rank <= 5) / total
    mean_reciprocal_rank = sum(
        count / rank for rank, count in rank_counts.items()
    ) / total
    if top_3 >= 0.99 and top_5 >= 0.995:
        disposition = "promising_for_affine_verification"
    else:
        disposition = "insufficient_for_three_candidate_shortlist"
    return {
        "split_strategy": "leave_one_subject_out",
        "leakage_control": (
            "All 24 rotations of each held-out mouse are excluded from its training fold."
        ),
        "sample_count": total,
        "top_1_accuracy": top_1,
        "top_3_accuracy": top_3,
        "top_5_accuracy": top_5,
        "mean_reciprocal_rank": mean_reciprocal_rank,
        "rank_histogram": {
            str(rank): rank_counts.get(rank, 0) for rank in range(1, 25)
        },
        "top_3_misses_by_expected_orientation": dict(sorted(class_misses.items())),
        "subjects": subject_results,
        "disposition": disposition,
    }


def evaluate_frozen_model(
    model: OrientationRankingModel,
    subjects: Sequence[OrientationTrainingSubject],
) -> dict[str, Any]:
    rank_counts: Counter[int] = Counter()
    subject_results: list[dict[str, Any]] = []
    for subject in subjects:
        feature_matrix = model.extract_subject_feature_matrix(
            subject,
            feature_config=model.feature_config,
        )
        ranks: list[int] = []
        for expected_index, expected in enumerate(model.orientations):
            ranking = model.rank_features(
                feature_matrix[expected_index],
                limit=24,
                minimum_top_probability=0.0,
                minimum_top_two_margin=0.0,
            )
            ordered = [candidate.orientation for candidate in ranking.candidates]
            rank = ordered.index(expected) + 1
            ranks.append(rank)
            rank_counts[rank] += 1
        subject_results.append(
            {
                "subject_id": subject.subject_id,
                "top_1_accuracy": sum(rank <= 1 for rank in ranks) / len(ranks),
                "top_3_accuracy": sum(rank <= 3 for rank in ranks) / len(ranks),
                "top_5_accuracy": sum(rank <= 5 for rank in ranks) / len(ranks),
                "worst_rank": max(ranks),
            }
        )
    total = sum(rank_counts.values())
    if total == 0:
        raise OrientationRankingModelError("External evaluation produced no samples")
    return {
        "role": "frozen_model_external_stress_test",
        "training_exclusion": "No external mask was used to fit or normalize the model.",
        "independent_subject_count": len(subjects),
        "sample_count": total,
        "top_1_accuracy": sum(
            count for rank, count in rank_counts.items() if rank <= 1
        )
        / total,
        "top_3_accuracy": sum(
            count for rank, count in rank_counts.items() if rank <= 3
        )
        / total,
        "top_5_accuracy": sum(
            count for rank, count in rank_counts.items() if rank <= 5
        )
        / total,
        "rank_histogram": {
            str(rank): rank_counts.get(rank, 0) for rank in range(1, 25)
        },
        "subjects": subject_results,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    args = _parse_args()
    paths = sorted(args.mask_directory.glob(args.mask_pattern))
    if len(paths) < args.minimum_subjects:
        raise OrientationRankingModelError(
            f"Found {len(paths)} masks; at least {args.minimum_subjects} are required"
        )
    subjects = [load_training_subject(path) for path in paths]
    identifiers = [subject.subject_id for subject in subjects]
    if len(identifiers) != len(set(identifiers)):
        raise OrientationRankingModelError("Dataset produced duplicate subject identifiers")

    feature_config = OrientationFeatureConfig(grid_size=args.grid_size)
    feature_matrices = {
        subject.subject_id: OrientationRankingModel.extract_subject_feature_matrix(
            subject,
            feature_config=feature_config,
        )
        for subject in subjects
    }
    evaluation = evaluate_leave_one_subject_out(
        subjects,
        feature_config=feature_config,
        ridge_strength=args.ridge_strength,
        solver=args.solver,
        feature_matrices=feature_matrices,
    )
    model = OrientationRankingModel.fit_precomputed(
        np.vstack([feature_matrices[subject.subject_id] for subject in subjects]),
        np.tile(np.arange(24, dtype=np.int64), len(subjects)),
        feature_config=feature_config,
        ridge_strength=args.ridge_strength,
        solver=args.solver,
        subject_count=len(subjects),
        metadata={
            "dataset_name": "BNL_NHMFL_In-vivo atlas-derived brain masks",
            "subject_ids": identifiers,
            "validation_split": "leave_one_subject_out",
            "validation_top_1_accuracy": evaluation["top_1_accuracy"],
            "validation_top_3_accuracy": evaluation["top_3_accuracy"],
            "validation_top_5_accuracy": evaluation["top_5_accuracy"],
            "production_approved": False,
        },
    )
    model_path = model.save(args.output_model)
    external_evaluation = None
    if args.external_mask_directory is not None:
        external_paths = sorted(
            args.external_mask_directory.glob(args.external_mask_pattern)
        )
        if not external_paths:
            raise OrientationRankingModelError(
                "The external mask pattern did not match any files"
            )
        external_subjects = [
            load_training_subject(path) for path in external_paths
        ]
        external_evaluation = evaluate_frozen_model(model, external_subjects)
    report = {
        "schema_version": 1,
        "status": "experimental_not_production_approved",
        "purpose": (
            "Rank the 24 proper axis-aligned rotations from a user-supplied brain mask. "
            "The result must still pass Gubra quick-affine verification and user review."
        ),
        "reflection_classes_excluded": 24,
        "proper_rotation_classes": list(model.orientations),
        "dataset": {
            "name": "BNL_NHMFL_In-vivo atlas-derived brain masks",
            "independent_subject_count": len(subjects),
            "subject_ids": identifiers,
            "input_pattern": args.mask_pattern,
            "ground_truth_basis": (
                "NIfTI affine canonicalization of published atlas label volumes"
            ),
        },
        "configuration": {
            "grid_size": feature_config.grid_size,
            "maximum_spacing_ratio": feature_config.maximum_spacing_ratio,
            "ridge_strength": args.ridge_strength,
            "solver": args.solver,
            "features": (
                "physical-aspect-preserving binary mask, signed interior distance proxy, "
                "axis projections, and occupancy profiles"
            ),
        },
        "evaluation": evaluation,
        "external_evaluation": external_evaluation,
        "artifact": {
            "filename": model_path.name,
            "sha256": _sha256(model_path),
        },
        "safety_constraints": [
            "Never release labels from this prediction alone.",
            "Verify shortlisted rotations with masked Gubra affine registration.",
            "Require explicit user confirmation before deformable registration.",
            "Offer all 24 proper rotations when the shortlist is rejected.",
            "Do not include reflected orientations automatically.",
        ],
    }
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except OrientationRankingModelError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
