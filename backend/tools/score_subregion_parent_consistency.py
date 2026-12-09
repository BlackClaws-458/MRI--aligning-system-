from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to


def _load_labels(path: Path) -> tuple[nib.Nifti1Image, np.ndarray]:
    image = nib.load(str(path))
    data = np.nan_to_num(np.asanyarray(image.dataobj), nan=0.0, posinf=0.0, neginf=0.0)
    while data.ndim > 3:
        data = data[..., 0]
    return image, np.rint(data).astype(np.int32)


def _same_grid(first: nib.Nifti1Image, second: nib.Nifti1Image) -> bool:
    return first.shape[:3] == second.shape[:3] and np.allclose(first.affine, second.affine, atol=1e-5)


def _ground_truth_on_prediction_grid(
    *,
    prediction_image: nib.Nifti1Image,
    ground_truth_image: nib.Nifti1Image,
    ground_truth: np.ndarray,
) -> tuple[np.ndarray, str]:
    if _same_grid(prediction_image, ground_truth_image):
        return ground_truth, "direct_same_grid"

    resampled = resample_from_to(ground_truth_image, prediction_image, order=0)
    data = np.nan_to_num(np.asanyarray(resampled.dataobj), nan=0.0, posinf=0.0, neginf=0.0)
    while data.ndim > 3:
        data = data[..., 0]
    return np.rint(data).astype(np.int32), "resampled_ground_truth_to_prediction_grid"


def _load_parent_mapping(path: Path) -> dict[int, dict[str, Any]]:
    mapping: dict[int, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            include = str(row.get("include", "")).strip().lower()
            source_id = str(row.get("source_label_id", "")).strip()
            parent_id = str(row.get("parent_ma_id", "")).strip()
            if include not in {"yes", "true", "1"} or not source_id or not parent_id:
                continue

            derived_label = 1000 + int(source_id)
            mapping[derived_label] = {
                "source_label_id": int(source_id),
                "source_name": str(row.get("source_name", "")).strip(),
                "parent_ma_id": int(parent_id),
                "parent_ma_name": str(row.get("parent_ma_name", "")).strip(),
                "notes": str(row.get("notes", "")).strip(),
            }
    return mapping


def _top_ground_truth_labels(mask_ground_truth: np.ndarray, *, limit: int = 5) -> list[dict[str, int]]:
    values, counts = np.unique(mask_ground_truth, return_counts=True)
    pairs = sorted(
        (
            {"label": int(label), "voxel_count": int(count)}
            for label, count in zip(values.tolist(), counts.tolist())
        ),
        key=lambda row: row["voxel_count"],
        reverse=True,
    )
    return pairs[:limit]


def _weighted_mean(rows: list[dict[str, Any]], key: str, weight_key: str) -> float | None:
    weights = np.asarray([float(row[weight_key]) for row in rows], dtype=np.float64)
    values = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
    if not np.any(weights):
        return None
    return float(np.average(values, weights=weights))


def _mean(rows: list[dict[str, Any]], key: str) -> float | None:
    if not rows:
        return None
    return float(np.mean(np.asarray([float(row[key]) for row in rows], dtype=np.float64)))


def score_subregion_parent_consistency(
    *,
    prediction_path: Path,
    ground_truth_path: Path,
    mapping_path: Path,
    output_path: Path,
    csv_output_path: Path | None = None,
) -> dict[str, Any]:
    prediction_image, prediction = _load_labels(prediction_path)
    ground_truth_image, ground_truth = _load_labels(ground_truth_path)
    ground_truth, ground_truth_alignment = _ground_truth_on_prediction_grid(
        prediction_image=prediction_image,
        ground_truth_image=ground_truth_image,
        ground_truth=ground_truth,
    )
    mapping = _load_parent_mapping(mapping_path)

    rows: list[dict[str, Any]] = []
    derived_labels = [int(value) for value in np.unique(prediction) if int(value) >= 1000]
    for derived_label in derived_labels:
        if derived_label not in mapping:
            continue

        record = mapping[derived_label]
        expected_parent_id = int(record["parent_ma_id"])
        predicted_mask = prediction == derived_label
        predicted_voxels = int(np.count_nonzero(predicted_mask))
        matching_parent_voxels = int(np.count_nonzero(predicted_mask & (ground_truth == expected_parent_id)))
        expected_parent_voxels = int(np.count_nonzero(ground_truth == expected_parent_id))
        rows.append(
            {
                "derived_label": derived_label,
                "source_name": record["source_name"],
                "expected_parent_id": expected_parent_id,
                "expected_parent_name": record["parent_ma_name"],
                "predicted_voxels": predicted_voxels,
                "matching_parent_voxels": matching_parent_voxels,
                "parent_consistency_precision": (
                    float(matching_parent_voxels / predicted_voxels) if predicted_voxels else None
                ),
                "fraction_of_expected_parent_covered": (
                    float(matching_parent_voxels / expected_parent_voxels) if expected_parent_voxels else None
                ),
                "top_ground_truth_labels_under_prediction": _top_ground_truth_labels(ground_truth[predicted_mask]),
            }
        )

    scorable_rows = [row for row in rows if row["parent_consistency_precision"] is not None]
    summary: dict[str, Any] = {
        "comparison": "offline-derived subregion labels checked against their expected Ma/NITRC parent labels",
        "important_note": (
            "This is not true subregion Dice because the ground truth label file contains Ma/NITRC parent labels only. "
            "It measures whether predicted derived subregions fall inside their expected parent region."
        ),
        "prediction_path": str(prediction_path),
        "ground_truth_path": str(ground_truth_path),
        "mapping_path": str(mapping_path),
        "ground_truth_alignment": ground_truth_alignment,
        "derived_label_count_present": len(derived_labels),
        "derived_label_count_scorable": len(scorable_rows),
        "weighted_parent_consistency_precision": _weighted_mean(
            scorable_rows,
            "parent_consistency_precision",
            "predicted_voxels",
        ),
        "mean_parent_consistency_precision": _mean(scorable_rows, "parent_consistency_precision"),
        "rows": rows,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if csv_output_path is not None:
        csv_output_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_output_path.open("w", encoding="utf-8", newline="") as handle:
            fieldnames = [
                "derived_label",
                "source_name",
                "expected_parent_id",
                "expected_parent_name",
                "predicted_voxels",
                "matching_parent_voxels",
                "parent_consistency_precision",
                "fraction_of_expected_parent_covered",
            ]
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: row.get(key) for key in fieldnames})
        summary["csv_output_path"] = str(csv_output_path)
        output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score derived subregion labels against expected parent labels.")
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--csv-output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    summary = score_subregion_parent_consistency(
        prediction_path=args.prediction.resolve(),
        ground_truth_path=args.ground_truth.resolve(),
        mapping_path=args.mapping.resolve(),
        output_path=args.output.resolve(),
        csv_output_path=args.csv_output.resolve() if args.csv_output else None,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
