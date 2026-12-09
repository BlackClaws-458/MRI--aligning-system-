from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover - plotting is optional for headless scoring.
    plt = None


def _load_label_data(path: Path) -> tuple[nib.Nifti1Image, np.ndarray]:
    image = nib.load(str(path))
    data = np.nan_to_num(np.asanyarray(image.dataobj), nan=0.0, posinf=0.0, neginf=0.0)
    while data.ndim > 3:
        data = data[..., 0]
    return image, np.rint(data).astype(np.int32)


def _load_parent_mapping(path: Path) -> dict[int, int]:
    mapping: dict[int, int] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            include = str(row.get("include", "")).strip().lower()
            parent_id = str(row.get("parent_ma_id", "")).strip()
            source_id = str(row.get("source_label_id", "")).strip()
            if include not in {"yes", "true", "1"} or not parent_id or not source_id:
                continue
            mapping[1000 + int(source_id)] = int(parent_id)
    return mapping


def _collapse_to_ma_parent(labels: np.ndarray, mapping: dict[int, int]) -> np.ndarray:
    collapsed = labels.copy()
    for derived_id, parent_id in mapping.items():
        collapsed[labels == derived_id] = parent_id
    return collapsed


def _load_float_data(path: Path) -> tuple[nib.Nifti1Image, np.ndarray]:
    image = nib.load(str(path))
    data = np.nan_to_num(np.asanyarray(image.dataobj), nan=0.0, posinf=0.0, neginf=0.0)
    while data.ndim > 3:
        data = data[..., 0]
    return image, data.astype(np.float32)


def _normalize(data: np.ndarray) -> np.ndarray:
    nonzero = data[np.isfinite(data) & (data != 0)]
    if nonzero.size == 0:
        return np.zeros(data.shape, dtype=np.float32)
    low, high = np.percentile(nonzero, (1.0, 99.0))
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        high = low + 1.0
    return np.clip((data - low) / (high - low), 0.0, 1.0).astype(np.float32)


def _slice_index(mask: np.ndarray, axis: int) -> int:
    coordinates = np.where(mask)
    if coordinates[axis].size == 0:
        return mask.shape[axis] // 2
    return int(np.median(coordinates[axis]))


def _plane_slice(volume: np.ndarray, axis: int, index: int) -> np.ndarray:
    return np.rot90(np.take(volume, index, axis=axis))


def _label_boundaries(labels: np.ndarray) -> np.ndarray:
    boundaries = np.zeros(labels.shape, dtype=bool)
    boundaries[:-1, :] |= labels[:-1, :] != labels[1:, :]
    boundaries[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    return boundaries & (labels > 0)


def _dice(first: np.ndarray, second: np.ndarray) -> float | None:
    first_mask = first.astype(bool)
    second_mask = second.astype(bool)
    denominator = int(first_mask.sum()) + int(second_mask.sum())
    if denominator == 0:
        return None
    intersection = int(np.logical_and(first_mask, second_mask).sum())
    return float(2 * intersection / denominator)


def _region_metrics(predicted: np.ndarray, truth: np.ndarray, labels: list[int]) -> tuple[dict[str, Any], float | None, float | None]:
    per_region: dict[str, Any] = {}
    dice_values: list[float] = []
    weights: list[int] = []
    for label_id in labels:
        predicted_region = predicted == label_id
        truth_region = truth == label_id
        region_dice = _dice(predicted_region, truth_region)
        truth_voxels = int(truth_region.sum())
        per_region[str(label_id)] = {
            "dice": region_dice,
            "predicted_voxels": int(predicted_region.sum()),
            "ground_truth_voxels": truth_voxels,
        }
        if region_dice is not None:
            dice_values.append(region_dice)
            weights.append(truth_voxels)

    if not dice_values:
        return per_region, None, None

    mean_dice = float(np.mean(np.asarray(dice_values, dtype=np.float64)))
    weight_array = np.asarray(weights, dtype=np.float64)
    dice_array = np.asarray(dice_values, dtype=np.float64)
    weighted_mean = float(np.average(dice_array, weights=weight_array)) if np.any(weight_array) else None
    return per_region, mean_dice, weighted_mean


def _save_qc_image(
    *,
    subject_path: Path,
    prediction_image: nib.Nifti1Image,
    predicted: np.ndarray,
    truth: np.ndarray,
    output_path: Path,
) -> None:
    if plt is None:
        raise RuntimeError("matplotlib is required to render a QC image")

    subject_image, subject = _load_float_data(subject_path)
    if subject_image.shape[:3] == prediction_image.shape[:3] and np.allclose(
        subject_image.affine,
        prediction_image.affine,
        atol=1e-5,
    ):
        anatomy = subject
    else:
        resampled = resample_from_to(subject_image, prediction_image, order=1)
        anatomy = np.asanyarray(resampled.dataobj).astype(np.float32)

    anatomy = _normalize(anatomy)
    mask = truth > 0
    planes = (("Sagittal", 0), ("Coronal", 1), ("Axial", 2))
    figure, axes = plt.subplots(3, 3, figsize=(12, 11), constrained_layout=True)

    for row, (plane, axis_index) in enumerate(planes):
        index = _slice_index(mask, axis_index)
        anatomy_slice = _plane_slice(anatomy, axis_index, index)
        truth_slice = _plane_slice(truth, axis_index, index)
        predicted_slice = _plane_slice(predicted, axis_index, index)

        axes[row, 0].imshow(anatomy_slice, cmap="gray", origin="lower", interpolation="bicubic")
        axes[row, 0].imshow(
            np.ma.masked_where(truth_slice == 0, truth_slice),
            cmap="turbo",
            alpha=0.35,
            origin="lower",
            interpolation="nearest",
        )
        axes[row, 1].imshow(anatomy_slice, cmap="gray", origin="lower", interpolation="bicubic")
        axes[row, 1].imshow(
            np.ma.masked_where(predicted_slice == 0, predicted_slice),
            cmap="turbo",
            alpha=0.35,
            origin="lower",
            interpolation="nearest",
        )
        axes[row, 2].imshow(anatomy_slice, cmap="gray", origin="lower", interpolation="bicubic")

        truth_edges = _label_boundaries(truth_slice)
        predicted_edges = _label_boundaries(predicted_slice)
        truth_overlay = np.zeros((*truth_slice.shape, 4), dtype=np.float32)
        truth_overlay[..., 1] = 1.0
        truth_overlay[..., 3] = truth_edges.astype(np.float32) * 0.8
        predicted_overlay = np.zeros((*predicted_slice.shape, 4), dtype=np.float32)
        predicted_overlay[..., 0] = 1.0
        predicted_overlay[..., 3] = predicted_edges.astype(np.float32) * 0.65
        axes[row, 2].imshow(truth_overlay, origin="lower", interpolation="nearest")
        axes[row, 2].imshow(predicted_overlay, origin="lower", interpolation="nearest")

        axes[row, 0].set_ylabel(plane)
        for column in range(3):
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])

    for axis, title in zip(axes[0], ("Ground truth", "System result", "Green truth / red result")):
        axis.set_title(title)
    figure.suptitle("Positive-control label comparison", fontsize=15)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300)
    plt.close(figure)


def score_single_extended_against_ma(
    *,
    prediction_path: Path,
    ground_truth_path: Path,
    mapping_path: Path,
    output_path: Path,
    subject_path: Path | None = None,
    qc_image_path: Path | None = None,
) -> dict[str, Any]:
    prediction_image, prediction = _load_label_data(prediction_path)
    ground_truth_image, ground_truth = _load_label_data(ground_truth_path)

    mapping = _load_parent_mapping(mapping_path)
    collapsed_prediction = _collapse_to_ma_parent(prediction, mapping)

    if prediction_image.shape[:3] == ground_truth_image.shape[:3] and np.allclose(
        prediction_image.affine,
        ground_truth_image.affine,
        atol=1e-5,
    ):
        ground_truth_aligned = ground_truth
        alignment = "direct_same_grid"
    else:
        resampled = resample_from_to(ground_truth_image, prediction_image, order=0)
        ground_truth_aligned = np.rint(np.asanyarray(resampled.dataobj)).astype(np.int32)
        alignment = "resampled_ground_truth_to_prediction_grid"

    labels = [int(value) for value in np.unique(ground_truth_aligned) if value != 0]
    per_region, mean_region_dice, weighted_region_dice = _region_metrics(
        collapsed_prediction,
        ground_truth_aligned,
        labels,
    )

    foreground_truth = ground_truth_aligned > 0
    summary: dict[str, Any] = {
        "comparison": "single extended atlas labels collapsed to Ma parent IDs vs Ma/NITRC labels",
        "prediction_path": str(prediction_path),
        "ground_truth_path": str(ground_truth_path),
        "ground_truth_alignment": alignment,
        "prediction_shape": list(prediction_image.shape[:3]),
        "ground_truth_shape": list(ground_truth_image.shape[:3]),
        "max_abs_affine_difference_original": float(np.max(np.abs(prediction_image.affine - ground_truth_image.affine))),
        "foreground_dice": _dice(collapsed_prediction > 0, foreground_truth),
        "mean_region_dice": mean_region_dice,
        "weighted_mean_region_dice": weighted_region_dice,
        "voxel_accuracy_all_voxels": float(np.mean(collapsed_prediction == ground_truth_aligned)),
        "voxel_accuracy_inside_ground_truth_foreground": (
            float(np.mean(collapsed_prediction[foreground_truth] == ground_truth_aligned[foreground_truth]))
            if np.any(foreground_truth)
            else None
        ),
        "per_region": per_region,
        "unique_predicted_collapsed": [int(value) for value in np.unique(collapsed_prediction)],
        "unique_ground_truth": [int(value) for value in np.unique(ground_truth_aligned)],
    }

    if subject_path is not None and qc_image_path is not None:
        _save_qc_image(
            subject_path=subject_path,
            prediction_image=prediction_image,
            predicted=collapsed_prediction,
            truth=ground_truth_aligned,
            output_path=qc_image_path,
        )
        summary["qc_image"] = str(qc_image_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score single extended atlas labels against Ma/NITRC labels.")
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--subject", type=Path)
    parser.add_argument("--qc-image", type=Path)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    summary = score_single_extended_against_ma(
        prediction_path=args.prediction.resolve(),
        ground_truth_path=args.ground_truth.resolve(),
        mapping_path=args.mapping.resolve(),
        output_path=args.output.resolve(),
        subject_path=args.subject.resolve() if args.subject else None,
        qc_image_path=args.qc_image.resolve() if args.qc_image else None,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
