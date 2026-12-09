from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

try:
    from .test_mousex_alignment import _label_boundaries, _slice, _slice_index
except ImportError:
    from test_mousex_alignment import _label_boundaries, _slice, _slice_index


def _load_labels(path: Path) -> np.ndarray:
    return np.rint(np.nan_to_num(np.asanyarray(nib.load(str(path)).dataobj))).astype(np.uint16)


def _load_anatomy(path: Path) -> np.ndarray:
    data = np.nan_to_num(np.asanyarray(nib.load(str(path)).dataobj).astype(np.float32))
    nonzero = data[data != 0]
    if nonzero.size == 0:
        return data
    lower, upper = np.percentile(nonzero, (1, 99))
    if upper > lower:
        data = np.clip((data - lower) / (upper - lower), 0, 1)
    return data


def _dice(first: np.ndarray, second: np.ndarray) -> float | None:
    first_count = int(first.sum())
    second_count = int(second.sum())
    denominator = first_count + second_count
    if denominator == 0:
        return None
    return float(2 * np.logical_and(first, second).sum() / denominator)


def _jaccard(first: np.ndarray, second: np.ndarray) -> float | None:
    union = int(np.logical_or(first, second).sum())
    if union == 0:
        return None
    return float(np.logical_and(first, second).sum() / union)


def _mask_metrics(predicted: np.ndarray, truth: np.ndarray) -> dict[str, float | None]:
    predicted_mask = predicted > 0
    truth_mask = truth > 0
    truth_count = int(truth_mask.sum())
    predicted_count = int(predicted_mask.sum())
    return {
        "dice": _dice(predicted_mask, truth_mask),
        "jaccard": _jaccard(predicted_mask, truth_mask),
        "predicted_voxels": predicted_count,
        "truth_voxels": truth_count,
        "predicted_to_truth_volume_ratio": float(predicted_count / truth_count) if truth_count else None,
    }


def _label_metrics(predicted: np.ndarray, truth: np.ndarray) -> dict[str, object]:
    label_values = [int(value) for value in np.unique(truth) if value != 0]
    per_label = {}
    dice_values = []
    for label_value in label_values:
        value = _dice(predicted == label_value, truth == label_value)
        per_label[str(label_value)] = value
        if value is not None:
            dice_values.append(value)

    dice_array = np.asarray(dice_values, dtype=np.float64)
    return {
        "label_count": len(label_values),
        "mean_dice": float(dice_array.mean()) if dice_array.size else None,
        "median_dice": float(np.median(dice_array)) if dice_array.size else None,
        "min_dice": float(dice_array.min()) if dice_array.size else None,
        "max_dice": float(dice_array.max()) if dice_array.size else None,
        "per_label_dice": per_label,
    }


def _draw_boundaries(axis: object, base: np.ndarray, truth: np.ndarray, predicted: np.ndarray, title: str) -> None:
    axis.imshow(base, cmap="gray", origin="lower", interpolation="bicubic")

    truth_edges = _label_boundaries(truth)
    truth_overlay = np.zeros((*truth.shape, 4), dtype=np.float32)
    truth_overlay[..., 1] = 1.0
    truth_overlay[..., 3] = truth_edges.astype(np.float32) * 0.75
    axis.imshow(truth_overlay, origin="lower", interpolation="nearest")

    predicted_edges = _label_boundaries(predicted)
    predicted_overlay = np.zeros((*predicted.shape, 4), dtype=np.float32)
    predicted_overlay[..., 0] = 1.0
    predicted_overlay[..., 3] = predicted_edges.astype(np.float32) * 0.55
    axis.imshow(predicted_overlay, origin="lower", interpolation="nearest")

    axis.set_title(title)
    axis.set_xticks([])
    axis.set_yticks([])


def _save_qc_image(
    anatomy: np.ndarray,
    truth: np.ndarray,
    ma_labels: np.ndarray,
    mousex_labels: np.ndarray,
    destination: Path,
) -> None:
    truth_mask = truth > 0
    figure, axes = plt.subplots(3, 2, figsize=(10, 12), constrained_layout=True)
    planes = (("Sagittal", 0), ("Coronal", 1), ("Axial", 2))

    for row, (plane_name, axis_index) in enumerate(planes):
        index = _slice_index(truth_mask, axis_index)
        anatomy_slice = _slice(anatomy, axis_index, index)
        truth_slice = _slice(truth, axis_index, index)
        ma_slice = _slice(ma_labels, axis_index, index)
        mousex_slice = _slice(mousex_labels, axis_index, index)

        _draw_boundaries(axes[row, 0], anatomy_slice, truth_slice, ma_slice, f"{plane_name}: Ma vs manual")
        _draw_boundaries(
            axes[row, 1],
            anatomy_slice,
            truth_slice,
            mousex_slice,
            f"{plane_name}: MouseX mask vs manual",
        )

    figure.suptitle("Green = public manual labels, red = transferred atlas labels", fontsize=14)
    figure.savefig(destination, dpi=300)
    plt.close(figure)


def compare_alignment(
    *,
    subject: Path,
    manual_labels: Path,
    ma_labels: Path,
    mousex_labels: Path,
    output_dir: Path,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    anatomy = _load_anatomy(subject)
    truth = _load_labels(manual_labels)
    ma = _load_labels(ma_labels)
    mousex = _load_labels(mousex_labels)

    if truth.shape != ma.shape or truth.shape != mousex.shape or truth.shape != anatomy.shape:
        raise ValueError(
            "All comparison images must share the same subject-space shape: "
            f"anatomy={anatomy.shape}, truth={truth.shape}, ma={ma.shape}, mousex={mousex.shape}"
        )

    qc_image = output_dir / "public_ab1_manual_label_comparison.png"
    _save_qc_image(anatomy, truth, ma, mousex, qc_image)

    summary: dict[str, object] = {
        "subject": str(subject),
        "manual_labels": str(manual_labels),
        "ma_transferred_labels": str(ma_labels),
        "mousex_transferred_labels": str(mousex_labels),
        "important_note": (
            "Ma labels share the same 20-label ontology as the public manual labels. "
            "MouseX has a different 62-label ontology, so only its foreground mask is compared here."
        ),
        "ma_against_manual_labels": {
            "mask": _mask_metrics(ma, truth),
            "regions": _label_metrics(ma, truth),
        },
        "mousex_against_manual_labels": {
            "mask": _mask_metrics(mousex, truth),
            "regions": "Not computed because MouseX and Ma/NITRC label IDs do not represent the same regions.",
        },
        "outputs": {
            "qc_image": str(qc_image),
        },
    }
    (output_dir / "public_ab1_manual_label_comparison.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare public atlas transfers against manual labels")
    parser.add_argument("--subject", type=Path, required=True)
    parser.add_argument("--manual-labels", type=Path, required=True)
    parser.add_argument("--ma-labels", type=Path, required=True)
    parser.add_argument("--mousex-labels", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    summary = compare_alignment(
        subject=args.subject.resolve(),
        manual_labels=args.manual_labels.resolve(),
        ma_labels=args.ma_labels.resolve(),
        mousex_labels=args.mousex_labels.resolve(),
        output_dir=args.output_dir.resolve(),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
