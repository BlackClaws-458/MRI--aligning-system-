from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


PLANE_SPECS = (
    ("Sagittal", 0),
    ("Coronal", 1),
    ("Axial", 2),
)


def _load_float(path: Path) -> np.ndarray:
    image = nib.load(str(path), mmap=True)
    data = np.nan_to_num(np.asanyarray(image.dataobj), nan=0.0, posinf=0.0, neginf=0.0)
    while data.ndim > 3:
        data = data[..., 0]
    return data.astype(np.float32)


def _load_labels(path: Path) -> np.ndarray:
    image = nib.load(str(path), mmap=True)
    data = np.nan_to_num(np.asanyarray(image.dataobj), nan=0.0, posinf=0.0, neginf=0.0)
    while data.ndim > 3:
        data = data[..., 0]
    return np.rint(data).astype(np.uint16)


def _normalize(data: np.ndarray) -> np.ndarray:
    finite_nonzero = data[np.isfinite(data) & (data != 0)]
    if finite_nonzero.size == 0:
        return np.zeros(data.shape, dtype=np.float32)
    low, high = np.percentile(finite_nonzero, (1.0, 99.0))
    if not math.isfinite(float(low)) or not math.isfinite(float(high)) or high <= low:
        high = low + 1.0
    return np.clip((data - low) / (high - low), 0.0, 1.0).astype(np.float32)


def _slice_index(mask: np.ndarray, axis: int) -> int:
    coordinates = np.where(mask)
    if coordinates[axis].size == 0:
        return mask.shape[axis] // 2
    return int(np.median(coordinates[axis]))


def _plane_slice(volume: np.ndarray, axis: int, index: int) -> np.ndarray:
    return np.rot90(np.take(volume, index, axis=axis))


def render_qc(*, reference: Path, registered: Path, labels: Path, output: Path) -> None:
    reference_data = _normalize(_load_float(reference))
    registered_data = _normalize(_load_float(registered))
    label_data = _load_labels(labels)
    if reference_data.shape != registered_data.shape:
        raise ValueError(f"Reference and registered MRI shapes differ: {reference_data.shape} != {registered_data.shape}")
    if reference_data.shape != label_data.shape:
        raise ValueError(f"Reference and labels shapes differ: {reference_data.shape} != {label_data.shape}")

    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(3, 4, figsize=(14, 11), constrained_layout=True)
    mask = label_data > 0
    for row, (plane, axis_index) in enumerate(PLANE_SPECS):
        index = _slice_index(mask, axis_index)
        reference_slice = _plane_slice(reference_data, axis_index, index)
        registered_slice = _plane_slice(registered_data, axis_index, index)
        label_slice = _plane_slice(label_data, axis_index, index)

        axes[row, 0].imshow(reference_slice, cmap="gray", origin="lower", interpolation="bicubic")
        axes[row, 1].imshow(registered_slice, cmap="gray", origin="lower", interpolation="bicubic")
        axes[row, 2].imshow(reference_slice, cmap="gray", origin="lower", interpolation="bicubic")
        axes[row, 2].imshow(registered_slice, cmap="magma", alpha=0.38, origin="lower", interpolation="bicubic")
        axes[row, 3].imshow(reference_slice, cmap="gray", origin="lower", interpolation="bicubic")
        axes[row, 3].imshow(
            np.ma.masked_where(label_slice == 0, label_slice),
            cmap="turbo",
            alpha=0.24,
            origin="lower",
            interpolation="nearest",
        )
        axes[row, 0].set_ylabel(plane)
        for column in range(4):
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])

    for axis, title in zip(axes[0], ("Reference", "Registered subject", "Blend", "Reference labels")):
        axis.set_title(title)
    figure.suptitle("Single extended atlas registration in reference space", fontsize=15)
    figure.savefig(output, dpi=300)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render atlas-space QC for the single extended atlas test.")
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--registered", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    render_qc(reference=args.reference, registered=args.registered, labels=args.labels, output=args.output)


if __name__ == "__main__":
    main()
