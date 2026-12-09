from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


PLANE_SPECS = (
    ("Sagittal", 0),
    ("Coronal", 1),
    ("Axial", 2),
)


def _load_float(path: Path) -> tuple[np.ndarray, tuple[float, float, float]]:
    image = nib.load(str(path), mmap=True)
    data = np.nan_to_num(np.asanyarray(image.dataobj), nan=0.0, posinf=0.0, neginf=0.0)
    while data.ndim > 3:
        data = data[..., 0]
    return data.astype(np.float32), tuple(float(value) for value in image.header.get_zooms()[:3])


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
    low, high = np.percentile(finite_nonzero, (1, 99))
    if high <= low:
        high = low + 1.0
    return np.clip((data - low) / (high - low), 0.0, 1.0).astype(np.float32)


def _slice_index(mask: np.ndarray, axis: int) -> int:
    coordinates = np.where(mask)
    if coordinates[axis].size == 0:
        return mask.shape[axis] // 2
    return int(np.median(coordinates[axis]))


def _plane_slice(volume: np.ndarray, axis: int, index: int) -> np.ndarray:
    return np.rot90(np.take(volume, index, axis=axis))


def _plane_spacing(spacing: tuple[float, float, float], axis: int) -> tuple[float, float]:
    if axis == 0:
        return spacing[1], spacing[2]
    if axis == 1:
        return spacing[0], spacing[2]
    return spacing[0], spacing[1]


def _crop_pair(
    anatomy: np.ndarray,
    labels: np.ndarray,
    *,
    padding: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    coordinates = np.argwhere(labels > 0)
    if coordinates.size == 0:
        return anatomy, labels

    row_min, col_min = coordinates.min(axis=0)
    row_max, col_max = coordinates.max(axis=0)
    row_min = max(0, int(row_min) - padding)
    col_min = max(0, int(col_min) - padding)
    row_max = min(labels.shape[0] - 1, int(row_max) + padding)
    col_max = min(labels.shape[1] - 1, int(col_max) + padding)
    return (
        anatomy[row_min : row_max + 1, col_min : col_max + 1],
        labels[row_min : row_max + 1, col_min : col_max + 1],
    )


def _label_boundaries(labels: np.ndarray) -> np.ndarray:
    boundaries = np.zeros(labels.shape, dtype=bool)
    for axis in (0, 1):
        first = [slice(None), slice(None)]
        second = [slice(None), slice(None)]
        first[axis] = slice(0, -1)
        second[axis] = slice(1, None)
        changed = labels[tuple(first)] != labels[tuple(second)]
        visible = (labels[tuple(first)] > 0) | (labels[tuple(second)] > 0)
        edge = changed & visible
        boundaries[tuple(first)] |= edge
        boundaries[tuple(second)] |= edge
    return boundaries


def _draw_overlay(
    axis: object,
    anatomy: np.ndarray,
    labels: np.ndarray,
    *,
    title: str,
    spacing: tuple[float, float],
) -> None:
    anatomy, labels = _crop_pair(anatomy, labels)
    col_spacing, row_spacing = spacing
    extent = [0.0, anatomy.shape[1] * col_spacing, 0.0, anatomy.shape[0] * row_spacing]
    axis.imshow(anatomy, cmap="gray", origin="lower", interpolation="bicubic", extent=extent)
    axis.imshow(
        np.ma.masked_where(labels == 0, labels),
        cmap="turbo",
        alpha=0.24,
        origin="lower",
        interpolation="nearest",
        extent=extent,
    )
    boundaries = _label_boundaries(labels)
    boundary_overlay = np.zeros((*boundaries.shape, 4), dtype=np.float32)
    boundary_overlay[..., :3] = 1.0
    boundary_overlay[..., 3] = boundaries.astype(np.float32) * 0.45
    axis.imshow(boundary_overlay, origin="lower", interpolation="nearest", extent=extent)
    axis.set_title(title)
    axis.set_aspect("equal")
    axis.set_xticks([])
    axis.set_yticks([])


def render_qc(
    *,
    subject: Path,
    ma_labels: Path,
    mousex_labels: Path,
    output: Path,
) -> None:
    anatomy, spacing = _load_float(subject)
    anatomy = _normalize(anatomy)
    ma = _load_labels(ma_labels)
    mousex = _load_labels(mousex_labels)
    if anatomy.shape != ma.shape or anatomy.shape != mousex.shape:
        raise ValueError(
            "Subject and label volumes must share shape: "
            f"subject={anatomy.shape}, ma={ma.shape}, mousex={mousex.shape}"
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(3, 2, figsize=(12, 13), constrained_layout=True)
    for row, (plane, axis_index) in enumerate(PLANE_SPECS):
        combined_mask = (ma > 0) | (mousex > 0)
        index = _slice_index(combined_mask, axis_index)
        anatomy_slice = _plane_slice(anatomy, axis_index, index)
        ma_slice = _plane_slice(ma, axis_index, index)
        mousex_slice = _plane_slice(mousex, axis_index, index)
        plane_spacing = _plane_spacing(spacing, axis_index)
        _draw_overlay(
            axes[row, 0],
            anatomy_slice,
            ma_slice,
            title=f"{plane}: Ma / NITRC",
            spacing=plane_spacing,
        )
        _draw_overlay(
            axes[row, 1],
            anatomy_slice,
            mousex_slice,
            title=f"{plane}: MouseX",
            spacing=plane_spacing,
        )

    figure.suptitle("Scientist scan registration QC, physical aspect ratio", fontsize=16)
    figure.savefig(output, dpi=300)
    plt.close(figure)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render physically scaled registration QC overlays.")
    parser.add_argument("--subject", type=Path, required=True)
    parser.add_argument("--ma-labels", type=Path, required=True)
    parser.add_argument("--mousex-labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    render_qc(
        subject=args.subject.resolve(),
        ma_labels=args.ma_labels.resolve(),
        mousex_labels=args.mousex_labels.resolve(),
        output=args.output.resolve(),
    )


if __name__ == "__main__":
    main()
