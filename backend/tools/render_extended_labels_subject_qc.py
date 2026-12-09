from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to


PLANE_SPECS = (
    ("Sagittal", 0),
    ("Coronal", 1),
    ("Axial", 2),
)


def _load_float(path: Path) -> tuple[nib.Nifti1Image, np.ndarray]:
    image = nib.load(str(path), mmap=True)
    data = np.nan_to_num(np.asanyarray(image.dataobj), nan=0.0, posinf=0.0, neginf=0.0)
    while data.ndim > 3:
        data = data[..., 0]
    return image, data.astype(np.float32)


def _load_labels(path: Path) -> tuple[nib.Nifti1Image, np.ndarray]:
    image = nib.load(str(path), mmap=True)
    data = np.nan_to_num(np.asanyarray(image.dataobj), nan=0.0, posinf=0.0, neginf=0.0)
    while data.ndim > 3:
        data = data[..., 0]
    return image, np.rint(data).astype(np.int32)


def _normalize(data: np.ndarray) -> np.ndarray:
    finite_nonzero = data[np.isfinite(data) & (data != 0)]
    if finite_nonzero.size == 0:
        return np.zeros(data.shape, dtype=np.float32)
    low, high = np.percentile(finite_nonzero, (1.0, 99.0))
    if not math.isfinite(float(low)) or not math.isfinite(float(high)) or high <= low:
        high = low + 1.0
    return np.clip((data - low) / (high - low), 0.0, 1.0).astype(np.float32)


def _same_grid(first: nib.Nifti1Image, second: nib.Nifti1Image) -> bool:
    return first.shape[:3] == second.shape[:3] and np.allclose(first.affine, second.affine, atol=1e-5)


def _subject_on_label_grid(subject_path: Path, label_image: nib.Nifti1Image) -> np.ndarray:
    subject_image, subject = _load_float(subject_path)
    if _same_grid(subject_image, label_image):
        return _normalize(subject)
    resampled = resample_from_to(subject_image, label_image, order=1)
    return _normalize(np.asanyarray(resampled.dataobj).astype(np.float32))


def _load_region_names(path: Path) -> dict[int, str]:
    names: dict[int, str] = {}
    if not path.exists():
        return names
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            label_value = row.get("label") or row.get("id") or row.get("region_id")
            name = row.get("name") or row.get("region_name") or row.get("structure")
            if not label_value or not name:
                continue
            try:
                names[int(label_value)] = str(name)
            except ValueError:
                continue
    return names


def _slice_index(mask: np.ndarray, axis: int) -> int:
    coordinates = np.where(mask)
    if coordinates[axis].size == 0:
        return mask.shape[axis] // 2
    return int(np.median(coordinates[axis]))


def _slice_indices(mask: np.ndarray, axis: int, count: int) -> list[int]:
    coordinates = np.where(mask)
    if coordinates[axis].size == 0:
        center = mask.shape[axis] // 2
        start = max(0, center - count // 2)
        return list(range(start, min(mask.shape[axis], start + count)))

    low = int(np.percentile(coordinates[axis], 3))
    high = int(np.percentile(coordinates[axis], 97))
    if high <= low:
        return [_slice_index(mask, axis)]
    return [int(value) for value in np.linspace(low, high, count)]


def _plane_slice(volume: np.ndarray, axis: int, index: int) -> np.ndarray:
    return np.rot90(np.take(volume, index, axis=axis))


def _label_boundaries(labels: np.ndarray) -> np.ndarray:
    boundaries = np.zeros(labels.shape, dtype=bool)
    boundaries[:-1, :] |= labels[:-1, :] != labels[1:, :]
    boundaries[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    return boundaries & (labels > 0)


def _label_color_lookup(labels: np.ndarray) -> dict[int, tuple[float, float, float, float]]:
    values = [int(value) for value in np.unique(labels) if int(value) != 0]
    palette = plt.colormaps["turbo"](np.linspace(0.03, 0.97, max(len(values), 2)))
    return {label: tuple(palette[index]) for index, label in enumerate(values)}


def _color_overlay(labels: np.ndarray, lookup: dict[int, tuple[float, float, float, float]], alpha: float) -> np.ndarray:
    overlay = np.zeros((*labels.shape, 4), dtype=np.float32)
    for label, color in lookup.items():
        mask = labels == label
        overlay[mask, :3] = color[:3]
        overlay[mask, 3] = alpha
    return overlay


def _boundary_overlay(labels: np.ndarray, color: tuple[float, float, float], alpha: float) -> np.ndarray:
    edges = _label_boundaries(labels)
    overlay = np.zeros((*labels.shape, 4), dtype=np.float32)
    overlay[..., :3] = color
    overlay[..., 3] = edges.astype(np.float32) * alpha
    return overlay


def _render_overview(
    *,
    anatomy: np.ndarray,
    labels: np.ndarray,
    output_path: Path,
    title: str,
) -> None:
    all_lookup = _label_color_lookup(labels)
    derived_labels = np.where(labels >= 1000, labels, 0)
    derived_lookup = _label_color_lookup(derived_labels)
    mask = labels > 0

    figure, axes = plt.subplots(3, 3, figsize=(13, 12), constrained_layout=True)
    for row, (plane, axis_index) in enumerate(PLANE_SPECS):
        index = _slice_index(mask, axis_index)
        anatomy_slice = _plane_slice(anatomy, axis_index, index)
        all_slice = _plane_slice(labels, axis_index, index)
        derived_slice = _plane_slice(derived_labels, axis_index, index)

        axes[row, 0].imshow(anatomy_slice, cmap="gray", origin="lower", interpolation="bicubic")

        axes[row, 1].imshow(anatomy_slice, cmap="gray", origin="lower", interpolation="bicubic")
        axes[row, 1].imshow(_color_overlay(all_slice, all_lookup, 0.36), origin="lower", interpolation="nearest")
        axes[row, 1].imshow(_boundary_overlay(all_slice, (1.0, 1.0, 1.0), 0.55), origin="lower", interpolation="nearest")

        axes[row, 2].imshow(anatomy_slice, cmap="gray", origin="lower", interpolation="bicubic")
        axes[row, 2].imshow(_color_overlay(derived_slice, derived_lookup, 0.46), origin="lower", interpolation="nearest")
        axes[row, 2].imshow(
            _boundary_overlay(derived_slice, (1.0, 1.0, 1.0), 0.75),
            origin="lower",
            interpolation="nearest",
        )

        axes[row, 0].set_ylabel(f"{plane}\nslice {index}")
        for column in range(3):
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])

    for axis, column_title in zip(axes[0], ("MRI", "All labels", "Offline-derived labels")):
        axis.set_title(column_title)
    figure.suptitle(title, fontsize=15)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300)
    plt.close(figure)


def _render_coronal_montage(
    *,
    anatomy: np.ndarray,
    labels: np.ndarray,
    output_path: Path,
    title: str,
) -> None:
    derived_labels = np.where(labels >= 1000, labels, 0)
    lookup = _label_color_lookup(derived_labels)
    indices = _slice_indices(derived_labels > 0, axis=1, count=12)
    figure, axes = plt.subplots(3, 4, figsize=(14, 10), constrained_layout=True)

    for axis, index in zip(axes.flat, indices):
        anatomy_slice = _plane_slice(anatomy, 1, index)
        label_slice = _plane_slice(derived_labels, 1, index)
        axis.imshow(anatomy_slice, cmap="gray", origin="lower", interpolation="bicubic")
        axis.imshow(_color_overlay(label_slice, lookup, 0.48), origin="lower", interpolation="nearest")
        axis.imshow(_boundary_overlay(label_slice, (1.0, 1.0, 1.0), 0.72), origin="lower", interpolation="nearest")
        axis.set_title(f"Coronal {index}")
        axis.set_xticks([])
        axis.set_yticks([])

    figure.suptitle(title, fontsize=15)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300)
    plt.close(figure)


def _label_presence(labels: np.ndarray, names: dict[int, str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    total_voxels = int(labels.size)
    for value in sorted(int(item) for item in np.unique(labels) if int(item) != 0):
        voxel_count = int(np.count_nonzero(labels == value))
        rows.append(
            {
                "label": value,
                "kind": "derived_offline" if value >= 1000 else "ma_trusted_parent",
                "name": names.get(value, ""),
                "voxel_count": voxel_count,
                "volume_fraction": float(voxel_count / total_voxels),
            }
        )
    return rows


def render_extended_labels_subject_qc(
    *,
    subject_path: Path,
    labels_path: Path,
    regions_path: Path,
    output_dir: Path,
    prefix: str,
) -> dict[str, Any]:
    label_image, labels = _load_labels(labels_path)
    anatomy = _subject_on_label_grid(subject_path, label_image)
    region_names = _load_region_names(regions_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    overview_path = output_dir / f"{prefix}_extended_labels_overview.png"
    derived_montage_path = output_dir / f"{prefix}_derived_labels_coronal_montage.png"
    presence_path = output_dir / f"{prefix}_extended_label_presence.json"
    presence_csv_path = output_dir / f"{prefix}_extended_label_presence.csv"

    _render_overview(
        anatomy=anatomy,
        labels=labels,
        output_path=overview_path,
        title=f"Extended atlas labels on {prefix} subject brain",
    )
    _render_coronal_montage(
        anatomy=anatomy,
        labels=labels,
        output_path=derived_montage_path,
        title=f"Offline-derived subregions on {prefix} subject brain",
    )

    present_rows = _label_presence(labels, region_names)
    with presence_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["label", "kind", "name", "voxel_count", "volume_fraction"])
        writer.writeheader()
        writer.writerows(present_rows)

    summary: dict[str, Any] = {
        "subject_path": str(subject_path),
        "labels_path": str(labels_path),
        "regions_path": str(regions_path),
        "label_count_present": len(present_rows),
        "trusted_ma_label_count_present": sum(1 for row in present_rows if row["kind"] == "ma_trusted_parent"),
        "derived_label_count_present": sum(1 for row in present_rows if row["kind"] == "derived_offline"),
        "present_labels": present_rows,
        "outputs": {
            "overview_png": str(overview_path),
            "derived_coronal_montage_png": str(derived_montage_path),
            "presence_json": str(presence_path),
            "presence_csv": str(presence_csv_path),
        },
    }
    presence_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render extended labels over a subject MRI.")
    parser.add_argument("--subject", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--regions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prefix", default="subject")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    summary = render_extended_labels_subject_qc(
        subject_path=args.subject.resolve(),
        labels_path=args.labels.resolve(),
        regions_path=args.regions.resolve(),
        output_dir=args.output_dir.resolve(),
        prefix=args.prefix,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
