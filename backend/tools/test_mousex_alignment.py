from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


def _scaled_atlas_copy(source: Path, destination: Path, *, is_label: bool) -> None:
    image = nib.load(str(source))
    data = np.asanyarray(image.dataobj)
    affine = image.affine.copy()
    affine[:3, :] *= 0.1

    if is_label:
        clean_data = np.rint(np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)).astype(np.uint16)
    else:
        clean_data = _normalized_intensity(data)

    output = nib.Nifti1Image(clean_data, affine)
    output.set_qform(affine, code=1)
    output.set_sform(affine, code=1)
    output.header.set_xyzt_units("mm")
    nib.save(output, str(destination))


def _subject_working_copy(source: Path, destination: Path) -> dict[str, int]:
    image = nib.load(str(source))
    data = np.asanyarray(image.dataobj)
    counts = {
        "nan_voxels_replaced": int(np.isnan(data).sum()),
        "positive_infinity_voxels_replaced": int(np.isposinf(data).sum()),
        "negative_infinity_voxels_replaced": int(np.isneginf(data).sum()),
    }
    clean_data = _normalized_intensity(data)
    output = nib.Nifti1Image(clean_data, image.affine)
    output.set_qform(image.affine, code=1)
    output.set_sform(image.affine, code=1)
    output.header.set_xyzt_units("mm")
    nib.save(output, str(destination))
    return counts


def _normalized_intensity(data: np.ndarray) -> np.ndarray:
    clean = np.nan_to_num(np.asarray(data, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    nonzero = clean[clean != 0]
    if nonzero.size == 0:
        raise ValueError("Image contains no non-zero finite intensities")

    lower, upper = np.percentile(nonzero, (1.0, 99.0))
    if not math.isfinite(float(lower)) or not math.isfinite(float(upper)) or upper <= lower:
        raise ValueError("Image intensity range is not usable")

    clean = np.clip((clean - lower) / (upper - lower), 0.0, 1.0)
    return clean.astype(np.float32)


def _normalized_mutual_information(first: np.ndarray, second: np.ndarray, mask: np.ndarray) -> float:
    x = np.asarray(first[mask], dtype=np.float64)
    y = np.asarray(second[mask], dtype=np.float64)
    if x.size == 0:
        return float("nan")

    joint, _, _ = np.histogram2d(x, y, bins=64, range=((0.0, 1.0), (0.0, 1.0)))
    total = joint.sum()
    if total == 0:
        return float("nan")

    probability = joint / total
    px = probability.sum(axis=1)
    py = probability.sum(axis=0)

    def entropy(values: np.ndarray) -> float:
        positive = values[values > 0]
        return float(-(positive * np.log(positive)).sum())

    h_x = entropy(px)
    h_y = entropy(py)
    h_xy = entropy(probability.ravel())
    return float((h_x + h_y) / h_xy) if h_xy > 0 else float("nan")


def _correlation(first: np.ndarray, second: np.ndarray, mask: np.ndarray) -> float:
    x = np.asarray(first[mask], dtype=np.float64)
    y = np.asarray(second[mask], dtype=np.float64)
    if x.size < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _gradient_correlation(first: np.ndarray, second: np.ndarray, mask: np.ndarray) -> float:
    first_gradient = np.sqrt(sum(component**2 for component in np.gradient(first.astype(np.float32))))
    second_gradient = np.sqrt(sum(component**2 for component in np.gradient(second.astype(np.float32))))
    return _correlation(first_gradient, second_gradient, mask)


def _slice_index(mask: np.ndarray, axis: int) -> int:
    coordinates = np.where(mask)
    if coordinates[axis].size == 0:
        return mask.shape[axis] // 2
    return int(np.median(coordinates[axis]))


def _slice(volume: np.ndarray, axis: int, index: int) -> np.ndarray:
    image = np.take(volume, index, axis=axis)
    return np.rot90(image)


def _label_boundaries(labels: np.ndarray) -> np.ndarray:
    boundaries = np.zeros(labels.shape, dtype=bool)
    for axis in (0, 1):
        first = [slice(None), slice(None)]
        second = [slice(None), slice(None)]
        first[axis] = slice(0, -1)
        second[axis] = slice(1, None)
        first_index = tuple(first)
        second_index = tuple(second)
        changed = labels[first_index] != labels[second_index]
        visible = (labels[first_index] > 0) | (labels[second_index] > 0)
        edge = changed & visible
        boundaries[first_index] |= edge
        boundaries[second_index] |= edge
    return boundaries


def _show_label_overlay(axis: object, anatomy: np.ndarray, labels: np.ndarray) -> None:
    axis.imshow(anatomy, cmap="gray", origin="lower", interpolation="bicubic")
    axis.imshow(
        np.ma.masked_where(labels == 0, labels),
        cmap="turbo",
        alpha=0.16,
        origin="lower",
        interpolation="nearest",
    )
    boundaries = _label_boundaries(labels)
    boundary_overlay = np.zeros((*boundaries.shape, 4), dtype=np.float32)
    boundary_overlay[..., :3] = 1.0
    boundary_overlay[..., 3] = boundaries.astype(np.float32) * 0.24
    axis.imshow(boundary_overlay, origin="lower", interpolation="bilinear")


def _save_atlas_montage(
    atlas: np.ndarray,
    registered: np.ndarray,
    labels: np.ndarray,
    destination: Path,
    *,
    atlas_title: str = "MouseX T2",
) -> None:
    mask = labels > 0
    figure, axes = plt.subplots(3, 4, figsize=(13, 10), constrained_layout=True)
    plane_names = ("Sagittal", "Coronal", "Axial")

    for row, axis in enumerate((0, 1, 2)):
        index = _slice_index(mask, axis)
        atlas_slice = _slice(atlas, axis, index)
        registered_slice = _slice(registered, axis, index)
        label_slice = _slice(labels, axis, index)

        axes[row, 0].imshow(atlas_slice, cmap="gray", origin="lower", interpolation="bicubic")
        axes[row, 1].imshow(registered_slice, cmap="gray", origin="lower", interpolation="bicubic")
        axes[row, 2].imshow(atlas_slice, cmap="gray", origin="lower", interpolation="bicubic")
        axes[row, 2].imshow(
            registered_slice,
            cmap="magma",
            alpha=0.38,
            origin="lower",
            interpolation="bicubic",
        )
        _show_label_overlay(axes[row, 3], registered_slice, label_slice)

        axes[row, 0].set_ylabel(plane_names[row])
        for column in range(4):
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])

    for axis, title in zip(
        axes[0],
        (atlas_title, "Registered subject", "Intensity blend", "Atlas labels"),
    ):
        axis.set_title(title)
    figure.savefig(destination, dpi=300)
    plt.close(figure)


def _save_subject_montage(subject: np.ndarray, labels: np.ndarray, destination: Path) -> None:
    mask = labels > 0
    figure, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    plane_names = ("Sagittal", "Coronal", "Axial")

    for column, axis in enumerate((0, 1, 2)):
        index = _slice_index(mask, axis)
        subject_slice = _slice(subject, axis, index)
        label_slice = _slice(labels, axis, index)
        _show_label_overlay(axes[column], subject_slice, label_slice)
        axes[column].set_title(plane_names[column])
        axes[column].set_xticks([])
        axes[column].set_yticks([])

    figure.savefig(destination, dpi=300)
    plt.close(figure)


def run_alignment_test(
    *,
    subject_path: Path,
    atlas_path: Path,
    labels_path: Path,
    output_dir: Path,
) -> dict[str, object]:
    import ants

    output_dir.mkdir(parents=True, exist_ok=True)
    working_atlas = output_dir / "mousex_t2_native_scale.nii.gz"
    working_labels = output_dir / "mousex_labels_native_scale.nii.gz"
    working_subject = output_dir / "subject_cleaned.nii.gz"

    _scaled_atlas_copy(atlas_path, working_atlas, is_label=False)
    _scaled_atlas_copy(labels_path, working_labels, is_label=True)
    sanitization = _subject_working_copy(subject_path, working_subject)

    fixed = ants.image_read(str(working_atlas))
    moving = ants.image_read(str(working_subject))
    label_image = ants.image_read(str(working_labels))
    fixed_mask = ants.threshold_image(label_image, 0, 0, 0, 1)

    identity_moving = ants.resample_image_to_target(moving, fixed, interp_type="linear")
    registration = ants.registration(
        fixed=fixed,
        moving=moving,
        type_of_transform="SyNRA",
        outprefix=str(output_dir / "transform_"),
        mask=fixed_mask,
        mask_all_stages=False,
        verbose=True,
    )

    registered = registration["warpedmovout"]
    registered_path = output_dir / "subject_in_mousex_space.nii.gz"
    ants.image_write(registered, str(registered_path))

    labels_in_subject = ants.apply_transforms(
        fixed=moving,
        moving=label_image,
        transformlist=registration["invtransforms"],
        interpolator="genericLabel",
    )
    labels_in_subject_path = output_dir / "mousex_labels_in_subject_space.nii.gz"
    ants.image_write(labels_in_subject, str(labels_in_subject_path))

    atlas_array = fixed.numpy()
    identity_array = identity_moving.numpy()
    registered_array = registered.numpy()
    labels_array = np.rint(label_image.numpy()).astype(np.uint16)
    mask = labels_array > 0

    before = {
        "normalized_mutual_information": _normalized_mutual_information(atlas_array, identity_array, mask),
        "intensity_correlation": _correlation(atlas_array, identity_array, mask),
        "gradient_correlation": _gradient_correlation(atlas_array, identity_array, mask),
    }
    after = {
        "normalized_mutual_information": _normalized_mutual_information(atlas_array, registered_array, mask),
        "intensity_correlation": _correlation(atlas_array, registered_array, mask),
        "gradient_correlation": _gradient_correlation(atlas_array, registered_array, mask),
    }

    atlas_montage = output_dir / "atlas_space_alignment.png"
    subject_montage = output_dir / "subject_space_labels.png"
    _save_atlas_montage(atlas_array, registered_array, labels_array, atlas_montage)
    _save_subject_montage(moving.numpy(), np.rint(labels_in_subject.numpy()).astype(np.uint16), subject_montage)

    subject_label_values = np.unique(np.rint(labels_in_subject.numpy()).astype(np.uint16))
    summary: dict[str, object] = {
        "purpose": "Preliminary atlas compatibility test; not anatomical ground-truth validation.",
        "subject": str(subject_path),
        "atlas": str(atlas_path),
        "labels": str(labels_path),
        "mousex_scale_correction": 0.1,
        "subject_sanitization": sanitization,
        "registration": {
            "backend": "ANTsPy",
            "transform": "SyNRA",
            "forward_transforms": [str(path) for path in registration["fwdtransforms"]],
            "inverse_transforms": [str(path) for path in registration["invtransforms"]],
        },
        "metrics_before": before,
        "metrics_after": after,
        "metric_change": {
            key: float(after[key] - before[key]) for key in after
        },
        "label_integrity": {
            "atlas_nonzero_labels": int(np.count_nonzero(np.unique(labels_array))),
            "subject_nonzero_labels": int(np.count_nonzero(subject_label_values)),
            "subject_label_min": int(subject_label_values.min()),
            "subject_label_max": int(subject_label_values.max()),
        },
        "outputs": {
            "registered_subject": str(registered_path),
            "labels_in_subject_space": str(labels_in_subject_path),
            "atlas_space_montage": str(atlas_montage),
            "subject_space_montage": str(subject_montage),
        },
        "limitations": [
            "The subject is not confirmed to be a final-population skull-stripped T2 input.",
            "No manually delineated subject labels are available, so Dice accuracy cannot be measured.",
            "MouseX native through-plane resolution is 0.40 mm.",
        ],
    }
    summary_path = output_dir / "alignment_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test a subject T2 MRI against the MouseX atlas")
    parser.add_argument("--subject", type=Path, required=True)
    parser.add_argument("--atlas", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    summary = run_alignment_test(
        subject_path=args.subject.resolve(),
        atlas_path=args.atlas.resolve(),
        labels_path=args.labels.resolve(),
        output_dir=args.output_dir.resolve(),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
