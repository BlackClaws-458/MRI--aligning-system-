from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy import ndimage


PLANES = (
    ("Sagittal", 0),
    ("Coronal", 1),
    ("Axial", 2),
)


def _load(path: Path) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    image = nib.load(str(path), mmap=True)
    data = np.nan_to_num(np.asanyarray(image.dataobj), nan=0.0, posinf=0.0, neginf=0.0)
    while data.ndim > 3:
        data = data[..., 0]
    return data, np.asarray(image.affine), tuple(float(value) for value in image.header.get_zooms()[:3])


def _normalize(data: np.ndarray, mask: np.ndarray) -> np.ndarray:
    values = data[mask & np.isfinite(data)]
    if values.size == 0:
        return np.zeros(data.shape, dtype=np.float32)
    low, high = np.percentile(values, (1.0, 99.0))
    if high <= low:
        high = low + 1.0
    return np.clip((data.astype(np.float32) - low) / (high - low), 0.0, 1.0)


def _dice(first: np.ndarray, second: np.ndarray) -> float | None:
    denominator = int(first.sum()) + int(second.sum())
    if denominator == 0:
        return None
    return float(2.0 * np.logical_and(first, second).sum() / denominator)


def _jaccard(first: np.ndarray, second: np.ndarray) -> float | None:
    union = int(np.logical_or(first, second).sum())
    if union == 0:
        return None
    return float(np.logical_and(first, second).sum() / union)


def _surface(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndimage.binary_erosion(mask, structure=ndimage.generate_binary_structure(3, 1))


def _surface_distances(
    predicted: np.ndarray,
    truth: np.ndarray,
    spacing: tuple[float, float, float],
) -> dict[str, float | None]:
    predicted_surface = _surface(predicted)
    truth_surface = _surface(truth)
    if not np.any(predicted_surface) or not np.any(truth_surface):
        return {
            "mean_symmetric_surface_distance_mm": None,
            "hausdorff_95_mm": None,
        }

    distance_to_truth = ndimage.distance_transform_edt(~truth_surface, sampling=spacing)
    distance_to_predicted = ndimage.distance_transform_edt(~predicted_surface, sampling=spacing)
    first = distance_to_truth[predicted_surface]
    second = distance_to_predicted[truth_surface]
    combined = np.concatenate((first, second))
    return {
        "mean_symmetric_surface_distance_mm": float(combined.mean()),
        "hausdorff_95_mm": float(np.percentile(combined, 95.0)),
    }


def _gradient_correlation(
    source: np.ndarray,
    registered_reference: np.ndarray,
    mask: np.ndarray,
    spacing: tuple[float, float, float],
) -> float | None:
    source_gradient = np.sqrt(
        sum(component**2 for component in np.gradient(source.astype(np.float32), *spacing))
    )
    reference_gradient = np.sqrt(
        sum(
            component**2
            for component in np.gradient(registered_reference.astype(np.float32), *spacing)
        )
    )
    selected = mask & np.isfinite(source_gradient) & np.isfinite(reference_gradient)
    first = source_gradient[selected]
    second = reference_gradient[selected]
    if first.size < 2 or np.std(first) == 0 or np.std(second) == 0:
        return None
    return float(np.corrcoef(first, second)[0, 1])


def _slice_index(mask: np.ndarray, axis: int) -> int:
    coordinates = np.where(mask)
    if coordinates[axis].size == 0:
        return mask.shape[axis] // 2
    return int(np.median(coordinates[axis]))


def _plane_slice(volume: np.ndarray, axis: int, index: int) -> np.ndarray:
    return np.rot90(np.take(volume, index, axis=axis))


def _plane_spacing(
    spacing: tuple[float, float, float],
    axis: int,
) -> tuple[float, float]:
    if axis == 0:
        return spacing[1], spacing[2]
    if axis == 1:
        return spacing[0], spacing[2]
    return spacing[0], spacing[1]


def _crop_bounds(mask: np.ndarray, padding: int = 8) -> tuple[slice, slice]:
    coordinates = np.argwhere(mask)
    if coordinates.size == 0:
        return slice(None), slice(None)
    lower = np.maximum(coordinates.min(axis=0) - padding, 0)
    upper = np.minimum(coordinates.max(axis=0) + padding + 1, mask.shape)
    return slice(int(lower[0]), int(upper[0])), slice(int(lower[1]), int(upper[1]))


def _boundaries(labels: np.ndarray) -> np.ndarray:
    result = np.zeros(labels.shape, dtype=bool)
    for axis in (0, 1):
        first = [slice(None), slice(None)]
        second = [slice(None), slice(None)]
        first[axis] = slice(0, -1)
        second[axis] = slice(1, None)
        changed = labels[tuple(first)] != labels[tuple(second)]
        visible = (labels[tuple(first)] > 0) | (labels[tuple(second)] > 0)
        edges = changed & visible
        result[tuple(first)] |= edges
        result[tuple(second)] |= edges
    return result


def _label_colors(labels: np.ndarray) -> tuple[np.ndarray, mcolors.ListedColormap]:
    values = np.unique(labels)
    values = values[values > 0]
    indexed = np.zeros(labels.shape, dtype=np.int32)
    colors: list[tuple[float, float, float, float]] = [(0.0, 0.0, 0.0, 0.0)]
    for index, value in enumerate(values, start=1):
        indexed[labels == value] = index
        hue = (index * 0.618033988749895) % 1.0
        red, green, blue = mcolors.hsv_to_rgb((hue, 0.62, 1.0))
        colors.append((float(red), float(green), float(blue), 1.0))
    return indexed, mcolors.ListedColormap(colors)


def _draw(
    axis: object,
    image: np.ndarray,
    labels: np.ndarray | None,
    truth_mask: np.ndarray,
    predicted_mask: np.ndarray,
    spacing: tuple[float, float],
    title: str,
) -> None:
    crop = _crop_bounds(truth_mask | predicted_mask)
    image = image[crop]
    truth_mask = truth_mask[crop]
    predicted_mask = predicted_mask[crop]
    labels = labels[crop] if labels is not None else None
    column_spacing, row_spacing = spacing
    extent = [0.0, image.shape[1] * column_spacing, 0.0, image.shape[0] * row_spacing]
    axis.imshow(image, cmap="gray", origin="lower", interpolation="bicubic", extent=extent)
    if labels is not None:
        indexed, color_map = _label_colors(labels)
        axis.imshow(
            np.ma.masked_where(indexed == 0, indexed),
            cmap=color_map,
            alpha=0.34,
            origin="lower",
            interpolation="nearest",
            extent=extent,
            vmin=0,
            vmax=max(1, int(indexed.max())),
        )
        label_edges = _boundaries(labels)
        axis.contour(
            label_edges.astype(np.uint8),
            levels=[0.5],
            colors=["white"],
            linewidths=0.35,
            origin="lower",
            extent=extent,
        )
    axis.contour(
        truth_mask.astype(np.uint8),
        levels=[0.5],
        colors=["#35d6ff"],
        linewidths=1.0,
        origin="lower",
        extent=extent,
    )
    axis.contour(
        predicted_mask.astype(np.uint8),
        levels=[0.5],
        colors=["#ff5b57"],
        linewidths=0.8,
        origin="lower",
        extent=extent,
    )
    axis.set_title(title, fontsize=10)
    axis.set_aspect("equal")
    axis.set_xticks([])
    axis.set_yticks([])


def assess(
    *,
    source_mri: Path,
    brain_mask: Path,
    registered_reference: Path,
    transformed_labels: Path,
    output_directory: Path,
    atlas_name: str = "allen_mouse_100um",
    truth_mask_description: str = "benchmark binary brain mask",
    region_validation_note: str | None = None,
) -> dict[str, object]:
    source, source_affine, spacing = _load(source_mri)
    truth_values, truth_affine, truth_spacing = _load(brain_mask)
    reference, reference_affine, reference_spacing = _load(registered_reference)
    label_values, label_affine, label_spacing = _load(transformed_labels)

    shapes = {source.shape, truth_values.shape, reference.shape, label_values.shape}
    if len(shapes) != 1:
        raise ValueError(f"All proof outputs must share one grid; found shapes: {sorted(shapes)}")
    for affine in (truth_affine, reference_affine, label_affine):
        if not np.allclose(source_affine, affine, rtol=0.0, atol=1e-4):
            raise ValueError("All proof outputs must share the prepared MRI affine matrix")
    for other_spacing in (truth_spacing, reference_spacing, label_spacing):
        if not np.allclose(spacing, other_spacing, rtol=0.0, atol=1e-5):
            raise ValueError("All proof outputs must share the prepared MRI voxel spacing")

    truth_mask = truth_values > 0
    labels = np.rint(label_values).astype(np.int32)
    predicted_mask = labels > 0
    overlap = np.logical_and(truth_mask, predicted_mask)
    normalized_source = _normalize(source, truth_mask)
    normalized_reference = _normalize(reference, predicted_mask)
    truth_count = int(truth_mask.sum())
    predicted_count = int(predicted_mask.sum())
    intersection_count = int(overlap.sum())
    precision = float(intersection_count / predicted_count) if predicted_count else None
    recall = float(intersection_count / truth_count) if truth_count else None

    metrics: dict[str, object] = {
        "foreground_dice": _dice(predicted_mask, truth_mask),
        "foreground_jaccard": _jaccard(predicted_mask, truth_mask),
        "foreground_precision": precision,
        "foreground_recall": recall,
        "atlas_to_manual_brain_volume_ratio": (
            float(predicted_count / truth_count) if truth_count else None
        ),
        **_surface_distances(predicted_mask, truth_mask, spacing),
        "gradient_magnitude_correlation_inside_overlap": _gradient_correlation(
            normalized_source,
            normalized_reference,
            overlap,
            spacing,
        ),
        "registered_region_ids": int(np.count_nonzero(np.unique(labels))),
    }

    output_directory.mkdir(parents=True, exist_ok=True)
    safe_atlas_name = "".join(
        character if character.isalnum() or character in ("-", "_") else "_"
        for character in atlas_name
    )
    qc_path = output_directory / f"brainglobe_{safe_atlas_name}_qc.png"
    figure, axes = plt.subplots(3, 3, figsize=(13.5, 12.5), constrained_layout=True)
    combined_mask = truth_mask | predicted_mask
    for row, (plane_name, axis_index) in enumerate(PLANES):
        index = _slice_index(truth_mask, axis_index)
        source_slice = _plane_slice(normalized_source, axis_index, index)
        reference_slice = _plane_slice(normalized_reference, axis_index, index)
        label_slice = _plane_slice(labels, axis_index, index)
        truth_slice = _plane_slice(truth_mask, axis_index, index)
        predicted_slice = _plane_slice(predicted_mask, axis_index, index)
        plane_spacing = _plane_spacing(spacing, axis_index)
        _draw(
            axes[row, 0],
            source_slice,
            None,
            truth_slice,
            predicted_slice,
            plane_spacing,
            f"{plane_name} {index}: subject MRI",
        )
        _draw(
            axes[row, 1],
            reference_slice,
            None,
            truth_slice,
            predicted_slice,
            plane_spacing,
            f"{plane_name} {index}: registered {atlas_name} template",
        )
        _draw(
            axes[row, 2],
            source_slice,
            label_slice,
            truth_slice,
            predicted_slice,
            plane_spacing,
            f"{plane_name} {index}: {atlas_name} labels on subject",
        )

    figure.suptitle(
        f"BrainGlobe {atlas_name}: cyan = benchmark mask, red = registered atlas boundary",
        fontsize=14,
    )
    figure.savefig(qc_path, dpi=240, facecolor="white")
    plt.close(figure)

    result: dict[str, object] = {
        "scientific_status": "experimental_positive_control_not_production_validated",
        "valid_comparisons": (
            f"Foreground overlap and boundaries compare the registered {atlas_name} brain footprint with "
            f"the {truth_mask_description}. Gradient correlation compares structural "
            "edges across modalities after registration."
        ),
        "invalid_comparison_not_reported": (
            region_validation_note
            or f"Region-wise Dice is not computed because no independent expert segmentation "
            f"in the {atlas_name} ontology was supplied."
        ),
        "grid": {
            "shape": list(source.shape),
            "spacing_mm": list(spacing),
            "orientation": list(nib.aff2axcodes(source_affine)),
        },
        "metrics": metrics,
        "outputs": {"qc_image": str(qc_path)},
    }
    summary_path = output_directory / f"brainglobe_{safe_atlas_name}_qc.json"
    summary_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    result["outputs"] = {
        "qc_image": str(qc_path),
        "summary": str(summary_path),
    }
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Assess an isolated BrainGlobe CCFv3 proof run")
    parser.add_argument("--source-mri", type=Path, required=True)
    parser.add_argument("--brain-mask", type=Path, required=True)
    parser.add_argument("--registered-reference", type=Path, required=True)
    parser.add_argument("--transformed-labels", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--atlas-name", default="allen_mouse_100um")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    result = assess(
        source_mri=args.source_mri.resolve(),
        brain_mask=args.brain_mask.resolve(),
        registered_reference=args.registered_reference.resolve(),
        transformed_labels=args.transformed_labels.resolve(),
        output_directory=args.output_directory.resolve(),
        atlas_name=args.atlas_name,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
