from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np


def _nifti_files(path: Path) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for child in sorted(path.iterdir()):
        if not child.is_file():
            continue
        lower_name = child.name.lower()
        if lower_name.endswith(".nii") or lower_name.endswith(".nii.gz"):
            files[child.name] = child
    return files


def _load_mask_profile(mask_path: Path) -> dict[str, Any]:
    image = nib.load(str(mask_path), mmap=True)
    try:
        data = np.nan_to_num(np.asanyarray(image.dataobj), nan=0.0, posinf=0.0, neginf=0.0)
        while data.ndim > 3:
            data = data[..., 0]
        finite = data[np.isfinite(data)]
        if finite.size == 0:
            binary_like = False
            foreground_fraction = 0.0
            unique_preview: list[float] = []
        else:
            binary_like = bool(np.mean(np.isclose(finite, 0.0) | np.isclose(finite, 1.0)) > 0.999)
            foreground_fraction = float(np.count_nonzero(np.abs(finite) > 1.0e-8) / finite.size)
            unique = np.unique(finite)
            unique_preview = [float(value) for value in unique[:8]]

        return {
            "binary_like": binary_like,
            "foreground_fraction": foreground_fraction,
            "unique_preview": unique_preview,
        }
    finally:
        if hasattr(image, "uncache"):
            image.uncache()


def _grid_summary(path: Path) -> dict[str, Any]:
    image = nib.load(str(path), mmap=True)
    try:
        spacing = tuple(float(value) for value in image.header.get_zooms()[:3])
        shape = tuple(int(value) for value in image.shape[:3])
        largest_spacing = max(spacing)
        smallest_spacing = min(spacing)
        thick_axis_index = spacing.index(largest_spacing)
        return {
            "shape": list(shape),
            "spacing": list(spacing),
            "orientation": list(nib.aff2axcodes(image.affine)),
            "affine": np.asarray(image.affine).tolist(),
            "largest_spacing": largest_spacing,
            "smallest_spacing": smallest_spacing,
            "anisotropy_ratio": largest_spacing / smallest_spacing if smallest_spacing > 0 else None,
            "thick_axis_index": thick_axis_index,
            "thick_axis_slices": shape[thick_axis_index],
        }
    finally:
        if hasattr(image, "uncache"):
            image.uncache()


def _same_spacing(first: list[float], second: list[float]) -> bool:
    return bool(np.allclose(first, second, atol=1e-6))


def _same_affine(first: list[list[float]], second: list[list[float]]) -> tuple[bool, float]:
    difference = float(np.max(np.abs(np.asarray(first) - np.asarray(second))))
    return difference <= 1.0e-5, difference


def _candidate_quality(
    *,
    shape_matches: bool,
    spacing_matches: bool,
    affine_matches: bool,
    binary_like: bool,
    foreground_fraction: float,
    largest_spacing: float,
    anisotropy_ratio: float,
    thick_axis_slices: int,
    max_spacing: float,
    max_anisotropy: float,
    min_thick_axis_slices: int,
) -> tuple[str, list[str]]:
    reasons: list[str] = []
    if not shape_matches:
        reasons.append("MRI/mask shape mismatch")
    if not spacing_matches:
        reasons.append("MRI/mask spacing mismatch")
    if not affine_matches:
        reasons.append("MRI/mask affine mismatch")
    if not binary_like:
        reasons.append("mask is not binary-like")
    if foreground_fraction < 0.001 or foreground_fraction > 0.50:
        reasons.append("mask foreground fraction is implausible")
    if largest_spacing > max_spacing:
        reasons.append(f"largest voxel spacing {largest_spacing:.3g} mm is above {max_spacing:.3g} mm")
    if anisotropy_ratio > max_anisotropy:
        reasons.append(f"spacing anisotropy {anisotropy_ratio:.3g}x is above {max_anisotropy:.3g}x")
    if thick_axis_slices < min_thick_axis_slices:
        reasons.append(f"only {thick_axis_slices} slices on the thickest axis")

    if not reasons:
        return "passes_resolution_and_mask_screen", reasons
    if (
        shape_matches
        and spacing_matches
        and affine_matches
        and binary_like
        and 0.001 <= foreground_fraction <= 0.50
    ):
        return "usable_with_low_confidence_warning", reasons
    return "not_recommended", reasons


def scan_pairs(
    *,
    src_dir: Path,
    mask_dir: Path,
    max_spacing: float,
    max_anisotropy: float,
    min_thick_axis_slices: int,
) -> dict[str, Any]:
    src_files = _nifti_files(src_dir)
    mask_files = _nifti_files(mask_dir)
    shared_names = sorted(set(src_files) & set(mask_files))
    records: list[dict[str, Any]] = []

    for name in shared_names:
        mri_grid = _grid_summary(src_files[name])
        mask_grid = _grid_summary(mask_files[name])
        mask_profile = _load_mask_profile(mask_files[name])
        affine_matches, affine_max_abs_difference = _same_affine(mri_grid["affine"], mask_grid["affine"])
        spacing_matches = _same_spacing(mri_grid["spacing"], mask_grid["spacing"])
        shape_matches = mri_grid["shape"] == mask_grid["shape"]
        status, reasons = _candidate_quality(
            shape_matches=shape_matches,
            spacing_matches=spacing_matches,
            affine_matches=affine_matches,
            binary_like=bool(mask_profile["binary_like"]),
            foreground_fraction=float(mask_profile["foreground_fraction"]),
            largest_spacing=float(mri_grid["largest_spacing"]),
            anisotropy_ratio=float(mri_grid["anisotropy_ratio"]),
            thick_axis_slices=int(mri_grid["thick_axis_slices"]),
            max_spacing=max_spacing,
            max_anisotropy=max_anisotropy,
            min_thick_axis_slices=min_thick_axis_slices,
        )
        records.append(
            {
                "name": name,
                "mri_path": str(src_files[name]),
                "mask_path": str(mask_files[name]),
                "status": status,
                "reasons": reasons,
                "mri": {
                    key: value
                    for key, value in mri_grid.items()
                    if key != "affine"
                },
                "mask": {
                    "shape": mask_grid["shape"],
                    "spacing": mask_grid["spacing"],
                    "orientation": mask_grid["orientation"],
                    **mask_profile,
                    "affine_max_abs_difference": affine_max_abs_difference,
                },
            }
        )

    records.sort(
        key=lambda record: (
            record["status"] != "passes_resolution_and_mask_screen",
            record["status"] != "usable_with_low_confidence_warning",
            float(record["mri"]["largest_spacing"]),
            float(record["mri"]["anisotropy_ratio"]),
            -int(record["mri"]["thick_axis_slices"]),
            record["name"],
        )
    )

    status_counts: dict[str, int] = {}
    for record in records:
        status_counts[record["status"]] = status_counts.get(record["status"], 0) + 1

    return {
        "src_dir": str(src_dir),
        "mask_dir": str(mask_dir),
        "thresholds": {
            "max_spacing": max_spacing,
            "max_anisotropy": max_anisotropy,
            "min_thick_axis_slices": min_thick_axis_slices,
        },
        "src_file_count": len(src_files),
        "mask_file_count": len(mask_files),
        "matched_pair_count": len(shared_names),
        "status_counts": status_counts,
        "best_candidates": records[:10],
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Rank MRI/mask NIfTI pairs by spacing and mask compatibility.")
    parser.add_argument("--src-dir", type=Path, required=True)
    parser.add_argument("--mask-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-spacing", type=float, default=0.25)
    parser.add_argument("--max-anisotropy", type=float, default=3.0)
    parser.add_argument("--min-thick-axis-slices", type=int, default=50)
    args = parser.parse_args()

    summary = scan_pairs(
        src_dir=args.src_dir.resolve(),
        mask_dir=args.mask_dir.resolve(),
        max_spacing=args.max_spacing,
        max_anisotropy=args.max_anisotropy,
        min_thick_axis_slices=args.min_thick_axis_slices,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("matched_pair_count", "status_counts", "best_candidates")}, indent=2))


if __name__ == "__main__":
    main()
