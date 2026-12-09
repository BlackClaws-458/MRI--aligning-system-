from __future__ import annotations

import argparse
import csv
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to, resample_to_output
from scipy.ndimage import gaussian_filter

from app.engines.acquisition_harmonization_engine import AcquisitionHarmonizationEngine
from app.engines.nifti_reader_engine import NiftiReaderEngine
from app.engines.registration_engine import NAMED_REGISTRATION_RECIPES
from app.engines.registration_tuning_engine import (
    RegistrationTuningEngine,
    RegistrationTuningInput,
    RegistrationTuningRecipe,
    RegistrationTuningStage,
)


BACKEND_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_ROOT.parent
DEFAULT_PACKAGE_ROOT = PROJECT_ROOT / "references" / "ma-in-vivo" / "package" / "BNL_NHMFL_In-vivo"
DEFAULT_REFERENCE_ROOT = BACKEND_ROOT / "data" / "atlas" / "ma_xe2_extended_mousex"
DEFAULT_MAPPING_PATH = BACKEND_ROOT / "data" / "atlas" / "mousex_to_ma_parent_mapping.csv"
DEFAULT_OUTPUT_ROOT = BACKEND_ROOT / "storage" / "harmonization_benchmark"
VARIANT_SPACING_MM: dict[str, tuple[float, float, float] | None] = {
    "native": None,
    "standard_0p2_iso": (0.2, 0.2, 0.2),
    "coarse_0p4_through_plane": (0.1, 0.1, 0.4),
    "unsupported_0p8_through_plane": (0.1, 0.1, 0.8),
}


def _subject_pairs(package_root: Path) -> dict[str, tuple[Path, Path]]:
    anatomy: dict[str, tuple[str, Path]] = {}
    labels: dict[str, tuple[str, Path]] = {}
    for path in package_root.glob("*.nii*"):
        stem = path.name[:-7] if path.name.casefold().endswith(".nii.gz") else path.stem
        anatomy_match = re.fullmatch(r"C57_(.+)_invivo", stem, flags=re.IGNORECASE)
        label_match = re.fullmatch(r"Atlas_(.+)_invivo", stem, flags=re.IGNORECASE)
        if anatomy_match:
            subject_id = anatomy_match.group(1)
            anatomy[subject_id.casefold()] = (subject_id, path)
        elif label_match:
            subject_id = label_match.group(1)
            labels[subject_id.casefold()] = (subject_id, path)

    keys = sorted(set(anatomy) & set(labels))
    return {anatomy[key][0]: (anatomy[key][1], labels[key][1]) for key in keys}


def _save_like(data: np.ndarray, source: nib.spatialimages.SpatialImage, path: Path) -> None:
    header = source.header.copy()
    header.set_data_dtype(data.dtype)
    header.set_xyzt_units("mm", "sec")
    output = nib.Nifti1Image(data, source.affine, header)
    output.set_qform(source.affine, code=2)
    output.set_sform(source.affine, code=2)
    nib.save(output, str(path))


def _masked_native_pair(mri_path: Path, labels_path: Path, output_dir: Path) -> tuple[Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    mri_image = nib.load(str(mri_path))
    labels_image = nib.load(str(labels_path))
    mri = np.asarray(mri_image.dataobj, dtype=np.float32)
    labels = np.rint(np.asarray(labels_image.dataobj)).astype(np.int16)
    mask = labels > 0
    masked_path = output_dir / "mri.nii.gz"
    labels_output_path = output_dir / "ground_truth_labels.nii.gz"
    mask_path = output_dir / "brain_mask.nii.gz"
    _save_like(np.where(mask, mri, 0).astype(np.float32), mri_image, masked_path)
    _save_like(labels, labels_image, labels_output_path)
    _save_like(mask.astype(np.uint8), labels_image, mask_path)
    return masked_path, labels_output_path, mask_path


def _anti_alias_image(
    image: nib.spatialimages.SpatialImage,
    target_spacing_mm: tuple[float, float, float],
) -> nib.Nifti1Image:
    source_spacing = np.asarray(image.header.get_zooms()[:3], dtype=np.float64)
    target_spacing = np.asarray(target_spacing_mm, dtype=np.float64)
    source_fwhm = source_spacing
    target_fwhm = np.maximum(target_spacing, source_spacing)
    sigma_mm = np.sqrt(np.maximum(target_fwhm**2 - source_fwhm**2, 0.0)) / 2.355
    sigma_voxels = sigma_mm / source_spacing
    data = np.asarray(image.dataobj, dtype=np.float32)
    smoothed = gaussian_filter(data, sigma=tuple(float(value) for value in sigma_voxels), mode="nearest")
    header = image.header.copy()
    header.set_data_dtype(np.float32)
    return nib.Nifti1Image(smoothed.astype(np.float32), image.affine, header)


def _resampled_pair(
    native_mri_path: Path,
    native_labels_path: Path,
    target_spacing_mm: tuple[float, float, float],
    output_dir: Path,
) -> tuple[Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    mri_image = nib.load(str(native_mri_path))
    labels_image = nib.load(str(native_labels_path))
    antialiased = _anti_alias_image(mri_image, target_spacing_mm)
    resampled_mri = resample_to_output(
        antialiased,
        voxel_sizes=target_spacing_mm,
        order=3,
        mode="constant",
        cval=0.0,
    )
    target_grid = (resampled_mri.shape, resampled_mri.affine)
    resampled_labels = resample_from_to(labels_image, target_grid, order=0, mode="constant", cval=0.0)
    labels = np.rint(np.asarray(resampled_labels.dataobj)).astype(np.int16)
    mask = labels > 0
    mri = np.asarray(resampled_mri.dataobj, dtype=np.float32)

    mri_path = output_dir / "mri.nii.gz"
    labels_path = output_dir / "ground_truth_labels.nii.gz"
    mask_path = output_dir / "brain_mask.nii.gz"
    _save_like(np.where(mask, mri, 0).astype(np.float32), resampled_mri, mri_path)
    _save_like(labels, resampled_labels, labels_path)
    _save_like(mask.astype(np.uint8), resampled_labels, mask_path)
    return mri_path, labels_path, mask_path


def _binary_mask(source_labels_path: Path, output_path: Path) -> Path:
    labels_image = nib.load(str(source_labels_path))
    labels = np.rint(np.asarray(labels_image.dataobj)).astype(np.int32)
    _save_like((labels > 0).astype(np.uint8), labels_image, output_path)
    return output_path


def _recipe(name: str) -> RegistrationTuningRecipe:
    stages = NAMED_REGISTRATION_RECIPES[name]
    return RegistrationTuningRecipe(
        name=name,
        description=f"Production harmonization route: {name}",
        stages=tuple(
            RegistrationTuningStage(transform=transform, kwargs=kwargs)
            for transform, kwargs in stages
        ),
    )


def _profile_dict(mri_path: Path, reference_metadata: Any) -> dict[str, Any]:
    source_metadata = NiftiReaderEngine().read_metadata(mri_path)
    result = AcquisitionHarmonizationEngine().profile(
        source_metadata=source_metadata,
        reference_metadata=reference_metadata,
    )
    return result.to_dict()


def _qc_figure(
    *,
    mri_path: Path,
    prediction_path: Path,
    truth_path: Path,
    mapping_path: Path,
    output_path: Path,
    title: str,
) -> None:
    mri = np.asarray(nib.as_closest_canonical(nib.load(str(mri_path))).dataobj, dtype=np.float32)
    prediction = np.rint(
        np.asarray(nib.as_closest_canonical(nib.load(str(prediction_path))).dataobj)
    ).astype(np.int32)
    truth = np.rint(np.asarray(nib.as_closest_canonical(nib.load(str(truth_path))).dataobj)).astype(np.int32)
    for derived_id, parent_id in _parent_mapping(mapping_path).items():
        prediction[prediction == derived_id] = parent_id
    foreground = truth > 0
    center = tuple(
        int(round(value))
        for value in np.argwhere(foreground).mean(axis=0)
    ) if np.any(foreground) else tuple(size // 2 for size in mri.shape)
    finite = mri[np.isfinite(mri) & foreground]
    low, high = np.percentile(finite, [1, 99]) if finite.size else (float(np.nanmin(mri)), float(np.nanmax(mri)))
    maximum_label = max(int(prediction.max(initial=0)), int(truth.max(initial=0)), 1)

    figure, axes = plt.subplots(3, 3, figsize=(11, 10), facecolor="#05090d")
    planes = (
        ("Sagittal", 0, center[0]),
        ("Coronal", 1, center[1]),
        ("Axial", 2, center[2]),
    )
    for row, (plane_name, axis_index, index) in enumerate(planes):
        mri_slice = np.rot90(np.take(mri, index, axis=axis_index))
        predicted_slice = np.rot90(np.take(prediction, index, axis=axis_index))
        truth_slice = np.rot90(np.take(truth, index, axis=axis_index))
        disagreement = (predicted_slice != truth_slice) & ((predicted_slice > 0) | (truth_slice > 0))
        for column, (column_name, overlay) in enumerate(
            (("Prediction", predicted_slice), ("Ground truth", truth_slice), ("Disagreement", disagreement))
        ):
            axis = axes[row, column]
            axis.imshow(mri_slice, cmap="gray", vmin=low, vmax=high, interpolation="nearest")
            if column < 2:
                masked = np.ma.masked_where(overlay == 0, overlay)
                axis.imshow(
                    masked,
                    cmap="turbo",
                    vmin=1,
                    vmax=maximum_label,
                    alpha=0.48,
                    interpolation="nearest",
                )
            else:
                masked = np.ma.masked_where(~overlay, overlay)
                axis.imshow(
                    masked,
                    cmap="Reds",
                    vmin=0,
                    vmax=1,
                    alpha=0.8,
                    interpolation="nearest",
                )
            axis.set_title(f"{plane_name}: {column_name}", color="white", fontsize=10)
            axis.axis("off")
    figure.suptitle(title, color="white", fontsize=14)
    figure.tight_layout()
    figure.savefig(output_path, dpi=170, facecolor=figure.get_facecolor(), bbox_inches="tight")
    plt.close(figure)


def _parent_mapping(mapping_path: Path) -> dict[int, int]:
    mapping: dict[int, int] = {}
    with mapping_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            include = str(row.get("include", "")).strip().casefold()
            parent_id = str(row.get("parent_ma_id", "")).strip()
            source_id = str(row.get("source_label_id", "")).strip()
            if include in {"yes", "true", "1"} and parent_id and source_id:
                mapping[1000 + int(source_id)] = int(parent_id)
    return mapping


def render_existing_qc(*, output_root: Path, mapping_path: Path) -> int:
    summary_path = output_root / "benchmark_summary.json"
    if not summary_path.is_file():
        raise RuntimeError(f"Benchmark summary does not exist: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rendered = 0
    for row in summary.get("rows", []):
        if row.get("registration_status") != "completed":
            continue
        subject_id = str(row["subject_id"])
        variant = str(row["variant"])
        recipe_name = str(row["recommended_recipe"])
        variant_root = output_root / "subjects" / subject_id / variant
        _qc_figure(
            mri_path=variant_root / "input" / "mri.nii.gz",
            prediction_path=(
                variant_root
                / "registration"
                / recipe_name
                / "transformed_labels.nii.gz"
            ),
            truth_path=variant_root / "input" / "ground_truth_labels.nii.gz",
            mapping_path=mapping_path,
            output_path=variant_root / "registration_qc.png",
            title=f"{subject_id} | {variant} | {recipe_name}",
        )
        rendered += 1
    return rendered


def compare_existing_coarse_baseline(
    *,
    output_root: Path,
    reference_root: Path,
    mapping_path: Path,
) -> dict[str, Any]:
    summary_path = output_root / "benchmark_summary.json"
    if not summary_path.is_file():
        raise RuntimeError(f"Benchmark summary does not exist: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    reference_mri_path = reference_root / "reference_mri.nii.gz"
    reference_labels_path = reference_root / "extended_labels.nii.gz"
    reference_mask_path = output_root / "reference_mask.nii.gz"
    comparisons: list[dict[str, Any]] = []

    for row in summary.get("rows", []):
        if row.get("resolution_tier") != "coarse_only" or row.get("registration_status") != "completed":
            continue
        subject_id = str(row["subject_id"])
        variant = str(row["variant"])
        selected_recipe = str(row["recommended_recipe"])
        variant_root = output_root / "subjects" / subject_id / variant
        tuning_input = RegistrationTuningInput(
            moving_mri_path=variant_root / "input" / "mri.nii.gz",
            moving_mask_path=variant_root / "input" / "brain_mask.nii.gz",
            reference_mri_path=reference_mri_path,
            reference_mask_path=reference_mask_path,
            atlas_labels_path=reference_labels_path,
            ground_truth_labels_path=variant_root / "input" / "ground_truth_labels.nii.gz",
            parent_mapping_csv_path=mapping_path,
        )
        baseline_root = variant_root / "baseline_registration"
        baseline_score_path = baseline_root / "direct_syn_dense_affine" / "score_summary.json"
        baseline_labels_path = baseline_root / "direct_syn_dense_affine" / "transformed_labels.nii.gz"
        if baseline_score_path.is_file() and baseline_labels_path.is_file():
            baseline_score = json.loads(baseline_score_path.read_text(encoding="utf-8"))
            baseline_status = "completed"
            baseline_error = None
        else:
            baseline = RegistrationTuningEngine(
                results_root=baseline_root,
            ).run_recipe(
                tuning_input=tuning_input,
                recipe=_recipe("direct_syn_dense_affine"),
            )
            baseline_score = baseline.score_summary or {}
            baseline_status = baseline.status
            baseline_error = baseline.error
            baseline_labels_path = (
                Path(baseline.transformed_labels_path)
                if baseline.transformed_labels_path
                else baseline_labels_path
            )
        selected_score = float(row["weighted_mean_region_dice"])
        baseline_weighted = baseline_score.get("weighted_mean_region_dice")
        comparison = {
            "subject_id": subject_id,
            "variant": variant,
            "selected_recipe": selected_recipe,
            "selected_weighted_mean_region_dice": selected_score,
            "baseline_recipe": "direct_syn_dense_affine",
            "baseline_status": baseline_status,
            "baseline_weighted_mean_region_dice": baseline_weighted,
            "selected_minus_baseline_weighted_dice": (
                selected_score - float(baseline_weighted)
                if baseline_weighted is not None
                else None
            ),
            "selected_foreground_dice": row.get("foreground_dice"),
            "baseline_foreground_dice": baseline_score.get("foreground_dice"),
            "error": baseline_error,
        }
        comparisons.append(comparison)
        if baseline_labels_path.is_file():
            _qc_figure(
                mri_path=tuning_input.moving_mri_path,
                prediction_path=baseline_labels_path,
                truth_path=tuning_input.ground_truth_labels_path,
                mapping_path=mapping_path,
                output_path=variant_root / "baseline_direct_syn_qc.png",
                title=f"{subject_id} | {variant} | direct_syn_dense_affine baseline",
            )

    result = {
        "comparison": "coarse_regularized_syn vs previous direct_syn_dense_affine on identical coarse inputs",
        "comparisons": comparisons,
    }
    (output_root / "coarse_recipe_comparison.json").write_text(
        json.dumps(result, indent=2, default=str),
        encoding="utf-8",
    )
    with (output_root / "coarse_recipe_comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        columns = (
            "subject_id",
            "variant",
            "selected_recipe",
            "selected_weighted_mean_region_dice",
            "baseline_recipe",
            "baseline_status",
            "baseline_weighted_mean_region_dice",
            "selected_minus_baseline_weighted_dice",
            "selected_foreground_dice",
            "baseline_foreground_dice",
            "error",
        )
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows({column: comparison.get(column) for column in columns} for comparison in comparisons)

    baseline_by_subject = {
        comparison["subject_id"]: comparison["baseline_weighted_mean_region_dice"]
        for comparison in comparisons
        if comparison["baseline_weighted_mean_region_dice"] is not None
    }
    final_policy_rows: list[dict[str, Any]] = []
    for row in summary.get("rows", []):
        if row.get("registration_status") != "completed":
            continue
        final_row = dict(row)
        if final_row.get("resolution_tier") == "coarse_only":
            baseline_weighted = baseline_by_subject.get(str(final_row["subject_id"]))
            if baseline_weighted is not None:
                final_row["weighted_mean_region_dice"] = baseline_weighted
                final_row["recommended_recipe"] = "direct_syn_dense_affine"
        final_policy_rows.append(final_row)
    _score_chart(final_policy_rows, output_root / "final_policy_weighted_dice.png")
    return result


def _write_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    columns = (
        "subject_id",
        "variant",
        "dimensions",
        "spacing_mm",
        "resolution_tier",
        "confidence",
        "allowed_detail_level",
        "registration_allowed",
        "recommended_recipe",
        "registration_status",
        "weighted_mean_region_dice",
        "mean_region_dice",
        "foreground_dice",
        "voxel_accuracy_inside_ground_truth_foreground",
        "error",
    )
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows({column: row.get(column) for column in columns} for row in rows)


def _score_chart(rows: list[dict[str, Any]], output_path: Path) -> None:
    successful = [row for row in rows if row.get("weighted_mean_region_dice") is not None]
    if not successful:
        return
    labels = [f"{row['subject_id']}\n{row['variant']}" for row in successful]
    scores = [100.0 * float(row["weighted_mean_region_dice"]) for row in successful]
    colors = [
        "#64b5f6" if row["resolution_tier"] == "fine" else
        "#81c784" if row["resolution_tier"] == "standard" else
        "#ffca5c"
        for row in successful
    ]
    figure, axis = plt.subplots(figsize=(max(9, len(labels) * 1.45), 5.5), facecolor="#071018")
    axis.set_facecolor("#071018")
    bars = axis.bar(labels, scores, color=colors, width=0.68)
    axis.set_ylim(0, 100)
    axis.set_ylabel("Weighted region Dice (%)", color="white")
    axis.tick_params(axis="x", colors="white", labelsize=8)
    axis.tick_params(axis="y", colors="white")
    axis.grid(axis="y", color="#29404f", alpha=0.55)
    for spine in axis.spines.values():
        spine.set_color("#29404f")
    for bar, score in zip(bars, scores):
        axis.text(bar.get_x() + bar.get_width() / 2, score + 1.2, f"{score:.1f}%", ha="center", color="white")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, facecolor=figure.get_facecolor(), bbox_inches="tight")
    plt.close(figure)


def run_benchmark(
    *,
    package_root: Path,
    reference_root: Path,
    mapping_path: Path,
    output_root: Path,
    selected_subjects: list[str],
    profile_only: bool,
) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    pairs = _subject_pairs(package_root)
    if len(pairs) != 11:
        raise RuntimeError(f"Expected 11 Ma/NITRC MRI-label pairs; found {len(pairs)}")

    reference_mri_path = reference_root / "reference_mri.nii.gz"
    reference_labels_path = reference_root / "extended_labels.nii.gz"
    trusted_labels_path = reference_root / "trusted_ma_labels.nii.gz"
    reference_metadata = NiftiReaderEngine().read_metadata(reference_mri_path)
    reference_mask_path = _binary_mask(trusted_labels_path, output_root / "reference_mask.nii.gz")

    native_profiles: dict[str, Any] = {}
    for subject_id, (mri_path, _) in pairs.items():
        native_profiles[subject_id] = _profile_dict(mri_path, reference_metadata)
    (output_root / "native_profiles.json").write_text(
        json.dumps(native_profiles, indent=2),
        encoding="utf-8",
    )

    rows: list[dict[str, Any]] = []
    selected_by_key = {subject.casefold(): subject for subject in selected_subjects}
    available_by_key = {subject.casefold(): subject for subject in pairs}
    missing = sorted(set(selected_by_key) - set(available_by_key))
    if missing:
        raise RuntimeError(f"Unknown requested Ma/NITRC subjects: {', '.join(missing)}")

    if not profile_only:
        for requested_key in selected_by_key:
            subject_id = available_by_key[requested_key]
            if subject_id.casefold() == "xe2":
                raise RuntimeError("Xe2 cannot be a held-out subject because it anchors the single-atlas reference")
            subject_mri_path, subject_labels_path = pairs[subject_id]
            subject_root = output_root / "subjects" / subject_id
            native_mri_path, native_labels_path, _ = _masked_native_pair(
                subject_mri_path,
                subject_labels_path,
                subject_root / "source_native",
            )

            for variant, target_spacing in VARIANT_SPACING_MM.items():
                variant_root = subject_root / variant
                if target_spacing is None:
                    mri_path, labels_path, mask_path = _masked_native_pair(
                        subject_mri_path,
                        subject_labels_path,
                        variant_root / "input",
                    )
                else:
                    mri_path, labels_path, mask_path = _resampled_pair(
                        native_mri_path,
                        native_labels_path,
                        target_spacing,
                        variant_root / "input",
                    )

                profile = _profile_dict(mri_path, reference_metadata)
                decision = profile["decision"]
                source = profile["source"]
                row: dict[str, Any] = {
                    "subject_id": subject_id,
                    "variant": variant,
                    "dimensions": "x".join(str(value) for value in source["dimensions"]),
                    "spacing_mm": "x".join(f"{float(value):.4g}" for value in source["spacing_mm"]),
                    "resolution_tier": decision["resolution_tier"],
                    "confidence": decision["confidence"],
                    "allowed_detail_level": decision["allowed_detail_level"],
                    "registration_allowed": decision["registration_allowed"],
                    "recommended_recipe": decision["recommended_registration_recipe"],
                    "registration_status": "blocked" if not decision["registration_allowed"] else "pending",
                    "weighted_mean_region_dice": None,
                    "mean_region_dice": None,
                    "foreground_dice": None,
                    "voxel_accuracy_inside_ground_truth_foreground": None,
                    "error": None,
                    "profile": profile,
                }

                if decision["registration_allowed"]:
                    recipe_name = str(decision["recommended_registration_recipe"])
                    tuning_input = RegistrationTuningInput(
                        moving_mri_path=mri_path,
                        moving_mask_path=mask_path,
                        reference_mri_path=reference_mri_path,
                        reference_mask_path=reference_mask_path,
                        atlas_labels_path=reference_labels_path,
                        ground_truth_labels_path=labels_path,
                        parent_mapping_csv_path=mapping_path,
                    )
                    result = RegistrationTuningEngine(
                        results_root=variant_root / "registration",
                    ).run_recipe(
                        tuning_input=tuning_input,
                        recipe=_recipe(recipe_name),
                    )
                    row["registration_status"] = result.status
                    row["error"] = result.error
                    if result.score_summary:
                        for key in (
                            "weighted_mean_region_dice",
                            "mean_region_dice",
                            "foreground_dice",
                            "voxel_accuracy_inside_ground_truth_foreground",
                        ):
                            row[key] = result.score_summary.get(key)
                    if result.transformed_labels_path:
                        _qc_figure(
                            mri_path=mri_path,
                            prediction_path=Path(result.transformed_labels_path),
                            truth_path=labels_path,
                            mapping_path=mapping_path,
                            output_path=variant_root / "registration_qc.png",
                            title=f"{subject_id} | {variant} | {recipe_name}",
                        )
                rows.append(row)

    native_tiers = Counter(
        profile["decision"]["resolution_tier"]
        for profile in native_profiles.values()
    )
    summary = {
        "benchmark": "Ma/NITRC acquisition harmonization pilot",
        "package_root": str(package_root),
        "reference_mri_path": str(reference_mri_path),
        "reference_subject": "Xe2",
        "pair_count": len(pairs),
        "native_profile_tier_counts": dict(native_tiers),
        "selected_held_out_subjects": selected_subjects,
        "variant_spacing_mm": {
            name: list(spacing) if spacing is not None else "native"
            for name, spacing in VARIANT_SPACING_MM.items()
        },
        "rows": rows,
        "limitations": [
            "The lower-resolution inputs are controlled synthetic degradations of real Ma/NITRC scans, not new scanner acquisitions.",
            "Ground-truth atlas foreground is used only as the required whole-brain mask; internal labels are reserved for scoring.",
            "Dice is measured on trusted Ma/NITRC macro-region IDs after derived labels are collapsed to their Ma parents.",
            "The harmonization policy remains provisional until it is validated on independent scanners and naturally anisotropic scans.",
        ],
    }
    (output_root / "benchmark_summary.json").write_text(
        json.dumps(summary, indent=2, default=str),
        encoding="utf-8",
    )
    _write_csv(rows, output_root / "benchmark_summary.csv")
    _score_chart(rows, output_root / "weighted_dice.png")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark acquisition harmonization on Ma/NITRC pairs.")
    parser.add_argument("--package-root", type=Path, default=DEFAULT_PACKAGE_ROOT)
    parser.add_argument("--reference-root", type=Path, default=DEFAULT_REFERENCE_ROOT)
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--subjects", default="ab1,Bj1,Am1")
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument("--render-existing", action="store_true")
    parser.add_argument("--compare-existing-coarse-baseline", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    arguments = parser.parse_args()
    if arguments.threads <= 0:
        raise SystemExit("--threads must be greater than zero")
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(arguments.threads)
    if arguments.render_existing:
        rendered = render_existing_qc(
            output_root=arguments.output_dir.resolve(),
            mapping_path=arguments.mapping.resolve(),
        )
        print(json.dumps({"rendered_qc_figures": rendered, "output_dir": str(arguments.output_dir.resolve())}, indent=2))
        return
    if arguments.compare_existing_coarse_baseline:
        comparison = compare_existing_coarse_baseline(
            output_root=arguments.output_dir.resolve(),
            reference_root=arguments.reference_root.resolve(),
            mapping_path=arguments.mapping.resolve(),
        )
        print(json.dumps(comparison, indent=2))
        return
    subjects = [value.strip() for value in arguments.subjects.split(",") if value.strip()]
    summary = run_benchmark(
        package_root=arguments.package_root.resolve(),
        reference_root=arguments.reference_root.resolve(),
        mapping_path=arguments.mapping.resolve(),
        output_root=arguments.output_dir.resolve(),
        selected_subjects=subjects,
        profile_only=arguments.profile_only,
    )
    compact = {
        "pair_count": summary["pair_count"],
        "native_profile_tier_counts": summary["native_profile_tier_counts"],
        "rows": [
            {
                key: row.get(key)
                for key in (
                    "subject_id",
                    "variant",
                    "resolution_tier",
                    "recommended_recipe",
                    "registration_status",
                    "weighted_mean_region_dice",
                    "foreground_dice",
                    "error",
                )
            }
            for row in summary["rows"]
        ],
        "output_dir": str(arguments.output_dir.resolve()),
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
