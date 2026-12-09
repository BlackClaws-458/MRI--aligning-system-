from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


PLANES = (
    ("Coronal", 1, ("L", "R", "S", "I")),
    ("Axial", 2, ("L", "R", "A", "P")),
    ("Sagittal", 0, ("P", "A", "S", "I")),
)

_ORIENTATION_AXIS_FAMILY = {
    "l": "left_right",
    "r": "left_right",
    "a": "anterior_posterior",
    "p": "anterior_posterior",
    "s": "superior_inferior",
    "i": "superior_inferior",
}
DISPLAY_ORIENTATION = "lpi"


@dataclass(frozen=True)
class CaseArtifacts:
    case_id: str
    subject_id: str
    status: str
    approved_affine_candidate: str
    selected_deformable_candidate: str
    subject_mri_path: Path
    subject_mask_path: Path
    registered_reference_path: Path
    transformed_labels_path: Path
    registered_atlas_mask_path: Path
    internal_orientation: str
    result: dict[str, Any]


@dataclass(frozen=True)
class LoadedCase:
    source: np.ndarray
    subject_mask: np.ndarray
    registered_reference: np.ndarray
    labels: np.ndarray
    atlas_mask: np.ndarray
    spacing_mm: tuple[float, float, float]


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_native(path: Path) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    image = nib.load(str(path), mmap=True)
    data = np.nan_to_num(
        np.asanyarray(image.dataobj),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    while data.ndim > 3:
        data = data[..., 0]
    return (
        data,
        np.asarray(image.affine),
        tuple(float(value) for value in image.header.get_zooms()[:3]),
    )


def _map_orientation(
    values: np.ndarray,
    *,
    source_orientation: str,
    target_orientation: str = DISPLAY_ORIENTATION,
) -> np.ndarray:
    source = tuple(source_orientation.casefold())
    target = tuple(target_orientation.casefold())
    if len(source) != 3 or len(target) != 3:
        raise ValueError("BrainGlobe orientations must contain exactly three axes")
    try:
        source_families = tuple(_ORIENTATION_AXIS_FAMILY[value] for value in source)
        target_families = tuple(_ORIENTATION_AXIS_FAMILY[value] for value in target)
    except KeyError as exc:
        raise ValueError(f"Unsupported BrainGlobe orientation code: {exc.args[0]}") from exc
    if len(set(source_families)) != 3 or len(set(target_families)) != 3:
        raise ValueError("BrainGlobe orientation repeats an anatomical axis")

    order = tuple(source_families.index(family) for family in target_families)
    mapped = np.transpose(values, order)
    flip_axes = tuple(
        target_axis
        for target_axis, source_axis in enumerate(order)
        if source[source_axis] != target[target_axis]
    )
    return np.flip(mapped, axis=flip_axes) if flip_axes else mapped


def _map_spacing(
    spacing: tuple[float, float, float],
    *,
    source_orientation: str,
    target_orientation: str = DISPLAY_ORIENTATION,
) -> tuple[float, float, float]:
    source_families = tuple(
        _ORIENTATION_AXIS_FAMILY[value] for value in source_orientation.casefold()
    )
    target_families = tuple(
        _ORIENTATION_AXIS_FAMILY[value] for value in target_orientation.casefold()
    )
    order = tuple(source_families.index(family) for family in target_families)
    return tuple(float(spacing[index]) for index in order)


def _load_case(artifacts: CaseArtifacts) -> LoadedCase:
    source, source_affine, spacing = _load_native(artifacts.subject_mri_path)
    mask_values, mask_affine, mask_spacing = _load_native(artifacts.subject_mask_path)
    reference, reference_affine, reference_spacing = _load_native(
        artifacts.registered_reference_path
    )
    label_values, label_affine, label_spacing = _load_native(
        artifacts.transformed_labels_path
    )
    atlas_mask_values, atlas_mask_affine, atlas_mask_spacing = _load_native(
        artifacts.registered_atlas_mask_path
    )

    shapes = {
        source.shape,
        mask_values.shape,
        reference.shape,
        label_values.shape,
        atlas_mask_values.shape,
    }
    if len(shapes) != 1:
        raise ValueError(
            f"{artifacts.case_id}: selected-candidate outputs do not share one grid: "
            f"{sorted(shapes)}"
        )
    for affine in (mask_affine, reference_affine, label_affine, atlas_mask_affine):
        if not np.allclose(source_affine, affine, rtol=0.0, atol=1e-4):
            raise ValueError(
                f"{artifacts.case_id}: selected-candidate outputs do not share one affine"
            )
    for other_spacing in (
        mask_spacing,
        reference_spacing,
        label_spacing,
        atlas_mask_spacing,
    ):
        if not np.allclose(spacing, other_spacing, rtol=0.0, atol=1e-5):
            raise ValueError(
                f"{artifacts.case_id}: selected-candidate outputs do not share one spacing"
            )

    orientation = artifacts.internal_orientation
    return LoadedCase(
        source=_map_orientation(source, source_orientation=orientation),
        subject_mask=_map_orientation(mask_values, source_orientation=orientation) > 0,
        registered_reference=_map_orientation(reference, source_orientation=orientation),
        labels=np.rint(
            _map_orientation(label_values, source_orientation=orientation)
        ).astype(np.int32),
        atlas_mask=(
            _map_orientation(atlas_mask_values, source_orientation=orientation) > 0
        ),
        spacing_mm=_map_spacing(spacing, source_orientation=orientation),
    )


def _normalize(data: np.ndarray, mask: np.ndarray) -> np.ndarray:
    values = data[mask & np.isfinite(data)]
    if values.size == 0:
        return np.zeros(data.shape, dtype=np.float32)
    low, high = np.percentile(values, (1.0, 99.0))
    if high <= low:
        high = low + 1.0
    return np.clip((data.astype(np.float32) - low) / (high - low), 0.0, 1.0)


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
        hue = (int(value) * 0.618033988749895 + 0.07) % 1.0
        red, green, blue = mcolors.hsv_to_rgb((hue, 0.62, 1.0))
        colors.append((float(red), float(green), float(blue), 1.0))
    return indexed, mcolors.ListedColormap(colors)


def _draw_orientation_letters(
    axis: Any,
    letters: tuple[str, str, str, str],
) -> None:
    left, right, top, bottom = letters
    style = {
        "color": "#dce8f1",
        "fontsize": 8,
        "fontweight": "bold",
        "transform": axis.transAxes,
    }
    axis.text(0.015, 0.5, left, ha="left", va="center", **style)
    axis.text(0.985, 0.5, right, ha="right", va="center", **style)
    axis.text(0.5, 0.985, top, ha="center", va="top", **style)
    axis.text(0.5, 0.015, bottom, ha="center", va="bottom", **style)


def _draw_overlay(
    axis: Any,
    image: np.ndarray,
    labels: np.ndarray,
    subject_mask: np.ndarray,
    atlas_mask: np.ndarray,
    spacing: tuple[float, float],
    title: str,
    letters: tuple[str, str, str, str],
) -> None:
    crop = _crop_bounds(subject_mask | atlas_mask)
    image = image[crop]
    labels = labels[crop]
    subject_mask = subject_mask[crop]
    atlas_mask = atlas_mask[crop]
    column_spacing, row_spacing = spacing
    extent = [0.0, image.shape[1] * column_spacing, 0.0, image.shape[0] * row_spacing]

    axis.set_facecolor("#020609")
    axis.imshow(
        image,
        cmap="gray",
        origin="lower",
        interpolation="bicubic",
        extent=extent,
        vmin=0.0,
        vmax=1.0,
    )
    indexed, color_map = _label_colors(labels)
    if np.any(indexed):
        axis.imshow(
            np.ma.masked_where(indexed == 0, indexed),
            cmap=color_map,
            alpha=0.43,
            origin="lower",
            interpolation="nearest",
            extent=extent,
            vmin=0,
            vmax=max(1, int(indexed.max())),
        )
        axis.contour(
            _boundaries(labels).astype(np.uint8),
            levels=[0.5],
            colors=["#f5f8fa"],
            linewidths=0.28,
            alpha=0.62,
            origin="lower",
            extent=extent,
        )
    axis.contour(
        subject_mask.astype(np.uint8),
        levels=[0.5],
        colors=["#26d7ff"],
        linewidths=1.05,
        origin="lower",
        extent=extent,
    )
    axis.contour(
        atlas_mask.astype(np.uint8),
        levels=[0.5],
        colors=["#ffb547"],
        linewidths=0.9,
        origin="lower",
        extent=extent,
    )
    axis.set_title(title, color="#f5f8fa", fontsize=10, pad=7)
    axis.set_aspect("equal")
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_color("#263847")
        spine.set_linewidth(0.8)
    _draw_orientation_letters(axis, letters)


def _metric(case: CaseArtifacts, *keys: str) -> Any:
    value: Any = case.result["harmonization_qc"]
    for key in keys:
        value = value[key]
    return value


def _format_metric(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def _render_case(case: CaseArtifacts, loaded: LoadedCase, output_path: Path) -> None:
    normalized_source = _normalize(loaded.source, loaded.subject_mask)
    decision = "RELEASED" if case.status == "completed" else "WITHHELD"
    decision_color = "#5ee58c" if case.status == "completed" else "#ff6b6b"
    dice = _metric(case, "final_registration", "overlap", "dice")
    gradient = _metric(case, "final_registration", "gradient_magnitude_correlation")
    inverse_p95 = _metric(
        case,
        "final_registration",
        "inverse_consistency",
        "percentile_95_error_mm",
    )

    figure, axes = plt.subplots(1, 3, figsize=(15.6, 5.45), facecolor="#071017")
    figure.subplots_adjust(left=0.025, right=0.985, top=0.79, bottom=0.13, wspace=0.055)
    for axis, (plane_name, axis_index, letters) in zip(axes, PLANES, strict=True):
        index = _slice_index(loaded.subject_mask, axis_index)
        _draw_overlay(
            axis,
            _plane_slice(normalized_source, axis_index, index),
            _plane_slice(loaded.labels, axis_index, index),
            _plane_slice(loaded.subject_mask, axis_index, index),
            _plane_slice(loaded.atlas_mask, axis_index, index),
            _plane_spacing(loaded.spacing_mm, axis_index),
            f"{plane_name} | slice {index}",
            letters,
        )

    figure.text(
        0.025,
        0.945,
        f"{case.subject_id} | Gubra selected-candidate alignment",
        color="#f5f8fa",
        fontsize=16,
        fontweight="bold",
        ha="left",
        va="top",
    )
    figure.text(
        0.975,
        0.945,
        decision,
        color=decision_color,
        fontsize=12,
        fontweight="bold",
        ha="right",
        va="top",
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "#111d26",
            "edgecolor": decision_color,
            "linewidth": 1.0,
        },
    )
    figure.text(
        0.025,
        0.875,
        (
            f"Affine: {case.approved_affine_candidate}  |  "
            f"Deformable: {case.selected_deformable_candidate}  |  "
            f"Whole-brain Dice {_format_metric(dice)}  |  "
            f"Edge correlation {_format_metric(gradient)}  |  "
            f"Round-trip p95 {_format_metric(inverse_p95)} mm"
        ),
        color="#aebdca",
        fontsize=9,
        ha="left",
        va="top",
    )
    figure.text(
        0.5,
        0.045,
        "Cyan: supplied subject brain mask  |  Amber: registered Gubra brain footprint  |  Color: Gubra labels",
        color="#9eb0be",
        fontsize=8.5,
        ha="center",
        va="center",
    )
    if case.status != "completed":
        figure.text(
            0.5,
            0.505,
            "WITHHELD - DIAGNOSTIC ONLY",
            color="#ff6b6b",
            fontsize=19,
            fontweight="bold",
            alpha=0.74,
            ha="center",
            va="center",
            rotation=12,
            bbox={
                "boxstyle": "round,pad=0.4",
                "facecolor": "#071017",
                "edgecolor": "#ff6b6b",
                "alpha": 0.74,
            },
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=190, facecolor=figure.get_facecolor())
    plt.close(figure)


def _render_contact_sheet(
    cases: list[CaseArtifacts],
    loaded_cases: list[LoadedCase],
    output_path: Path,
) -> None:
    figure, axes = plt.subplots(3, 4, figsize=(16, 11.6), facecolor="#071017")
    figure.subplots_adjust(left=0.025, right=0.985, top=0.89, bottom=0.095, wspace=0.055, hspace=0.2)
    for axis, case, loaded in zip(axes.flat, cases, loaded_cases, strict=False):
        normalized_source = _normalize(loaded.source, loaded.subject_mask)
        plane_name, axis_index, letters = PLANES[0]
        index = _slice_index(loaded.subject_mask, axis_index)
        dice = _metric(case, "final_registration", "overlap", "dice")
        decision = "RELEASED" if case.status == "completed" else "WITHHELD"
        _draw_overlay(
            axis,
            _plane_slice(normalized_source, axis_index, index),
            _plane_slice(loaded.labels, axis_index, index),
            _plane_slice(loaded.subject_mask, axis_index, index),
            _plane_slice(loaded.atlas_mask, axis_index, index),
            _plane_spacing(loaded.spacing_mm, axis_index),
            f"{case.subject_id} | Dice {_format_metric(dice)} | {decision}",
            letters,
        )
        if case.status != "completed":
            axis.text(
                0.5,
                0.5,
                "WITHHELD",
                transform=axis.transAxes,
                color="#ff6b6b",
                fontsize=12,
                fontweight="bold",
                ha="center",
                va="center",
                rotation=12,
                bbox={
                    "boxstyle": "round,pad=0.3",
                    "facecolor": "#071017",
                    "edgecolor": "#ff6b6b",
                    "alpha": 0.78,
                },
            )
    for axis in axes.flat[len(cases) :]:
        axis.set_visible(False)

    figure.text(
        0.025,
        0.96,
        "BNL/NHMFL cohort registered to the Perens/Gubra MRI atlas",
        color="#f5f8fa",
        fontsize=17,
        fontweight="bold",
        ha="left",
        va="top",
    )
    figure.text(
        0.025,
        0.918,
        "Representative coronal slices from each selected candidate; withheld outputs are shown only for failure analysis.",
        color="#aebdca",
        fontsize=9.5,
        ha="left",
        va="top",
    )
    figure.text(
        0.5,
        0.045,
        "Cyan: supplied subject mask  |  Amber: registered Gubra footprint  |  Dice: whole-brain overlap, not regional anatomical accuracy",
        color="#9eb0be",
        fontsize=9,
        ha="center",
        va="center",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=190, facecolor=figure.get_facecolor())
    plt.close(figure)


def _registration_report_path(batch_directory: Path, preparation: dict[str, Any]) -> Path:
    signature = str(preparation["preparation"]["run_signature"])
    case_id = str(preparation["case"]["case_id"])
    report_path = (
        batch_directory
        / f"case_{case_id}"
        / "registration"
        / signature[:16]
        / "brainreg"
        / "registration_harmonization.json"
    )
    if not report_path.exists():
        matches = sorted(
            (batch_directory / f"case_{case_id}" / "registration").glob(
                "*/brainreg/registration_harmonization.json"
            )
        )
        if len(matches) != 1:
            raise FileNotFoundError(
                f"{case_id}: expected one registration report, found {len(matches)}"
            )
        return matches[0]
    return report_path


def _case_artifacts(
    batch_directory: Path,
    result: dict[str, Any],
    preparation: dict[str, Any],
) -> CaseArtifacts:
    case_id = str(result["case_id"])
    approved_affine = str(result["approved_affine_candidate"])
    candidates = preparation["preparation"]["candidates"]
    affine_candidate = next(
        (candidate for candidate in candidates if candidate["name"] == approved_affine),
        None,
    )
    if affine_candidate is None:
        raise ValueError(f"{case_id}: approved affine candidate {approved_affine!r} is missing")

    report = _read_json(_registration_report_path(batch_directory, preparation))
    selected_name = str(report["registration_uncertainty"]["selected_candidate_name"])
    selected_attempt = next(
        (
            attempt
            for attempt in report["deformable_attempts"]
            if attempt["attempt_name"] == selected_name
        ),
        None,
    )
    if selected_attempt is None:
        raise ValueError(f"{case_id}: selected deformable candidate {selected_name!r} is missing")
    artifact_directory = Path(selected_attempt["artifact_directory"])

    paths = {
        "subject MRI": Path(affine_candidate["subject_mri_path"]),
        "subject mask": Path(affine_candidate["subject_mask_path"]),
        "registered reference": artifact_directory / "registered_reference.nii",
        "transformed labels": artifact_directory / "labels.nii",
        "registered atlas mask": artifact_directory / "registered_atlas_mask.nii",
    }
    missing = [f"{name}: {path}" for name, path in paths.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"{case_id}: missing report artifacts: {'; '.join(missing)}")

    return CaseArtifacts(
        case_id=case_id,
        subject_id=str(result["subject_id"]),
        status=str(result["status"]),
        approved_affine_candidate=approved_affine,
        selected_deformable_candidate=selected_name,
        subject_mri_path=paths["subject MRI"],
        subject_mask_path=paths["subject mask"],
        registered_reference_path=paths["registered reference"],
        transformed_labels_path=paths["transformed labels"],
        registered_atlas_mask_path=paths["registered atlas mask"],
        internal_orientation=str(
            preparation["preparation"]["plan"]["atlas_orientation"]
        ),
        result=result,
    )


def _row(case: CaseArtifacts, image_path: Path) -> dict[str, Any]:
    overlap = _metric(case, "final_registration", "overlap")
    uncertainty = case.result["harmonization_qc"]["registration_uncertainty"]
    inverse = _metric(case, "final_registration", "inverse_consistency")
    deformation = _metric(case, "final_registration", "deformation_plausibility")
    reasons = uncertainty.get("reasons") or []
    return {
        "case_id": case.case_id,
        "subject_id": case.subject_id,
        "decision": "released" if case.status == "completed" else "withheld",
        "affine_candidate": case.approved_affine_candidate,
        "deformable_candidate": case.selected_deformable_candidate,
        "whole_brain_dice": overlap.get("dice"),
        "whole_brain_jaccard": overlap.get("jaccard"),
        "foreground_precision": overlap.get("precision"),
        "foreground_recall": overlap.get("recall"),
        "gradient_magnitude_correlation": _metric(
            case,
            "final_registration",
            "gradient_magnitude_correlation",
        ),
        "inverse_consistency_p95_mm": inverse.get("percentile_95_error_mm"),
        "sd_log_jacobian": deformation.get("sd_log_jacobian"),
        "ensemble_size": uncertainty.get("ensemble_size"),
        "strict_majority_voxel_fraction": uncertainty.get(
            "strict_majority_voxel_fraction"
        ),
        "released_foreground_fraction": uncertainty.get(
            "released_foreground_fraction"
        ),
        "regional_dice": "not_available_no_independent_gubra_labels",
        "decision_reasons": " | ".join(str(reason) for reason in reasons),
        "alignment_image": str(image_path),
    }


def _write_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _short_candidate(name: str) -> str:
    return name.replace("masked_", "").replace("__", " + ").replace("_", " ")


def _write_markdown(
    rows: list[dict[str, Any]],
    contact_sheet_path: Path,
    output_path: Path,
) -> None:
    released = sum(row["decision"] == "released" for row in rows)
    withheld = len(rows) - released
    lines = [
        "# Gubra batch registration QC",
        "",
        f"- Cases: **{len(rows)}**",
        f"- Released by the scientific gate: **{released}**",
        f"- Withheld by the scientific gate: **{withheld}**",
        f"- Alignment contact sheet: `{contact_sheet_path}`",
        "",
        "> These are registration-QC measurements. Whole-brain Dice measures the overlap of the registered Gubra brain footprint with the supplied subject brain mask. It is not an independent region-wise anatomical accuracy score. The BNL/NHMFL companion annotation IDs were not used as Gubra ground truth.",
        "",
        "| Subject | Decision | Affine + deformable strategy | Dice | Jaccard | Precision | Recall | Edge corr. | Inv. p95 mm | Ensemble | Released fg. | Reason |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        strategy = (
            f"{_short_candidate(str(row['affine_candidate']))}; "
            f"{_short_candidate(str(row['deformable_candidate']).split('__')[-1])}"
        )
        reason = str(row["decision_reasons"] or "Passed all release gates").replace("|", "/")
        lines.append(
            "| "
            + " | ".join(
                (
                    str(row["subject_id"]),
                    str(row["decision"]).upper(),
                    strategy,
                    _format_metric(row["whole_brain_dice"]),
                    _format_metric(row["whole_brain_jaccard"]),
                    _format_metric(row["foreground_precision"]),
                    _format_metric(row["foreground_recall"]),
                    _format_metric(row["gradient_magnitude_correlation"]),
                    _format_metric(row["inverse_consistency_p95_mm"]),
                    str(row["ensemble_size"]),
                    _format_metric(row["released_foreground_fraction"]),
                    reason,
                )
            )
            + " |"
        )
    lines.extend(
        (
            "",
            "## Interpretation",
            "",
            "- `RELEASED` means the selected registration and the candidate-agreement checks passed the current scientific gate.",
            "- `WITHHELD` means the registration completed, but the labels are not released to a user because the candidate ensemble was insufficient or unstable.",
            "- Regional Dice is deliberately reported as unavailable because this cohort has no independent expert labels in the Perens/Gubra ontology.",
            "",
        )
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _finite_mean(values: list[Any]) -> float | None:
    selected = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(np.mean(selected)) if selected else None


def build_report(batch_directory: Path, output_directory: Path) -> dict[str, Any]:
    case_results = _read_json(batch_directory / "case_results.json")["records"]
    preparation_records = _read_json(batch_directory / "preparations.json")["records"]
    preparations = {
        str(record["case"]["case_id"]): record
        for record in preparation_records
        if record.get("status") == "ready"
    }
    cases = [
        _case_artifacts(batch_directory, result, preparations[str(result["case_id"])])
        for result in case_results
    ]

    image_directory = output_directory / "alignment_images"
    rows: list[dict[str, Any]] = []
    loaded_cases: list[LoadedCase] = []
    for case in cases:
        loaded = _load_case(case)
        image_path = image_directory / f"{case.case_id}_gubra_alignment.png"
        _render_case(case, loaded, image_path)
        rows.append(_row(case, image_path))
        loaded_cases.append(loaded)

    contact_sheet_path = output_directory / "gubra_alignment_contact_sheet.png"
    _render_contact_sheet(cases, loaded_cases, contact_sheet_path)
    csv_path = output_directory / "gubra_registration_qc.csv"
    markdown_path = output_directory / "gubra_registration_qc.md"
    _write_csv(rows, csv_path)
    _write_markdown(rows, contact_sheet_path, markdown_path)

    released_rows = [row for row in rows if row["decision"] == "released"]
    summary = {
        "scientific_status": "exploratory_registration_qc_not_regional_ground_truth_accuracy",
        "atlas": "perens_stereotaxic_mri_mouse_25um (Gubra), 100 um working grid",
        "case_count": len(rows),
        "released_case_count": len(released_rows),
        "withheld_case_count": len(rows) - len(released_rows),
        "failed_case_count": 0,
        "mean_whole_brain_dice_all_cases": _finite_mean(
            [row["whole_brain_dice"] for row in rows]
        ),
        "mean_whole_brain_dice_released_cases": _finite_mean(
            [row["whole_brain_dice"] for row in released_rows]
        ),
        "mean_gradient_correlation_all_cases": _finite_mean(
            [row["gradient_magnitude_correlation"] for row in rows]
        ),
        "regional_dice": None,
        "regional_dice_reason": (
            "No independent expert segmentation in the Perens/Gubra ontology is available "
            "for this cohort. BNL/NHMFL annotation IDs are used only to derive binary masks."
        ),
        "outputs": {
            "contact_sheet": str(contact_sheet_path),
            "csv": str(csv_path),
            "markdown": str(markdown_path),
            "alignment_image_directory": str(image_directory),
        },
        "cases": rows,
    }
    summary_path = output_directory / "gubra_registration_qc.json"
    summary["outputs"]["json"] = str(summary_path)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build an alignment gallery and QC table for a completed Gubra batch"
    )
    parser.add_argument("--batch-directory", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    batch_directory = args.batch_directory.resolve()
    output_directory = (
        args.output_directory.resolve()
        if args.output_directory is not None
        else batch_directory / "report"
    )
    result = build_report(batch_directory, output_directory)
    print(json.dumps(result["outputs"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
