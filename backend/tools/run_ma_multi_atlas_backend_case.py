from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import nibabel as nib
import matplotlib.pyplot as plt
import numpy as np


BACKEND_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = BACKEND_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))
if str(BACKEND_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT / "tools"))

from app.api_models import ProcessCaseRequest, RegistrationRequest
from app.config import Settings
from app.engines.database_logging_engine import DatabaseLoggingEngine
from app.engines.nifti_reader_engine import NiftiReaderEngine
from app.services import ApplicationServices


PLANE_SPECS = (
    ("Sagittal", 0),
    ("Coronal", 1),
    ("Axial", 2),
)


def _safe_case_id(value: str) -> str:
    clean = "".join(character if character.isalnum() else "_" for character in value).strip("_")
    return clean or "ma_multi_atlas_case"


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
    nonzero = data[np.isfinite(data) & (data != 0)]
    if nonzero.size == 0:
        return np.zeros(data.shape, dtype=np.float32)

    low, high = np.percentile(nonzero, (1.0, 99.0))
    if not math.isfinite(float(low)) or not math.isfinite(float(high)) or high <= low:
        high = low + 1.0
    return np.clip((data - low) / (high - low), 0.0, 1.0).astype(np.float32)


def _dice(first: np.ndarray, second: np.ndarray) -> float | None:
    first_count = int(np.count_nonzero(first))
    second_count = int(np.count_nonzero(second))
    if first_count + second_count == 0:
        return None
    overlap = int(np.count_nonzero(first & second))
    return float(2.0 * overlap / (first_count + second_count))


def _pearson(first: np.ndarray, second: np.ndarray, mask: np.ndarray | None = None) -> float | None:
    if mask is not None:
        first = first[mask]
        second = second[mask]
    else:
        first = first.ravel()
        second = second.ravel()

    if first.size < 2 or second.size < 2:
        return None
    if float(np.std(first)) == 0.0 or float(np.std(second)) == 0.0:
        return None

    return float(np.corrcoef(first.astype(np.float64), second.astype(np.float64))[0, 1])


def _gradient_magnitude(data: np.ndarray) -> np.ndarray:
    gradients = np.gradient(data.astype(np.float32))
    magnitude = np.zeros(data.shape, dtype=np.float32)
    for gradient in gradients:
        magnitude += np.square(gradient.astype(np.float32))
    return np.sqrt(magnitude)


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


def _load_float_with_spacing(path: Path) -> tuple[np.ndarray, tuple[float, float, float]]:
    image = nib.load(str(path), mmap=True)
    data = np.nan_to_num(np.asanyarray(image.dataobj), nan=0.0, posinf=0.0, neginf=0.0)
    while data.ndim > 3:
        data = data[..., 0]
    return data.astype(np.float32), tuple(float(value) for value in image.header.get_zooms()[:3])


def _render_single_qc(*, mri_path: Path, labels_path: Path, output_path: Path) -> None:
    anatomy, spacing = _load_float_with_spacing(mri_path)
    anatomy = _normalize(anatomy)
    labels = _load_labels(labels_path)
    if anatomy.shape != labels.shape:
        raise ValueError(f"MRI and labels must share shape: MRI={anatomy.shape}, labels={labels.shape}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    mask = labels > 0
    for axis_object, (plane, axis_index) in zip(axes, PLANE_SPECS):
        index = _slice_index(mask, axis_index)
        anatomy_slice = _plane_slice(anatomy, axis_index, index)
        label_slice = _plane_slice(labels, axis_index, index)
        anatomy_slice, label_slice = _crop_pair(anatomy_slice, label_slice)
        col_spacing, row_spacing = _plane_spacing(spacing, axis_index)
        extent = [
            0.0,
            anatomy_slice.shape[1] * col_spacing,
            0.0,
            anatomy_slice.shape[0] * row_spacing,
        ]

        axis_object.imshow(anatomy_slice, cmap="gray", origin="lower", interpolation="bicubic", extent=extent)
        axis_object.imshow(
            np.ma.masked_where(label_slice == 0, label_slice),
            cmap="turbo",
            alpha=0.26,
            origin="lower",
            interpolation="nearest",
            extent=extent,
        )
        boundaries = _label_boundaries(label_slice)
        boundary_overlay = np.zeros((*boundaries.shape, 4), dtype=np.float32)
        boundary_overlay[..., :3] = 1.0
        boundary_overlay[..., 3] = boundaries.astype(np.float32) * 0.5
        axis_object.imshow(boundary_overlay, origin="lower", interpolation="nearest", extent=extent)
        axis_object.set_title(f"{plane}: Ma/NITRC STAPLE")
        axis_object.set_aspect("equal")
        axis_object.set_xticks([])
        axis_object.set_yticks([])

    figure.suptitle("Ma/NITRC 11-atlas STAPLE registration QC", fontsize=15)
    figure.savefig(output_path, dpi=300)
    plt.close(figure)


def _quality_metrics(*, mri_path: Path, labels_path: Path, brain_mask_path: Path | None) -> dict[str, Any]:
    mri = _normalize(_load_float(mri_path))
    labels = _load_labels(labels_path)
    label_mask = labels > 0
    brain_mask = _load_labels(brain_mask_path) > 0 if brain_mask_path is not None and brain_mask_path.exists() else None
    shared_mask = label_mask if brain_mask is None else (label_mask | brain_mask)

    edge_mask = np.zeros(labels.shape, dtype=bool)
    for axis in range(labels.ndim):
        edge_mask |= np.concatenate(
            [
                np.diff(labels, axis=axis) != 0,
                np.take(np.zeros_like(labels, dtype=bool), [0], axis=axis),
            ],
            axis=axis,
        )
    mri_edges = _gradient_magnitude(mri)

    return {
        "label_foreground_fraction": float(np.count_nonzero(label_mask) / label_mask.size),
        "brain_mask_foreground_fraction": (
            float(np.count_nonzero(brain_mask) / brain_mask.size) if brain_mask is not None else None
        ),
        "label_vs_brain_mask_dice": _dice(label_mask, brain_mask) if brain_mask is not None else None,
        "mean_intensity_inside_labels": float(np.mean(mri[label_mask])) if np.any(label_mask) else None,
        "mean_intensity_outside_labels": float(np.mean(mri[~label_mask])) if np.any(~label_mask) else None,
        "mri_edge_vs_label_boundary_correlation": _pearson(
            mri_edges,
            edge_mask.astype(np.float32),
            shared_mask,
        ),
        "unique_labels": [int(value) for value in np.unique(labels).tolist()],
    }


def _agreement_metrics(*, results_root: Path, case_id: str, fused_labels_path: Path, brain_mask_path: Path | None) -> dict[str, Any]:
    label_paths = sorted(results_root.glob(f"case_{case_id}_atlas_*/transformed_labels.nii.gz"))
    if not label_paths:
        return {"atlas_label_maps": 0}

    fused = _load_labels(fused_labels_path)
    brain_mask = _load_labels(brain_mask_path) > 0 if brain_mask_path is not None and brain_mask_path.exists() else None
    stack = np.stack([_load_labels(path) for path in label_paths], axis=0)
    agreement = (stack == fused).mean(axis=0)
    fused_foreground = fused > 0
    fused_inside_brain = fused_foreground if brain_mask is None else (fused_foreground & brain_mask)

    return {
        "atlas_label_maps": len(label_paths),
        "mean_agreement_all_fused_foreground": (
            float(np.mean(agreement[fused_foreground])) if np.any(fused_foreground) else None
        ),
        "median_agreement_all_fused_foreground": (
            float(np.median(agreement[fused_foreground])) if np.any(fused_foreground) else None
        ),
        "mean_agreement_inside_brain_mask_and_fused": (
            float(np.mean(agreement[fused_inside_brain])) if np.any(fused_inside_brain) else None
        ),
        "fraction_fused_foreground_with_at_least_6_of_11": (
            float(np.mean(agreement[fused_foreground] >= 6 / 11)) if np.any(fused_foreground) else None
        ),
        "fraction_fused_foreground_with_at_least_8_of_11": (
            float(np.mean(agreement[fused_foreground] >= 8 / 11)) if np.any(fused_foreground) else None
        ),
        "fraction_fused_foreground_with_at_least_10_of_11": (
            float(np.mean(agreement[fused_foreground] >= 10 / 11)) if np.any(fused_foreground) else None
        ),
        "fused_foreground_voxels": int(np.count_nonzero(fused_foreground)),
        "brain_mask_voxels": int(np.count_nonzero(brain_mask)) if brain_mask is not None else None,
    }


def _copy_input_to_case_upload(input_path: Path, uploads_root: Path, case_id: str) -> Path:
    suffix = ".nii.gz" if input_path.name.lower().endswith(".nii.gz") else input_path.suffix
    destination = uploads_root / f"case_{case_id}" / f"original{suffix}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if input_path.resolve() != destination.resolve():
        shutil.copy2(input_path, destination)
    return destination


def run_case(
    *,
    input_path: Path,
    output_root: Path,
    case_id: str,
    include_deformable: bool,
) -> dict[str, Any]:
    database_path = output_root / "brain_atlas.sqlite3"
    can_reuse_existing = database_path.exists()
    if output_root.exists() and not can_reuse_existing:
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    settings = Settings(
        database_path=database_path,
        uploads_root=output_root / "uploads",
        results_root=output_root / "results",
        max_upload_bytes=2 * 1024 * 1024 * 1024,
        cors_origins=(),
        multi_atlas_root=WORKSPACE_ROOT / "references" / "ma-in-vivo" / "package" / "BNL_NHMFL_In-vivo",
        ma_nitrc_regions_csv_path=BACKEND_ROOT / "data" / "atlas" / "ma_nitrc_regions.csv",
    )
    services = ApplicationServices(settings)
    services.initialize()
    if services.multi_atlas is None:
        raise RuntimeError(f"Ma/NITRC multi-atlas did not initialize: {services.atlas_state.error}")

    repository = DatabaseLoggingEngine(database_path=settings.database_path)
    try:
        try:
            case = repository.get_case_results(case_id=case_id)
        except Exception:
            case = None
    finally:
        repository.close()

    if not case or not case.get("transformed_labels_path") or not Path(case["transformed_labels_path"]).exists():
        stored_path = _copy_input_to_case_upload(input_path, settings.uploads_root, case_id)
        metadata = NiftiReaderEngine().read_metadata(stored_path)

        repository = DatabaseLoggingEngine(database_path=settings.database_path)
        try:
            repository.create_uploaded_case(
                case_id=case_id,
                original_filename=input_path.name,
                stored_file_path=str(stored_path),
                uploaded_at_utc=datetime.now(UTC),
                status="Uploaded",
            )
            repository.save_validation_report(
                case_id=case_id,
                status="Validated",
                validation_report={"valid": True, "warnings": [], "errors": []},
                metadata_summary=metadata.metadata,
            )
        finally:
            repository.close()

        services.process_case(
            case_id,
            ProcessCaseRequest(
                atlas_mode="multi",
                registration=RegistrationRequest(
                    include_deformable=include_deformable,
                    deformable_transform="SyN",
                    use_masks=True,
                    mask_all_stages=True,
                )
            ),
        )
    else:
        uploaded_path = Path(case["uploaded_file_path"])
        metadata = NiftiReaderEngine().read_metadata(uploaded_path)

    repository = DatabaseLoggingEngine(database_path=settings.database_path)
    try:
        case = repository.get_case_results(case_id=case_id)
        jobs = repository.list_processing_jobs(case_id=case_id)
    finally:
        repository.close()

    if case["status"].endswith("Failed"):
        raise RuntimeError(f"Backend processing failed: {case['status']}")

    preprocessed_path = Path(case["preprocessed_mri_path"])
    labels_path = Path(case["transformed_labels_path"])
    brain_mask_path = preprocessed_path.parent / "brain_mask.nii.gz"
    qc_path = output_root / "ma_multi_atlas_qc.png"
    _render_single_qc(
        mri_path=preprocessed_path,
        labels_path=labels_path,
        output_path=qc_path,
    )

    metrics = _quality_metrics(
        mri_path=preprocessed_path,
        labels_path=labels_path,
        brain_mask_path=brain_mask_path,
    )
    agreement_metrics = _agreement_metrics(
        results_root=settings.results_root,
        case_id=case_id,
        fused_labels_path=labels_path,
        brain_mask_path=brain_mask_path,
    )
    summary = {
        "case_id": case_id,
        "input_path": str(input_path),
        "output_root": str(output_root),
        "include_deformable": include_deformable,
        "atlas": services.atlas_state.__dict__,
        "metadata": metadata.metadata,
        "case_status": case["status"],
        "preprocessing_summary": case["preprocessing_summary"],
        "registration_summary": case["registration_summary"],
        "label_transformation_summary": case["label_transformation_summary"],
        "metrics": metrics,
        "multi_atlas_agreement": agreement_metrics,
        "artifacts": {
            "preprocessed_mri_path": case["preprocessed_mri_path"],
            "brain_mask_path": str(brain_mask_path) if brain_mask_path.exists() else None,
            "registered_mri_path": case["registered_mri_path"],
            "transformed_labels_path": case["transformed_labels_path"],
            "qc_png": str(qc_path),
        },
        "jobs": jobs,
        "accuracy_note": (
            "These are automatic QC metrics, not true anatomical accuracy. True accuracy requires "
            "manual labels or landmarks for this mouse."
        ),
    }
    summary_path = output_root / "ma_multi_atlas_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one NIfTI through the Ma/NITRC multi-atlas backend pipeline.")
    parser.add_argument("input_path", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--case-id", type=str)
    parser.add_argument("--quick-affine-only", action="store_true")
    arguments = parser.parse_args()

    case_id = _safe_case_id(arguments.case_id or arguments.input_path.stem)
    summary = run_case(
        input_path=arguments.input_path,
        output_root=arguments.output_root,
        case_id=case_id,
        include_deformable=not arguments.quick_affine_only,
    )
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
