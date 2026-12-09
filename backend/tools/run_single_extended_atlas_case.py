from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to


BACKEND_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = BACKEND_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.api_models import ProcessCaseRequest, RegistrationRequest  # noqa: E402
from app.config import Settings  # noqa: E402
from app.engines.database_logging_engine import DatabaseLoggingEngine  # noqa: E402
from app.engines.label_transformation_engine import AtlasLabelTransformationEngine  # noqa: E402
from app.engines.metadata_validation_engine import MetadataValidationEngine  # noqa: E402
from app.engines.nifti_content_validation_engine import NiftiContentValidationEngine  # noqa: E402
from app.engines.nifti_reader_engine import NiftiReaderEngine  # noqa: E402
from app.engines.preprocessing_engine import PreprocessingEngine, PreprocessingOptions  # noqa: E402
from app.engines.registration_engine import RegistrationEngine, RegistrationOptions  # noqa: E402
from app.services import ApplicationServices  # noqa: E402


PLANE_SPECS = (
    ("Sagittal", 0),
    ("Coronal", 1),
    ("Axial", 2),
)


def _safe_case_id(value: str) -> str:
    clean = "".join(character if character.isalnum() else "_" for character in value).strip("_")
    return clean or "single_extended_atlas_case"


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


def _load_float_with_spacing(path: Path) -> tuple[np.ndarray, tuple[float, float, float]]:
    image = nib.load(str(path), mmap=True)
    data = np.nan_to_num(np.asanyarray(image.dataobj), nan=0.0, posinf=0.0, neginf=0.0)
    while data.ndim > 3:
        data = data[..., 0]
    return data.astype(np.float32), tuple(float(value) for value in image.header.get_zooms()[:3])


def _normalize(data: np.ndarray) -> np.ndarray:
    finite_nonzero = data[np.isfinite(data) & (data != 0)]
    if finite_nonzero.size == 0:
        return np.zeros(data.shape, dtype=np.float32)
    low, high = np.percentile(finite_nonzero, (1.0, 99.0))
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


def _gradient_magnitude(data: np.ndarray) -> np.ndarray:
    gradients = np.gradient(data.astype(np.float32))
    magnitude = np.zeros(data.shape, dtype=np.float32)
    for gradient in gradients:
        magnitude += np.square(gradient.astype(np.float32))
    return np.sqrt(magnitude)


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


def _crop_pair(anatomy: np.ndarray, labels: np.ndarray, *, padding: int = 12) -> tuple[np.ndarray, np.ndarray]:
    coordinates = np.argwhere(labels > 0)
    if coordinates.size == 0:
        return anatomy, labels
    row_min, col_min = coordinates.min(axis=0)
    row_max, col_max = coordinates.max(axis=0)
    row_min = max(0, int(row_min) - padding)
    col_min = max(0, int(col_min) - padding)
    row_max = min(labels.shape[0] - 1, int(row_max) + padding)
    col_max = min(labels.shape[1] - 1, int(col_max) + padding)
    return anatomy[row_min : row_max + 1, col_min : col_max + 1], labels[row_min : row_max + 1, col_min : col_max + 1]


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


def _render_qc(*, mri_path: Path, labels_path: Path, output_path: Path) -> None:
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
        extent = [0.0, anatomy_slice.shape[1] * col_spacing, 0.0, anatomy_slice.shape[0] * row_spacing]

        axis_object.imshow(anatomy_slice, cmap="gray", origin="lower", interpolation="bicubic", extent=extent)
        axis_object.imshow(
            np.ma.masked_where(label_slice == 0, label_slice),
            cmap="turbo",
            alpha=0.24,
            origin="lower",
            interpolation="nearest",
            extent=extent,
        )
        boundaries = _label_boundaries(label_slice)
        boundary_overlay = np.zeros((*boundaries.shape, 4), dtype=np.float32)
        boundary_overlay[..., :3] = 1.0
        boundary_overlay[..., 3] = boundaries.astype(np.float32) * 0.5
        axis_object.imshow(boundary_overlay, origin="lower", interpolation="nearest", extent=extent)
        axis_object.set_title(f"{plane}: extended labels")
        axis_object.set_aspect("equal")
        axis_object.set_xticks([])
        axis_object.set_yticks([])

    figure.suptitle("Ma/NITRC Xe2 anchored extended single-atlas QC", fontsize=15)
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
    unique_labels = [int(value) for value in np.unique(labels).tolist()]
    foreground_labels = [label for label in unique_labels if label > 0]
    derived_labels = [label for label in foreground_labels if label >= 1000]
    trusted_ma_labels = [label for label in foreground_labels if 0 < label < 1000]

    return {
        "label_foreground_fraction": float(np.count_nonzero(label_mask) / label_mask.size),
        "brain_mask_foreground_fraction": (
            float(np.count_nonzero(brain_mask) / brain_mask.size) if brain_mask is not None else None
        ),
        "label_vs_brain_mask_dice": _dice(label_mask, brain_mask) if brain_mask is not None else None,
        "mean_intensity_inside_labels": float(np.mean(mri[label_mask])) if np.any(label_mask) else None,
        "mean_intensity_outside_labels": float(np.mean(mri[~label_mask])) if np.any(~label_mask) else None,
        "mri_edge_vs_label_boundary_correlation": _pearson(mri_edges, edge_mask.astype(np.float32), shared_mask),
        "foreground_label_count": len(foreground_labels),
        "trusted_ma_label_count": len(trusted_ma_labels),
        "derived_label_count": len(derived_labels),
        "unique_labels": unique_labels,
    }


def _copy_input_to_case_upload(input_path: Path, uploads_root: Path, case_id: str) -> Path:
    suffix = ".nii.gz" if input_path.name.lower().endswith(".nii.gz") else input_path.suffix
    destination = uploads_root / f"case_{case_id}" / f"original{suffix}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(input_path, destination)
    return destination


def _image_grid_summary(image: nib.spatialimages.SpatialImage) -> dict[str, Any]:
    return {
        "shape": [int(value) for value in image.shape[:3]],
        "spacing": [float(value) for value in image.header.get_zooms()[:3]],
        "orientation": list(nib.aff2axcodes(image.affine)),
        "affine": np.asarray(image.affine).tolist(),
    }


def _same_grid(first: nib.spatialimages.SpatialImage, second: nib.spatialimages.SpatialImage) -> bool:
    return first.shape[:3] == second.shape[:3] and np.allclose(first.affine, second.affine, atol=1e-5)


def _prepare_external_mask(
    *,
    source_mri_path: Path,
    mask_like_path: Path,
    target_mri_path: Path,
    output_mask_path: Path,
    apply_to_target_mri: bool,
) -> dict[str, Any]:
    source_image = nib.load(str(source_mri_path), mmap=True)
    target_image = nib.load(str(target_mri_path), mmap=True)
    mask_like_image = nib.load(str(mask_like_path), mmap=True)

    source_grid = _image_grid_summary(source_image)
    target_grid = _image_grid_summary(target_image)
    mask_grid = _image_grid_summary(mask_like_image)
    warnings: list[str] = []
    if tuple(source_image.shape[:3]) != tuple(mask_like_image.shape[:3]):
        raise RuntimeError(
            f"Mask-like file shape does not match MRI shape: {mask_like_image.shape[:3]} != {source_image.shape[:3]}"
        )
    if not np.allclose(source_image.header.get_zooms()[:3], mask_like_image.header.get_zooms()[:3], atol=1e-6):
        raise RuntimeError("Mask-like file spacing does not match MRI spacing")
    if nib.aff2axcodes(source_image.affine) != nib.aff2axcodes(mask_like_image.affine):
        raise RuntimeError("Mask-like file orientation does not match MRI orientation")

    affine_difference = float(np.max(np.abs(source_image.affine - mask_like_image.affine)))
    if affine_difference > 1e-4:
        warnings.append(
            "Mask-like file affine differs from the MRI affine; output mask was written on the MRI grid for this test"
        )

    same_grid_as_preprocessed = _same_grid(mask_like_image, target_image)
    if same_grid_as_preprocessed:
        aligned_mask_image = mask_like_image
        mask_alignment = "direct_same_grid_as_preprocessed_mri"
    else:
        aligned_mask_image = resample_from_to(mask_like_image, target_image, order=0)
        mask_alignment = "nearest_neighbor_resampled_to_preprocessed_mri_grid"
        warnings.append("Mask-like file was aligned to the preprocessed MRI grid before use")

    mask_values = np.nan_to_num(
        np.asanyarray(aligned_mask_image.dataobj),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    while mask_values.ndim > 3:
        mask_values = mask_values[..., 0]

    if tuple(target_image.shape[:3]) != tuple(mask_values.shape[:3]):
        raise RuntimeError(
            f"Aligned mask shape does not match preprocessed MRI shape: {mask_values.shape[:3]} != {target_image.shape[:3]}"
        )

    finite_values = mask_values[np.isfinite(mask_values)]
    if finite_values.size == 0:
        raise RuntimeError("Mask-like file contains no finite values")

    binary_like = bool(np.mean(np.isclose(finite_values, 0.0) | np.isclose(finite_values, 1.0)) > 0.999)
    if binary_like:
        mask = mask_values > 0.5
        interpretation = "binary_mask"
    else:
        mask = np.abs(mask_values) > 1.0e-8
        interpretation = "binary_support_derived_from_nonzero_values"
        warnings.append(
            "Mask-like file is not binary; using non-zero voxel support as the brain mask"
        )

    foreground_fraction = float(np.count_nonzero(mask) / mask.size)
    if foreground_fraction < 0.001 or foreground_fraction > 0.50:
        raise RuntimeError(f"Derived/provided mask foreground fraction is implausible: {foreground_fraction}")

    output_mask_path.parent.mkdir(parents=True, exist_ok=True)
    output_mask = nib.Nifti1Image(mask.astype(np.uint8), target_image.affine)
    output_mask.set_qform(target_image.affine, code=1)
    output_mask.set_sform(target_image.affine, code=1)
    output_mask.header.set_xyzt_units("mm")
    nib.save(output_mask, str(output_mask_path))

    if apply_to_target_mri:
        target_data = np.nan_to_num(np.asanyarray(target_image.dataobj), nan=0.0, posinf=0.0, neginf=0.0)
        while target_data.ndim > 3:
            target_data = target_data[..., 0]
        masked_target = np.where(mask, target_data, 0.0).astype(np.float32)
        output_mri = nib.Nifti1Image(masked_target, target_image.affine)
        output_mri.set_qform(target_image.affine, code=1)
        output_mri.set_sform(target_image.affine, code=1)
        output_mri.header.set_xyzt_units("mm")
        nib.save(output_mri, str(target_mri_path))

    return {
        "source_path": str(mask_like_path),
        "output_mask_path": str(output_mask_path),
        "interpretation": interpretation,
        "binary_like": binary_like,
        "source_mri_grid": source_grid,
        "preprocessed_mri_grid": target_grid,
        "mask_like_grid": mask_grid,
        "mask_alignment": mask_alignment,
        "same_shape": tuple(source_image.shape[:3]) == tuple(mask_like_image.shape[:3]),
        "same_spacing": bool(
            np.allclose(source_image.header.get_zooms()[:3], mask_like_image.header.get_zooms()[:3], atol=1e-6)
        ),
        "same_orientation": nib.aff2axcodes(source_image.affine) == nib.aff2axcodes(mask_like_image.affine),
        "same_grid_as_preprocessed_mri_before_alignment": same_grid_as_preprocessed,
        "max_abs_affine_difference": affine_difference,
        "foreground_fraction": foreground_fraction,
        "foreground_voxels": int(np.count_nonzero(mask)),
        "total_voxels": int(mask.size),
        "value_min": float(np.min(finite_values)),
        "value_max": float(np.max(finite_values)),
        "value_mean": float(np.mean(finite_values)),
        "value_std": float(np.std(finite_values)),
        "warnings": warnings,
    }


def _settings(output_root: Path) -> Settings:
    atlas_root = BACKEND_ROOT / "data" / "atlas" / "ma_xe2_extended_mousex"
    return Settings(
        database_path=output_root / "brain_atlas.sqlite3",
        uploads_root=output_root / "uploads",
        results_root=output_root / "results",
        max_upload_bytes=2 * 1024 * 1024 * 1024,
        cors_origins=(),
        multi_atlas_root=WORKSPACE_ROOT / "references" / "ma-in-vivo" / "package" / "BNL_NHMFL_In-vivo",
        ma_nitrc_regions_csv_path=BACKEND_ROOT / "data" / "atlas" / "ma_nitrc_regions.csv",
        single_atlas_reference_path=atlas_root / "reference_mri.nii.gz",
        single_atlas_labels_path=atlas_root / "extended_labels.nii.gz",
        single_atlas_regions_csv_path=atlas_root / "regions.csv",
    )


def run_case(
    *,
    input_path: Path,
    mask_path: Path | None = None,
    output_root: Path,
    case_id: str,
    include_deformable: bool,
    registration_recipe: str,
    overwrite: bool,
) -> dict[str, Any]:
    if output_root.exists():
        if not overwrite:
            raise RuntimeError(f"Output folder already exists; use --overwrite to replace it: {output_root}")
        resolved_root = output_root.resolve()
        resolved_storage = (BACKEND_ROOT / "storage").resolve()
        try:
            resolved_root.relative_to(resolved_storage)
        except ValueError as exc:
            raise RuntimeError(f"Refusing to overwrite output outside backend storage: {output_root}") from exc
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    settings = _settings(output_root)
    services = ApplicationServices(settings)
    services.initialize()
    if services.single_atlas is None:
        raise RuntimeError(f"Extended single atlas did not initialize: {services.atlas_state.error}")

    stored_path = _copy_input_to_case_upload(input_path, settings.uploads_root, case_id)
    metadata = NiftiReaderEngine().read_metadata(stored_path)
    validation = MetadataValidationEngine(
        content_validator=NiftiContentValidationEngine(),
    ).validate(metadata)
    if not validation.valid:
        raise RuntimeError(f"Input MRI failed validation: {'; '.join(validation.errors)}")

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
            status=validation.status,
            validation_report={
                "valid": validation.valid,
                "warnings": validation.warnings,
                "errors": validation.errors,
            },
            metadata_summary=validation.metadata_summary,
        )
    finally:
        repository.close()

    external_mask_summary = None
    if mask_path is None:
        services.process_case(
            case_id,
            ProcessCaseRequest(
                registration=RegistrationRequest(
                    registration_recipe=registration_recipe,
                    include_deformable=include_deformable,
                    deformable_transform="SyN",
                    use_masks=True,
                    mask_all_stages=True,
                )
            ),
        )
    else:
        if services.single_atlas is None:
            raise RuntimeError("Extended single atlas is not loaded")
        repository = DatabaseLoggingEngine(database_path=settings.database_path)
        try:
            repository.update_case_status(
                case_id=case_id,
                status="Preprocessing",
                job_type="pipeline",
            )
            preprocessing = PreprocessingEngine(
                results_root=settings.results_root,
                preprocessing_repository=repository,
            ).preprocess(
                case_id=case_id,
                input_mri_path=stored_path,
                options=PreprocessingOptions(
                    reorient_to="RAS",
                    normalize_intensity=True,
                    crop_background=False,
                    brain_extraction="skip",
                ),
            )
            external_mask_path = Path(preprocessing.preprocessed_mri_path).parent / "external_brain_mask.nii.gz"
            external_mask_summary = _prepare_external_mask(
                source_mri_path=stored_path,
                mask_like_path=mask_path,
                target_mri_path=Path(preprocessing.preprocessed_mri_path),
                output_mask_path=external_mask_path,
                apply_to_target_mri=True,
            )
            registration = RegistrationEngine(
                results_root=settings.results_root,
                registration_repository=repository,
            ).run_registration(
                case_id=case_id,
                preprocessed_mri_path=preprocessing.preprocessed_mri_path,
                reference_mri_path=services.single_atlas.reference_mri_path,
                reference_mask_path=services.single_atlas.atlas_labels_path,
                moving_mask_path=external_mask_path,
                options=RegistrationOptions(
                    registration_recipe=registration_recipe,
                    include_deformable=include_deformable,
                    deformable_transform="SyN",
                    use_masks=True,
                    mask_all_stages=True,
                ),
            )
            AtlasLabelTransformationEngine(
                results_root=settings.results_root,
                label_repository=repository,
            ).transform_labels(
                case_id=case_id,
                atlas_labels_path=services.single_atlas.atlas_labels_path,
                target_mri_path=preprocessing.preprocessed_mri_path,
                inverse_transform_paths=registration.inverse_transform_paths,
            )
        finally:
            repository.close()

    repository = DatabaseLoggingEngine(database_path=settings.database_path)
    try:
        case = repository.get_case_results(case_id=case_id)
        jobs = repository.list_processing_jobs(case_id=case_id)
        regions = {region.region_id: region.name for region in repository.list_regions()}
    finally:
        repository.close()

    if str(case["status"]).endswith("Failed"):
        raise RuntimeError(f"Backend processing failed: {case['status']}")

    preprocessed_path = Path(case["preprocessed_mri_path"])
    labels_path = Path(case["transformed_labels_path"])
    brain_mask_path = Path(external_mask_summary["output_mask_path"]) if external_mask_summary else preprocessed_path.parent / "brain_mask.nii.gz"
    qc_path = output_root / "single_extended_atlas_qc.png"
    _render_qc(mri_path=preprocessed_path, labels_path=labels_path, output_path=qc_path)
    metrics = _quality_metrics(
        mri_path=preprocessed_path,
        labels_path=labels_path,
        brain_mask_path=brain_mask_path,
    )

    present_region_names = {
        str(label_id): regions.get(label_id)
        for label_id in metrics["unique_labels"]
        if label_id != 0
    }
    summary = {
        "case_id": case_id,
        "input_path": str(input_path),
        "output_root": str(output_root),
        "include_deformable": include_deformable,
        "registration_recipe": registration_recipe,
        "atlas": services.atlas_state.__dict__,
        "metadata": metadata.metadata,
        "validation": {
            "valid": validation.valid,
            "warnings": validation.warnings,
            "errors": validation.errors,
        },
        "case_status": case["status"],
        "preprocessing_summary": case["preprocessing_summary"],
        "external_mask_summary": external_mask_summary,
        "registration_summary": case["registration_summary"],
        "label_transformation_summary": case["label_transformation_summary"],
        "metrics": metrics,
        "present_region_names": present_region_names,
        "artifacts": {
            "preprocessed_mri_path": case["preprocessed_mri_path"],
            "brain_mask_path": str(brain_mask_path) if brain_mask_path.exists() else None,
            "registered_mri_path": case["registered_mri_path"],
            "transformed_labels_path": case["transformed_labels_path"],
            "qc_png": str(qc_path),
        },
        "jobs": jobs,
        "accuracy_note": (
            "This is an automatic registration QC run, not ground-truth accuracy. True accuracy "
            "requires manual labels, landmarks, or scientist-approved masks for this exact mouse."
        ),
    }
    summary_path = output_root / "single_extended_atlas_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one MRI through the active single extended atlas backend path.")
    parser.add_argument("input_path", type=Path)
    parser.add_argument("--mask-path", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--case-id", type=str)
    parser.add_argument("--registration-recipe", default="direct_syn_dense_affine")
    parser.add_argument("--quick-affine-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    arguments = parser.parse_args()

    summary = run_case(
        input_path=arguments.input_path.resolve(),
        mask_path=arguments.mask_path.resolve() if arguments.mask_path else None,
        output_root=arguments.output_root.resolve(),
        case_id=_safe_case_id(arguments.case_id or arguments.input_path.stem),
        include_deformable=not arguments.quick_affine_only,
        registration_recipe=arguments.registration_recipe,
        overwrite=arguments.overwrite,
    )
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
