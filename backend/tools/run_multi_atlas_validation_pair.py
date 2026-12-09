from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to


BACKEND_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = BACKEND_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))
if str(BACKEND_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT / "tools"))

from app.engines.atlas_loader_engine import MaInVivoMultiAtlasLoaderEngine  # noqa: E402
from app.engines.multi_atlas_fusion_engine import (  # noqa: E402
    MultiAtlasFusionOptions,
    MultiAtlasRegistrationFusionEngine,
)
from app.engines.preprocessing_engine import PreprocessingEngine, PreprocessingOptions  # noqa: E402
from app.engines.registration_engine import RegistrationOptions  # noqa: E402
from app.engines.registration_tuning_engine import score_transformed_labels_against_ground_truth  # noqa: E402
from score_single_extended_against_ma import _load_label_data, _save_qc_image  # noqa: E402


def _safe_case_id(value: str) -> str:
    clean = "".join(character if character.isalnum() else "_" for character in value).strip("_")
    return clean or "multi_atlas_validation"


def _safe_overwrite(output_root: Path, overwrite: bool) -> None:
    if not output_root.exists():
        return
    if not overwrite:
        raise RuntimeError(f"Output folder already exists; use --overwrite to replace it: {output_root}")

    resolved_root = output_root.resolve()
    resolved_storage = (BACKEND_ROOT / "storage").resolve()
    try:
        resolved_root.relative_to(resolved_storage)
    except ValueError as exc:
        raise RuntimeError(f"Refusing to overwrite output outside backend storage: {output_root}") from exc
    shutil.rmtree(output_root)


def _same_grid(first: nib.spatialimages.SpatialImage, second: nib.spatialimages.SpatialImage) -> bool:
    return first.shape[:3] == second.shape[:3] and np.allclose(first.affine, second.affine, atol=1e-5)


def _load_label_mask_on_target(*, labels_path: Path, target_image: nib.Nifti1Image) -> np.ndarray:
    label_image = nib.load(str(labels_path))
    if _same_grid(label_image, target_image):
        aligned = label_image
    else:
        aligned = resample_from_to(label_image, target_image, order=0)
    data = np.nan_to_num(np.asanyarray(aligned.dataobj), nan=0.0, posinf=0.0, neginf=0.0)
    while data.ndim > 3:
        data = data[..., 0]
    return np.rint(data).astype(np.int32) > 0


def _save_binary_mask(mask: np.ndarray, target_image: nib.Nifti1Image, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image = nib.Nifti1Image(mask.astype(np.uint8), target_image.affine)
    image.set_qform(target_image.affine, code=1)
    image.set_sform(target_image.affine, code=1)
    image.header.set_xyzt_units("mm")
    nib.save(image, str(output_path))
    return output_path


def _save_masked_mri(mask: np.ndarray, source_image: nib.Nifti1Image, output_path: Path) -> Path:
    data = np.nan_to_num(np.asanyarray(source_image.dataobj), nan=0.0, posinf=0.0, neginf=0.0)
    while data.ndim > 3:
        data = data[..., 0]
    masked = np.where(mask, data, 0.0).astype(np.float32)
    image = nib.Nifti1Image(masked, source_image.affine)
    image.set_qform(source_image.affine, code=1)
    image.set_sform(source_image.affine, code=1)
    image.header.set_xyzt_units("mm")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(image, str(output_path))
    return output_path


def _prepare_subject_inputs(
    *,
    subject_path: Path,
    ground_truth_labels_path: Path,
    output_root: Path,
    case_id: str,
) -> dict[str, Any]:
    preprocessing = PreprocessingEngine(results_root=output_root / "working").preprocess(
        case_id=f"{case_id}_multi_validation_subject",
        input_mri_path=subject_path,
        options=PreprocessingOptions(
            reorient_to="RAS",
            normalize_intensity=True,
            crop_background=False,
            brain_extraction="skip",
        ),
    )
    preprocessed_path = Path(preprocessing.preprocessed_mri_path)
    preprocessed_image = nib.load(str(preprocessed_path))
    subject_mask = _load_label_mask_on_target(
        labels_path=ground_truth_labels_path,
        target_image=preprocessed_image,
    )
    mask_path = output_root / "working" / f"{case_id}_subject_mask.nii.gz"
    masked_mri_path = output_root / "working" / f"{case_id}_masked_preprocessed_mri.nii.gz"
    _save_binary_mask(subject_mask, preprocessed_image, mask_path)
    _save_masked_mri(subject_mask, preprocessed_image, masked_mri_path)
    return {
        "preprocessed_mri_path": str(preprocessed_path),
        "masked_mri_path": str(masked_mri_path),
        "subject_mask_path": str(mask_path),
        "preprocessing_summary": preprocessing.preprocessing_summary,
        "subject_mask_foreground_fraction": float(np.count_nonzero(subject_mask) / subject_mask.size),
    }


def _render_qc(*, subject_path: Path, prediction_path: Path, ground_truth_path: Path, output_path: Path) -> None:
    prediction_image, prediction = _load_label_data(prediction_path)
    ground_truth_image, truth = _load_label_data(ground_truth_path)
    if not _same_grid(prediction_image, ground_truth_image):
        aligned_truth_image = resample_from_to(ground_truth_image, prediction_image, order=0)
        truth_data = np.nan_to_num(
            np.asanyarray(aligned_truth_image.dataobj),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        while truth_data.ndim > 3:
            truth_data = truth_data[..., 0]
        truth = np.rint(truth_data).astype(np.int32)
    _save_qc_image(
        subject_path=subject_path,
        prediction_image=prediction_image,
        predicted=prediction,
        truth=truth,
        output_path=output_path,
    )


def run_validation(
    *,
    subject_path: Path,
    ground_truth_labels_path: Path,
    output_root: Path,
    case_id: str,
    exclude_subject_id: str | None,
    overwrite: bool,
) -> dict[str, Any]:
    _safe_overwrite(output_root, overwrite)
    output_root.mkdir(parents=True, exist_ok=True)

    package = MaInVivoMultiAtlasLoaderEngine(
        package_root=WORKSPACE_ROOT / "references" / "ma-in-vivo" / "package" / "BNL_NHMFL_In-vivo",
        expected_subject_count=11,
    ).load_package()
    subjects = package.subjects
    if exclude_subject_id:
        excluded_key = exclude_subject_id.casefold()
        subjects = tuple(subject for subject in subjects if subject.subject_id.casefold() != excluded_key)
        if len(subjects) == package.subject_count:
            raise RuntimeError(f"Subject was not found in the 11-atlas package: {exclude_subject_id}")

    subject_summary = _prepare_subject_inputs(
        subject_path=subject_path,
        ground_truth_labels_path=ground_truth_labels_path,
        output_root=output_root,
        case_id=case_id,
    )

    result = MultiAtlasRegistrationFusionEngine(results_root=output_root / "results").register_and_fuse(
        case_id=case_id,
        preprocessed_mri_path=subject_summary["masked_mri_path"],
        atlas_subjects=subjects,
        moving_mask_path=subject_summary["subject_mask_path"],
        registration_options=RegistrationOptions(
            include_deformable=True,
            deformable_transform="SyN",
            use_masks=True,
            mask_all_stages=True,
        ),
        fusion_options=MultiAtlasFusionOptions(
            minimum_atlas_count=len(subjects),
            primary_subject_id="Xe2",
            fallback_to_primary_atlas=False,
            fail_on_low_quality=False,
            minimum_mean_foreground_agreement=0.0,
            minimum_majority_agreement_fraction=0.0,
            minimum_label_brain_mask_dice=0.0,
        ),
    )

    mapping_path = BACKEND_ROOT / "data" / "atlas" / "mousex_to_ma_parent_mapping.csv"
    score_summary = score_transformed_labels_against_ground_truth(
        prediction_path=Path(result.transformed_labels_path),
        ground_truth_path=ground_truth_labels_path,
        mapping_path=mapping_path,
    )
    score_path = output_root / "score_summary.json"
    score_path.write_text(json.dumps(score_summary, indent=2, default=str), encoding="utf-8")

    qc_path = output_root / "label_dice_qc.png"
    _render_qc(
        subject_path=Path(subject_summary["masked_mri_path"]),
        prediction_path=Path(result.transformed_labels_path),
        ground_truth_path=ground_truth_labels_path,
        output_path=qc_path,
    )

    summary = {
        "case_id": case_id,
        "subject_path": str(subject_path),
        "ground_truth_labels_path": str(ground_truth_labels_path),
        "output_root": str(output_root),
        "excluded_subject_id": exclude_subject_id,
        "atlas_subject_ids": [subject.subject_id for subject in subjects],
        "atlas_count": len(subjects),
        "subject_preparation": subject_summary,
        "fusion": {
            "transformed_labels_path": result.transformed_labels_path,
            "representative_registered_mri_path": result.representative_registered_mri_path,
            "representative_subject_id": result.representative_subject_id,
            "fusion_method": result.fusion_method,
            "registration_summary": result.registration_summary,
            "transformation_summary": result.transformation_summary,
        },
        "score": score_summary,
        "artifacts": {
            "score_summary": str(score_path),
            "qc_png": str(qc_path),
            "transformed_labels_path": result.transformed_labels_path,
        },
        "scientific_note": (
            "Full 11-atlas validation includes the target subject if it belongs to the Ma/NITRC package. "
            "Use --exclude-subject-id for a stricter leave-one-out test."
        ),
    }
    summary_path = output_root / "multi_atlas_validation_report.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate Ma/NITRC multi-atlas voting against a labelled subject pair.")
    parser.add_argument("--subject", type=Path, required=True)
    parser.add_argument("--ground-truth-labels", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--case-id", default="multi_atlas_validation")
    parser.add_argument("--exclude-subject-id")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    summary = run_validation(
        subject_path=args.subject.resolve(),
        ground_truth_labels_path=args.ground_truth_labels.resolve(),
        output_root=args.output_root.resolve(),
        case_id=_safe_case_id(args.case_id),
        exclude_subject_id=args.exclude_subject_id,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
