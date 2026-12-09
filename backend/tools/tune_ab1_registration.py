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
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.engines.preprocessing_engine import PreprocessingEngine, PreprocessingOptions  # noqa: E402
from app.engines.registration_tuning_engine import (  # noqa: E402
    RegistrationTuningEngine,
    RegistrationTuningInput,
    RegistrationTuningRecipe,
    default_registration_tuning_recipes,
)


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
        case_id=f"{case_id}_tuning_subject",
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


def _prepare_reference_mask(*, atlas_labels_path: Path, output_root: Path) -> Path:
    labels_image = nib.load(str(atlas_labels_path))
    data = np.nan_to_num(np.asanyarray(labels_image.dataobj), nan=0.0, posinf=0.0, neginf=0.0)
    while data.ndim > 3:
        data = data[..., 0]
    mask = np.rint(data).astype(np.int32) > 0
    return _save_binary_mask(mask, labels_image, output_root / "working" / "reference_mask.nii.gz")


def _select_recipes(names: str | None) -> tuple[RegistrationTuningRecipe, ...]:
    recipes = default_registration_tuning_recipes()
    if not names:
        return recipes

    requested = {name.strip() for name in names.split(",") if name.strip()}
    selected = tuple(recipe for recipe in recipes if recipe.name in requested)
    missing = requested - {recipe.name for recipe in selected}
    if missing:
        available = ", ".join(recipe.name for recipe in recipes)
        raise RuntimeError(f"Unknown recipe(s): {', '.join(sorted(missing))}. Available: {available}")
    return selected


def run_ab1_tuning(
    *,
    subject_path: Path,
    ground_truth_labels_path: Path,
    output_root: Path,
    recipes: tuple[RegistrationTuningRecipe, ...],
    case_id: str,
    overwrite: bool,
) -> dict[str, Any]:
    _safe_overwrite(output_root, overwrite)
    output_root.mkdir(parents=True, exist_ok=True)

    atlas_root = BACKEND_ROOT / "data" / "atlas" / "ma_xe2_extended_mousex"
    reference_mri_path = atlas_root / "reference_mri.nii.gz"
    atlas_labels_path = atlas_root / "extended_labels.nii.gz"
    parent_mapping_csv_path = BACKEND_ROOT / "data" / "atlas" / "mousex_to_ma_parent_mapping.csv"

    subject_summary = _prepare_subject_inputs(
        subject_path=subject_path,
        ground_truth_labels_path=ground_truth_labels_path,
        output_root=output_root,
        case_id=case_id,
    )
    reference_mask_path = _prepare_reference_mask(
        atlas_labels_path=atlas_labels_path,
        output_root=output_root,
    )

    tuning_input = RegistrationTuningInput(
        moving_mri_path=Path(subject_summary["masked_mri_path"]),
        moving_mask_path=Path(subject_summary["subject_mask_path"]),
        reference_mri_path=reference_mri_path,
        reference_mask_path=reference_mask_path,
        atlas_labels_path=atlas_labels_path,
        ground_truth_labels_path=ground_truth_labels_path,
        parent_mapping_csv_path=parent_mapping_csv_path,
    )
    tuning_summary = RegistrationTuningEngine(results_root=output_root / "variants").tune(
        tuning_input=tuning_input,
        recipes=recipes,
    )

    summary = {
        "subject_path": str(subject_path),
        "ground_truth_labels_path": str(ground_truth_labels_path),
        "case_id": case_id,
        "output_root": str(output_root),
        "subject_preparation": subject_summary,
        "reference_mri_path": str(reference_mri_path),
        "atlas_labels_path": str(atlas_labels_path),
        "reference_mask_path": str(reference_mask_path),
        "recipes": [recipe.name for recipe in recipes],
        "tuning": tuning_summary,
    }
    (output_root / f"{case_id}_registration_tuning_report.json").write_text(
        json.dumps(summary, indent=2, default=str),
        encoding="utf-8",
    )
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune masked registration recipes on the ab1 Ma/NITRC pair.")
    parser.add_argument("--subject", type=Path, required=True)
    parser.add_argument("--ground-truth-labels", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--recipes", help="Optional comma-separated subset of tuning recipe names.")
    parser.add_argument("--case-id", default="validation_pair")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    summary = run_ab1_tuning(
        subject_path=args.subject.resolve(),
        ground_truth_labels_path=args.ground_truth_labels.resolve(),
        output_root=args.output_root.resolve(),
        recipes=_select_recipes(args.recipes),
        case_id=args.case_id,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
