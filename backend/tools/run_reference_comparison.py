from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np


BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.engines.label_transformation_engine import AtlasLabelTransformationEngine
from app.engines.preprocessing_engine import PreprocessingEngine, PreprocessingOptions
from app.engines.registration_engine import RegistrationEngine, RegistrationOptions
from render_registration_qc import render_qc


def _normalized_intensity(data: np.ndarray) -> np.ndarray:
    clean = np.nan_to_num(np.asarray(data, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    nonzero = clean[clean != 0]
    if nonzero.size == 0:
        raise ValueError("Image contains no non-zero finite intensities")

    lower, upper = np.percentile(nonzero, (1.0, 99.0))
    if not math.isfinite(float(lower)) or not math.isfinite(float(upper)) or upper <= lower:
        raise ValueError("Image intensity range is not usable")

    return np.clip((clean - lower) / (upper - lower), 0.0, 1.0).astype(np.float32)


def _scaled_mousex_copy(source: Path, destination: Path, *, is_label: bool) -> None:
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
    destination.parent.mkdir(parents=True, exist_ok=True)
    nib.save(output, str(destination))


def _prepare_mousex_reference(
    *,
    template_path: Path,
    labels_path: Path,
    output_dir: Path,
) -> tuple[Path, Path]:
    reference_dir = output_dir / "working_references" / "mousex"
    prepared_template = reference_dir / "mousex_t2_native_scale.nii.gz"
    prepared_labels = reference_dir / "mousex_labels_native_scale.nii.gz"
    _scaled_mousex_copy(template_path, prepared_template, is_label=False)
    _scaled_mousex_copy(labels_path, prepared_labels, is_label=True)
    return prepared_template, prepared_labels


def _run_one_reference(
    *,
    output_dir: Path,
    case_id: str,
    preprocessed_mri_path: Path,
    moving_mask_path: Path | None,
    reference_mri_path: Path,
    reference_labels_path: Path,
    include_deformable: bool,
) -> dict[str, Any]:
    registration = RegistrationEngine(results_root=output_dir).run_registration(
        case_id=case_id,
        preprocessed_mri_path=preprocessed_mri_path,
        reference_mri_path=reference_mri_path,
        reference_mask_path=reference_labels_path,
        moving_mask_path=moving_mask_path,
        options=RegistrationOptions(
            include_deformable=include_deformable,
            deformable_transform="SyN",
            use_masks=True,
            mask_all_stages=True,
        ),
    )
    labels = AtlasLabelTransformationEngine(results_root=output_dir).transform_labels(
        case_id=case_id,
        atlas_labels_path=reference_labels_path,
        target_mri_path=preprocessed_mri_path,
        inverse_transform_paths=registration.inverse_transform_paths,
    )
    return {
        "registration": {
            "registered_mri_path": registration.registered_mri_path,
            "forward_transform_paths": registration.forward_transform_paths,
            "inverse_transform_paths": registration.inverse_transform_paths,
            "similarity_metric": registration.similarity_metric,
            "summary": registration.registration_summary,
        },
        "labels": {
            "transformed_labels_path": labels.transformed_labels_path,
            "summary": labels.transformation_summary,
        },
    }


def run_reference_comparison(
    *,
    subject_path: Path,
    output_dir: Path,
    ma_reference_path: Path,
    ma_labels_path: Path,
    mousex_template_path: Path,
    mousex_labels_path: Path,
    case_prefix: str,
    include_deformable: bool,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    preprocessing = PreprocessingEngine(results_root=output_dir).preprocess(
        case_id=f"{case_prefix}_preprocess",
        input_mri_path=subject_path,
        options=PreprocessingOptions(brain_extraction="auto"),
    )
    moving_mask = Path(preprocessing.brain_mask_path) if preprocessing.brain_mask_path else None
    mousex_reference, mousex_labels = _prepare_mousex_reference(
        template_path=mousex_template_path,
        labels_path=mousex_labels_path,
        output_dir=output_dir,
    )

    ma_result = _run_one_reference(
        output_dir=output_dir,
        case_id=f"{case_prefix}_ma",
        preprocessed_mri_path=Path(preprocessing.preprocessed_mri_path),
        moving_mask_path=moving_mask,
        reference_mri_path=ma_reference_path,
        reference_labels_path=ma_labels_path,
        include_deformable=include_deformable,
    )
    mousex_result = _run_one_reference(
        output_dir=output_dir,
        case_id=f"{case_prefix}_mousex",
        preprocessed_mri_path=Path(preprocessing.preprocessed_mri_path),
        moving_mask_path=moving_mask,
        reference_mri_path=mousex_reference,
        reference_labels_path=mousex_labels,
        include_deformable=include_deformable,
    )

    qc_path = output_dir / "ma_vs_mousex_backend_masked_qc.png"
    render_qc(
        subject=Path(preprocessing.preprocessed_mri_path),
        ma_labels=Path(ma_result["labels"]["transformed_labels_path"]),
        mousex_labels=Path(mousex_result["labels"]["transformed_labels_path"]),
        output=qc_path,
    )

    summary: dict[str, Any] = {
        "subject_path": str(subject_path),
        "output_dir": str(output_dir),
        "case_prefix": case_prefix,
        "preprocessing": {
            "preprocessed_mri_path": preprocessing.preprocessed_mri_path,
            "brain_mask_path": preprocessing.brain_mask_path,
            "summary": preprocessing.preprocessing_summary,
        },
        "ma_nitrc": ma_result,
        "mousex": mousex_result,
        "qc_image": str(qc_path),
        "comparison_note": (
            "This is masked anatomical registration quality control. It is not ground-truth "
            "accuracy because no subject manual labels or landmarks were provided."
        ),
    }
    summary_path = output_dir / "reference_comparison_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run masked Ma/NITRC and MouseX comparison on one scan.")
    parser.add_argument("--subject", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--case-prefix", default="scientist_scan")
    parser.add_argument("--ma-reference", type=Path, required=True)
    parser.add_argument("--ma-labels", type=Path, required=True)
    parser.add_argument("--mousex-template", type=Path, required=True)
    parser.add_argument("--mousex-labels", type=Path, required=True)
    parser.add_argument("--rigid-affine-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    summary = run_reference_comparison(
        subject_path=args.subject.resolve(),
        output_dir=args.output_dir.resolve(),
        ma_reference_path=args.ma_reference.resolve(),
        ma_labels_path=args.ma_labels.resolve(),
        mousex_template_path=args.mousex_template.resolve(),
        mousex_labels_path=args.mousex_labels.resolve(),
        case_prefix=args.case_prefix,
        include_deformable=not args.rigid_affine_only,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
