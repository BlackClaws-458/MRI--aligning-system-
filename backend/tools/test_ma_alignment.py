from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import nibabel as nib
import numpy as np

try:
    from .test_mousex_alignment import (
        _correlation,
        _gradient_correlation,
        _normalized_intensity,
        _normalized_mutual_information,
        _save_atlas_montage,
        _save_subject_montage,
        _subject_working_copy,
    )
except ImportError:
    from test_mousex_alignment import (
        _correlation,
        _gradient_correlation,
        _normalized_intensity,
        _normalized_mutual_information,
        _save_atlas_montage,
        _save_subject_montage,
        _subject_working_copy,
    )


def _prepare_ma_atlas(anatomy_path: Path, labels_path: Path, output_dir: Path) -> tuple[Path, Path]:
    anatomy_image = nib.load(str(anatomy_path))
    labels_image = nib.load(str(labels_path))
    anatomy = np.asanyarray(anatomy_image.dataobj)
    labels = np.rint(
        np.nan_to_num(np.asanyarray(labels_image.dataobj), nan=0.0, posinf=0.0, neginf=0.0)
    ).astype(np.uint16)

    if anatomy.shape != labels.shape:
        raise ValueError(f"Ma anatomy and labels have different shapes: {anatomy.shape} != {labels.shape}")
    if not np.allclose(anatomy_image.affine, labels_image.affine, atol=1e-5):
        raise ValueError("Ma anatomy and labels do not share the same physical-space affine")
    if not np.any(labels > 0):
        raise ValueError("Ma label image contains no non-zero labels")

    masked_anatomy = np.where(labels > 0, anatomy, 0)
    normalized_anatomy = _normalized_intensity(masked_anatomy)
    affine = anatomy_image.affine

    prepared_anatomy_path = output_dir / "ma_xe2_t2_brain_masked.nii.gz"
    prepared_labels_path = output_dir / "ma_xe2_labels.nii.gz"
    prepared_anatomy = nib.Nifti1Image(normalized_anatomy, affine)
    prepared_labels = nib.Nifti1Image(labels, affine)
    for image in (prepared_anatomy, prepared_labels):
        image.set_qform(affine, code=1)
        image.set_sform(affine, code=1)
        image.header.set_xyzt_units("mm")
    nib.save(prepared_anatomy, str(prepared_anatomy_path))
    nib.save(prepared_labels, str(prepared_labels_path))
    return prepared_anatomy_path, prepared_labels_path


def _finite_or_none(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def run_alignment_test(
    *,
    subject_path: Path,
    atlas_path: Path,
    labels_path: Path,
    output_dir: Path,
) -> dict[str, object]:
    import ants

    output_dir.mkdir(parents=True, exist_ok=True)
    working_atlas, working_labels = _prepare_ma_atlas(atlas_path, labels_path, output_dir)
    working_subject = output_dir / "subject_cleaned.nii.gz"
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
    registered_path = output_dir / "subject_in_ma_xe2_space.nii.gz"
    ants.image_write(registered, str(registered_path))

    labels_in_subject = ants.apply_transforms(
        fixed=moving,
        moving=label_image,
        transformlist=registration["invtransforms"],
        interpolator="genericLabel",
    )
    labels_in_subject_path = output_dir / "ma_xe2_labels_in_subject_space.nii.gz"
    ants.image_write(labels_in_subject, str(labels_in_subject_path))

    atlas_array = fixed.numpy()
    identity_array = identity_moving.numpy()
    registered_array = registered.numpy()
    labels_array = np.rint(label_image.numpy()).astype(np.uint16)
    mask = labels_array > 0
    before = {
        "normalized_mutual_information": _finite_or_none(
            _normalized_mutual_information(atlas_array, identity_array, mask)
        ),
        "intensity_correlation": _finite_or_none(_correlation(atlas_array, identity_array, mask)),
        "gradient_correlation": _finite_or_none(_gradient_correlation(atlas_array, identity_array, mask)),
    }
    after = {
        "normalized_mutual_information": _finite_or_none(
            _normalized_mutual_information(atlas_array, registered_array, mask)
        ),
        "intensity_correlation": _finite_or_none(_correlation(atlas_array, registered_array, mask)),
        "gradient_correlation": _finite_or_none(
            _gradient_correlation(atlas_array, registered_array, mask)
        ),
    }

    atlas_montage = output_dir / "atlas_space_alignment.png"
    subject_montage = output_dir / "subject_space_labels.png"
    _save_atlas_montage(
        atlas_array,
        registered_array,
        labels_array,
        atlas_montage,
        atlas_title="Ma Xe2 T2",
    )
    subject_labels_array = np.rint(labels_in_subject.numpy()).astype(np.uint16)
    _save_subject_montage(moving.numpy(), subject_labels_array, subject_montage)

    atlas_label_values = np.unique(labels_array)
    subject_label_values = np.unique(subject_labels_array)
    summary: dict[str, object] = {
        "purpose": "Preliminary Ma-atlas compatibility test; not anatomical ground-truth validation.",
        "subject": str(subject_path),
        "atlas": str(atlas_path),
        "labels": str(labels_path),
        "atlas_pair": "Xe2",
        "atlas_voxel_size_mm": [float(value) for value in nib.load(str(atlas_path)).header.get_zooms()[:3]],
        "atlas_preparation": "Anatomy masked by its matching manual label volume; native geometry retained.",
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
            key: float(after[key] - before[key])
            if after[key] is not None and before[key] is not None
            else None
            for key in after
        },
        "label_integrity": {
            "atlas_nonzero_labels": int(np.count_nonzero(atlas_label_values)),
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
            "Xe2 is one manually labelled individual, not a population-average template.",
            "The r15 subject is not a final-population skull-stripped T2 input.",
            "No manually delineated subject labels are available, so Dice accuracy cannot be measured.",
            "The Ma in-vivo atlas provides 20 non-zero anatomical labels.",
        ],
    }
    summary_path = output_dir / "alignment_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test a subject T2 MRI against one Ma in-vivo atlas pair")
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
