from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np

from app.engines.nifti_content_validation_engine import NiftiContentValidationEngine


def save_nifti(path: Path, values: np.ndarray, *, description: str = "") -> None:
    image = nib.Nifti1Image(values, np.eye(4))
    image.header["descrip"] = description.encode("utf-8")
    nib.save(image, path)


def test_accepts_finite_nonnegative_raw_structural_volume(tmp_path: Path) -> None:
    path = tmp_path / "subject_t2w.nii.gz"
    save_nifti(path, np.arange(64, dtype=np.float32).reshape(4, 4, 4))

    result = NiftiContentValidationEngine().validate(path)

    assert result.errors == []
    assert result.summary["finite_voxels"] == 64


def test_rejects_nonfinite_voxels(tmp_path: Path) -> None:
    path = tmp_path / "subject.nii"
    values = np.ones((3, 3, 3), dtype=np.float32)
    values[0, 0, 0] = np.nan
    save_nifti(path, values)

    result = NiftiContentValidationEngine().validate(path)

    assert any("non-finite" in error for error in result.errors)


def test_warns_about_negative_values_but_rejects_component_image(tmp_path: Path) -> None:
    path = tmp_path / "component.nii"
    values = np.ones((3, 3, 3), dtype=np.float32)
    values[0, 0, 0] = -1
    save_nifti(path, values)

    result = NiftiContentValidationEngine().validate(path)

    assert any("negative voxel" in warning for warning in result.warnings)
    assert any("processed or derived" in error for error in result.errors)


def test_rejects_known_processed_header_signature(tmp_path: Path) -> None:
    path = tmp_path / "subject.nii"
    save_nifti(path, np.ones((3, 3, 3), dtype=np.float32), description="spm - realigned")

    result = NiftiContentValidationEngine().validate(path)

    assert any("processed or derived" in error for error in result.errors)
