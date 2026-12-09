from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np

from app.engines.mri_mask_compatibility_engine import MriMaskCompatibilityEngine


def _save_nifti(path: Path, values: np.ndarray, affine: np.ndarray | None = None) -> Path:
    matrix = np.diag([0.1, 0.1, 0.1, 1.0]) if affine is None else affine
    image = nib.Nifti1Image(values, matrix)
    image.set_qform(matrix, code=1)
    image.set_sform(matrix, code=1)
    nib.save(image, path)
    return path


def _valid_pair(tmp_path: Path) -> tuple[Path, Path]:
    mri = np.arange(512, dtype=np.float32).reshape(8, 8, 8)
    mask = np.zeros((8, 8, 8), dtype=np.uint8)
    mask[2:6, 2:6, 2:6] = 1
    return (
        _save_nifti(tmp_path / "mri.nii.gz", mri),
        _save_nifti(tmp_path / "mask.nii.gz", mask),
    )


def test_compatible_pair_passes_physical_and_signal_checks(tmp_path: Path) -> None:
    mri_path, mask_path = _valid_pair(tmp_path)

    result = MriMaskCompatibilityEngine().validate(
        mri_path=mri_path,
        mask_path=mask_path,
    )

    assert result.compatible is True
    assert result.errors == ()
    assert result.shape_matches_mri is True
    assert result.spacing_matches_mri is True
    assert result.orientation_matches_mri is True
    assert result.affine_matches_mri is True
    assert result.max_corner_displacement_mm == 0.0
    assert result.mask_profile["foreground_voxels"] == 64
    assert result.mri_support["finite_voxels_inside_mask"] == 64


def test_nonbinary_negative_mask_values_are_foreground(tmp_path: Path) -> None:
    mri_path, _ = _valid_pair(tmp_path)
    mask = np.zeros((8, 8, 8), dtype=np.float32)
    mask[2:4, 2:6, 2:6] = -1.0
    mask[4:6, 2:6, 2:6] = 255.0
    mask_path = _save_nifti(tmp_path / "nonbinary_mask.nii.gz", mask)

    result = MriMaskCompatibilityEngine().validate(
        mri_path=mri_path,
        mask_path=mask_path,
    )

    assert result.compatible is True
    assert result.is_binary is False
    assert result.mask_profile["foreground_voxels"] == 64
    assert "every finite nonzero voxel" in result.warnings[0]


def test_shifted_mask_physical_space_is_rejected(tmp_path: Path) -> None:
    mri_path, _ = _valid_pair(tmp_path)
    mask = np.zeros((8, 8, 8), dtype=np.uint8)
    mask[2:6, 2:6, 2:6] = 1
    shifted_affine = np.diag([0.1, 0.1, 0.1, 1.0])
    shifted_affine[0, 3] = 0.2
    mask_path = _save_nifti(tmp_path / "shifted_mask.nii.gz", mask, shifted_affine)

    result = MriMaskCompatibilityEngine().validate(
        mri_path=mri_path,
        mask_path=mask_path,
    )

    assert result.compatible is False
    assert result.affine_matches_mri is False
    assert result.max_corner_displacement_mm > result.corner_displacement_tolerance_mm
    assert any("affine/physical space" in error for error in result.errors)


def test_mask_with_nonfinite_voxel_is_rejected(tmp_path: Path) -> None:
    mri_path, _ = _valid_pair(tmp_path)
    mask = np.zeros((8, 8, 8), dtype=np.float32)
    mask[2:6, 2:6, 2:6] = 1.0
    mask[3, 3, 3] = np.nan
    mask_path = _save_nifti(tmp_path / "nan_mask.nii.gz", mask)

    result = MriMaskCompatibilityEngine().validate(
        mri_path=mri_path,
        mask_path=mask_path,
    )

    assert result.compatible is False
    assert result.mask_profile["nonfinite_voxels"] == 1
    assert "Brain mask contains non-finite voxel values" in result.errors


def test_constant_mri_signal_inside_mask_is_rejected(tmp_path: Path) -> None:
    mri = np.arange(512, dtype=np.float32).reshape(8, 8, 8)
    mri[2:6, 2:6, 2:6] = 5.0
    mask = np.zeros((8, 8, 8), dtype=np.uint8)
    mask[2:6, 2:6, 2:6] = 1
    mri_path = _save_nifti(tmp_path / "constant_brain_mri.nii.gz", mri)
    mask_path = _save_nifti(tmp_path / "mask.nii.gz", mask)

    result = MriMaskCompatibilityEngine().validate(
        mri_path=mri_path,
        mask_path=mask_path,
    )

    assert result.compatible is False
    assert any("no usable anatomical intensity range" in error for error in result.errors)
