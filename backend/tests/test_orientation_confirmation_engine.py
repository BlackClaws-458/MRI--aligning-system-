from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from app.engines.orientation_confirmation_engine import (
    OrientationConfirmationEngine,
    OrientationConfirmationError,
)


def save_pair(
    tmp_path: Path,
    *,
    affine: np.ndarray,
    shape: tuple[int, int, int] = (24, 20, 16),
) -> tuple[Path, Path]:
    grid = np.indices(shape, dtype=np.float32)
    center = (np.asarray(shape, dtype=np.float32) - 1.0)[:, None, None, None] / 2.0
    radius = np.asarray(shape, dtype=np.float32)[:, None, None, None] / 3.2
    mask = np.sum(((grid - center) / radius) ** 2, axis=0) <= 1.0
    mri = np.zeros(shape, dtype=np.float32)
    mri[mask] = 20.0 + grid[0][mask] + 2.0 * grid[1][mask] + 3.0 * grid[2][mask]
    mri_path = tmp_path / "mri.nii.gz"
    mask_path = tmp_path / "mask.nii.gz"
    nib.save(nib.Nifti1Image(mri, affine), mri_path)
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), affine), mask_path)
    return mri_path, mask_path


def test_orientation_proposal_reports_canonical_ras_geometry(tmp_path: Path) -> None:
    affine = np.asarray(
        [
            [0.0, 0.0, 0.3, 0.0],
            [0.1, 0.0, 0.0, 0.0],
            [0.0, 0.2, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    mri_path, mask_path = save_pair(
        tmp_path,
        affine=affine,
        shape=(24, 20, 16),
    )

    proposal = OrientationConfirmationEngine().create_proposal(
        mri_path=mri_path,
        mask_path=mask_path,
    )

    assert proposal.detected_axis_codes == ("A", "S", "R")
    assert proposal.canonical_axis_codes == ("R", "A", "S")
    assert proposal.canonical_dimensions == (16, 24, 20)
    assert proposal.canonical_spacing_mm == pytest.approx((0.3, 0.1, 0.2))
    assert proposal.reorientation_required is True
    assert len(proposal.signature) == 64


def test_orientation_engine_renders_all_three_signed_previews(tmp_path: Path) -> None:
    mri_path, mask_path = save_pair(tmp_path, affine=np.eye(4, dtype=np.float64))
    engine = OrientationConfirmationEngine(maximum_preview_axis=64)
    proposal = engine.create_proposal(mri_path=mri_path, mask_path=mask_path)

    for plane in engine.PLANES:
        rendered = engine.render_preview(
            mri_path=mri_path,
            mask_path=mask_path,
            plane=plane,
            expected_signature=proposal.signature,
        )
        assert rendered.plane == plane
        assert rendered.png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(rendered.png_bytes) > 1000

    with pytest.raises(OrientationConfirmationError, match="changed"):
        engine.render_preview(
            mri_path=mri_path,
            mask_path=mask_path,
            plane="axial",
            expected_signature="0" * 64,
        )
