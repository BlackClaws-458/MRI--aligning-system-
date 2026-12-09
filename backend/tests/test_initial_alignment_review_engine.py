from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from app.engines.initial_alignment_review_engine import (
    InitialAlignmentReviewEngine,
    InitialAlignmentReviewError,
)
from app.engines.locked_reference_engine import LockedReferenceResult


def _save_nifti(path: Path, values: np.ndarray) -> str:
    image = nib.Nifti1Image(values, np.diag([0.1, 0.1, 0.1, 1.0]))
    nib.save(image, path)
    return str(path)


def _locked_reference(tmp_path: Path) -> LockedReferenceResult:
    reference_path = tmp_path / "reference.nii.gz"
    annotation_path = tmp_path / "annotation.npy"
    hemispheres_path = tmp_path / "hemispheres.npy"
    terminology_path = tmp_path / "terminology.csv"
    _save_nifti(reference_path, np.ones((16, 14, 12), dtype=np.float32))
    np.save(annotation_path, np.ones((16, 14, 12), dtype=np.uint16))
    np.save(hemispheres_path, np.ones((16, 14, 12), dtype=np.uint8))
    terminology_path.write_text(
        "identifier,annotation_value,name,root_identifier_path\n",
        encoding="utf-8",
    )
    return LockedReferenceResult(
        reference_id="test@1",
        atlas_name="test_mouse_100um",
        atlas_version="1",
        atlas_orientation="lpi",
        citation="Test reference",
        source_resolution_um=(100.0, 100.0, 100.0),
        working_resolution_um=(100.0, 100.0, 100.0),
        shape=(16, 14, 12),
        reference_path=str(reference_path),
        annotation_path=str(annotation_path),
        hemispheres_path=str(hemispheres_path),
        terminology_path=str(terminology_path),
        region_count=1,
        annotation_label_count=1,
        fingerprint_sha256="f" * 64,
    )


def _engine(tmp_path: Path) -> InitialAlignmentReviewEngine:
    python_path = tmp_path / "runtime" / "python.exe"
    python_path.parent.mkdir()
    python_path.write_bytes(b"runtime")
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "bg_config.conf").write_text("[default_dirs]\n", encoding="utf-8")
    runner = tmp_path / "runner.py"
    runner.write_text("pass\n", encoding="utf-8")
    return InitialAlignmentReviewEngine(
        results_root=tmp_path / "results",
        brainreg_python_executable=python_path,
        brainglobe_config_dir=config_dir,
        atlas_cache_root=tmp_path / "cache",
        locked_reference=_locked_reference(tmp_path),
        runner_script=runner,
    )


def test_initial_alignment_preview_renders_signed_three_plane_evidence(tmp_path: Path) -> None:
    engine = _engine(tmp_path)
    output_directory = (
        tmp_path / "results" / "case_case123" / "initial_alignment" / "signed"
    )
    output_directory.mkdir(parents=True)
    shape = (16, 14, 12)
    subject_mask = np.zeros(shape, dtype=np.uint8)
    subject_mask[2:14, 2:12, 2:10] = 1
    atlas_mask = np.zeros(shape, dtype=np.uint8)
    atlas_mask[3:13, 2:12, 2:10] = 1
    subject = np.zeros(shape, dtype=np.float32)
    atlas = np.zeros(shape, dtype=np.float32)
    subject[subject_mask != 0] = np.linspace(1, 100, int(subject_mask.sum()))
    atlas[atlas_mask != 0] = np.linspace(100, 1, int(atlas_mask.sum()))
    candidate = {
        "name": "masked_cog_rigid",
        "subject_mri_path": _save_nifti(
            output_directory / "subject.nii.gz", subject
        ),
        "subject_mask_path": _save_nifti(
            output_directory / "subject_mask.nii.gz", subject_mask
        ),
        "registered_atlas_path": _save_nifti(
            output_directory / "atlas.nii.gz", atlas
        ),
        "transformed_atlas_mask_path": _save_nifti(
            output_directory / "atlas_mask.nii.gz", atlas_mask
        ),
    }
    record = {
        "run_signature": "a" * 64,
        "output_directory": str(output_directory),
        "candidates": [candidate],
    }

    for plane in engine.PLANES:
        rendered = engine.render_preview(
            alignment_record=record,
            candidate_name="masked_cog_rigid",
            plane=plane,
            expected_signature="a" * 64,
        )
        assert rendered.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(rendered) > 1000

    with pytest.raises(InitialAlignmentReviewError, match="stale"):
        engine.render_preview(
            alignment_record=record,
            candidate_name="masked_cog_rigid",
            plane="axial",
            expected_signature="b" * 64,
        )


def test_initial_alignment_signature_changes_when_input_changes(tmp_path: Path) -> None:
    engine = _engine(tmp_path)
    mri_path = tmp_path / "mri.nii.gz"
    mask_path = tmp_path / "mask.nii.gz"
    _save_nifti(mri_path, np.ones((8, 8, 8), dtype=np.float32))
    _save_nifti(mask_path, np.ones((8, 8, 8), dtype=np.uint8))

    first = engine.create_run_signature(
        mri_path=mri_path,
        mask_path=mask_path,
        orientation_signature="o" * 64,
    )
    _save_nifti(mask_path, np.pad(np.ones((6, 6, 6), dtype=np.uint8), 1))
    second = engine.create_run_signature(
        mri_path=mri_path,
        mask_path=mask_path,
        orientation_signature="o" * 64,
    )

    assert first != second


def test_interrupted_initial_alignment_uses_new_retry_folder(tmp_path: Path) -> None:
    engine = _engine(tmp_path)
    signature = "a" * 64
    alignment_root = tmp_path / "results" / "case_case123" / "initial_alignment"
    interrupted = alignment_root / signature[:16]
    interrupted.mkdir(parents=True)
    (interrupted / "partial.log").write_text("preserve me", encoding="utf-8")

    retry_directory, cached = engine._select_attempt_directory(
        alignment_root=alignment_root,
        run_signature=signature,
    )

    assert retry_directory.name == f"{signature[:16]}-retry1"
    assert cached is None
    assert (interrupted / "partial.log").read_text(encoding="utf-8") == "preserve me"
