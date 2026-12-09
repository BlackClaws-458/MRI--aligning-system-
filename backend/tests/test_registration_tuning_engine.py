from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np

from app.engines.registration_tuning_engine import score_transformed_labels_against_ground_truth


def _save_label_image(path: Path, data: np.ndarray) -> Path:
    image = nib.Nifti1Image(data.astype(np.int16), np.eye(4))
    image.set_qform(np.eye(4), code=1)
    image.set_sform(np.eye(4), code=1)
    nib.save(image, str(path))
    return path


def test_score_collapses_derived_labels_to_ma_parent(tmp_path: Path) -> None:
    prediction = np.zeros((3, 3, 3), dtype=np.int16)
    prediction[0, 0, 0] = 1018
    prediction[1, 1, 1] = 2
    truth = np.zeros((3, 3, 3), dtype=np.int16)
    truth[0, 0, 0] = 1
    truth[1, 1, 1] = 2
    mapping_path = tmp_path / "mapping.csv"
    mapping_path.write_text(
        "source_label_id,parent_ma_id,include\n"
        "18,1,yes\n",
        encoding="utf-8",
    )

    summary = score_transformed_labels_against_ground_truth(
        prediction_path=_save_label_image(tmp_path / "prediction.nii.gz", prediction),
        ground_truth_path=_save_label_image(tmp_path / "truth.nii.gz", truth),
        mapping_path=mapping_path,
    )

    assert summary["foreground_dice"] == 1.0
    assert summary["mean_region_dice"] == 1.0
    assert summary["weighted_mean_region_dice"] == 1.0
    assert summary["voxel_accuracy_inside_ground_truth_foreground"] == 1.0
