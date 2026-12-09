from __future__ import annotations

import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from app.engines.extended_reference_engine import MaAnchoredExtendedReferenceBuilder


def _write_image(path: Path, data: np.ndarray, *, is_label: bool = False) -> None:
    affine = np.eye(4, dtype=np.float64)
    affine[0, 0] = 0.1
    affine[1, 1] = 0.1
    affine[2, 2] = 0.1
    image = nib.Nifti1Image(data.astype(np.uint16 if is_label else np.float32), affine)
    image.set_qform(affine, code=1)
    image.set_sform(affine, code=1)
    image.header.set_xyzt_units("mm")
    nib.save(image, str(path))


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def test_create_derived_outputs_clips_detailed_labels_to_ma_parent(tmp_path: Path) -> None:
    ma_reference = tmp_path / "ma_reference.nii.gz"
    ma_labels = tmp_path / "ma_labels.nii.gz"
    detailed_labels = tmp_path / "detailed_in_ma.nii.gz"
    ma_regions = tmp_path / "ma_regions.csv"
    mapping = tmp_path / "mapping.csv"
    output_dir = tmp_path / "extended"

    reference_data = np.ones((3, 3, 3), dtype=np.float32)
    ma_label_data = np.zeros((3, 3, 3), dtype=np.uint16)
    ma_label_data[0:2, :, :] = 1
    ma_label_data[2, :, :] = 14
    detailed_data = np.zeros((3, 3, 3), dtype=np.uint16)
    detailed_data[0, 0, 0] = 18
    detailed_data[2, 0, 0] = 18
    detailed_data[2, 1, 0] = 1

    _write_image(ma_reference, reference_data)
    _write_image(ma_labels, ma_label_data, is_label=True)
    _write_image(detailed_labels, detailed_data, is_label=True)
    _write_csv(
        ma_regions,
        [
            {"region_id": 0, "name": "Background", "acronym": "", "parent": "", "color": ""},
            {"region_id": 1, "name": "Hippocampus", "acronym": "", "parent": "", "color": ""},
            {"region_id": 14, "name": "Cortex", "acronym": "", "parent": "", "color": ""},
        ],
    )
    _write_csv(
        mapping,
        [
            {
                "source_label_id": 18,
                "source_name": "GM_CA1",
                "parent_ma_id": 1,
                "parent_ma_name": "Hippocampus",
                "include": "yes",
                "notes": "",
            },
            {
                "source_label_id": 1,
                "source_name": "GM_Frontal_pole",
                "parent_ma_id": 14,
                "parent_ma_name": "Cortex",
                "include": "yes",
                "notes": "",
            },
        ],
    )

    result = MaAnchoredExtendedReferenceBuilder().create_derived_outputs(
        ma_reference_mri_path=ma_reference,
        ma_labels_path=ma_labels,
        detailed_labels_in_ma_path=detailed_labels,
        ma_regions_csv_path=ma_regions,
        parent_mapping_csv_path=mapping,
        output_dir=output_dir,
        minimum_kept_voxels=1,
    )

    derived = np.asanyarray(nib.load(result.derived_subregions_path).dataobj).astype(np.uint16)
    combined = np.asanyarray(nib.load(result.extended_labels_path).dataobj).astype(np.uint16)
    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    region_rows = list(csv.DictReader(Path(result.regions_csv_path).open("r", encoding="utf-8")))

    assert derived[0, 0, 0] == 1018
    assert derived[2, 0, 0] == 0
    assert derived[2, 1, 0] == 1001
    assert combined[0, 0, 0] == 1018
    assert combined[2, 0, 0] == 14
    assert combined[2, 1, 0] == 1001
    assert manifest["included_detailed_region_count"] == 2
    assert manifest["present_derived_region_count"] == 2
    assert manifest["label_quality"][0]["discarded_by_parent_clip_voxels"] == 1
    assert {row["region_id"] for row in region_rows} == {"0", "1", "14", "1001", "1018"}
