from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import nibabel as nib
import numpy as np


@dataclass(frozen=True)
class RegionRow:
    region_id: int
    name: str


def sha512(path: Path) -> str:
    digest = hashlib.sha512()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_region_mapping(path: Path) -> dict[int, RegionRow]:
    regions: dict[int, RegionRow] = {0: RegionRow(region_id=0, name="Background")}
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        rows = csv.reader(source)
        header = next(rows, None)
        if header != ["Structure", "right label", "left label"]:
            raise ValueError("Unexpected Dorr mapping header")

        for line_number, row in enumerate(rows, start=2):
            if len(row) != 4:
                raise ValueError(f"Dorr mapping row {line_number} must contain four columns")
            _, structure_name, right_value, left_value = row
            structure_name = structure_name.strip()
            if not structure_name:
                raise ValueError(f"Dorr mapping row {line_number} has no structure name")

            right_id = int(right_value)
            left_id = int(left_value)
            if right_id == left_id:
                _add_region(regions, RegionRow(right_id, structure_name))
            else:
                _add_region(regions, RegionRow(right_id, f"{structure_name} (right)"))
                _add_region(regions, RegionRow(left_id, f"{structure_name} (left)"))

    return regions


def _add_region(regions: dict[int, RegionRow], region: RegionRow) -> None:
    existing = regions.get(region.region_id)
    if existing is not None and existing != region:
        raise ValueError(
            f"Label ID {region.region_id} maps to both '{existing.name}' and '{region.name}'"
        )
    regions[region.region_id] = region


def validate_geometry(average: nib.spatialimages.SpatialImage, labels: nib.spatialimages.SpatialImage) -> None:
    if len(average.shape) != 3 or len(labels.shape) != 3:
        raise ValueError("Dorr average and labels must both be 3D")
    if average.shape != labels.shape:
        raise ValueError("Dorr average and labels have different dimensions")
    if not np.allclose(average.affine, labels.affine, rtol=0.0, atol=1e-8):
        raise ValueError("Dorr average and labels have different affine matrices")
    if not np.allclose(
        average.header.get_zooms()[:3],
        labels.header.get_zooms()[:3],
        rtol=0.0,
        atol=1e-8,
    ):
        raise ValueError("Dorr average and labels have different voxel spacing")


def converted_images(
    average: nib.spatialimages.SpatialImage,
    labels: nib.spatialimages.SpatialImage,
) -> tuple[nib.Nifti1Image, nib.Nifti1Image, set[int]]:
    average_data = np.asarray(average.dataobj, dtype=np.float32)
    label_values = np.asanyarray(labels.dataobj)
    if not np.all(np.isfinite(average_data)) or not np.all(np.isfinite(label_values)):
        raise ValueError("Dorr atlas contains non-finite voxel values")
    if not np.all(label_values == np.rint(label_values)):
        raise ValueError("Dorr annotation contains non-integer label values")

    minimum_label = int(np.min(label_values))
    maximum_label = int(np.max(label_values))
    if minimum_label < 0 or maximum_label > np.iinfo(np.uint16).max:
        raise ValueError("Dorr annotation IDs cannot be represented safely as unsigned integers")
    label_dtype = np.uint8 if maximum_label <= np.iinfo(np.uint8).max else np.uint16
    label_data = np.asarray(label_values, dtype=label_dtype)
    unique_labels = {int(value) for value in np.unique(label_data)}

    affine = np.asarray(average.affine, dtype=np.float64)
    average_nifti = nib.Nifti1Image(average_data, affine)
    labels_nifti = nib.Nifti1Image(label_data, affine)
    for image in (average_nifti, labels_nifti):
        image.header.set_xyzt_units("mm")
        image.set_qform(affine, code=2)
        image.set_sform(affine, code=2)

    return average_nifti, labels_nifti, unique_labels


def write_regions(path: Path, regions: Iterable[RegionRow]) -> None:
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination)
        writer.writerow(["region_id", "name", "acronym", "parent", "color"])
        for region in sorted(regions, key=lambda item: item.region_id):
            writer.writerow([region.region_id, region.name, "", "", ""])


def output_metadata(image: nib.spatialimages.SpatialImage) -> dict[str, object]:
    return {
        "shape": list(image.shape),
        "spacing_mm": [float(value) for value in image.header.get_zooms()[:3]],
        "orientation": list(nib.aff2axcodes(image.affine)),
        "affine": np.asarray(image.affine).tolist(),
        "dtype": str(image.get_data_dtype()),
    }


def prepare_atlas(average_path: Path, labels_path: Path, mapping_path: Path, output_dir: Path) -> None:
    for source_path in (average_path, labels_path, mapping_path):
        if not source_path.is_file():
            raise FileNotFoundError(source_path)

    average = nib.load(str(average_path), mmap=True)
    labels = nib.load(str(labels_path), mmap=True)
    validate_geometry(average, labels)
    regions = load_region_mapping(mapping_path)
    average_nifti, labels_nifti, unique_labels = converted_images(average, labels)

    mapping_labels = set(regions)
    if unique_labels != mapping_labels:
        raise ValueError(
            "Annotation and mapping IDs differ: "
            f"missing={sorted(unique_labels - mapping_labels)}, "
            f"unused={sorted(mapping_labels - unique_labels)}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    average_output = output_dir / "reference_mri.nii.gz"
    labels_output = output_dir / "annotations.nii.gz"
    regions_output = output_dir / "regions.csv"
    manifest_output = output_dir / "manifest.json"

    nib.save(average_nifti, str(average_output))
    nib.save(labels_nifti, str(labels_output))
    write_regions(regions_output, regions.values())

    manifest = {
        "atlas": "Dorr / MIC C57BL/6J adult mouse MRI atlas",
        "source_format": "MINC2",
        "output_format": "NIfTI-1",
        "conversion": {
            "library": "NiBabel",
            "library_version": nib.__version__,
            "intensity_dtype": "float32",
            "label_dtype": str(labels_nifti.get_data_dtype()),
            "interpolation": "none",
            "qform_code": 2,
            "sform_code": 2,
        },
        "source_sha512": {
            "Dorr_2008_average.mnc": sha512(average_path),
            "Dorr_2008_labels.mnc": sha512(labels_path),
            "Dorr_2008_mapping_of_labels.csv": sha512(mapping_path),
        },
        "reference": output_metadata(average_nifti),
        "labels": {
            **output_metadata(labels_nifti),
            "unique_label_count": len(unique_labels),
            "minimum_label": min(unique_labels),
            "maximum_label": max(unique_labels),
        },
        "region_count_including_background": len(regions),
    }
    manifest_output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the original Dorr 2008 atlas for the API.")
    parser.add_argument("average", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("mapping", type=Path)
    parser.add_argument("output_dir", type=Path)
    arguments = parser.parse_args()
    prepare_atlas(arguments.average, arguments.labels, arguments.mapping, arguments.output_dir)


if __name__ == "__main__":
    main()
