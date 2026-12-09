from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


def _header_value(header: Any, key: str) -> Any:
    value = header[key]
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").strip("\x00").strip() or None
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _spatial_data(image: nib.spatialimages.SpatialImage) -> np.ndarray:
    data = np.asarray(image.dataobj)
    while data.ndim > 3:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"Expected at least three dimensions; found shape {image.shape}")
    return np.asarray(data, dtype=np.float64)


def _nonzero_bounds(data: np.ndarray) -> list[list[int]] | None:
    coordinates = np.argwhere(np.isfinite(data) & (data != 0))
    if coordinates.size == 0:
        return None
    minimum = coordinates.min(axis=0)
    maximum = coordinates.max(axis=0)
    return [[int(minimum[index]), int(maximum[index])] for index in range(3)]


def inspect_image(path: Path) -> tuple[dict[str, Any], nib.spatialimages.SpatialImage, np.ndarray]:
    image = nib.load(str(path), mmap=True)
    data = _spatial_data(image)
    finite_values = data[np.isfinite(data)]
    if finite_values.size == 0:
        raise ValueError(f"No finite voxels in {path}")
    nonzero_values = finite_values[finite_values != 0]
    percentile_source = nonzero_values if nonzero_values.size else finite_values
    percentiles = np.percentile(percentile_source, [0, 0.1, 1, 5, 50, 95, 99, 99.9, 100])
    qform, qform_code = image.get_qform(coded=True)
    sform, sform_code = image.get_sform(coded=True)
    voxel_units, time_units = image.header.get_xyzt_units()

    report = {
        "path": str(path),
        "sha256": _sha256(path),
        "file_size_bytes": path.stat().st_size,
        "image_class": image.__class__.__name__,
        "shape": list(image.shape),
        "dtype": str(image.get_data_dtype()),
        "spacing": [float(value) for value in image.header.get_zooms()],
        "units": {"spatial": voxel_units or None, "time": time_units or None},
        "orientation": list(nib.aff2axcodes(image.affine)),
        "affine": np.asarray(image.affine).tolist(),
        "qform_code": int(qform_code),
        "sform_code": int(sform_code),
        "qform": np.asarray(qform).tolist() if qform is not None else None,
        "sform": np.asarray(sform).tolist() if sform is not None else None,
        "intent": list(image.header.get_intent()),
        "header": {
            key: _header_value(image.header, key)
            for key in (
                "descrip",
                "aux_file",
                "slice_code",
                "slice_duration",
                "toffset",
                "cal_min",
                "cal_max",
                "scl_slope",
                "scl_inter",
            )
        },
        "extension_count": len(image.header.extensions),
        "finite_fraction": float(np.isfinite(data).mean()),
        "nonzero_fraction": float(np.count_nonzero(np.isfinite(data) & (data != 0)) / data.size),
        "nonzero_bounds_ijk": _nonzero_bounds(data),
        "percentiles_nonzero": {
            label: float(value)
            for label, value in zip(
                ("0", "0.1", "1", "5", "50", "95", "99", "99.9", "100"),
                percentiles,
            )
        },
        "mean": float(np.mean(finite_values)),
        "standard_deviation": float(np.std(finite_values)),
    }
    return report, image, data


def save_montage(image: nib.spatialimages.SpatialImage, output_path: Path) -> None:
    canonical = nib.as_closest_canonical(image)
    data = _spatial_data(canonical)
    finite_nonzero = data[np.isfinite(data) & (data != 0)]
    display_values = finite_nonzero if finite_nonzero.size else data[np.isfinite(data)]
    low, high = np.percentile(display_values, [1, 99])
    if np.isclose(low, high):
        high = low + 1.0

    indices = tuple(size // 2 for size in data.shape)
    slices = (
        ("Sagittal", data[indices[0], :, :]),
        ("Coronal", data[:, indices[1], :]),
        ("Axial", data[:, :, indices[2]]),
    )
    figure, axes = plt.subplots(1, 3, figsize=(12, 4), facecolor="black")
    for axis, (title, values) in zip(axes, slices):
        axis.imshow(np.rot90(values), cmap="gray", vmin=low, vmax=high, interpolation="nearest")
        axis.set_title(title, color="white")
        axis.axis("off")
    figure.suptitle(output_path.stem, color="white")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, facecolor=figure.get_facecolor(), bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect NIfTI MRI headers, data, and center slices.")
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    arguments = parser.parse_args()
    arguments.output_dir.mkdir(parents=True, exist_ok=True)

    combined_report: dict[str, Any] = {}
    for path in arguments.inputs:
        report, image, _ = inspect_image(path)
        combined_report[path.name] = report
        save_montage(image, arguments.output_dir / f"{path.stem}_montage.png")
        if hasattr(image, "uncache"):
            image.uncache()

    report_path = arguments.output_dir / "inspection.json"
    report_path.write_text(json.dumps(combined_report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(combined_report, indent=2))


if __name__ == "__main__":
    main()
