from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np


def inspect_volume(path: Path, *, labels: bool) -> dict[str, Any]:
    image = nib.load(str(path), mmap=True)
    data = np.asanyarray(image.dataobj)
    result: dict[str, Any] = {
        "image_class": image.__class__.__name__,
        "shape": list(image.shape),
        "zooms": [float(value) for value in image.header.get_zooms()],
        "dtype": str(image.get_data_dtype()),
        "affine": np.asarray(image.affine).tolist(),
        "orientation": list(nib.aff2axcodes(image.affine)),
        "minimum": float(np.min(data)),
        "maximum": float(np.max(data)),
        "all_finite": bool(np.all(np.isfinite(data))),
    }

    if labels:
        unique_labels = np.unique(data)
        result.update(
            {
                "unique_label_count": int(unique_labels.size),
                "unique_labels": [int(value) for value in unique_labels],
                "all_labels_integral": bool(np.all(unique_labels == np.rint(unique_labels))),
            }
        )

    if hasattr(image, "uncache"):
        image.uncache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect MRI and label atlas volume geometry.")
    parser.add_argument("average", type=Path)
    parser.add_argument("labels", type=Path)
    arguments = parser.parse_args()

    report = {
        "average": inspect_volume(arguments.average, labels=False),
        "labels": inspect_volume(arguments.labels, labels=True),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
