from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from app.engines.locked_reference_engine import (
    LockedReferenceCompatibilityError,
    LockedReferenceEngine,
    LockedReferenceIntegrityError,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _file_record(path: Path, runtime_root: Path) -> dict[str, object]:
    return {
        "path": path.relative_to(runtime_root).as_posix(),
        "sha256": _sha256(path),
        "bytes": path.stat().st_size,
    }


def _write_json(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def _make_locked_reference(tmp_path: Path) -> tuple[Path, Path, dict[str, object]]:
    runtime_root = tmp_path / "runtime"
    source_manifest_path = runtime_root / "source" / "manifest.json"
    harmonized_manifest_path = runtime_root / "harmonized" / "manifest.json"
    reference_path = runtime_root / "harmonized" / "reference.npy"
    annotation_path = runtime_root / "harmonized" / "annotation.npy"
    hemispheres_path = runtime_root / "harmonized" / "hemispheres.npy"
    terminology_path = runtime_root / "terminology" / "terminology.csv"
    lock_path = tmp_path / "reference_lock.json"

    _write_json(
        source_manifest_path,
        {
            "name": "test_mouse",
            "version": "1.0",
            "orientation": "asr",
            "citation": "Test atlas citation",
        },
    )
    _write_json(
        harmonized_manifest_path,
        {
            "atlas_name": "test_mouse_25um",
            "atlas_version": "1.0",
            "target_resolution_um": 100,
            "shape": [3, 3, 3],
        },
    )
    reference_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(reference_path, np.arange(27, dtype=np.float32).reshape(3, 3, 3))
    annotation = np.zeros((3, 3, 3), dtype=np.uint32)
    annotation[:2] = 1
    annotation[2] = 2
    np.save(annotation_path, annotation)
    hemispheres = np.zeros((3, 3, 3), dtype=np.uint8)
    hemispheres[:, :, :1] = 1
    hemispheres[:, :, 1:] = 2
    np.save(hemispheres_path, hemispheres)

    terminology_path.parent.mkdir(parents=True, exist_ok=True)
    with terminology_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("identifier", "annotation_value", "name", "root_identifier_path"),
        )
        writer.writeheader()
        writer.writerow(
            {
                "identifier": 1,
                "annotation_value": 1,
                "name": "Region one",
                "root_identifier_path": "[1]",
            }
        )
        writer.writerow(
            {
                "identifier": 2,
                "annotation_value": 2,
                "name": "Region two",
                "root_identifier_path": "[1, 2]",
            }
        )

    files = {
        "source_manifest": _file_record(source_manifest_path, runtime_root),
        "harmonized_manifest": _file_record(harmonized_manifest_path, runtime_root),
        "reference": _file_record(reference_path, runtime_root),
        "annotation": _file_record(annotation_path, runtime_root),
        "hemispheres": _file_record(hemispheres_path, runtime_root),
        "terminology": _file_record(terminology_path, runtime_root),
    }
    lock: dict[str, object] = {
        "lock_format_version": 1,
        "reference_id": "test_mouse_25um@1.0-working-100um",
        "atlas_name": "test_mouse_25um",
        "atlas_version": "1.0",
        "atlas_orientation": "asr",
        "citation": "Test atlas citation",
        "source_resolution_um": [25.0, 25.0, 25.0],
        "working_resolution_um": [100.0, 100.0, 100.0],
        "shape": [3, 3, 3],
        "expected_region_count": 2,
        "minimum_annotation_label_count": 2,
        "files": files,
    }
    _write_json(lock_path, lock)
    return runtime_root, lock_path, lock


def test_locked_reference_validates_complete_bundle(tmp_path: Path) -> None:
    runtime_root, lock_path, _ = _make_locked_reference(tmp_path)

    result = LockedReferenceEngine(
        runtime_root=runtime_root,
        lock_manifest_path=lock_path,
    ).validate()

    assert result.reference_id == "test_mouse_25um@1.0-working-100um"
    assert result.shape == (3, 3, 3)
    assert result.region_count == 2
    assert result.annotation_label_count == 2
    assert len(result.fingerprint_sha256) == 64


def test_locked_reference_rejects_changed_file(tmp_path: Path) -> None:
    runtime_root, lock_path, lock = _make_locked_reference(tmp_path)
    reference_record = lock["files"]["reference"]
    reference_path = runtime_root / reference_record["path"]
    np.save(reference_path, np.arange(27, dtype=np.float32).reshape(3, 3, 3) + 1)

    with pytest.raises(LockedReferenceIntegrityError, match="fingerprint changed"):
        LockedReferenceEngine(
            runtime_root=runtime_root,
            lock_manifest_path=lock_path,
        ).validate()


def test_locked_reference_rejects_annotation_id_without_region(tmp_path: Path) -> None:
    runtime_root, lock_path, lock = _make_locked_reference(tmp_path)
    annotation_record = lock["files"]["annotation"]
    annotation_path = runtime_root / annotation_record["path"]
    annotation = np.load(annotation_path, allow_pickle=False)
    annotation[0, 0, 0] = 3
    np.save(annotation_path, annotation)
    annotation_record["sha256"] = _sha256(annotation_path)
    annotation_record["bytes"] = annotation_path.stat().st_size
    _write_json(lock_path, lock)

    with pytest.raises(
        LockedReferenceCompatibilityError,
        match="Annotation contains IDs absent",
    ):
        LockedReferenceEngine(
            runtime_root=runtime_root,
            lock_manifest_path=lock_path,
        ).validate()


def test_locked_reference_rejects_manifest_identity_mismatch(tmp_path: Path) -> None:
    runtime_root, lock_path, lock = _make_locked_reference(tmp_path)
    source_record = lock["files"]["source_manifest"]
    source_path = runtime_root / source_record["path"]
    source_manifest = json.loads(source_path.read_text(encoding="utf-8"))
    source_manifest["orientation"] = "pir"
    _write_json(source_path, source_manifest)
    source_record["sha256"] = _sha256(source_path)
    source_record["bytes"] = source_path.stat().st_size
    _write_json(lock_path, lock)

    with pytest.raises(
        LockedReferenceCompatibilityError,
        match="orientation does not match",
    ):
        LockedReferenceEngine(
            runtime_root=runtime_root,
            lock_manifest_path=lock_path,
        ).validate()
