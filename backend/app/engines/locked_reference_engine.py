from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


class LockedReferenceError(Exception):
    """Base error raised when the fixed scientific reference is not usable."""


class LockedReferenceIntegrityError(LockedReferenceError):
    """Raised when a locked file is missing or its fingerprint has changed."""


class LockedReferenceCompatibilityError(LockedReferenceError):
    """Raised when the reference components do not describe one valid atlas."""


@dataclass(frozen=True)
class LockedReferenceResult:
    """Validated identity and content summary for the fixed reference bundle."""

    reference_id: str
    atlas_name: str
    atlas_version: str
    atlas_orientation: str
    citation: str
    source_resolution_um: tuple[float, float, float]
    working_resolution_um: tuple[float, float, float]
    shape: tuple[int, int, int]
    reference_path: str
    annotation_path: str
    hemispheres_path: str
    terminology_path: str
    region_count: int
    annotation_label_count: int
    fingerprint_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "reference_id": self.reference_id,
            "atlas_name": self.atlas_name,
            "atlas_version": self.atlas_version,
            "atlas_orientation": self.atlas_orientation,
            "citation": self.citation,
            "source_resolution_um": list(self.source_resolution_um),
            "working_resolution_um": list(self.working_resolution_um),
            "shape": list(self.shape),
            "reference_path": self.reference_path,
            "annotation_path": self.annotation_path,
            "hemispheres_path": self.hemispheres_path,
            "terminology_path": self.terminology_path,
            "region_count": self.region_count,
            "annotation_label_count": self.annotation_label_count,
            "fingerprint_sha256": self.fingerprint_sha256,
        }


class LockedReferenceEngine:
    """Fail-closed validation for the single atlas used by the new route."""

    REQUIRED_FILE_ROLES = (
        "source_manifest",
        "harmonized_manifest",
        "reference",
        "annotation",
        "hemispheres",
        "terminology",
    )
    REQUIRED_TERMINOLOGY_COLUMNS = {
        "identifier",
        "annotation_value",
        "name",
        "root_identifier_path",
    }

    def __init__(self, *, runtime_root: str | Path, lock_manifest_path: str | Path) -> None:
        self.runtime_root = Path(runtime_root).resolve()
        self.lock_manifest_path = Path(lock_manifest_path).resolve()

    def validate(self) -> LockedReferenceResult:
        lock = self._load_json(self.lock_manifest_path, "reference lock manifest")
        self._require_lock_fields(lock)
        paths, file_hashes = self._validate_locked_files(lock["files"])

        source_manifest = self._load_json(paths["source_manifest"], "source atlas manifest")
        harmonized_manifest = self._load_json(
            paths["harmonized_manifest"], "harmonized atlas manifest"
        )
        self._validate_manifest_identity(lock, source_manifest, harmonized_manifest)

        expected_shape = self._three_ints(lock["shape"], "shape")
        reference = self._load_array(paths["reference"], "reference")
        annotation = self._load_array(paths["annotation"], "annotation")
        hemispheres = self._load_array(paths["hemispheres"], "hemispheres")
        self._validate_arrays(
            reference=reference,
            annotation=annotation,
            hemispheres=hemispheres,
            expected_shape=expected_shape,
        )

        terminology_values, region_count = self._load_terminology(paths["terminology"])
        annotation_values = {
            int(value) for value in np.unique(annotation) if int(value) != 0
        }
        missing_region_ids = sorted(annotation_values - terminology_values)
        if missing_region_ids:
            preview = ", ".join(str(value) for value in missing_region_ids[:10])
            raise LockedReferenceCompatibilityError(
                "Annotation contains IDs absent from the official terminology: " + preview
            )

        expected_region_count = int(lock["expected_region_count"])
        if region_count != expected_region_count:
            raise LockedReferenceCompatibilityError(
                f"Official terminology contains {region_count} regions; "
                f"the lock requires {expected_region_count}"
            )
        minimum_label_count = int(lock["minimum_annotation_label_count"])
        if len(annotation_values) < minimum_label_count:
            raise LockedReferenceCompatibilityError(
                f"Harmonized annotation contains only {len(annotation_values)} nonzero labels; "
                f"at least {minimum_label_count} are required"
            )

        source_resolution = self._three_floats(
            lock["source_resolution_um"], "source_resolution_um"
        )
        working_resolution = self._three_floats(
            lock["working_resolution_um"], "working_resolution_um"
        )
        fingerprint_payload = {
            "reference_id": lock["reference_id"],
            "files": {key: file_hashes[key] for key in sorted(file_hashes)},
        }
        fingerprint = hashlib.sha256(
            json.dumps(fingerprint_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        return LockedReferenceResult(
            reference_id=str(lock["reference_id"]),
            atlas_name=str(lock["atlas_name"]),
            atlas_version=str(lock["atlas_version"]),
            atlas_orientation=str(lock["atlas_orientation"]),
            citation=str(lock["citation"]),
            source_resolution_um=source_resolution,
            working_resolution_um=working_resolution,
            shape=expected_shape,
            reference_path=str(paths["reference"]),
            annotation_path=str(paths["annotation"]),
            hemispheres_path=str(paths["hemispheres"]),
            terminology_path=str(paths["terminology"]),
            region_count=region_count,
            annotation_label_count=len(annotation_values),
            fingerprint_sha256=fingerprint,
        )

    def _load_json(self, path: Path, description: str) -> dict[str, Any]:
        if not path.exists() or not path.is_file():
            raise LockedReferenceIntegrityError(f"{description.capitalize()} does not exist: {path}")
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise LockedReferenceIntegrityError(
                f"{description.capitalize()} is not valid JSON: {path}"
            ) from exc
        if not isinstance(value, dict):
            raise LockedReferenceIntegrityError(
                f"{description.capitalize()} must contain a JSON object"
            )
        return value

    def _require_lock_fields(self, lock: dict[str, Any]) -> None:
        required = {
            "lock_format_version",
            "reference_id",
            "atlas_name",
            "atlas_version",
            "atlas_orientation",
            "citation",
            "source_resolution_um",
            "working_resolution_um",
            "shape",
            "expected_region_count",
            "minimum_annotation_label_count",
            "files",
        }
        missing = sorted(required - set(lock))
        if missing:
            raise LockedReferenceIntegrityError(
                "Reference lock manifest is missing fields: " + ", ".join(missing)
            )
        if lock["lock_format_version"] != 1:
            raise LockedReferenceIntegrityError("Unsupported reference lock format version")
        if not isinstance(lock["files"], dict):
            raise LockedReferenceIntegrityError("Reference lock files must be a JSON object")

    def _validate_locked_files(
        self, records: dict[str, Any]
    ) -> tuple[dict[str, Path], dict[str, str]]:
        missing_roles = sorted(set(self.REQUIRED_FILE_ROLES) - set(records))
        if missing_roles:
            raise LockedReferenceIntegrityError(
                "Reference lock is missing file roles: " + ", ".join(missing_roles)
            )

        paths: dict[str, Path] = {}
        hashes: dict[str, str] = {}
        for role in self.REQUIRED_FILE_ROLES:
            record = records[role]
            if not isinstance(record, dict):
                raise LockedReferenceIntegrityError(f"Locked file record is invalid: {role}")
            relative_path = record.get("path")
            expected_hash = str(record.get("sha256", "")).casefold()
            expected_bytes = record.get("bytes")
            if not isinstance(relative_path, str) or not relative_path.strip():
                raise LockedReferenceIntegrityError(f"Locked file path is missing: {role}")
            if len(expected_hash) != 64 or any(
                character not in "0123456789abcdef" for character in expected_hash
            ):
                raise LockedReferenceIntegrityError(f"Locked SHA-256 is invalid: {role}")
            if not isinstance(expected_bytes, int) or expected_bytes <= 0:
                raise LockedReferenceIntegrityError(f"Locked byte count is invalid: {role}")

            path = self._safe_runtime_path(relative_path)
            if not path.exists() or not path.is_file():
                raise LockedReferenceIntegrityError(f"Locked reference file does not exist: {path}")
            actual_bytes = path.stat().st_size
            if actual_bytes != expected_bytes:
                raise LockedReferenceIntegrityError(
                    f"Locked reference file size changed for {role}: "
                    f"expected {expected_bytes}, found {actual_bytes}"
                )
            actual_hash = self._sha256(path)
            if actual_hash != expected_hash:
                raise LockedReferenceIntegrityError(
                    f"Locked reference file fingerprint changed for {role}: {path}"
                )
            paths[role] = path
            hashes[role] = actual_hash

        return paths, hashes

    def _safe_runtime_path(self, relative_path: str) -> Path:
        raw_path = Path(relative_path)
        if raw_path.is_absolute():
            raise LockedReferenceIntegrityError("Locked reference paths must be relative")
        path = (self.runtime_root / raw_path).resolve()
        try:
            path.relative_to(self.runtime_root)
        except ValueError as exc:
            raise LockedReferenceIntegrityError(
                "Locked reference path escapes the configured runtime root"
            ) from exc
        return path

    def _validate_manifest_identity(
        self,
        lock: dict[str, Any],
        source_manifest: dict[str, Any],
        harmonized_manifest: dict[str, Any],
    ) -> None:
        expected_name = str(lock["atlas_name"])
        expected_version = str(lock["atlas_version"])
        if source_manifest.get("name") != expected_name.removesuffix("_25um"):
            raise LockedReferenceCompatibilityError(
                "Source atlas manifest does not match the locked atlas name"
            )
        if str(source_manifest.get("version")) != expected_version:
            raise LockedReferenceCompatibilityError(
                "Source atlas manifest does not match the locked atlas version"
            )
        if source_manifest.get("orientation") != lock["atlas_orientation"]:
            raise LockedReferenceCompatibilityError(
                "Source atlas orientation does not match the reference lock"
            )
        if source_manifest.get("citation") != lock["citation"]:
            raise LockedReferenceCompatibilityError(
                "Source atlas citation does not match the reference lock"
            )
        if harmonized_manifest.get("atlas_name") != expected_name:
            raise LockedReferenceCompatibilityError(
                "Harmonized atlas manifest does not match the locked atlas name"
            )
        if str(harmonized_manifest.get("atlas_version")) != expected_version:
            raise LockedReferenceCompatibilityError(
                "Harmonized atlas manifest does not match the locked atlas version"
            )
        if harmonized_manifest.get("shape") != list(self._three_ints(lock["shape"], "shape")):
            raise LockedReferenceCompatibilityError(
                "Harmonized atlas shape does not match the reference lock"
            )
        expected_working = self._three_floats(
            lock["working_resolution_um"], "working_resolution_um"
        )
        target_resolution = float(harmonized_manifest.get("target_resolution_um", -1))
        if any(abs(value - target_resolution) > 1e-6 for value in expected_working):
            raise LockedReferenceCompatibilityError(
                "Harmonized atlas resolution does not match the reference lock"
            )

    def _load_array(self, path: Path, description: str) -> np.ndarray:
        try:
            values = np.load(path, mmap_mode="r", allow_pickle=False)
        except (OSError, ValueError) as exc:
            raise LockedReferenceCompatibilityError(
                f"Locked {description} volume is not a valid NumPy array: {path}"
            ) from exc
        if values.ndim != 3:
            raise LockedReferenceCompatibilityError(
                f"Locked {description} volume must be three-dimensional"
            )
        return values

    def _validate_arrays(
        self,
        *,
        reference: np.ndarray,
        annotation: np.ndarray,
        hemispheres: np.ndarray,
        expected_shape: tuple[int, int, int],
    ) -> None:
        for description, values in (
            ("reference", reference),
            ("annotation", annotation),
            ("hemispheres", hemispheres),
        ):
            if tuple(int(value) for value in values.shape) != expected_shape:
                raise LockedReferenceCompatibilityError(
                    f"Locked {description} volume does not match shape {expected_shape}"
                )

        if not np.issubdtype(reference.dtype, np.number) or not bool(np.isfinite(reference).all()):
            raise LockedReferenceCompatibilityError(
                "Locked reference volume must contain only finite numeric values"
            )
        if float(np.max(reference)) <= float(np.min(reference)):
            raise LockedReferenceCompatibilityError("Locked reference volume has no intensity range")
        if not np.issubdtype(annotation.dtype, np.integer):
            raise LockedReferenceCompatibilityError("Locked annotation volume must use integer IDs")
        if not np.any(annotation != 0):
            raise LockedReferenceCompatibilityError("Locked annotation volume contains no labels")
        if not np.issubdtype(hemispheres.dtype, np.integer):
            raise LockedReferenceCompatibilityError("Locked hemisphere volume must use integer IDs")
        hemisphere_values = {int(value) for value in np.unique(hemispheres)}
        if not hemisphere_values.issubset({0, 1, 2}) or not {1, 2}.issubset(hemisphere_values):
            raise LockedReferenceCompatibilityError(
                "Locked hemisphere volume must contain background, left and right identifiers"
            )

    def _load_terminology(self, path: Path) -> tuple[set[int], int]:
        try:
            with path.open("r", encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                fieldnames = set(reader.fieldnames or ())
                missing_columns = sorted(self.REQUIRED_TERMINOLOGY_COLUMNS - fieldnames)
                if missing_columns:
                    raise LockedReferenceCompatibilityError(
                        "Official terminology is missing columns: " + ", ".join(missing_columns)
                    )
                annotation_values: set[int] = set()
                identifiers: set[int] = set()
                row_count = 0
                for row in reader:
                    row_count += 1
                    try:
                        identifier = int(row["identifier"])
                        annotation_value = int(row["annotation_value"])
                    except (TypeError, ValueError) as exc:
                        raise LockedReferenceCompatibilityError(
                            f"Official terminology row {row_count} has a non-integer ID"
                        ) from exc
                    if identifier in identifiers:
                        raise LockedReferenceCompatibilityError(
                            f"Official terminology repeats identifier {identifier}"
                        )
                    if not str(row["name"]).strip():
                        raise LockedReferenceCompatibilityError(
                            f"Official terminology row {row_count} has no region name"
                        )
                    identifiers.add(identifier)
                    annotation_values.add(annotation_value)
        except OSError as exc:
            raise LockedReferenceIntegrityError(
                f"Official terminology cannot be read: {path}"
            ) from exc
        if row_count == 0:
            raise LockedReferenceCompatibilityError("Official terminology is empty")
        return annotation_values, row_count

    def _sha256(self, path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _three_ints(self, value: Any, field: str) -> tuple[int, int, int]:
        if not isinstance(value, list) or len(value) != 3:
            raise LockedReferenceIntegrityError(f"{field} must contain three values")
        try:
            parsed = tuple(int(item) for item in value)
        except (TypeError, ValueError) as exc:
            raise LockedReferenceIntegrityError(f"{field} must contain integers") from exc
        if any(item <= 0 for item in parsed):
            raise LockedReferenceIntegrityError(f"{field} values must be positive")
        return parsed  # type: ignore[return-value]

    def _three_floats(self, value: Any, field: str) -> tuple[float, float, float]:
        if not isinstance(value, list) or len(value) != 3:
            raise LockedReferenceIntegrityError(f"{field} must contain three values")
        try:
            parsed = tuple(float(item) for item in value)
        except (TypeError, ValueError) as exc:
            raise LockedReferenceIntegrityError(f"{field} must contain numbers") from exc
        if any(not np.isfinite(item) or item <= 0 for item in parsed):
            raise LockedReferenceIntegrityError(f"{field} values must be finite and positive")
        return parsed  # type: ignore[return-value]
