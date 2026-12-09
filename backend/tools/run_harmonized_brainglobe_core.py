from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from argparse import Namespace
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import brainglobe_space as bg
import dask.array as da
import nibabel as nib
import ngff_zarr as nz
import numpy as np
import pandas as pd
from brainglobe_atlasapi import BrainGlobeAtlas
from brainglobe_atlasapi.descriptors import (
    V3_ANNOTATION_NAME,
    V3_TEMPLATE_NAME,
    remote_url_s3,
)
from brainglobe_utils.image.scale import scale_and_convert_to_16_bits
from brainglobe_utils.IO.image.load import load_any
from brainglobe_utils.IO.image.save import to_tiff
from brainglobe_utils.general.system import get_num_processes
from brainreg.core.backend.niftyreg.parameters import RegistrationParams
from brainreg.core.backend.niftyreg.paths import NiftyRegPaths
from brainreg.core.backend.niftyreg.registration import BrainRegistration
from brainreg.core.backend.niftyreg.utils import save_nii
from brainreg.core.paths import Paths
from brainreg.core.utils.boundaries import boundaries
from brainreg.core.utils.volume import calculate_volumes
from skimage.transform import resize


BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.engines.registration_harmonization_engine import (  # noqa: E402
    AdaptiveSimilarityDecision,
    AffineCandidateAssessment,
    AffineGeometryMetrics,
    AffineSelectionDecision,
    MaskOverlapMetrics,
    NiftyRegDeformableConstraintSpec,
    NiftyRegSimilaritySpec,
    RegistrationHarmonizationEngine,
    RegistrationUncertaintyAssessment,
    ResolutionAwareDeformationSpec,
)


CACHE_FORMAT_VERSION = 1


@dataclass
class HarmonizedAtlas:
    atlas_name: str
    resolution: tuple[float, float, float]
    metadata: dict[str, Any]
    reference: np.ndarray
    annotation: np.ndarray
    hemispheres: np.ndarray
    lookup_df: Any
    left_hemisphere_value: int = 1
    right_hemisphere_value: int = 2


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the official BrainGlobe NiftyReg core with a harmonized atlas grid"
    )
    parser.add_argument("target_brain", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument(
        "--brain-mask",
        type=Path,
        required=True,
        help="User-provided brain mask on the target MRI grid",
    )
    parser.add_argument("--atlas", required=True)
    parser.add_argument("--orientation", required=True)
    parser.add_argument("--atlas-orientation", default="asr")
    parser.add_argument("--working-resolution-um", type=int, required=True)
    parser.add_argument(
        "--native-sampling-um",
        type=float,
        nargs=3,
        metavar=("AXIS_0", "AXIS_1", "AXIS_2"),
        help=(
            "Effective native sampling along the prepared subject axes. This remains "
            "native-resolution evidence even after isotropic resampling."
        ),
    )
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--pre-processing", dest="preprocessing", default="default")
    parser.add_argument("--affine-n-steps", type=int, default=6)
    parser.add_argument("--affine-use-n-steps", type=int, default=5)
    parser.add_argument("--freeform-n-steps", type=int, default=6)
    parser.add_argument("--freeform-use-n-steps", type=int, default=4)
    parser.add_argument("--bending-energy-weight", type=float, default=0.95)
    parser.add_argument("--grid-spacing", type=float, default=-10.0)
    parser.add_argument("--smoothing-sigma-reference", type=float, default=-1.0)
    parser.add_argument("--smoothing-sigma-floating", type=float, default=-1.0)
    parser.add_argument("--histogram-n-bins-floating", type=int, default=128)
    parser.add_argument("--histogram-n-bins-reference", type=int, default=128)
    parser.add_argument("--mask-distance-weight", type=float, default=0.0)
    parser.add_argument("--mask-distance-clip-mm", type=float, default=2.0)
    parser.add_argument("--deformable-mask-margin-mm", type=float, default=4.0)
    parser.add_argument("--n-free-cpus", type=int, default=2)
    parser.add_argument(
        "--stop-after-affine",
        action="store_true",
        help="Stop after masked affine QC so a user can review the initialization",
    )
    parser.add_argument(
        "--locked-cache-only",
        action="store_true",
        help=(
            "Load the already-validated harmonized atlas cache directly instead of "
            "reopening the BrainGlobe catalog. Intended for a locked-reference run."
        ),
    )
    parser.add_argument(
        "--approved-initial-alignment-report",
        type=Path,
        help="Signed affine-review report containing the user-approved initialization",
    )
    parser.add_argument(
        "--approved-affine-candidate",
        help="Exact QC-approved affine candidate selected by the user",
    )
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def _dataset_paths(
    atlas: BrainGlobeAtlas,
    *,
    metadata_key: str,
    zarr_name: str,
    pyramid_level: int,
) -> tuple[Path, str]:
    location = atlas.metadata[metadata_key]["location"][1:]
    zarr_path = atlas.root_dir / location / zarr_name
    multiscale = nz.from_ngff_zarr(zarr_path)
    dataset_path = multiscale.metadata.datasets[pyramid_level].path
    local_path = zarr_path / dataset_path
    remote_path = remote_url_s3.format(f"{location}/{zarr_name}/{dataset_path}/")
    return local_path, remote_path


def _ensure_complete_source_data(atlas: BrainGlobeAtlas) -> None:
    datasets = (
        _dataset_paths(
            atlas,
            metadata_key="template",
            zarr_name=V3_TEMPLATE_NAME,
            pyramid_level=atlas._template_pyramid_level,
        ),
        _dataset_paths(
            atlas,
            metadata_key="annotation_set",
            zarr_name=V3_ANNOTATION_NAME,
            pyramid_level=atlas._annotation_pyramid_level,
        ),
    )
    for local_path, remote_path in datasets:
        local_path.mkdir(parents=True, exist_ok=True)
        atlas.fs.get(remote_path, local_path, recursive=True)


def _target_shape(
    source_shape: tuple[int, int, int],
    source_resolution: tuple[float, float, float],
    target_resolution_um: float,
) -> tuple[int, int, int]:
    return tuple(
        max(1, int(round(size * resolution / target_resolution_um)))
        for size, resolution in zip(source_shape, source_resolution)
    )


def _anti_aliased_downsample(
    values: da.Array,
    *,
    source_resolution: tuple[float, float, float],
    target_resolution_um: float,
    target_shape: tuple[int, int, int],
) -> np.ndarray:
    factors = tuple(
        max(1, int(np.floor(target_resolution_um / resolution)))
        for resolution in source_resolution
    )
    padding = tuple((0, (-size) % factor) for size, factor in zip(values.shape, factors))
    padded = da.pad(values.astype(np.float32), padding, mode="edge")
    coarsened = da.coarsen(
        np.mean,
        padded,
        {axis: factor for axis, factor in enumerate(factors)},
        trim_excess=True,
        dtype=np.float32,
    ).compute()
    if tuple(coarsened.shape) != target_shape:
        coarsened = resize(
            coarsened,
            target_shape,
            order=1,
            mode="edge",
            anti_aliasing=True,
            preserve_range=True,
        )
    return np.asarray(coarsened, dtype=np.float32)


def _nearest_resample(values: da.Array, target_shape: tuple[int, int, int]) -> np.ndarray:
    sampled = values
    for axis, output_size in enumerate(target_shape):
        source_size = int(sampled.shape[axis])
        coordinates = (
            (np.arange(output_size, dtype=np.float64) + 0.5) * source_size / output_size - 0.5
        )
        indices = np.clip(np.rint(coordinates).astype(np.int64), 0, source_size - 1)
        sampled = da.take(sampled, indices, axis=axis)
    return np.asarray(sampled.compute())


def _write_array(path: Path, values: np.ndarray) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("wb") as stream:
        np.save(stream, values, allow_pickle=False)
    temporary_path.replace(path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _review_artifact(
    candidate: dict[str, Any],
    *,
    key: str,
    evidence_root: Path,
) -> Path:
    path = Path(str(candidate.get(key) or "")).resolve()
    try:
        path.relative_to(evidence_root)
    except ValueError as exc:
        raise ValueError(f"Approved affine artifact escapes its evidence folder: {key}") from exc
    if not path.is_file():
        raise FileNotFoundError(f"Approved affine artifact is missing: {key}")
    fingerprints = candidate.get("artifact_sha256")
    if not isinstance(fingerprints, dict):
        raise ValueError("Approved affine candidate has no artifact fingerprints")
    expected = str(fingerprints.get(key) or "").casefold()
    if len(expected) != 64 or _sha256_file(path) != expected:
        raise ValueError(f"Approved affine artifact fingerprint changed: {key}")
    return path


def _approved_affine_context(
    *,
    report_path: Path,
    candidate_name: str,
) -> tuple[str, AffineSelectionDecision, dict[str, dict[str, Path]], dict[str, Any]]:
    resolved_report = report_path.resolve()
    if not resolved_report.is_file():
        raise FileNotFoundError(
            f"Approved initial-alignment report is unavailable: {resolved_report}"
        )
    report = json.loads(resolved_report.read_text(encoding="utf-8"))
    if report.get("status") != "awaiting_user_initial_alignment_review":
        raise ValueError("Approved initial-alignment report is not reviewable evidence")
    review_candidates = report.get("review_candidates")
    if not isinstance(review_candidates, list):
        raise ValueError("Approved initial-alignment report contains no candidates")
    candidate = next(
        (
            item
            for item in review_candidates
            if isinstance(item, dict) and item.get("name") == candidate_name
        ),
        None,
    )
    if candidate is None or candidate.get("accepted") is not True:
        raise ValueError("Selected affine candidate was not approved by scientific QC")
    orientation_report = report.get("orientation_verification")
    if not isinstance(orientation_report, dict):
        raise ValueError("Approved initial-alignment orientation evidence is missing")
    selected_orientation = str(
        orientation_report.get("selected_orientation") or ""
    ).casefold()
    if not selected_orientation:
        raise ValueError("Approved initial-alignment report has no selected orientation")

    overlap = candidate.get("overlap")
    geometry = candidate.get("geometry")
    if not isinstance(overlap, dict) or not isinstance(geometry, dict):
        raise ValueError("Approved affine candidate metrics are incomplete")
    assessment = AffineCandidateAssessment(
        name=candidate_name,
        accepted=True,
        score=float(candidate["score"]),
        overlap=MaskOverlapMetrics(
            intersection_voxels=int(overlap["intersection_voxels"]),
            subject_voxels=int(overlap["subject_voxels"]),
            atlas_voxels=int(overlap["atlas_voxels"]),
            dice=float(overlap["dice"]),
            jaccard=float(overlap["jaccard"]),
            precision=float(overlap["precision"]),
            recall=float(overlap["recall"]),
            atlas_to_subject_volume_ratio=float(
                overlap["atlas_to_subject_volume_ratio"]
            ),
        ),
        geometry=AffineGeometryMetrics(
            determinant=float(geometry["determinant"]),
            singular_values=tuple(
                float(value) for value in geometry["singular_values"]
            ),
            condition_number=float(geometry["condition_number"]),
            contains_reflection=bool(geometry["contains_reflection"]),
        ),
        rejection_reasons=(),
    )
    evidence_root = resolved_report.parent
    files = {
        "affine": _review_artifact(
            candidate, key="affine_path", evidence_root=evidence_root
        ),
        "image": _review_artifact(
            candidate, key="registered_atlas_path", evidence_root=evidence_root
        ),
        "mask": _review_artifact(
            candidate,
            key="transformed_atlas_mask_path",
            evidence_root=evidence_root,
        ),
    }
    decision = AffineSelectionDecision(
        accepted=True,
        selected_candidate_name=candidate_name,
        candidates=(assessment,),
        reasons=("Affine initialization was explicitly approved by the user.",),
    )
    return selected_orientation, decision, {candidate_name: files}, orientation_report


def _load_cached_atlas(
    source_atlas: BrainGlobeAtlas,
    *,
    target_resolution_um: int,
    cache_root: Path,
) -> HarmonizedAtlas:
    cache_directory = cache_root / f"{source_atlas.atlas_name}_{target_resolution_um}um"
    manifest_path = cache_directory / "manifest.json"
    reference_path = cache_directory / "reference.npy"
    annotation_path = cache_directory / "annotation.npy"
    hemispheres_path = cache_directory / "hemispheres.npy"
    expected = {
        "cache_format_version": CACHE_FORMAT_VERSION,
        "atlas_name": source_atlas.atlas_name,
        "atlas_version": source_atlas.metadata.get("version"),
        "source_resolution_um": [float(value) for value in source_atlas.resolution],
        "target_resolution_um": int(target_resolution_um),
    }
    if manifest_path.exists() and all(
        path.exists() for path in (reference_path, annotation_path, hemispheres_path)
    ):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if all(manifest.get(key) == value for key, value in expected.items()):
            return _atlas_from_arrays(
                source_atlas,
                target_resolution_um=target_resolution_um,
                reference=np.load(reference_path, allow_pickle=False),
                annotation=np.load(annotation_path, allow_pickle=False),
                hemispheres=np.load(hemispheres_path, allow_pickle=False),
            )

    cache_directory.mkdir(parents=True, exist_ok=True)
    _ensure_complete_source_data(source_atlas)
    target_shape = _target_shape(
        tuple(int(value) for value in source_atlas.shape),
        tuple(float(value) for value in source_atlas.resolution),
        float(target_resolution_um),
    )
    reference = _anti_aliased_downsample(
        source_atlas.template,
        source_resolution=tuple(float(value) for value in source_atlas.resolution),
        target_resolution_um=float(target_resolution_um),
        target_shape=target_shape,
    )
    annotation = _nearest_resample(source_atlas.annotation, target_shape).astype(
        np.uint32, copy=False
    )
    hemispheres = _nearest_resample(source_atlas.hemispheres, target_shape).astype(
        np.uint8, copy=False
    )
    _write_array(reference_path, reference)
    _write_array(annotation_path, annotation)
    _write_array(hemispheres_path, hemispheres)
    manifest = {
        **expected,
        "shape": list(target_shape),
        "intensity_interpolation": "block_mean_then_linear_with_anti_aliasing",
        "label_interpolation": "nearest_neighbor",
        "source_citation": source_atlas.metadata.get("citation"),
    }
    temporary_manifest = manifest_path.with_suffix(".json.tmp")
    temporary_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temporary_manifest.replace(manifest_path)
    return _atlas_from_arrays(
        source_atlas,
        target_resolution_um=target_resolution_um,
        reference=reference,
        annotation=annotation,
        hemispheres=hemispheres,
    )


def _load_locked_cached_atlas(
    *,
    atlas_name: str,
    target_resolution_um: int,
    cache_root: Path,
    atlas_orientation: str,
) -> HarmonizedAtlas:
    cache_directory = cache_root / f"{atlas_name}_{target_resolution_um}um"
    manifest_path = cache_directory / "manifest.json"
    reference_path = cache_directory / "reference.npy"
    annotation_path = cache_directory / "annotation.npy"
    hemispheres_path = cache_directory / "hemispheres.npy"
    required_paths = (
        manifest_path,
        reference_path,
        annotation_path,
        hemispheres_path,
    )
    missing = [str(path) for path in required_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Locked harmonized atlas cache is incomplete: " + ", ".join(missing)
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {
        "cache_format_version": CACHE_FORMAT_VERSION,
        "atlas_name": atlas_name,
        "target_resolution_um": int(target_resolution_um),
    }
    mismatches = {
        key: {"expected": value, "found": manifest.get(key)}
        for key, value in expected.items()
        if manifest.get(key) != value
    }
    if mismatches:
        raise ValueError(
            "Locked harmonized atlas manifest does not match the requested reference: "
            + json.dumps(mismatches, sort_keys=True)
        )
    reference = np.load(reference_path, allow_pickle=False)
    annotation = np.load(annotation_path, allow_pickle=False)
    hemispheres = np.load(hemispheres_path, allow_pickle=False)
    if reference.shape != annotation.shape or reference.shape != hemispheres.shape:
        raise ValueError("Locked harmonized atlas arrays do not share one grid")
    manifest_shape = tuple(int(value) for value in manifest.get("shape", ()))
    if manifest_shape != reference.shape:
        raise ValueError("Locked harmonized atlas shape does not match its manifest")
    atlas_data_root = cache_root.parent / "data" / "brainglobe-atlasapi"
    atlas_version = str(manifest.get("atlas_version") or "").strip()
    source_manifest_path = (
        atlas_data_root
        / "atlases"
        / atlas_name
        / atlas_version.replace(".", "_")
        / "manifest.json"
    )
    if not source_manifest_path.is_file():
        raise FileNotFoundError(
            f"Locked source-atlas manifest is missing: {source_manifest_path}"
        )
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    terminology = source_manifest.get("terminology")
    if not isinstance(terminology, dict) or not terminology.get("location"):
        raise ValueError("Locked source-atlas manifest has no terminology location")
    terminology_path = (
        atlas_data_root
        / str(terminology["location"]).lstrip("/\\")
        / "terminology.csv"
    )
    if not terminology_path.is_file():
        raise FileNotFoundError(
            f"Locked atlas terminology is missing: {terminology_path}"
        )
    terminology_df = pd.read_csv(terminology_path)
    required_columns = {"annotation_value", "name"}
    if not required_columns <= set(terminology_df.columns):
        raise ValueError(
            "Locked atlas terminology must contain annotation_value and name"
        )
    lookup_df = terminology_df.loc[:, ["annotation_value", "name"]].rename(
        columns={"annotation_value": "id"}
    )
    lookup_df["id"] = pd.to_numeric(lookup_df["id"], errors="raise").astype(
        np.int64
    )
    lookup_df = lookup_df.drop_duplicates(subset="id", keep="first")
    return HarmonizedAtlas(
        atlas_name=atlas_name,
        resolution=(float(target_resolution_um),) * 3,
        metadata={
            **manifest,
            "orientation": atlas_orientation,
            "resolution": [float(target_resolution_um)] * 3,
        },
        reference=np.asarray(reference, dtype=np.float32),
        annotation=np.asarray(annotation, dtype=np.uint32),
        hemispheres=np.asarray(hemispheres, dtype=np.uint8),
        lookup_df=lookup_df,
    )


def _atlas_from_arrays(
    source_atlas: BrainGlobeAtlas,
    *,
    target_resolution_um: int,
    reference: np.ndarray,
    annotation: np.ndarray,
    hemispheres: np.ndarray,
) -> HarmonizedAtlas:
    if reference.shape != annotation.shape or reference.shape != hemispheres.shape:
        raise ValueError("Harmonized atlas arrays do not share one grid")
    metadata = dict(source_atlas.metadata)
    metadata["resolution"] = [float(target_resolution_um)] * 3
    metadata["shape"] = list(reference.shape)
    return HarmonizedAtlas(
        atlas_name=source_atlas.atlas_name,
        resolution=(float(target_resolution_um),) * 3,
        metadata=metadata,
        reference=np.asarray(reference, dtype=np.float32),
        annotation=np.asarray(annotation, dtype=np.uint32),
        hemispheres=np.asarray(hemispheres, dtype=np.uint8),
        lookup_df=source_atlas.lookup_df,
        left_hemisphere_value=source_atlas.left_hemisphere_value,
        right_hemisphere_value=source_atlas.right_hemisphere_value,
    )


def _load_3d(path: Path) -> np.ndarray:
    values = np.asarray(load_any(path))
    while values.ndim > 3:
        values = values[..., 0]
    if values.ndim != 3:
        raise ValueError(f"Expected a 3D volume: {path}")
    return values


def _load_vector_field(path: Path) -> tuple[np.ndarray, np.ndarray]:
    image = nib.load(str(path))
    values = np.squeeze(np.asarray(image.dataobj, dtype=np.float32))
    if values.ndim != 4 or values.shape[-1] != 3:
        raise ValueError(f"Expected a three-component vector field: {path}")
    return values, np.asarray(image.affine, dtype=np.float64)


def _save_scalar_like_reference(
    values: np.ndarray,
    *,
    reference_path: str | Path,
    output_path: Path,
) -> None:
    reference = nib.load(str(reference_path))
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 3 or array.shape != reference.shape[:3]:
        raise ValueError("QC scalar map does not match its reference grid")
    header = reference.header.copy()
    header.set_data_dtype(np.float32)
    header.set_data_shape(array.shape)
    header.set_zooms(reference.header.get_zooms()[:3])
    nib.save(
        nib.Nifti1Image(array, reference.affine, header=header),
        str(output_path),
    )


def _save_labels_like_reference(
    values: np.ndarray,
    *,
    reference_path: str | Path,
    output_path: Path,
) -> None:
    reference = nib.load(str(reference_path))
    array = np.asarray(values, dtype=np.uint32)
    if array.ndim != 3 or array.shape != reference.shape[:3]:
        raise ValueError("Consensus labels do not match the subject reference grid")
    header = reference.header.copy()
    header.set_data_dtype(np.uint32)
    header.set_data_shape(array.shape)
    header.set_zooms(reference.header.get_zooms()[:3])
    nib.save(
        nib.Nifti1Image(array, reference.affine, header=header),
        str(output_path),
    )


def _load_label_volume(path: Path) -> np.ndarray:
    image = nib.load(str(path))
    values = np.squeeze(np.asarray(image.dataobj))
    if values.ndim != 3:
        raise ValueError(f"Expected a 3D label volume: {path}")
    if np.issubdtype(values.dtype, np.integer):
        if np.issubdtype(values.dtype, np.signedinteger) and np.any(values < 0):
            raise ValueError(f"Label volume contains negative IDs: {path}")
        return values.astype(np.uint32, copy=False)
    numeric = np.asarray(values, dtype=np.float64)
    rounded = np.rint(numeric)
    if (
        not np.isfinite(numeric).all()
        or np.any(numeric < 0.0)
        or not np.allclose(numeric, rounded, rtol=0.0, atol=1e-4)
    ):
        raise ValueError(f"Label volume is not finite non-negative integer data: {path}")
    return rounded.astype(np.uint32)


def _save_deformable_multichannel_image(
    *,
    intensity_path: str | Path,
    mask_distance_channel: np.ndarray,
    output_path: Path,
) -> None:
    intensity_image = nib.load(str(intensity_path))
    intensity = np.asarray(intensity_image.dataobj, dtype=np.float32)
    distance = np.asarray(mask_distance_channel, dtype=np.float32)
    if intensity.ndim != 3 or distance.shape != intensity.shape:
        raise ValueError(
            "Deformable intensity and mask-distance channels must share one 3D grid"
        )
    multichannel = np.stack((intensity, distance), axis=-1)
    header = intensity_image.header.copy()
    header.set_data_dtype(np.float32)
    header.set_data_shape(multichannel.shape)
    header.set_zooms((*intensity_image.header.get_zooms()[:3], 1.0))
    image = nib.Nifti1Image(multichannel, intensity_image.affine, header=header)
    nib.save(image, str(output_path))


def _run_command(command: list[str], *, log_path: Path, error_path: Path) -> None:
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    log_path.write_text(completed.stdout or "", encoding="utf-8")
    error_path.write_text(completed.stderr or "", encoding="utf-8")
    if completed.returncode != 0:
        raise RuntimeError(
            f"Command failed with exit code {completed.returncode}; inspect {error_path}"
        )


def _affine_command(
    *,
    registration_params: RegistrationParams,
    reference_image_path: str | Path,
    floating_image_path: str | Path,
    target_mask_path: Path,
    atlas_mask_path: Path,
    output_affine_path: Path,
    output_image_path: Path,
    n_processes: int,
    centre_of_gravity: bool,
    rigid_only: bool,
    input_affine_path: Path | None = None,
    affine_direct: bool = False,
) -> list[str]:
    command = [
        registration_params.affine_reg_program_path,
        *registration_params.format_affine_params().split(),
        "-flo",
        str(floating_image_path),
        "-ref",
        str(reference_image_path),
        "-fmask",
        str(atlas_mask_path),
        "-rmask",
        str(target_mask_path),
        "-aff",
        str(output_affine_path),
        "-res",
        str(output_image_path),
        "-pad",
        "0",
        "-omp",
        str(n_processes),
    ]
    if centre_of_gravity:
        command.append("-cog")
    if rigid_only:
        command.append("-rigOnly")
    if input_affine_path is not None:
        command.extend(("-inaff", str(input_affine_path)))
    if affine_direct:
        command.append("-affDirect")
    return command


def _resample_mask_command(
    *,
    registration_params: RegistrationParams,
    reference_path: str | Path,
    floating_mask_path: str | Path,
    transform_path: str | Path,
    output_path: str | Path,
    n_processes: int,
) -> list[str]:
    return _resample_image_command(
        registration_params=registration_params,
        reference_path=reference_path,
        floating_path=floating_mask_path,
        transform_path=transform_path,
        output_path=output_path,
        interpolation_order=0,
        n_processes=n_processes,
    )


def _resample_image_command(
    *,
    registration_params: RegistrationParams,
    reference_path: str | Path,
    floating_path: str | Path,
    transform_path: str | Path,
    output_path: str | Path,
    interpolation_order: int,
    n_processes: int,
) -> list[str]:
    return [
        registration_params.segmentation_program_path,
        "-ref",
        str(reference_path),
        "-flo",
        str(floating_path),
        "-trans",
        str(transform_path),
        "-res",
        str(output_path),
        "-inter",
        str(interpolation_order),
        "-pad",
        "0",
        "-omp",
        str(n_processes),
    ]


def _resolution_aware_freeform_arguments(
    registration_params: RegistrationParams,
    specification: ResolutionAwareDeformationSpec,
) -> list[str]:
    arguments = registration_params.format_freeform_params().split()
    if not specification.adaptation_enabled:
        return arguments
    try:
        grid_index = arguments.index("-sx")
    except ValueError as exc:
        raise RuntimeError("NiftyReg freeform parameters are missing -sx") from exc
    del arguments[grid_index : grid_index + 2]
    arguments.extend(specification.niftyreg_grid_arguments())
    return arguments


def _freeform_command(
    *,
    registration_params: RegistrationParams,
    reference_multichannel_path: Path,
    floating_multichannel_path: Path,
    target_mask_path: Path | None,
    atlas_mask_path: Path | None,
    constraint_spec: NiftyRegDeformableConstraintSpec,
    similarity_spec: NiftyRegSimilaritySpec,
    resolution_spec: ResolutionAwareDeformationSpec,
    affine_path: Path,
    control_point_path: Path,
    output_image_path: Path,
    n_processes: int,
) -> list[str]:
    if constraint_spec.uses_mask_distance_channel and similarity_spec.metric != "nmi":
        raise ValueError(
            "The experimental mask-distance channel is only compatible with NMI"
        )
    return [
        registration_params.freeform_reg_program_path,
        *_resolution_aware_freeform_arguments(
            registration_params,
            resolution_spec,
        ),
        "-aff",
        str(affine_path),
        "-flo",
        str(floating_multichannel_path),
        "-ref",
        str(reference_multichannel_path),
        "-cpp",
        str(control_point_path),
        "-res",
        str(output_image_path),
        *constraint_spec.niftyreg_arguments(
            reference_mask_path=(
                str(target_mask_path) if target_mask_path is not None else None
            ),
            floating_mask_path=(
                str(atlas_mask_path) if atlas_mask_path is not None else None
            ),
        ),
        *similarity_spec.niftyreg_arguments(),
        "-omp",
        str(n_processes),
    ]


def _deformation_field_command(
    *,
    registration_params: RegistrationParams,
    niftyreg_paths: NiftyRegPaths,
    control_point_path: Path,
    output_path: Path,
) -> list[str]:
    return _deformation_field_for_reference_command(
        registration_params=registration_params,
        transformation_path=control_point_path,
        reference_path=niftyreg_paths.downsampled_filtered,
        output_path=output_path,
    )


def _deformation_field_for_reference_command(
    *,
    registration_params: RegistrationParams,
    transformation_path: Path,
    reference_path: str | Path,
    output_path: Path,
) -> list[str]:
    return [
        registration_params.transform_program_path,
        "-def",
        str(transformation_path),
        str(output_path),
        "-ref",
        str(reference_path),
    ]


def _inverse_affine_command(
    *,
    registration_params: RegistrationParams,
    affine_path: Path,
    output_path: Path,
) -> list[str]:
    return [
        registration_params.transform_program_path,
        "-invAff",
        str(affine_path),
        str(output_path),
    ]


def _compose_deformation_command(
    *,
    registration_params: RegistrationParams,
    first_transformation_path: Path,
    second_transformation_path: Path,
    first_reference_path: str | Path,
    second_reference_path: str | Path,
    output_path: Path,
) -> list[str]:
    return [
        registration_params.transform_program_path,
        "-comp",
        str(first_transformation_path),
        str(second_transformation_path),
        str(output_path),
        "-ref",
        str(first_reference_path),
        "-ref2",
        str(second_reference_path),
    ]


def _jacobian_command(
    *,
    registration_params: RegistrationParams,
    niftyreg_paths: NiftyRegPaths,
    control_point_path: Path,
    output_path: Path,
    n_processes: int,
) -> list[str]:
    jacobian_program = Path(registration_params.transform_program_path).with_name(
        "reg_jacobian.exe"
    )
    return [
        str(jacobian_program),
        "-trans",
        str(control_point_path),
        "-ref",
        niftyreg_paths.downsampled_filtered,
        "-jac",
        str(output_path),
        "-omp",
        str(n_processes),
    ]


def _run_affine_candidates(
    *,
    output_directory: Path,
    registration_params: RegistrationParams,
    reference_image_path: str | Path,
    floating_image_path: str | Path,
    target_mask_path: Path,
    atlas_mask_path: Path,
    subject_mask: np.ndarray,
    harmonizer: RegistrationHarmonizationEngine,
    n_processes: int,
) -> tuple[Any, dict[str, dict[str, Path]], list[dict[str, str]]]:
    candidates_directory = output_directory / "harmonization_candidates"
    candidates_directory.mkdir(parents=True, exist_ok=True)
    candidate_files: dict[str, dict[str, Path]] = {}
    assessments: list[AffineCandidateAssessment] = []
    failures: list[dict[str, str]] = []

    specifications = (
        ("masked_center_rigid", False, True, None, False),
        ("masked_cog_rigid", True, True, None, False),
        ("masked_center_affine", False, False, None, False),
        ("masked_cog_affine", True, False, None, False),
        (
            "masked_cog_seeded_affine",
            False,
            False,
            "masked_cog_rigid",
            True,
        ),
    )
    artifact_tokens = {
        "masked_center_rigid": "a0",
        "masked_cog_rigid": "a1",
        "masked_center_affine": "a2",
        "masked_cog_affine": "a3",
        "masked_cog_seeded_affine": "a4",
    }
    for name, use_cog, rigid_only, seed_name, affine_direct in specifications:
        artifact_token = artifact_tokens[name]
        affine_path = candidates_directory / f"{artifact_token}.txt"
        image_path = candidates_directory / f"{artifact_token}_r.nii"
        mask_path = candidates_directory / f"{artifact_token}_m.nii"
        input_affine = (
            candidate_files[seed_name]["affine"]
            if seed_name is not None and seed_name in candidate_files
            else None
        )
        if seed_name is not None and input_affine is None:
            failures.append(
                {"name": name, "error": f"Required seed candidate {seed_name} was unavailable"}
            )
            continue
        command = _affine_command(
            registration_params=registration_params,
            reference_image_path=reference_image_path,
            floating_image_path=floating_image_path,
            target_mask_path=target_mask_path,
            atlas_mask_path=atlas_mask_path,
            output_affine_path=affine_path,
            output_image_path=image_path,
            n_processes=n_processes,
            centre_of_gravity=use_cog,
            rigid_only=rigid_only,
            input_affine_path=input_affine,
            affine_direct=affine_direct,
        )
        try:
            _run_command(
                command,
                log_path=candidates_directory / f"{artifact_token}.log",
                error_path=candidates_directory / f"{artifact_token}.err",
            )
            _run_command(
                _resample_mask_command(
                    registration_params=registration_params,
                    reference_path=reference_image_path,
                    floating_mask_path=atlas_mask_path,
                    transform_path=affine_path,
                    output_path=mask_path,
                    n_processes=n_processes,
                ),
                log_path=candidates_directory / f"{artifact_token}_m.log",
                error_path=candidates_directory / f"{artifact_token}_m.err",
            )
            missing_artifacts = [
                path for path in (affine_path, image_path, mask_path) if not path.is_file()
            ]
            if missing_artifacts:
                raise FileNotFoundError(
                    "Affine command did not produce required artifacts: "
                    + ", ".join(str(path) for path in missing_artifacts)
                )
            assessment = harmonizer.assess_affine_candidate(
                name=name,
                affine_matrix=np.loadtxt(affine_path),
                subject_mask=subject_mask,
                transformed_atlas_mask=_load_3d(mask_path),
            )
        except Exception as exc:
            failures.append({"name": name, "error": f"{type(exc).__name__}: {exc}"})
            continue
        candidate_files[name] = {
            "affine": affine_path,
            "image": image_path,
            "mask": mask_path,
        }
        assessments.append(assessment)

    if not assessments:
        raise RuntimeError("All automatic affine registration commands failed")
    decision = harmonizer.select_affine_candidate(assessments)
    return decision, candidate_files, failures


def _run_inverse_consistency_check(
    *,
    attempt_directory: Path,
    registration_params: RegistrationParams,
    forward_reference_path: Path,
    forward_floating_path: Path,
    forward_reference_mask_path: Path | None,
    forward_floating_mask_path: Path | None,
    reverse_grid_reference_path: Path,
    constraint_spec: NiftyRegDeformableConstraintSpec,
    similarity_spec: NiftyRegSimilaritySpec,
    resolution_spec: ResolutionAwareDeformationSpec,
    affine_path: Path,
    forward_deformation_path: Path,
    subject_mask: np.ndarray,
    harmonizer: RegistrationHarmonizationEngine,
    n_processes: int,
) -> tuple[Any, dict[str, str]]:
    consistency_directory = attempt_directory / "inverse_consistency"
    consistency_directory.mkdir(parents=True, exist_ok=True)
    inverse_affine_path = consistency_directory / "inverse_affine.txt"
    reverse_control_point_path = consistency_directory / "reverse_control_points.nii"
    reverse_registered_path = consistency_directory / "reverse_registered_subject.nii"
    reverse_deformation_path = consistency_directory / "reverse_deformation.nii"
    roundtrip_deformation_path = consistency_directory / "roundtrip_deformation.nii"
    roundtrip_error_path = consistency_directory / "roundtrip_error_mm.nii"

    _run_command(
        _inverse_affine_command(
            registration_params=registration_params,
            affine_path=affine_path,
            output_path=inverse_affine_path,
        ),
        log_path=consistency_directory / "inverse_affine.log",
        error_path=consistency_directory / "inverse_affine.err",
    )
    reverse_command = _freeform_command(
        registration_params=registration_params,
        reference_multichannel_path=forward_floating_path,
        floating_multichannel_path=forward_reference_path,
        target_mask_path=(
            forward_floating_mask_path
            if constraint_spec.apply_reference_mask
            else None
        ),
        atlas_mask_path=(
            forward_reference_mask_path
            if constraint_spec.apply_floating_mask
            else None
        ),
        constraint_spec=constraint_spec,
        similarity_spec=similarity_spec,
        resolution_spec=resolution_spec,
        affine_path=inverse_affine_path,
        control_point_path=reverse_control_point_path,
        output_image_path=reverse_registered_path,
        n_processes=n_processes,
    )
    (consistency_directory / "reverse_freeform_command.json").write_text(
        json.dumps(
            {
                "command": reverse_command,
                "direction": "atlas_to_subject_independent_registration",
                "similarity": similarity_spec.to_dict(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _run_command(
        reverse_command,
        log_path=consistency_directory / "reverse_freeform.log",
        error_path=consistency_directory / "reverse_freeform.err",
    )
    _run_command(
        _deformation_field_for_reference_command(
            registration_params=registration_params,
            transformation_path=reverse_control_point_path,
            reference_path=reverse_grid_reference_path,
            output_path=reverse_deformation_path,
        ),
        log_path=consistency_directory / "reverse_deformation.log",
        error_path=consistency_directory / "reverse_deformation.err",
    )
    _run_command(
        _compose_deformation_command(
            registration_params=registration_params,
            first_transformation_path=forward_deformation_path,
            second_transformation_path=reverse_deformation_path,
            first_reference_path=forward_reference_path,
            second_reference_path=reverse_grid_reference_path,
            output_path=roundtrip_deformation_path,
        ),
        log_path=consistency_directory / "roundtrip_composition.log",
        error_path=consistency_directory / "roundtrip_composition.err",
    )
    roundtrip_field, grid_affine = _load_vector_field(roundtrip_deformation_path)
    assessment = harmonizer.assess_inverse_consistency(
        roundtrip_deformation_field=roundtrip_field,
        subject_mask=subject_mask,
        grid_affine=grid_affine,
        native_sampling_mm=resolution_spec.native_sampling_mm,
    )
    error_map = harmonizer.inverse_consistency_error_map(
        roundtrip_deformation_field=roundtrip_field,
        subject_mask=subject_mask,
        grid_affine=grid_affine,
    )
    _save_scalar_like_reference(
        error_map,
        reference_path=forward_reference_path,
        output_path=roundtrip_error_path,
    )
    return assessment, {
        "inverse_affine_path": str(inverse_affine_path),
        "reverse_control_point_path": str(reverse_control_point_path),
        "reverse_registered_subject_path": str(reverse_registered_path),
        "reverse_deformation_path": str(reverse_deformation_path),
        "roundtrip_deformation_path": str(roundtrip_deformation_path),
        "roundtrip_error_map_path": str(roundtrip_error_path),
    }


def _run_registration_uncertainty(
    *,
    output_directory: Path,
    validated_artifacts: list[dict[str, Any]],
    selected_artifact: dict[str, Any],
    niftyreg_paths: NiftyRegPaths,
    registration_params: RegistrationParams,
    subject_mask: np.ndarray,
    harmonizer: RegistrationHarmonizationEngine,
    n_processes: int,
) -> tuple[RegistrationUncertaintyAssessment, dict[str, Any]]:
    uncertainty_directory = output_directory / "uncertainty"
    uncertainty_directory.mkdir(parents=True, exist_ok=True)
    candidate_labels: list[np.ndarray] = []
    candidate_names: list[str] = []
    candidate_label_paths: dict[str, str] = {}

    for artifact in validated_artifacts:
        label_path = artifact["attempt_directory"] / "labels.nii"
        command = _resample_image_command(
            registration_params=registration_params,
            reference_path=niftyreg_paths.downsampled_filtered,
            floating_path=niftyreg_paths.annotations,
            transform_path=artifact["control_points"],
            output_path=label_path,
            interpolation_order=0,
            n_processes=n_processes,
        )
        (artifact["attempt_directory"] / "labels_command.json").write_text(
            json.dumps(
                {
                    "command": command,
                    "interpolation": "nearest_neighbour",
                    "purpose": "registration_uncertainty_candidate",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        _run_command(
            command,
            log_path=artifact["attempt_directory"] / "labels.log",
            error_path=artifact["attempt_directory"] / "labels.err",
        )
        name = str(artifact["name"])
        candidate_names.append(name)
        candidate_labels.append(_load_label_volume(label_path))
        candidate_label_paths[name] = str(label_path)
        artifact["candidate_labels"] = label_path

    assessment = harmonizer.assess_registration_uncertainty(
        candidate_labels=candidate_labels,
        candidate_names=candidate_names,
        selected_candidate_name=str(selected_artifact["name"]),
        subject_mask=subject_mask,
    )
    niftyreg_directory = Path(niftyreg_paths.downsampled_filtered).parent
    consensus_labels_path = niftyreg_directory / "registration_consensus_labels.nii"
    confidence_map_path = niftyreg_directory / "registration_confidence.nii"
    uncertainty_map_path = niftyreg_directory / "registration_uncertainty.nii"
    region_report_path = uncertainty_directory / "region_confidence.json"

    _save_labels_like_reference(
        assessment.consensus_labels,
        reference_path=niftyreg_paths.downsampled_filtered,
        output_path=consensus_labels_path,
    )
    _save_scalar_like_reference(
        assessment.voxel_agreement,
        reference_path=niftyreg_paths.downsampled_filtered,
        output_path=confidence_map_path,
    )
    uncertainty_map = np.zeros(subject_mask.shape, dtype=np.float32)
    binary_mask = np.asarray(subject_mask) != 0
    uncertainty_map[binary_mask] = 1.0 - assessment.voxel_agreement[binary_mask]
    _save_scalar_like_reference(
        uncertainty_map,
        reference_path=niftyreg_paths.downsampled_filtered,
        output_path=uncertainty_map_path,
    )
    region_report_path.write_text(
        json.dumps(
            {
                **assessment.to_dict(),
                "suppressed_label_value": 0,
                "candidate_label_paths": candidate_label_paths,
                "consensus_labels_path": str(consensus_labels_path),
                "confidence_map_path": str(confidence_map_path),
                "uncertainty_map_path": str(uncertainty_map_path),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return assessment, {
        "candidate_label_paths": candidate_label_paths,
        "consensus_labels_path": str(consensus_labels_path),
        "confidence_map_path": str(confidence_map_path),
        "uncertainty_map_path": str(uncertainty_map_path),
        "region_confidence_path": str(region_report_path),
    }


def _run_deformable_attempts(
    *,
    output_directory: Path,
    decision: Any,
    candidate_files: dict[str, dict[str, Path]],
    niftyreg_paths: NiftyRegPaths,
    registration_params: RegistrationParams,
    exact_atlas_mask_path: Path,
    reference_support_mask_path: Path,
    floating_support_mask_path: Path,
    reference_multichannel_path: Path,
    floating_multichannel_path: Path,
    resolution_matched_atlas_path: Path,
    constraint_spec: NiftyRegDeformableConstraintSpec,
    resolution_spec: ResolutionAwareDeformationSpec,
    subject_mask: np.ndarray,
    target_brain: np.ndarray,
    spacing_mm: tuple[float, float, float],
    harmonizer: RegistrationHarmonizationEngine,
    n_processes: int,
) -> tuple[
    list[dict[str, Any]],
    dict[str, Any] | None,
    AdaptiveSimilarityDecision,
    list[dict[str, Any]],
]:
    # Keep generated paths compact for Windows while retaining descriptive attempt
    # names in the report. Long case and atlas names can otherwise exceed MAX_PATH.
    attempts_directory = output_directory / "hda"
    attempts_directory.mkdir(parents=True, exist_ok=True)
    accepted_candidates = sorted(
        (candidate for candidate in decision.candidates if candidate.accepted),
        key=lambda candidate: (candidate.score, candidate.overlap.dice),
        reverse=True,
    )[: harmonizer.policy.maximum_affine_starts_for_deformable]
    reports: list[dict[str, Any]] = []
    successful_artifacts: list[tuple[float, dict[str, Any]]] = []
    attempt_number = 0

    intensity_only_spec = NiftyRegDeformableConstraintSpec(
        intensity_weight=1.0,
        mask_distance_weight=0.0,
        mask_distance_clip_mm=constraint_spec.mask_distance_clip_mm,
        mask_support_margin_mm=0.0,
        apply_reference_mask=False,
        apply_floating_mask=False,
    )
    masked_intensity_spec = NiftyRegDeformableConstraintSpec(
        intensity_weight=1.0,
        mask_distance_weight=0.0,
        mask_distance_clip_mm=constraint_spec.mask_distance_clip_mm,
        mask_support_margin_mm=constraint_spec.mask_support_margin_mm,
        apply_reference_mask=True,
        apply_floating_mask=True,
    )
    baseline_nmi = NiftyRegSimilaritySpec(
        name="baseline_nmi",
        metric="nmi",
        adaptive=False,
        reason="Validated NMI safety baseline retained for every accepted affine start.",
    )
    baseline_variants = (
        (
            "intensity_only",
            intensity_only_spec,
            baseline_nmi,
            Path(niftyreg_paths.downsampled_filtered),
            resolution_matched_atlas_path,
        ),
        (
            "mask_supported",
            constraint_spec,
            baseline_nmi,
            reference_multichannel_path,
            floating_multichannel_path,
        ),
    )
    if (
        len(baseline_variants)
        != harmonizer.policy.deformable_variants_per_affine_start
    ):
        raise RuntimeError("Deformable variant count does not match harmonization policy")

    adaptive_decision = AdaptiveSimilarityDecision(
        intensity_correlation=None,
        gradient_correlation=None,
        contrast_classification="no_accepted_affine_candidate",
        selected_candidates=(),
        reasons=("No affine candidate was available for adaptive metric planning.",),
    )
    adaptive_variants: list[
        tuple[
            str,
            NiftyRegDeformableConstraintSpec,
            NiftyRegSimilaritySpec,
            Path,
            Path,
        ]
    ] = []
    strongest_affine_name: str | None = None
    if accepted_candidates:
        strongest_affine_name = accepted_candidates[0].name
        try:
            affine_mask = (
                _load_3d(candidate_files[strongest_affine_name]["mask"]) != 0
            )
            affine_evidence_atlas_path = candidate_files[strongest_affine_name][
                "image"
            ]
            if resolution_spec.adaptation_enabled:
                affine_evidence_atlas_path = (
                    attempts_directory / "resolution_matched_atlas_affine.nii"
                )
                _run_command(
                    _resample_image_command(
                        registration_params=registration_params,
                        reference_path=niftyreg_paths.downsampled_filtered,
                        floating_path=resolution_matched_atlas_path,
                        transform_path=candidate_files[strongest_affine_name][
                            "affine"
                        ],
                        output_path=affine_evidence_atlas_path,
                        interpolation_order=3,
                        n_processes=n_processes,
                    ),
                    log_path=attempts_directory
                    / "resolution_matched_atlas_affine.log",
                    error_path=attempts_directory
                    / "resolution_matched_atlas_affine.err",
                )
            adaptive_decision = harmonizer.plan_adaptive_similarity(
                subject_mri=target_brain,
                affine_registered_atlas=_load_3d(affine_evidence_atlas_path),
                comparison_mask=subject_mask & affine_mask,
                spacing_mm=spacing_mm,
                resolution_spec=resolution_spec,
            )
            subject_gradient_path: Path | None = None
            atlas_gradient_path: Path | None = None
            if any(
                candidate.representation == "gradient_magnitude"
                for candidate in adaptive_decision.selected_candidates
            ):
                subject_gradient_path = attempts_directory / "subject_gradient.nii"
                atlas_gradient_path = attempts_directory / "atlas_gradient.nii"
                output_resolution_um = tuple(value * 1000.0 for value in spacing_mm)
                save_nii(
                    harmonizer.gradient_magnitude_representation(
                        target_brain,
                        subject_mask,
                        spacing_mm=spacing_mm,
                    ),
                    output_resolution_um,
                    subject_gradient_path,
                )
                save_nii(
                    harmonizer.gradient_magnitude_representation(
                        _load_3d(resolution_matched_atlas_path),
                        _load_3d(exact_atlas_mask_path),
                        spacing_mm=spacing_mm,
                    ),
                    output_resolution_um,
                    atlas_gradient_path,
                )
            for similarity in adaptive_decision.selected_candidates:
                if similarity.representation == "gradient_magnitude":
                    if subject_gradient_path is None or atlas_gradient_path is None:
                        raise RuntimeError(
                            "Adaptive gradient images were not created"
                        )
                    reference_path = subject_gradient_path
                    floating_path = atlas_gradient_path
                else:
                    reference_path = Path(niftyreg_paths.downsampled_filtered)
                    floating_path = resolution_matched_atlas_path
                adaptive_variants.append(
                    (
                        similarity.name,
                        masked_intensity_spec,
                        similarity,
                        reference_path,
                        floating_path,
                    )
                )
        except Exception as exc:
            adaptive_decision = AdaptiveSimilarityDecision(
                intensity_correlation=None,
                gradient_correlation=None,
                contrast_classification="adaptive_planning_failed",
                selected_candidates=(),
                reasons=(
                    "The mandatory NMI baselines were retained.",
                    f"Adaptive metric planning failed: {type(exc).__name__}: {exc}",
                ),
            )
            adaptive_variants = []

    for candidate in accepted_candidates:
        affine_name = candidate.name
        variants = list(baseline_variants)
        if affine_name == strongest_affine_name:
            variants.extend(adaptive_variants)
        for (
            variant_name,
            variant_spec,
            similarity_spec,
            reference_path,
            floating_path,
        ) in variants:
            attempt_name = f"{affine_name}__{variant_name}"
            attempt_directory = attempts_directory / f"a{attempt_number:02d}"
            attempt_number += 1
            attempt_directory.mkdir(parents=True, exist_ok=True)
            control_point_path = attempt_directory / "control_point_file.nii"
            registered_output_path = attempt_directory / "registered_output.nii"
            registered_reference_path = attempt_directory / "registered_reference.nii"
            transformed_mask_path = attempt_directory / "registered_atlas_mask.nii"
            deformation_path = attempt_directory / "deformation_field.nii"
            jacobian_path = attempt_directory / "jacobian_determinant.nii"
            residual_displacement_path = (
                attempt_directory / "nonlinear_residual_displacement_mm.nii"
            )
            constraint_report = {
                **variant_spec.to_dict(
                    intensity_metric=similarity_spec.report_name,
                ),
                "similarity": similarity_spec.to_dict(),
                "resolution_aware_deformation": resolution_spec.to_dict(),
                "reference_support_mask_path": (
                    str(reference_support_mask_path)
                    if variant_spec.apply_reference_mask
                    else None
                ),
                "floating_support_mask_path": (
                    str(floating_support_mask_path)
                    if variant_spec.apply_floating_mask
                    else None
                ),
            }
            try:
                freeform_command = _freeform_command(
                    registration_params=registration_params,
                    reference_multichannel_path=reference_path,
                    floating_multichannel_path=floating_path,
                    target_mask_path=(
                        reference_support_mask_path
                        if variant_spec.apply_reference_mask
                        else None
                    ),
                    atlas_mask_path=(
                        floating_support_mask_path
                        if variant_spec.apply_floating_mask
                        else None
                    ),
                    constraint_spec=variant_spec,
                    similarity_spec=similarity_spec,
                    resolution_spec=resolution_spec,
                    affine_path=candidate_files[affine_name]["affine"],
                    control_point_path=control_point_path,
                    output_image_path=registered_output_path,
                    n_processes=n_processes,
                )
                (attempt_directory / "freeform_command.json").write_text(
                    json.dumps(
                        {
                            "command": freeform_command,
                            "constraints": constraint_report,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                _run_command(
                    freeform_command,
                    log_path=attempt_directory / "freeform.log",
                    error_path=attempt_directory / "freeform.err",
                )
                _run_command(
                    _resample_image_command(
                        registration_params=registration_params,
                        reference_path=niftyreg_paths.downsampled_filtered,
                        floating_path=niftyreg_paths.brain_filtered,
                        transform_path=control_point_path,
                        output_path=registered_reference_path,
                        interpolation_order=3,
                        n_processes=n_processes,
                    ),
                    log_path=attempt_directory / "reference.log",
                    error_path=attempt_directory / "reference.err",
                )
                _run_command(
                    _resample_mask_command(
                        registration_params=registration_params,
                        reference_path=niftyreg_paths.downsampled_filtered,
                        floating_mask_path=exact_atlas_mask_path,
                        transform_path=control_point_path,
                        output_path=transformed_mask_path,
                        n_processes=n_processes,
                    ),
                    log_path=attempt_directory / "mask.log",
                    error_path=attempt_directory / "mask.err",
                )
                _run_command(
                    _deformation_field_command(
                        registration_params=registration_params,
                        niftyreg_paths=niftyreg_paths,
                        control_point_path=control_point_path,
                        output_path=deformation_path,
                    ),
                    log_path=attempt_directory / "deformation.log",
                    error_path=attempt_directory / "deformation.err",
                )
                _run_command(
                    _jacobian_command(
                        registration_params=registration_params,
                        niftyreg_paths=niftyreg_paths,
                        control_point_path=control_point_path,
                        output_path=jacobian_path,
                        n_processes=n_processes,
                    ),
                    log_path=attempt_directory / "jacobian.log",
                    error_path=attempt_directory / "jacobian.err",
                )
                transformed_mask = _load_3d(transformed_mask_path) != 0
                gradient_correlation = harmonizer.gradient_magnitude_correlation(
                    subject_mri=target_brain,
                    registered_reference=_load_3d(registered_reference_path),
                    comparison_mask=subject_mask & transformed_mask,
                    spacing_mm=spacing_mm,
                )
                deformation_field, deformation_grid_affine = _load_vector_field(
                    deformation_path
                )
                affine_matrix = np.loadtxt(candidate_files[affine_name]["affine"])
                deformation_plausibility = (
                    harmonizer.assess_deformation_plausibility(
                        jacobian_determinant=_load_3d(jacobian_path),
                        deformation_field=deformation_field,
                        subject_mask=subject_mask,
                        grid_affine=deformation_grid_affine,
                        affine_matrix=affine_matrix,
                    )
                )
                residual_displacement = (
                    harmonizer.deformation_residual_magnitude(
                        deformation_field=deformation_field,
                        subject_mask=subject_mask,
                        grid_affine=deformation_grid_affine,
                        affine_matrix=affine_matrix,
                    )
                )
                _save_scalar_like_reference(
                    residual_displacement,
                    reference_path=niftyreg_paths.downsampled_filtered,
                    output_path=residual_displacement_path,
                )
                final_assessment = harmonizer.assess_final_registration(
                    subject_mask=subject_mask,
                    transformed_atlas_mask=transformed_mask,
                    gradient_magnitude_correlation=gradient_correlation,
                    deformation_plausibility=deformation_plausibility,
                )
                score = (
                    0.70 * final_assessment.overlap.dice
                    + 0.30 * max(0.0, gradient_correlation or 0.0)
                )
                report_index = len(reports)
                reports.append(
                    {
                        "attempt_name": attempt_name,
                        "artifact_directory": str(attempt_directory),
                        "candidate_name": affine_name,
                        "variant_name": variant_name,
                        "similarity": similarity_spec.to_dict(),
                        "status": (
                            "forward_qc_passed"
                            if final_assessment.labels_released
                            else "labels_withheld_forward_qc"
                        ),
                        "score": score,
                        "deformable_constraints": constraint_report,
                        "physical_qc_artifacts": {
                            "jacobian_determinant_path": str(jacobian_path),
                            "nonlinear_residual_displacement_map_path": str(
                                residual_displacement_path
                            ),
                            "inverse_consistency": None,
                        },
                        "assessment": final_assessment.to_dict(),
                    }
                )
                if final_assessment.labels_released:
                    successful_artifacts.append(
                        (
                            score,
                            {
                                "name": attempt_name,
                                "score": score,
                                "attempt_directory": attempt_directory,
                                "affine": candidate_files[affine_name]["affine"],
                                "affine_image": candidate_files[affine_name]["image"],
                                "control_points": control_point_path,
                                "registered_output": registered_output_path,
                                "registered_reference": registered_reference_path,
                                "registered_mask": transformed_mask_path,
                                "deformation": deformation_path,
                                "jacobian": jacobian_path,
                                "report_index": report_index,
                                "transformed_mask": transformed_mask,
                                "gradient_correlation": gradient_correlation,
                                "deformation_plausibility": (
                                    deformation_plausibility
                                ),
                                "variant_spec": variant_spec,
                                "similarity_spec": similarity_spec,
                                "forward_reference_path": reference_path,
                                "forward_floating_path": floating_path,
                                "forward_reference_mask_path": (
                                    reference_support_mask_path
                                    if variant_spec.apply_reference_mask
                                    else None
                                ),
                                "forward_floating_mask_path": (
                                    floating_support_mask_path
                                    if variant_spec.apply_floating_mask
                                    else None
                                ),
                            },
                        )
                    )
            except Exception as exc:
                reports.append(
                    {
                        "attempt_name": attempt_name,
                        "artifact_directory": str(attempt_directory),
                        "candidate_name": affine_name,
                        "variant_name": variant_name,
                        "similarity": similarity_spec.to_dict(),
                        "status": "command_failed",
                        "deformable_constraints": constraint_report,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )

    if not successful_artifacts:
        return reports, None, adaptive_decision, []

    selected_artifact: dict[str, Any] | None = None
    validated_artifacts: list[dict[str, Any]] = []
    for _, artifact in sorted(
        successful_artifacts,
        key=lambda item: item[0],
        reverse=True,
    ):
        if (
            len(validated_artifacts)
            >= harmonizer.policy.maximum_uncertainty_candidates
        ):
            break
        report_entry = reports[artifact["report_index"]]
        attempt_directory = artifact["attempt_directory"]
        try:
            inverse_consistency, consistency_artifacts = (
                _run_inverse_consistency_check(
                    attempt_directory=attempt_directory,
                    registration_params=registration_params,
                    forward_reference_path=artifact["forward_reference_path"],
                    forward_floating_path=artifact["forward_floating_path"],
                    forward_reference_mask_path=artifact[
                        "forward_reference_mask_path"
                    ],
                    forward_floating_mask_path=artifact[
                        "forward_floating_mask_path"
                    ],
                    reverse_grid_reference_path=resolution_matched_atlas_path,
                    constraint_spec=artifact["variant_spec"],
                    similarity_spec=artifact["similarity_spec"],
                    resolution_spec=resolution_spec,
                    affine_path=artifact["affine"],
                    forward_deformation_path=artifact["deformation"],
                    subject_mask=subject_mask,
                    harmonizer=harmonizer,
                    n_processes=n_processes,
                )
            )
            final_assessment = harmonizer.assess_final_registration(
                subject_mask=subject_mask,
                transformed_atlas_mask=artifact["transformed_mask"],
                gradient_magnitude_correlation=artifact["gradient_correlation"],
                deformation_plausibility=artifact["deformation_plausibility"],
                inverse_consistency=inverse_consistency,
                require_inverse_consistency=True,
            )
            report_entry["assessment"] = final_assessment.to_dict()
            report_entry["physical_qc_artifacts"]["inverse_consistency"] = (
                consistency_artifacts
            )
            if final_assessment.labels_released:
                report_entry["status"] = (
                    "labels_approved"
                    if selected_artifact is None
                    else "uncertainty_ensemble_member"
                )
                artifact["inverse_consistency"] = inverse_consistency
                artifact["inverse_consistency_artifacts"] = consistency_artifacts
                validated_artifacts.append(artifact)
                if selected_artifact is None:
                    selected_artifact = artifact
                continue
            report_entry["status"] = "labels_withheld_inverse_consistency"
        except Exception as exc:
            report_entry["status"] = "inverse_consistency_failed"
            report_entry["inverse_consistency_error"] = (
                f"{type(exc).__name__}: {exc}"
            )

    for report_entry in reports:
        if report_entry.get("status") == "forward_qc_passed":
            report_entry["status"] = "forward_qc_passed_not_selected"
    return reports, selected_artifact, adaptive_decision, validated_artifacts


def _write_progress(output_directory: Path, stage: str) -> None:
    path = output_directory / "registration_harmonization_progress.json"
    path.write_text(
        json.dumps(
            {
                "stage": stage,
                "updated_at_utc": datetime.now(UTC).isoformat(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> int:
    args = _parse_args()
    approved_report_supplied = args.approved_initial_alignment_report is not None
    approved_candidate_supplied = bool(args.approved_affine_candidate)
    if approved_report_supplied != approved_candidate_supplied:
        raise ValueError(
            "Approved initial-alignment report and candidate must be supplied together"
        )
    if args.stop_after_affine and approved_report_supplied:
        raise ValueError(
            "Affine review and approved-affine continuation are separate stages"
        )
    if args.working_resolution_um <= 0:
        raise ValueError("working resolution must be positive")
    if not args.brain_mask.exists() or not args.brain_mask.is_file():
        raise FileNotFoundError(f"User-provided brain mask is unavailable: {args.brain_mask}")
    if args.output_directory.exists() and any(args.output_directory.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.output_directory}")
    args.output_directory.mkdir(parents=True, exist_ok=True)
    _write_progress(args.output_directory, "loading_official_atlas")

    if args.locked_cache_only:
        atlas = _load_locked_cached_atlas(
            atlas_name=args.atlas,
            target_resolution_um=args.working_resolution_um,
            cache_root=args.cache_root,
            atlas_orientation=args.atlas_orientation,
        )
    else:
        source_atlas = BrainGlobeAtlas(args.atlas, check_latest=False, dask=True)
        if source_atlas.metadata["orientation"].casefold() != args.atlas_orientation.casefold():
            raise ValueError(
                f"Atlas orientation mismatch: metadata={source_atlas.metadata['orientation']}, "
                f"requested={args.atlas_orientation}"
            )
        atlas = _load_cached_atlas(
            source_atlas,
            target_resolution_um=args.working_resolution_um,
            cache_root=args.cache_root,
        )
    _write_progress(args.output_directory, "validating_and_normalizing_uploaded_mri_and_mask")

    raw_target_brain = _load_3d(args.target_brain)
    raw_target_mask = _load_3d(args.brain_mask)
    if raw_target_brain.shape != raw_target_mask.shape:
        raise ValueError("Target MRI and user-provided brain mask do not share one grid")

    harmonizer = RegistrationHarmonizationEngine()
    raw_subject_mask = harmonizer.validate_user_mask(raw_target_mask)
    atlas_mask = np.asarray(atlas.annotation) != 0
    normalized_raw_target_brain = harmonizer.normalize_mri(
        raw_target_brain,
        raw_subject_mask,
    )
    atlas_reference = harmonizer.normalize_mri(atlas.reference, atlas_mask)
    orientation_decision = harmonizer.verify_orientation(
        subject_mri=raw_target_brain,
        subject_mask=raw_subject_mask,
        declared_orientation=args.orientation,
        atlas_mri=atlas.reference,
        atlas_mask=atlas_mask,
        atlas_orientation=args.atlas_orientation,
    )

    n_processes = get_num_processes(min_free_cpu_cores=args.n_free_cpus)
    paths = Paths(str(args.output_directory))
    niftyreg_directory = args.output_directory / "niftyreg"
    niftyreg_paths = NiftyRegPaths(str(niftyreg_directory))
    niftyreg_args = Namespace(
        affine_n_steps=args.affine_n_steps,
        affine_use_n_steps=args.affine_use_n_steps,
        freeform_n_steps=args.freeform_n_steps,
        freeform_use_n_steps=args.freeform_use_n_steps,
        bending_energy_weight=args.bending_energy_weight,
        grid_spacing=args.grid_spacing,
        smoothing_sigma_reference=args.smoothing_sigma_reference,
        smoothing_sigma_floating=args.smoothing_sigma_floating,
        histogram_n_bins_floating=args.histogram_n_bins_floating,
        histogram_n_bins_reference=args.histogram_n_bins_reference,
    )
    registration_params = RegistrationParams(
        affine_n_steps=niftyreg_args.affine_n_steps,
        affine_use_n_steps=niftyreg_args.affine_use_n_steps,
        freeform_n_steps=niftyreg_args.freeform_n_steps,
        freeform_use_n_steps=niftyreg_args.freeform_use_n_steps,
        bending_energy_weight=niftyreg_args.bending_energy_weight,
        grid_spacing=niftyreg_args.grid_spacing,
        smoothing_sigma_reference=niftyreg_args.smoothing_sigma_reference,
        smoothing_sigma_floating=niftyreg_args.smoothing_sigma_floating,
        histogram_n_bins_floating=niftyreg_args.histogram_n_bins_floating,
        histogram_n_bins_reference=niftyreg_args.histogram_n_bins_reference,
    )

    save_nii(atlas.annotation, atlas.resolution, niftyreg_paths.annotations)
    save_nii(atlas.hemispheres, atlas.resolution, niftyreg_paths.hemispheres)
    save_nii(atlas_reference, atlas.resolution, niftyreg_paths.brain_filtered)
    target_mask_path = niftyreg_directory / "user_brain_mask.nii"
    atlas_mask_path = niftyreg_directory / "atlas_brain_mask.nii"
    save_nii(atlas_mask.astype(np.uint8), atlas.resolution, atlas_mask_path)

    _write_progress(args.output_directory, "verifying_anatomical_orientation")
    preflight_by_orientation = {
        candidate.orientation: candidate
        for candidate in orientation_decision.candidates
    }
    orientation_trials_directory = args.output_directory / "orientation_verification"
    orientation_trials_directory.mkdir(parents=True, exist_ok=True)
    orientation_trial_reports: list[dict[str, Any]] = []
    orientation_trial_runtime: dict[str, dict[str, Any]] = {}
    for orientation in orientation_decision.shortlisted_orientations:
        trial_directory = orientation_trials_directory / orientation
        trial_directory.mkdir(parents=True, exist_ok=True)
        trial_brain = harmonizer.map_orientation(
            normalized_raw_target_brain,
            source_orientation=orientation,
            target_orientation=args.atlas_orientation,
        )
        trial_mask = harmonizer.map_orientation(
            raw_subject_mask,
            source_orientation=orientation,
            target_orientation=args.atlas_orientation,
        )
        trial_brain_path = trial_directory / "subject_mri.nii"
        trial_mask_path = trial_directory / "subject_mask.nii"
        save_nii(trial_brain, atlas.resolution, trial_brain_path)
        save_nii(trial_mask.astype(np.uint8), atlas.resolution, trial_mask_path)

        trial_error: str | None = None
        try:
            trial_decision, trial_files, trial_failures = _run_affine_candidates(
                output_directory=trial_directory,
                registration_params=registration_params,
                reference_image_path=trial_brain_path,
                floating_image_path=niftyreg_paths.brain_filtered,
                target_mask_path=trial_mask_path,
                atlas_mask_path=atlas_mask_path,
                subject_mask=trial_mask,
                harmonizer=harmonizer,
                n_processes=n_processes,
            )
        except Exception as exc:
            trial_decision = None
            trial_files = {}
            trial_failures = []
            trial_error = f"{type(exc).__name__}: {exc}"

        orientation_trial_runtime[orientation] = {
            "decision": trial_decision,
            "candidate_files": trial_files,
            "candidate_failures": trial_failures,
        }
        orientation_trial_reports.append(
            {
                "orientation": orientation,
                "preflight": preflight_by_orientation[orientation].to_dict(),
                "affine_selection": (
                    trial_decision.to_dict() if trial_decision is not None else None
                ),
                "candidate_command_failures": trial_failures,
                "error": trial_error,
            }
        )

    orientation_affine_selection = harmonizer.select_orientation_after_affine(
        preflight=orientation_decision,
        affine_decisions={
            orientation: runtime["decision"]
            for orientation, runtime in orientation_trial_runtime.items()
            if runtime["decision"] is not None
        },
    )
    selected_orientation = orientation_affine_selection.selected_orientation

    orientation_report = orientation_decision.to_dict()
    orientation_report.update(
        {
            "affine_confirmation_required": orientation_decision.metadata_suspicious,
            "affine_trials": orientation_trial_reports,
            "affine_confirmed_selection": orientation_affine_selection.to_dict(),
            "selected_orientation": selected_orientation,
            "header_orientation_changed": (
                selected_orientation is not None
                and selected_orientation != orientation_decision.declared_orientation
            ),
            "selection_basis": (
                "anatomical preflight creates only proper-rotation hypotheses; masked "
                "affine evidence must materially outperform the declared route before "
                "the declared orientation can be changed"
            ),
        }
    )
    report_path = args.output_directory / "registration_harmonization.json"
    if selected_orientation is None:
        report = {
            "status": "orientation_or_affine_rejected",
            "mask_source": "mandatory_user_upload",
            "mask_estimated_by_backend": False,
            "policy": asdict(harmonizer.policy),
            "orientation_verification": orientation_report,
            "affine_selection": None,
            "deformable_registration": None,
            "final_registration": None,
        }
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        _write_progress(args.output_directory, "labels_withheld_after_orientation_qc")
        raise RuntimeError(
            "No anatomically valid orientation hypothesis passed masked affine QC; "
            f"atlas labels were withheld. Inspect {report_path}"
        )

    selected_runtime = orientation_trial_runtime[selected_orientation]
    decision = selected_runtime["decision"]
    candidate_files = selected_runtime["candidate_files"]
    candidate_failures = selected_runtime["candidate_failures"]
    if decision is None:
        raise RuntimeError("Selected orientation is missing its affine decision")

    if args.approved_initial_alignment_report is not None:
        (
            approved_orientation,
            approved_decision,
            approved_candidate_files,
            approved_orientation_report,
        ) = _approved_affine_context(
            report_path=args.approved_initial_alignment_report,
            candidate_name=str(args.approved_affine_candidate),
        )
        if approved_orientation != selected_orientation:
            raise RuntimeError(
                "Current anatomical orientation no longer matches the approved "
                "initial-alignment evidence"
            )
        if approved_orientation_report.get("selected_orientation") != selected_orientation:
            raise RuntimeError("Approved orientation evidence is internally inconsistent")
        decision = approved_decision
        candidate_files = approved_candidate_files
        candidate_failures = []
        orientation_report["approved_initial_alignment"] = {
            "report_path": str(args.approved_initial_alignment_report.resolve()),
            "candidate_name": str(args.approved_affine_candidate),
            "exact_approved_affine_reused": True,
        }

    if args.stop_after_affine:
        accepted_candidates = sorted(
            (candidate for candidate in decision.candidates if candidate.accepted),
            key=lambda candidate: (candidate.score, candidate.overlap.dice),
            reverse=True,
        )
        review_candidates: list[dict[str, Any]] = []
        for candidate in accepted_candidates[:3]:
            files = candidate_files.get(candidate.name)
            if files is None:
                continue
            subject_mri_path = (
                orientation_trials_directory
                / selected_orientation
                / "subject_mri.nii"
            )
            subject_mask_path = (
                orientation_trials_directory
                / selected_orientation
                / "subject_mask.nii"
            )
            artifact_paths = {
                "affine_path": files["affine"],
                "registered_atlas_path": files["image"],
                "transformed_atlas_mask_path": files["mask"],
                "subject_mri_path": subject_mri_path,
                "subject_mask_path": subject_mask_path,
            }
            review_candidates.append(
                {
                    **candidate.to_dict(),
                    **{key: str(path) for key, path in artifact_paths.items()},
                    "artifact_sha256": {
                        key: _sha256_file(path) for key, path in artifact_paths.items()
                    },
                }
            )

        report = {
            "status": (
                "awaiting_user_initial_alignment_review"
                if review_candidates
                else "initial_alignment_rejected_by_qc"
            ),
            "mask_source": "mandatory_user_upload",
            "mask_estimated_by_backend": False,
            "policy": asdict(harmonizer.policy),
            "orientation_verification": orientation_report,
            "affine_selection": decision.to_dict(),
            "candidate_command_failures": candidate_failures,
            "review_candidates": review_candidates,
            "review_policy": {
                "technical_trials_evaluated": len(decision.candidates),
                "maximum_candidates_shown": 3,
                "shown_candidates": len(review_candidates),
                "selection": (
                    "Only candidates passing mask overlap, no-reflection, scale, "
                    "compression, expansion, and directional-distortion QC are shown; "
                    "accepted candidates are ordered by the predeclared affine score."
                ),
            },
            "deformable_registration": None,
            "labels_generated": False,
        }
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        _write_progress(
            args.output_directory,
            "awaiting_user_initial_alignment_review"
            if review_candidates
            else "initial_alignment_rejected_by_qc",
        )
        return 0

    target_brain = harmonizer.map_orientation(
        normalized_raw_target_brain,
        source_orientation=selected_orientation,
        target_orientation=args.atlas_orientation,
    )
    subject_mask = harmonizer.map_orientation(
        raw_subject_mask,
        source_orientation=selected_orientation,
        target_orientation=args.atlas_orientation,
    )
    save_nii(target_brain, atlas.resolution, niftyreg_paths.downsampled_brain)
    save_nii(target_brain, atlas.resolution, niftyreg_paths.downsampled_filtered)
    save_nii(subject_mask.astype(np.uint8), atlas.resolution, target_mask_path)

    spacing_mm = tuple(float(value) / 1000.0 for value in atlas.resolution)
    native_sampling_input_um = tuple(
        float(value)
        for value in (
            args.native_sampling_um
            if args.native_sampling_um is not None
            else atlas.resolution
        )
    )
    native_sampling_atlas_um = harmonizer.map_axis_values(
        native_sampling_input_um,
        source_orientation=selected_orientation,
        target_orientation=args.atlas_orientation,
    )
    resolution_spec = harmonizer.plan_resolution_aware_deformation(
        native_sampling_mm=tuple(value / 1000.0 for value in native_sampling_atlas_um),
        working_spacing_mm=spacing_mm,
        base_grid_spacing=args.grid_spacing,
    )
    resolution_matched_atlas_path = Path(niftyreg_paths.brain_filtered)
    if resolution_spec.adaptation_enabled:
        resolution_matched_atlas = harmonizer.resolution_match_atlas_intensity(
            atlas_reference,
            atlas_mask,
            specification=resolution_spec,
        )
        resolution_matched_atlas_path = (
            niftyreg_directory / "resolution_matched_atlas_reference.nii"
        )
        save_nii(
            resolution_matched_atlas,
            atlas.resolution,
            resolution_matched_atlas_path,
        )
    constraint_spec = NiftyRegDeformableConstraintSpec(
        intensity_weight=1.0 - args.mask_distance_weight,
        mask_distance_weight=args.mask_distance_weight,
        mask_distance_clip_mm=args.mask_distance_clip_mm,
        mask_support_margin_mm=args.deformable_mask_margin_mm,
    )
    subject_support_mask = harmonizer.registration_support_mask(
        subject_mask,
        spacing_mm=spacing_mm,
        margin_mm=constraint_spec.mask_support_margin_mm,
    )
    atlas_support_mask = harmonizer.registration_support_mask(
        atlas_mask,
        spacing_mm=spacing_mm,
        margin_mm=constraint_spec.mask_support_margin_mm,
    )
    deformable_target_mask_path = (
        niftyreg_directory / "user_deformable_support_mask.nii"
    )
    deformable_atlas_mask_path = (
        niftyreg_directory / "atlas_deformable_support_mask.nii"
    )
    save_nii(
        subject_support_mask.astype(np.uint8),
        atlas.resolution,
        deformable_target_mask_path,
    )
    save_nii(
        atlas_support_mask.astype(np.uint8),
        atlas.resolution,
        deformable_atlas_mask_path,
    )
    reference_multichannel_path = Path(niftyreg_paths.downsampled_filtered)
    floating_multichannel_path = resolution_matched_atlas_path
    subject_mask_distance_path: Path | None = None
    atlas_mask_distance_path: Path | None = None
    if constraint_spec.uses_mask_distance_channel:
        subject_mask_distance = harmonizer.signed_mask_distance_channel(
            subject_mask,
            spacing_mm=spacing_mm,
            clip_distance_mm=constraint_spec.mask_distance_clip_mm,
        )
        atlas_mask_distance = harmonizer.signed_mask_distance_channel(
            atlas_mask,
            spacing_mm=spacing_mm,
            clip_distance_mm=constraint_spec.mask_distance_clip_mm,
        )
        subject_mask_distance_path = (
            niftyreg_directory / "user_mask_signed_distance.nii"
        )
        atlas_mask_distance_path = niftyreg_directory / "atlas_mask_signed_distance.nii"
        save_nii(subject_mask_distance, atlas.resolution, subject_mask_distance_path)
        save_nii(atlas_mask_distance, atlas.resolution, atlas_mask_distance_path)
        reference_multichannel_path = (
            niftyreg_directory / "deformable_subject_multichannel.nii"
        )
        floating_multichannel_path = (
            niftyreg_directory / "deformable_atlas_multichannel.nii"
        )
        _save_deformable_multichannel_image(
            intensity_path=niftyreg_paths.downsampled_filtered,
            mask_distance_channel=subject_mask_distance,
            output_path=reference_multichannel_path,
        )
        _save_deformable_multichannel_image(
            intensity_path=resolution_matched_atlas_path,
            mask_distance_channel=atlas_mask_distance,
            output_path=floating_multichannel_path,
        )
    to_tiff(scale_and_convert_to_16_bits(target_brain), paths.downsampled_brain_path)

    report: dict[str, Any] = {
        "status": "affine_rejected" if not decision.accepted else "affine_accepted",
        "mask_source": "mandatory_user_upload",
        "mask_estimated_by_backend": False,
        "intensity_preprocessing": (
            "mask_aware_3d_percentile_normalization; BrainGlobe plane-wise microscopy "
            "filter intentionally skipped"
        ),
        "policy": asdict(harmonizer.policy),
        "orientation_verification": orientation_report,
        "affine_selection": decision.to_dict(),
        "candidate_command_failures": candidate_failures,
        "deformable_registration": {
            "initialization_source": (
                "exact_user_approved_affine"
                if args.approved_initial_alignment_report is not None
                else "automatic_qc_accepted_affines"
            ),
            "approved_affine_candidate": (
                str(args.approved_affine_candidate)
                if args.approved_initial_alignment_report is not None
                else None
            ),
            "selection_strategy": (
                "retain intensity-only and mask-supported NMI for every accepted "
                "affine initialization; add at most two evidence-selected metrics to "
                "the strongest affine start; reject implausible Jacobian or residual "
                "displacement fields; rank forward-QC candidates; require independent "
                "reverse-registration round trips; then fuse up to four fully approved "
                "label maps and suppress regions without strict-majority support"
            ),
            "unconstrained_intensity_baseline_retained": True,
            "mask_supported_variant_enabled": True,
            "adaptive_similarity_enabled": True,
            "adaptive_similarity": None,
            "deformation_plausibility_enabled": True,
            "inverse_consistency_required": True,
            "validated_reverse_transform_reused_for_standard_space": True,
            "registration_uncertainty_required": True,
            "uncertainty_candidate_limit": (
                harmonizer.policy.maximum_uncertainty_candidates
            ),
            "reference_source_mask_path": str(target_mask_path),
            "floating_source_mask_path": str(atlas_mask_path),
            "reference_support_mask_path": str(deformable_target_mask_path),
            "floating_support_mask_path": str(deformable_atlas_mask_path),
            "mask_supported_reference_image_path": str(
                reference_multichannel_path
            ),
            "mask_supported_floating_image_path": str(
                floating_multichannel_path
            ),
            "resolution_aware_deformation": {
                "native_sampling_input_um": list(native_sampling_input_um),
                "native_sampling_input_source": (
                    "acquisition_profile"
                    if args.native_sampling_um is not None
                    else "working_grid_fallback"
                ),
                "native_sampling_in_atlas_axes_um": list(
                    native_sampling_atlas_um
                ),
                "resolution_matched_atlas_path": str(
                    resolution_matched_atlas_path
                ),
                **resolution_spec.to_dict(),
            },
            "reference_mask_distance_path": (
                str(subject_mask_distance_path)
                if subject_mask_distance_path is not None
                else None
            ),
            "floating_mask_distance_path": (
                str(atlas_mask_distance_path)
                if atlas_mask_distance_path is not None
                else None
            ),
            **constraint_spec.to_dict(),
        },
        "final_registration": None,
        "registration_uncertainty": None,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not decision.accepted or decision.selected_candidate_name is None:
        _write_progress(args.output_directory, "labels_withheld_after_affine_qc")
        raise RuntimeError(
            "Automatic affine initialization failed QC; atlas labels were withheld. "
            f"Inspect {report_path}"
        )

    _write_progress(args.output_directory, "evaluating_controlled_deformable_retries")
    (
        deformable_reports,
        selected_attempt,
        adaptive_similarity,
        validated_attempts,
    ) = _run_deformable_attempts(
        output_directory=args.output_directory,
        decision=decision,
        candidate_files=candidate_files,
        niftyreg_paths=niftyreg_paths,
        registration_params=registration_params,
        exact_atlas_mask_path=atlas_mask_path,
        reference_support_mask_path=deformable_target_mask_path,
        floating_support_mask_path=deformable_atlas_mask_path,
        reference_multichannel_path=reference_multichannel_path,
        floating_multichannel_path=floating_multichannel_path,
        resolution_matched_atlas_path=resolution_matched_atlas_path,
        constraint_spec=constraint_spec,
        resolution_spec=resolution_spec,
        subject_mask=subject_mask,
        target_brain=target_brain,
        spacing_mm=spacing_mm,
        harmonizer=harmonizer,
        n_processes=n_processes,
    )
    report["deformable_attempts"] = deformable_reports
    report["deformable_registration"]["adaptive_similarity"] = (
        adaptive_similarity.to_dict()
    )
    report["selected_final_attempt"] = (
        selected_attempt["name"] if selected_attempt is not None else None
    )
    if selected_attempt is None:
        report["status"] = "labels_withheld"
        report["final_registration"] = None
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        _write_progress(args.output_directory, "labels_withheld_after_deformable_qc")
        raise RuntimeError(
            "Every controlled deformable attempt failed final QC; atlas labels were withheld. "
            f"Inspect {report_path}"
        )

    selected_report = next(
        item
        for item in deformable_reports
        if item.get("attempt_name") == selected_attempt["name"]
    )
    _write_progress(args.output_directory, "evaluating_registration_uncertainty")
    try:
        uncertainty_assessment, uncertainty_artifacts = (
            _run_registration_uncertainty(
                output_directory=args.output_directory,
                validated_artifacts=validated_attempts,
                selected_artifact=selected_attempt,
                niftyreg_paths=niftyreg_paths,
                registration_params=registration_params,
                subject_mask=subject_mask,
                harmonizer=harmonizer,
                n_processes=n_processes,
            )
        )
    except Exception as exc:
        report["status"] = "labels_withheld_uncertainty"
        report["final_registration"] = selected_report["assessment"]
        report["registration_uncertainty"] = {
            "accepted": False,
            "reasons": [
                "Registration uncertainty could not be evaluated: "
                f"{type(exc).__name__}: {exc}"
            ],
        }
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        _write_progress(args.output_directory, "labels_withheld_after_uncertainty_qc")
        raise RuntimeError(
            "Registration uncertainty could not be evaluated; atlas labels were "
            f"withheld. Inspect {report_path}"
        ) from exc

    report["registration_uncertainty"] = {
        **uncertainty_assessment.to_dict(),
        "artifacts": uncertainty_artifacts,
    }
    if not uncertainty_assessment.accepted:
        report["status"] = "labels_withheld_uncertainty"
        report["final_registration"] = selected_report["assessment"]
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        _write_progress(args.output_directory, "labels_withheld_after_uncertainty_qc")
        raise RuntimeError(
            "QC-approved registrations do not agree sufficiently for label release; "
            f"atlas labels were withheld. Inspect {report_path}"
        )

    report["status"] = "labels_approved"
    report["final_registration"] = selected_report["assessment"]
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    shutil.copyfile(selected_attempt["affine"], niftyreg_paths.affine_matrix_path)
    shutil.copyfile(
        selected_attempt["affine_image"],
        niftyreg_paths.affine_registered_atlas_brain_path,
    )
    shutil.copyfile(
        selected_attempt["control_points"],
        niftyreg_paths.control_point_file_path,
    )
    shutil.copyfile(
        selected_attempt["registered_reference"],
        niftyreg_paths.freeform_registered_atlas_brain_path,
    )
    shutil.copyfile(selected_attempt["deformation"], niftyreg_paths.deformation_field)
    shutil.copyfile(
        selected_attempt["registered_mask"],
        niftyreg_directory / "registered_atlas_mask.nii",
    )
    shutil.copyfile(
        selected_attempt["jacobian"],
        niftyreg_directory / "jacobian_determinant.nii",
    )
    inverse_artifacts = selected_attempt["inverse_consistency_artifacts"]
    shutil.copyfile(
        inverse_artifacts["inverse_affine_path"],
        niftyreg_paths.invert_affine_matrix_path,
    )
    shutil.copyfile(
        inverse_artifacts["reverse_control_point_path"],
        niftyreg_paths.inverse_control_point_file_path,
    )
    shutil.copyfile(
        inverse_artifacts["reverse_registered_subject_path"],
        niftyreg_paths.inverse_freeform_registered_atlas_brain_path,
    )

    brain_reg = BrainRegistration(
        niftyreg_paths,
        registration_params,
        n_processes=n_processes,
    )

    _write_progress(args.output_directory, "publishing_qc_approved_labels")
    brain_reg.segment()
    brain_reg.register_hemispheres()
    brain_reg.transform_to_standard_space(
        niftyreg_paths.downsampled_brain,
        niftyreg_paths.downsampled_brain_standard_space,
    )

    registered_atlas = _load_3d(Path(niftyreg_paths.registered_atlas_path)).astype(
        np.uint32, copy=False
    )
    to_tiff(registered_atlas, paths.registered_atlas)
    atlas_remapped = bg.map_stack_to(
        args.atlas_orientation,
        selected_orientation,
        registered_atlas,
    ).astype(np.uint32, copy=False)
    to_tiff(atlas_remapped, paths.registered_atlas_original_orientation)
    to_tiff(
        _load_3d(Path(niftyreg_paths.registered_hemispheres_img_path)).astype(
            np.uint8, copy=False
        ),
        paths.registered_hemispheres,
    )
    to_tiff(
        _load_3d(Path(niftyreg_paths.downsampled_brain_standard_space)).astype(
            np.uint16, copy=False
        ),
        paths.downsampled_brain_standard_space,
    )
    deformation_image = np.asarray(load_any(niftyreg_paths.deformation_field))
    to_tiff(
        deformation_image[..., 0, 0].astype(np.float32, copy=False),
        paths.deformation_field_0,
    )
    to_tiff(
        deformation_image[..., 0, 1].astype(np.float32, copy=False),
        paths.deformation_field_1,
    )
    to_tiff(
        deformation_image[..., 0, 2].astype(np.float32, copy=False),
        paths.deformation_field_2,
    )
    calculate_volumes(
        atlas,
        paths.registered_atlas,
        paths.registered_hemispheres,
        paths.volume_csv_path,
        left_hemisphere_value=atlas.left_hemisphere_value,
        right_hemisphere_value=atlas.right_hemisphere_value,
        brain_geometry="full",
    )
    boundaries(paths.registered_atlas, paths.boundaries_file_path)
    _write_progress(args.output_directory, "completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
