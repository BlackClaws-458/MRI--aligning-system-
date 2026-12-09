from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from app.engines.acquisition_harmonization_engine import AcquisitionHarmonizationResult
from app.engines.nifti_reader_engine import NiftiMetadataResult


CCFV3_RESOLUTIONS_UM = (25, 50, 100)
ALLOWED_NIFTI_EXTENSIONS = (".nii", ".nii.gz")
_OPPOSITE_AXIS_CODE = {
    "R": "l",
    "L": "r",
    "A": "p",
    "P": "a",
    "S": "i",
    "I": "s",
}
_ORIGIN_AXIS_FAMILY = {
    "a": "sagittal",
    "p": "sagittal",
    "s": "vertical",
    "i": "vertical",
    "l": "frontal",
    "r": "frontal",
}


class BrainGlobeRegistrationError(Exception):
    """Base error for the isolated BrainGlobe registration route."""


class BrainGlobePlanningError(BrainGlobeRegistrationError):
    """Raised when acquisition geometry cannot produce a safe route plan."""


class BrainGlobeRuntimeError(BrainGlobeRegistrationError):
    """Raised when the official BrainGlobe runtime cannot complete a run."""


@dataclass(frozen=True)
class BrainGlobeParameters:
    """Pinned BrainGlobe/NiftyReg parameters for the first faithful proof."""

    affine_n_steps: int = 6
    affine_use_n_steps: int = 5
    freeform_n_steps: int = 6
    freeform_use_n_steps: int = 4
    bending_energy_weight: float = 0.95
    grid_spacing: float = -10.0
    smoothing_sigma_reference: float = -1.0
    smoothing_sigma_floating: float = -1.0
    histogram_n_bins_floating: int = 128
    histogram_n_bins_reference: int = 128


@dataclass(frozen=True)
class BrainGlobeRoutePlan:
    """Automatic replacement for the choices BrainGlobe normally asks of a user."""

    atlas_name: str
    atlas_resolution_um: int
    atlas_orientation: str
    native_atlas_resolution_um: float
    atlas_modality: str
    atlas_preparation: str
    source_orientation: str
    working_orientation: str
    source_voxel_sizes_um: tuple[float, float, float]
    source_effective_sampling_um: tuple[float, float, float]
    native_sampling_in_working_axes_um: tuple[float, float, float]
    source_thick_axis_index: int
    working_thick_axis_index: int
    slice_thickness_um: float
    source_anisotropy_ratio: float
    working_voxel_sizes_um: tuple[float, float, float]
    effective_resolution_um: float
    resolution_tier: str
    allowed_detail_level: str
    brain_geometry: str
    backend: str
    preprocessing: str
    parameters: BrainGlobeParameters
    warnings: tuple[str, ...]

    @property
    def working_spacing_mm(self) -> tuple[float, float, float]:
        return tuple(value / 1000.0 for value in self.working_voxel_sizes_um)  # type: ignore[return-value]

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["source_voxel_sizes_um"] = list(self.source_voxel_sizes_um)
        result["source_effective_sampling_um"] = list(
            self.source_effective_sampling_um
        )
        result["native_sampling_in_working_axes_um"] = list(
            self.native_sampling_in_working_axes_um
        )
        result["working_voxel_sizes_um"] = list(self.working_voxel_sizes_um)
        result["working_spacing_mm"] = list(self.working_spacing_mm)
        result["warnings"] = list(self.warnings)
        result["policy_status"] = "experimental_brainreg_route_not_for_production"
        return result


@dataclass(frozen=True)
class BrainGlobeRegistrationResult:
    case_id: str
    output_directory: str
    prepared_mri_path: str
    prepared_mask_path: str
    transformed_labels_path: str
    consensus_labels_path: str | None
    registered_reference_path: str
    affine_transform_path: str
    control_point_path: str
    deformation_field_path: str | None
    harmonization_report_path: str | None
    registration_confidence_path: str | None
    registration_uncertainty_path: str | None
    region_confidence_path: str | None
    summary_path: str
    stdout_log_path: str
    stderr_log_path: str


class BrainGlobeRoutePlanner:
    """Builds conservative BrainGlobe routes from the harmonization profile."""

    def __init__(
        self,
        *,
        resolutions_um: Sequence[int] = CCFV3_RESOLUTIONS_UM,
        parameters: BrainGlobeParameters | None = None,
    ) -> None:
        cleaned = tuple(sorted({int(value) for value in resolutions_um}))
        if not cleaned or any(value <= 0 for value in cleaned):
            raise ValueError("BrainGlobe atlas resolutions must contain positive integers")
        self.resolutions_um = cleaned
        self.parameters = parameters or BrainGlobeParameters()

    def create_plan(
        self,
        *,
        source_metadata: NiftiMetadataResult,
        harmonization: AcquisitionHarmonizationResult,
    ) -> BrainGlobeRoutePlan:
        effective_resolution_um = max(
            harmonization.slice_thickness_mm,
            *harmonization.source_spacing_mm,
        ) * 1000.0
        atlas_resolution_um = self._select_resolution(effective_resolution_um)
        return self.create_atlas_plan(
            source_metadata=source_metadata,
            harmonization=harmonization,
            atlas_name=f"allen_mouse_{atlas_resolution_um}um",
            native_atlas_resolution_um=atlas_resolution_um,
            working_resolution_um=atlas_resolution_um,
            atlas_orientation="asr",
            atlas_modality="serial_two_photon_tomography",
        )

    def create_atlas_plan(
        self,
        *,
        source_metadata: NiftiMetadataResult,
        harmonization: AcquisitionHarmonizationResult,
        atlas_name: str,
        native_atlas_resolution_um: float,
        working_resolution_um: int,
        atlas_orientation: str = "asr",
        atlas_modality: str = "unknown",
    ) -> BrainGlobeRoutePlan:
        """Create a route for an explicit atlas while retaining acquisition safeguards."""

        if not harmonization.registration_allowed:
            raise BrainGlobePlanningError(
                "Acquisition harmonization blocked registration; BrainGlobe must not override that decision"
            )
        clean_atlas_name = str(atlas_name).strip()
        if not clean_atlas_name or any(value in clean_atlas_name for value in ("/", "\\", "..")):
            raise BrainGlobePlanningError("BrainGlobe atlas_name is invalid")
        if (
            not math.isfinite(float(native_atlas_resolution_um))
            or float(native_atlas_resolution_um) <= 0
            or int(working_resolution_um) <= 0
        ):
            raise BrainGlobePlanningError("Atlas resolutions must be positive and finite")
        self._validate_brainreg_orientation(atlas_orientation)

        source_orientation = self._brainreg_origin_orientation(source_metadata.orientation)
        effective_resolution_um = max(
            harmonization.slice_thickness_mm,
            *harmonization.source_spacing_mm,
        ) * 1000.0
        working_sizes = (float(working_resolution_um),) * 3
        source_voxel_sizes_um = tuple(
            float(value) * 1000.0 for value in harmonization.source_spacing_mm
        )
        source_effective_sampling_um_values = list(source_voxel_sizes_um)
        source_effective_sampling_um_values[harmonization.thick_axis_index] = max(
            source_effective_sampling_um_values[harmonization.thick_axis_index],
            float(harmonization.slice_thickness_mm) * 1000.0,
        )
        source_effective_sampling_um = tuple(source_effective_sampling_um_values)
        working_orientation = "lpi"
        native_sampling_in_working_axes_um = self._map_axis_values(
            source_effective_sampling_um,
            source_orientation=source_orientation,
            target_orientation=working_orientation,
        )
        working_thick_axis_index = int(
            np.argmax(np.asarray(native_sampling_in_working_axes_um))
        )
        native_resolution = float(native_atlas_resolution_um)
        atlas_preparation = (
            "native"
            if math.isclose(native_resolution, float(working_resolution_um), rel_tol=0.0, abs_tol=1e-6)
            else "resampled_to_working_resolution"
        )

        warnings = list(harmonization.warnings)
        if effective_resolution_um > float(working_resolution_um) * 1.001:
            warnings.append(
                f"The {int(working_resolution_um)} um working atlas grid is finer than the "
                "effective acquired resolution; resampling will not restore missing anatomy."
            )
        if atlas_preparation != "native":
            warnings.append(
                f"The official {clean_atlas_name} atlas is harmonized from "
                f"{native_resolution:g} um to {int(working_resolution_um)} um before registration; "
                "intensity data use anti-aliased averaging and labels use nearest-neighbor sampling."
            )

        return BrainGlobeRoutePlan(
            atlas_name=clean_atlas_name,
            atlas_resolution_um=int(working_resolution_um),
            atlas_orientation=str(atlas_orientation).casefold(),
            native_atlas_resolution_um=native_resolution,
            atlas_modality=str(atlas_modality).strip() or "unknown",
            atlas_preparation=atlas_preparation,
            source_orientation=source_orientation,
            working_orientation=working_orientation,
            source_voxel_sizes_um=source_voxel_sizes_um,
            source_effective_sampling_um=source_effective_sampling_um,
            native_sampling_in_working_axes_um=native_sampling_in_working_axes_um,
            source_thick_axis_index=harmonization.thick_axis_index,
            working_thick_axis_index=working_thick_axis_index,
            slice_thickness_um=float(harmonization.slice_thickness_mm) * 1000.0,
            source_anisotropy_ratio=harmonization.anisotropy_ratio,
            working_voxel_sizes_um=working_sizes,
            effective_resolution_um=effective_resolution_um,
            resolution_tier=harmonization.resolution_tier,
            allowed_detail_level=harmonization.allowed_detail_level,
            brain_geometry="full",
            backend="niftyreg",
            preprocessing="skip",
            parameters=self.parameters,
            warnings=tuple(warnings),
        )

    def _map_axis_values(
        self,
        values: Sequence[float],
        *,
        source_orientation: str,
        target_orientation: str,
    ) -> tuple[float, float, float]:
        source_families = tuple(_ORIGIN_AXIS_FAMILY[value] for value in source_orientation)
        target_families = tuple(_ORIGIN_AXIS_FAMILY[value] for value in target_orientation)
        order = tuple(source_families.index(family) for family in target_families)
        return tuple(float(values[index]) for index in order)  # type: ignore[return-value]

    def _select_resolution(self, effective_resolution_um: float) -> int:
        if not math.isfinite(effective_resolution_um) or effective_resolution_um <= 0:
            raise BrainGlobePlanningError("Effective acquisition resolution must be positive and finite")
        for resolution in self.resolutions_um:
            if effective_resolution_um <= resolution * 1.001:
                return resolution
        return self.resolutions_um[-1]

    def _brainreg_origin_orientation(self, axis_codes: Sequence[str]) -> str:
        if len(axis_codes) != 3:
            raise BrainGlobePlanningError("BrainGlobe requires exactly three anatomical axes")

        normalized = tuple(str(value).upper().strip() for value in axis_codes)
        try:
            origin_codes = tuple(_OPPOSITE_AXIS_CODE[value] for value in normalized)
        except KeyError as exc:
            raise BrainGlobePlanningError(
                f"Unsupported or unknown NIfTI orientation code: {exc.args[0]}"
            ) from exc

        axis_families = [
            {"R", "L"},
            {"A", "P"},
            {"S", "I"},
        ]
        if any(sum(value in family for value in normalized) != 1 for family in axis_families):
            raise BrainGlobePlanningError(
                "NIfTI orientation must contain one left-right, one anterior-posterior, "
                "and one superior-inferior axis"
            )
        return "".join(origin_codes)

    def _validate_brainreg_orientation(self, orientation: str) -> None:
        values = tuple(str(value).casefold() for value in orientation)
        if len(values) != 3:
            raise BrainGlobePlanningError("BrainGlobe atlas orientation must contain three axes")
        try:
            families = tuple(_ORIGIN_AXIS_FAMILY[value] for value in values)
        except KeyError as exc:
            raise BrainGlobePlanningError(
                f"Unsupported BrainGlobe atlas orientation code: {exc.args[0]}"
            ) from exc
        if len(set(families)) != 3:
            raise BrainGlobePlanningError("BrainGlobe atlas orientation repeats an anatomical axis")


class BrainGlobeRegistrationEngine:
    """Runs one isolated, official BrainGlobe/NiftyReg experiment."""

    def __init__(
        self,
        *,
        results_root: str | Path,
        brainreg_executable: str | Path,
        brainglobe_config_dir: str | Path,
        process_runner: Callable[..., Any] | None = None,
        nibabel_module: Any | None = None,
        n_free_cpus: int = 2,
        python_executable: str | Path | None = None,
        harmonized_runner_script: str | Path | None = None,
        atlas_cache_root: str | Path | None = None,
    ) -> None:
        self.results_root = Path(results_root)
        self.brainreg_executable = Path(brainreg_executable)
        self.brainglobe_config_dir = Path(brainglobe_config_dir)
        self.process_runner = process_runner or subprocess.run
        self._nibabel_module = nibabel_module
        self.n_free_cpus = int(n_free_cpus)
        self.python_executable = Path(python_executable) if python_executable else (
            self.brainreg_executable.parent / "python.exe"
        )
        self.harmonized_runner_script = (
            Path(harmonized_runner_script)
            if harmonized_runner_script
            else Path(__file__).resolve().parents[2] / "tools" / "run_harmonized_brainglobe_core.py"
        )
        self.atlas_cache_root = (
            Path(atlas_cache_root)
            if atlas_cache_root
            else self.brainglobe_config_dir.parent / "harmonized_atlases"
        )
        if self.n_free_cpus < 0:
            raise ValueError("n_free_cpus must not be negative")

    def run(
        self,
        *,
        case_id: str,
        source_mri_path: str | Path,
        brain_mask_path: str | Path,
        plan: BrainGlobeRoutePlan,
        output_directory: str | Path | None = None,
        approved_initial_alignment_report: str | Path | None = None,
        approved_affine_candidate: str | None = None,
        locked_cache_only: bool = False,
    ) -> BrainGlobeRegistrationResult:
        clean_case_id = self._validated_case_id(case_id)
        source_path = self._validated_nifti_path(source_mri_path, "source MRI")
        mask_path = self._validated_nifti_path(brain_mask_path, "brain mask")
        self._validate_runtime(plan)

        approved_report_supplied = approved_initial_alignment_report is not None
        approved_candidate_supplied = bool(approved_affine_candidate)
        if approved_report_supplied != approved_candidate_supplied:
            raise BrainGlobeRuntimeError(
                "Approved initial-alignment report and candidate must be supplied together"
            )
        if (approved_report_supplied or locked_cache_only) and (
            plan.atlas_preparation != "resampled_to_working_resolution"
        ):
            raise BrainGlobeRuntimeError(
                "Approved-affine continuation requires the harmonized BrainGlobe runner"
            )
        case_results_root = (self.results_root / f"case_{clean_case_id}").resolve()
        selected_output = (
            Path(output_directory).resolve()
            if output_directory is not None
            else case_results_root
        )
        try:
            selected_output.relative_to(case_results_root)
        except ValueError as exc:
            raise BrainGlobeRuntimeError(
                "BrainGlobe output directory must remain inside the case result folder"
            ) from exc
        output_directory = selected_output
        if output_directory.exists() and any(output_directory.iterdir()):
            raise BrainGlobeRuntimeError(
                f"BrainGlobe proof output already exists and will not be overwritten: {output_directory}"
            )
        output_directory.mkdir(parents=True, exist_ok=True)

        prepared_mri_path = output_directory / "prepared_mri.nii.gz"
        prepared_mask_path = output_directory / "prepared_mask.nii.gz"
        working_orientation = self._prepare_working_volume(
            source_path=source_path,
            mask_path=mask_path,
            output_mri_path=prepared_mri_path,
            output_mask_path=prepared_mask_path,
            spacing_mm=plan.working_spacing_mm,
        )
        if working_orientation != plan.working_orientation:
            raise BrainGlobeRuntimeError(
                f"Prepared volume orientation is {working_orientation}, expected {plan.working_orientation}"
            )

        brainreg_output = output_directory / "brainreg"
        if approved_initial_alignment_report is not None:
            command = self.build_approved_continuation_command(
                prepared_mri_path=prepared_mri_path,
                prepared_mask_path=prepared_mask_path,
                output_directory=brainreg_output,
                plan=plan,
                approved_initial_alignment_report=approved_initial_alignment_report,
                approved_affine_candidate=str(approved_affine_candidate),
                locked_cache_only=locked_cache_only,
            )
        else:
            command = self.build_command(
                prepared_mri_path=prepared_mri_path,
                prepared_mask_path=prepared_mask_path,
                output_directory=brainreg_output,
                plan=plan,
            )
            if locked_cache_only:
                command.append("--locked-cache-only")
        environment = os.environ.copy()
        environment["BRAINGLOBE_CONFIG_DIR"] = str(self.brainglobe_config_dir.resolve())
        completed = self.process_runner(
            command,
            check=False,
            capture_output=True,
            text=True,
            env=environment,
        )

        stdout_log_path = output_directory / "brainreg.stdout.log"
        stderr_log_path = output_directory / "brainreg.stderr.log"
        stdout_log_path.write_text(str(getattr(completed, "stdout", "") or ""), encoding="utf-8")
        stderr_log_path.write_text(str(getattr(completed, "stderr", "") or ""), encoding="utf-8")
        if int(getattr(completed, "returncode", 1)) != 0:
            harmonization_report = brainreg_output / "registration_harmonization.json"
            qc_failure = self._harmonization_qc_failure(harmonization_report)
            if qc_failure is not None:
                raise BrainGlobeRuntimeError(qc_failure)
            raise BrainGlobeRuntimeError(
                f"Official BrainGlobe registration failed; inspect {stderr_log_path}"
            )

        niftyreg_directory = brainreg_output / "niftyreg"
        source_outputs = {
            "labels": niftyreg_directory / "registered_atlas.nii",
            "registered_reference": niftyreg_directory / "freeform_registered_atlas_brain.nii",
            "affine": niftyreg_directory / "affine_matrix.txt",
            "control_points": niftyreg_directory / "control_point_file.nii",
            "deformation": niftyreg_directory / "deformation_field.nii",
            "registration_confidence": (
                niftyreg_directory / "registration_confidence.nii"
            ),
            "registration_uncertainty": (
                niftyreg_directory / "registration_uncertainty.nii"
            ),
            "consensus_labels": (
                niftyreg_directory / "registration_consensus_labels.nii"
            ),
            "region_confidence": brainreg_output / "uncertainty" / "region_confidence.json",
            "harmonization_report": brainreg_output / "registration_harmonization.json",
        }
        optional_outputs = {
            "deformation",
            "harmonization_report",
            "registration_confidence",
            "registration_uncertainty",
            "consensus_labels",
            "region_confidence",
        }
        for label, path in source_outputs.items():
            if label in optional_outputs:
                continue
            if not path.exists():
                raise BrainGlobeRuntimeError(f"BrainGlobe did not create required {label} output: {path}")

        exported_subject_orientation = self._selected_subject_orientation(
            report_path=source_outputs["harmonization_report"],
            fallback_orientation=plan.working_orientation,
        )

        transformed_labels_path = output_directory / "transformed_labels.nii.gz"
        consensus_labels_path = output_directory / "consensus_labels.nii.gz"
        registered_reference_path = output_directory / "registered_reference.nii.gz"
        registration_confidence_path = output_directory / "registration_confidence.nii.gz"
        registration_uncertainty_path = output_directory / "registration_uncertainty.nii.gz"
        region_confidence_path = output_directory / "region_confidence.json"
        self._export_subject_space_nifti(
            source_path=source_outputs["labels"],
            target_grid_path=prepared_mri_path,
            output_path=transformed_labels_path,
            source_orientation=plan.atlas_orientation,
            target_orientation=exported_subject_orientation,
            labels=True,
        )
        self._export_subject_space_nifti(
            source_path=source_outputs["registered_reference"],
            target_grid_path=prepared_mri_path,
            output_path=registered_reference_path,
            source_orientation=plan.atlas_orientation,
            target_orientation=exported_subject_orientation,
            labels=False,
        )
        if source_outputs["consensus_labels"].exists():
            self._export_subject_space_nifti(
                source_path=source_outputs["consensus_labels"],
                target_grid_path=prepared_mri_path,
                output_path=consensus_labels_path,
                source_orientation=plan.atlas_orientation,
                target_orientation=exported_subject_orientation,
                labels=True,
            )
        if source_outputs["registration_confidence"].exists():
            self._export_subject_space_nifti(
                source_path=source_outputs["registration_confidence"],
                target_grid_path=prepared_mri_path,
                output_path=registration_confidence_path,
                source_orientation=plan.atlas_orientation,
                target_orientation=exported_subject_orientation,
                labels=False,
            )
        if source_outputs["registration_uncertainty"].exists():
            self._export_subject_space_nifti(
                source_path=source_outputs["registration_uncertainty"],
                target_grid_path=prepared_mri_path,
                output_path=registration_uncertainty_path,
                source_orientation=plan.atlas_orientation,
                target_orientation=exported_subject_orientation,
                labels=False,
            )
        if source_outputs["region_confidence"].exists():
            shutil.copyfile(
                source_outputs["region_confidence"],
                region_confidence_path,
            )

        summary_path = output_directory / "brainreg_summary.json"
        summary = {
            "case_id": clean_case_id,
            "route": "experimental_brainglobe_atlas",
            "plan": plan.to_dict(),
            "command": [str(value) for value in command],
            "inputs": {
                "source_mri_path": str(source_path),
                "brain_mask_path": str(mask_path),
                "prepared_mri_path": str(prepared_mri_path),
                "prepared_mask_path": str(prepared_mask_path),
                "approved_initial_alignment_report": (
                    str(Path(approved_initial_alignment_report).resolve())
                    if approved_initial_alignment_report is not None
                    else None
                ),
                "approved_affine_candidate": approved_affine_candidate,
            },
            "outputs": {
                "transformed_labels_path": str(transformed_labels_path),
                "consensus_labels_path": (
                    str(consensus_labels_path)
                    if consensus_labels_path.exists()
                    else None
                ),
                "registered_reference_path": str(registered_reference_path),
                "affine_transform_path": str(source_outputs["affine"]),
                "control_point_path": str(source_outputs["control_points"]),
                "deformation_field_path": (
                    str(source_outputs["deformation"]) if source_outputs["deformation"].exists() else None
                ),
                "harmonization_report_path": (
                    str(source_outputs["harmonization_report"])
                    if source_outputs["harmonization_report"].exists()
                    else None
                ),
                "registration_confidence_path": (
                    str(registration_confidence_path)
                    if registration_confidence_path.exists()
                    else None
                ),
                "registration_uncertainty_path": (
                    str(registration_uncertainty_path)
                    if registration_uncertainty_path.exists()
                    else None
                ),
                "region_confidence_path": (
                    str(region_confidence_path)
                    if region_confidence_path.exists()
                    else None
                ),
                "header_declared_subject_orientation": plan.working_orientation,
                "exported_subject_orientation": exported_subject_orientation,
                "internal_brainreg_orientation": plan.atlas_orientation,
            },
            "scientific_status": "experimental_not_validated_for_production",
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        return BrainGlobeRegistrationResult(
            case_id=clean_case_id,
            output_directory=str(output_directory),
            prepared_mri_path=str(prepared_mri_path),
            prepared_mask_path=str(prepared_mask_path),
            transformed_labels_path=str(transformed_labels_path),
            consensus_labels_path=(
                str(consensus_labels_path)
                if consensus_labels_path.exists()
                else None
            ),
            registered_reference_path=str(registered_reference_path),
            affine_transform_path=str(source_outputs["affine"]),
            control_point_path=str(source_outputs["control_points"]),
            deformation_field_path=(
                str(source_outputs["deformation"]) if source_outputs["deformation"].exists() else None
            ),
            harmonization_report_path=(
                str(source_outputs["harmonization_report"])
                if source_outputs["harmonization_report"].exists()
                else None
            ),
            registration_confidence_path=(
                str(registration_confidence_path)
                if registration_confidence_path.exists()
                else None
            ),
            registration_uncertainty_path=(
                str(registration_uncertainty_path)
                if registration_uncertainty_path.exists()
                else None
            ),
            region_confidence_path=(
                str(region_confidence_path)
                if region_confidence_path.exists()
                else None
            ),
            summary_path=str(summary_path),
            stdout_log_path=str(stdout_log_path),
            stderr_log_path=str(stderr_log_path),
        )

    def prepare_working_volume(
        self,
        *,
        source_path: str | Path,
        mask_path: str | Path,
        output_mri_path: str | Path,
        output_mask_path: str | Path,
        spacing_mm: tuple[float, float, float],
    ) -> str:
        """Create the canonical masked working pair used by the BrainGlobe route."""
        source = self._validated_nifti_path(source_path, "source MRI")
        mask = self._validated_nifti_path(mask_path, "brain mask")
        output_mri = Path(output_mri_path)
        output_mask = Path(output_mask_path)
        output_mri.parent.mkdir(parents=True, exist_ok=True)
        output_mask.parent.mkdir(parents=True, exist_ok=True)
        return self._prepare_working_volume(
            source_path=source,
            mask_path=mask,
            output_mri_path=output_mri,
            output_mask_path=output_mask,
            spacing_mm=spacing_mm,
        )

    def build_command(
        self,
        *,
        prepared_mri_path: str | Path,
        prepared_mask_path: str | Path,
        output_directory: str | Path,
        plan: BrainGlobeRoutePlan,
    ) -> list[str]:
        if plan.atlas_preparation == "resampled_to_working_resolution":
            return self._build_harmonized_command(
                prepared_mri_path=prepared_mri_path,
                prepared_mask_path=prepared_mask_path,
                output_directory=output_directory,
                plan=plan,
            )

        parameters = plan.parameters
        voxel_sizes = [self._number_text(value) for value in plan.working_voxel_sizes_um]
        return [
            str(self.brainreg_executable),
            str(prepared_mri_path),
            str(output_directory),
            "-v",
            *voxel_sizes,
            "--orientation",
            plan.working_orientation,
            "--atlas",
            plan.atlas_name,
            "--backend",
            plan.backend,
            "--brain_geometry",
            plan.brain_geometry,
            "--pre-processing",
            plan.preprocessing,
            "--affine-n-steps",
            str(parameters.affine_n_steps),
            "--affine-use-n-steps",
            str(parameters.affine_use_n_steps),
            "--freeform-n-steps",
            str(parameters.freeform_n_steps),
            "--freeform-use-n-steps",
            str(parameters.freeform_use_n_steps),
            "--bending-energy-weight",
            self._number_text(parameters.bending_energy_weight),
            "--grid-spacing",
            self._number_text(parameters.grid_spacing),
            "--smoothing-sigma-reference",
            self._number_text(parameters.smoothing_sigma_reference),
            "--smoothing-sigma-floating",
            self._number_text(parameters.smoothing_sigma_floating),
            "--histogram-n-bins-floating",
            str(parameters.histogram_n_bins_floating),
            "--histogram-n-bins-reference",
            str(parameters.histogram_n_bins_reference),
            "--n-free-cpus",
            str(self.n_free_cpus),
            "--save-original-orientation",
            "--debug",
        ]

    def build_approved_continuation_command(
        self,
        *,
        prepared_mri_path: str | Path,
        prepared_mask_path: str | Path,
        output_directory: str | Path,
        plan: BrainGlobeRoutePlan,
        approved_initial_alignment_report: str | Path,
        approved_affine_candidate: str,
        locked_cache_only: bool = True,
    ) -> list[str]:
        if plan.atlas_preparation != "resampled_to_working_resolution":
            raise BrainGlobeRuntimeError(
                "Approved-affine continuation requires the harmonized BrainGlobe runner"
            )
        candidate_name = approved_affine_candidate.strip()
        if not candidate_name:
            raise BrainGlobeRuntimeError("Approved affine candidate name is required")
        command = self.build_command(
            prepared_mri_path=prepared_mri_path,
            prepared_mask_path=prepared_mask_path,
            output_directory=output_directory,
            plan=plan,
        )
        command.extend(
            (
                "--approved-initial-alignment-report",
                str(Path(approved_initial_alignment_report).resolve()),
                "--approved-affine-candidate",
                candidate_name,
            )
        )
        if locked_cache_only:
            command.append("--locked-cache-only")
        return command

    def _build_harmonized_command(
        self,
        *,
        prepared_mri_path: str | Path,
        prepared_mask_path: str | Path,
        output_directory: str | Path,
        plan: BrainGlobeRoutePlan,
    ) -> list[str]:
        parameters = plan.parameters
        return [
            str(self.python_executable),
            str(self.harmonized_runner_script),
            str(prepared_mri_path),
            str(output_directory),
            "--brain-mask",
            str(prepared_mask_path),
            "--atlas",
            plan.atlas_name,
            "--orientation",
            plan.working_orientation,
            "--atlas-orientation",
            plan.atlas_orientation,
            "--working-resolution-um",
            str(plan.atlas_resolution_um),
            "--native-sampling-um",
            *(
                self._number_text(value)
                for value in plan.native_sampling_in_working_axes_um
            ),
            "--cache-root",
            str(self.atlas_cache_root),
            "--pre-processing",
            plan.preprocessing,
            "--affine-n-steps",
            str(parameters.affine_n_steps),
            "--affine-use-n-steps",
            str(parameters.affine_use_n_steps),
            "--freeform-n-steps",
            str(parameters.freeform_n_steps),
            "--freeform-use-n-steps",
            str(parameters.freeform_use_n_steps),
            "--bending-energy-weight",
            self._number_text(parameters.bending_energy_weight),
            "--grid-spacing",
            self._number_text(parameters.grid_spacing),
            "--smoothing-sigma-reference",
            self._number_text(parameters.smoothing_sigma_reference),
            "--smoothing-sigma-floating",
            self._number_text(parameters.smoothing_sigma_floating),
            "--histogram-n-bins-floating",
            str(parameters.histogram_n_bins_floating),
            "--histogram-n-bins-reference",
            str(parameters.histogram_n_bins_reference),
            "--n-free-cpus",
            str(self.n_free_cpus),
            "--debug",
        ]

    def _prepare_working_volume(
        self,
        *,
        source_path: Path,
        mask_path: Path,
        output_mri_path: Path,
        output_mask_path: Path,
        spacing_mm: tuple[float, float, float],
    ) -> str:
        nib = self._nibabel()
        processing = import_module("nibabel.processing")
        source_image = nib.load(str(source_path))
        mask_image = nib.load(str(mask_path))
        self._validate_header_geometry(source_image, "source MRI")
        self._validate_header_geometry(mask_image, "brain mask")

        if tuple(source_image.shape) != tuple(mask_image.shape):
            raise BrainGlobeRuntimeError("Source MRI and brain mask dimensions must match")
        if not np.allclose(source_image.affine, mask_image.affine, rtol=0.0, atol=1e-4):
            raise BrainGlobeRuntimeError("Source MRI and brain mask affine matrices must match")

        source = np.asarray(source_image.dataobj, dtype=np.float32)
        mask_values = np.asarray(mask_image.dataobj)
        if source.ndim != 3 or mask_values.ndim != 3:
            raise BrainGlobeRuntimeError("BrainGlobe proof accepts only 3D MRI and mask volumes")
        if not np.isfinite(source).all() or not np.isfinite(mask_values).all():
            raise BrainGlobeRuntimeError("MRI and brain mask must contain only finite values")

        binary_mask = mask_values != 0
        if not np.any(binary_mask):
            raise BrainGlobeRuntimeError("Brain mask contains no brain voxels")
        masked_source = np.where(binary_mask, source, 0.0).astype(np.float32)
        source_header = source_image.header.copy()
        source_header.set_data_dtype(np.float32)
        masked_image = nib.Nifti1Image(masked_source, source_image.affine, source_header)
        masked_image.set_qform(source_image.affine, code=2)
        masked_image.set_sform(source_image.affine, code=2)

        resampled_mri = processing.resample_to_output(
            masked_image,
            voxel_sizes=spacing_mm,
            order=1,
            mode="constant",
            cval=0.0,
        )
        target_grid = (resampled_mri.shape, resampled_mri.affine)
        binary_mask_image = nib.Nifti1Image(
            binary_mask.astype(np.uint8),
            mask_image.affine,
            mask_image.header.copy(),
        )
        resampled_mask = processing.resample_from_to(
            binary_mask_image,
            target_grid,
            order=0,
            mode="constant",
            cval=0.0,
        )
        final_mask = np.asarray(resampled_mask.dataobj) > 0
        final_mri = np.where(final_mask, np.asarray(resampled_mri.dataobj), 0.0).astype(np.float32)
        final_mask_values = final_mask.astype(np.uint8)

        mri_header = resampled_mri.header.copy()
        mri_header.set_data_dtype(np.float32)
        mri_header.set_xyzt_units("mm", "sec")
        output_mri = nib.Nifti1Image(final_mri, resampled_mri.affine, mri_header)
        output_mri.set_qform(resampled_mri.affine, code=2)
        output_mri.set_sform(resampled_mri.affine, code=2)

        mask_header = resampled_mask.header.copy()
        mask_header.set_data_dtype(np.uint8)
        mask_header.set_xyzt_units("mm", "sec")
        output_mask = nib.Nifti1Image(final_mask_values, resampled_mri.affine, mask_header)
        output_mask.set_qform(resampled_mri.affine, code=2)
        output_mask.set_sform(resampled_mri.affine, code=2)
        nib.save(output_mri, str(output_mri_path))
        nib.save(output_mask, str(output_mask_path))

        axis_codes = tuple(str(value) for value in nib.aff2axcodes(resampled_mri.affine))
        return BrainGlobeRoutePlanner()._brainreg_origin_orientation(axis_codes)

    def _validate_header_geometry(self, image: Any, label: str) -> None:
        qform, qform_code = image.get_qform(coded=True)
        sform, sform_code = image.get_sform(coded=True)
        if qform_code and sform_code and not np.allclose(qform, sform, rtol=0.0, atol=1e-4):
            raise BrainGlobeRuntimeError(f"{label} qform and sform disagree")
        affine = np.asarray(image.affine, dtype=np.float64)
        if affine.shape != (4, 4) or not np.isfinite(affine).all():
            raise BrainGlobeRuntimeError(f"{label} affine matrix is invalid")
        if abs(float(np.linalg.det(affine[:3, :3]))) <= 1e-12:
            raise BrainGlobeRuntimeError(f"{label} affine matrix is singular")

    def _export_subject_space_nifti(
        self,
        *,
        source_path: Path,
        target_grid_path: Path,
        output_path: Path,
        source_orientation: str,
        target_orientation: str,
        labels: bool,
    ) -> None:
        nib = self._nibabel()
        image = nib.load(str(source_path))
        target = nib.load(str(target_grid_path))
        values = np.asarray(image.dataobj)
        while values.ndim > 3:
            values = values[..., 0]
        restored = self._map_stack_orientation(
            values,
            source_orientation=source_orientation,
            target_orientation=target_orientation,
        )
        if tuple(restored.shape) != tuple(target.shape):
            raise BrainGlobeRuntimeError(
                "BrainGlobe output could not be restored to the prepared subject grid: "
                f"restored={restored.shape}, target={target.shape}"
            )

        if labels:
            restored = np.rint(restored).astype(np.uint32)
            data_type = np.uint32
        else:
            restored = restored.astype(np.float32)
            data_type = np.float32

        header = target.header.copy()
        header.set_data_dtype(data_type)
        output = nib.Nifti1Image(restored, target.affine, header)
        output.set_qform(target.affine, code=2)
        output.set_sform(target.affine, code=2)
        nib.save(output, str(output_path))

    def _map_stack_orientation(
        self,
        values: np.ndarray,
        *,
        source_orientation: str,
        target_orientation: str,
    ) -> np.ndarray:
        source = tuple(str(value).casefold() for value in source_orientation)
        target = tuple(str(value).casefold() for value in target_orientation)
        if len(source) != 3 or len(target) != 3:
            raise BrainGlobeRuntimeError("BrainGlobe orientations must contain exactly three axes")
        try:
            source_families = tuple(_ORIGIN_AXIS_FAMILY[value] for value in source)
            target_families = tuple(_ORIGIN_AXIS_FAMILY[value] for value in target)
        except KeyError as exc:
            raise BrainGlobeRuntimeError(
                f"Unsupported BrainGlobe orientation code: {exc.args[0]}"
            ) from exc
        if len(set(source_families)) != 3 or len(set(target_families)) != 3:
            raise BrainGlobeRuntimeError("BrainGlobe orientation repeats an anatomical axis")

        order = tuple(source_families.index(family) for family in target_families)
        mapped = np.transpose(values, order)
        flip_axes = tuple(
            target_axis
            for target_axis, source_axis in enumerate(order)
            if source[source_axis] != target[target_axis]
        )
        if flip_axes:
            mapped = np.flip(mapped, axis=flip_axes)
        return mapped

    def _validate_runtime(self, plan: BrainGlobeRoutePlan) -> None:
        if not self.brainreg_executable.exists() or not self.brainreg_executable.is_file():
            raise BrainGlobeRuntimeError(
                f"Official BrainGlobe executable is unavailable: {self.brainreg_executable}"
            )
        config_path = self.brainglobe_config_dir / "bg_config.conf"
        if not config_path.exists():
            raise BrainGlobeRuntimeError(f"BrainGlobe configuration is unavailable: {config_path}")
        if plan.atlas_preparation == "resampled_to_working_resolution":
            if not self.python_executable.exists() or not self.python_executable.is_file():
                raise BrainGlobeRuntimeError(
                    f"BrainGlobe Python runtime is unavailable: {self.python_executable}"
                )
            if not self.harmonized_runner_script.exists() or not self.harmonized_runner_script.is_file():
                raise BrainGlobeRuntimeError(
                    f"Harmonized BrainGlobe runner is unavailable: {self.harmonized_runner_script}"
                )

    def _validated_case_id(self, case_id: str) -> str:
        clean = str(case_id).strip()
        if not clean or any(value in clean for value in ("/", "\\", "..")):
            raise BrainGlobeRuntimeError("case_id must be non-empty and must not contain path traversal")
        return clean

    def _validated_nifti_path(self, value: str | Path, label: str) -> Path:
        path = Path(value)
        if not any(path.name.casefold().endswith(extension) for extension in ALLOWED_NIFTI_EXTENSIONS):
            raise BrainGlobeRuntimeError(f"{label} must be a .nii or .nii.gz file")
        if not path.exists() or not path.is_file():
            raise BrainGlobeRuntimeError(f"{label} does not exist: {path}")
        return path

    def _nibabel(self) -> Any:
        if self._nibabel_module is None:
            self._nibabel_module = import_module("nibabel")
        return self._nibabel_module

    def _harmonization_qc_failure(self, report_path: Path) -> str | None:
        if not report_path.exists() or not report_path.is_file():
            return None
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        status = str(report.get("status") or "")
        if status not in {
            "orientation_or_affine_rejected",
            "affine_rejected",
            "labels_withheld",
            "labels_withheld_uncertainty",
        }:
            return None

        reasons: list[str] = []
        orientation_verification = report.get("orientation_verification")
        if isinstance(orientation_verification, Mapping):
            reasons.extend(
                str(value) for value in orientation_verification.get("reasons", ())
            )
            affine_selection = orientation_verification.get(
                "affine_confirmed_selection"
            )
            if isinstance(affine_selection, Mapping):
                reasons.extend(
                    str(value) for value in affine_selection.get("reasons", ())
                )
        final_registration = report.get("final_registration")
        if isinstance(final_registration, Mapping):
            reasons.extend(str(value) for value in final_registration.get("reasons", ()))
        registration_uncertainty = report.get("registration_uncertainty")
        if isinstance(registration_uncertainty, Mapping):
            reasons.extend(
                str(value)
                for value in registration_uncertainty.get("reasons", ())
            )
        for attempt in report.get("deformable_attempts", ()):
            if not isinstance(attempt, Mapping):
                continue
            assessment = attempt.get("assessment")
            if isinstance(assessment, Mapping):
                reasons.extend(str(value) for value in assessment.get("reasons", ()))
        unique_reasons = tuple(dict.fromkeys(reason for reason in reasons if reason))
        detail = f" Reasons: {'; '.join(unique_reasons)}" if unique_reasons else ""
        return (
            "Registration completed but scientific QC withheld atlas labels."
            f"{detail} Inspect {report_path}"
        )

    def _selected_subject_orientation(
        self,
        *,
        report_path: Path,
        fallback_orientation: str,
    ) -> str:
        """Reads an anatomy-verified orientation while preserving old report support."""

        BrainGlobeRoutePlanner()._validate_brainreg_orientation(fallback_orientation)
        if not report_path.exists() or not report_path.is_file():
            return fallback_orientation
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise BrainGlobeRuntimeError(
                f"Registration orientation report could not be read: {report_path}"
            ) from exc
        verification = report.get("orientation_verification")
        if not isinstance(verification, Mapping):
            return fallback_orientation
        selected = str(verification.get("selected_orientation") or "").casefold()
        if not selected:
            raise BrainGlobeRuntimeError(
                "Registration report did not identify the selected anatomical orientation"
            )
        try:
            BrainGlobeRoutePlanner()._validate_brainreg_orientation(selected)
        except BrainGlobePlanningError as exc:
            raise BrainGlobeRuntimeError(
                f"Registration report contains an invalid orientation: {selected}"
            ) from exc
        shortlisted = tuple(
            str(value).casefold()
            for value in verification.get("shortlisted_orientations", ())
        )
        if selected not in shortlisted:
            raise BrainGlobeRuntimeError(
                "Selected anatomical orientation was not one of the verified hypotheses"
            )
        candidates = verification.get("candidates", ())
        selected_candidate = next(
            (
                candidate
                for candidate in candidates
                if isinstance(candidate, Mapping)
                and str(candidate.get("orientation") or "").casefold() == selected
            ),
            None,
        )
        if (
            not isinstance(selected_candidate, Mapping)
            or int(selected_candidate.get("relative_determinant", 0)) != 1
            or bool(selected_candidate.get("contains_reflection", True))
        ):
            raise BrainGlobeRuntimeError(
                "Selected anatomical orientation is not documented as a proper rotation"
            )
        return selected

    def _number_text(self, value: float) -> str:
        return f"{float(value):g}"

