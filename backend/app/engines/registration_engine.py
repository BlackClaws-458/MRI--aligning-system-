from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, Protocol


REGISTERING_STATUS = "Registering"
REGISTRATION_COMPLETED_STATUS = "Registration Completed"
REGISTRATION_FAILED_STATUS = "Registration Failed"
ALLOWED_NIFTI_EXTENSIONS = (".nii", ".nii.gz")
NAMED_REGISTRATION_RECIPES: dict[str, tuple[tuple[str, dict[str, Any]], ...]] = {
    "direct_syn_dense_affine": (
        (
            "SyN",
            {
                "aff_metric": "mattes",
                "aff_sampling": 64,
                "aff_random_sampling_rate": 0.75,
                "syn_metric": "mattes",
                "syn_sampling": 32,
                "reg_iterations": (60, 30, 10),
            },
        ),
    ),
    "elastic_syn_fast": (
        (
            "ElasticSyN",
            {
                "reg_iterations": (60, 30, 10),
            },
        ),
    ),
    "coarse_regularized_syn": (
        (
            "SyN",
            {
                "aff_metric": "mattes",
                "aff_sampling": 32,
                "aff_random_sampling_rate": 0.5,
                "syn_metric": "mattes",
                "syn_sampling": 32,
                "reg_iterations": (50, 25, 0),
                "flow_sigma": 3,
                "total_sigma": 1,
                "smoothing_in_mm": True,
            },
        ),
    ),
}


class RegistrationError(Exception):
    """Base error raised by the registration engine."""


class RegistrationDependencyError(RegistrationError):
    """Raised when ANTsPy is not installed in the runtime environment."""


class InvalidRegistrationInputError(RegistrationError):
    """Raised when registration receives invalid paths or parameters."""


class RegistrationBackendError(RegistrationError):
    """Raised when the registration backend fails or returns incomplete outputs."""


class CaseRegistrationRepository(Protocol):
    """Database boundary used by Engine 6 to persist registration status/results."""

    def update_registration_status(
        self,
        *,
        case_id: str,
        status: str,
        message: str | None = None,
    ) -> None:
        ...

    def save_registration_result(
        self,
        *,
        case_id: str,
        registered_mri_path: str,
        forward_transform_paths: list[str],
        inverse_transform_paths: list[str],
        status: str,
        registration_summary: dict[str, Any],
        similarity_metric: float | None,
    ) -> None:
        ...


@dataclass(frozen=True)
class RegistrationOptions:
    """Configurable automatic registration plan."""

    registration_recipe: str | None = None
    rigid_transform: str = "Rigid"
    affine_transform: str = "Affine"
    include_deformable: bool = False
    deformable_transform: str = "SyN"
    similarity_metric: str | None = "MattesMutualInformation"
    use_masks: bool = True
    mask_all_stages: bool = True
    harmonization_profile: dict[str, Any] | None = None


@dataclass(frozen=True)
class RegistrationStageResult:
    """One registration stage returned by the backend."""

    stage_name: str
    warped_image: Any
    forward_transform_paths: list[str]
    inverse_transform_paths: list[str]


@dataclass(frozen=True)
class RegistrationResult:
    """Engine 6 output passed to label transformation and database logging."""

    case_id: str
    preprocessed_mri_path: str
    reference_mri_path: str
    registered_mri_path: str
    transform_directory: str
    forward_transform_paths: list[str]
    inverse_transform_paths: list[str]
    status: str
    backend: str
    stages: list[str]
    similarity_metric: float | None
    registration_summary: dict[str, Any]


class RegistrationEngine:
    """
    Automatically aligns a preprocessed mouse MRI to the trusted 3D MRI reference.

    Receives:
        case_id, preprocessed MRI path, and reference MRI path from earlier engines.

    Returns:
        RegistrationResult with registered MRI path, forward transforms, inverse transforms,
        status, and optional similarity metric.
    """

    def __init__(
        self,
        *,
        results_root: str | Path,
        registration_repository: CaseRegistrationRepository | None = None,
        antspy_module: Any | None = None,
        default_options: RegistrationOptions | None = None,
    ) -> None:
        self.results_root = Path(results_root)
        self.registration_repository = registration_repository
        self._antspy_module = antspy_module
        self.default_options = default_options or RegistrationOptions()

    def run_registration(
        self,
        *,
        case_id: str,
        preprocessed_mri_path: str | Path,
        reference_mri_path: str | Path,
        reference_mask_path: str | Path | None = None,
        moving_mask_path: str | Path | None = None,
        options: RegistrationOptions | None = None,
    ) -> RegistrationResult:
        clean_case_id = self._validated_case_id(case_id)
        moving_path = self._validated_nifti_path(preprocessed_mri_path, "preprocessed MRI")
        fixed_path = self._validated_nifti_path(reference_mri_path, "reference MRI")
        active_options = options or self.default_options
        fixed_mask_path = self._optional_nifti_path(reference_mask_path, "reference mask")
        moving_mask_path_clean = self._optional_nifti_path(moving_mask_path, "moving mask")
        stages = self._registration_stages(active_options)
        stage_names = [stage_name for stage_name, _stage_kwargs in stages]
        ants = self._antspy()

        case_results_dir = self.results_root / f"case_{clean_case_id}"
        transform_dir = case_results_dir / "transforms"
        registered_output_path = case_results_dir / "registered_mri.nii.gz"
        temporary_registered_output_path = case_results_dir / ".registered_mri.writing.nii.gz"
        case_results_dir_existed = case_results_dir.exists()
        transform_dir_existed = transform_dir.exists()
        output_path_existed = registered_output_path.exists()
        output_path_written = False
        created_transform_paths: list[Path] = []

        self._update_status(clean_case_id, REGISTERING_STATUS)

        try:
            case_results_dir.mkdir(parents=True, exist_ok=True)
            transform_dir.mkdir(parents=True, exist_ok=True)

            fixed_image = ants.image_read(str(fixed_path))
            moving_image = ants.image_read(str(moving_path))
            fixed_mask = ants.image_read(str(fixed_mask_path)) if active_options.use_masks and fixed_mask_path else None
            moving_mask = (
                ants.image_read(str(moving_mask_path_clean))
                if active_options.use_masks and moving_mask_path_clean
                else None
            )

            stage_results: list[RegistrationStageResult] = []
            initial_transform_paths: list[str] | None = None

            for stage, stage_kwargs in stages:
                stage_result = self._run_antspy_stage(
                    ants=ants,
                    fixed_image=fixed_image,
                    moving_image=moving_image,
                    stage_name=stage,
                    output_prefix=transform_dir / f"{stage.lower()}_",
                    initial_transform_paths=initial_transform_paths,
                    fixed_mask=fixed_mask,
                    moving_mask=moving_mask,
                    mask_all_stages=active_options.mask_all_stages,
                    stage_kwargs=stage_kwargs,
                )
                stage_results.append(stage_result)
                created_transform_paths.extend(self._existing_transform_paths([stage_result]))
                initial_transform_paths = stage_result.forward_transform_paths

            final_stage = stage_results[-1]
            if not final_stage.inverse_transform_paths:
                raise RegistrationBackendError("ANTsPy final registration did not return inverse transforms")

            self._write_registered_image(ants, final_stage.warped_image, temporary_registered_output_path)
            temporary_registered_output_path.replace(registered_output_path)
            output_path_written = True

            forward_transform_paths = final_stage.forward_transform_paths
            inverse_transform_paths = final_stage.inverse_transform_paths
            similarity_metric = self._compute_similarity_metric(
                ants=ants,
                fixed_image=fixed_image,
                registered_image=final_stage.warped_image,
                metric_name=active_options.similarity_metric,
            )
            summary = self._build_summary(
                backend="antspy",
                stages=stage_names,
                stage_results=stage_results,
                options=active_options,
                fixed_mask_path=str(fixed_mask_path) if fixed_mask_path else None,
                moving_mask_path=str(moving_mask_path_clean) if moving_mask_path_clean else None,
            )

            result = RegistrationResult(
                case_id=clean_case_id,
                preprocessed_mri_path=str(moving_path),
                reference_mri_path=str(fixed_path),
                registered_mri_path=str(registered_output_path),
                transform_directory=str(transform_dir),
                forward_transform_paths=forward_transform_paths,
                inverse_transform_paths=inverse_transform_paths,
                status=REGISTRATION_COMPLETED_STATUS,
                backend="antspy",
                stages=stage_names,
                similarity_metric=similarity_metric,
                registration_summary=summary,
            )

            if self.registration_repository is not None:
                self.registration_repository.save_registration_result(
                    case_id=result.case_id,
                    registered_mri_path=result.registered_mri_path,
                    forward_transform_paths=result.forward_transform_paths,
                    inverse_transform_paths=result.inverse_transform_paths,
                    status=result.status,
                    registration_summary=result.registration_summary,
                    similarity_metric=result.similarity_metric,
                )

            return result
        except Exception as exc:
            self._cleanup_failed_registration(
                temporary_registered_output_path=temporary_registered_output_path,
                registered_output_path=registered_output_path,
                output_path_written=output_path_written,
                output_path_existed=output_path_existed,
                created_transform_paths=created_transform_paths,
                case_results_dir=case_results_dir,
                transform_dir=transform_dir,
                case_results_dir_existed=case_results_dir_existed,
                transform_dir_existed=transform_dir_existed,
            )
            self._update_failed_status(clean_case_id, str(exc))
            raise

    def _validated_case_id(self, case_id: str) -> str:
        clean_case_id = str(case_id).strip()
        if not clean_case_id:
            raise InvalidRegistrationInputError("case_id is required")
        if any(separator in clean_case_id for separator in ("\\", "/", "..")):
            raise InvalidRegistrationInputError("case_id must not contain path separators")

        return clean_case_id

    def _validated_nifti_path(self, nifti_path: str | Path, label: str) -> Path:
        path = Path(nifti_path)
        lower_name = path.name.lower()

        if not any(lower_name.endswith(extension) for extension in ALLOWED_NIFTI_EXTENSIONS):
            raise InvalidRegistrationInputError(f"{label} must be a .nii or .nii.gz file")
        if not path.exists():
            raise InvalidRegistrationInputError(f"{label} does not exist: {path}")
        if not path.is_file():
            raise InvalidRegistrationInputError(f"{label} path is not a file: {path}")

        return path

    def _optional_nifti_path(self, nifti_path: str | Path | None, label: str) -> Path | None:
        if nifti_path is None:
            return None
        return self._validated_nifti_path(nifti_path, label)

    def _registration_stages(self, options: RegistrationOptions) -> list[tuple[str, dict[str, Any]]]:
        recipe_name = (options.registration_recipe or "").strip()
        if recipe_name:
            recipe = NAMED_REGISTRATION_RECIPES.get(recipe_name)
            if recipe is None:
                available = ", ".join(sorted(NAMED_REGISTRATION_RECIPES))
                raise InvalidRegistrationInputError(
                    f"Unknown registration recipe '{recipe_name}'. Available recipes: {available}"
                )
            return [(stage_name, dict(stage_kwargs)) for stage_name, stage_kwargs in recipe]

        stages = [options.rigid_transform, options.affine_transform]
        if options.include_deformable:
            stages.append(options.deformable_transform)

        clean_stages = [stage.strip() for stage in stages if stage and stage.strip()]
        if len(clean_stages) != len(stages):
            raise InvalidRegistrationInputError("Registration transform stage names must not be empty")

        return [(stage_name, {}) for stage_name in clean_stages]

    def _antspy(self) -> Any:
        if self._antspy_module is not None:
            return self._antspy_module

        try:
            self._antspy_module = import_module("ants")
        except ModuleNotFoundError as exc:
            raise RegistrationDependencyError(
                "ANTsPy is required for Engine 6. Install antspyx with the backend dependencies."
            ) from exc

        return self._antspy_module

    def _run_antspy_stage(
        self,
        *,
        ants: Any,
        fixed_image: Any,
        moving_image: Any,
        stage_name: str,
        output_prefix: Path,
        initial_transform_paths: list[str] | None,
        fixed_mask: Any | None,
        moving_mask: Any | None,
        mask_all_stages: bool,
        stage_kwargs: dict[str, Any],
    ) -> RegistrationStageResult:
        registration_kwargs: dict[str, Any] = {
            "fixed": fixed_image,
            "moving": moving_image,
            "type_of_transform": stage_name,
            "outprefix": str(output_prefix),
        }
        registration_kwargs.update(stage_kwargs)
        if initial_transform_paths:
            registration_kwargs["initial_transform"] = initial_transform_paths
        if fixed_mask is not None:
            registration_kwargs["mask"] = fixed_mask
            registration_kwargs["mask_all_stages"] = bool(mask_all_stages)
        if moving_mask is not None:
            registration_kwargs["moving_mask"] = moving_mask

        try:
            registration_output = ants.registration(**registration_kwargs)
        except Exception as exc:
            raise RegistrationBackendError(f"ANTsPy {stage_name} registration failed") from exc

        if not isinstance(registration_output, dict):
            raise RegistrationBackendError(f"ANTsPy {stage_name} registration returned an invalid result")

        warped_image = registration_output.get("warpedmovout")
        forward_transform_paths = self._string_list(registration_output.get("fwdtransforms"))
        inverse_transform_paths = self._string_list(registration_output.get("invtransforms"))

        if warped_image is None:
            raise RegistrationBackendError(f"ANTsPy {stage_name} registration did not return warpedmovout")
        if not forward_transform_paths:
            raise RegistrationBackendError(f"ANTsPy {stage_name} registration did not return transforms")

        self._ensure_paths_exist(forward_transform_paths, f"{stage_name} forward transform")
        self._ensure_paths_exist(inverse_transform_paths, f"{stage_name} inverse transform")

        return RegistrationStageResult(
            stage_name=stage_name,
            warped_image=warped_image,
            forward_transform_paths=forward_transform_paths,
            inverse_transform_paths=inverse_transform_paths,
        )

    def _write_registered_image(self, ants: Any, image: Any, output_path: Path) -> None:
        try:
            ants.image_write(image, str(output_path))
        except Exception as exc:
            raise RegistrationBackendError("ANTsPy could not write registered MRI output") from exc

        if not output_path.exists():
            raise RegistrationBackendError("Registered MRI output was not written")

    def _compute_similarity_metric(
        self,
        *,
        ants: Any,
        fixed_image: Any,
        registered_image: Any,
        metric_name: str | None,
    ) -> float | None:
        if not metric_name or not hasattr(ants, "image_similarity"):
            return None

        try:
            metric_value = ants.image_similarity(
                fixed_image,
                registered_image,
                metric_type=metric_name,
            )
        except Exception:
            return None

        try:
            return float(metric_value)
        except (TypeError, ValueError):
            return None

    def _existing_transform_paths(self, stage_results: list[RegistrationStageResult]) -> list[Path]:
        transform_paths: list[Path] = []
        for stage_result in stage_results:
            for transform_path in stage_result.forward_transform_paths + stage_result.inverse_transform_paths:
                path = Path(transform_path)
                if path.exists():
                    transform_paths.append(path)

        return transform_paths

    def _ensure_paths_exist(self, paths: list[str], label: str) -> None:
        for path in paths:
            if not Path(path).exists():
                raise RegistrationBackendError(f"{label} path does not exist: {path}")

    def _string_list(self, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, (str, Path)):
            return [str(value)]

        try:
            return [str(item) for item in value]
        except TypeError:
            return [str(value)]

    def _build_summary(
        self,
        *,
        backend: str,
        stages: list[str],
        stage_results: list[RegistrationStageResult],
        options: RegistrationOptions,
        fixed_mask_path: str | None,
        moving_mask_path: str | None,
    ) -> dict[str, Any]:
        return {
            "backend": backend,
            "stages": stages,
            "masks": {
                "used": bool(options.use_masks and (fixed_mask_path or moving_mask_path)),
                "reference_mask_path": fixed_mask_path,
                "moving_mask_path": moving_mask_path,
                "mask_all_stages": options.mask_all_stages,
            },
            "stage_outputs": [
                {
                    "stage": stage_result.stage_name,
                    "forward_transform_paths": stage_result.forward_transform_paths,
                    "inverse_transform_paths": stage_result.inverse_transform_paths,
                }
                for stage_result in stage_results
            ],
            "options": {
                "registration_recipe": options.registration_recipe,
                "rigid_transform": options.rigid_transform,
                "affine_transform": options.affine_transform,
                "include_deformable": options.include_deformable,
                "deformable_transform": options.deformable_transform,
                "similarity_metric": options.similarity_metric,
                "use_masks": options.use_masks,
                "mask_all_stages": options.mask_all_stages,
            },
            "harmonization": options.harmonization_profile,
            "note": (
                "Forward transforms map uploaded/preprocessed MRI toward reference space. "
                "Inverse transforms map reference space back toward uploaded/preprocessed MRI space."
            ),
        }

    def _update_status(self, case_id: str, status: str) -> None:
        if self.registration_repository is not None:
            self.registration_repository.update_registration_status(
                case_id=case_id,
                status=status,
                message=None,
            )

    def _update_failed_status(self, case_id: str, message: str) -> None:
        if self.registration_repository is None:
            return

        try:
            self.registration_repository.update_registration_status(
                case_id=case_id,
                status=REGISTRATION_FAILED_STATUS,
                message=message,
            )
        except Exception:
            return

    def _cleanup_failed_registration(
        self,
        *,
        temporary_registered_output_path: Path,
        registered_output_path: Path,
        output_path_written: bool,
        output_path_existed: bool,
        created_transform_paths: list[Path],
        case_results_dir: Path,
        transform_dir: Path,
        case_results_dir_existed: bool,
        transform_dir_existed: bool,
    ) -> None:
        if temporary_registered_output_path.exists():
            temporary_registered_output_path.unlink()
        if output_path_written and not output_path_existed and registered_output_path.exists():
            registered_output_path.unlink()

        for transform_path in created_transform_paths:
            if transform_path.exists() and self._path_is_inside_directory(transform_path, transform_dir):
                transform_path.unlink()

        if not transform_dir_existed and transform_dir.exists() and not any(transform_dir.iterdir()):
            transform_dir.rmdir()
        if not case_results_dir_existed and case_results_dir.exists() and not any(case_results_dir.iterdir()):
            case_results_dir.rmdir()

    def _path_is_inside_directory(self, path: Path, directory: Path) -> bool:
        try:
            path.resolve().relative_to(directory.resolve())
        except ValueError:
            return False

        return True
