from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from typing import Any, Mapping

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to


class RegistrationTuningError(Exception):
    """Base error raised by registration tuning/validation."""


class RegistrationTuningDependencyError(RegistrationTuningError):
    """Raised when ANTsPy is not available."""


@dataclass(frozen=True)
class RegistrationTuningStage:
    """One ANTs registration stage to test."""

    transform: str
    kwargs: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RegistrationTuningRecipe:
    """A complete registration recipe that can be scored against ground truth."""

    name: str
    description: str
    stages: tuple[RegistrationTuningStage, ...]


@dataclass(frozen=True)
class RegistrationTuningInput:
    """Files needed to tune one atlas-to-subject registration problem."""

    moving_mri_path: Path
    moving_mask_path: Path
    reference_mri_path: Path
    reference_mask_path: Path
    atlas_labels_path: Path
    ground_truth_labels_path: Path
    parent_mapping_csv_path: Path


@dataclass(frozen=True)
class RegistrationTuningResult:
    """Measured result for one candidate registration recipe."""

    recipe_name: str
    status: str
    output_dir: str
    score_summary: dict[str, Any] | None
    registered_mri_path: str | None
    transformed_labels_path: str | None
    forward_transform_paths: list[str]
    inverse_transform_paths: list[str]
    error: str | None = None


def default_registration_tuning_recipes() -> tuple[RegistrationTuningRecipe, ...]:
    """Practical ANTs recipes for masked T2-to-T2 mouse MRI tuning."""

    return (
        RegistrationTuningRecipe(
            name="current_rigid_affine_syn",
            description="Current backend-style staged Rigid -> Affine -> SyN recipe.",
            stages=(
                RegistrationTuningStage("Rigid"),
                RegistrationTuningStage("Affine"),
                RegistrationTuningStage("SyN"),
            ),
        ),
        RegistrationTuningRecipe(
            name="direct_syn_default",
            description="Single-call ANTs SyN default recipe using the same moving/reference masks.",
            stages=(RegistrationTuningStage("SyN"),),
        ),
        RegistrationTuningRecipe(
            name="direct_syn_dense_affine",
            description="Single-call SyN with denser affine sampling and a modest deformable schedule.",
            stages=(
                RegistrationTuningStage(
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
        ),
        RegistrationTuningRecipe(
            name="direct_syncc_fast",
            description="Cross-correlation deformable matching for similar T2 anatomical contrast.",
            stages=(
                RegistrationTuningStage(
                    "SyNCC",
                    {
                        "aff_metric": "mattes",
                        "aff_sampling": 64,
                        "aff_random_sampling_rate": 0.75,
                        "reg_iterations": (60, 30, 10),
                    },
                ),
            ),
        ),
        RegistrationTuningRecipe(
            name="elastic_syn_fast",
            description="ElasticSyN recipe to test whether slightly stronger regularization helps boundaries.",
            stages=(
                RegistrationTuningStage(
                    "ElasticSyN",
                    {
                        "reg_iterations": (60, 30, 10),
                    },
                ),
            ),
        ),
        RegistrationTuningRecipe(
            name="ants_syn_quick_s",
            description="ANTs quick script-style rigid + affine + SyN recipe.",
            stages=(RegistrationTuningStage("antsRegistrationSyNQuick[s]"),),
        ),
        RegistrationTuningRecipe(
            name="ants_syn_quick_repro_s",
            description="Reproducible ANTs quick script-style rigid + affine + SyN recipe.",
            stages=(RegistrationTuningStage("antsRegistrationSyNQuickRepro[s]"),),
        ),
    )


class RegistrationTuningEngine:
    """Runs candidate ANTs registrations and scores label accuracy against ground truth."""

    def __init__(self, *, results_root: str | Path, antspy_module: Any | None = None) -> None:
        self.results_root = Path(results_root)
        self._antspy_module = antspy_module

    def tune(
        self,
        *,
        tuning_input: RegistrationTuningInput,
        recipes: tuple[RegistrationTuningRecipe, ...],
    ) -> dict[str, Any]:
        self.results_root.mkdir(parents=True, exist_ok=True)
        results = [self.run_recipe(tuning_input=tuning_input, recipe=recipe) for recipe in recipes]
        successful = [result for result in results if result.score_summary is not None]
        best = self._best_result(successful)
        summary = {
            "input": self._input_summary(tuning_input),
            "recipe_count": len(recipes),
            "successful_recipe_count": len(successful),
            "best_recipe_name": best.recipe_name if best else None,
            "best_score": best.score_summary if best else None,
            "results": [self._result_summary(result) for result in results],
        }
        (self.results_root / "registration_tuning_summary.json").write_text(
            json.dumps(summary, indent=2, default=str),
            encoding="utf-8",
        )
        return summary

    def run_recipe(
        self,
        *,
        tuning_input: RegistrationTuningInput,
        recipe: RegistrationTuningRecipe,
    ) -> RegistrationTuningResult:
        recipe_dir = self.results_root / recipe.name
        transform_dir = recipe_dir / "transforms"
        registered_mri_path = recipe_dir / "registered_mri.nii.gz"
        transformed_labels_path = recipe_dir / "transformed_labels.nii.gz"
        score_path = recipe_dir / "score_summary.json"
        recipe_dir.mkdir(parents=True, exist_ok=True)
        transform_dir.mkdir(parents=True, exist_ok=True)
        (recipe_dir / "recipe.json").write_text(
            json.dumps(self._recipe_summary(recipe), indent=2, default=str),
            encoding="utf-8",
        )

        try:
            ants = self._antspy()
            fixed_image = ants.image_read(str(tuning_input.reference_mri_path))
            moving_image = ants.image_read(str(tuning_input.moving_mri_path))
            fixed_mask = ants.image_read(str(tuning_input.reference_mask_path))
            moving_mask = ants.image_read(str(tuning_input.moving_mask_path))
            atlas_labels = ants.image_read(str(tuning_input.atlas_labels_path))

            stage_output: dict[str, Any] | None = None
            initial_transform_paths: list[str] | None = None
            for index, stage in enumerate(recipe.stages, start=1):
                kwargs = {
                    "fixed": fixed_image,
                    "moving": moving_image,
                    "type_of_transform": stage.transform,
                    "outprefix": str(transform_dir / f"{index}_{stage.transform.replace('[', '_').replace(']', '')}_"),
                    "mask": fixed_mask,
                    "moving_mask": moving_mask,
                    "mask_all_stages": True,
                    **dict(stage.kwargs),
                }
                if initial_transform_paths:
                    kwargs["initial_transform"] = initial_transform_paths
                stage_output = ants.registration(**kwargs)
                if not isinstance(stage_output, dict):
                    raise RegistrationTuningError(f"ANTs returned an invalid result for {stage.transform}")
                initial_transform_paths = self._string_list(stage_output.get("fwdtransforms"))

            if stage_output is None:
                raise RegistrationTuningError("Recipe has no registration stages")

            forward_transform_paths = self._string_list(stage_output.get("fwdtransforms"))
            inverse_transform_paths = self._string_list(stage_output.get("invtransforms"))
            warped_image = stage_output.get("warpedmovout")
            if warped_image is None:
                raise RegistrationTuningError("ANTs did not return a warped moving image")
            if not inverse_transform_paths:
                raise RegistrationTuningError("ANTs did not return inverse transforms")

            ants.image_write(warped_image, str(registered_mri_path))
            transformed_labels = ants.apply_transforms(
                fixed=moving_image,
                moving=atlas_labels,
                transformlist=inverse_transform_paths,
                interpolator="nearestNeighbor",
            )
            ants.image_write(transformed_labels, str(transformed_labels_path))

            score_summary = score_transformed_labels_against_ground_truth(
                prediction_path=transformed_labels_path,
                ground_truth_path=tuning_input.ground_truth_labels_path,
                mapping_path=tuning_input.parent_mapping_csv_path,
            )
            score_path.write_text(json.dumps(score_summary, indent=2, default=str), encoding="utf-8")
            return RegistrationTuningResult(
                recipe_name=recipe.name,
                status="completed",
                output_dir=str(recipe_dir),
                score_summary=score_summary,
                registered_mri_path=str(registered_mri_path),
                transformed_labels_path=str(transformed_labels_path),
                forward_transform_paths=forward_transform_paths,
                inverse_transform_paths=inverse_transform_paths,
            )
        except Exception as exc:
            error_summary = {
                "recipe": self._recipe_summary(recipe),
                "error": str(exc),
            }
            (recipe_dir / "error.json").write_text(
                json.dumps(error_summary, indent=2, default=str),
                encoding="utf-8",
            )
            return RegistrationTuningResult(
                recipe_name=recipe.name,
                status="failed",
                output_dir=str(recipe_dir),
                score_summary=None,
                registered_mri_path=None,
                transformed_labels_path=None,
                forward_transform_paths=[],
                inverse_transform_paths=[],
                error=str(exc),
            )

    def _antspy(self) -> Any:
        if self._antspy_module is not None:
            return self._antspy_module
        try:
            self._antspy_module = import_module("ants")
        except ModuleNotFoundError as exc:
            raise RegistrationTuningDependencyError(
                "ANTsPy is required for registration tuning. Install antspyx with backend dependencies."
            ) from exc
        return self._antspy_module

    def _best_result(self, results: list[RegistrationTuningResult]) -> RegistrationTuningResult | None:
        if not results:
            return None
        return max(
            results,
            key=lambda result: (
                float(result.score_summary.get("weighted_mean_region_dice") or -1.0),
                float(result.score_summary.get("voxel_accuracy_inside_ground_truth_foreground") or -1.0),
                float(result.score_summary.get("foreground_dice") or -1.0),
            )
            if result.score_summary
            else (-1.0, -1.0, -1.0),
        )

    def _string_list(self, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, (str, Path)):
            return [str(value)]
        try:
            return [str(item) for item in value]
        except TypeError:
            return [str(value)]

    def _input_summary(self, tuning_input: RegistrationTuningInput) -> dict[str, str]:
        return {
            "moving_mri_path": str(tuning_input.moving_mri_path),
            "moving_mask_path": str(tuning_input.moving_mask_path),
            "reference_mri_path": str(tuning_input.reference_mri_path),
            "reference_mask_path": str(tuning_input.reference_mask_path),
            "atlas_labels_path": str(tuning_input.atlas_labels_path),
            "ground_truth_labels_path": str(tuning_input.ground_truth_labels_path),
            "parent_mapping_csv_path": str(tuning_input.parent_mapping_csv_path),
        }

    def _recipe_summary(self, recipe: RegistrationTuningRecipe) -> dict[str, Any]:
        return {
            "name": recipe.name,
            "description": recipe.description,
            "stages": [
                {"transform": stage.transform, "kwargs": dict(stage.kwargs)}
                for stage in recipe.stages
            ],
        }

    def _result_summary(self, result: RegistrationTuningResult) -> dict[str, Any]:
        score = result.score_summary or {}
        return {
            "recipe_name": result.recipe_name,
            "status": result.status,
            "output_dir": result.output_dir,
            "weighted_mean_region_dice": score.get("weighted_mean_region_dice"),
            "mean_region_dice": score.get("mean_region_dice"),
            "foreground_dice": score.get("foreground_dice"),
            "voxel_accuracy_inside_ground_truth_foreground": score.get(
                "voxel_accuracy_inside_ground_truth_foreground"
            ),
            "registered_mri_path": result.registered_mri_path,
            "transformed_labels_path": result.transformed_labels_path,
            "error": result.error,
        }


def score_transformed_labels_against_ground_truth(
    *,
    prediction_path: Path,
    ground_truth_path: Path,
    mapping_path: Path,
) -> dict[str, Any]:
    prediction_image, prediction = _load_label_data(prediction_path)
    ground_truth_image, ground_truth = _load_label_data(ground_truth_path)
    collapsed_prediction = _collapse_to_ma_parent(prediction, _load_parent_mapping(mapping_path))

    if prediction_image.shape[:3] == ground_truth_image.shape[:3] and np.allclose(
        prediction_image.affine,
        ground_truth_image.affine,
        atol=1e-5,
    ):
        aligned_ground_truth = ground_truth
        alignment = "direct_same_grid"
    else:
        resampled = resample_from_to(ground_truth_image, prediction_image, order=0)
        aligned_ground_truth = np.rint(np.asanyarray(resampled.dataobj)).astype(np.int32)
        alignment = "resampled_ground_truth_to_prediction_grid"

    labels = [int(value) for value in np.unique(aligned_ground_truth) if int(value) != 0]
    per_region, mean_region_dice, weighted_region_dice = _region_metrics(
        collapsed_prediction,
        aligned_ground_truth,
        labels,
    )
    foreground_truth = aligned_ground_truth > 0
    return {
        "comparison": "single extended atlas labels collapsed to Ma parent IDs vs Ma/NITRC labels",
        "prediction_path": str(prediction_path),
        "ground_truth_path": str(ground_truth_path),
        "ground_truth_alignment": alignment,
        "foreground_dice": _dice(collapsed_prediction > 0, foreground_truth),
        "mean_region_dice": mean_region_dice,
        "weighted_mean_region_dice": weighted_region_dice,
        "voxel_accuracy_all_voxels": float(np.mean(collapsed_prediction == aligned_ground_truth)),
        "voxel_accuracy_inside_ground_truth_foreground": (
            float(np.mean(collapsed_prediction[foreground_truth] == aligned_ground_truth[foreground_truth]))
            if np.any(foreground_truth)
            else None
        ),
        "per_region": per_region,
        "unique_predicted_collapsed": [int(value) for value in np.unique(collapsed_prediction)],
        "unique_ground_truth": [int(value) for value in np.unique(aligned_ground_truth)],
    }


def _load_label_data(path: Path) -> tuple[nib.Nifti1Image, np.ndarray]:
    image = nib.load(str(path))
    data = np.nan_to_num(np.asanyarray(image.dataobj), nan=0.0, posinf=0.0, neginf=0.0)
    while data.ndim > 3:
        data = data[..., 0]
    return image, np.rint(data).astype(np.int32)


def _load_parent_mapping(path: Path) -> dict[int, int]:
    mapping: dict[int, int] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            include = str(row.get("include", "")).strip().lower()
            parent_id = str(row.get("parent_ma_id", "")).strip()
            source_id = str(row.get("source_label_id", "")).strip()
            if include not in {"yes", "true", "1"} or not parent_id or not source_id:
                continue
            mapping[1000 + int(source_id)] = int(parent_id)
    return mapping


def _collapse_to_ma_parent(labels: np.ndarray, mapping: dict[int, int]) -> np.ndarray:
    collapsed = labels.copy()
    for derived_id, parent_id in mapping.items():
        collapsed[labels == derived_id] = parent_id
    return collapsed


def _dice(first: np.ndarray, second: np.ndarray) -> float | None:
    first_mask = first.astype(bool)
    second_mask = second.astype(bool)
    denominator = int(first_mask.sum()) + int(second_mask.sum())
    if denominator == 0:
        return None
    return float(2 * np.logical_and(first_mask, second_mask).sum() / denominator)


def _region_metrics(
    predicted: np.ndarray,
    truth: np.ndarray,
    labels: list[int],
) -> tuple[dict[str, Any], float | None, float | None]:
    per_region: dict[str, Any] = {}
    dice_values: list[float] = []
    weights: list[int] = []
    for label_id in labels:
        predicted_region = predicted == label_id
        truth_region = truth == label_id
        region_dice = _dice(predicted_region, truth_region)
        truth_voxels = int(truth_region.sum())
        per_region[str(label_id)] = {
            "dice": region_dice,
            "predicted_voxels": int(predicted_region.sum()),
            "ground_truth_voxels": truth_voxels,
        }
        if region_dice is not None:
            dice_values.append(region_dice)
            weights.append(truth_voxels)

    if not dice_values:
        return per_region, None, None
    dice_array = np.asarray(dice_values, dtype=np.float64)
    weight_array = np.asarray(weights, dtype=np.float64)
    return (
        per_region,
        float(np.mean(dice_array)),
        float(np.average(dice_array, weights=weight_array)) if np.any(weight_array) else None,
    )
