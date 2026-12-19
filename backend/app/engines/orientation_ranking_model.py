from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import nibabel as nib
import numpy as np
from scipy.ndimage import distance_transform_edt, zoom

from app.engines.registration_harmonization_engine import (
    RegistrationHarmonizationEngine,
)


class OrientationRankingModelError(Exception):
    """Raised when an experimental orientation model cannot be used safely."""


@dataclass(frozen=True)
class OrientationFeatureConfig:
    grid_size: int = 16
    maximum_spacing_ratio: float = 8.0

    def __post_init__(self) -> None:
        if self.grid_size < 8:
            raise ValueError("Orientation feature grid size must be at least 8")
        if not math.isfinite(self.maximum_spacing_ratio) or self.maximum_spacing_ratio < 1.0:
            raise ValueError("Maximum spacing ratio must be finite and at least one")


@dataclass(frozen=True)
class OrientationTrainingSubject:
    subject_id: str
    canonical_mask: np.ndarray
    canonical_spacing_mm: tuple[float, float, float]


@dataclass(frozen=True)
class RankedOrientation:
    orientation: str
    rank: int
    score: float
    probability: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "orientation": self.orientation,
            "rank": self.rank,
            "score": self.score,
            "probability": self.probability,
        }


@dataclass(frozen=True)
class OrientationRankingResult:
    candidates: tuple[RankedOrientation, ...]
    top_probability: float
    top_two_margin: float
    abstained: bool
    abstention_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_type": "mask_shape_linear_ranker",
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "top_probability": self.top_probability,
            "top_two_margin": self.top_two_margin,
            "abstained": self.abstained,
            "abstention_reasons": list(self.abstention_reasons),
        }


class OrientationMaskFeatureExtractor:
    """Creates contrast-independent shape features from a supplied brain mask."""

    def __init__(self, config: OrientationFeatureConfig | None = None) -> None:
        self.config = config or OrientationFeatureConfig()

    @property
    def feature_count(self) -> int:
        size = self.config.grid_size
        return (2 * size**3) + (3 * size**2) + (3 * size)

    def extract(
        self,
        mask: np.ndarray,
        *,
        spacing_mm: Sequence[float],
    ) -> np.ndarray:
        normalized = self.normalize_mask_grid(mask, spacing_mm=spacing_mm)
        return self.extract_normalized_grid(normalized)

    def normalize_mask_grid(
        self,
        mask: np.ndarray,
        *,
        spacing_mm: Sequence[float],
    ) -> np.ndarray:
        cropped = self.prepare_cropped_mask(mask)
        spacing = self._validated_spacing(spacing_mm)
        return self._resize_prepared_mask(cropped, spacing=spacing)

    def prepare_cropped_mask(
        self,
        mask: np.ndarray,
    ) -> np.ndarray:
        binary = self._validated_mask(mask)
        return self._crop_mask(binary)

    def resize_physical_mask(
        self,
        cropped: np.ndarray,
        *,
        spacing_mm: Sequence[float],
    ) -> np.ndarray:
        cropped = self._validated_mask(cropped)
        spacing = self._validated_spacing(spacing_mm)
        return self._resize_prepared_mask(cropped, spacing=spacing)

    def _resize_prepared_mask(
        self,
        cropped: np.ndarray,
        *,
        spacing: tuple[float, float, float],
    ) -> np.ndarray:
        spacing = np.asarray(spacing, dtype=np.float64)
        spacing /= float(np.min(spacing))
        spacing = np.minimum(spacing, self.config.maximum_spacing_ratio)
        physical_extents = np.asarray(cropped.shape, dtype=np.float64) * spacing
        usable_size = max(self.config.grid_size - 2, 1)
        target_shape = np.maximum(
            1,
            np.rint(physical_extents / float(np.max(physical_extents)) * usable_size),
        ).astype(np.int64)
        factors = target_shape / np.asarray(cropped.shape, dtype=np.float64)
        resized = zoom(
            cropped.astype(np.uint8),
            tuple(float(value) for value in factors),
            order=0,
            mode="nearest",
            prefilter=False,
        ).astype(np.float32)
        target = (self.config.grid_size,) * 3
        return self._fit_shape(resized, target)

    def extract_normalized_grid(self, normalized: np.ndarray) -> np.ndarray:
        normalized = np.asarray(normalized, dtype=np.float32)
        expected_shape = (self.config.grid_size,) * 3
        if normalized.shape != expected_shape or np.count_nonzero(normalized) < 8:
            raise OrientationRankingModelError(
                "Normalized orientation mask grid is invalid"
            )

        distance = distance_transform_edt(normalized)
        maximum_distance = float(np.max(distance))
        if maximum_distance > 0:
            distance = distance / maximum_distance

        projections = [
            np.max(normalized, axis=axis).astype(np.float32, copy=False).ravel()
            for axis in range(3)
        ]
        profiles = [
            np.mean(normalized, axis=tuple(item for item in range(3) if item != axis))
            .astype(np.float32, copy=False)
            .ravel()
            for axis in range(3)
        ]
        features = np.concatenate(
            (
                normalized.astype(np.float32, copy=False).ravel(),
                distance.astype(np.float32, copy=False).ravel(),
                *projections,
                *profiles,
            )
        )
        if features.size != self.feature_count or not np.isfinite(features).all():
            raise OrientationRankingModelError(
                "Orientation feature extraction produced an invalid vector"
            )
        return features

    def _validated_mask(self, values: np.ndarray) -> np.ndarray:
        array = np.squeeze(np.asarray(values))
        if array.ndim != 3:
            raise OrientationRankingModelError("Orientation ranking requires a 3D brain mask")
        finite = np.isfinite(array)
        binary = finite & (array != 0)
        if int(np.count_nonzero(binary)) < 64:
            raise OrientationRankingModelError(
                "Orientation ranking requires at least 64 foreground mask voxels"
            )
        coordinates = np.argwhere(binary)
        extents = coordinates.max(axis=0) - coordinates.min(axis=0) + 1
        if np.any(extents < 4):
            raise OrientationRankingModelError(
                "Orientation ranking requires a volumetric mask with extent on every axis"
            )
        return binary

    def _validated_spacing(self, values: Sequence[float]) -> tuple[float, float, float]:
        spacing = tuple(float(value) for value in values)
        if len(spacing) != 3 or any(
            not math.isfinite(value) or value <= 0.0 for value in spacing
        ):
            raise OrientationRankingModelError(
                "Orientation ranking requires three positive finite voxel spacings"
            )
        return spacing  # type: ignore[return-value]

    def _crop_mask(self, mask: np.ndarray) -> np.ndarray:
        coordinates = np.argwhere(mask)
        lower = coordinates.min(axis=0)
        upper = coordinates.max(axis=0) + 1
        extents = upper - lower
        padding = np.maximum(1, np.ceil(extents * 0.04).astype(int))
        lower = np.maximum(0, lower - padding)
        upper = np.minimum(np.asarray(mask.shape), upper + padding)
        cropped = mask[
            int(lower[0]) : int(upper[0]),
            int(lower[1]) : int(upper[1]),
            int(lower[2]) : int(upper[2]),
        ]
        return cropped

    def _fit_shape(
        self,
        values: np.ndarray,
        target: tuple[int, int, int],
    ) -> np.ndarray:
        result = np.zeros(target, dtype=np.float32)
        source_slices: list[slice] = []
        target_slices: list[slice] = []
        for source_size, target_size in zip(values.shape, target):
            copy_size = min(source_size, target_size)
            source_start = max(0, (source_size - copy_size) // 2)
            target_start = max(0, (target_size - copy_size) // 2)
            source_slices.append(slice(source_start, source_start + copy_size))
            target_slices.append(slice(target_start, target_start + copy_size))
        result[tuple(target_slices)] = values[tuple(source_slices)]
        return result


class OrientationRankingModel:
    """Experimental 24-class linear ranker for whole-brain mask orientation."""

    ARTIFACT_VERSION = 1
    CANONICAL_ORIENTATION = "ras"

    def __init__(
        self,
        *,
        orientations: Sequence[str],
        weights: np.ndarray,
        bias: np.ndarray,
        feature_mean: np.ndarray,
        feature_scale: np.ndarray,
        feature_config: OrientationFeatureConfig,
        temperature: float,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.orientations = tuple(str(value).strip().casefold() for value in orientations)
        self.weights = np.asarray(weights, dtype=np.float32)
        self.bias = np.asarray(bias, dtype=np.float32)
        self.feature_mean = np.asarray(feature_mean, dtype=np.float32)
        self.feature_scale = np.asarray(feature_scale, dtype=np.float32)
        self.feature_config = feature_config
        self.temperature = float(temperature)
        self.metadata = dict(metadata or {})
        self.feature_extractor = OrientationMaskFeatureExtractor(feature_config)
        self._validate_model()

    @classmethod
    def orientation_classes(cls) -> tuple[str, ...]:
        engine = RegistrationHarmonizationEngine()
        return engine.proper_orientation_hypotheses(cls.CANONICAL_ORIENTATION)

    @classmethod
    def fit(
        cls,
        subjects: Sequence[OrientationTrainingSubject],
        *,
        feature_config: OrientationFeatureConfig | None = None,
        ridge_strength: float = 5.0,
        solver: str = "ridge_dual",
        metadata: dict[str, Any] | None = None,
    ) -> OrientationRankingModel:
        if len(subjects) < 2:
            raise OrientationRankingModelError(
                "Orientation model training requires at least two independent subjects"
            )
        if not math.isfinite(ridge_strength) or ridge_strength <= 0:
            raise OrientationRankingModelError("Ridge strength must be positive and finite")
        identifiers = [subject.subject_id.strip() for subject in subjects]
        if any(not identifier for identifier in identifiers) or len(set(identifiers)) != len(
            identifiers
        ):
            raise OrientationRankingModelError(
                "Orientation training subject identifiers must be unique and non-empty"
            )

        config = feature_config or OrientationFeatureConfig()
        matrices = [
            cls.extract_subject_feature_matrix(subject, feature_config=config)
            for subject in subjects
        ]
        features = np.vstack(matrices)
        labels = np.tile(np.arange(24, dtype=np.int64), len(subjects))
        return cls.fit_precomputed(
            features,
            labels,
            feature_config=config,
            ridge_strength=ridge_strength,
            solver=solver,
            subject_count=len(subjects),
            metadata=metadata,
        )

    @classmethod
    def extract_subject_feature_matrix(
        cls,
        subject: OrientationTrainingSubject,
        *,
        feature_config: OrientationFeatureConfig | None = None,
    ) -> np.ndarray:
        config = feature_config or OrientationFeatureConfig()
        extractor = OrientationMaskFeatureExtractor(config)
        canonical_cropped = extractor.prepare_cropped_mask(subject.canonical_mask)
        canonical_spacing = extractor._validated_spacing(subject.canonical_spacing_mm)
        orientation_math = RegistrationHarmonizationEngine()
        rows: list[np.ndarray] = []
        for orientation in cls.orientation_classes():
            rotated_cropped = orientation_math.map_orientation(
                canonical_cropped,
                source_orientation=cls.CANONICAL_ORIENTATION,
                target_orientation=orientation,
            )
            rotated_spacing = orientation_math.map_axis_values(
                canonical_spacing,
                source_orientation=cls.CANONICAL_ORIENTATION,
                target_orientation=orientation,
            )
            rotated_grid = extractor._resize_prepared_mask(
                rotated_cropped,
                spacing=rotated_spacing,
            )
            rows.append(extractor.extract_normalized_grid(rotated_grid))
        return np.vstack(rows).astype(np.float32)

    @classmethod
    def fit_precomputed(
        cls,
        features: np.ndarray,
        labels: np.ndarray,
        *,
        feature_config: OrientationFeatureConfig,
        ridge_strength: float = 5.0,
        solver: str = "ridge_dual",
        subject_count: int,
        metadata: dict[str, Any] | None = None,
    ) -> OrientationRankingModel:
        if subject_count < 2:
            raise OrientationRankingModelError(
                "Orientation model training requires at least two independent subjects"
            )
        if not math.isfinite(ridge_strength) or ridge_strength <= 0:
            raise OrientationRankingModelError("Ridge strength must be positive and finite")
        if solver not in {"ridge_dual", "diagonal_centroid"}:
            raise OrientationRankingModelError(
                "Orientation model solver must be ridge_dual or diagonal_centroid"
            )
        orientations = cls.orientation_classes()
        feature_values = np.asarray(features, dtype=np.float64)
        label_values = np.asarray(labels, dtype=np.int64)
        expected_feature_count = OrientationMaskFeatureExtractor(
            feature_config
        ).feature_count
        if (
            feature_values.ndim != 2
            or feature_values.shape[0] != label_values.size
            or feature_values.shape[1] != expected_feature_count
            or feature_values.shape[0] < 48
            or not np.isfinite(feature_values).all()
        ):
            raise OrientationRankingModelError(
                "Precomputed orientation training features are invalid"
            )
        if (
            label_values.ndim != 1
            or np.any(label_values < 0)
            or np.any(label_values >= len(orientations))
            or set(label_values.tolist()) != set(range(len(orientations)))
        ):
            raise OrientationRankingModelError(
                "Precomputed orientation labels must cover all 24 rotation classes"
            )

        features = feature_values
        labels = label_values
        feature_mean = np.mean(features, axis=0)
        feature_scale = np.std(features, axis=0)
        feature_scale[feature_scale < 1.0e-6] = 1.0
        normalized = (features - feature_mean) / feature_scale
        if solver == "ridge_dual":
            targets = np.eye(len(orientations), dtype=np.float64)[labels]
            augmented = np.column_stack((normalized, np.ones(normalized.shape[0])))
            gram = augmented @ augmented.T
            gram.flat[:: gram.shape[0] + 1] += ridge_strength
            try:
                dual = np.linalg.solve(gram, targets)
            except np.linalg.LinAlgError as exc:
                raise OrientationRankingModelError(
                    "Orientation model training could not solve the regularized system"
                ) from exc
            parameters = augmented.T @ dual
            weights = parameters[:-1]
            bias = parameters[-1]
        else:
            centroids = np.vstack(
                [
                    np.mean(normalized[labels == class_index], axis=0)
                    for class_index in range(len(orientations))
                ]
            )
            samples_per_class = min(
                int(np.count_nonzero(labels == class_index))
                for class_index in range(len(orientations))
            )
            shrinkage = samples_per_class / (samples_per_class + ridge_strength)
            centroids *= shrinkage
            weights = centroids.T
            bias = -0.5 * np.sum(centroids**2, axis=1)
        training_logits = normalized @ weights + bias
        temperature = max(float(np.std(training_logits)), 1.0e-3)

        training_metadata = dict(metadata or {})
        training_metadata.update(
            {
                "subject_count": subject_count,
                "training_sample_count": int(features.shape[0]),
                "ridge_strength": ridge_strength,
                "solver": solver,
                "probabilities_calibrated": False,
                "experimental": True,
            }
        )
        return cls(
            orientations=orientations,
            weights=weights,
            bias=bias,
            feature_mean=feature_mean,
            feature_scale=feature_scale,
            feature_config=feature_config,
            temperature=temperature,
            metadata=training_metadata,
        )

    def rank(
        self,
        mask: np.ndarray,
        *,
        spacing_mm: Sequence[float],
        limit: int = 5,
        minimum_top_probability: float = 0.25,
        minimum_top_two_margin: float = 0.05,
    ) -> OrientationRankingResult:
        features = self.feature_extractor.extract(mask, spacing_mm=spacing_mm)
        return self.rank_features(
            features,
            limit=limit,
            minimum_top_probability=minimum_top_probability,
            minimum_top_two_margin=minimum_top_two_margin,
        )

    def rank_features(
        self,
        features: np.ndarray,
        *,
        limit: int = 5,
        minimum_top_probability: float = 0.25,
        minimum_top_two_margin: float = 0.05,
    ) -> OrientationRankingResult:
        if limit <= 0:
            raise OrientationRankingModelError("Orientation result limit must be positive")
        features = np.asarray(features, dtype=np.float32)
        if features.shape != self.feature_mean.shape or not np.isfinite(features).all():
            raise OrientationRankingModelError(
                "Precomputed orientation inference features are invalid"
            )
        normalized = (features - self.feature_mean) / self.feature_scale
        scores = normalized @ self.weights + self.bias
        probabilities = self._softmax(scores / self.temperature)
        order = np.argsort(scores)[::-1]
        selected = order[: min(limit, len(order))]
        candidates = tuple(
            RankedOrientation(
                orientation=self.orientations[int(index)],
                rank=rank,
                score=float(scores[int(index)]),
                probability=float(probabilities[int(index)]),
            )
            for rank, index in enumerate(selected, start=1)
        )
        top_probability = float(probabilities[int(order[0])])
        top_two_margin = float(
            probabilities[int(order[0])] - probabilities[int(order[1])]
        )
        reasons: list[str] = []
        if top_probability < minimum_top_probability:
            reasons.append(
                f"Top orientation probability {top_probability:.3f} is below "
                f"{minimum_top_probability:.3f}"
            )
        if top_two_margin < minimum_top_two_margin:
            reasons.append(
                f"Top-two probability margin {top_two_margin:.3f} is below "
                f"{minimum_top_two_margin:.3f}"
            )
        return OrientationRankingResult(
            candidates=candidates,
            top_probability=top_probability,
            top_two_margin=top_two_margin,
            abstained=bool(reasons),
            abstention_reasons=tuple(reasons),
        )

    def rank_mask_file(
        self,
        mask_path: str | Path,
        *,
        limit: int = 5,
    ) -> OrientationRankingResult:
        path = Path(mask_path)
        try:
            image = nib.load(str(path), mmap=True)
            values = np.asanyarray(image.dataobj)
            spacing = tuple(float(value) for value in image.header.get_zooms()[:3])
        except Exception as exc:
            raise OrientationRankingModelError(
                f"Could not read orientation mask: {path}"
            ) from exc
        return self.rank(values, spacing_mm=spacing, limit=limit)

    def save(self, path: str | Path) -> Path:
        output = Path(path)
        if output.suffix.casefold() != ".npz":
            raise OrientationRankingModelError(
                "Orientation model artifacts must use the .npz extension"
            )
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "artifact_version": self.ARTIFACT_VERSION,
            "canonical_orientation": self.CANONICAL_ORIENTATION,
            "grid_size": self.feature_config.grid_size,
            "maximum_spacing_ratio": self.feature_config.maximum_spacing_ratio,
            "temperature": self.temperature,
            "metadata": self.metadata,
        }
        np.savez_compressed(
            output,
            orientations=np.asarray(self.orientations),
            weights=self.weights,
            bias=self.bias,
            feature_mean=self.feature_mean,
            feature_scale=self.feature_scale,
            metadata_json=np.asarray(json.dumps(payload, sort_keys=True)),
        )
        return output

    @classmethod
    def load(cls, path: str | Path) -> OrientationRankingModel:
        artifact = Path(path)
        try:
            with np.load(artifact, allow_pickle=False) as values:
                metadata_payload = json.loads(str(values["metadata_json"].item()))
                artifact_version = int(metadata_payload["artifact_version"])
                if artifact_version != cls.ARTIFACT_VERSION:
                    raise OrientationRankingModelError(
                        f"Unsupported orientation model artifact version: {artifact_version}"
                    )
                return cls(
                    orientations=tuple(str(value) for value in values["orientations"].tolist()),
                    weights=values["weights"],
                    bias=values["bias"],
                    feature_mean=values["feature_mean"],
                    feature_scale=values["feature_scale"],
                    feature_config=OrientationFeatureConfig(
                        grid_size=int(metadata_payload["grid_size"]),
                        maximum_spacing_ratio=float(
                            metadata_payload["maximum_spacing_ratio"]
                        ),
                    ),
                    temperature=float(metadata_payload["temperature"]),
                    metadata=dict(metadata_payload.get("metadata") or {}),
                )
        except OrientationRankingModelError:
            raise
        except Exception as exc:
            raise OrientationRankingModelError(
                f"Could not load orientation model artifact: {artifact}"
            ) from exc

    def _validate_model(self) -> None:
        expected_orientations = set(self.orientation_classes())
        if len(self.orientations) != 24 or set(self.orientations) != expected_orientations:
            raise OrientationRankingModelError(
                "Orientation model must contain exactly the 24 proper rotations"
            )
        feature_count = self.feature_extractor.feature_count
        if self.weights.shape != (feature_count, 24):
            raise OrientationRankingModelError("Orientation model weight dimensions are invalid")
        if self.bias.shape != (24,):
            raise OrientationRankingModelError("Orientation model bias dimensions are invalid")
        if self.feature_mean.shape != (feature_count,) or self.feature_scale.shape != (
            feature_count,
        ):
            raise OrientationRankingModelError(
                "Orientation model feature normalization dimensions are invalid"
            )
        if not all(
            np.isfinite(values).all()
            for values in (
                self.weights,
                self.bias,
                self.feature_mean,
                self.feature_scale,
            )
        ):
            raise OrientationRankingModelError("Orientation model contains non-finite values")
        if np.any(self.feature_scale <= 0):
            raise OrientationRankingModelError("Orientation feature scales must be positive")
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise OrientationRankingModelError("Orientation model temperature must be positive")

    def _softmax(self, values: np.ndarray) -> np.ndarray:
        shifted = values - np.max(values)
        exponentials = np.exp(shifted)
        return exponentials / np.sum(exponentials)
