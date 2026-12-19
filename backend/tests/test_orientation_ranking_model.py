from __future__ import annotations

import numpy as np
import pytest

from app.engines.orientation_ranking_model import (
    OrientationFeatureConfig,
    OrientationMaskFeatureExtractor,
    OrientationRankingModel,
    OrientationRankingModelError,
    OrientationTrainingSubject,
)
from app.engines.registration_harmonization_engine import (
    RegistrationHarmonizationEngine,
)


def asymmetric_mask(offset: int = 0) -> np.ndarray:
    coordinates = np.indices((34, 24, 18), dtype=np.float32)
    center = np.asarray((17 + offset * 0.15, 12, 9))[:, None, None, None]
    radii = np.asarray((13, 9, 6.5))[:, None, None, None]
    mask = np.sum(((coordinates - center) / radii) ** 2, axis=0) <= 1.0
    mask[:8, :9, :7] = False
    mask[22:29, 5:11, 10:16] = True
    mask[13:18, 17:22, 3:8] = True
    return mask


def training_subject(identifier: str, offset: int) -> OrientationTrainingSubject:
    return OrientationTrainingSubject(
        subject_id=identifier,
        canonical_mask=asymmetric_mask(offset),
        canonical_spacing_mm=(0.08, 0.1, 0.13),
    )


def test_orientation_classes_are_exactly_the_24_proper_rotations() -> None:
    engine = RegistrationHarmonizationEngine()
    orientations = OrientationRankingModel.orientation_classes()

    assert len(orientations) == 24
    assert len(set(orientations)) == 24
    assert all(
        engine.orientation_transform_determinant("ras", orientation) == 1
        for orientation in orientations
    )


def test_feature_extractor_preserves_a_fixed_feature_shape() -> None:
    extractor = OrientationMaskFeatureExtractor(OrientationFeatureConfig(grid_size=8))

    features = extractor.extract(
        asymmetric_mask(),
        spacing_mm=(0.08, 0.1, 0.13),
    )

    assert features.shape == (extractor.feature_count,)
    assert np.isfinite(features).all()


def test_feature_extractor_rejects_non_volumetric_mask() -> None:
    extractor = OrientationMaskFeatureExtractor()

    with pytest.raises(OrientationRankingModelError):
        extractor.extract(np.ones((20, 20)), spacing_mm=(0.1, 0.1, 0.1))


def test_trained_model_ranks_a_known_proper_rotation_and_round_trips(tmp_path) -> None:
    subjects = [training_subject(f"mouse_{index}", index) for index in range(4)]
    model = OrientationRankingModel.fit(
        subjects,
        feature_config=OrientationFeatureConfig(grid_size=8),
        ridge_strength=2.0,
    )
    orientation_math = RegistrationHarmonizationEngine()
    expected = model.orientations[9]
    observed = orientation_math.map_orientation(
        subjects[0].canonical_mask,
        source_orientation="ras",
        target_orientation=expected,
    )
    observed_spacing = orientation_math.map_axis_values(
        subjects[0].canonical_spacing_mm,
        source_orientation="ras",
        target_orientation=expected,
    )

    ranking = model.rank(
        observed,
        spacing_mm=observed_spacing,
        limit=5,
        minimum_top_probability=0.0,
        minimum_top_two_margin=0.0,
    )
    assert expected in [candidate.orientation for candidate in ranking.candidates]

    artifact = tmp_path / "orientation_model.npz"
    model.save(artifact)
    restored = OrientationRankingModel.load(artifact)
    restored_ranking = restored.rank(
        observed,
        spacing_mm=observed_spacing,
        limit=5,
        minimum_top_probability=0.0,
        minimum_top_two_margin=0.0,
    )
    assert [candidate.orientation for candidate in restored_ranking.candidates] == [
        candidate.orientation for candidate in ranking.candidates
    ]


def test_model_artifact_requires_npz_extension(tmp_path) -> None:
    model = OrientationRankingModel.fit(
        [training_subject("one", 0), training_subject("two", 1)],
        feature_config=OrientationFeatureConfig(grid_size=8),
    )

    with pytest.raises(OrientationRankingModelError):
        model.save(tmp_path / "orientation_model.bin")


def test_diagonal_centroid_solver_ranks_a_training_rotation() -> None:
    subjects = [training_subject(f"mouse_{index}", index) for index in range(4)]
    model = OrientationRankingModel.fit(
        subjects,
        feature_config=OrientationFeatureConfig(grid_size=8),
        solver="diagonal_centroid",
    )
    features = model.extract_subject_feature_matrix(
        subjects[1],
        feature_config=model.feature_config,
    )

    ranking = model.rank_features(
        features[5],
        limit=3,
        minimum_top_probability=0.0,
        minimum_top_two_margin=0.0,
    )

    assert model.orientations[5] in [
        candidate.orientation for candidate in ranking.candidates
    ]
