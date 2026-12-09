from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest

from app.engines.batch_validation_engine import (
    BatchValidationEngine,
    BatchValidationError,
)


def _write_pair(
    root: Path,
    subject: str,
    *,
    invivo_spelling: str = "invivo",
    label_affine_shift: float = 0.0,
) -> None:
    affine = np.diag([0.1, 0.1, 0.1, 1.0])
    mri = np.zeros((8, 9, 10), dtype=np.float32)
    mri[1:7, 1:8, 1:9] = 20.0
    labels = np.zeros(mri.shape, dtype=np.int16)
    labels[1:4, 1:8, 1:9] = 1
    labels[4:7, 1:8, 1:9] = 2
    label_affine = affine.copy()
    label_affine[0, 3] += label_affine_shift
    nib.save(
        nib.Nifti1Image(mri, affine),
        str(root / f"C57_{subject}_{invivo_spelling}.nii"),
    )
    nib.save(
        nib.Nifti1Image(labels, label_affine),
        str(root / f"Atlas_{subject}_invivo.nii"),
    )


def test_discovers_and_fingerprints_complete_published_pairs(tmp_path: Path) -> None:
    _write_pair(tmp_path, "ab1")
    _write_pair(tmp_path, "y81", invivo_spelling="Invivo")
    engine = BatchValidationEngine(expected_case_count=2)

    inventory = engine.discover_dataset(tmp_path)

    assert len(inventory.cases) == 2
    assert len(inventory.dataset_fingerprint_sha256) == 64
    assert {case.case_id for case in inventory.cases} == {"bnl_ab1", "bnl_y81"}
    assert all(case.source_nonzero_value_count == 2 for case in inventory.cases)
    assert all(case.spacing_mm == pytest.approx((0.1, 0.1, 0.1)) for case in inventory.cases)
    assert inventory.to_dict()["invalid_endpoint_not_claimed"].startswith("Region-wise Dice")
    assert engine.select_cases(inventory, ["y81"])[0].case_id == "bnl_y81"


def test_rejects_incomplete_dataset_pairing(tmp_path: Path) -> None:
    affine = np.eye(4)
    nib.save(
        nib.Nifti1Image(np.ones((4, 4, 4), dtype=np.float32), affine),
        str(tmp_path / "C57_ab1_invivo.nii"),
    )

    with pytest.raises(BatchValidationError, match="pairing is incomplete"):
        BatchValidationEngine(expected_case_count=1).discover_dataset(tmp_path)


def test_rejects_mri_label_physical_space_mismatch(tmp_path: Path) -> None:
    _write_pair(tmp_path, "ab1", label_affine_shift=0.5)

    with pytest.raises(BatchValidationError, match="physical-space mismatch"):
        BatchValidationEngine(expected_case_count=1).discover_dataset(tmp_path)


def test_exploratory_approval_is_explicitly_not_human_approved() -> None:
    engine = BatchValidationEngine(expected_case_count=1)
    preparations = [
        {
            "case": {"case_id": "bnl_ab1"},
            "preparation": {
                "candidates": [
                    {"rank": 2, "name": "second", "score": 0.8},
                    {"rank": 1, "name": "first", "score": 0.9},
                ]
            },
            "preview_directory": "previews",
        }
    ]

    pending = engine.create_approval_template(preparations)
    approved = engine.approve_top_candidates_for_exploration(pending)

    decision = approved["cases"]["bnl_ab1"]
    assert decision["candidate_name"] == "first"
    assert decision["selection_authority"] == "exploratory_top_qc_not_human_approved"
    assert approved["scientific_status"] == (
        "exploratory_automatic_selection_not_human_approved"
    )


def test_summarizes_release_rate_and_physical_metrics() -> None:
    engine = BatchValidationEngine(expected_case_count=1)
    results = [
        {
            "case_id": "bnl_ab1",
            "status": "completed",
            "selection_authority": "exploratory_top_qc_not_human_approved",
            "qc": {
                "metrics": {
                    "foreground_dice": 0.9,
                    "foreground_jaccard": 0.82,
                    "foreground_precision": 0.91,
                    "foreground_recall": 0.89,
                    "mean_symmetric_surface_distance_mm": 0.12,
                    "hausdorff_95_mm": 0.4,
                    "gradient_magnitude_correlation_inside_overlap": 0.5,
                }
            },
            "harmonization_qc": {
                "final_registration": {
                    "overlap": {
                        "dice": 0.9,
                        "jaccard": 0.82,
                        "precision": 0.91,
                        "recall": 0.89,
                    },
                    "gradient_magnitude_correlation": 0.5,
                    "inverse_consistency": {"percentile_95_error_mm": 0.4},
                    "deformation_plausibility": {"sd_log_jacobian": 0.04},
                }
            },
        },
        {
            "case_id": "bnl_y81",
            "status": "withheld",
            "selection_authority": "exploratory_top_qc_not_human_approved",
            "qc": None,
            "harmonization_qc": {
                "final_registration": {
                    "overlap": {
                        "dice": 0.8,
                        "jaccard": 0.67,
                        "precision": 0.82,
                        "recall": 0.78,
                    },
                    "gradient_magnitude_correlation": 0.3,
                    "inverse_consistency": {"percentile_95_error_mm": 0.48},
                    "deformation_plausibility": {"sd_log_jacobian": 0.05},
                }
            },
        },
    ]

    summary = engine.summarize(results)

    assert summary["completed_case_count"] == 1
    assert summary["labels_withheld_case_count"] == 1
    assert summary["label_release_fraction"] == pytest.approx(0.5)
    assert summary["aggregate_metrics"]["foreground_dice"]["median"] == pytest.approx(0.9)
    assert summary["aggregate_best_candidate_qc_metrics"]["foreground_dice"][
        "median"
    ] == pytest.approx(0.85)
    assert summary["scientific_status"] == (
        "exploratory_automatic_selection_not_human_approved"
    )


def test_reuses_only_matching_signed_case_result(tmp_path: Path) -> None:
    engine = BatchValidationEngine(expected_case_count=1)
    signature = "0123456789abcdef" + "0" * 48
    output = (
        tmp_path
        / "case_bnl_ab1"
        / "registration"
        / signature[:16]
        / "batch_case_result.json"
    )
    output.parent.mkdir(parents=True)
    output.write_text(
        json.dumps(
            {
                "case_id": "bnl_ab1",
                "status": "withheld",
                "approved_affine_candidate": "masked_cog_affine",
                "selection_authority": "exploratory_top_qc_not_human_approved",
            }
        ),
        encoding="utf-8",
    )
    registration_engine = SimpleNamespace(results_root=tmp_path)

    cached = engine._cached_case_result(
        registration_engine=registration_engine,
        case_id="bnl_ab1",
        signature=signature,
        candidate_name="masked_cog_affine",
        selection_authority="exploratory_top_qc_not_human_approved",
    )

    assert cached is not None
    assert cached["cached"] is True
    assert (
        engine._cached_case_result(
            registration_engine=registration_engine,
            case_id="bnl_ab1",
            signature=signature,
            candidate_name="different_candidate",
            selection_authority="exploratory_top_qc_not_human_approved",
        )
        is None
    )
