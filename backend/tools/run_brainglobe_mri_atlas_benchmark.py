from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt


BACKEND_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.engines.acquisition_harmonization_engine import AcquisitionHarmonizationEngine  # noqa: E402
from app.engines.brainglobe_registration_engine import (  # noqa: E402
    BrainGlobeRegistrationEngine,
    BrainGlobeRoutePlanner,
)
from app.engines.nifti_reader_engine import NiftiMetadataResult, NiftiReaderEngine  # noqa: E402
from tools.assess_brainglobe_ccfv3_proof import assess  # noqa: E402


DEFAULT_PACKAGE_ROOT = PROJECT_ROOT / "references" / "ma-in-vivo" / "package" / "BNL_NHMFL_In-vivo"
DEFAULT_MRI = DEFAULT_PACKAGE_ROOT / "C57_ab1_invivo.nii"
DEFAULT_LABELS = DEFAULT_PACKAGE_ROOT / "Atlas_ab1_invivo.nii"
DEFAULT_RUNTIME_ROOT = BACKEND_ROOT / "storage" / "brainglobe_runtime"
DEFAULT_RESULTS_ROOT = BACKEND_ROOT / "storage" / "brainglobe_mri_atlas_benchmark"
DEFAULT_BRAINREG = PROJECT_ROOT / ".venv-brainreg" / "Scripts" / "brainreg.exe"

ATLAS_SPECS = (
    {
        "atlas_name": "duke_mouse_100um",
        "native_resolution_um": 100.0,
        "modality": "diffusion_mri_mean_diffusivity",
        "declared_regions": 180,
    },
    {
        "atlas_name": "dorr_mouse_mri_32um",
        "native_resolution_um": 32.0,
        "modality": "t2_weighted_mri",
        "declared_regions": 63,
    },
    {
        "atlas_name": "perens_stereotaxic_mri_mouse_25um",
        "native_resolution_um": 25.0,
        "modality": "mri",
        "declared_regions": 840,
    },
)


def _reference_metadata() -> NiftiMetadataResult:
    spacing = (0.1, 0.1, 0.1)
    return NiftiMetadataResult(
        file_path="brainglobe://mri-atlas-benchmark/100um",
        file_name="mri-atlas-benchmark-100um",
        file_size_bytes=0,
        metadata={"voxel_units": "mm", "source": "BrainGlobe MRI atlas benchmark"},
        dimensions=(189, 90, 112),
        spacing=spacing,
        affine_matrix=[
            [0.1, 0.0, 0.0, 0.0],
            [0.0, 0.1, 0.0, 0.0],
            [0.0, 0.0, 0.1, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        orientation=("R", "A", "S"),
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark MRI-matched BrainGlobe atlases on one labeled mouse MRI"
    )
    parser.add_argument("--mri", type=Path, default=DEFAULT_MRI)
    parser.add_argument(
        "--mask",
        type=Path,
        default=DEFAULT_LABELS,
        help="Manual labels or binary brain mask; nonzero voxels define the brain ground truth",
    )
    parser.add_argument("--case-prefix", default="ab1_mri_atlas_benchmark_v1")
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--brainreg", type=Path, default=DEFAULT_BRAINREG)
    parser.add_argument("--runtime-root", type=Path, default=DEFAULT_RUNTIME_ROOT)
    parser.add_argument(
        "--atlas",
        dest="atlas_names",
        action="append",
        choices=[str(item["atlas_name"]) for item in ATLAS_SPECS],
        help="Run only this atlas. Repeat the option to select more than one.",
    )
    return parser.parse_args()


def _plot_report(
    successes: list[dict[str, object]],
    output_path: Path,
    *,
    case_label: str,
) -> None:
    names = [str(item["atlas_name"]).replace("_mouse", "").replace("_", "\n") for item in successes]
    metrics = [item["qc"]["metrics"] for item in successes]  # type: ignore[index]
    dice = [float(item["foreground_dice"]) for item in metrics]  # type: ignore[index]
    surface = [float(item["mean_symmetric_surface_distance_mm"]) for item in metrics]  # type: ignore[index]
    gradient = [float(item["gradient_magnitude_correlation_inside_overlap"]) for item in metrics]  # type: ignore[index]

    figure, axes = plt.subplots(1, 3, figsize=(12.5, 4.4), constrained_layout=True)
    colors = ["#3f8efc", "#35b779", "#f6a03c"][: len(names)]
    axes[0].bar(names, dice, color=colors)
    axes[0].set_title("Foreground Dice (higher is better)")
    axes[0].set_ylim(0.0, 1.0)
    axes[1].bar(names, surface, color=colors)
    axes[1].set_title("Mean surface distance, mm (lower is better)")
    axes[2].bar(names, gradient, color=colors)
    axes[2].set_title("Gradient correlation (higher is better)")
    for axis in axes:
        axis.tick_params(axis="x", labelsize=8)
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle(f"BrainGlobe MRI atlas benchmark on {case_label}")
    figure.savefig(output_path, dpi=220, facecolor="white")
    plt.close(figure)


def main() -> int:
    args = _parse_args()
    source_metadata = NiftiReaderEngine().read_metadata(args.mri)
    harmonization = AcquisitionHarmonizationEngine().profile(
        source_metadata=source_metadata,
        reference_metadata=_reference_metadata(),
    )
    planner = BrainGlobeRoutePlanner()
    engine = BrainGlobeRegistrationEngine(
        results_root=args.results_root,
        brainreg_executable=args.brainreg,
        brainglobe_config_dir=args.runtime_root / "config",
        atlas_cache_root=args.runtime_root / "harmonized_atlases",
    )
    selected_names = set(args.atlas_names or ())
    specifications = tuple(
        item
        for item in ATLAS_SPECS
        if not selected_names or str(item["atlas_name"]) in selected_names
    )

    benchmark_results: list[dict[str, object]] = []
    for specification in specifications:
        atlas_name = str(specification["atlas_name"])
        plan = planner.create_atlas_plan(
            source_metadata=source_metadata,
            harmonization=harmonization,
            atlas_name=atlas_name,
            native_atlas_resolution_um=float(specification["native_resolution_um"]),
            working_resolution_um=100,
            atlas_orientation="asr",
            atlas_modality=str(specification["modality"]),
        )
        case_id = f"{args.case_prefix}_{atlas_name}"
        try:
            result = engine.run(
                case_id=case_id,
                source_mri_path=args.mri,
                brain_mask_path=args.mask,
                plan=plan,
            )
            qc = assess(
                source_mri=Path(result.prepared_mri_path),
                brain_mask=Path(result.prepared_mask_path),
                registered_reference=Path(result.registered_reference_path),
                transformed_labels=Path(result.transformed_labels_path),
                output_directory=Path(result.output_directory) / "qc",
                atlas_name=atlas_name,
            )
            benchmark_results.append(
                {
                    "atlas_name": atlas_name,
                    "declared_regions": specification["declared_regions"],
                    "status": "completed",
                    "plan": plan.to_dict(),
                    "result": result.__dict__,
                    "qc": qc,
                }
            )
        except Exception as exc:
            benchmark_results.append(
                {
                    "atlas_name": atlas_name,
                    "declared_regions": specification["declared_regions"],
                    "status": "failed",
                    "plan": plan.to_dict(),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    successes = [item for item in benchmark_results if item["status"] == "completed"]
    ranking = sorted(
        successes,
        key=lambda item: float(item["qc"]["metrics"]["foreground_dice"]),  # type: ignore[index]
        reverse=True,
    )
    args.results_root.mkdir(parents=True, exist_ok=True)
    report_image = args.results_root / f"{args.case_prefix}_comparison.png"
    if successes:
        _plot_report(successes, report_image, case_label=args.mri.stem)
    report = {
        "scientific_status": "controlled_single_case_benchmark_not_production_validation",
        "subject": str(args.mri.resolve()),
        "ground_truth_mask": str(args.mask.resolve()),
        "working_resolution_um": 100,
        "comparison_policy": (
            "Identical subject preprocessing, BrainGlobe NiftyReg parameters, output grid, and QC. "
            "Atlas intensity volumes use anti-aliased downsampling and labels use nearest-neighbor "
            "sampling whenever the official atlas is finer than the subject-supported 100 um grid."
        ),
        "ranking_by_foreground_dice": [str(item["atlas_name"]) for item in ranking],
        "results": benchmark_results,
        "outputs": {"comparison_image": str(report_image) if successes else None},
    }
    report_path = args.results_root / f"{args.case_prefix}_comparison.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(report_path), **report}, indent=2))
    return 0 if len(successes) == len(specifications) else 1


if __name__ == "__main__":
    raise SystemExit(main())
