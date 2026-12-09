from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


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
DEFAULT_RESULTS_ROOT = BACKEND_ROOT / "storage" / "brainglobe_proof"
DEFAULT_BRAINREG = PROJECT_ROOT / ".venv-brainreg" / "Scripts" / "brainreg.exe"


def ccfv3_100um_metadata() -> NiftiMetadataResult:
    spacing = (0.1, 0.1, 0.1)
    return NiftiMetadataResult(
        file_path="brainglobe://allen_mouse_100um",
        file_name="allen_mouse_100um",
        file_size_bytes=0,
        metadata={"voxel_units": "mm", "source": "BrainGlobe CCFv3"},
        dimensions=(132, 80, 114),
        spacing=spacing,
        affine_matrix=[
            [0.1, 0.0, 0.0, 0.0],
            [0.0, 0.1, 0.0, 0.0],
            [0.0, 0.0, 0.1, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        orientation=("R", "A", "S"),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the isolated BrainGlobe CCFv3 proof route")
    parser.add_argument("--mri", type=Path, default=DEFAULT_MRI)
    parser.add_argument(
        "--mask",
        type=Path,
        default=DEFAULT_LABELS,
        help="A binary mask or nonzero manual label volume; nonzero values are treated as brain",
    )
    parser.add_argument("--case-id", default="ab1_ccfv3_100um_proof")
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--brainreg", type=Path, default=DEFAULT_BRAINREG)
    parser.add_argument("--runtime-root", type=Path, default=DEFAULT_RUNTIME_ROOT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    reader = NiftiReaderEngine()
    source_metadata = reader.read_metadata(args.mri)
    harmonization = AcquisitionHarmonizationEngine().profile(
        source_metadata=source_metadata,
        reference_metadata=ccfv3_100um_metadata(),
    )
    plan = BrainGlobeRoutePlanner().create_plan(
        source_metadata=source_metadata,
        harmonization=harmonization,
    )
    engine = BrainGlobeRegistrationEngine(
        results_root=args.results_root,
        brainreg_executable=args.brainreg,
        brainglobe_config_dir=args.runtime_root / "config",
    )
    result = engine.run(
        case_id=args.case_id,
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
    )
    print(json.dumps({"plan": plan.to_dict(), "result": result.__dict__, "qc": qc}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

