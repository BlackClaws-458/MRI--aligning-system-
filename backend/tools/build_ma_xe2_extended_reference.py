from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.engines.extended_reference_engine import (  # noqa: E402
    ExtendedReferenceBuildOptions,
    MaAnchoredExtendedReferenceBuilder,
)


def _parse_args() -> argparse.Namespace:
    project_root = BACKEND_ROOT.parent
    ma_root = project_root / "references" / "ma-in-vivo" / "package" / "BNL_NHMFL_In-vivo"
    mousex_root = project_root / "references" / "mousex-allen-atlas" / "MouseX"
    parser = argparse.ArgumentParser(
        description="Build a Ma/NITRC Xe2 anchored extended reference from MouseX/Allen labels."
    )
    parser.add_argument("--ma-reference", type=Path, default=ma_root / "C57_Xe2_invivo.nii")
    parser.add_argument("--ma-labels", type=Path, default=ma_root / "Atlas_Xe2_invivo.nii")
    parser.add_argument(
        "--detailed-reference",
        type=Path,
        default=mousex_root / "MouseX-DW-ALLEN_Template_T2W.nii",
    )
    parser.add_argument(
        "--detailed-labels",
        type=Path,
        default=mousex_root / "MouseX-DW-ALLEN_Annotation.nii",
    )
    parser.add_argument(
        "--ma-regions",
        type=Path,
        default=BACKEND_ROOT / "data" / "atlas" / "ma_nitrc_regions.csv",
    )
    parser.add_argument(
        "--parent-mapping",
        type=Path,
        default=BACKEND_ROOT / "data" / "atlas" / "mousex_to_ma_parent_mapping.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BACKEND_ROOT / "data" / "atlas" / "ma_xe2_extended_mousex",
    )
    parser.add_argument("--source-affine-scale", type=float, default=0.1)
    parser.add_argument("--registration-transform", default="SyNRA")
    parser.add_argument("--label-interpolator", default="genericLabel")
    parser.add_argument("--mask-all-stages", action="store_true")
    parser.add_argument("--minimum-kept-fraction", type=float, default=0.25)
    parser.add_argument("--minimum-kept-voxels", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = MaAnchoredExtendedReferenceBuilder().build(
        ma_reference_mri_path=args.ma_reference.resolve(),
        ma_labels_path=args.ma_labels.resolve(),
        detailed_reference_mri_path=args.detailed_reference.resolve(),
        detailed_labels_path=args.detailed_labels.resolve(),
        ma_regions_csv_path=args.ma_regions.resolve(),
        parent_mapping_csv_path=args.parent_mapping.resolve(),
        output_dir=args.output_dir.resolve(),
        options=ExtendedReferenceBuildOptions(
            source_affine_scale=args.source_affine_scale,
            registration_transform=args.registration_transform,
            label_interpolator=args.label_interpolator,
            mask_all_stages=args.mask_all_stages,
            minimum_kept_fraction=args.minimum_kept_fraction,
            minimum_kept_voxels=args.minimum_kept_voxels,
        ),
    )
    print(json.dumps(result.summary, indent=2))


if __name__ == "__main__":
    main()
