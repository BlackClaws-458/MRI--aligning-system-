from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


BACKEND_ROOT = Path(__file__).resolve().parents[1]


def _environment_path(name: str, default: Path) -> Path:
    value = os.getenv(name)
    if not value:
        return default

    path = Path(value).expanduser()
    return path if path.is_absolute() else BACKEND_ROOT / path


def _environment_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return parsed


@dataclass(frozen=True)
class Settings:
    """Filesystem and API settings, configurable through environment variables."""

    database_path: Path
    uploads_root: Path
    results_root: Path
    max_upload_bytes: int
    cors_origins: tuple[str, ...]
    multi_atlas_root: Path
    multi_atlas_expected_count: int = 11
    multi_atlas_primary_id: str = "Xe2"
    ma_nitrc_regions_csv_path: Path = BACKEND_ROOT / "data" / "atlas" / "ma_nitrc_regions.csv"
    single_atlas_reference_path: Path = (
        BACKEND_ROOT / "data" / "atlas" / "ma_xe2_extended_mousex" / "reference_mri.nii.gz"
    )
    single_atlas_labels_path: Path = (
        BACKEND_ROOT / "data" / "atlas" / "ma_xe2_extended_mousex" / "extended_labels.nii.gz"
    )
    single_atlas_regions_csv_path: Path = (
        BACKEND_ROOT / "data" / "atlas" / "ma_xe2_extended_mousex" / "regions.csv"
    )
    locked_reference_runtime_root: Path = BACKEND_ROOT / "storage" / "brainglobe_runtime"
    locked_reference_manifest_path: Path = (
        BACKEND_ROOT / "data" / "atlas" / "gubra_reference_lock.json"
    )
    brainglobe_python_executable: Path = (
        BACKEND_ROOT.parent / ".venv-brainreg" / "Scripts" / "python.exe"
    )
    brainglobe_config_dir: Path = BACKEND_ROOT / "storage" / "brainglobe_runtime" / "config"

    @classmethod
    def from_environment(cls) -> "Settings":
        storage_root = _environment_path("BRAIN_ATLAS_STORAGE_ROOT", BACKEND_ROOT / "storage")
        atlas_root = _environment_path("BRAIN_ATLAS_DATA_ROOT", BACKEND_ROOT / "data" / "atlas")
        default_multi_atlas_root = (
            BACKEND_ROOT.parent / "references" / "ma-in-vivo" / "package" / "BNL_NHMFL_In-vivo"
        )
        default_single_atlas_root = atlas_root / "ma_xe2_extended_mousex"
        origins = tuple(
            origin.strip()
            for origin in os.getenv(
                "BRAIN_ATLAS_CORS_ORIGINS",
                "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173",
            ).split(",")
            if origin.strip()
        )

        return cls(
            database_path=_environment_path(
                "BRAIN_ATLAS_DATABASE_PATH",
                storage_root / "brain_atlas.sqlite3",
            ),
            uploads_root=_environment_path(
                "BRAIN_ATLAS_UPLOADS_ROOT",
                storage_root / "uploads",
            ),
            results_root=_environment_path(
                "BRAIN_ATLAS_RESULTS_ROOT",
                storage_root / "results",
            ),
            max_upload_bytes=_environment_int(
                "BRAIN_ATLAS_MAX_UPLOAD_BYTES",
                2 * 1024 * 1024 * 1024,
            ),
            cors_origins=origins,
            multi_atlas_root=_environment_path(
                "BRAIN_ATLAS_MULTI_ATLAS_ROOT",
                default_multi_atlas_root,
            ),
            multi_atlas_expected_count=_environment_int("BRAIN_ATLAS_MULTI_ATLAS_EXPECTED_COUNT", 11),
            multi_atlas_primary_id=os.getenv("BRAIN_ATLAS_MULTI_ATLAS_PRIMARY_ID", "Xe2").strip() or "Xe2",
            ma_nitrc_regions_csv_path=_environment_path(
                "BRAIN_ATLAS_MA_NITRC_REGIONS_CSV_PATH",
                atlas_root / "ma_nitrc_regions.csv",
            ),
            single_atlas_reference_path=_environment_path(
                "BRAIN_ATLAS_SINGLE_ATLAS_REFERENCE_PATH",
                default_single_atlas_root / "reference_mri.nii.gz",
            ),
            single_atlas_labels_path=_environment_path(
                "BRAIN_ATLAS_SINGLE_ATLAS_LABELS_PATH",
                default_single_atlas_root / "extended_labels.nii.gz",
            ),
            single_atlas_regions_csv_path=_environment_path(
                "BRAIN_ATLAS_SINGLE_ATLAS_REGIONS_CSV_PATH",
                default_single_atlas_root / "regions.csv",
            ),
            locked_reference_runtime_root=_environment_path(
                "BRAIN_ATLAS_LOCKED_REFERENCE_RUNTIME_ROOT",
                storage_root / "brainglobe_runtime",
            ),
            locked_reference_manifest_path=_environment_path(
                "BRAIN_ATLAS_LOCKED_REFERENCE_MANIFEST_PATH",
                atlas_root / "gubra_reference_lock.json",
            ),
            brainglobe_python_executable=_environment_path(
                "BRAIN_ATLAS_BRAINGLOBE_PYTHON_EXECUTABLE",
                BACKEND_ROOT.parent / ".venv-brainreg" / "Scripts" / "python.exe",
            ),
            brainglobe_config_dir=_environment_path(
                "BRAIN_ATLAS_BRAINGLOBE_CONFIG_DIR",
                storage_root / "brainglobe_runtime" / "config",
            ),
        )
