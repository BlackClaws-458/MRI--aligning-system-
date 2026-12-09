from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Mapping

import nibabel as nib
import numpy as np

from app.engines.acquisition_harmonization_engine import (
    AcquisitionHarmonizationEngine,
    AcquisitionHarmonizationResult,
)
from app.engines.brainglobe_registration_engine import (
    BrainGlobeRegistrationEngine,
    BrainGlobeRoutePlan,
    BrainGlobeRoutePlanner,
)
from app.engines.locked_reference_engine import LockedReferenceResult
from app.engines.nifti_reader_engine import NiftiMetadataResult, NiftiReaderEngine
from app.engines.registration_harmonization_engine import RegistrationHarmonizationEngine


class InitialAlignmentReviewError(Exception):
    """Raised when affine-review candidates cannot be prepared or rendered safely."""


@dataclass(frozen=True)
class InitialAlignmentPreparationResult:
    run_signature: str
    status: str
    output_directory: str
    report_path: str
    candidates: tuple[dict[str, Any], ...]
    harmonization: dict[str, Any]
    plan: dict[str, Any]
    failure_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_signature": self.run_signature,
            "status": self.status,
            "output_directory": self.output_directory,
            "report_path": self.report_path,
            "candidates": [dict(candidate) for candidate in self.candidates],
            "harmonization": self.harmonization,
            "plan": self.plan,
            "failure_reason": self.failure_reason,
        }


class InitialAlignmentReviewEngine:
    """Runs only BrainGlobe's masked rigid/affine initialization for user review."""

    PIPELINE_VERSION = "gubra-affine-review-v2-signed-artifacts"
    PLANES = ("axial", "coronal", "sagittal")
    DISPLAY_LABELS = {
        "axial": {"top": "A", "bottom": "P", "left": "L", "right": "R"},
        "coronal": {"top": "D", "bottom": "V", "left": "L", "right": "R"},
        "sagittal": {"top": "D", "bottom": "V", "left": "A", "right": "P"},
    }

    def __init__(
        self,
        *,
        results_root: str | Path,
        brainreg_python_executable: str | Path,
        brainglobe_config_dir: str | Path,
        atlas_cache_root: str | Path,
        locked_reference: LockedReferenceResult,
        runner_script: str | Path | None = None,
        process_runner: Callable[..., Any] | None = None,
        timeout_seconds: int = 1800,
    ) -> None:
        self.results_root = Path(results_root)
        self.brainreg_python_executable = Path(brainreg_python_executable)
        self.brainglobe_config_dir = Path(brainglobe_config_dir)
        self.atlas_cache_root = Path(atlas_cache_root)
        self.locked_reference = locked_reference
        self.runner_script = (
            Path(runner_script)
            if runner_script is not None
            else Path(__file__).resolve().parents[2]
            / "tools"
            / "run_harmonized_brainglobe_core.py"
        )
        self.process_runner = process_runner or subprocess.run
        self.timeout_seconds = int(timeout_seconds)
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")

    def create_run_signature(
        self,
        *,
        mri_path: str | Path,
        mask_path: str | Path,
        orientation_signature: str,
    ) -> str:
        payload = {
            "pipeline_version": self.PIPELINE_VERSION,
            "orientation_signature": str(orientation_signature),
            "reference_fingerprint": self.locked_reference.fingerprint_sha256,
            "mri": self._file_identity(Path(mri_path)),
            "mask": self._file_identity(Path(mask_path)),
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def prepare(
        self,
        *,
        case_id: str,
        mri_path: str | Path,
        mask_path: str | Path,
        orientation_signature: str,
        acquisition_metadata: Mapping[str, Any] | list[Any] | None = None,
    ) -> InitialAlignmentPreparationResult:
        self._validate_runtime()
        clean_case_id = self._case_id(case_id)
        run_signature = self.create_run_signature(
            mri_path=mri_path,
            mask_path=mask_path,
            orientation_signature=orientation_signature,
        )
        alignment_root = (
            self.results_root / f"case_{clean_case_id}" / "initial_alignment"
        )
        output_directory, cached_result = self._select_attempt_directory(
            alignment_root=alignment_root,
            run_signature=run_signature,
        )
        if cached_result is not None:
            return cached_result
        report_path = output_directory / "brainreg" / "registration_harmonization.json"
        evidence_path = output_directory / "initial_alignment_plan.json"
        output_directory.mkdir(parents=True, exist_ok=True)

        harmonization, plan = self.build_plan(
            mri_path=mri_path,
            acquisition_metadata=acquisition_metadata,
        )
        evidence_path.write_text(
            json.dumps(
                {
                    "run_signature": run_signature,
                    "reference_fingerprint": self.locked_reference.fingerprint_sha256,
                    "harmonization": harmonization.to_dict(),
                    "plan": plan.to_dict(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        prepared_mri = output_directory / "prepared_mri.nii.gz"
        prepared_mask = output_directory / "prepared_mask.nii.gz"
        registration_engine = BrainGlobeRegistrationEngine(
            results_root=output_directory,
            brainreg_executable=self.brainreg_python_executable.parent / "brainreg.exe",
            brainglobe_config_dir=self.brainglobe_config_dir,
            python_executable=self.brainreg_python_executable,
            harmonized_runner_script=self.runner_script,
            atlas_cache_root=self.atlas_cache_root,
        )
        prepared_orientation = registration_engine.prepare_working_volume(
            source_path=mri_path,
            mask_path=mask_path,
            output_mri_path=prepared_mri,
            output_mask_path=prepared_mask,
            spacing_mm=plan.working_spacing_mm,
        )
        if prepared_orientation != plan.working_orientation:
            raise InitialAlignmentReviewError(
                f"Prepared orientation is {prepared_orientation}; expected {plan.working_orientation}"
            )

        brainreg_output = output_directory / "brainreg"
        command = registration_engine.build_command(
            prepared_mri_path=prepared_mri,
            prepared_mask_path=prepared_mask,
            output_directory=brainreg_output,
            plan=plan,
        )
        command.extend(("--stop-after-affine", "--locked-cache-only"))
        environment = os.environ.copy()
        environment["BRAINGLOBE_CONFIG_DIR"] = str(self.brainglobe_config_dir.resolve())
        completed = self.process_runner(
            command,
            check=False,
            capture_output=True,
            text=True,
            env=environment,
            timeout=self.timeout_seconds,
        )
        (output_directory / "initial_alignment.stdout.log").write_text(
            str(getattr(completed, "stdout", "") or ""), encoding="utf-8"
        )
        (output_directory / "initial_alignment.stderr.log").write_text(
            str(getattr(completed, "stderr", "") or ""), encoding="utf-8"
        )
        if int(getattr(completed, "returncode", 1)) != 0:
            raise InitialAlignmentReviewError(
                "BrainGlobe initial alignment failed; diagnostic logs were preserved"
            )
        return self._result_from_report(
            run_signature=run_signature,
            output_directory=output_directory,
            report_path=report_path,
            harmonization=harmonization.to_dict(),
            plan=plan.to_dict(),
        )

    def build_plan(
        self,
        *,
        mri_path: str | Path,
        acquisition_metadata: Mapping[str, Any] | list[Any] | None = None,
    ) -> tuple[AcquisitionHarmonizationResult, BrainGlobeRoutePlan]:
        source_metadata = NiftiReaderEngine().read_metadata(mri_path)
        harmonization = AcquisitionHarmonizationEngine().profile(
            source_metadata=source_metadata,
            reference_metadata=self._reference_metadata(),
            acquisition_metadata=acquisition_metadata,
        )
        if not harmonization.registration_allowed:
            raise InitialAlignmentReviewError(
                "Acquisition harmonization blocked registration: "
                + "; ".join(harmonization.warnings or harmonization.reasons)
            )
        plan = BrainGlobeRoutePlanner().create_atlas_plan(
            source_metadata=source_metadata,
            harmonization=harmonization,
            atlas_name=self.locked_reference.atlas_name,
            native_atlas_resolution_um=self.locked_reference.source_resolution_um[0],
            working_resolution_um=int(self.locked_reference.working_resolution_um[0]),
            atlas_orientation=self.locked_reference.atlas_orientation,
            atlas_modality="mri",
        )
        return harmonization, plan

    def render_preview(
        self,
        *,
        alignment_record: Mapping[str, Any],
        candidate_name: str,
        plane: str,
        expected_signature: str,
    ) -> bytes:
        clean_plane = str(plane).strip().casefold()
        if clean_plane not in self.PLANES:
            raise InitialAlignmentReviewError("Preview plane must be axial, coronal, or sagittal")
        if alignment_record.get("run_signature") != expected_signature:
            raise InitialAlignmentReviewError("Initial-alignment review signature is stale")
        candidates = alignment_record.get("candidates")
        if not isinstance(candidates, list):
            raise InitialAlignmentReviewError("Initial-alignment candidates are unavailable")
        candidate = next(
            (
                item
                for item in candidates
                if isinstance(item, dict) and item.get("name") == candidate_name
            ),
            None,
        )
        if candidate is None:
            raise InitialAlignmentReviewError("Initial-alignment candidate does not exist")
        output_directory = Path(str(alignment_record.get("output_directory") or "")).resolve()
        subject = self._load_artifact(candidate, "subject_mri_path", output_directory)
        subject_mask = self._load_artifact(candidate, "subject_mask_path", output_directory) != 0
        atlas = self._load_artifact(candidate, "registered_atlas_path", output_directory)
        atlas_mask = (
            self._load_artifact(candidate, "transformed_atlas_mask_path", output_directory) != 0
        )
        harmonizer = RegistrationHarmonizationEngine()
        arrays = [
            harmonizer.map_orientation(
                values,
                source_orientation=self.locked_reference.atlas_orientation,
                target_orientation="lpi",
            )
            for values in (subject, subject_mask, atlas, atlas_mask)
        ]
        subject_ras, subject_mask_ras, atlas_ras, atlas_mask_ras = arrays
        center = self._mask_center(subject_mask_ras)
        anatomy, overlay, subject_outline, atlas_outline = self._display_slice(
            subject_ras,
            atlas_ras,
            subject_mask_ras,
            atlas_mask_ras,
            plane=clean_plane,
            center=center,
        )
        return self._render_png(
            anatomy,
            overlay,
            subject_outline,
            atlas_outline,
            labels=self.DISPLAY_LABELS[clean_plane],
        )

    def _result_from_report(
        self,
        *,
        run_signature: str,
        output_directory: Path,
        report_path: Path,
        harmonization: dict[str, Any],
        plan: dict[str, Any],
    ) -> InitialAlignmentPreparationResult:
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise InitialAlignmentReviewError("Initial-alignment report is missing or invalid") from exc
        raw_candidates = report.get("review_candidates")
        candidates = tuple(
            {**candidate, "rank": index + 1}
            for index, candidate in enumerate(raw_candidates or [])
            if isinstance(candidate, dict)
        )
        ready = report.get("status") == "awaiting_user_initial_alignment_review" and bool(
            candidates
        )
        failure_reason = None if ready else "No rigid/affine candidate passed scientific QC"
        return InitialAlignmentPreparationResult(
            run_signature=run_signature,
            status="ready" if ready else "failed",
            output_directory=str(output_directory.resolve()),
            report_path=str(report_path.resolve()),
            candidates=candidates,
            harmonization=harmonization,
            plan=plan,
            failure_reason=failure_reason,
        )

    def _load_evidence(self, evidence_path: Path) -> dict[str, dict[str, Any]]:
        try:
            evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise InitialAlignmentReviewError(
                "Cached initial-alignment evidence is missing or invalid"
            ) from exc
        harmonization = evidence.get("harmonization")
        plan = evidence.get("plan")
        if not isinstance(harmonization, dict) or not isinstance(plan, dict):
            raise InitialAlignmentReviewError(
                "Cached initial-alignment evidence is incomplete"
            )
        return {"harmonization": harmonization, "plan": plan}

    def _select_attempt_directory(
        self,
        *,
        alignment_root: Path,
        run_signature: str,
    ) -> tuple[Path, InitialAlignmentPreparationResult | None]:
        prefix = run_signature[:16]
        attempts: list[tuple[int, Path]] = []
        base_directory = alignment_root / prefix
        if base_directory.exists():
            attempts.append((0, base_directory))
        for candidate in alignment_root.glob(f"{prefix}-retry*"):
            if not candidate.is_dir():
                continue
            suffix = candidate.name.removeprefix(f"{prefix}-retry")
            if suffix.isdigit():
                attempts.append((int(suffix), candidate))
        for _, attempt_directory in sorted(attempts, reverse=True):
            report_path = (
                attempt_directory / "brainreg" / "registration_harmonization.json"
            )
            if not report_path.is_file():
                continue
            evidence = self._load_evidence(
                attempt_directory / "initial_alignment_plan.json"
            )
            return attempt_directory, self._result_from_report(
                run_signature=run_signature,
                output_directory=attempt_directory,
                report_path=report_path,
                harmonization=evidence["harmonization"],
                plan=evidence["plan"],
            )
        if not attempts:
            return base_directory, None
        next_attempt = max(index for index, _ in attempts) + 1
        return alignment_root / f"{prefix}-retry{next_attempt}", None

    def _reference_metadata(self) -> NiftiMetadataResult:
        spacing = tuple(value / 1000.0 for value in self.locked_reference.working_resolution_um)
        return NiftiMetadataResult(
            file_path=self.locked_reference.reference_path,
            file_name=Path(self.locked_reference.reference_path).name,
            file_size_bytes=Path(self.locked_reference.reference_path).stat().st_size,
            metadata={"voxel_units": "mm"},
            dimensions=self.locked_reference.shape,
            spacing=spacing,
            affine_matrix=np.diag([*spacing, 1.0]).tolist(),
            orientation=("P", "I", "L"),
        )

    def _validate_runtime(self) -> None:
        for path, label in (
            (self.brainreg_python_executable, "BrainGlobe Python runtime"),
            (self.runner_script, "initial-alignment runner"),
            (self.brainglobe_config_dir / "bg_config.conf", "BrainGlobe configuration"),
        ):
            if not path.exists() or not path.is_file():
                raise InitialAlignmentReviewError(f"{label} is unavailable: {path}")

    def _load_artifact(
        self,
        candidate: Mapping[str, Any],
        key: str,
        output_directory: Path,
    ) -> np.ndarray:
        path = Path(str(candidate.get(key) or "")).resolve()
        try:
            path.relative_to(output_directory)
        except ValueError as exc:
            raise InitialAlignmentReviewError("Candidate artifact escapes its review folder") from exc
        if not path.exists() or not path.is_file():
            raise InitialAlignmentReviewError(f"Candidate artifact is missing: {key}")
        values = np.asarray(nib.load(str(path), mmap=True).dataobj, dtype=np.float32)
        while values.ndim > 3:
            values = values[..., 0]
        if values.ndim != 3 or not np.isfinite(values).all():
            raise InitialAlignmentReviewError(f"Candidate artifact is invalid: {key}")
        return values

    def _mask_center(self, mask: np.ndarray) -> tuple[int, int, int]:
        coordinates = np.argwhere(mask)
        if coordinates.size == 0:
            raise InitialAlignmentReviewError("Prepared subject mask is empty")
        center = np.rint((coordinates.min(axis=0) + coordinates.max(axis=0)) / 2.0)
        return tuple(int(value) for value in center)  # type: ignore[return-value]

    def _display_slice(
        self,
        subject: np.ndarray,
        atlas: np.ndarray,
        subject_mask: np.ndarray,
        atlas_mask: np.ndarray,
        *,
        plane: str,
        center: tuple[int, int, int],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if plane == "axial":
            slices = tuple(values[:, ::-1, center[2]].T for values in (subject, atlas, subject_mask, atlas_mask))
        elif plane == "coronal":
            slices = tuple(values[:, center[1], ::-1].T for values in (subject, atlas, subject_mask, atlas_mask))
        else:
            slices = tuple(values[center[0], ::-1, ::-1].T for values in (subject, atlas, subject_mask, atlas_mask))
        anatomy = self._normalize(slices[0], slices[2].astype(bool))
        overlay = self._normalize(slices[1], slices[3].astype(bool))
        return anatomy, overlay, self._boundary(slices[2].astype(bool)), self._boundary(slices[3].astype(bool))

    def _normalize(self, values: np.ndarray, mask: np.ndarray) -> np.ndarray:
        selected = values[np.isfinite(values) & mask]
        if selected.size < 2:
            return np.zeros(values.shape, dtype=np.float32)
        low, high = np.percentile(selected, (1.0, 99.0))
        if high <= low:
            high = low + 1.0
        return np.clip((values.astype(np.float32) - low) / (high - low), 0.0, 1.0)

    def _boundary(self, mask: np.ndarray) -> np.ndarray:
        eroded = mask.copy()
        eroded[1:-1, 1:-1] &= (
            mask[:-2, 1:-1]
            & mask[2:, 1:-1]
            & mask[1:-1, :-2]
            & mask[1:-1, 2:]
        )
        return mask & ~eroded

    def _render_png(
        self,
        anatomy: np.ndarray,
        atlas: np.ndarray,
        subject_outline: np.ndarray,
        atlas_outline: np.ndarray,
        *,
        labels: Mapping[str, str],
    ) -> bytes:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        figure = Figure(figsize=(5.6, 5.6), dpi=170, facecolor="black")
        FigureCanvasAgg(figure)
        axis = figure.add_axes([0.0, 0.0, 1.0, 1.0])
        axis.imshow(anatomy, cmap="gray", origin="upper", interpolation="bicubic")
        atlas_rgba = np.zeros((*atlas.shape, 4), dtype=np.float32)
        atlas_rgba[..., 0] = atlas
        atlas_rgba[..., 1] = atlas * 0.48
        atlas_rgba[..., 3] = np.where(atlas > 0.02, 0.34, 0.0)
        axis.imshow(atlas_rgba, origin="upper", interpolation="bicubic")
        subject_rgba = np.zeros((*subject_outline.shape, 4), dtype=np.float32)
        subject_rgba[subject_outline] = (0.2, 0.88, 1.0, 1.0)
        atlas_boundary_rgba = np.zeros((*atlas_outline.shape, 4), dtype=np.float32)
        atlas_boundary_rgba[atlas_outline] = (1.0, 0.82, 0.16, 1.0)
        axis.imshow(subject_rgba, origin="upper", interpolation="nearest")
        axis.imshow(atlas_boundary_rgba, origin="upper", interpolation="nearest")
        style = {
            "color": "#e9f9ff",
            "fontsize": 12,
            "fontweight": "bold",
            "ha": "center",
            "va": "center",
            "bbox": {"facecolor": "black", "edgecolor": "none", "alpha": 0.68, "pad": 2},
        }
        axis.text(0.5, 0.975, labels["top"], transform=axis.transAxes, **style)
        axis.text(0.5, 0.025, labels["bottom"], transform=axis.transAxes, **style)
        axis.text(0.025, 0.5, labels["left"], transform=axis.transAxes, **style)
        axis.text(0.975, 0.5, labels["right"], transform=axis.transAxes, **style)
        axis.set_axis_off()
        buffer = BytesIO()
        figure.savefig(buffer, format="png", facecolor="black", pad_inches=0)
        return buffer.getvalue()

    def _file_identity(self, path: Path) -> dict[str, int]:
        if not path.exists() or not path.is_file():
            raise InitialAlignmentReviewError(f"Initial-alignment input is missing: {path}")
        stat = path.stat()
        return {"bytes": int(stat.st_size), "modified_ns": int(stat.st_mtime_ns)}

    def _case_id(self, case_id: str) -> str:
        clean = str(case_id).strip()
        if not clean or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for character in clean):
            raise InitialAlignmentReviewError("case_id contains unsafe characters")
        return clean
