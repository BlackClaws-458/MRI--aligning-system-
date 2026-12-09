from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from app.engines.mri_mask_compatibility_engine import MriMaskCompatibilityEngine
from app.engines.nifti_reader_engine import NiftiReaderEngine


class OrientationConfirmationError(Exception):
    """Raised when an orientation proposal or preview cannot be created safely."""


@dataclass(frozen=True)
class OrientationProposal:
    signature: str
    detected_axis_codes: tuple[str, str, str]
    canonical_axis_codes: tuple[str, str, str]
    source_dimensions: tuple[int, int, int]
    canonical_dimensions: tuple[int, int, int]
    source_spacing_mm: tuple[float, float, float]
    canonical_spacing_mm: tuple[float, float, float]
    reorientation_required: bool
    orientation_transform: tuple[tuple[float, float], ...]
    preview_center_fraction: tuple[float, float, float]
    preview_display_labels: dict[str, dict[str, str]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "signature": self.signature,
            "detected_axis_codes": list(self.detected_axis_codes),
            "canonical_axis_codes": list(self.canonical_axis_codes),
            "source_dimensions": list(self.source_dimensions),
            "canonical_dimensions": list(self.canonical_dimensions),
            "source_spacing_mm": list(self.source_spacing_mm),
            "canonical_spacing_mm": list(self.canonical_spacing_mm),
            "reorientation_required": self.reorientation_required,
            "orientation_transform": [list(row) for row in self.orientation_transform],
            "preview_center_fraction": list(self.preview_center_fraction),
            "preview_display_labels": self.preview_display_labels,
        }


@dataclass(frozen=True)
class RenderedOrientationPreview:
    plane: str
    png_bytes: bytes


class OrientationConfirmationEngine:
    """Creates auditable three-plane previews for user orientation approval."""

    PLANES = ("axial", "coronal", "sagittal")
    DISPLAY_LABELS = {
        "axial": {"top": "A", "bottom": "P", "left": "L", "right": "R"},
        "coronal": {"top": "D", "bottom": "V", "left": "L", "right": "R"},
        "sagittal": {"top": "D", "bottom": "V", "left": "A", "right": "P"},
    }

    def __init__(self, *, maximum_preview_axis: int = 192) -> None:
        if maximum_preview_axis < 32:
            raise ValueError("maximum_preview_axis must be at least 32")
        self.maximum_preview_axis = maximum_preview_axis

    def create_proposal(
        self,
        *,
        mri_path: str | Path,
        mask_path: str | Path,
    ) -> OrientationProposal:
        compatibility = MriMaskCompatibilityEngine().validate(
            mri_path=mri_path,
            mask_path=mask_path,
        )
        if not compatibility.compatible:
            raise OrientationConfirmationError(
                "Orientation preview requires a compatible MRI/mask pair: "
                + "; ".join(compatibility.errors)
            )

        mri_metadata = NiftiReaderEngine().read_metadata(mri_path)
        source_codes = self._axis_codes(mri_metadata.orientation)
        source_dimensions = self._dimensions(mri_metadata.dimensions)
        source_spacing = self._spacing(mri_metadata.spacing)
        transform = nib.orientations.ornt_transform(
            nib.orientations.axcodes2ornt(source_codes),
            nib.orientations.axcodes2ornt(("R", "A", "S")),
        )
        canonical_axis_order = np.argsort(transform[:, 0])
        canonical_dimensions = tuple(
            source_dimensions[int(source_axis)] for source_axis in canonical_axis_order
        )
        canonical_spacing = tuple(
            source_spacing[int(source_axis)] for source_axis in canonical_axis_order
        )

        _, canonical_mask = self._canonical_preview_arrays(mri_path, mask_path)
        center_fraction = self._mask_center_fraction(canonical_mask)
        signature = self._proposal_signature(
            mri_path=Path(mri_path),
            mask_path=Path(mask_path),
            metadata=mri_metadata,
            transform=transform,
        )
        return OrientationProposal(
            signature=signature,
            detected_axis_codes=source_codes,
            canonical_axis_codes=("R", "A", "S"),
            source_dimensions=source_dimensions,
            canonical_dimensions=canonical_dimensions,
            source_spacing_mm=source_spacing,
            canonical_spacing_mm=canonical_spacing,
            reorientation_required=source_codes != ("R", "A", "S"),
            orientation_transform=tuple(
                (float(source_axis), float(direction))
                for source_axis, direction in transform
            ),
            preview_center_fraction=center_fraction,
            preview_display_labels={
                plane: dict(labels) for plane, labels in self.DISPLAY_LABELS.items()
            },
        )

    def render_preview(
        self,
        *,
        mri_path: str | Path,
        mask_path: str | Path,
        plane: str,
        expected_signature: str | None = None,
    ) -> RenderedOrientationPreview:
        clean_plane = str(plane).strip().lower()
        if clean_plane not in self.PLANES:
            raise OrientationConfirmationError(
                "Orientation preview plane must be axial, coronal, or sagittal"
            )
        proposal = self.create_proposal(mri_path=mri_path, mask_path=mask_path)
        if expected_signature is not None and proposal.signature != expected_signature:
            raise OrientationConfirmationError(
                "MRI or mask geometry changed after the orientation proposal was created"
            )

        mri, mask = self._canonical_preview_arrays(mri_path, mask_path)
        center = tuple(
            min(size - 1, max(0, int(round(fraction * (size - 1)))))
            for fraction, size in zip(proposal.preview_center_fraction, mri.shape)
        )
        anatomy_slice, mask_slice, spacing = self._display_slice(
            mri,
            mask,
            plane=clean_plane,
            center=center,
            spacing=proposal.canonical_spacing_mm,
        )
        png = self._render_png(
            anatomy_slice,
            mask_slice,
            spacing=spacing,
            labels=self.DISPLAY_LABELS[clean_plane],
        )
        return RenderedOrientationPreview(plane=clean_plane, png_bytes=png)

    def _canonical_preview_arrays(
        self,
        mri_path: str | Path,
        mask_path: str | Path,
    ) -> tuple[np.ndarray, np.ndarray]:
        try:
            mri_image = nib.load(str(mri_path), mmap=True)
            mask_image = nib.load(str(mask_path), mmap=True)
            steps = tuple(
                max(1, int(math.ceil(size / self.maximum_preview_axis)))
                for size in mri_image.shape[:3]
            )
            slices = tuple(slice(None, None, step) for step in steps)
            mri_thumbnail = mri_image.slicer[slices]
            mask_thumbnail = mask_image.slicer[slices]
            canonical_mri = nib.as_closest_canonical(mri_thumbnail)
            canonical_mask = nib.as_closest_canonical(mask_thumbnail)
            mri = np.asarray(canonical_mri.dataobj, dtype=np.float32)
            mask = np.asarray(canonical_mask.dataobj)
        except Exception as exc:
            raise OrientationConfirmationError(
                "Could not prepare canonical MRI/mask orientation previews"
            ) from exc
        if mri.ndim != 3 or mask.ndim != 3 or mri.shape != mask.shape:
            raise OrientationConfirmationError(
                "Canonical MRI and mask previews do not share one three-dimensional grid"
            )
        return mri, np.isfinite(mask) & (mask != 0)

    def _mask_center_fraction(self, mask: np.ndarray) -> tuple[float, float, float]:
        coordinates = np.argwhere(mask)
        if coordinates.size == 0:
            raise OrientationConfirmationError("Brain mask is empty in canonical preview space")
        center = (coordinates.min(axis=0) + coordinates.max(axis=0)) / 2.0
        return tuple(
            float(value / max(1, size - 1)) for value, size in zip(center, mask.shape)
        )  # type: ignore[return-value]

    def _display_slice(
        self,
        mri: np.ndarray,
        mask: np.ndarray,
        *,
        plane: str,
        center: tuple[int, int, int],
        spacing: tuple[float, float, float],
    ) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
        if plane == "axial":
            anatomy = mri[:, ::-1, center[2]].T
            overlay = mask[:, ::-1, center[2]].T
            display_spacing = (spacing[0], spacing[1])
        elif plane == "coronal":
            anatomy = mri[:, center[1], ::-1].T
            overlay = mask[:, center[1], ::-1].T
            display_spacing = (spacing[0], spacing[2])
        else:
            anatomy = mri[center[0], ::-1, ::-1].T
            overlay = mask[center[0], ::-1, ::-1].T
            display_spacing = (spacing[1], spacing[2])
        return self._normalize(anatomy, overlay), overlay, display_spacing

    def _normalize(self, anatomy: np.ndarray, mask: np.ndarray) -> np.ndarray:
        values = anatomy[np.isfinite(anatomy) & mask]
        if values.size < 2:
            values = anatomy[np.isfinite(anatomy) & (anatomy != 0)]
        if values.size < 2:
            return np.zeros(anatomy.shape, dtype=np.float32)
        low, high = np.percentile(values, (1.0, 99.0))
        if not np.isfinite(low) or not np.isfinite(high) or high <= low:
            high = low + 1.0
        normalized = np.nan_to_num(
            (anatomy.astype(np.float32) - float(low)) / float(high - low),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        )
        return np.clip(normalized, 0.0, 1.0)

    def _render_png(
        self,
        anatomy: np.ndarray,
        mask: np.ndarray,
        *,
        spacing: tuple[float, float],
        labels: dict[str, str],
    ) -> bytes:
        try:
            import matplotlib

            matplotlib.use("Agg", force=True)
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.figure import Figure
        except ModuleNotFoundError as exc:
            raise OrientationConfirmationError(
                "Matplotlib is required for orientation previews"
            ) from exc

        anatomy, mask = self._crop_pair(anatomy, mask)
        height, width = anatomy.shape
        physical_width = max(width * spacing[0], 1.0e-6)
        physical_height = max(height * spacing[1], 1.0e-6)
        ratio = physical_width / physical_height
        figure_size = (6.4, 6.4 / ratio) if ratio >= 1 else (6.4 * ratio, 6.4)
        figure = Figure(figsize=figure_size, dpi=180, facecolor="black")
        FigureCanvasAgg(figure)
        axis = figure.add_axes([0.0, 0.0, 1.0, 1.0])
        axis.imshow(anatomy, cmap="gray", origin="upper", interpolation="bicubic")
        overlay = np.zeros((*mask.shape, 4), dtype=np.float32)
        overlay[mask, :3] = (0.15, 0.82, 1.0)
        overlay[mask, 3] = 0.16
        boundary = self._boundary(mask)
        overlay[boundary, :3] = (0.25, 0.9, 1.0)
        overlay[boundary, 3] = 0.95
        axis.imshow(overlay, origin="upper", interpolation="nearest")
        text_style = {
            "color": "#8ee7ff",
            "fontsize": 13,
            "fontweight": "bold",
            "ha": "center",
            "va": "center",
            "bbox": {"facecolor": "black", "edgecolor": "none", "alpha": 0.65, "pad": 2},
        }
        axis.text(0.5, 0.975, labels["top"], transform=axis.transAxes, **text_style)
        axis.text(0.5, 0.025, labels["bottom"], transform=axis.transAxes, **text_style)
        axis.text(0.025, 0.5, labels["left"], transform=axis.transAxes, **text_style)
        axis.text(0.975, 0.5, labels["right"], transform=axis.transAxes, **text_style)
        axis.set_axis_off()
        buffer = BytesIO()
        figure.savefig(buffer, format="png", dpi=180, facecolor="black", pad_inches=0)
        return buffer.getvalue()

    def _crop_pair(
        self,
        anatomy: np.ndarray,
        mask: np.ndarray,
        *,
        padding: int = 8,
    ) -> tuple[np.ndarray, np.ndarray]:
        coordinates = np.argwhere(mask)
        if coordinates.size == 0:
            return anatomy, mask
        lower = np.maximum(coordinates.min(axis=0) - padding, 0)
        upper = np.minimum(coordinates.max(axis=0) + padding, np.asarray(mask.shape) - 1)
        rows = slice(int(lower[0]), int(upper[0]) + 1)
        columns = slice(int(lower[1]), int(upper[1]) + 1)
        return anatomy[rows, columns], mask[rows, columns]

    def _boundary(self, mask: np.ndarray) -> np.ndarray:
        boundary = np.zeros(mask.shape, dtype=bool)
        for axis in (0, 1):
            first = [slice(None), slice(None)]
            second = [slice(None), slice(None)]
            first[axis] = slice(0, -1)
            second[axis] = slice(1, None)
            changed = mask[tuple(first)] != mask[tuple(second)]
            boundary[tuple(first)] |= changed
            boundary[tuple(second)] |= changed
        return boundary & mask

    def _proposal_signature(
        self,
        *,
        mri_path: Path,
        mask_path: Path,
        metadata: Any,
        transform: np.ndarray,
    ) -> str:
        payload = {
            "mri": self._file_identity(mri_path),
            "mask": self._file_identity(mask_path),
            "dimensions": list(metadata.dimensions),
            "spacing": list(metadata.spacing),
            "affine": metadata.affine_matrix,
            "orientation": list(metadata.orientation),
            "transform": transform.tolist(),
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def _file_identity(self, path: Path) -> dict[str, int]:
        try:
            stat = path.stat()
        except OSError as exc:
            raise OrientationConfirmationError(f"Orientation input does not exist: {path}") from exc
        return {"bytes": int(stat.st_size), "modified_ns": int(stat.st_mtime_ns)}

    def _axis_codes(self, values: tuple[str, ...]) -> tuple[str, str, str]:
        if len(values) != 3 or any(value not in "LRPAIS" for value in values):
            raise OrientationConfirmationError("NIfTI affine does not define a valid orientation")
        return values  # type: ignore[return-value]

    def _dimensions(self, values: tuple[int, ...]) -> tuple[int, int, int]:
        if len(values) != 3 or any(int(value) <= 0 for value in values):
            raise OrientationConfirmationError("MRI dimensions are invalid for orientation review")
        return tuple(int(value) for value in values)  # type: ignore[return-value]

    def _spacing(self, values: tuple[float, ...]) -> tuple[float, float, float]:
        if len(values) < 3 or any(
            not math.isfinite(float(value)) or float(value) <= 0 for value in values[:3]
        ):
            raise OrientationConfirmationError("MRI spacing is invalid for orientation review")
        return tuple(float(value) for value in values[:3])  # type: ignore[return-value]
