from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.engines.preprocessing_engine import (
    InvalidPreprocessingInputError,
    PREPROCESSED_STATUS,
    PreprocessingDependencyError,
    PreprocessingEngine,
    PreprocessingOptions,
)


class FakeImage:
    def __init__(
        self,
        *,
        name: str = "image",
        size: tuple[int, int, int] = (100, 120, 80),
        spacing: tuple[float, float, float] = (0.05, 0.05, 0.05),
        origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
        direction: tuple[float, ...] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        pixel_id: int = 1,
        array: np.ndarray | None = None,
    ) -> None:
        self.name = name
        self.size = size
        self.spacing = spacing
        self.origin = origin
        self.direction = direction
        self.pixel_id = pixel_id
        self.array = array

    def GetSize(self) -> tuple[int, int, int]:
        return self.size

    def GetSpacing(self) -> tuple[float, float, float]:
        return self.spacing

    def GetOrigin(self) -> tuple[float, float, float]:
        return self.origin

    def GetDirection(self) -> tuple[float, ...]:
        return self.direction

    def GetPixelID(self) -> int:
        return self.pixel_id

    def GetPixelIDTypeAsString(self) -> str:
        return f"pixel_{self.pixel_id}"


class FakeShapeFilter:
    def __init__(self, has_label: bool = True) -> None:
        self.has_label = has_label
        self.executed = False

    def Execute(self, mask: FakeImage) -> None:
        self.executed = True

    def HasLabel(self, label: int) -> bool:
        return self.has_label

    def GetBoundingBox(self, label: int) -> tuple[int, int, int, int, int, int]:
        return (1, 2, 3, 20, 30, 40)


class FakeSimpleITK:
    sitkFloat32 = 10
    sitkLinear = 20
    sitkUInt8 = 30
    sitkNearestNeighbor = 40

    def __init__(
        self,
        *,
        shape_filter_has_label: bool = True,
        image_array: np.ndarray | None = None,
    ) -> None:
        self.shape_filter_has_label = shape_filter_has_label
        self.image_array = image_array
        self.calls: list[tuple[str, Any]] = []
        self.written_paths: list[str] = []

    def ReadImage(self, path: str) -> FakeImage:
        self.calls.append(("ReadImage", path))
        return FakeImage(name="read", array=self.image_array)

    def DICOMOrient(self, image: FakeImage, orientation: str) -> FakeImage:
        self.calls.append(("DICOMOrient", orientation))
        return FakeImage(
            name=f"{image.name}_oriented",
            size=image.size,
            spacing=image.spacing,
            pixel_id=image.pixel_id,
            array=image.array,
        )

    def RescaleIntensity(self, image: FakeImage, minimum: float, maximum: float) -> FakeImage:
        self.calls.append(("RescaleIntensity", (minimum, maximum)))
        array = image.array
        if array is not None:
            source_min = float(np.min(array))
            source_max = float(np.max(array))
            if source_max > source_min:
                array = (array - source_min) / (source_max - source_min)
        return FakeImage(
            name=f"{image.name}_normalized",
            size=image.size,
            spacing=image.spacing,
            pixel_id=image.pixel_id,
            array=array,
        )

    def Cast(self, image: FakeImage, pixel_id: int) -> FakeImage:
        self.calls.append(("Cast", pixel_id))
        return FakeImage(
            name=f"{image.name}_cast",
            size=image.size,
            spacing=image.spacing,
            pixel_id=pixel_id,
            array=image.array,
        )

    def Transform(self) -> object:
        self.calls.append(("Transform", None))
        return object()

    def Resample(
        self,
        image: FakeImage,
        size: list[int],
        transform: object,
        interpolator: int,
        origin: tuple[float, float, float],
        spacing: tuple[float, float, float],
        direction: tuple[float, ...],
        default_value: float,
        pixel_id: int,
    ) -> FakeImage:
        self.calls.append(("Resample", {"size": size, "spacing": spacing, "interpolator": interpolator}))
        return FakeImage(
            name=f"{image.name}_resampled",
            size=tuple(size),
            spacing=spacing,
            pixel_id=pixel_id,
            array=image.array,
        )

    def OtsuThreshold(self, image: FakeImage, inside: int, outside: int, bins: int) -> FakeImage:
        self.calls.append(("OtsuThreshold", bins))
        array = None if image.array is None else (image.array > 0.5).astype(np.uint8)
        return FakeImage(name="mask", size=image.size, spacing=image.spacing, array=array)

    def LabelShapeStatisticsImageFilter(self) -> FakeShapeFilter:
        self.calls.append(("LabelShapeStatisticsImageFilter", None))
        return FakeShapeFilter(has_label=self.shape_filter_has_label)

    def RegionOfInterest(self, image: FakeImage, size: list[int], index: list[int]) -> FakeImage:
        self.calls.append(("RegionOfInterest", {"size": size, "index": index}))
        array = image.array
        if array is not None:
            z_index, y_index, x_index = index[2], index[1], index[0]
            z_size, y_size, x_size = size[2], size[1], size[0]
            array = array[z_index : z_index + z_size, y_index : y_index + y_size, x_index : x_index + x_size]
        return FakeImage(
            name=f"{image.name}_cropped",
            size=tuple(size),
            spacing=image.spacing,
            pixel_id=image.pixel_id,
            array=array,
        )

    def GetArrayViewFromImage(self, image: FakeImage) -> np.ndarray:
        if image.array is None:
            raise ValueError("array unavailable")
        return image.array

    def BinaryThreshold(
        self,
        image: FakeImage,
        *,
        lowerThreshold: float,
        upperThreshold: float,
        insideValue: int,
        outsideValue: int,
    ) -> FakeImage:
        self.calls.append(("BinaryThreshold", (lowerThreshold, upperThreshold)))
        if image.array is None:
            array = None
        else:
            array = np.where(
                (image.array >= lowerThreshold) & (image.array <= upperThreshold),
                insideValue,
                outsideValue,
            ).astype(np.uint8)
        return FakeImage(name="existing_mask", size=image.size, spacing=image.spacing, array=array)

    def NotEqual(self, image: FakeImage, value: int | float) -> FakeImage:
        self.calls.append(("NotEqual", value))
        array = None if image.array is None else (image.array != value).astype(np.uint8)
        return FakeImage(name="nonzero_mask", size=image.size, spacing=image.spacing, array=array)

    def ConnectedComponent(self, image: FakeImage) -> FakeImage:
        self.calls.append(("ConnectedComponent", None))
        return image

    def RelabelComponent(self, image: FakeImage) -> FakeImage:
        self.calls.append(("RelabelComponent", None))
        return image

    def Equal(self, image: FakeImage, value: int) -> FakeImage:
        self.calls.append(("Equal", value))
        array = None if image.array is None else (image.array == value).astype(np.uint8)
        return FakeImage(name="largest_component", size=image.size, spacing=image.spacing, array=array)

    def Mask(self, image: FakeImage, mask: FakeImage, outsideValue: float = 0.0) -> FakeImage:
        self.calls.append(("Mask", outsideValue))
        if image.array is None or mask.array is None:
            array = image.array
        else:
            array = np.where(mask.array > 0, image.array, outsideValue)
        return FakeImage(
            name=f"{image.name}_masked",
            size=image.size,
            spacing=image.spacing,
            pixel_id=image.pixel_id,
            array=array,
        )

    def WriteImage(self, image: FakeImage, path: str, use_compression: bool) -> None:
        self.calls.append(("WriteImage", {"path": path, "use_compression": use_compression}))
        self.written_paths.append(path)
        Path(path).write_bytes(f"written:{image.name}".encode("utf-8"))


class FakePreprocessingRepository:
    def __init__(self, *, should_fail: bool = False) -> None:
        self.should_fail = should_fail
        self.saved_results: list[dict[str, Any]] = []

    def save_preprocessed_result(self, **result: Any) -> None:
        if self.should_fail:
            raise RuntimeError("database unavailable")
        self.saved_results.append(result)


def make_input_file(tmp_path: Path, name: str = "original.nii.gz") -> Path:
    path = tmp_path / name
    path.write_bytes(b"nifti")
    return path


def test_preprocess_reorients_normalizes_and_saves_output(tmp_path: Path) -> None:
    input_path = make_input_file(tmp_path)
    fake_sitk = FakeSimpleITK()
    repository = FakePreprocessingRepository()
    engine = PreprocessingEngine(
        results_root=tmp_path / "results",
        preprocessing_repository=repository,
        simpleitk_module=fake_sitk,
    )

    result = engine.preprocess(case_id="abc", input_mri_path=input_path)

    output_path = Path(result.preprocessed_mri_path)
    assert result.case_id == "abc"
    assert result.status == PREPROCESSED_STATUS
    assert output_path.name == "preprocessed_mri.nii.gz"
    assert output_path.parent.name == "case_abc"
    assert output_path.read_bytes().startswith(b"written:")
    assert result.operations == ["reoriented_to_RAS", "intensity_rescaled_0_1_float32"]
    assert repository.saved_results[0]["case_id"] == "abc"
    assert repository.saved_results[0]["preprocessed_file_path"] == result.preprocessed_mri_path
    assert [call[0] for call in fake_sitk.calls] == [
        "ReadImage",
        "DICOMOrient",
        "Cast",
        "RescaleIntensity",
        "WriteImage",
    ]
    assert fake_sitk.calls[2] == ("Cast", fake_sitk.sitkFloat32)


def test_preprocess_records_harmonization_summary(tmp_path: Path) -> None:
    input_path = make_input_file(tmp_path)
    fake_sitk = FakeSimpleITK()
    engine = PreprocessingEngine(results_root=tmp_path / "results", simpleitk_module=fake_sitk)
    harmonization_summary = {
        "policy_status": "provisional_until_resolution_stratified_validation",
        "decision": {
            "resolution_tier": "standard",
            "allowed_detail_level": "trusted_regions_only",
        },
    }

    result = engine.preprocess(
        case_id="abc",
        input_mri_path=input_path,
        harmonization_summary=harmonization_summary,
    )

    assert result.preprocessing_summary["harmonization"] == harmonization_summary


def test_preprocess_can_resample_to_reference_spacing(tmp_path: Path) -> None:
    input_path = make_input_file(tmp_path)
    fake_sitk = FakeSimpleITK()
    engine = PreprocessingEngine(results_root=tmp_path / "results", simpleitk_module=fake_sitk)

    result = engine.preprocess(
        case_id="abc",
        input_mri_path=input_path,
        options=PreprocessingOptions(resample_to_spacing=(0.025, 0.025, 0.05)),
    )

    assert "resampled_to_spacing_0.025_0.025_0.05" in result.operations
    resample_call = [call for call in fake_sitk.calls if call[0] == "Resample"][0]
    assert resample_call[1]["size"] == [200, 240, 80]
    assert resample_call[1]["spacing"] == (0.025, 0.025, 0.05)


def test_preprocess_can_crop_background(tmp_path: Path) -> None:
    input_path = make_input_file(tmp_path)
    fake_sitk = FakeSimpleITK()
    engine = PreprocessingEngine(results_root=tmp_path / "results", simpleitk_module=fake_sitk)

    result = engine.preprocess(
        case_id="abc",
        input_mri_path=input_path,
        options=PreprocessingOptions(crop_background=True),
    )

    assert "cropped_empty_background" in result.operations
    assert any(call[0] == "RegionOfInterest" for call in fake_sitk.calls)


def test_preprocess_skips_crop_when_no_foreground_is_found(tmp_path: Path) -> None:
    input_path = make_input_file(tmp_path)
    fake_sitk = FakeSimpleITK(shape_filter_has_label=False)
    engine = PreprocessingEngine(results_root=tmp_path / "results", simpleitk_module=fake_sitk)

    result = engine.preprocess(
        case_id="abc",
        input_mri_path=input_path,
        options=PreprocessingOptions(crop_background=True),
    )

    assert "background_crop_skipped_no_foreground" in result.operations
    assert not any(call[0] == "RegionOfInterest" for call in fake_sitk.calls)


def test_preprocess_auto_masks_whole_head_or_background_signal_scan(tmp_path: Path) -> None:
    input_path = make_input_file(tmp_path)
    array = np.full((12, 14, 16), 0.2, dtype=np.float32)
    array[0, 0, 0] = 0.1
    array[4:9, 5:10, 6:11] = 1.0
    fake_sitk = FakeSimpleITK(image_array=array)
    engine = PreprocessingEngine(results_root=tmp_path / "results", simpleitk_module=fake_sitk)

    result = engine.preprocess(case_id="abc", input_mri_path=input_path)

    assert "brain_extraction_mask_applied" in result.operations
    assert result.brain_mask_path is not None
    assert Path(result.brain_mask_path).name == "brain_mask.nii.gz"
    assert Path(result.brain_mask_path).exists()
    assert result.preprocessing_summary["brain_extraction"]["input_kind"] == "whole_head_or_background_signal"
    assert result.preprocessing_summary["brain_extraction"]["decision"] == "applied_estimated_brain_mask"
    assert any(call[0] == "Mask" for call in fake_sitk.calls)


def test_preprocess_auto_keeps_existing_skull_stripped_scan_and_saves_mask(tmp_path: Path) -> None:
    input_path = make_input_file(tmp_path)
    array = np.zeros((12, 14, 16), dtype=np.float32)
    array[4:9, 5:10, 6:11] = 1.0
    fake_sitk = FakeSimpleITK(image_array=array)
    engine = PreprocessingEngine(results_root=tmp_path / "results", simpleitk_module=fake_sitk)

    result = engine.preprocess(case_id="abc", input_mri_path=input_path)

    assert "brain_mask_saved_from_existing_skull_stripped_scan" in result.operations
    assert "brain_extraction_mask_applied" not in result.operations
    assert result.brain_mask_path is not None
    assert Path(result.brain_mask_path).exists()
    assert result.preprocessing_summary["brain_extraction"]["input_kind"] == "skull_stripped"
    assert result.preprocessing_summary["brain_extraction"]["decision"] == "kept_existing_skull_stripped_image"
    assert not any(call[0] == "Mask" for call in fake_sitk.calls)


def test_preprocess_can_disable_brain_extraction(tmp_path: Path) -> None:
    input_path = make_input_file(tmp_path)
    array = np.full((12, 14, 16), 0.2, dtype=np.float32)
    fake_sitk = FakeSimpleITK(image_array=array)
    engine = PreprocessingEngine(results_root=tmp_path / "results", simpleitk_module=fake_sitk)

    result = engine.preprocess(
        case_id="abc",
        input_mri_path=input_path,
        options=PreprocessingOptions(brain_extraction="skip"),
    )

    assert "brain_extraction_skipped_by_request" in result.operations
    assert result.brain_mask_path is None
    assert result.preprocessing_summary["brain_extraction"]["decision"] == "skipped_by_request"
    assert not any(call[0] == "Mask" for call in fake_sitk.calls)


def test_preprocess_uses_uploaded_external_mask(tmp_path: Path) -> None:
    input_path = make_input_file(tmp_path)
    mask_path = make_input_file(tmp_path, "uploaded_mask.nii.gz")
    array = np.zeros((12, 14, 16), dtype=np.float32)
    array[4:9, 5:10, 6:11] = 1.0
    fake_sitk = FakeSimpleITK(image_array=array)
    engine = PreprocessingEngine(results_root=tmp_path / "results", simpleitk_module=fake_sitk)

    result = engine.preprocess(
        case_id="abc",
        input_mri_path=input_path,
        external_brain_mask_path=mask_path,
    )

    assert "external_brain_mask_aligned_to_preprocessed_mri_grid" in result.operations
    assert "external_brain_mask_applied" in result.operations
    assert result.brain_mask_path is not None
    assert Path(result.brain_mask_path).exists()
    assert result.preprocessing_summary["brain_extraction"]["mode"] == "external"
    assert result.preprocessing_summary["brain_extraction"]["decision"] == "applied_external_brain_mask"
    assert result.preprocessing_summary["brain_extraction"]["source_path"] == str(mask_path)
    assert result.preprocessing_summary["brain_extraction"]["mask_profile"]["foreground_fraction"] == pytest.approx(
        125 / array.size
    )
    assert not any(call[0] == "OtsuThreshold" for call in fake_sitk.calls)
    assert not any(call[0] == "BinaryThreshold" for call in fake_sitk.calls)
    assert any(call[0] == "NotEqual" for call in fake_sitk.calls)
    assert any(call[0] == "Mask" for call in fake_sitk.calls)


def test_preprocess_can_disable_reorientation_and_normalization(tmp_path: Path) -> None:
    input_path = make_input_file(tmp_path)
    fake_sitk = FakeSimpleITK()
    engine = PreprocessingEngine(results_root=tmp_path / "results", simpleitk_module=fake_sitk)

    result = engine.preprocess(
        case_id="abc",
        input_mri_path=input_path,
        options=PreprocessingOptions(reorient_to=None, normalize_intensity=False),
    )

    assert result.operations == []
    assert [call[0] for call in fake_sitk.calls] == ["ReadImage", "WriteImage"]


def test_preprocess_rejects_missing_input_file(tmp_path: Path) -> None:
    engine = PreprocessingEngine(results_root=tmp_path / "results", simpleitk_module=FakeSimpleITK())

    with pytest.raises(InvalidPreprocessingInputError):
        engine.preprocess(case_id="abc", input_mri_path=tmp_path / "missing.nii.gz")


def test_preprocess_rejects_unsupported_input_extension(tmp_path: Path) -> None:
    input_path = make_input_file(tmp_path, "original.zip")
    engine = PreprocessingEngine(results_root=tmp_path / "results", simpleitk_module=FakeSimpleITK())

    with pytest.raises(InvalidPreprocessingInputError):
        engine.preprocess(case_id="abc", input_mri_path=input_path)


def test_preprocess_rejects_unsafe_case_id(tmp_path: Path) -> None:
    input_path = make_input_file(tmp_path)
    engine = PreprocessingEngine(results_root=tmp_path / "results", simpleitk_module=FakeSimpleITK())

    with pytest.raises(InvalidPreprocessingInputError):
        engine.preprocess(case_id="../abc", input_mri_path=input_path)


def test_preprocess_rejects_invalid_resample_spacing(tmp_path: Path) -> None:
    input_path = make_input_file(tmp_path)
    engine = PreprocessingEngine(results_root=tmp_path / "results", simpleitk_module=FakeSimpleITK())

    with pytest.raises(InvalidPreprocessingInputError):
        engine.preprocess(
            case_id="abc",
            input_mri_path=input_path,
            options=PreprocessingOptions(resample_to_spacing=(0.025, -1.0, 0.05)),
        )


def test_preprocess_cleans_new_output_when_repository_save_fails(tmp_path: Path) -> None:
    input_path = make_input_file(tmp_path)
    engine = PreprocessingEngine(
        results_root=tmp_path / "results",
        preprocessing_repository=FakePreprocessingRepository(should_fail=True),
        simpleitk_module=FakeSimpleITK(),
    )

    with pytest.raises(RuntimeError):
        engine.preprocess(case_id="abc", input_mri_path=input_path)

    assert not (tmp_path / "results" / "case_abc" / "preprocessed_mri.nii.gz").exists()


def test_preprocess_reports_missing_simpleitk_dependency(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    input_path = make_input_file(tmp_path)

    def fake_import_module(module_name: str) -> object:
        raise ModuleNotFoundError(module_name)

    monkeypatch.setattr("app.engines.preprocessing_engine.import_module", fake_import_module)
    engine = PreprocessingEngine(results_root=tmp_path / "results")

    with pytest.raises(PreprocessingDependencyError):
        engine.preprocess(case_id="abc", input_mri_path=input_path)
