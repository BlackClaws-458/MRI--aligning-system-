from __future__ import annotations

import pytest

from app.engines.coordinate_mapping_engine import (
    CoordinateMappingEngine,
    InvalidCoordinateError,
    VoxelCoordinate,
)
from app.engines.nifti_reader_engine import NiftiMetadataResult


def make_metadata(
    *,
    dimensions: tuple[int, ...] = (10, 20, 30),
    spacing: tuple[float, ...] = (0.5, 0.25, 1.0),
    affine_matrix: list[list[float]] | None = None,
    orientation: tuple[str, ...] = ("R", "A", "S"),
) -> NiftiMetadataResult:
    matrix = affine_matrix or [
        [0.5, 0.0, 0.0, 10.0],
        [0.0, 0.25, 0.0, 20.0],
        [0.0, 0.0, 1.0, 30.0],
        [0.0, 0.0, 0.0, 1.0],
    ]

    return NiftiMetadataResult(
        file_path="case/preprocessed_mri.nii.gz",
        file_name="preprocessed_mri.nii.gz",
        file_size_bytes=1024,
        metadata={"voxel_units": "mm"},
        dimensions=dimensions,
        spacing=spacing,
        affine_matrix=matrix,
        orientation=orientation,
    )


def test_map_voxel_to_physical_returns_coordinate_and_axial_slice() -> None:
    engine = CoordinateMappingEngine()

    result = engine.map_voxel_to_physical(
        image_metadata=make_metadata(),
        voxel_x=2,
        voxel_y=4,
        voxel_z=6,
        plane="axial",
    )

    assert result.voxel_coordinate.to_tuple() == (2, 4, 6)
    assert result.continuous_voxel_coordinate.to_tuple() == (2.0, 4.0, 6.0)
    assert result.physical_coordinate.to_tuple() == (11.0, 21.0, 36.0)
    assert result.current_slice.plane == "axial"
    assert result.current_slice.axis == 2
    assert result.current_slice.slice_index == 6
    assert result.current_slice.max_slice_index == 29
    assert result.to_dict()["voxel_coordinate"] == {"x": 2, "y": 4, "z": 6}


def test_map_voxel_to_physical_supports_coronal_and_sagittal_planes() -> None:
    engine = CoordinateMappingEngine()
    metadata = make_metadata()

    coronal = engine.map_voxel_to_physical(
        image_metadata=metadata,
        voxel_x=2,
        voxel_y=4,
        voxel_z=6,
        plane="coronal",
    )
    sagittal = engine.map_voxel_to_physical(
        image_metadata=metadata,
        voxel_x=2,
        voxel_y=4,
        voxel_z=6,
        plane="sagittal",
    )

    assert coronal.current_slice.axis == 1
    assert coronal.current_slice.slice_index == 4
    assert coronal.current_slice.max_slice_index == 19
    assert sagittal.current_slice.axis == 0
    assert sagittal.current_slice.slice_index == 2
    assert sagittal.current_slice.max_slice_index == 9


def test_map_physical_to_voxel_rounds_to_nearest_voxel() -> None:
    engine = CoordinateMappingEngine()

    result = engine.map_physical_to_voxel(
        image_metadata=make_metadata(),
        physical_x=11.1,
        physical_y=20.9,
        physical_z=36.2,
        plane="axial",
    )

    assert result.continuous_voxel_coordinate.to_tuple() == pytest.approx((2.2, 3.6, 6.2))
    assert result.voxel_coordinate.to_tuple() == (2, 4, 6)
    assert result.current_slice.slice_index == 6


def test_slice_info_for_index_supports_go_to_slice() -> None:
    engine = CoordinateMappingEngine()

    result = engine.slice_info_for_index(
        image_metadata=make_metadata(),
        plane="coronal",
        slice_index=12,
    )

    assert result.plane == "coronal"
    assert result.axis == 1
    assert result.slice_index == 12
    assert result.max_slice_index == 19


def test_map_voxel_to_physical_can_report_optional_atlas_coordinate() -> None:
    engine = CoordinateMappingEngine()
    image_metadata = make_metadata()
    atlas_metadata = make_metadata(
        dimensions=(100, 100, 100),
        affine_matrix=[
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    )

    result = engine.map_voxel_to_physical(
        image_metadata=image_metadata,
        voxel_x=2,
        voxel_y=4,
        voxel_z=6,
        atlas_metadata=atlas_metadata,
    )

    assert result.physical_coordinate.to_tuple() == (11.0, 21.0, 36.0)
    assert result.atlas_continuous_voxel_coordinate is not None
    assert result.atlas_continuous_voxel_coordinate.to_tuple() == (11.0, 21.0, 36.0)
    assert result.atlas_voxel_coordinate is not None
    assert result.atlas_voxel_coordinate.to_tuple() == (11, 21, 36)
    assert result.atlas_physical_coordinate is not None
    assert result.warnings == []


def test_map_voxel_to_physical_warns_when_atlas_coordinate_is_outside_volume() -> None:
    engine = CoordinateMappingEngine()
    atlas_metadata = make_metadata(dimensions=(5, 5, 5))

    result = engine.map_voxel_to_physical(
        image_metadata=make_metadata(),
        voxel_x=2,
        voxel_y=4,
        voxel_z=6,
        atlas_metadata=atlas_metadata,
    )

    assert result.atlas_voxel_coordinate is None
    assert result.atlas_physical_coordinate is None
    assert result.warnings == ["Physical coordinate maps outside the atlas/reference volume"]


def test_rejects_voxel_coordinates_outside_image() -> None:
    engine = CoordinateMappingEngine()

    with pytest.raises(InvalidCoordinateError):
        engine.map_voxel_to_physical(
            image_metadata=make_metadata(),
            voxel_x=10,
            voxel_y=4,
            voxel_z=6,
        )


def test_rejects_fractional_voxel_coordinates() -> None:
    engine = CoordinateMappingEngine()

    with pytest.raises(InvalidCoordinateError):
        engine.map_voxel_to_physical(
            image_metadata=make_metadata(),
            voxel_x=2.5,  # type: ignore[arg-type]
            voxel_y=4,
            voxel_z=6,
        )


def test_rejects_physical_coordinate_that_maps_outside_image() -> None:
    engine = CoordinateMappingEngine()

    with pytest.raises(InvalidCoordinateError):
        engine.map_physical_to_voxel(
            image_metadata=make_metadata(),
            physical_x=100.0,
            physical_y=100.0,
            physical_z=100.0,
        )


def test_rejects_unknown_plane() -> None:
    engine = CoordinateMappingEngine()

    with pytest.raises(InvalidCoordinateError):
        engine.slice_info_for_index(
            image_metadata=make_metadata(),
            plane="diagonal",
            slice_index=0,
        )


def test_rejects_slice_index_outside_plane() -> None:
    engine = CoordinateMappingEngine()

    with pytest.raises(InvalidCoordinateError):
        engine.slice_info_for_index(
            image_metadata=make_metadata(),
            plane="sagittal",
            slice_index=10,
        )


def test_rejects_fractional_slice_index() -> None:
    engine = CoordinateMappingEngine()

    with pytest.raises(InvalidCoordinateError):
        engine.slice_info_for_index(
            image_metadata=make_metadata(),
            plane="sagittal",
            slice_index=2.5,  # type: ignore[arg-type]
        )


def test_rejects_singular_affine_for_physical_to_voxel_mapping() -> None:
    engine = CoordinateMappingEngine()
    metadata = make_metadata(
        affine_matrix=[
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )

    with pytest.raises(InvalidCoordinateError):
        engine.map_physical_to_voxel(
            image_metadata=metadata,
            physical_x=1.0,
            physical_y=1.0,
            physical_z=1.0,
        )


def test_slice_info_for_voxel_uses_supplied_voxel_coordinate() -> None:
    engine = CoordinateMappingEngine()

    result = engine.slice_info_for_voxel(
        image_metadata=make_metadata(),
        plane="sagittal",
        voxel_coordinate=VoxelCoordinate(3, 4, 5),
    )

    assert result.axis == 0
    assert result.slice_index == 3
