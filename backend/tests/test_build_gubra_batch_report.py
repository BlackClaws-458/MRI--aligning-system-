from __future__ import annotations

import numpy as np

from tools.build_gubra_batch_report import _map_orientation, _map_spacing


def test_maps_internal_asr_grid_to_anatomical_display_order() -> None:
    source = np.arange(2 * 3 * 4).reshape((2, 3, 4))

    mapped = _map_orientation(source, source_orientation="asr")

    expected = np.flip(np.transpose(source, (2, 0, 1)), axis=(0, 1, 2))
    assert mapped.shape == (4, 2, 3)
    assert np.array_equal(mapped, expected)


def test_maps_spacing_with_the_same_axis_permutation() -> None:
    assert _map_spacing((0.2, 0.3, 0.4), source_orientation="asr") == (
        0.4,
        0.2,
        0.3,
    )
