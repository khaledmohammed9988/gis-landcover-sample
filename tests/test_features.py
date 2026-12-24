import numpy as np
import pytest

from assiut_landcover import features


def test_normalized_difference_handles_zero_and_negative_values():
    a, b = np.array([0.4, 0.0, 0.02], "float32"), np.array([0.1, 0.0, -0.01], "float32")
    np.testing.assert_allclose(features.normalized_difference(a, b), [0.6, 0.0, 1.0], atol=1e-6)


@pytest.mark.parametrize(
    "axis, sign, northness, eastness",
    [(0, 1, 1, 0), (0, -1, -1, 0), (1, 1, 0, -1), (1, -1, 0, 1)],
)
def test_slope_and_aspect_of_a_tilted_plane(axis, sign, northness, eastness):
    # The plane rises 1 m per metre along +axis (south or east) or against it.
    dem = sign * 30.0 * np.indices((20, 20))[axis].astype("float32")
    out = {k: v[10, 10] for k, v in features.terrain_features(dem, 30.0).items()}
    assert out["slope"] == pytest.approx(45, abs=1e-3)
    assert out["northness"] == pytest.approx(northness * np.sin(np.pi / 4), abs=1e-5)
    assert out["eastness"] == pytest.approx(eastness * np.sin(np.pi / 4), abs=1e-5)
    assert out["relative_height"] == pytest.approx(0, abs=1e-3)


def test_load_builds_one_grid_and_masks_cloud(scene):
    data = features.load(scene)
    assert data.features.shape == (len(data.names), 96, 96)
    assert not data.valid[95, 95] and data.valid[10, 10]
    assert data.valid[:90, :90].all()
    spectral = [data.names[i] for i in data.index_of("spectral")]
    assert len(spectral) == 10 and not set(spectral) & set(features.TERRAIN + features.COORDINATES)
    assert len(data.index_of("terrain")) == 16 and len(data.index_of("coordinates")) == 12
    assert data.features[data.names.index("easting"), 0, 0] == pytest.approx(300.005)
    assert data.features[data.names.index("northing"), 0, 0] == pytest.approx(2999.995, abs=1e-3)
    # Terrain is placed correctly: the valley floor is lower than the plateau.
    elevation = data.features[data.names.index("elevation")]
    assert elevation[50, 48] < elevation[50, 2]
