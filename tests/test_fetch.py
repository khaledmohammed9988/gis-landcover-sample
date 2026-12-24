import numpy as np
from rasterio.enums import Resampling
from rasterio.transform import from_origin

from assiut_landcover import config
from assiut_landcover.fetch import read_window, to_reflectance, write_raster


def test_reflectance_uses_scale_and_offset_and_masks_zero():
    out = to_reflectance(np.array([[0, 1000, 3000]], dtype="uint16"), 0.0001, -0.1)
    assert np.isnan(out[0, 0])
    np.testing.assert_allclose(out[0, 1:], [0.0, 0.2], atol=1e-6)


def test_window_lands_on_the_right_pixels(tmp_path):
    array = np.arange(100, dtype="uint16").reshape(10, 10)
    path = tmp_path / "band.tif"
    write_raster(path, array, from_origin(1000, 2000, 20, 20))
    bounds = (1040, 1900, 1080, 1940)  # columns 2-3, rows 3-4
    out = read_window(path, bounds, (2, 2), Resampling.nearest)
    np.testing.assert_array_equal(out, array[3:5, 2:4])
    doubled = read_window(path, bounds, (4, 4), Resampling.nearest)
    np.testing.assert_array_equal(doubled, np.kron(array[3:5, 2:4], np.ones((2, 2))))


def test_study_area_is_square_and_fits_both_grids():
    left, bottom, right, top = config.BOUNDS
    assert right - left == top - bottom == 20480
    assert (right - left) % config.PIXEL == (right - left) % config.DEM_PIXEL == 0
