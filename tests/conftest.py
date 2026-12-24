"""A tiny synthetic scene: a valley with a river between two plateaus."""

import numpy as np
import pytest
from rasterio.transform import from_origin

from assiut_landcover import config
from assiut_landcover.fetch import write_raster

SIZE = 96
# Reflectance per class in the order of config.BANDS.
SPECTRA = {
    40: (0.04, 0.08, 0.05, 0.40, 0.18, 0.09),
    50: (0.14, 0.17, 0.20, 0.25, 0.28, 0.25),
    60: (0.18, 0.25, 0.32, 0.38, 0.45, 0.40),
    80: (0.05, 0.06, 0.04, 0.02, 0.01, 0.01),
}


@pytest.fixture
def scene(tmp_path):
    rng = np.random.default_rng(0)
    cols = np.indices((SIZE, SIZE))[1]
    labels = np.full((SIZE, SIZE), 60, dtype="uint8")
    labels[(cols >= 24) & (cols < 72)] = 40
    labels[(cols >= 44) & (cols < 50)] = 80
    labels[40:56, 28:40] = 50
    labels[0, :2] = 90  # too rare to use
    spectral = np.zeros((6, SIZE, SIZE), dtype="float32")
    for code, values in SPECTRA.items():
        spectral[:, labels == code] = np.array(values, dtype="float32")[:, None]
    spectral[:, labels == 90] = 0.1
    spectral += rng.normal(0, 0.06, spectral.shape).astype("float32")
    scl = np.full((SIZE, SIZE), 5, dtype="uint8")
    scl[90:, 90:] = 9  # cloud

    data = tmp_path / "data"
    data.mkdir()
    grid = from_origin(300000, 3000000, 10, 10)
    write_raster(data / "spectral.tif", spectral, grid, names=config.BANDS)
    write_raster(data / "scl.tif", scl, grid)
    write_raster(data / "worldcover.tif", labels, grid)
    dem_cols = np.indices((52, 52))[1]
    dem = (50 + 8.0 * np.clip(np.abs(dem_cols - 26) - 8, 0, None)).astype("float32")
    write_raster(data / "dem.tif", dem, from_origin(299680, 3000320, 32, 32))
    return data
