"""Spectral and terrain features on the 10 m grid."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from scipy.ndimage import maximum_filter, minimum_filter, uniform_filter

from . import config

TERRAIN = ("elevation", "slope", "northness", "eastness", "local_relief", "relative_height")
COORDINATES = ("easting", "northing")
EXTRAS = {"spectral": (), "terrain": TERRAIN, "coordinates": COORDINATES}


@dataclass
class Dataset:
    """Feature stack (features, rows, columns) with labels on one grid."""

    features: np.ndarray
    names: tuple
    labels: np.ndarray
    valid: np.ndarray
    transform: object
    crs: object

    def index_of(self, kind):
        """Positions of the spectral features plus one of the ``EXTRAS``."""
        skip = set(TERRAIN + COORDINATES) - set(EXTRAS[kind])
        return [i for i, name in enumerate(self.names) if name not in skip]


def normalized_difference(a, b):
    """(a - b) / (a + b), zero where the sum is not positive.

    Surface reflectance can be slightly negative over dark water. Those values
    are clipped to zero here, which keeps the index between -1 and 1.
    """
    a, b = np.maximum(a, 0), np.maximum(b, 0)
    total = a + b
    return np.divide(a - b, total, out=np.zeros_like(total), where=total > 0)


def spectral_features(bands):
    """Reflectance bands plus vegetation, water and built-up indices."""
    out = dict(bands)
    out["ndvi"] = normalized_difference(bands["nir"], bands["red"])
    out["ndwi"] = normalized_difference(bands["green"], bands["nir"])
    out["mndwi"] = normalized_difference(bands["green"], bands["swir16"])
    out["ndbi"] = normalized_difference(bands["swir16"], bands["nir"])
    return out


def terrain_features(dem, pixel, window=9):
    """Terrain layers on the DEM grid. ``window`` is in DEM cells (9 = 288 m)."""
    d_row, d_col = np.gradient(dem.astype("float64"), pixel)
    slope = np.arctan(np.hypot(d_row, d_col))
    # The slope faces downhill. Rows grow southwards, so +d_row means the
    # ground rises to the south and the slope faces north.
    aspect = np.arctan2(-d_col, d_row)
    layers = {
        "elevation": dem,
        "slope": np.degrees(slope),
        "northness": np.cos(aspect) * np.sin(slope),
        "eastness": np.sin(aspect) * np.sin(slope),
        "local_relief": maximum_filter(dem, window) - minimum_filter(dem, window),
        "relative_height": dem - uniform_filter(dem.astype("float64"), window),
    }
    return {name: layers[name].astype("float32") for name in TERRAIN}


def load(data_dir):
    """Read the fetched rasters and build the feature stack."""
    data_dir = Path(data_dir)
    with rasterio.open(data_dir / "spectral.tif") as src:
        stack = src.read()
        bands = dict(zip(src.descriptions, stack))
        transform, crs, shape = src.transform, src.crs, src.shape
    if tuple(bands) != config.BANDS:
        raise ValueError(f"unexpected bands in spectral.tif: {tuple(bands)}")
    with rasterio.open(data_dir / "scl.tif") as src:
        scl = src.read(1)
    with rasterio.open(data_dir / "worldcover.tif") as src:
        labels = src.read(1)
    with rasterio.open(data_dir / "dem.tif") as src:
        dem, dem_transform, dem_crs = src.read(1), src.transform, src.crs
    if not scl.shape == labels.shape == shape:
        raise ValueError("the rasters do not share one grid")

    layers = spectral_features(bands)
    for name, layer in terrain_features(dem, dem_transform.a).items():
        target = np.full(shape, np.nan, dtype="float32")
        reproject(
            layer, target, src_transform=dem_transform, src_crs=dem_crs,
            dst_transform=transform, dst_crs=crs, dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
        layers[name] = target

    rows, cols = np.indices(shape)
    layers["easting"] = (transform.c + (cols + 0.5) * transform.a) / 1000
    layers["northing"] = (transform.f + (rows + 0.5) * transform.e) / 1000

    features = np.stack(list(layers.values())).astype("float32")
    valid = np.isfinite(features).all(axis=0) & ~np.isin(scl, config.SCL_INVALID) & (labels > 0)
    return Dataset(features, tuple(layers), labels, valid, transform, crs)
