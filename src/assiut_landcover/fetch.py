"""Read only the study window from the remote cloud-optimised files."""

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.windows import from_bounds

from . import config

GDAL_OPTIONS = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
    "GDAL_HTTP_MAX_RETRY": 4,
    "GDAL_HTTP_RETRY_DELAY": 2,
    "GDAL_HTTP_TIMEOUT": 60,
}


def read_window(href, bounds, shape, resampling):
    """Read ``bounds`` (in the file's own CRS) resampled to ``shape``."""
    with rasterio.open(href) as src:
        window = from_bounds(*bounds, transform=src.transform)
        return src.read(1, window=window, out_shape=shape, resampling=resampling)


def read_warped(href, transform, shape, resampling, crs=config.CRS):
    """Read a file in another CRS onto the target grid."""
    height, width = shape
    with rasterio.open(href) as src, WarpedVRT(
        src, crs=crs, transform=transform, width=width, height=height, resampling=resampling
    ) as vrt:
        return vrt.read(1)


def to_reflectance(dn, scale, offset):
    """Convert digital numbers to surface reflectance. Zero is no data."""
    out = dn.astype("float32") * scale + offset
    out[dn == 0] = np.nan
    return out


def write_raster(path, array, transform, crs=config.CRS, names=None):
    """Write a 2-D or 3-D array as a compressed GeoTIFF."""
    array = array[None] if array.ndim == 2 else array
    with rasterio.open(
        path, "w", driver="GTiff", height=array.shape[1], width=array.shape[2],
        count=array.shape[0], dtype=array.dtype, crs=crs, transform=transform,
        compress="deflate", tiled=True,
    ) as dst:
        dst.write(array)
        for index, name in enumerate(names or (), start=1):
            dst.set_band_description(index, name)


def fetch(out_dir):
    """Download the study window and write it with a manifest to ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    left, bottom, right, top = config.BOUNDS
    size = round((right - left) / config.PIXEL)
    shape = (size, size)
    transform = from_origin(left, top, config.PIXEL, config.PIXEL)

    with urllib.request.urlopen(config.STAC_ITEM, timeout=60) as response:
        item = json.load(response)
    assets = item["assets"]

    # The scale and offset come from the item, because the -0.1 offset exists
    # only in processing baseline 04.00 and later.
    scaling = {
        name: {key: assets[name]["raster:bands"][0][key] for key in ("scale", "offset")}
        for name in config.BANDS
    }
    pad = config.DEM_PAD * config.DEM_PIXEL
    dem_size = round((right - left + 2 * pad) / config.DEM_PIXEL)
    dem_transform = from_origin(left - pad, top + pad, config.DEM_PIXEL, config.DEM_PIXEL)

    def band(name):
        dn = read_window(assets[name]["href"], config.BOUNDS, shape, Resampling.bilinear)
        return to_reflectance(dn, **scaling[name])

    def scene_classes():
        return read_window(assets["scl"]["href"], config.BOUNDS, shape, Resampling.nearest)

    def worldcover():
        return read_warped(config.WORLDCOVER_URL, transform, shape, Resampling.nearest)

    def elevation():
        size = (dem_size, dem_size)
        return read_warped(config.DEM_URL, dem_transform, size, Resampling.cubic).astype("float32")

    def in_env(read, *args):
        # GDAL options belong to one thread, so each worker sets its own.
        with rasterio.Env(**GDAL_OPTIONS):
            return read(*args)

    print("reading the study window from the remote files")
    with ThreadPoolExecutor(max_workers=4) as pool:
        band_jobs = [pool.submit(in_env, band, name) for name in config.BANDS]
        other_jobs = [pool.submit(in_env, read) for read in (scene_classes, worldcover, elevation)]
        bands = [job.result() for job in band_jobs]
        scl, labels, dem = (job.result() for job in other_jobs)

    write_raster(out_dir / "spectral.tif", np.stack(bands), transform, names=config.BANDS)
    write_raster(out_dir / "scl.tif", scl, transform)
    write_raster(out_dir / "worldcover.tif", labels, transform)
    write_raster(out_dir / "dem.tif", dem, dem_transform)
    manifest = {
        "scene": item["id"],
        "datetime": item["properties"]["datetime"],
        "processing_baseline": item["properties"].get("s2:processing_baseline"),
        "scaling": scaling,
        "sources": [assets[n]["href"] for n in (*config.BANDS, "scl")]
        + [config.WORLDCOVER_URL, config.DEM_URL],
        "crs": config.CRS,
        "bounds": config.BOUNDS,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
