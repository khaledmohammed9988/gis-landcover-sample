"""Study area, data sources and experiment settings."""

from dataclasses import dataclass

CRS = "EPSG:32636"  # WGS 84 / UTM zone 36N, the native grid of the Sentinel-2 tile

# 20.48 x 20.48 km around Assiut. The edges sit on the internal 1024-pixel tiles
# of the Sentinel-2 files, so the fetch reads four tiles per 10 m band and no more.
BOUNDS = (310240.0, 2997620.0, 330720.0, 3018100.0)  # left, bottom, right, top
PIXEL = 10.0  # metres
DEM_PIXEL = 32.0  # metres; close to the native 30 m, and divides the area evenly
DEM_PAD = 10  # extra DEM cells on each side, so terrain windows have no edge effect

STAC_ITEM = (
    "https://earth-search.aws.element84.com/v1/collections/sentinel-2-c1-l2a"
    "/items/S2A_T36RUR_20210811T083527_L2A"
)
DEM_URL = (
    "https://copernicus-dem-30m.s3.amazonaws.com/"
    "Copernicus_DSM_COG_10_N27_00_E031_00_DEM/"
    "Copernicus_DSM_COG_10_N27_00_E031_00_DEM.tif"
)
WORLDCOVER_URL = (
    "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
    "ESA_WorldCover_10m_2021_v200_N27E030_Map.tif"
)

BANDS = ("blue", "green", "red", "nir", "swir16", "swir22")

# Scene classification codes that are not a clear view of the ground:
# no data, saturated, cloud shadow, cloud (medium, high), cirrus, snow.
SCL_INVALID = (0, 1, 3, 8, 9, 10, 11)

# WorldCover code -> (name, map colour). Colours follow the official legend,
# except bare ground, which is drawn darker so that it stands out from the page.
CLASSES = {
    10: ("Tree cover", "#006400"),
    20: ("Shrubland", "#ffbb22"),
    30: ("Grassland", "#ffff4c"),
    40: ("Cropland", "#f096ff"),
    50: ("Built-up", "#fa0000"),
    60: ("Bare / sparse", "#cfc6b4"),
    70: ("Snow and ice", "#f0f0f0"),
    80: ("Water", "#0064c8"),
    90: ("Herbaceous wetland", "#0096a0"),
    95: ("Mangroves", "#00cf75"),
    100: ("Moss and lichen", "#fae6a0"),
}


@dataclass(frozen=True)
class Experiment:
    """Settings of one run. The defaults are the ones behind the README table."""

    seed: int = 42
    n_samples: int = 40_000
    block_px: int = 256  # 2.56 km blocks
    folds: int = 5
    repeats: int = 3
    trees: int = 100
    min_leaf: int = 2
    min_class_share: float = 0.01  # rarer classes are left out and reported
    n_boot: int = 2_000
