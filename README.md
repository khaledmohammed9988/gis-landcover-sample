# Land cover around Assiut, Egypt

A small, reproducible sample of land-cover classification from open satellite and elevation data. It covers 20.5 x 20.5 km of the Nile Valley around Assiut, including the desert on both sides.

It asks two questions that matter for trusting a map like this:

1. Does the score drop when the model is tested on places it has not seen, instead of on random pixels?
2. Do terrain features help, and does the answer depend on how the model is tested?

![Reference map, predicted map and disagreement](results/map.png)

The middle panel is predicted out of fold: each 2.56 km block is mapped by a model that was not trained on any pixel from that block.

## Results

The reference is ESA WorldCover 2021, which is itself the output of a model. **The scores below are agreement with WorldCover. They are not field accuracy.** WorldCover has its own errors: its validation reports [76.5% overall accuracy for Africa](https://docs.digitalearthafrica.org/en/latest/data_specs/ESA_WorldCover_specs.html) for the 2021 map.

<!-- results:start -->
| Test split | Features | Agreement with WorldCover (95% interval) | Macro F1 (95% interval) |
|---|---|---|---|
| Random pixels | Spectral + terrain | 0.884 (0.868 to 0.900) | 0.862 (0.847 to 0.873) |
| Random pixels | Spectral only | 0.829 (0.811 to 0.850) | 0.808 (0.791 to 0.820) |
| Geographic blocks | Spectral + terrain | 0.877 (0.860 to 0.894) | 0.855 (0.839 to 0.867) |
| Geographic blocks | Spectral only | 0.822 (0.803 to 0.844) | 0.800 (0.783 to 0.813) |
| Geographic blocks | Spectral + coordinates (control) | 0.846 (0.826 to 0.866) | 0.822 (0.804 to 0.836) |

| Difference in macro F1 | 2.56 km blocks (95% interval) | 10.2 km quarters (one cut) |
|---|---|---|
| Random split minus geographic split (with terrain) | +0.007 (+0.005 to +0.010) | +0.029 |
| Adding terrain, random split | +0.055 (+0.048 to +0.061) | +0.054 |
| Adding terrain, geographic split | +0.055 (+0.048 to +0.062) | +0.046 |
| Adding coordinates only, geographic split | +0.022 (+0.014 to +0.030) | +0.008 |

| Class | Share of area | F1, random, with terrain | F1, blocks, with terrain | F1, blocks, spectral only |
|---|---|---|---|---|
| Tree cover | 10.0% | 0.636 | 0.620 | 0.429 |
| Cropland | 48.6% | 0.910 | 0.905 | 0.846 |
| Built-up | 15.2% | 0.854 | 0.845 | 0.833 |
| Bare / sparse | 21.7% | 0.969 | 0.966 | 0.965 |
| Water | 3.7% | 0.943 | 0.939 | 0.930 |

40,000 sampled pixels, 5 folds, 3 repeats, 64 blocks. Median distance from a test pixel to the nearest training pixel: 54 m in the random split, 532 m with blocks, 3043 m with quarters. Moran's I of the agreement per block: 0.47. The quarters have no interval, because 4 areas are too few for one. Left out as too rare: shrubland (0.51%), grassland (0.13%), herbaceous wetland (0.19%).
<!-- results:end -->

What the tables say:

- **How far away the test pixels are matters more than the name of the split.** With 2.56 km blocks the score barely moves. That is mostly the design: only about 1% of the pixels are sampled, so even in the random split the nearest training pixel is typically 54 m away, and most held-out blocks touch training blocks. Holding out whole 10 km quarters is a harder test, and the gap grows to about 0.03. That is a single cut of one area, so it shows the direction and not a precise size.
- **Terrain layers help mainly to tell trees from cropland.** On unseen blocks, tree cover gains most and cropland second, while bare ground and water hardly change.
- **Part of a gain like this can be memorised location.** Plain coordinates, which say nothing about the ground, also raise the score on unseen blocks. With whole quarters held out, most of the coordinate gain goes away and most of the terrain gain stays.
- **This does not show that landform itself helps.** The elevation model includes the height of trees and buildings, and it was also an input to WorldCover (see Limits).
- **Tree cover is still the weakest class.** It is mostly confused with cropland. On this map many trees stand in narrow strips along canals and field edges, which mix with crops inside a 10 m pixel. The full confusion matrices are in `results/metrics.json`.

## Run it

Python 3.11 or later.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -e ".[test]"

python -m pytest                 # tiny synthetic scene, no download
assiut-landcover fetch           # about 36 MB into data/
assiut-landcover run             # results/metrics.json and results/map.png
assiut-landcover run --block-px 1024 --folds 4 --repeats 1 --out results/quarters
assiut-landcover tables          # refreshes the tables above
```

On a PC with 2 cores and 4 threads, the main run took about 8 minutes and the quarters about 2. `assiut-landcover run --help` lists the settings, including the block size and the number of trees.

`fetch` reads only the study window from cloud-optimised GeoTIFFs. The download is about 36 MB and takes about 55 MB on disk. No imagery is stored in this repository.

## Method

- **Imagery:** one cloud-free Sentinel-2 L2A scene, `S2A_T36RUR_20210811T083527_L2A` (11 August 2021). Six bands (B02, B03, B04, B08, B11, B12) are converted to surface reflectance with the scale and offset given in the scene metadata, and four indices are added (NDVI, NDWI, MNDWI, NDBI). B11 and B12 are resampled from 20 m to 10 m.
- **Terrain:** elevation, slope, the north and east components of the slope direction, local relief and height relative to the surroundings, from the Copernicus 30 m DEM.
- **Labels:** WorldCover classes. Classes below 1% of the area are left out, because they give too few test pixels for a stable score.
- **Model:** a Random Forest with balanced class weights.
- **Random split:** single pixels are shuffled into folds, so training pixels surround every test pixel.
- **Block split:** whole 2.56 km blocks are held out, with new folds in every repeat. The harder version holds out one 10 km quarter at a time. Both splits use the same sampled pixels and the same number of folds.
- **Coordinates control:** the same model with easting and northing instead of terrain. It measures how much a score can gain from location alone.
- **Intervals:** a bootstrap over blocks, not over pixels, because neighbouring pixels are not independent. The differences are paired: both sides use the same bootstrap draws.
- **Macro F1** is the main score. It gives every class the same weight, so the small classes count as much as cropland.

## Limits

- WorldCover has its own errors, and the model learns them. A disagreement on the map can be a mistake in either one. Field or photo-interpreted points would be needed to tell.
- WorldCover was produced from Sentinel-1 and Sentinel-2 with the [Copernicus DEM as an auxiliary input](https://ceos.org/gst/worldcover.html). Model and reference therefore share sources, which can raise the agreement and can favour the terrain features.
- One summer scene shows one crop stage. Several dates would separate crops, trees and bare fields better.
- The blocks and quarters come from one area. They test nearby unseen places, not another governorate or another year.
- Neighbouring blocks are alike (see Moran's I under the tables), and the bootstrap treats them as independent. The intervals are probably too narrow.
- The bootstrap covers the choice of blocks. It does not cover the choice of scene, block size or model settings, which were not tuned.
- The DEM is a surface model, so buildings and trees are part of the elevation.

This is a sample on open data. The numbers are not results from a thesis or from client work.

## Data and licences

| Data | Source | Terms |
|---|---|---|
| Sentinel-2 L2A, Collection 1 | [Earth Search](https://earth-search.aws.element84.com/v1) on AWS | [Copernicus Sentinel data terms](https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice): free, full and open |
| Copernicus DEM GLO-30 | [AWS Open Data](https://registry.opendata.aws/copernicus-dem/) | [Copernicus DEM licence](https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/DEM/resources/license/License-COPDEM-30.pdf), free of charge |
| ESA WorldCover 10 m 2021 v200 | [AWS Open Data](https://registry.opendata.aws/esa-worldcover-vito/), [doi:10.5281/zenodo.7254221](https://doi.org/10.5281/zenodo.7254221) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

Attribution:

- Contains modified Copernicus Sentinel data (2021).
- © ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes made here: cropped to the study area, reprojected to UTM zone 36N at 10 m, and classes below 1% of the area removed.
- Produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved. The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM-30.

The code is under the [MIT licence](LICENSE). The map in `results/` is derived from WorldCover and keeps its CC BY 4.0 attribution.

## Author

Khaled Mohammed. MSc in GIS, BSc in Geophysics.
