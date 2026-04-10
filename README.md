# SWOT Custom Waterbody Processor

Process SWOT satellite data (Pixel Cloud or Raster products) for user-defined waterbodies. Given a shapefile of waterbody polygons, this tool extracts time series of water surface elevation, water area, and backscatter (sig0) with uncertainty estimates.

## Features

- **Pixel Cloud (PIXC) processing**: Extracts individual pixels within custom waterbody polygons, applies classification filtering, tide corrections, outlier removal, and computes uncertainty-aware aggregations using JPL algorithms (Williams, 2018).
- **Raster processing**: (Not Maintained) Computes zonal statistics (mean, sum, count) of SWOT raster variables (WSE, water area) within waterbody polygons with quality flag filtering.
- **Automatic data download**: Optionally downloads SWOT data via NASA Earthdata using `earthaccess`, with temporal and spatial filtering based on your shapefile extent.
- **Time series output**: Produces per-feature CSV time series and plots.

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. NASA Earthdata authentication

If downloading data (rather than using pre-downloaded files), you need NASA Earthdata credentials. Run once:

```bash
python -c "import earthaccess; earthaccess.login(persist=True)"
```

### 3. Configure

Edit `config.yaml` to set:

- **paths**:
  - `swot_dir`: Directory containing SWOT `.nc` files (or where earthaccess will download them)
  - `vector_file`: Path to your waterbody shapefile
  - `output_dir`: Where results (CSVs, plots) will be saved
- **processing.data_product**: Choose `SWOT_L2_HR_PIXC_2.0` for pixel clouds or `SWOT_L2_HR_RASTER_2.0` for rasters.
- **processing.is_data_predownloaded**: Set `true` if you already have the data, `false` to download via earthaccess.
- **processing.temporal_range**: Start/end dates and optionally excluded months (for downloads only).
- **processing.pixc_settings**:
  - `feature_ids`: List of feature IDs to process (empty means all)
  - `include_dark_water`: Whether to include dark water pixels (classification class 5)
  - `remove_outliers`: Whether to remove elevation outliers using 1.5*IQR method
  - `elevation_min`/`elevation_max`: Optional elevation bounds (meters)
- **processing.quality**: Raster-specific quality thresholds (not maintained).

### 4. Prepare your shapefile

Your shapefile should contain polygon features for each waterbody you want to process. It must have an ID field (configured as `id_field` in the config) to identify each feature.

## Usage

Run from the repository root:

```bash
python src/run_processor.py
```

## Inputs

| Input | Description |
|-------|-------------|
| Shapefile (`.shp`) | Polygons defining waterbody boundaries, with an ID field |
| SWOT PIXC files (`.nc`) | L2 HR Pixel Cloud products (HDF5 with `pixel_cloud` group) |
| SWOT Raster files (`.nc`) | L2 HR Raster products (gridded NetCDF) |

Only one of PIXC or Raster is needed, depending on the `data_product` setting.

## Outputs

### PIXC mode
Per-feature CSV (`pixc_feature_{id}_timeseries.csv`) with columns including:
- `observation_date`
- `elevation_m`, `elevation_std_m`, `elevation_uncert_multilook_m`
- `area_m2`, `area_uncertainty_m2`, `area_uncertainty_percent`
- `sig0_db`, `sig0_std_db`, `sig0_uncertainty_db`
- `cross_track_mean_m`, pixel counts, class distribution
- Time series plot (elevation vs. time with error bars)

### Raster mode
Per-feature CSV (`feature_{id}_stats.csv`) with columns including:
- `date`
- Zonal statistics for each variable (e.g., `wse_mean`, `water_area_sum`, `water_area_count`)

## Project structure

```
config.yaml                      # Processing configuration
requirements.txt                 # Python dependencies
src/
    __init__.py
    run_processor.py             # Entry point
    config_pixelcloud_processor.py  # Config parser
    constants.py                 # SWOT pixel classification constants
    pixc_processor.py            # Pixel cloud processing
    aggregate.py                 # Height/area/sig0 aggregation with uncertainties (JPL)
    raster_processor.py          # Raster zonal statistics
    raster_utils.py              # Raster utility functions
    swot_downloader.py           # Earthaccess data download
```

## References

- Height and area aggregation algorithms from: Williams, B. (2018). "SWOT Hydrology Height and Area Uncertainty Estimation," JPL Memo.
- Aggregation code adapted from [JPL SWOTRiver](https://github.com/SWOTAlgorithms/RiverObs) (Brent Williams, Caltech/JPL).
