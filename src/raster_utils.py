#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Feb 13 14:32:26 2025

@author: ericlevenson
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
raster_utils.py

Utility functions for raster processing
"""

from pathlib import Path
import logging
from typing import Union, Tuple
import xarray as xr
import numpy as np
import geopandas as gpd
from shapely.geometry import box
from tqdm import tqdm

logger = logging.getLogger(__name__)

def get_raster_extent(raster_dir: Union[str, Path]) -> Tuple[float, float, float, float]:
    """
    Calculate the overall extent of all rasters in a directory.
    
    Args:
        raster_dir (Union[str, Path]): Directory containing SWOT raster files
        
    Returns:
        Tuple[float, float, float, float]: (minx, miny, maxx, maxy) in geographic coordinates
    """
    raster_dir = Path(raster_dir)
    raster_files = list(raster_dir.glob('*.nc'))
    logger.info(f"Calculating extent from {len(raster_files)} raster files")
    
    all_bounds_geo = []
    
    for raster_file in tqdm(raster_files, desc="Processing rasters for extent"):
        try:
            # Load raster
            ds = xr.open_dataset(raster_file, engine='h5netcdf')
            
            # Get UTM bounds
            x_min, x_max = float(ds.x.min()), float(ds.x.max())
            y_min, y_max = float(ds.y.min()), float(ds.y.max())
            utm_bounds = (x_min, y_min, x_max, y_max)
            
            # Get CRS from raster
            if 'crs_wkt' in ds.crs.attrs:
                wkt = ds.crs.attrs['crs_wkt']
                # Extract the last AUTHORITY EPSG number
                import re
                epsg_match = re.search(r'AUTHORITY\["EPSG","(\d+)"\]\]$', wkt)
                if epsg_match:
                    crs = f"EPSG:{epsg_match.group(1)}"
                else:
                    raise ValueError("Could not extract EPSG from WKT")
            elif ds.crs.attrs.get("epsg_code"):
                crs = f"EPSG:{ds.crs.attrs['epsg_code']}"
            else:
                raise ValueError("Could not determine raster CRS")
            
            # Create GeoDataFrame for bounds using raster's CRS
            bbox_utm = gpd.GeoDataFrame(
                geometry=[box(*utm_bounds)],
                crs=crs
            )
            
            # Transform to geographic coordinates
            bbox_geo = bbox_utm.to_crs("EPSG:4326")
            geo_bounds = bbox_geo.total_bounds
            all_bounds_geo.append(geo_bounds)
            
        except Exception as e:
            logger.warning(f"Error processing {raster_file}: {str(e)}")
            continue
    
    if not all_bounds_geo:
        raise ValueError("No valid raster bounds found")
    
    # Calculate overall extent
    all_bounds_geo = np.array(all_bounds_geo)
    overall_bounds = (
        all_bounds_geo[:, 0].min(),  # min longitude
        all_bounds_geo[:, 1].min(),  # min latitude
        all_bounds_geo[:, 2].max(),  # max longitude
        all_bounds_geo[:, 3].max()   # max latitude
    )
    
    logger.info(f"Overall raster extent: {overall_bounds}")
    return overall_bounds