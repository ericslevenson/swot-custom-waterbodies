# src/data_processing/raster_processor.py

import xarray as xr
import numpy as np
import geopandas as gpd
import rasterio
from rasterio import features
from typing import Dict, Optional, Union, List, Tuple
import pandas as pd
from pathlib import Path
import logging
from dataclasses import dataclass
from tqdm import tqdm
from src.raster_utils import get_raster_extent

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class QualityFlags:
    """Data class to store quality thresholds for SWOT data."""
    water_area_qual: int = 2
    wse_qual: int = 2
    water_area_min: float = 0
    water_area_max: float = 10000  # Cap at 10000
    cross_track_min: float = -13000
    cross_track_max: float = 13000
    min_water_area: float = 100 # Minimum water_area value to include pixel in WSE calculation
    #min_coverage: float = 0.0    # Minimum coverage required to record zonal stats
    min_valid_pixels: int = 1   # Minimum number of valid pixels required

class RasterProcessor:
    def __init__(
        self, 
        raster_path: Union[str, Path],
        quality_flags: Optional[QualityFlags] = None
    ):
        self.raster_path = Path(raster_path)
        self.quality_flags = quality_flags or QualityFlags()
        self.raster: Optional[xr.Dataset] = None
        self.masked_raster: Optional[xr.Dataset] = None
        self.crs = None  # Will store the CRS from the raster
    
    def load_raster(self) -> xr.Dataset:
        """Load the raster file and store its CRS."""
        try:
            logger.info(f"Loading raster from {self.raster_path}")
            self.raster = xr.open_mfdataset(
                self.raster_path, 
                engine='h5netcdf'
            )
            # Extract CRS from raster
            if 'crs_wkt' in self.raster.crs.attrs:
                wkt = self.raster.crs.attrs['crs_wkt']
                # Extract the last AUTHORITY EPSG number
                import re
                epsg_match = re.search(r'AUTHORITY\["EPSG","(\d+)"\]\]$', wkt)
                if epsg_match:
                    self.crs = f"EPSG:{epsg_match.group(1)}"
                else:
                    raise ValueError("Could not extract EPSG from WKT")
            elif self.raster.crs.attrs.get("epsg_code"):
                self.crs = f"EPSG:{self.raster.crs.attrs['epsg_code']}"
            else:
                raise ValueError("Could not determine raster CRS")
            
            logger.info(f"Raster CRS determined as: {self.crs}")
            return self.raster
        except Exception as e:
            logger.error(f"Error loading raster: {str(e)}")
            raise
    
    def get_numeric_variables(self) -> List[str]:
        """Get list of numeric variables in the dataset."""
        if self.raster is None:
            raise ValueError("Raster not loaded. Call load_raster() first.")
            
        return [
            var for var in self.raster.data_vars 
            if self.raster[var].dtype.kind in ['i', 'f']
        ]
    
    def apply_quality_masks(self) -> xr.Dataset:
        """
        Apply quality masks based on configured thresholds.
        
        Returns:
            xr.Dataset: Masked raster dataset
        """
        if self.raster is None:
            raise ValueError("Raster not loaded. Call load_raster() first.")
        
        logger.info("Applying quality masks to raster data")
        numeric_vars = self.get_numeric_variables()
        masked = self.raster.copy()
        
        # Apply quality flags first
        masked[numeric_vars] = self.raster[numeric_vars].where(
            self.raster.water_area_qual < self.quality_flags.water_area_qual
        )
        masked[numeric_vars] = masked[numeric_vars].where(
            self.raster.wse_qual < self.quality_flags.wse_qual
        )
        
        # Cap water_area at 10000
        masked['water_area'] = xr.where(
            masked.water_area > self.quality_flags.water_area_max,
            self.quality_flags.water_area_max,
            masked.water_area
        )
        
        # Apply remaining range constraints
        masked[numeric_vars] = masked[numeric_vars].where(
            (masked.water_area >= self.quality_flags.water_area_min)
        )
        
        # Apply cross-track constraints
        masked[numeric_vars] = masked[numeric_vars].where(
            (masked.cross_track <= self.quality_flags.cross_track_min) | 
            (masked.cross_track >= self.quality_flags.cross_track_max)
        )
        
        self.masked_raster = masked
        return masked
    
    def calculate_zonal_stats(
        self,
        vectors: gpd.GeoDataFrame,
        stats: List[str] = ['mean', 'sum', 'count'],
        variables: Optional[List[str]] = None,
        id_field: str = None,  # Add id_field parameter
        debug: bool = False
    ) -> pd.DataFrame:
        """Calculate zonal statistics with improved bounds handling and ID field support."""
        if self.masked_raster is None:
            raise ValueError("Masked raster not created. Call apply_quality_masks() first.")
        
        if id_field is not None and id_field not in vectors.columns:
            raise ValueError(f"ID field '{id_field}' not found in vectors DataFrame")
        
        logger.info("Calculating zonal statistics")
        
        # Get raster bounds
        raster_bounds = (
            float(self.masked_raster.x.min()),
            float(self.masked_raster.y.min()),
            float(self.masked_raster.x.max()),
            float(self.masked_raster.y.max())
        )
        
        if debug:
            logger.info(f"Raster bounds: {raster_bounds}")
        
        # Determine variables to process
        if variables is None:
            variables = self.get_numeric_variables()
        
        required_vars = ['water_area_qual', 'wse_qual', 'cross_track', 'water_area']
        processing_vars = list(set(variables + required_vars))
        
        results = []
        ###look here##
        ## IS THERE A WAY TO PRE-FILTER VECTORS BASED ON RASTER_BOUNDS WITHOUT ITERATING THROUGH EACH ONE INDIVIDUALLY
        ## answer this question##
        for idx, row in vectors.iterrows():
            try:
                # Get feature ID from id_field if provided, otherwise use index
                feature_id = str(row[id_field]) if id_field else idx
                if debug:
                    logger.info(f"\nProcessing feature {feature_id}")
                    logger.info(f"Geometry type: {row.geometry.geom_type}")
                # Get feature bounds
                minx, miny, maxx, maxy = row.geometry.bounds
                
                # Check if feature intersects raster bounds
                if (minx > raster_bounds[2] or maxx < raster_bounds[0] or
                    miny > raster_bounds[3] or maxy < raster_bounds[1]):
                    if debug:
                        logger.info(f"Feature {feature_id} outside raster bounds")
                    continue
                
                # Clip bounds to raster extent
                minx = max(minx, raster_bounds[0])
                maxx = min(maxx, raster_bounds[2])
                miny = max(miny, raster_bounds[1])
                maxy = min(maxy, raster_bounds[3])
                
                # Buffer the bounds slightly to ensure we catch edge pixels
                buffer_size = abs(self.masked_raster.x[1] - self.masked_raster.x[0]) * 0.1
                minx -= buffer_size
                maxx += buffer_size
                miny -= buffer_size
                maxy += buffer_size
                
                # Clip raster using array indices
                clipped = self.masked_raster.sel(
                    x=slice(minx, maxx),
                    y=slice(miny, maxy)
                )
                
                if debug:
                    logger.info(f"Clipped dimensions: {dict(clipped.dims)}")
                    logger.info(f"Clipped x range: {float(clipped.x.min().values)} to {float(clipped.x.max().values)}")
                    logger.info(f"Clipped y range: {float(clipped.y.min().values)} to {float(clipped.y.max().values)}")
                
                if clipped.sizes['x'] == 0 or clipped.sizes['y'] == 0:
                    if debug:
                        logger.warning(f"No data within bounds for feature {idx}")
                    continue
                
                # Create mask for the feature
                mask = rasterio.features.geometry_mask(
                    [row.geometry],
                    out_shape=(len(clipped.y), len(clipped.x)),
                    transform=clipped.rio.transform(),
                    invert=True
                )
                
                # Calculate statistics
                feature_stats = {'feature_id': feature_id}  # Use the proper feature ID
                for var in variables:
                    if var in clipped:
                        var_data = clipped[var].where(mask)
                        valid_pixels = int(np.sum(~np.isnan(var_data)).compute())
                        
                        if var == 'wse':
                            water_area_mask = clipped['water_area'] > self.quality_flags.min_water_area
                            var_data = var_data.where(water_area_mask)
                            valid_pixels = int(np.sum(~np.isnan(var_data)).compute())
                        
                        if valid_pixels < self.quality_flags.min_valid_pixels:
                            if debug:
                                logger.info(f"Valid pixels {valid_pixels} below minimum {self.quality_flags.min_valid_pixels}")
                            continue
                        
                        for stat in stats:
                            if stat == 'mean':
                                value = float(var_data.mean().values)
                            elif stat == 'sum':
                                value = float(var_data.sum().values)
                            elif stat == 'count':
                                value = valid_pixels
                            
                            feature_stats[f"{var}_{stat}"] = value
                            
                            if debug:
                                logger.info(f"Variable {var} {stat}: {value}")
                
                if feature_stats:
                    results.append(feature_stats)
                
            except Exception as e:
                logger.warning(f"Error processing feature {feature_id}: {str(e)}")
                if debug:
                    logger.exception("Detailed error information:")
                continue
        
        return pd.DataFrame(results) if results else pd.DataFrame()
    
def process_raster_directory(
    swot_dir: Path,
    vectors: gpd.GeoDataFrame,
    output_dir: Path,
    id_field: str,
    variables: List[str],
    stats: List[str],
    clip_vectors: bool = True,
    quality_settings: dict = None
) -> None:
    """Process rasters with vector clipping and improved coordinate handling."""
    # Convert vectors to string IDs early
    vectors = vectors.copy()
    vectors[id_field] = vectors[id_field].astype(str)
    
    logger.info(f"Starting processing with {len(vectors)} input features")
    
    # Clip vectors to raster extent if requested
    if clip_vectors:
        try:
            logger.info("Calculating overall raster extent...")
            extent = get_raster_extent(swot_dir)
            
            logger.info("Clipping vectors to raster extent...")
            vectors = clip_vectors_to_extent(vectors, extent)
            logger.info(f"Retained {len(vectors)} features after clipping to raster extent")
            
            if len(vectors) == 0:
                raise ValueError("No features remain after clipping to raster extent")
                
        except Exception as e:
            logger.error(f"Error during vector clipping: {str(e)}")
            raise
    
    # Initialize results dictionary
    results_dict = {str(id_val): [] for id_val in vectors[id_field].unique()}
    
    # Process each raster file
    raster_files = list(swot_dir.glob('*.nc'))
    logger.info(f"Processing {len(raster_files)} raster files")
    
    # Create QualityFlags from settings if provided
    quality_flags = None
    if quality_settings:
        quality_flags = QualityFlags(**quality_settings)
    
    for raster_file in tqdm(raster_files, desc="Processing rasters"):
        try:
            # Initialize processor
            processor = RasterProcessor(raster_file, quality_flags=quality_flags)
            processor.load_raster()
            
            # Convert vectors to raster CRS
            vectors_projected = vectors.to_crs(processor.crs)
            
            # Apply quality masks
            processor.apply_quality_masks()
            
            # Get date from filename
            date = extract_date_from_filename(raster_file.name)
            if not date:
                logger.warning(f"Could not extract date from {raster_file.name}")
                continue
            
            # Calculate statistics with id_field
            stats_df = processor.calculate_zonal_stats(
                vectors=vectors_projected,
                stats=stats,
                variables=variables,
                id_field=id_field,
                debug=True
            )
            
            if stats_df is not None and not stats_df.empty:
                # Add date and raster filename
                stats_df['date'] = date
                stats_df['raster_file'] = raster_file.name
                
                # Add results to dictionary using feature_id
                for _, row in stats_df.iterrows():
                    feature_id = row['feature_id']
                    if feature_id in results_dict:
                        results_dict[feature_id].append(row.to_dict())
                    else:
                        logger.warning(f"Feature ID {feature_id} not found in results dictionary")
            
        except Exception as e:
            logger.warning(f"Error processing {raster_file}: {str(e)}")
            continue
    
    # Save results
    save_results(results_dict, output_dir)

def extract_date_from_filename(filename: str) -> str:
    """Extract date from SWOT raster filename."""
    import re
    date_match = re.search(r'(\d{8})T\d{6}', filename)
    return date_match.group(1) if date_match else None

def save_results(results_dict: dict, output_dir: Path) -> None:
    """Save results for each feature to CSV files with verification."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    saved_count = 0
    for feature_id, results in results_dict.items():
        if results:  # Only save if there are results
            try:
                df = pd.DataFrame(results)
                output_file = output_dir / f'feature_{feature_id}_stats.csv'
                df.to_csv(output_file, index=False)
                
                # Verify file was created and contains data
                if output_file.exists() and output_file.stat().st_size > 0:
                    saved_count += 1
                    logger.info(f"Saved results for feature {feature_id} to {output_file}")
                else:
                    logger.error(f"Failed to save results for feature {feature_id}")
            except Exception as e:
                logger.error(f"Error saving results for feature {feature_id}: {str(e)}")
    
    logger.info(f"Successfully saved results for {saved_count} features to {output_dir}")
    
    # If no results were saved, raise an error
    if saved_count == 0:
        raise RuntimeError("No results were saved. Check the processing pipeline and data.")

def clip_vectors_to_extent(
    vectors: gpd.GeoDataFrame,
    extent: tuple
) -> gpd.GeoDataFrame:
    """Clip vectors to raster extent."""
    from shapely.geometry import box
    bounds_geom = box(*extent)
    bounds_gdf = gpd.GeoDataFrame(geometry=[bounds_geom], crs="EPSG:4326")
    
    if vectors.crs != bounds_gdf.crs:
        vectors = vectors.to_crs(bounds_gdf.crs)
    
    return vectors[vectors.intersects(bounds_geom)]
