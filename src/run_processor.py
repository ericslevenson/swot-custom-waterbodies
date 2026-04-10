#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script to run the SWOT processor (raster or PIXC) using configuration file with seasonal filtering
"""

import sys
from pathlib import Path
import logging
import geopandas as gpd
import pandas as pd
from typing import List

# Add parent directory to Python path for imports
project_root = Path(__file__).parent.parent.parent

# Add project root to path so Python can find the modules
sys.path.append(str(project_root))

# Import from packages
from data_processing.custom_waterbodies.pixc_processor import process_pixc_directory
from data_acquisition.swot_downloader import SWOTDownloader
from core.config_pixelcloud_processor import Config  # Adjust if your config module name is different

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    # Load configuration
    config_path = project_root / 'core' / 'config_pixelcloud_processor.yaml'  # Adjust path if needed
    config = Config(str(config_path))
    
    # Which data product to process?
    data_product = config.data_product 
    logger.info(f'Data product: {data_product}')
    
    # Get paths from config - swot_dir is used for both raster and PIXC data
    data_dir = config.swot_dir
    
    if data_product == "SWOT_L2_HR_RASTER_2.0":
        logger.info(f"Processing raster data from: {data_dir}")
    elif data_product == "SWOT_L2_HR_PIXC_2.0":
        logger.info(f"Processing pixel cloud data from: {data_dir}")
    else:
        logger.error(f"Unsupported data product: {data_product}")
        return
    
    shapefile = config.vector_file
    output_dir = config.output_dir
    
    # Find or download the data
    if config.is_data_predownloaded:
        # Verify paths exist
        if not data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {data_dir}")
        if not shapefile.exists():
            raise FileNotFoundError(f"Vector file not found: {shapefile}")
        logger.info(f"Using pre-downloaded data from {data_dir}")
    else:
        logger.info('Downloading data from earthaccess')
        
        # Create the SWOTDownloader with seasonal filtering
        downloader = SWOTDownloader(
            data_product=data_product,
            resolution="100M" if data_product == "SWOT_L2_HR_RASTER_2.0" else None,
            temporal_config=config.temporal_config,
            output_dir=data_dir
        )
        
        # Download data with seasonal filtering
        downloaded_files = downloader.download_from_shapefile(shapefile)
        
        if not downloaded_files:
            logger.warning("No files were downloaded. Check your temporal configuration and try again.")
            return
    
    # Create output directory if it doesn't exist
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load vector data
    logger.info(f"Loading vector data from {shapefile}")
    vectors = gpd.read_file(shapefile)
    
    # Get processing parameters from config
    id_field = config.id_field
    
    # Only process time series if enabled
    if not config.produce_TS:
        logger.info('Produce time series is set to false, skipping processing.')
        return
    
    # Branch based on data product type
    if data_product == "SWOT_L2_HR_RASTER_2.0":
        # Process raster data
        variables = config.variables
        stats = config.stats
        clip_vectors = config.clip_vectors
        quality_settings = config.quality_settings
        
        logger.info("Processing SWOT raster data...")
        try:
            # Import the raster processor here if needed
            from data_processing.custom_waterbodies.raster_processor import process_raster_directory
            
            process_raster_directory(
                swot_dir=data_dir,
                vectors=vectors,
                output_dir=output_dir,
                id_field=id_field,
                variables=variables,
                stats=stats,
                clip_vectors=clip_vectors,
                quality_settings=quality_settings
            )
            logger.info(f"Raster processing complete. Results written to {output_dir}")
        except Exception as e:
            logger.error(f"Error during raster processing: {str(e)}")
            raise
            
    elif data_product == "SWOT_L2_HR_PIXC_2.0":
        # Process pixel cloud data
        logger.info("Processing SWOT pixel cloud data...")
        
        # Get PIXC-specific settings from config
        pixc_settings = getattr(config, 'pixc_settings', {})
        feature_ids = pixc_settings.get('feature_ids', [])
        include_dark_water = pixc_settings.get('include_dark_water', False)
        remove_outliers = pixc_settings.get('remove_outliers', True)
        elevation_min = pixc_settings.get('elevation_min')
        elevation_max = pixc_settings.get('elevation_max')
        
        try:
            process_pixc_directory(
                pixc_dir=data_dir,
                shapefile_path=shapefile,
                output_dir=output_dir,
                feature_id_field=id_field,
                feature_ids=feature_ids,
                elev_min=elevation_min,
                elev_max=elevation_max,
                include_dark_water=include_dark_water,
                remove_outliers=remove_outliers
            )
            logger.info(f"Pixel cloud processing complete. Results written to {output_dir}")
        except Exception as e:
            logger.error(f"Error during pixel cloud processing: {str(e)}")
            raise


if __name__ == "__main__":
    main()