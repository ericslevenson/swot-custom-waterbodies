#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SWOT data downloader module with seasonal filtering capabilities.
Downloads SWOT rasters or PIXC data based on a shapefile using the earthaccess API.
"""
import sys
import logging
from pathlib import Path
import geopandas as gpd
import earthaccess
from datetime import datetime, timedelta
from typing import Union, Tuple, Optional, List, Dict
import pandas as pd

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))
from core.config_pixelcloud_processor import Config

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SWOTDownloader:
    """Class to handle downloading SWOT data products via earthaccess with seasonal filtering."""
    
    def __init__(
        self,
        data_product: str = "SWOT_L2_HR_PIXC_2.0",
        resolution: str = "100M",
        temporal_config: Dict = None,
        output_dir: Union[str, Path] = None
    ):
        """
        Initialize the SWOT downloader with seasonal filtering.
        
        Args:
            data_product: SWOT data product name (SWOT_L2_HR_RASTER_2.0 or SWOT_L2_HR_PIXC_2.0)
            resolution: Resolution for raster products (e.g., "100M")
            temporal_config: Dictionary with temporal filtering settings:
                - 'start_date': Global start date (YYYY-MM-DD)
                - 'end_date': Global end date (YYYY-MM-DD)
                - 'excluded_months': List of months to exclude (1-12)
            output_dir: Directory to save downloaded files
        """
        self.data_product = data_product
        self.resolution = resolution
        
        # Set default temporal config if not provided
        if temporal_config is None:
            # Default to past year with no excluded months
            end_date = datetime.now().strftime('%Y-%m-%d')
            start_date = datetime.now().replace(year=datetime.now().year - 1).strftime('%Y-%m-%d')
            self.temporal_config = {
                'start_date': start_date,
                'end_date': end_date,
                'excluded_months': []
            }
        else:
            self.temporal_config = temporal_config
            
        self.output_dir = Path(output_dir) if output_dir else None
        self.auth = None
    
    def login(self) -> bool:
        """
        Login to earthaccess.
        
        Returns:
            bool: True if login successful, False otherwise
        """
        try:
            logger.info("Logging in to earthaccess...")
            self.auth = earthaccess.login()
            return self.auth is not None
        except Exception as e:
            logger.error(f"Error logging in to earthaccess: {str(e)}")
            return False
    
    def generate_date_ranges(self) -> List[Tuple[str, str]]:
        """
        Generate a list of date ranges excluding specified months.
        
        Returns:
            List of (start_date, end_date) tuples formatted as 'YYYY-MM-DD HH:MM:SS'
        """
        config = self.temporal_config
        start_str = config['start_date']
        end_str = config['end_date']
        excluded_months = config.get('excluded_months', [])
        
        # Parse dates
        start_date = datetime.strptime(start_str, '%Y-%m-%d')
        end_date = datetime.strptime(end_str, '%Y-%m-%d')
        
        # If no months are excluded, return the full range
        if not excluded_months:
            return [(f"{start_str} 00:00:00", f"{end_str} 23:59:59")]
        
        # Generate all dates in the range
        all_dates = pd.date_range(start=start_date, end=end_date, freq='D')
        
        # Filter out excluded months
        valid_dates = [d for d in all_dates if d.month not in excluded_months]
        
        if not valid_dates:
            logger.warning("No valid dates after applying month exclusions")
            return []
        
        # Group consecutive dates into ranges
        date_ranges = []
        range_start = valid_dates[0]
        prev_date = valid_dates[0]
        
        for curr_date in valid_dates[1:]:
            # Check if dates are consecutive
            if (curr_date - prev_date).days > 1:
                # Add the completed range
                date_ranges.append((
                    f"{range_start.strftime('%Y-%m-%d')} 00:00:00",
                    f"{prev_date.strftime('%Y-%m-%d')} 23:59:59"
                ))
                # Start a new range
                range_start = curr_date
            
            prev_date = curr_date
        
        # Add the final range
        date_ranges.append((
            f"{range_start.strftime('%Y-%m-%d')} 00:00:00",
            f"{prev_date.strftime('%Y-%m-%d')} 23:59:59"
        ))
        
        # Log the generated date ranges
        logger.info(f"Generated {len(date_ranges)} date ranges excluding months {excluded_months}")
        for i, (start, end) in enumerate(date_ranges):
            logger.info(f"Range {i+1}: {start} to {end}")
            
        return date_ranges
    
    def download_from_shapefile(
        self,
        shapefile_path: Union[str, Path],
        output_dir: Optional[Union[str, Path]] = None,
        max_items: int = 500,
        filter_str: Optional[str] = None
    ) -> List[Path]:
        """
        Search and download SWOT data based on a shapefile's bounding box and seasonal filtering.
        
        Args:
            shapefile_path: Path to shapefile defining area of interest
            output_dir: Directory to save downloaded files (overrides instance output_dir)
            max_items: Maximum number of items to download per date range
            filter_str: Additional filter string for granule names (e.g., "*100M*")
            
        Returns:
            List of paths to downloaded files
        """
        # Login if not already done
        if self.auth is None:
            if not self.login():
                return []
        
        # Use provided output_dir if specified, otherwise use instance output_dir
        save_dir = Path(output_dir) if output_dir else self.output_dir
        if save_dir is None:
            raise ValueError("Output directory must be specified either in the constructor or method call")
        
        # Create output directory if it doesn't exist
        save_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            # Read shapefile and get bounding box
            logger.info(f"Reading shapefile from {shapefile_path}")
            shapefile = gpd.read_file(shapefile_path)
            shapefile = shapefile.to_crs(4326)  # Ensure WGS84 CRS for bounding box
            bbox = tuple(shapefile.total_bounds)  # (minx, miny, maxx, maxy)
            
            # Generate date ranges based on seasonal filtering
            date_ranges = self.generate_date_ranges()
            
            if not date_ranges:
                logger.warning("No valid date ranges generated for search")
                return []
            
            all_file_paths = []
            
            # Loop through each date range and download data
            for range_idx, temporal_range in enumerate(date_ranges):
                logger.info(f"Searching for data in range {range_idx+1}/{len(date_ranges)}: {temporal_range}")
                
                # Prepare search parameters
                search_params = {
                    'short_name': self.data_product,
                    'bounding_box': bbox,
                    'temporal': temporal_range,
                    'count': max_items
                }
                
                # Add granule filter for RASTER products if resolution is specified
                if self.data_product == "SWOT_L2_HR_RASTER_2.0" and self.resolution and not filter_str:
                    search_params['granule_name'] = f"*{self.resolution}*"
                elif filter_str:
                    search_params['granule_name'] = filter_str
                
                # Search for data
                results = earthaccess.search_data(**search_params)
                
                if not results:
                    logger.warning(f"No data found for range {temporal_range}")
                    continue
                
                logger.info(f"Found {len(results)} matching data products for range {range_idx+1}")
                
                # Download the data
                logger.info(f"Downloading data to {save_dir}")
                downloaded_files = earthaccess.download(results, save_dir)
                
                # Get list of downloaded file paths
                file_paths = [Path(file) for file in downloaded_files if file is not None]
                all_file_paths.extend(file_paths)
                
                logger.info(f"Successfully downloaded {len(file_paths)} files for range {range_idx+1}")
            
            logger.info(f"Total files downloaded across all date ranges: {len(all_file_paths)}")
            return all_file_paths
            
        except Exception as e:
            logger.error(f"Error during download: {str(e)}")
            return []

if __name__ == "__main__":
    # Example parameters
    config_path = project_root / 'core' / 'config.yaml'
    config = Config(str(config_path))
    raster_dir = config.raster_dir
    shapefile_path = config.vector_file
    
    # Example temporal config for seasonal filtering
    temporal_config = {
        'start_date': '2023-10-01',
        'end_date': '2025-03-05',
        'excluded_months': [5, 6, 7, 8, 9]  # Exclude May through September
    }
    
    downloader = SWOTDownloader(
        data_product=config.data_product,
        resolution="100M",
        temporal_config=temporal_config,
        output_dir=raster_dir
    )
    
    downloaded_files = downloader.download_from_shapefile(shapefile_path)
    print(f"Downloaded {len(downloaded_files)} files")