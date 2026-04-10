#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PIXC Processing Module for SWOT data.
Handles processing of SWOT pixel cloud data using optimized shapefile masking.
Spyder-compatible version with fixed imports
"""
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import geopandas as gpd
from shapely.geometry import Point, box
import sys
from pathlib import Path
import pandas as pd
from tqdm import tqdm
import time
import logging
import re
from rtree import index
from datetime import datetime
from typing import List, Dict, Union, Optional, Tuple

# Fix the import path to find aggregate.py in the same directory
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

# Import the aggregate functions from the same directory
from aggregate import (
    height_uncert_std, height_only, area_with_uncert, simple,
    height_with_uncerts, sig0_with_uncerts
)

# Initialize logger
logger = logging.getLogger(__name__)

def create_spatial_index(geometry):
    """
    Create an R-tree spatial index for a geometry.
    
    Args:
        geometry: A Shapely geometry object
        
    Returns:
        An R-tree spatial index
    """
    idx = index.Index()
    if geometry.geom_type == 'Polygon':
        idx.insert(0, geometry.bounds)
    elif geometry.geom_type == 'MultiPolygon':
        for i, geom in enumerate(geometry.geoms):
            idx.insert(i, geom.bounds)
    return idx

def extract_date_from_pixc_file(pixc_file: Union[str, Path]) -> str:
    """
    Extract the observation date from a PIXC filename.
    
    Args:
        pixc_file: Path to the PIXC data file
        
    Returns:
        str: Observation date (YYYYMMDD format)
    """
    date_match = re.search(r'(\d{8})T', str(pixc_file))
    return date_match.group(1) if date_match else "unknown_date"

class PIXCProcessor:
    """
    Class to handle processing of SWOT pixel cloud data.
    """
    def __init__(self, include_dark_water=False, remove_outliers=True):
        """
        Initialize the PIXC processor.
        
        Args:
            include_dark_water: Whether to include dark water pixels (class 5)
            remove_outliers: Whether to remove outliers using IQR method
        """
        self.include_dark_water = include_dark_water
        self.remove_outliers = remove_outliers
    
    def process_pixc_with_shapefile(
        self, 
        pixc_file: Union[str, Path], 
        shapefile_path: Union[str, Path], 
        feature_id: int = None,
        feature_id_field: str = 'id',
        elev_min: Optional[float] = None, 
        elev_max: Optional[float] = None,
        height_std_threshold: float = 0.25  # Added parameter for height_std threshold filtering
    ) -> Dict:
        """
        Process PIXC data using a shapefile to mask pixels to a single feature.
        Optimized version with improved filtering order and spatial indexing.
        
        Args:
            pixc_file: Path to the PIXC data file
            shapefile_path: Path to the shapefile containing features
            feature_id: ID of the feature to use from the shapefile
            feature_id_field: Field name containing feature IDs
            elev_min: Minimum elevation in meters (optional)
            elev_max: Maximum elevation in meters (optional)
            height_std_threshold: Threshold for filtering pixels with high height uncertainty
            
        Returns:
            dict: Dictionary containing processing results
        """
        start_time = time.time()
        logger.info(f"Processing PIXC file: {pixc_file}")
        logger.info(f"Using shapefile: {shapefile_path}")
        
        # Open the pixel cloud dataset
        logger.info("Loading PIXC data...")
        ds_PIXC = xr.open_dataset(pixc_file, group='pixel_cloud', engine='h5netcdf')
        
        # Load the shapefile
        logger.info("Loading shapefile...")
        gdf = gpd.read_file(shapefile_path)
        
        if len(gdf) == 0:
            raise ValueError("Shapefile contains no features")
        
        logger.info(f"Shapefile contains {len(gdf)} features")
        
        # Select the specified feature by ID or index
        # First check if feature_id is provided
        if feature_id is not None:
            if feature_id_field in gdf.columns:
                # Find rows with matching id
                feature_rows = gdf[gdf[feature_id_field] == feature_id]
                if len(feature_rows) == 0:
                    logger.warning(f"No feature with ID {feature_id} found, using index {feature_id} instead")
                    if feature_id < len(gdf):
                        feature = gdf.iloc[feature_id]
                    else:
                        raise ValueError(f"Feature index {feature_id} out of range (max: {len(gdf)-1})")
                else:
                    feature = feature_rows.iloc[0]
            else:
                # No 'id' column, use feature_id as index
                logger.warning(f"No '{feature_id_field}' column in shapefile, using index {feature_id}")
                if feature_id < len(gdf):
                    feature = gdf.iloc[feature_id]
                else:
                    raise ValueError(f"Feature index {feature_id} out of range (max: {len(gdf)-1})")
        else:
            # If no feature_id is provided, use the first feature
            logger.info(f"No feature ID provided, using first feature")
            feature = gdf.iloc[0]
            feature_id = feature.get(feature_id_field, 0)
        
        feature_geom = feature.geometry
        display_id = feature.get(feature_id_field, feature_id)
        logger.info(f"Selected feature ID: {display_id}")
        logger.info(f"Feature geometry type: {feature_geom.geom_type}")
        
        # Initialize results dictionary early
        results = {
            "feature_id": display_id,
            "observation_date": extract_date_from_pixc_file(pixc_file),
            "num_pixels_total": 0,
            "num_pixels_good": 0,
            "processing_time_seconds": 0
        }
        
        # Convert feature CRS to match pixel cloud if needed
        pixc_crs = "EPSG:4326"  # PIXC data is in WGS84 lat/lon
        if gdf.crs != pixc_crs:
            logger.info(f"Converting shapefile from {gdf.crs} to {pixc_crs}")
            gdf = gdf.to_crs(pixc_crs)
            if feature_id_field in gdf.columns:
                feature_rows = gdf[gdf[feature_id_field] == feature_id]
                if len(feature_rows) > 0:
                    feature = feature_rows.iloc[0]
                else:
                    feature = gdf.iloc[feature_id]
            else:
                feature = gdf.iloc[feature_id]
            feature_geom = feature.geometry
        
        # Extract basic data from PIXC
        lats = ds_PIXC.latitude.values
        lons = ds_PIXC.longitude.values
        classification = ds_PIXC.classification.values
        
        # STEP 1: Create water mask based on classification (fast operation)
        logger.info("Creating water classification mask...")
        water_mask = np.zeros(len(classification), dtype=bool)
        # Only include open water (class 4) as specified
        water_mask[classification == 4] = True
        #water_mask[(classification == 3) | 
         #          (classification == 4) | 
          #         (classification == 6) | 
           #        (classification == 7)] = True
        # Handle dark water pixels based on parameter
        if self.include_dark_water:
            water_mask[classification == 5] = True
            logger.info("Including dark water pixels (class 5)")
        else:
            logger.info("Excluding dark water pixels (class 5)")
        
        # STEP 2: Apply initial bounding box filter (fast operation)
        logger.info("Applying bounding box pre-filter...")
        # Get feature bounds with a small buffer
        bounds = feature_geom.bounds  # (minx, miny, maxx, maxy)
        buffer_size = 0.001  # About 100m buffer at the equator
        bounds_buffered = (
            bounds[0] - buffer_size,
            bounds[1] - buffer_size,
            bounds[2] + buffer_size,
            bounds[3] + buffer_size
        )
        
        # Create bounding box mask
        bbox_mask = (
            (lons >= bounds_buffered[0]) & 
            (lons <= bounds_buffered[2]) & 
            (lats >= bounds_buffered[1]) & 
            (lats <= bounds_buffered[3])
        )
        
        # STEP 3: Combine water and bbox masks to reduce points for geometry check
        combined_prefilter = water_mask & bbox_mask
        prefiltered_indices = np.where(combined_prefilter)[0]
        
        logger.info(f"Pre-filtered from {len(lats)} to {len(prefiltered_indices)} points")
        logger.info(f"- Water classification mask: {np.sum(water_mask)} pixels")
        logger.info(f"- Bounding box mask: {np.sum(bbox_mask)} pixels")
        logger.info(f"- Combined pre-filter: {np.sum(combined_prefilter)} pixels")
        
        # STEP 4: Create a spatial index for the geometry
        logger.info("Creating spatial index for geometry...")
        spatial_idx = create_spatial_index(feature_geom)
        
        # STEP 5: Perform precise geometry containment test on pre-filtered points
        logger.info("Performing geometry containment test on pre-filtered points...")
        geometry_mask = np.zeros(len(lats), dtype=bool)
        
        # Only check points that passed pre-filtering
        for idx in prefiltered_indices:
            point = Point(lons[idx], lats[idx])
            
            # Use the spatial index to quickly check if point might be in geometry
            if list(spatial_idx.intersection(point.coords[0])):
                # If the point might be in the geometry, do the precise check
                if feature_geom.contains(point):
                    geometry_mask[idx] = True
        
        # Final mask combining water classification and geometry containment
        final_mask = geometry_mask
        
        # Count pixels before filtering
        num_final_pixels = np.sum(final_mask)
        if num_final_pixels == 0:
            logger.warning(f"No pixels found within feature {display_id}")
            results["processing_time_seconds"] = time.time() - start_time
            return results
        
        # Get pre-filtered variables
        logger.info("Extracting masked variables...")
        height = ds_PIXC.height.values[final_mask]
        
        # Extract cross_track data
        cross_track = ds_PIXC.cross_track.values[final_mask]
        
        # Extract tide corrections
        logger.info("Extracting tide corrections...")
        geoid = ds_PIXC.geoid.values[final_mask]
        
        # Extract additional tide corrections if available
        solid_earth_tide = np.zeros_like(height)
        pole_tide = np.zeros_like(height)
        load_tide = np.zeros_like(height)
        
        if 'solid_earth_tide' in ds_PIXC:
            solid_earth_tide = ds_PIXC.solid_earth_tide.values[final_mask]
            logger.info(f"Applied solid earth tide correction (mean: {np.mean(solid_earth_tide):.3f} m)")
        
        if 'pole_tide' in ds_PIXC:
            pole_tide = ds_PIXC.pole_tide.values[final_mask]
            logger.info(f"Applied pole tide correction (mean: {np.mean(pole_tide):.3f} m)")
        
        if 'load_tide' in ds_PIXC:
            load_tide = ds_PIXC.load_tide.values[final_mask]
            logger.info(f"Applied load tide correction (mean: {np.mean(load_tide):.3f} m)")
        
        # Calculate fully corrected elevation
        # Elevation = height - geoid - solid_earth_tide - pole_tide - load_tide
        elevation = height - geoid - solid_earth_tide - pole_tide - load_tide
        logger.info(f"Calculated fully corrected elevation with all tide corrections")
        
        # Extract other necessary variables
        klass = ds_PIXC.classification.values[final_mask]
        pixel_area = ds_PIXC.pixel_area.values[final_mask]
        water_frac = ds_PIXC.water_frac.values[final_mask]
        water_frac_uncert = ds_PIXC.water_frac_uncert.values[final_mask]
        darea_dheight = ds_PIXC.darea_dheight.values[final_mask]
        sig0 = ds_PIXC.sig0.values[final_mask]
        
        # Extract variables needed for height_with_uncerts
        power1 = ds_PIXC.power_plus_y.values[final_mask]
        power2 = ds_PIXC.power_minus_y.values[final_mask]
        
        # Handle complex interferogram data
        interferogram = ds_PIXC.interferogram.values[final_mask]
        if hasattr(interferogram, 'shape') and len(interferogram.shape) > 1 and interferogram.shape[1] == 2:
            # Convert [real, imag] pairs to complex numbers
            ifgram = interferogram[:, 0] + 1j * interferogram[:, 1]
        else:
            # Already complex
            ifgram = interferogram.real + 1j * interferogram.imag
        
        # Extract height sensitivity and phase noise
        dh_dphi = ds_PIXC.dheight_dphase.values[final_mask]
        dlat_dphi = ds_PIXC.dlatitude_dphase.values[final_mask]
        dlon_dphi = ds_PIXC.dlongitude_dphase.values[final_mask]
        
        # Calculate pixel-specific height standard deviation
        phase_noise_std = ds_PIXC.phase_noise_std.values[final_mask] if 'phase_noise_std' in ds_PIXC else np.ones_like(height)
        height_std = np.abs(phase_noise_std * dh_dphi)
        logger.info(f"Calculated pixel-specific height uncertainty (mean: {np.mean(height_std):.4f} m)")
        
        # Get the coordinates for the filtered points
        filtered_lats = lats[final_mask]
        filtered_lons = lons[final_mask]
        
        # Apply height_std threshold filtering
        logger.info(f"Applying height_std threshold filtering (threshold: {height_std_threshold} m)...")
        height_std_mask = height_std <= height_std_threshold
        num_height_std_filtered = np.sum(~height_std_mask)
        logger.info(f"Filtered out {num_height_std_filtered} pixels with height_std > {height_std_threshold} m")
        
        # Apply the height_std mask to all arrays
        height = height[height_std_mask]
        elevation = elevation[height_std_mask]
        klass = klass[height_std_mask]
        pixel_area = pixel_area[height_std_mask]
        water_frac = water_frac[height_std_mask]
        water_frac_uncert = water_frac_uncert[height_std_mask]
        darea_dheight = darea_dheight[height_std_mask]
        sig0 = sig0[height_std_mask]
        height_std = height_std[height_std_mask]
        power1 = power1[height_std_mask]
        power2 = power2[height_std_mask]
        ifgram = ifgram[height_std_mask]
        dh_dphi = dh_dphi[height_std_mask]
        dlat_dphi = dlat_dphi[height_std_mask]
        dlon_dphi = dlon_dphi[height_std_mask]
        filtered_lats = filtered_lats[height_std_mask]
        filtered_lons = filtered_lons[height_std_mask]
        cross_track = cross_track[height_std_mask]
        
        # Apply elevation range filtering if specified
        if elev_min is not None or elev_max is not None:
            logger.info("Applying elevation range filtering...")
            elev_mask = np.ones_like(elevation, dtype=bool)
            
            if elev_min is not None:
                elev_mask = elev_mask & (elevation >= elev_min)
                
            if elev_max is not None:
                elev_mask = elev_mask & (elevation <= elev_max)
            
            # Count filtered pixels
            num_elev_filtered = np.sum(~elev_mask)
            logger.info(f"Filtered out {num_elev_filtered} pixels outside elevation range")
            
            # Apply the elevation mask to all arrays
            height = height[elev_mask]
            elevation = elevation[elev_mask]
            klass = klass[elev_mask]
            pixel_area = pixel_area[elev_mask]
            water_frac = water_frac[elev_mask]
            water_frac_uncert = water_frac_uncert[elev_mask]
            darea_dheight = darea_dheight[elev_mask]
            sig0 = sig0[elev_mask]
            height_std = height_std[elev_mask]
            power1 = power1[elev_mask]
            power2 = power2[elev_mask]
            ifgram = ifgram[elev_mask]
            dh_dphi = dh_dphi[elev_mask]
            dlat_dphi = dlat_dphi[elev_mask]
            dlon_dphi = dlon_dphi[elev_mask]
            filtered_lats = filtered_lats[elev_mask]
            filtered_lons = filtered_lons[elev_mask]
            cross_track = cross_track[elev_mask]
        
        # Extract false detection and missed detection rates for area calculation
        Pfd = ds_PIXC.false_detection_rate.values[final_mask]
        Pmd = ds_PIXC.missed_detection_rate.values[final_mask]
        
        # Apply height_std and elevation masks to these arrays too
        if 'height_std_mask' in locals():
            Pfd = Pfd[height_std_mask]
            Pmd = Pmd[height_std_mask]
            
        if 'elev_mask' in locals():
            Pfd = Pfd[elev_mask]
            Pmd = Pmd[elev_mask]
        
        # Remove outliers if requested
        if self.remove_outliers and len(elevation) > 4:  # Need at least 5 points for IQR
            logger.info("Removing outliers using IQR method...")
            
            # For elevation
            Q1_elev = np.percentile(elevation, 25)
            Q3_elev = np.percentile(elevation, 75)
            IQR_elev = Q3_elev - Q1_elev
            elev_lower = Q1_elev - 1.5 * IQR_elev
            elev_upper = Q3_elev + 1.5 * IQR_elev
            
            # Create outlier mask
            outlier_mask = (elevation >= elev_lower) & (elevation <= elev_upper)
            num_outliers = np.sum(~outlier_mask)
            
            logger.info(f"Removed {num_outliers} elevation outliers")
            
            # Apply the outlier mask to all arrays
            height = height[outlier_mask]
            elevation = elevation[outlier_mask]
            klass = klass[outlier_mask]
            pixel_area = pixel_area[outlier_mask]
            water_frac = water_frac[outlier_mask]
            water_frac_uncert = water_frac_uncert[outlier_mask]
            darea_dheight = darea_dheight[outlier_mask]
            Pfd = Pfd[outlier_mask]
            Pmd = Pmd[outlier_mask]
            sig0 = sig0[outlier_mask]
            height_std = height_std[outlier_mask]
            power1 = power1[outlier_mask]
            power2 = power2[outlier_mask]
            ifgram = ifgram[outlier_mask]
            dh_dphi = dh_dphi[outlier_mask]
            dlat_dphi = dlat_dphi[outlier_mask]
            dlon_dphi = dlon_dphi[outlier_mask]
            filtered_lats = filtered_lats[outlier_mask]
            filtered_lons = filtered_lons[outlier_mask]
            cross_track = cross_track[outlier_mask]
        
        # Define the 'good' mask (all points that aren't NaN)
        good = ~np.isnan(elevation)
        good_indices = np.where(good)[0]
        
        num_final_pixels = len(elevation)
        num_good_pixels = np.sum(good)
        
        # Update results with pixel counts
        results["num_pixels_total"] = num_final_pixels
        results["num_pixels_good"] = num_good_pixels
        
        logger.info(f"Pixels within final mask: {np.sum(final_mask)}")
        logger.info(f"Pixels after all filtering: {num_final_pixels}")
        logger.info(f"Good pixels (non-NaN): {num_good_pixels}")
        
        # Add basic elevation statistics even if we lack enough points for full processing
        if num_good_pixels > 0:
            results["mean_elevation_m"] = np.mean(elevation[good])
            results["elevation_std_m"] = np.std(elevation[good])
            logger.info(f"Basic statistics captured: Mean elevation = {results['mean_elevation_m']:.2f}m")
            
            # Calculate cross_track statistics
            if len(cross_track[good]) > 0:
                results["cross_track_mean_m"] = np.mean(cross_track[good])
                results["cross_track_min_m"] = np.min(cross_track[good])
                results["cross_track_max_m"] = np.max(cross_track[good])
                logger.info(f"Cross-track statistics: Mean = {results['cross_track_mean_m']:.2f}m, Min = {results['cross_track_min_m']:.2f}m, Max = {results['cross_track_max_m']:.2f}m")
        
        if num_good_pixels < 5:  # Not enough for detailed statistics
            logger.warning(f"Only {num_good_pixels} good pixels, insufficient for detailed statistics")
            results["processing_time_seconds"] = time.time() - start_time
            return results  # Return early with basic results
        
        # Get parameter values needed for height_with_uncerts
        try:
            num_azimuth_looks = ds_PIXC.attrs.get('num_azimuth_looks', 1.0)
            looks_to_efflooks = ds_PIXC.attrs.get('looks_to_efflooks', 1.0)
            logger.info(f"Using num_azimuth_looks: {num_azimuth_looks}, looks_to_efflooks: {looks_to_efflooks}")
            
            # Create arrays for num_rare_looks and num_med_looks
            num_rare_looks = np.ones_like(height) * num_azimuth_looks
            num_med_looks = np.ones_like(height) * (num_azimuth_looks * looks_to_efflooks)
            
            # Calculate elevation with advanced uncertainty handling
            logger.info("Calculating elevation with height_with_uncerts...")
            try:
                elevation_out, elevation_std_out, elevation_uncert_out, lat_uncert_out, lon_uncert_out = height_with_uncerts(
                    elevation, good_indices, 
                    num_rare_looks, num_med_looks,
                    ifgram, power1, power2, 
                    looks_to_efflooks,
                    dh_dphi, dlat_dphi, dlon_dphi,
                    height_std=height_std,  # Using pixel-specific height_std
                    method='weight'
                )
                logger.info(f"Weighted calculation results:")
                logger.info(f"Elevation: {elevation_out:.2f} m")
                logger.info(f"Elevation std deviation: {elevation_std_out:.4f} m")
                logger.info(f"Elevation uncertainty from multilook: {elevation_uncert_out:.4f} m")
                
                # Store the advanced height calculation results
                results["elevation_weighted_m"] = elevation_out
                results["elevation_std_weighted_m"] = elevation_std_out
                results["elevation_uncert_multilook_m"] = elevation_uncert_out
                results["lat_uncert_deg"] = lat_uncert_out
                results["lon_uncert_deg"] = lon_uncert_out
                
            except Exception as e:
                logger.warning(f"Error in height_with_uncerts: {str(e)}")
                logger.info("Falling back to basic height_only calculation")
                # Fall back to simpler height_only calculation
                elevation_out, weight_norm = height_only(
                    elevation, good_indices, 
                    height_std=height_std,
                    method='weight'
                )
                elevation_std_out = height_uncert_std(
                    elevation, good_indices, 
                    num_rare_looks, num_med_looks,
                    height_std=height_std, 
                    method='weight'
                )
                results["elevation_weighted_m"] = elevation_out
                results["elevation_std_weighted_m"] = elevation_std_out
            
            # Calculate area with uncertainty
            logger.info("Calculating area with uncertainty...")
            area_agg, area_unc, area_pcnt_uncert = area_with_uncert(
                pixel_area, water_frac, water_frac_uncert, darea_dheight,
                klass, Pfd, Pmd, good_indices, method='composite'
            )
            
            # Calculate signal strength statistics
            logger.info("Calculating signal strength statistics...")
            sig0_agg, sig0_std, sig0_uncert = sig0_with_uncerts(
                sig0, good_indices, np.ones_like(sig0[good_indices]), method='rare'
            )
            
            # Calculate basic statistics for cross-validation
            height_min = np.min(elevation[good_indices])
            height_max = np.max(elevation[good_indices])
            height_range = height_max - height_min
            
            # Get class distribution
            unique_classes, class_counts = np.unique(klass, return_counts=True)
            class_dict = {}
            class_names = {
                3: "Water near land",
                4: "Open water",
                5: "Dark water",
                6: "Low coherence water near land",
                7: "Low coherence water"
            }
            for cls, count in zip(unique_classes, class_counts):
                class_name = class_names.get(cls, f"Unknown class {cls}")
                percent = 100 * count / len(klass)
                class_dict[f"class_{int(cls)}_count"] = count
                class_dict[f"class_{int(cls)}_percent"] = percent
                logger.info(f"  Class {cls} ({class_name}): {count} pixels ({percent:.1f}%)")
            
            logger.info(f"Area: {area_agg:.2f} m² ± {area_unc:.2f} m² ({area_pcnt_uncert:.2f}%)")
            
            # Calculate processing time
            end_time = time.time()
            processing_time = end_time - start_time
            logger.info(f"Total processing time: {processing_time:.2f} seconds")
            
            # Store all calculated statistics
            results.update({
                "elevation_m": elevation_out,  # Using the weighted elevation as primary
                "elevation_simple_m": np.mean(elevation[good_indices]),  # Simple mean for comparison
                "elevation_std_m": elevation_std_out,  # Using the weighted std as primary
                "elevation_std_simple_m": np.std(elevation[good_indices]),  # Simple std for comparison
                "elevation_min_m": height_min,
                "elevation_max_m": height_max,
                "elevation_range_m": height_range,
                "area_m2": area_agg,
                "area_uncertainty_m2": area_unc,
                "area_uncertainty_percent": area_pcnt_uncert,
                "sig0_db": sig0_agg,
                "sig0_std_db": sig0_std,
                "sig0_uncertainty_db": sig0_uncert,
                "num_height_std_filtered": num_height_std_filtered if 'num_height_std_filtered' in locals() else 0,
                "height_std_mean_m": np.mean(height_std),
                "height_std_min_m": np.min(height_std),
                "height_std_max_m": np.max(height_std),
                "solid_earth_tide_m": np.mean(solid_earth_tide) if np.any(solid_earth_tide) else 0,
                "pole_tide_m": np.mean(pole_tide) if np.any(pole_tide) else 0,
                "load_tide_m": np.mean(load_tide) if np.any(load_tide) else 0,
                "cross_track_mean_m": np.mean(cross_track[good_indices]),
                "cross_track_min_m": np.min(cross_track[good_indices]),
                "cross_track_max_m": np.max(cross_track[good_indices]),
                "processing_time_seconds": processing_time,
                **class_dict
            })
            
        except Exception as e:
            logger.warning(f"Error in advanced calculations: {str(e)}")
            import traceback
            traceback.print_exc()
            
            # Fall back to basic statistics
            results.update({
                "elevation_m": np.mean(elevation[good_indices]),
                "elevation_std_m": np.std(elevation[good_indices]),
                "elevation_min_m": np.min(elevation[good_indices]),
                "elevation_max_m": np.max(elevation[good_indices]),
                "elevation_range_m": np.max(elevation[good_indices]) - np.min(elevation[good_indices]),
                "cross_track_mean_m": np.mean(cross_track[good_indices]) if len(cross_track[good_indices]) > 0 else np.nan,
                "cross_track_min_m": np.min(cross_track[good_indices]) if len(cross_track[good_indices]) > 0 else np.nan,
                "cross_track_max_m": np.max(cross_track[good_indices]) if len(cross_track[good_indices]) > 0 else np.nan,
                "processing_time_seconds": time.time() - start_time
            })
            
        return results

    
    def process_pixc_with_shapefile_v1(
        self, 
        pixc_file: Union[str, Path], 
        shapefile_path: Union[str, Path], 
        feature_id: int = None,
        feature_id_field: str = 'id',
        elev_min: Optional[float] = None, 
        elev_max: Optional[float] = None,
        height_std_threshold: float = 0.25  # Added parameter for height_std threshold filtering
    ) -> Dict:
        """
        Process PIXC data using a shapefile to mask pixels to a single feature.
        Optimized version with improved filtering order and spatial indexing.
        
        Args:
            pixc_file: Path to the PIXC data file
            shapefile_path: Path to the shapefile containing features
            feature_id: ID of the feature to use from the shapefile
            feature_id_field: Field name containing feature IDs
            elev_min: Minimum elevation in meters (optional)
            elev_max: Maximum elevation in meters (optional)
            height_std_threshold: Threshold for filtering pixels with high height uncertainty
            
        Returns:
            dict: Dictionary containing processing results
        """
        start_time = time.time()
        logger.info(f"Processing PIXC file: {pixc_file}")
        logger.info(f"Using shapefile: {shapefile_path}")
        
        # Open the pixel cloud dataset
        logger.info("Loading PIXC data...")
        ds_PIXC = xr.open_dataset(pixc_file, group='pixel_cloud', engine='h5netcdf')
        
        # Load the shapefile
        logger.info("Loading shapefile...")
        gdf = gpd.read_file(shapefile_path)
        
        if len(gdf) == 0:
            raise ValueError("Shapefile contains no features")
        
        logger.info(f"Shapefile contains {len(gdf)} features")
        
        # Select the specified feature by ID or index
        # First check if feature_id is provided
        if feature_id is not None:
            if feature_id_field in gdf.columns:
                # Find rows with matching id
                feature_rows = gdf[gdf[feature_id_field] == feature_id]
                if len(feature_rows) == 0:
                    logger.warning(f"No feature with ID {feature_id} found, using index {feature_id} instead")
                    if feature_id < len(gdf):
                        feature = gdf.iloc[feature_id]
                    else:
                        raise ValueError(f"Feature index {feature_id} out of range (max: {len(gdf)-1})")
                else:
                    feature = feature_rows.iloc[0]
            else:
                # No 'id' column, use feature_id as index
                logger.warning(f"No '{feature_id_field}' column in shapefile, using index {feature_id}")
                if feature_id < len(gdf):
                    feature = gdf.iloc[feature_id]
                else:
                    raise ValueError(f"Feature index {feature_id} out of range (max: {len(gdf)-1})")
        else:
            # If no feature_id is provided, use the first feature
            logger.info(f"No feature ID provided, using first feature")
            feature = gdf.iloc[0]
            feature_id = feature.get(feature_id_field, 0)
        
        feature_geom = feature.geometry
        display_id = feature.get(feature_id_field, feature_id)
        logger.info(f"Selected feature ID: {display_id}")
        logger.info(f"Feature geometry type: {feature_geom.geom_type}")
        
        # Initialize results dictionary early
        results = {
            "feature_id": display_id,
            "observation_date": extract_date_from_pixc_file(pixc_file),
            "num_pixels_total": 0,
            "num_pixels_good": 0,
            "processing_time_seconds": 0
        }
        
        # Convert feature CRS to match pixel cloud if needed
        pixc_crs = "EPSG:4326"  # PIXC data is in WGS84 lat/lon
        if gdf.crs != pixc_crs:
            logger.info(f"Converting shapefile from {gdf.crs} to {pixc_crs}")
            gdf = gdf.to_crs(pixc_crs)
            if feature_id_field in gdf.columns:
                feature_rows = gdf[gdf[feature_id_field] == feature_id]
                if len(feature_rows) > 0:
                    feature = feature_rows.iloc[0]
                else:
                    feature = gdf.iloc[feature_id]
            else:
                feature = gdf.iloc[feature_id]
            feature_geom = feature.geometry
        
        # Extract basic data from PIXC
        lats = ds_PIXC.latitude.values
        lons = ds_PIXC.longitude.values
        classification = ds_PIXC.classification.values
        
        # STEP 1: Create water mask based on classification (fast operation)
        logger.info("Creating water classification mask...")
        water_mask = np.zeros(len(classification), dtype=bool)
        # Only include open water (class 4) as specified
        water_mask[classification == 4] = True
        #water_mask[(classification == 3) | 
         #          (classification == 4) | 
          #         (classification == 6) | 
           #        (classification == 7)] = True
        # Handle dark water pixels based on parameter
        if self.include_dark_water:
            water_mask[classification == 5] = True
            logger.info("Including dark water pixels (class 5)")
        else:
            logger.info("Excluding dark water pixels (class 5)")
        
        # STEP 2: Apply initial bounding box filter (fast operation)
        logger.info("Applying bounding box pre-filter...")
        # Get feature bounds with a small buffer
        bounds = feature_geom.bounds  # (minx, miny, maxx, maxy)
        buffer_size = 0.001  # About 100m buffer at the equator
        bounds_buffered = (
            bounds[0] - buffer_size,
            bounds[1] - buffer_size,
            bounds[2] + buffer_size,
            bounds[3] + buffer_size
        )
        
        # Create bounding box mask
        bbox_mask = (
            (lons >= bounds_buffered[0]) & 
            (lons <= bounds_buffered[2]) & 
            (lats >= bounds_buffered[1]) & 
            (lats <= bounds_buffered[3])
        )
        
        # STEP 3: Combine water and bbox masks to reduce points for geometry check
        combined_prefilter = water_mask & bbox_mask
        prefiltered_indices = np.where(combined_prefilter)[0]
        
        logger.info(f"Pre-filtered from {len(lats)} to {len(prefiltered_indices)} points")
        logger.info(f"- Water classification mask: {np.sum(water_mask)} pixels")
        logger.info(f"- Bounding box mask: {np.sum(bbox_mask)} pixels")
        logger.info(f"- Combined pre-filter: {np.sum(combined_prefilter)} pixels")
        
        # STEP 4: Create a spatial index for the geometry
        logger.info("Creating spatial index for geometry...")
        spatial_idx = create_spatial_index(feature_geom)
        
        # STEP 5: Perform precise geometry containment test on pre-filtered points
        logger.info("Performing geometry containment test on pre-filtered points...")
        geometry_mask = np.zeros(len(lats), dtype=bool)
        
        # Only check points that passed pre-filtering
        for idx in prefiltered_indices:
            point = Point(lons[idx], lats[idx])
            
            # Use the spatial index to quickly check if point might be in geometry
            if list(spatial_idx.intersection(point.coords[0])):
                # If the point might be in the geometry, do the precise check
                if feature_geom.contains(point):
                    geometry_mask[idx] = True
        
        # Final mask combining water classification and geometry containment
        final_mask = geometry_mask
        
        # Count pixels before filtering
        num_final_pixels = np.sum(final_mask)
        if num_final_pixels == 0:
            logger.warning(f"No pixels found within feature {display_id}")
            results["processing_time_seconds"] = time.time() - start_time
            return results
        
        # Get pre-filtered variables
        logger.info("Extracting masked variables...")
        height = ds_PIXC.height.values[final_mask]
        
        # Extract tide corrections
        logger.info("Extracting tide corrections...")
        geoid = ds_PIXC.geoid.values[final_mask]
        
        # Extract additional tide corrections if available
        solid_earth_tide = np.zeros_like(height)
        pole_tide = np.zeros_like(height)
        load_tide = np.zeros_like(height)
        
        if 'solid_earth_tide' in ds_PIXC:
            solid_earth_tide = ds_PIXC.solid_earth_tide.values[final_mask]
            logger.info(f"Applied solid earth tide correction (mean: {np.mean(solid_earth_tide):.3f} m)")
        
        if 'pole_tide' in ds_PIXC:
            pole_tide = ds_PIXC.pole_tide.values[final_mask]
            logger.info(f"Applied pole tide correction (mean: {np.mean(pole_tide):.3f} m)")
        
        if 'load_tide' in ds_PIXC:
            load_tide = ds_PIXC.load_tide.values[final_mask]
            logger.info(f"Applied load tide correction (mean: {np.mean(load_tide):.3f} m)")
        
        # Calculate fully corrected elevation
        # Elevation = height - geoid - solid_earth_tide - pole_tide - load_tide
        elevation = height - geoid - solid_earth_tide - pole_tide - load_tide
        logger.info(f"Calculated fully corrected elevation with all tide corrections")
        
        # Extract other necessary variables
        klass = ds_PIXC.classification.values[final_mask]
        pixel_area = ds_PIXC.pixel_area.values[final_mask]
        water_frac = ds_PIXC.water_frac.values[final_mask]
        water_frac_uncert = ds_PIXC.water_frac_uncert.values[final_mask]
        darea_dheight = ds_PIXC.darea_dheight.values[final_mask]
        sig0 = ds_PIXC.sig0.values[final_mask]
        
        # Extract variables needed for height_with_uncerts
        power1 = ds_PIXC.power_plus_y.values[final_mask]
        power2 = ds_PIXC.power_minus_y.values[final_mask]
        
        # Handle complex interferogram data
        interferogram = ds_PIXC.interferogram.values[final_mask]
        if hasattr(interferogram, 'shape') and len(interferogram.shape) > 1 and interferogram.shape[1] == 2:
            # Convert [real, imag] pairs to complex numbers
            ifgram = interferogram[:, 0] + 1j * interferogram[:, 1]
        else:
            # Already complex
            ifgram = interferogram.real + 1j * interferogram.imag
        
        # Extract height sensitivity and phase noise
        dh_dphi = ds_PIXC.dheight_dphase.values[final_mask]
        dlat_dphi = ds_PIXC.dlatitude_dphase.values[final_mask]
        dlon_dphi = ds_PIXC.dlongitude_dphase.values[final_mask]
        
        # Calculate pixel-specific height standard deviation
        phase_noise_std = ds_PIXC.phase_noise_std.values[final_mask] if 'phase_noise_std' in ds_PIXC else np.ones_like(height)
        height_std = np.abs(phase_noise_std * dh_dphi)
        logger.info(f"Calculated pixel-specific height uncertainty (mean: {np.mean(height_std):.4f} m)")
        
        # Get the coordinates for the filtered points
        filtered_lats = lats[final_mask]
        filtered_lons = lons[final_mask]
        
        # Apply height_std threshold filtering
        logger.info(f"Applying height_std threshold filtering (threshold: {height_std_threshold} m)...")
        height_std_mask = height_std <= height_std_threshold
        num_height_std_filtered = np.sum(~height_std_mask)
        logger.info(f"Filtered out {num_height_std_filtered} pixels with height_std > {height_std_threshold} m")
        
        # Apply the height_std mask to all arrays
        height = height[height_std_mask]
        elevation = elevation[height_std_mask]
        klass = klass[height_std_mask]
        pixel_area = pixel_area[height_std_mask]
        water_frac = water_frac[height_std_mask]
        water_frac_uncert = water_frac_uncert[height_std_mask]
        darea_dheight = darea_dheight[height_std_mask]
        sig0 = sig0[height_std_mask]
        height_std = height_std[height_std_mask]
        power1 = power1[height_std_mask]
        power2 = power2[height_std_mask]
        ifgram = ifgram[height_std_mask]
        dh_dphi = dh_dphi[height_std_mask]
        dlat_dphi = dlat_dphi[height_std_mask]
        dlon_dphi = dlon_dphi[height_std_mask]
        filtered_lats = filtered_lats[height_std_mask]
        filtered_lons = filtered_lons[height_std_mask]
        
        # Apply elevation range filtering if specified
        if elev_min is not None or elev_max is not None:
            logger.info("Applying elevation range filtering...")
            elev_mask = np.ones_like(elevation, dtype=bool)
            
            if elev_min is not None:
                elev_mask = elev_mask & (elevation >= elev_min)
                
            if elev_max is not None:
                elev_mask = elev_mask & (elevation <= elev_max)
            
            # Count filtered pixels
            num_elev_filtered = np.sum(~elev_mask)
            logger.info(f"Filtered out {num_elev_filtered} pixels outside elevation range")
            
            # Apply the elevation mask to all arrays
            height = height[elev_mask]
            elevation = elevation[elev_mask]
            klass = klass[elev_mask]
            pixel_area = pixel_area[elev_mask]
            water_frac = water_frac[elev_mask]
            water_frac_uncert = water_frac_uncert[elev_mask]
            darea_dheight = darea_dheight[elev_mask]
            sig0 = sig0[elev_mask]
            height_std = height_std[elev_mask]
            power1 = power1[elev_mask]
            power2 = power2[elev_mask]
            ifgram = ifgram[elev_mask]
            dh_dphi = dh_dphi[elev_mask]
            dlat_dphi = dlat_dphi[elev_mask]
            dlon_dphi = dlon_dphi[elev_mask]
            filtered_lats = filtered_lats[elev_mask]
            filtered_lons = filtered_lons[elev_mask]
        
        # Extract false detection and missed detection rates for area calculation
        Pfd = ds_PIXC.false_detection_rate.values[final_mask]
        Pmd = ds_PIXC.missed_detection_rate.values[final_mask]
        
        # Apply height_std and elevation masks to these arrays too
        if 'height_std_mask' in locals():
            Pfd = Pfd[height_std_mask]
            Pmd = Pmd[height_std_mask]
            
        if 'elev_mask' in locals():
            Pfd = Pfd[elev_mask]
            Pmd = Pmd[elev_mask]
        
        # Remove outliers if requested
        if self.remove_outliers and len(elevation) > 4:  # Need at least 5 points for IQR
            logger.info("Removing outliers using IQR method...")
            
            # For elevation
            Q1_elev = np.percentile(elevation, 25)
            Q3_elev = np.percentile(elevation, 75)
            IQR_elev = Q3_elev - Q1_elev
            elev_lower = Q1_elev - 1.5 * IQR_elev
            elev_upper = Q3_elev + 1.5 * IQR_elev
            
            # Create outlier mask
            outlier_mask = (elevation >= elev_lower) & (elevation <= elev_upper)
            num_outliers = np.sum(~outlier_mask)
            
            logger.info(f"Removed {num_outliers} elevation outliers")
            
            # Apply the outlier mask to all arrays
            height = height[outlier_mask]
            elevation = elevation[outlier_mask]
            klass = klass[outlier_mask]
            pixel_area = pixel_area[outlier_mask]
            water_frac = water_frac[outlier_mask]
            water_frac_uncert = water_frac_uncert[outlier_mask]
            darea_dheight = darea_dheight[outlier_mask]
            Pfd = Pfd[outlier_mask]
            Pmd = Pmd[outlier_mask]
            sig0 = sig0[outlier_mask]
            height_std = height_std[outlier_mask]
            power1 = power1[outlier_mask]
            power2 = power2[outlier_mask]
            ifgram = ifgram[outlier_mask]
            dh_dphi = dh_dphi[outlier_mask]
            dlat_dphi = dlat_dphi[outlier_mask]
            dlon_dphi = dlon_dphi[outlier_mask]
            filtered_lats = filtered_lats[outlier_mask]
            filtered_lons = filtered_lons[outlier_mask]
        
        # Define the 'good' mask (all points that aren't NaN)
        good = ~np.isnan(elevation)
        good_indices = np.where(good)[0]
        
        num_final_pixels = len(elevation)
        num_good_pixels = np.sum(good)
        
        # Update results with pixel counts
        results["num_pixels_total"] = num_final_pixels
        results["num_pixels_good"] = num_good_pixels
        
        logger.info(f"Pixels within final mask: {np.sum(final_mask)}")
        logger.info(f"Pixels after all filtering: {num_final_pixels}")
        logger.info(f"Good pixels (non-NaN): {num_good_pixels}")
        
        # Add basic elevation statistics even if we lack enough points for full processing
        if num_good_pixels > 0:
            results["mean_elevation_m"] = np.mean(elevation[good])
            results["elevation_std_m"] = np.std(elevation[good])
            logger.info(f"Basic statistics captured: Mean elevation = {results['mean_elevation_m']:.2f}m")
        
        if num_good_pixels < 5:  # Not enough for detailed statistics
            logger.warning(f"Only {num_good_pixels} good pixels, insufficient for detailed statistics")
            results["processing_time_seconds"] = time.time() - start_time
            return results  # Return early with basic results
        
        # Get parameter values needed for height_with_uncerts
        try:
            num_azimuth_looks = ds_PIXC.attrs.get('num_azimuth_looks', 1.0)
            looks_to_efflooks = ds_PIXC.attrs.get('looks_to_efflooks', 1.0)
            logger.info(f"Using num_azimuth_looks: {num_azimuth_looks}, looks_to_efflooks: {looks_to_efflooks}")
            
            # Create arrays for num_rare_looks and num_med_looks
            num_rare_looks = np.ones_like(height) * num_azimuth_looks
            num_med_looks = np.ones_like(height) * (num_azimuth_looks * looks_to_efflooks)
            
            # Calculate elevation with advanced uncertainty handling
            logger.info("Calculating elevation with height_with_uncerts...")
            try:
                elevation_out, elevation_std_out, elevation_uncert_out, lat_uncert_out, lon_uncert_out = height_with_uncerts(
                    elevation, good_indices, 
                    num_rare_looks, num_med_looks,
                    ifgram, power1, power2, 
                    looks_to_efflooks,
                    dh_dphi, dlat_dphi, dlon_dphi,
                    height_std=height_std,  # Using pixel-specific height_std
                    method='weight'
                )
                logger.info(f"Weighted calculation results:")
                logger.info(f"Elevation: {elevation_out:.2f} m")
                logger.info(f"Elevation std deviation: {elevation_std_out:.4f} m")
                logger.info(f"Elevation uncertainty from multilook: {elevation_uncert_out:.4f} m")
                
                # Store the advanced height calculation results
                results["elevation_weighted_m"] = elevation_out
                results["elevation_std_weighted_m"] = elevation_std_out
                results["elevation_uncert_multilook_m"] = elevation_uncert_out
                results["lat_uncert_deg"] = lat_uncert_out
                results["lon_uncert_deg"] = lon_uncert_out
                
            except Exception as e:
                logger.warning(f"Error in height_with_uncerts: {str(e)}")
                logger.info("Falling back to basic height_only calculation")
                # Fall back to simpler height_only calculation
                elevation_out, weight_norm = height_only(
                    elevation, good_indices, 
                    height_std=height_std,
                    method='weight'
                )
                elevation_std_out = height_uncert_std(
                    elevation, good_indices, 
                    num_rare_looks, num_med_looks,
                    height_std=height_std, 
                    method='weight'
                )
                results["elevation_weighted_m"] = elevation_out
                results["elevation_std_weighted_m"] = elevation_std_out
            
            # Calculate area with uncertainty
            logger.info("Calculating area with uncertainty...")
            area_agg, area_unc, area_pcnt_uncert = area_with_uncert(
                pixel_area, water_frac, water_frac_uncert, darea_dheight,
                klass, Pfd, Pmd, good_indices, method='composite'
            )
            
            # Calculate signal strength statistics
            logger.info("Calculating signal strength statistics...")
            sig0_agg, sig0_std, sig0_uncert = sig0_with_uncerts(
                sig0, good_indices, np.ones_like(sig0[good_indices]), method='rare'
            )
            
            # Calculate basic statistics for cross-validation
            height_min = np.min(elevation[good_indices])
            height_max = np.max(elevation[good_indices])
            height_range = height_max - height_min
            
            # Get class distribution
            unique_classes, class_counts = np.unique(klass, return_counts=True)
            class_dict = {}
            class_names = {
                3: "Water near land",
                4: "Open water",
                5: "Dark water",
                6: "Low coherence water near land",
                7: "Low coherence water"
            }
            for cls, count in zip(unique_classes, class_counts):
                class_name = class_names.get(cls, f"Unknown class {cls}")
                percent = 100 * count / len(klass)
                class_dict[f"class_{int(cls)}_count"] = count
                class_dict[f"class_{int(cls)}_percent"] = percent
                logger.info(f"  Class {cls} ({class_name}): {count} pixels ({percent:.1f}%)")
            
            logger.info(f"Area: {area_agg:.2f} m² ± {area_unc:.2f} m² ({area_pcnt_uncert:.2f}%)")
            
            # Calculate processing time
            end_time = time.time()
            processing_time = end_time - start_time
            logger.info(f"Total processing time: {processing_time:.2f} seconds")
            
            # Store all calculated statistics
            results.update({
                "elevation_m": elevation_out,  # Using the weighted elevation as primary
                "elevation_simple_m": np.mean(elevation[good_indices]),  # Simple mean for comparison
                "elevation_std_m": elevation_std_out,  # Using the weighted std as primary
                "elevation_std_simple_m": np.std(elevation[good_indices]),  # Simple std for comparison
                "elevation_min_m": height_min,
                "elevation_max_m": height_max,
                "elevation_range_m": height_range,
                "area_m2": area_agg,
                "area_uncertainty_m2": area_unc,
                "area_uncertainty_percent": area_pcnt_uncert,
                "sig0_db": sig0_agg,
                "sig0_std_db": sig0_std,
                "sig0_uncertainty_db": sig0_uncert,
                "num_height_std_filtered": num_height_std_filtered if 'num_height_std_filtered' in locals() else 0,
                "height_std_mean_m": np.mean(height_std),
                "height_std_min_m": np.min(height_std),
                "height_std_max_m": np.max(height_std),
                "solid_earth_tide_m": np.mean(solid_earth_tide) if np.any(solid_earth_tide) else 0,
                "pole_tide_m": np.mean(pole_tide) if np.any(pole_tide) else 0,
                "load_tide_m": np.mean(load_tide) if np.any(load_tide) else 0,
                "processing_time_seconds": processing_time,
                **class_dict
            })
            
        except Exception as e:
            logger.warning(f"Error in advanced calculations: {str(e)}")
            import traceback
            traceback.print_exc()
            
            # Fall back to basic statistics
            results.update({
                "elevation_m": np.mean(elevation[good_indices]),
                "elevation_std_m": np.std(elevation[good_indices]),
                "elevation_min_m": np.min(elevation[good_indices]),
                "elevation_max_m": np.max(elevation[good_indices]),
                "elevation_range_m": np.max(elevation[good_indices]) - np.min(elevation[good_indices]),
                "processing_time_seconds": time.time() - start_time
            })
            
        return results
    
    
def process_pixc_directory(
    pixc_dir: Union[str, Path],
    shapefile_path: Union[str, Path],
    output_dir: Union[str, Path],
    feature_id_field: str = 'id', 
    feature_ids: List = None,
    elev_min: Optional[float] = None,
    elev_max: Optional[float] = None,
    include_dark_water: bool = False,
    remove_outliers: bool = True
) -> None:
    """
    Process all PIXC files in a directory for specified features.
    
    Args:
        pixc_dir: Directory containing PIXC files
        shapefile_path: Path to shapefile with features
        output_dir: Directory to save results
        feature_id_field: Field name containing feature IDs
        feature_ids: List of feature IDs to process (None for all)
        elev_min: Minimum elevation to include (optional)
        elev_max: Maximum elevation to include (optional)
        include_dark_water: Whether to include dark water pixels
        remove_outliers: Whether to remove outliers using IQR
    """
    pixc_dir = Path(pixc_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all PIXC files
    pixc_files = list(pixc_dir.glob('*PIXC*.nc'))
    logger.info(f"Found {len(pixc_files)} PIXC files in {pixc_dir}")
    
    # Load the shapefile
    gdf = gpd.read_file(shapefile_path)
    logger.info(f"Loaded {len(gdf)} features from {shapefile_path}")
    
    # Determine which features to process
    if feature_ids is None or len(feature_ids) == 0:
        # Process all features
        if feature_id_field in gdf.columns:
            features_to_process = gdf[feature_id_field].unique()
        else:
            features_to_process = range(len(gdf))
        logger.info(f"Processing all {len(features_to_process)} features")
    else:
        features_to_process = feature_ids
        logger.info(f"Processing {len(features_to_process)} specified features")
    
    # Create PIXC processor
    processor = PIXCProcessor(
        include_dark_water=include_dark_water,
        remove_outliers=remove_outliers
    )
    
    # Process each feature
    for feature_id in features_to_process:
        feature_results = []
        logger.info(f"Processing feature {feature_id}")
        
        # Process each PIXC file for this feature
        for pixc_file in tqdm(pixc_files, desc=f"Processing PIXC files for feature {feature_id}"):
            try:
                result = processor.process_pixc_with_shapefile(
                    pixc_file=pixc_file,
                    shapefile_path=shapefile_path,
                    feature_id=feature_id,
                    feature_id_field=feature_id_field,
                    elev_min=elev_min,
                    elev_max=elev_max
                )
                
                # Only add results with valid elevation data
                if result and "mean_elevation_m" in result and not np.isnan(result["mean_elevation_m"]):
                    feature_results.append(result)
                    logger.info(f"Added result with mean elevation: {result['mean_elevation_m']:.2f}m")
            except Exception as e:
                logger.warning(f"Error processing {pixc_file} for feature {feature_id}: {str(e)}")
                continue
        
        if feature_results:
            # Create DataFrame from results
            results_df = pd.DataFrame(feature_results)
            
            # Sort by date
            if 'observation_date' in results_df.columns:
                results_df['observation_date'] = pd.to_datetime(
                    results_df['observation_date'], format='%Y%m%d')
                results_df = results_df.sort_values('observation_date')
            
            # Save to CSV
            output_file = output_dir / f'pixc_feature_{feature_id}_timeseries.csv'
            results_df.to_csv(output_file, index=False)
            logger.info(f"Saved time series results to {output_file}")
            
            # Create time series plot
            if len(results_df) > 0 and 'mean_elevation_m' in results_df.columns:
                plt.figure(figsize=(12, 6))
                plt.errorbar(
                    results_df['observation_date'], 
                    results_df['mean_elevation_m'], 
                    yerr=results_df['elevation_std_m'],
                    fmt='o-', capsize=5, markersize=8, linewidth=1.5
                )
                plt.grid(True, alpha=0.3)
                plt.xlabel('Date')
                plt.ylabel('Elevation (m)')
                plt.title(f'Time Series of Mean Elevation for Feature {feature_id}')
                plt.xticks(rotation=45)
                plt.tight_layout()
                
                plot_file = output_dir / f'pixc_feature_{feature_id}_timeseries.png'
                plt.savefig(plot_file, dpi=300, bbox_inches='tight')
                logger.info(f"Saved time series plot to {plot_file}")
                plt.close()
        else:
            logger.warning(f"No valid results for feature {feature_id}")