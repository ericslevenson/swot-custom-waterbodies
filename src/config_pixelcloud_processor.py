#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Configuration handler for SWOT processing with seasonal filtering and PIXC support
"""

from pathlib import Path
import yaml
import os
import re

class Config:
    def __init__(self, config_path: str = "config_pixelcloud_processor.yaml"):
        self.config_path = Path(config_path)
        self.config = {}
        self.load_config()
    
    def load_config(self):
        """Load and process the YAML configuration file."""
        with open(self.config_path) as f:
            self.config = yaml.safe_load(f)
        
        # Process variable substitutions (e.g., ${paths.data_dir})
        self._process_variables()
    
    def _process_variables(self):
        """Process variable substitutions in the config."""
        # Convert config to string for easier processing
        config_str = yaml.dump(self.config)
        
        # Find all ${...} patterns
        pattern = re.compile(r'\${([^}]+)}')
        
        # Replace each match with its value
        while True:
            match = pattern.search(config_str)
            if not match:
                break
            
            var_path = match.group(1)
            parts = var_path.split('.')
            
            # Get the value from the config
            value = self.config
            for part in parts:
                value = value.get(part, '')
            
            # Replace the variable reference with its value
            config_str = config_str.replace(match.group(0), str(value))
        
        # Convert back to dictionary
        self.config = yaml.safe_load(config_str)
    
    # Path properties
    @property
    def data_dir(self) -> Path:
        """Get the data directory path."""
        return Path(self.config["paths"]["data_dir"])
    
    @property
    def raw_dir(self) -> Path:
        """Get the raw data directory path."""
        return Path(self.config["paths"]["raw_dir"])
    
    @property
    def interim_dir(self) -> Path:
        """Get the interim data directory path."""
        return Path(self.config["paths"]["interim_dir"])
    
    @property
    def processed_dir(self) -> Path:
        """Get the processed data directory path."""
        return Path(self.config["paths"]["processed_dir"])
    
    @property
    def swot_dir(self) -> Path:
        """Get the SWOT data directory path."""
        return Path(self.config["paths"]["swot_dir"])
    
    @property
    def alpod_dir(self) -> Path:
        """Get the ALPOD data directory path."""
        return Path(self.config["paths"]["alpod_dir"])
    
    @property
    def vector_file(self) -> Path:
        """Get the vector file path."""
        return Path(self.config["paths"]["vector_file"])
    
    @property
    def output_dir(self) -> Path:
        """Get the output directory path."""
        return Path(self.config["paths"]["output_dir"])
    
    # Processing properties
    @property
    def variables(self) -> list:
        """Get the processing variables list."""
        return self.config["processing"]["variables"]
    
    @property
    def stats(self) -> list:
        """Get the statistics list."""
        return self.config["processing"]["stats"]
    
    @property
    def id_field(self) -> str:
        """Get the ID field name."""
        return self.config["processing"]["id_field"]
    
    @property
    def clip_vectors(self) -> bool:
        """Get the clip_vectors setting."""
        return self.config["processing"]["clip_vectors"]
    
    @property
    def quality_settings(self) -> dict:
        """Get all quality settings as a dictionary."""
        return self.config["processing"]["quality"]
    
    @property
    def data_product(self) -> str:
        """Choose whether data is local or must be accessed via earthaccess."""
        return self.config["processing"]["data_product"]
    
    @property
    def is_data_predownloaded(self) -> bool:
        """Check if data exists or needs to be downloaded via earthaccess."""
        return self.config["processing"]["is_data_predownloaded"]
    
    @property
    def produce_TS(self) -> bool:
        """"Decide whether to calculate zonal stats for each feature"""
        return self.config["processing"]["produce_time_series"]
    
    @property
    def pixc_settings(self) -> dict:
        """Get PIXC-specific processing settings."""
        if "pixc_settings" in self.config["processing"]:
            return self.config["processing"]["pixc_settings"]
        else:
            # Return default settings if not specified
            return {
                "process_by_feature": True,
                "feature_ids": [],
                "include_dark_water": False,
                "remove_outliers": True,
                "elevation_min": None,
                "elevation_max": None
            }
    
    # Temporal filtering properties
    @property
    def temporal_config(self) -> dict:
        """Get the complete temporal configuration for seasonal filtering."""
        temporal_config = {
            'start_date': self.config["processing"]["temporal_range"]["start_date"],
            'end_date': self.config["processing"]["temporal_range"]["end_date"],
        }
        
        # Add excluded months if defined
        if "excluded_months" in self.config["processing"]["temporal_range"]:
            temporal_config['excluded_months'] = self.config["processing"]["temporal_range"]["excluded_months"]
        else:
            temporal_config['excluded_months'] = []
            
        return temporal_config