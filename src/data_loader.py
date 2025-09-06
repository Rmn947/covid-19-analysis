"""
COVID-19 Data Loader Module

This module handles downloading, loading, and initial validation of COVID-19 datasets.
It supports both local CSV files and online data sources.

Author: Your Name
Date: September 2025
"""

import pandas as pd
import requests
import os
from typing import Optional, Dict, Any
from urllib.parse import urlparse
import logging
from datetime import datetime

try:
    # Prefer python config if available
    from config import CONFIG, ensure_dirs
except Exception:
    CONFIG = None  # Fallback to internal defaults
    def ensure_dirs(_):
        pass
from .utils import is_fresh_file

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class COVID19DataLoader:
    """
    A class to handle loading COVID-19 data from various sources.
    
    This class provides methods to download data from online sources,
    load local CSV files, and perform basic validation on the datasets.
    """
    
    def __init__(self, data_dir: str = "data"):
        """
        Initialize the data loader.
        
        Args:
            data_dir (str): Directory where data files are stored
        """
        self.data_dir = data_dir
        self.raw_data_dir = os.path.join(data_dir, "raw")
        self.processed_data_dir = os.path.join(data_dir, "processed")
        
        # Create directories if they don't exist
        os.makedirs(self.raw_data_dir, exist_ok=True)
        os.makedirs(self.processed_data_dir, exist_ok=True)
        
        # Default data sources - can be overridden by config.CONFIG
        self.data_sources = {
            "global_daily": (CONFIG.data_sources.confirmed_global if CONFIG else "https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/csse_covid_19_data/csse_covid_19_time_series/time_series_covid19_confirmed_global.csv"),
            "global_deaths": (CONFIG.data_sources.deaths_global if CONFIG else "https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/csse_covid_19_data/csse_covid_19_time_series/time_series_covid19_deaths_global.csv"),
            "global_recovered": (CONFIG.data_sources.recovered_global if CONFIG else "https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/csse_covid_19_data/csse_covid_19_time_series/time_series_covid19_recovered_global.csv"),
            "us_daily": (CONFIG.data_sources.us_confirmed if CONFIG else "https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/csse_covid_19_data/csse_covid_19_time_series/time_series_covid19_confirmed_US.csv"),
            "vaccinations": (CONFIG.data_sources.vaccinations_owid if CONFIG else "https://raw.githubusercontent.com/owid/covid-19-data/master/public/data/vaccinations/vaccinations.csv"),
        }
    
    def download_data(self, source_name: str = "global_daily", force_download: bool = False) -> str:
        """
        Download COVID-19 data from online sources.
        
        Args:
            source_name (str): Name of the data source to download
            force_download (bool): If True, download even if file exists
            
        Returns:
            str: Path to the downloaded file
            
        Raises:
            ValueError: If source_name is not recognized
            requests.RequestException: If download fails
        """
        if source_name not in self.data_sources:
            raise ValueError(f"Unknown source: {source_name}. Available sources: {list(self.data_sources.keys())}")
        
        url = self.data_sources[source_name]
        filename = f"{source_name}.csv"
        filepath = os.path.join(self.raw_data_dir, filename)
        
        # Caching: skip download if file exists and is fresh
        if os.path.exists(filepath) and not force_download:
            max_age = CONFIG.cache.max_cache_age_days if CONFIG else 2
            if is_fresh_file(filepath, max_age_days=max_age):
                logger.info(f"Using cached file {filepath} (fresh)")
                return filepath
        
        try:
            logger.info(f"Downloading {source_name} from {url}")
            response = requests.get(url, timeout=60)
            response.raise_for_status()  # Raises an HTTPError for bad responses
            
            # Save the data
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(response.text)
            
            logger.info(f"Successfully downloaded {filename} to {filepath}")
            return filepath
            
        except requests.RequestException as e:
            logger.error(f"Failed to download {source_name}: {e}")
            raise
    
    def load_csv(self, filepath: str, **kwargs) -> pd.DataFrame:
        """
        Load a CSV file into a pandas DataFrame with error handling.
        
        Args:
            filepath (str): Path to the CSV file
            **kwargs: Additional arguments to pass to pd.read_csv()
            
        Returns:
            pd.DataFrame: Loaded dataset
            
        Raises:
            FileNotFoundError: If the file doesn't exist
            pd.errors.EmptyDataError: If the file is empty
        """
        try:
            logger.info(f"Loading CSV file: {filepath}")
            
            # Default parameters for COVID-19 data
            default_params = {
                'encoding': 'utf-8',
                'low_memory': False
            }
            default_params.update(kwargs)
            
            df = pd.read_csv(filepath, **default_params)
            logger.info(f"Successfully loaded {len(df)} rows and {len(df.columns)} columns")
            
            return df
            
        except FileNotFoundError:
            logger.error(f"File not found: {filepath}")
            raise
        except pd.errors.EmptyDataError:
            logger.error(f"File is empty: {filepath}")
            raise
        except Exception as e:
            logger.error(f"Error loading CSV file {filepath}: {e}")
            raise
    
    def load_data(self, source_name: str = "global_daily", download_if_missing: bool = True) -> pd.DataFrame:
        """
        Load COVID-19 data, downloading if necessary.
        
        This is the main method to get data. It will attempt to load from local files
        first, and download if the file is missing and download_if_missing is True.
        
        Args:
            source_name (str): Name of the data source
            download_if_missing (bool): Whether to download if local file is missing
            
        Returns:
            pd.DataFrame: The loaded dataset
        """
        filename = f"{source_name}.csv"
        filepath = os.path.join(self.raw_data_dir, filename)
        
        # If file doesn't exist and we should download
        if not os.path.exists(filepath) and download_if_missing:
            logger.info(f"Local file not found. Downloading {source_name}...")
            self.download_data(source_name)
        
        # Load the data
        df = self.load_csv(filepath)

        # Special handling for some datasets
        if source_name == "vaccinations":
            # OWID vaccinations schema: location,date,total_vaccinations,...
            # Keep only needed columns and map to our conventions for analysis
            if {'location', 'date'}.issubset(df.columns):
                df = df.rename(columns={
                    'location': 'Country/Region',
                    'date': 'Date',
                })
                # Keep daily metrics if present
                if 'total_vaccinations' in df.columns:
                    df = df[['Country/Region', 'Date', 'total_vaccinations']].copy()
                    df = df.rename(columns={'total_vaccinations': 'Vaccinations'})
                df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
                df = df.sort_values(['Country/Region', 'Date'])
        
        # Basic validation
        self._validate_data(df, source_name)
        
        return df
    
    def _validate_data(self, df: pd.DataFrame, source_name: str) -> None:
        """
        Perform basic validation on the loaded data.
        
        Args:
            df (pd.DataFrame): Dataset to validate
            source_name (str): Name of the data source for logging
        """
        logger.info(f"Validating data for {source_name}")
        
        # Check if DataFrame is empty
        if df.empty:
            logger.warning(f"Dataset {source_name} is empty")
            return
        
        # Check for expected columns based on source type
        if "global" in source_name.lower():
            expected_cols = ["Province/State", "Country/Region", "Lat", "Long"]
            missing_cols = [col for col in expected_cols if col not in df.columns]
            if missing_cols:
                logger.warning(f"Missing expected columns in {source_name}: {missing_cols}")
        
        # Log basic statistics
        logger.info(f"Dataset shape: {df.shape}")
        logger.info(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        # Check for missing values
        missing_values = df.isnull().sum().sum()
        if missing_values > 0:
            logger.info(f"Total missing values: {missing_values}")
    
    def get_available_datasets(self) -> Dict[str, Dict[str, Any]]:
        """
        Get information about available datasets.
        
        Returns:
            Dict: Information about each available dataset
        """
        datasets_info = {}
        
        for source_name in self.data_sources.keys():
            filename = f"{source_name}.csv"
            filepath = os.path.join(self.raw_data_dir, filename)
            
            info = {
                "source_url": self.data_sources[source_name],
                "local_file": filepath,
                "exists_locally": os.path.exists(filepath)
            }
            
            if info["exists_locally"]:
                try:
                    # Get file size and modification time
                    stat = os.stat(filepath)
                    info["file_size_mb"] = stat.st_size / (1024 * 1024)
                    info["last_modified"] = pd.Timestamp.fromtimestamp(stat.st_mtime)
                except Exception as e:
                    logger.warning(f"Could not get file stats for {filepath}: {e}")
            
            datasets_info[source_name] = info
        
        return datasets_info


def main():
    """
    Example usage of the COVID19DataLoader class.
    This function demonstrates how to use the data loader.
    """
    # Initialize the data loader
    loader = COVID19DataLoader()
    
    # Get information about available datasets
    print("Available datasets:")
    datasets_info = loader.get_available_datasets()
    for name, info in datasets_info.items():
        print(f"  {name}: {'Available locally' if info['exists_locally'] else 'Not downloaded'}")
    
    # Load global confirmed cases data
    try:
        print("\nLoading global confirmed cases data...")
        df = loader.load_data("global_daily")
        print(f"Loaded dataset with shape: {df.shape}")
        print("\nFirst few columns:")
        print(df.columns[:10].tolist())
        print("\nFirst few rows:")
        print(df.head())
        
    except Exception as e:
        print(f"Error loading data: {e}")


if __name__ == "__main__":
    main()
