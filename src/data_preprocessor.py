"""
COVID-19 Data Preprocessing Module

This module handles cleaning, transforming, and preprocessing of COVID-19 datasets.
It includes functions for handling missing values, date processing, data normalization,
and preparing data for analysis and modeling.

Author: Your Name
Date: September 2025
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple, Union
import logging
import warnings

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore', category=FutureWarning)


class COVID19DataPreprocessor:
    """
    A comprehensive class for preprocessing COVID-19 data.
    
    This class provides methods for cleaning, transforming, and preparing
    COVID-19 datasets for analysis and machine learning.
    """
    
    def __init__(self):
        """Initialize the preprocessor with default settings."""
        self.date_columns = []  # Will store identified date columns
        self.numeric_columns = []  # Will store numeric data columns
        self.geo_columns = ['Province/State', 'Country/Region', 'Lat', 'Long']
    
    def identify_column_types(self, df: pd.DataFrame) -> Dict[str, List[str]]:
        """
        Automatically identify different types of columns in the dataset.
        
        Args:
            df (pd.DataFrame): Input dataset
            
        Returns:
            Dict[str, List[str]]: Dictionary with column types and their names
        """
        column_types = {
            'date_columns': [],
            'numeric_columns': [],
            'geo_columns': [],
            'categorical_columns': []
        }
        
        for col in df.columns:
            # Check if column is a date (common COVID-19 data format: M/D/YY or M/D/YYYY)
            if self._is_date_column(col):
                column_types['date_columns'].append(col)
            # Check if column is geographic
            elif col in self.geo_columns:
                column_types['geo_columns'].append(col)
            # Check if column contains numeric data
            elif pd.api.types.is_numeric_dtype(df[col]):
                column_types['numeric_columns'].append(col)
            else:
                column_types['categorical_columns'].append(col)
        
        # Store for later use
        self.date_columns = column_types['date_columns']
        self.numeric_columns = column_types['numeric_columns']
        
        logger.info(f"Identified column types: {column_types}")
        return column_types
    
    def _is_date_column(self, column_name: str) -> bool:
        """
        Check if a column name represents a date.
        
        Args:
            column_name (str): Column name to check
            
        Returns:
            bool: True if column appears to be a date
        """
        # Common date patterns in COVID-19 datasets
        date_patterns = [
            r'^\d{1,2}/\d{1,2}/\d{2}$',  # M/D/YY
            r'^\d{1,2}/\d{1,2}/\d{4}$',  # M/D/YYYY
            r'^\d{4}-\d{2}-\d{2}$',      # YYYY-MM-DD
            r'^\d{2}-\d{2}-\d{4}$'       # DD-MM-YYYY
        ]
        
        import re
        for pattern in date_patterns:
            if re.match(pattern, str(column_name)):
                return True
        return False
    
    def clean_missing_values(self, df: pd.DataFrame, strategy: str = 'smart') -> pd.DataFrame:
        """
        Handle missing values in the dataset using various strategies.
        
        Args:
            df (pd.DataFrame): Input dataset
            strategy (str): Strategy to handle missing values
                          - 'smart': Use different strategies for different column types
                          - 'drop': Drop rows with missing values
                          - 'fill_zero': Fill with zeros
                          - 'fill_mean': Fill with column mean
                          - 'forward_fill': Forward fill (useful for time series)
        
        Returns:
            pd.DataFrame: Cleaned dataset
        """
        logger.info(f"Cleaning missing values using strategy: {strategy}")
        df_cleaned = df.copy()
        
        # Report initial missing values
        initial_missing = df_cleaned.isnull().sum().sum()
        logger.info(f"Initial missing values: {initial_missing}")
        
        if strategy == 'smart':
            # Smart strategy: different approaches for different column types
            column_types = self.identify_column_types(df_cleaned)
            
            # For geographic columns, fill with 'Unknown' or appropriate default
            for col in column_types['geo_columns']:
                if col == 'Province/State':
                    df_cleaned[col] = df_cleaned[col].fillna('Unknown')
                elif col in ['Lat', 'Long']:
                    # For lat/long, we might want to fill with country centroid
                    # For now, just fill with 0 (will be handled in geo processing)
                    df_cleaned[col] = df_cleaned[col].fillna(0)
            
            # For numeric columns (case counts), fill with 0
            for col in column_types['numeric_columns']:
                df_cleaned[col] = df_cleaned[col].fillna(0)
            
            # For categorical columns, fill with 'Unknown'
            for col in column_types['categorical_columns']:
                if col not in column_types['geo_columns']:  # Avoid double processing
                    df_cleaned[col] = df_cleaned[col].fillna('Unknown')
        
        elif strategy == 'drop':
            df_cleaned = df_cleaned.dropna()
        
        elif strategy == 'fill_zero':
            df_cleaned = df_cleaned.fillna(0)
        
        elif strategy == 'fill_mean':
            numeric_cols = df_cleaned.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                df_cleaned[col] = df_cleaned[col].fillna(df_cleaned[col].mean())
        
        elif strategy == 'forward_fill':
            df_cleaned = df_cleaned.fillna(method='ffill')
        
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
        
        # Report final missing values
        final_missing = df_cleaned.isnull().sum().sum()
        logger.info(f"Final missing values: {final_missing}")
        logger.info(f"Removed {initial_missing - final_missing} missing values")
        
        return df_cleaned
    
    def normalize_country_names(self, df: pd.DataFrame, country_col: str = 'Country/Region') -> pd.DataFrame:
        """
        Standardize country names to handle inconsistencies.
        
        Args:
            df (pd.DataFrame): Input dataset
            country_col (str): Name of the country column
            
        Returns:
            pd.DataFrame: Dataset with normalized country names
        """
        if country_col not in df.columns:
            logger.warning(f"Column {country_col} not found in dataset")
            return df
        
        df_normalized = df.copy()
        
        # Common country name mappings for COVID-19 datasets
        country_mappings = {
            'US': 'United States',
            'Korea, South': 'South Korea',
            'Taiwan*': 'Taiwan',
            'Congo (Kinshasa)': 'Democratic Republic of Congo',
            'Congo (Brazzaville)': 'Republic of Congo',
            'Czechia': 'Czech Republic',
            'North Macedonia': 'Macedonia',
            'Burma': 'Myanmar'
        }
        
        # Apply mappings
        df_normalized[country_col] = df_normalized[country_col].replace(country_mappings)
        
        # Remove any leading/trailing whitespace
        df_normalized[country_col] = df_normalized[country_col].str.strip()
        
        logger.info(f"Normalized country names in column {country_col}")
        return df_normalized
    
    def transform_to_long_format(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform wide-format COVID-19 data to long format for easier analysis.
        
        Wide format: One row per location, dates as columns
        Long format: One row per location-date combination
        
        Args:
            df (pd.DataFrame): Input dataset in wide format
            
        Returns:
            pd.DataFrame: Dataset in long format
        """
        logger.info("Transforming data from wide to long format")
        
        # Identify non-date columns (these will be the id_vars)
        column_types = self.identify_column_types(df)
        id_vars = (column_types['geo_columns'] + 
                  column_types['categorical_columns'])
        
        # Remove any id_vars that don't exist in the dataframe
        id_vars = [col for col in id_vars if col in df.columns]
        
        # Date columns will be melted
        date_cols = column_types['date_columns']
        
        if not date_cols:
            logger.warning("No date columns found. Data might already be in long format.")
            return df
        
        # Melt the dataframe
        df_long = pd.melt(
            df,
            id_vars=id_vars,
            value_vars=date_cols,
            var_name='Date',
            value_name='Cases'
        )
        
        # Convert date column to datetime - handle COVID-19 date format properly
        # COVID-19 data uses 2-digit years (e.g., "1/22/20" should be 2020, not 1920)
        def convert_covid_date(date_str):
            try:
                # Parse with 2-digit year handling for COVID-19 data
                parsed_date = pd.to_datetime(date_str, format='%m/%d/%y', errors='coerce')
                # If year is before 1950, it's likely a 2-digit year that should be 20xx
                if pd.notna(parsed_date) and parsed_date.year < 1950:
                    parsed_date = parsed_date.replace(year=parsed_date.year + 100)
                return parsed_date
            except:
                # Fallback to regular datetime parsing
                return pd.to_datetime(date_str, errors='coerce')
        
        df_long['Date'] = df_long['Date'].apply(convert_covid_date)
        
        # Sort by location and date
        sort_cols = ['Country/Region', 'Date']
        if 'Province/State' in df_long.columns:
            sort_cols.insert(1, 'Province/State')
        
        df_long = df_long.sort_values(sort_cols).reset_index(drop=True)
        
        logger.info(f"Transformed to long format: {df_long.shape}")
        return df_long
    
    def calculate_daily_changes(self, df: pd.DataFrame, 
                              value_col: str = 'Cases',
                              group_cols: List[str] = None) -> pd.DataFrame:
        """
        Calculate daily changes (new cases) from cumulative data.
        
        Args:
            df (pd.DataFrame): Input dataset with cumulative data
            value_col (str): Column containing cumulative values
            group_cols (List[str]): Columns to group by (e.g., country, state)
            
        Returns:
            pd.DataFrame: Dataset with daily changes added
        """
        if group_cols is None:
            group_cols = ['Country/Region']
            if 'Province/State' in df.columns:
                group_cols.append('Province/State')
        
        logger.info(f"Calculating daily changes for {value_col}")
        
        df_with_changes = df.copy()
        
        # Ensure data is sorted by date within each group
        df_with_changes = df_with_changes.sort_values(group_cols + ['Date'])
        
        # Calculate daily changes
        df_with_changes[f'Daily_{value_col}'] = (
            df_with_changes.groupby(group_cols)[value_col]
            .diff()
            .fillna(0)  # First day will be NaN, fill with 0
        )
        
        # Ensure no negative daily changes (data quality issue)
        df_with_changes[f'Daily_{value_col}'] = (
            df_with_changes[f'Daily_{value_col}'].clip(lower=0)
        )
        
        logger.info(f"Added daily changes column: Daily_{value_col}")
        return df_with_changes
    
    def add_time_features(self, df: pd.DataFrame, date_col: str = 'Date') -> pd.DataFrame:
        """
        Add time-based features for analysis and modeling.
        
        Args:
            df (pd.DataFrame): Input dataset
            date_col (str): Name of the date column
            
        Returns:
            pd.DataFrame: Dataset with time features added
        """
        if date_col not in df.columns:
            logger.warning(f"Date column {date_col} not found")
            return df
        
        logger.info("Adding time-based features")
        df_with_time = df.copy()
        
        # Ensure date column is datetime
        df_with_time[date_col] = pd.to_datetime(df_with_time[date_col])
        
        # Add various time features
        df_with_time['Year'] = df_with_time[date_col].dt.year
        df_with_time['Month'] = df_with_time[date_col].dt.month
        df_with_time['Day'] = df_with_time[date_col].dt.day
        df_with_time['DayOfWeek'] = df_with_time[date_col].dt.dayofweek  # 0=Monday
        df_with_time['WeekOfYear'] = df_with_time[date_col].dt.isocalendar().week
        df_with_time['Quarter'] = df_with_time[date_col].dt.quarter
        
        # Add days since start of pandemic (useful for modeling)
        min_date = df_with_time[date_col].min()
        df_with_time['DaysSinceStart'] = (df_with_time[date_col] - min_date).dt.days
        
        # Add categorical time features
        df_with_time['MonthName'] = df_with_time[date_col].dt.month_name()
        df_with_time['DayName'] = df_with_time[date_col].dt.day_name()
        
        logger.info("Added time features: Year, Month, Day, DayOfWeek, WeekOfYear, Quarter, DaysSinceStart")
        return df_with_time
    
    def aggregate_by_country(self, df: pd.DataFrame, 
                           value_cols: List[str] = None) -> pd.DataFrame:
        """
        Aggregate data by country (sum province/state data).
        
        Args:
            df (pd.DataFrame): Input dataset
            value_cols (List[str]): Columns to aggregate
            
        Returns:
            pd.DataFrame: Country-level aggregated data
        """
        if 'Country/Region' not in df.columns:
            logger.warning("Country/Region column not found")
            return df
        
        logger.info("Aggregating data by country")
        
        # If no value columns specified, use numeric columns
        if value_cols is None:
            value_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Group by country and date (if present), sum the values
        group_cols = ['Country/Region']
        if 'Date' in df.columns:
            group_cols.append('Date')
        
        # Aggregate
        df_country = df.groupby(group_cols)[value_cols].sum().reset_index()
        
        # Add back any non-numeric columns that should be preserved
        categorical_cols = ['Year', 'Month', 'Day', 'DayOfWeek', 'WeekOfYear', 
                          'Quarter', 'MonthName', 'DayName', 'DaysSinceStart']
        
        for col in categorical_cols:
            if col in df.columns and col not in df_country.columns:
                # Take the first value for each group (should be the same anyway)
                temp_df = df.groupby(group_cols)[col].first().reset_index()
                df_country = df_country.merge(temp_df, on=group_cols, how='left')
        
        logger.info(f"Aggregated to country level: {df_country.shape}")
        return df_country
    
    def filter_data(self, df: pd.DataFrame, 
                   countries: List[str] = None,
                   start_date: str = None,
                   end_date: str = None,
                   min_cases: int = None) -> pd.DataFrame:
        """
        Filter data based on various criteria.
        
        Args:
            df (pd.DataFrame): Input dataset
            countries (List[str]): List of countries to include
            start_date (str): Start date (YYYY-MM-DD format)
            end_date (str): End date (YYYY-MM-DD format)
            min_cases (int): Minimum number of cases to include
            
        Returns:
            pd.DataFrame: Filtered dataset
        """
        logger.info("Filtering data based on criteria")
        df_filtered = df.copy()
        
        # Filter by countries
        if countries and 'Country/Region' in df_filtered.columns:
            df_filtered = df_filtered[df_filtered['Country/Region'].isin(countries)]
            logger.info(f"Filtered to countries: {countries}")
        
        # Filter by date range
        if 'Date' in df_filtered.columns:
            if start_date:
                start_date = pd.to_datetime(start_date)
                df_filtered = df_filtered[df_filtered['Date'] >= start_date]
                logger.info(f"Filtered to dates >= {start_date}")
            
            if end_date:
                end_date = pd.to_datetime(end_date)
                df_filtered = df_filtered[df_filtered['Date'] <= end_date]
                logger.info(f"Filtered to dates <= {end_date}")
        
        # Filter by minimum cases
        if min_cases and 'Cases' in df_filtered.columns:
            df_filtered = df_filtered[df_filtered['Cases'] >= min_cases]
            logger.info(f"Filtered to records with >= {min_cases} cases")
        
        logger.info(f"Final filtered dataset shape: {df_filtered.shape}")
        return df_filtered
    
    def preprocess_pipeline(self, df: pd.DataFrame, 
                          transform_to_long: bool = True,
                          add_daily_changes: bool = True,
                          add_time_features: bool = True,
                          aggregate_by_country: bool = False) -> pd.DataFrame:
        """
        Run the complete preprocessing pipeline.
        
        Args:
            df (pd.DataFrame): Input dataset
            transform_to_long (bool): Whether to transform to long format
            add_daily_changes (bool): Whether to calculate daily changes
            add_time_features (bool): Whether to add time features
            aggregate_by_country (bool): Whether to aggregate by country
            
        Returns:
            pd.DataFrame: Fully preprocessed dataset
        """
        logger.info("Starting preprocessing pipeline")
        
        # Step 1: Clean missing values
        df_processed = self.clean_missing_values(df)
        
        # Step 2: Normalize country names
        df_processed = self.normalize_country_names(df_processed)
        
        # Step 3: Transform to long format if requested
        if transform_to_long:
            df_processed = self.transform_to_long_format(df_processed)
        
        # Step 4: Add time features
        if add_time_features and 'Date' in df_processed.columns:
            df_processed = self.add_time_features(df_processed)
        
        # Step 5: Calculate daily changes
        if add_daily_changes and 'Cases' in df_processed.columns:
            df_processed = self.calculate_daily_changes(df_processed)
        
        # Step 6: Aggregate by country if requested
        if aggregate_by_country:
            df_processed = self.aggregate_by_country(df_processed)
        
        logger.info("Preprocessing pipeline completed")
        logger.info(f"Final dataset shape: {df_processed.shape}")
        
        return df_processed


def main():
    """
    Example usage of the COVID19DataPreprocessor class.
    """
    # This would typically be used with real data
    # For demonstration, we'll create a simple example
    
    # Sample data structure (wide format)
    sample_data = {
        'Province/State': ['', 'New York', 'California'],
        'Country/Region': ['China', 'US', 'US'],
        'Lat': [30.9756, 40.7128, 36.7783],
        'Long': [112.2707, -74.0060, -119.4179],
        '1/22/20': [548, 0, 0],
        '1/23/20': [643, 0, 0],
        '1/24/20': [920, 0, 0]
    }
    
    df = pd.DataFrame(sample_data)
    print("Original data:")
    print(df)
    
    # Initialize preprocessor
    preprocessor = COVID19DataPreprocessor()
    
    # Run preprocessing pipeline
    df_processed = preprocessor.preprocess_pipeline(df)
    
    print("\nProcessed data:")
    print(df_processed.head(10))


if __name__ == "__main__":
    main()
