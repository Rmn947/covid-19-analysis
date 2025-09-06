"""
COVID-19 Exploratory Data Analysis Module

This module provides comprehensive exploratory data analysis capabilities for COVID-19 datasets.
It includes statistical summaries, trend analysis, and insights generation.

Author: Your Name
Date: September 2025
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import logging
from datetime import datetime, timedelta
import warnings

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore', category=FutureWarning)


class COVID19EDA:
    """
    A comprehensive class for performing exploratory data analysis on COVID-19 data.
    
    This class provides methods for generating statistical summaries, analyzing trends,
    identifying patterns, and extracting insights from COVID-19 datasets.
    """
    
    def __init__(self):
        """Initialize the EDA analyzer."""
        self.summary_stats = {}
        self.trends = {}
        self.insights = []
    
    def basic_statistics(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate basic statistical summary of the dataset.
        
        Args:
            df (pd.DataFrame): Input dataset
            
        Returns:
            Dict[str, Any]: Dictionary containing basic statistics
        """
        logger.info("Generating basic statistics")
        
        stats = {
            'dataset_info': {
                'total_rows': len(df),
                'total_columns': len(df.columns),
                'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024**2,
                'date_range': None
            },
            'missing_values': df.isnull().sum().to_dict(),
            'data_types': df.dtypes.astype(str).to_dict(),
            'numeric_summary': {},
            'categorical_summary': {}
        }
        
        # Date range information
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
            stats['dataset_info']['date_range'] = {
                'start_date': df['Date'].min(),
                'end_date': df['Date'].max(),
                'total_days': (df['Date'].max() - df['Date'].min()).days
            }
        
        # Numeric columns analysis
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            stats['numeric_summary'] = df[numeric_cols].describe().to_dict()
        
        # Categorical columns analysis
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if col != 'Date':  # Skip date if it's still object type
                stats['categorical_summary'][col] = {
                    'unique_values': df[col].nunique(),
                    'top_values': df[col].value_counts().head().to_dict()
                }
        
        self.summary_stats = stats
        logger.info("Basic statistics generated successfully")
        return stats
    
    def analyze_global_trends(self, df: pd.DataFrame, 
                            value_col: str = 'Cases') -> Dict[str, Any]:
        """
        Analyze global trends in COVID-19 data.
        
        Args:
            df (pd.DataFrame): Input dataset
            value_col (str): Column containing case data
            
        Returns:
            Dict[str, Any]: Global trend analysis results
        """
        logger.info(f"Analyzing global trends for {value_col}")
        
        if 'Date' not in df.columns or value_col not in df.columns:
            logger.warning("Required columns not found for trend analysis")
            return {}
        
        # Aggregate data by date for global trends
        global_daily = df.groupby('Date')[value_col].sum().reset_index()
        global_daily = global_daily.sort_values('Date')
        
        trends = {
            'total_cases': {
                'current_total': global_daily[value_col].iloc[-1],
                'peak_date': global_daily.loc[global_daily[value_col].idxmax(), 'Date'],
                'peak_value': global_daily[value_col].max()
            },
            'daily_changes': {},
            'growth_analysis': {},
            'recent_trends': {}
        }
        
        # Calculate daily changes if we have cumulative data
        if f'Daily_{value_col}' in df.columns:
            daily_col = f'Daily_{value_col}'
            global_daily_new = df.groupby('Date')[daily_col].sum().reset_index()
            global_daily_new = global_daily_new.sort_values('Date')
            
            trends['daily_changes'] = {
                'peak_daily_date': global_daily_new.loc[global_daily_new[daily_col].idxmax(), 'Date'],
                'peak_daily_value': global_daily_new[daily_col].max(),
                'current_daily': global_daily_new[daily_col].iloc[-1],
                'average_daily_last_7_days': global_daily_new[daily_col].tail(7).mean(),
                'average_daily_last_30_days': global_daily_new[daily_col].tail(30).mean()
            }
        
        # Growth rate analysis
        if len(global_daily) > 1:
            # Calculate percentage change
            global_daily['pct_change'] = global_daily[value_col].pct_change() * 100
            
            trends['growth_analysis'] = {
                'average_growth_rate': global_daily['pct_change'].mean(),
                'max_growth_rate': global_daily['pct_change'].max(),
                'current_growth_rate': global_daily['pct_change'].iloc[-1],
                'declining_periods': len(global_daily[global_daily['pct_change'] < 0])
            }
        
        # Recent trends (last 30 days)
        if len(global_daily) >= 30:
            recent_data = global_daily.tail(30)
            recent_start = recent_data[value_col].iloc[0]
            recent_end = recent_data[value_col].iloc[-1]
            
            trends['recent_trends'] = {
                'last_30_days_change': recent_end - recent_start,
                'last_30_days_pct_change': ((recent_end - recent_start) / recent_start) * 100 if recent_start > 0 else 0,
                'trend_direction': 'Increasing' if recent_end > recent_start else 'Decreasing'
            }
        
        self.trends['global'] = trends
        logger.info("Global trend analysis completed")
        return trends
    
    def analyze_country_rankings(self, df: pd.DataFrame, 
                               value_col: str = 'Cases',
                               top_n: int = 20) -> Dict[str, Any]:
        """
        Analyze and rank countries by various metrics.
        
        Args:
            df (pd.DataFrame): Input dataset
            value_col (str): Column containing case data
            top_n (int): Number of top countries to analyze
            
        Returns:
            Dict[str, Any]: Country ranking analysis
        """
        logger.info(f"Analyzing country rankings for top {top_n} countries")
        
        if 'Country/Region' not in df.columns or value_col not in df.columns:
            logger.warning("Required columns not found for country analysis")
            return {}
        
        # Get latest data for each country
        latest_date = df['Date'].max() if 'Date' in df.columns else None
        
        if latest_date:
            latest_data = df[df['Date'] == latest_date]
        else:
            # If no date column, use the entire dataset
            latest_data = df
        
        # Aggregate by country
        country_totals = latest_data.groupby('Country/Region')[value_col].sum().reset_index()
        country_totals = country_totals.sort_values(value_col, ascending=False)
        
        rankings = {
            'top_countries_by_total': country_totals.head(top_n).to_dict('records'),
            'bottom_countries': country_totals.tail(10).to_dict('records'),
            'statistics': {
                'total_countries': len(country_totals),
                'countries_with_cases': len(country_totals[country_totals[value_col] > 0]),
                'median_cases': country_totals[value_col].median(),
                'mean_cases': country_totals[value_col].mean()
            }
        }
        
        # Daily changes analysis if available
        if f'Daily_{value_col}' in df.columns and latest_date:
            daily_col = f'Daily_{value_col}'
            country_daily = latest_data.groupby('Country/Region')[daily_col].sum().reset_index()
            country_daily = country_daily.sort_values(daily_col, ascending=False)
            
            rankings['top_countries_by_daily'] = country_daily.head(top_n).to_dict('records')
        
        # Growth rate analysis (if we have historical data)
        if 'Date' in df.columns and len(df['Date'].unique()) > 1:
            rankings['growth_analysis'] = self._analyze_country_growth_rates(df, value_col, top_n)
        
        logger.info("Country ranking analysis completed")
        return rankings
    
    def _analyze_country_growth_rates(self, df: pd.DataFrame, 
                                    value_col: str, 
                                    top_n: int) -> Dict[str, Any]:
        """
        Analyze growth rates for countries over time.
        
        Args:
            df (pd.DataFrame): Input dataset
            value_col (str): Column containing case data
            top_n (int): Number of countries to analyze
            
        Returns:
            Dict[str, Any]: Growth rate analysis
        """
        growth_analysis = {}
        
        # Get countries with most cases for analysis
        latest_date = df['Date'].max()
        latest_data = df[df['Date'] == latest_date]
        top_countries = (latest_data.groupby('Country/Region')[value_col]
                        .sum().nlargest(top_n).index.tolist())
        
        country_growth_rates = []
        
        for country in top_countries:
            country_data = df[df['Country/Region'] == country].copy()
            country_data = country_data.sort_values('Date')
            
            # Calculate growth rate over last 30 days
            if len(country_data) >= 30:
                recent_30 = country_data.tail(30)
                start_cases = recent_30[value_col].iloc[0]
                end_cases = recent_30[value_col].iloc[-1]
                
                if start_cases > 0:
                    growth_rate = ((end_cases - start_cases) / start_cases) * 100
                    country_growth_rates.append({
                        'Country': country,
                        'Growth_Rate_30_Days': growth_rate,
                        'Start_Cases': start_cases,
                        'End_Cases': end_cases
                    })
        
        if country_growth_rates:
            growth_df = pd.DataFrame(country_growth_rates)
            growth_analysis = {
                'fastest_growing': growth_df.nlargest(10, 'Growth_Rate_30_Days').to_dict('records'),
                'slowest_growing': growth_df.nsmallest(10, 'Growth_Rate_30_Days').to_dict('records'),
                'average_growth_rate': growth_df['Growth_Rate_30_Days'].mean()
            }
        
        return growth_analysis
    
    def analyze_temporal_patterns(self, df: pd.DataFrame, 
                                value_col: str = 'Cases') -> Dict[str, Any]:
        """
        Analyze temporal patterns in the data (weekly, monthly, seasonal).
        
        Args:
            df (pd.DataFrame): Input dataset
            value_col (str): Column containing case data
            
        Returns:
            Dict[str, Any]: Temporal pattern analysis
        """
        logger.info("Analyzing temporal patterns")
        
        if 'Date' not in df.columns:
            logger.warning("Date column not found for temporal analysis")
            return {}
        
        # Ensure we have time features
        if 'DayOfWeek' not in df.columns:
            df['DayOfWeek'] = pd.to_datetime(df['Date']).dt.dayofweek
            df['Month'] = pd.to_datetime(df['Date']).dt.month
            df['DayName'] = pd.to_datetime(df['Date']).dt.day_name()
            df['MonthName'] = pd.to_datetime(df['Date']).dt.month_name()
        
        patterns = {}
        
        # Weekly patterns
        if f'Daily_{value_col}' in df.columns:
            daily_col = f'Daily_{value_col}'
            weekly_pattern = df.groupby('DayOfWeek')[daily_col].mean().reset_index()
            weekly_pattern['DayName'] = weekly_pattern['DayOfWeek'].map({
                0: 'Monday', 1: 'Tuesday', 2: 'Wednesday', 3: 'Thursday',
                4: 'Friday', 5: 'Saturday', 6: 'Sunday'
            })
            
            patterns['weekly'] = {
                'day_with_highest_average': weekly_pattern.loc[weekly_pattern[daily_col].idxmax(), 'DayName'],
                'day_with_lowest_average': weekly_pattern.loc[weekly_pattern[daily_col].idxmin(), 'DayName'],
                'weekly_data': weekly_pattern.to_dict('records')
            }
        
        # Monthly patterns
        monthly_pattern = df.groupby('Month')[value_col].mean().reset_index()
        monthly_pattern['MonthName'] = monthly_pattern['Month'].map({
            1: 'January', 2: 'February', 3: 'March', 4: 'April',
            5: 'May', 6: 'June', 7: 'July', 8: 'August',
            9: 'September', 10: 'October', 11: 'November', 12: 'December'
        })
        
        patterns['monthly'] = {
            'peak_month': monthly_pattern.loc[monthly_pattern[value_col].idxmax(), 'MonthName'],
            'lowest_month': monthly_pattern.loc[monthly_pattern[value_col].idxmin(), 'MonthName'],
            'monthly_data': monthly_pattern.to_dict('records')
        }
        
        # Seasonal analysis (if we have enough data)
        df_temp = df.copy()
        df_temp['Season'] = df_temp['Month'].map({
            12: 'Winter', 1: 'Winter', 2: 'Winter',
            3: 'Spring', 4: 'Spring', 5: 'Spring',
            6: 'Summer', 7: 'Summer', 8: 'Summer',
            9: 'Fall', 10: 'Fall', 11: 'Fall'
        })
        
        seasonal_pattern = df_temp.groupby('Season')[value_col].mean().reset_index()
        patterns['seasonal'] = {
            'peak_season': seasonal_pattern.loc[seasonal_pattern[value_col].idxmax(), 'Season'],
            'lowest_season': seasonal_pattern.loc[seasonal_pattern[value_col].idxmin(), 'Season'],
            'seasonal_data': seasonal_pattern.to_dict('records')
        }
        
        logger.info("Temporal pattern analysis completed")
        return patterns
    
    def identify_outliers(self, df: pd.DataFrame, 
                         value_col: str = 'Cases',
                         method: str = 'iqr') -> Dict[str, Any]:
        """
        Identify outliers in the dataset using various methods.
        
        Args:
            df (pd.DataFrame): Input dataset
            value_col (str): Column to analyze for outliers
            method (str): Method to use ('iqr', 'zscore', 'isolation_forest')
            
        Returns:
            Dict[str, Any]: Outlier analysis results
        """
        logger.info(f"Identifying outliers using {method} method")
        
        if value_col not in df.columns:
            logger.warning(f"Column {value_col} not found for outlier analysis")
            return {}
        
        outliers = {}
        data = df[df[value_col] > 0][value_col]  # Only positive values
        
        if method == 'iqr':
            Q1 = data.quantile(0.25)
            Q3 = data.quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outlier_mask = (df[value_col] < lower_bound) | (df[value_col] > upper_bound)
            outlier_data = df[outlier_mask]
            
            outliers = {
                'method': 'IQR',
                'bounds': {'lower': lower_bound, 'upper': upper_bound},
                'outlier_count': len(outlier_data),
                'outlier_percentage': (len(outlier_data) / len(df)) * 100,
                'top_outliers': outlier_data.nlargest(10, value_col)[['Country/Region', value_col]].to_dict('records') if 'Country/Region' in df.columns else []
            }
        
        elif method == 'zscore':
            from scipy import stats
            z_scores = np.abs(stats.zscore(data))
            threshold = 3
            
            outlier_mask = z_scores > threshold
            outlier_indices = data[outlier_mask].index
            outlier_data = df.loc[outlier_indices]
            
            outliers = {
                'method': 'Z-Score',
                'threshold': threshold,
                'outlier_count': len(outlier_data),
                'outlier_percentage': (len(outlier_data) / len(df)) * 100,
                'top_outliers': outlier_data.nlargest(10, value_col)[['Country/Region', value_col]].to_dict('records') if 'Country/Region' in df.columns else []
            }
        
        logger.info(f"Found {outliers.get('outlier_count', 0)} outliers")
        return outliers
    
    def generate_insights(self, df: pd.DataFrame) -> List[str]:
        """
        Generate key insights from the analysis.
        
        Args:
            df (pd.DataFrame): Input dataset
            
        Returns:
            List[str]: List of key insights
        """
        logger.info("Generating insights from analysis")
        
        insights = []
        
        # Basic dataset insights
        if self.summary_stats:
            stats = self.summary_stats
            insights.append(f"Dataset contains {stats['dataset_info']['total_rows']:,} records across {stats['dataset_info']['total_columns']} columns")
            
            if stats['dataset_info']['date_range']:
                date_info = stats['dataset_info']['date_range']
                insights.append(f"Data spans {date_info['total_days']} days from {date_info['start_date'].strftime('%Y-%m-%d')} to {date_info['end_date'].strftime('%Y-%m-%d')}")
        
        # Global trend insights
        if 'global' in self.trends:
            global_trends = self.trends['global']
            if 'total_cases' in global_trends:
                total_info = global_trends['total_cases']
                insights.append(f"Total cases reached {total_info['current_total']:,} with peak on {total_info['peak_date'].strftime('%Y-%m-%d')}")
            
            if 'recent_trends' in global_trends and global_trends['recent_trends']:
                recent = global_trends['recent_trends']
                insights.append(f"Over the last 30 days, cases have been {recent['trend_direction'].lower()}")
        
        # Country-specific insights
        country_data = df.groupby('Country/Region')['Cases'].sum().sort_values(ascending=False) if 'Country/Region' in df.columns and 'Cases' in df.columns else None
        if country_data is not None and len(country_data) > 0:
            top_country = country_data.index[0]
            top_cases = country_data.iloc[0]
            insights.append(f"{top_country} has the highest total cases with {top_cases:,}")
            
            # Countries with cases
            countries_with_cases = len(country_data[country_data > 0])
            insights.append(f"{countries_with_cases} countries/regions have reported cases")
        
        # Data quality insights
        if self.summary_stats and 'missing_values' in self.summary_stats:
            total_missing = sum(self.summary_stats['missing_values'].values())
            if total_missing > 0:
                insights.append(f"Dataset has {total_missing} missing values that may need attention")
            else:
                insights.append("Dataset has no missing values - good data quality")
        
        self.insights = insights
        logger.info(f"Generated {len(insights)} insights")
        return insights
    
    def comprehensive_analysis(self, df: pd.DataFrame, 
                             value_col: str = 'Cases') -> Dict[str, Any]:
        """
        Run a comprehensive analysis combining all EDA methods.
        
        Args:
            df (pd.DataFrame): Input dataset
            value_col (str): Column containing case data
            
        Returns:
            Dict[str, Any]: Complete analysis results
        """
        logger.info("Running comprehensive EDA analysis")
        
        analysis_results = {
            'basic_statistics': self.basic_statistics(df),
            'global_trends': self.analyze_global_trends(df, value_col),
            'country_rankings': self.analyze_country_rankings(df, value_col),
            'temporal_patterns': self.analyze_temporal_patterns(df, value_col),
            'outliers': self.identify_outliers(df, value_col),
            'insights': self.generate_insights(df),
            'analysis_timestamp': datetime.now()
        }
        
        logger.info("Comprehensive EDA analysis completed")
        return analysis_results
    
    def export_analysis_report(self, analysis_results: Dict[str, Any], 
                             output_path: str) -> None:
        """
        Export analysis results to a structured text report.
        
        Args:
            analysis_results (Dict[str, Any]): Results from comprehensive_analysis
            output_path (str): Path to save the report
        """
        logger.info(f"Exporting analysis report to {output_path}")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("COVID-19 DATA ANALYSIS REPORT\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Analysis Date: {analysis_results['analysis_timestamp']}\n\n")
            
            # Basic Statistics
            f.write("BASIC STATISTICS\n")
            f.write("-" * 20 + "\n")
            stats = analysis_results['basic_statistics']
            f.write(f"Total Records: {stats['dataset_info']['total_rows']:,}\n")
            f.write(f"Total Columns: {stats['dataset_info']['total_columns']}\n")
            if stats['dataset_info']['date_range']:
                date_range = stats['dataset_info']['date_range']
                f.write(f"Date Range: {date_range['start_date']} to {date_range['end_date']}\n")
            f.write("\n")
            
            # Key Insights
            f.write("KEY INSIGHTS\n")
            f.write("-" * 15 + "\n")
            for i, insight in enumerate(analysis_results['insights'], 1):
                f.write(f"{i}. {insight}\n")
            f.write("\n")
            
            # Global Trends
            if analysis_results['global_trends']:
                f.write("GLOBAL TRENDS\n")
                f.write("-" * 15 + "\n")
                trends = analysis_results['global_trends']
                if 'total_cases' in trends:
                    total = trends['total_cases']
                    f.write(f"Current Total Cases: {total['current_total']:,}\n")
                    f.write(f"Peak Date: {total['peak_date']}\n")
                    f.write(f"Peak Value: {total['peak_value']:,}\n")
                f.write("\n")
            
            # Country Rankings
            if analysis_results['country_rankings'] and 'top_countries_by_total' in analysis_results['country_rankings']:
                f.write("TOP 10 COUNTRIES BY TOTAL CASES\n")
                f.write("-" * 35 + "\n")
                for i, country in enumerate(analysis_results['country_rankings']['top_countries_by_total'][:10], 1):
                    f.write(f"{i}. {country['Country/Region']}: {country.get('Cases', 0):,}\n")
                f.write("\n")
        
        logger.info("Analysis report exported successfully")


def main():
    """
    Example usage of the COVID19EDA class.
    """
    # This would typically be used with real preprocessed data
    print("COVID-19 EDA Module")
    print("This module provides comprehensive exploratory data analysis capabilities.")
    print("Use it after loading and preprocessing your COVID-19 data.")


if __name__ == "__main__":
    main()
