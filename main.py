"""
COVID-19 Data Analysis - Main Entry Point

This script serves as the main entry point for the COVID-19 data analysis pipeline.
It orchestrates the entire analysis workflow from data loading to machine learning.

Usage:
    python main.py [--config config.json] [--country COUNTRY] [--quick]

Author: Your Name
Date: September 2025
"""

import argparse
import json
import logging
import os
import sys
import pandas as pd
from datetime import datetime
from typing import Dict, List, Optional

# Add src directory to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data_loader import COVID19DataLoader
from src.data_preprocessor import COVID19DataPreprocessor
from src.eda import COVID19EDA
from src.visualization import COVID19Visualizer
from src.ml_models import COVID19MLPredictor
from config import CONFIG, ensure_dirs

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('covid19_analysis.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class COVID19AnalysisPipeline:
    """
    Main pipeline class that orchestrates the entire COVID-19 data analysis workflow.
    
    This class coordinates data loading, preprocessing, analysis, visualization,
    and machine learning to provide a comprehensive analysis of COVID-19 data.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the analysis pipeline.
        
        Args:
            config (Optional[Dict]): Configuration dictionary
        """
        self.config = config or self._get_default_config()
        
        # Initialize components
        self.data_loader = COVID19DataLoader(data_dir=self.config['data_dir'])
        self.preprocessor = COVID19DataPreprocessor()
        self.eda_analyzer = COVID19EDA()
        self.visualizer = COVID19Visualizer(output_dir=self.config['viz_output_dir'])
        self.ml_predictor = COVID19MLPredictor(output_dir=self.config['model_output_dir'])
        
        # Data storage
        self.raw_data = {}
        self.processed_data = {}
        self.analysis_results = {}
        
        logger.info("COVID-19 Analysis Pipeline initialized")
    
    def _get_default_config(self) -> Dict:
        """
        Get default configuration settings.
        
        Returns:
            Dict: Default configuration
        """
        # Adapt legacy dict-based config to centralized CONFIG
        ensure_dirs(CONFIG)
        return {
            'data_dir': CONFIG.paths.data_dir,
            'viz_output_dir': CONFIG.paths.figures_dir,
            'model_output_dir': CONFIG.paths.models_dir,
            'results_output_dir': CONFIG.paths.results_dir,
            'datasets_to_load': CONFIG.datasets_to_load,
            'target_countries': CONFIG.target_countries,
            'analysis_options': {
                'run_eda': CONFIG.analysis_options.run_eda,
                'create_visualizations': CONFIG.analysis_options.create_visualizations,
                'run_ml_analysis': CONFIG.analysis_options.run_ml_analysis,
                'export_results': CONFIG.analysis_options.export_results,
            },
            'ml_options': {
                'target_column': CONFIG.ml_options.target_column,
                'test_size': CONFIG.ml_options.test_size,
                'forecast_days': CONFIG.ml_options.forecast_days,
            },
        }
    
    def load_data(self, datasets: Optional[List[str]] = None) -> Dict[str, any]:
        """
        Load COVID-19 datasets.
        
        Args:
            datasets (Optional[List[str]]): List of datasets to load
            
        Returns:
            Dict[str, any]: Loaded datasets
        """
        logger.info("Starting data loading phase")
        
        datasets = datasets or self.config['datasets_to_load']
        
        for dataset_name in datasets:
            try:
                logger.info(f"Loading dataset: {dataset_name}")
                df = self.data_loader.load_data(dataset_name, download_if_missing=True)
                self.raw_data[dataset_name] = df
                logger.info(f"Successfully loaded {dataset_name}: {df.shape}")
                
            except Exception as e:
                logger.error(f"Failed to load dataset {dataset_name}: {e}")
                continue
        
        logger.info(f"Data loading completed. Loaded {len(self.raw_data)} datasets")
        return self.raw_data
    
    def preprocess_data(self) -> Dict[str, any]:
        """
        Preprocess all loaded datasets.
        
        Returns:
            Dict[str, any]: Preprocessed datasets
        """
        logger.info("Starting data preprocessing phase")
        
        for dataset_name, df in self.raw_data.items():
            try:
                logger.info(f"Preprocessing dataset: {dataset_name}")
                
                # Run preprocessing pipeline
                df_processed = self.preprocessor.preprocess_pipeline(
                    df,
                    transform_to_long=True,
                    add_daily_changes=True,
                    add_time_features=True,
                    aggregate_by_country=False
                )
                
                self.processed_data[dataset_name] = df_processed
                logger.info(f"Successfully preprocessed {dataset_name}: {df_processed.shape}")
                
            except Exception as e:
                logger.error(f"Failed to preprocess dataset {dataset_name}: {e}")
                continue
        
        logger.info(f"Data preprocessing completed for {len(self.processed_data)} datasets")
        return self.processed_data
    
    def run_exploratory_analysis(self, dataset_name: str = 'global_daily') -> Dict[str, any]:
        """
        Run exploratory data analysis.
        
        Args:
            dataset_name (str): Name of the dataset to analyze
            
        Returns:
            Dict[str, any]: EDA results
        """
        logger.info(f"Starting exploratory data analysis for {dataset_name}")
        
        if dataset_name not in self.processed_data:
            logger.error(f"Dataset {dataset_name} not found in processed data")
            return {}
        
        df = self.processed_data[dataset_name]
        
        try:
            # Run comprehensive EDA
            eda_results = self.eda_analyzer.comprehensive_analysis(df, value_col='Cases')
            self.analysis_results['eda'] = eda_results
            
            # Export EDA report
            report_path = os.path.join(self.config['results_output_dir'], 'eda_report.txt')
            os.makedirs(self.config['results_output_dir'], exist_ok=True)
            self.eda_analyzer.export_analysis_report(eda_results, report_path)
            
            logger.info("Exploratory data analysis completed successfully")
            return eda_results
            
        except Exception as e:
            logger.error(f"Failed to run exploratory analysis: {e}")
            return {}
    
    def create_visualizations(self, dataset_name: str = 'global_daily') -> Dict[str, str]:
        """
        Create comprehensive visualizations.
        
        Args:
            dataset_name (str): Name of the dataset to visualize
            
        Returns:
            Dict[str, str]: Paths to created visualization files
        """
        logger.info(f"Starting visualization creation for {dataset_name}")
        
        if dataset_name not in self.processed_data:
            logger.error(f"Dataset {dataset_name} not found in processed data")
            return {}
        
        df = self.processed_data[dataset_name]
        
        try:
            # Create comprehensive visualization report
            viz_files = self.visualizer.create_comprehensive_report(
                df,
                value_col='Cases',
                countries=self.config['target_countries'],
                output_prefix='covid19_analysis'
            )
            
            self.analysis_results['visualizations'] = viz_files
            logger.info(f"Created {len(viz_files)} visualizations")
            return viz_files
            
        except Exception as e:
            logger.error(f"Failed to create visualizations: {e}")
            return {}
    
    def run_machine_learning(self, dataset_name: str = 'global_daily') -> Dict[str, any]:
        """
        Run machine learning analysis.
        
        Args:
            dataset_name (str): Name of the dataset to analyze
            
        Returns:
            Dict[str, any]: ML analysis results
        """
        logger.info(f"Starting machine learning analysis for {dataset_name}")
        
        if dataset_name not in self.processed_data:
            logger.error(f"Dataset {dataset_name} not found in processed data")
            return {}
        
        df = self.processed_data[dataset_name]
        
        # Filter to focus on countries with significant data for ML
        country_totals = df.groupby('Country/Region')['Cases'].sum().nlargest(20)
        df_ml = df[df['Country/Region'].isin(country_totals.index)]
        
        try:
            # Run comprehensive ML analysis
            ml_results = self.ml_predictor.comprehensive_ml_analysis(
                df_ml,
                target_col=self.config['ml_options']['target_column'],
                test_size=self.config['ml_options']['test_size']
            )
            
            self.analysis_results['machine_learning'] = ml_results
            logger.info("Machine learning analysis completed successfully")
            return ml_results
            
        except Exception as e:
            logger.error(f"Failed to run machine learning analysis: {e}")
            return {}
    
    def export_results(self) -> None:
        """
        Export analysis results to various formats.
        """
        logger.info("Exporting analysis results")
        
        results_dir = self.config['results_output_dir']
        os.makedirs(results_dir, exist_ok=True)
        
        try:
            # Export processed data to CSV
            for dataset_name, df in self.processed_data.items():
                csv_path = os.path.join(results_dir, f'{dataset_name}_processed.csv')
                df.to_csv(csv_path, index=False)
                logger.info(f"Exported processed data to {csv_path}")
            
            # Export summary statistics
            if 'eda' in self.analysis_results:
                eda_results = self.analysis_results['eda']
                
                # Export country rankings
                if 'country_rankings' in eda_results and 'top_countries_by_total' in eda_results['country_rankings']:
                    rankings_df = pd.DataFrame(eda_results['country_rankings']['top_countries_by_total'])
                    rankings_path = os.path.join(results_dir, 'top_countries_rankings.csv')
                    rankings_df.to_csv(rankings_path, index=False)
                    logger.info(f"Exported country rankings to {rankings_path}")
            
            # Export ML predictions
            if 'machine_learning' in self.analysis_results and 'forecasts' in self.analysis_results['machine_learning']:
                forecasts = self.analysis_results['machine_learning']['forecasts']
                for model_name, forecast_df in forecasts.items():
                    if not forecast_df.empty:
                        forecast_path = os.path.join(results_dir, f'{model_name.lower().replace(" ", "_")}_forecast.csv')
                        forecast_df.to_csv(forecast_path, index=False)
                        logger.info(f"Exported {model_name} forecasts to {forecast_path}")
            
            # Create summary report
            self._create_summary_report()
            
            logger.info("Results export completed successfully")
            
        except Exception as e:
            logger.error(f"Failed to export results: {e}")
    
    def _create_summary_report(self) -> None:
        """
        Create a comprehensive summary report.
        """
        report_path = os.path.join(self.config['results_output_dir'], 'analysis_summary.txt')
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("COVID-19 DATA ANALYSIS - COMPREHENSIVE SUMMARY REPORT\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # Data Overview
            f.write("DATA OVERVIEW\n")
            f.write("-" * 15 + "\n")
            f.write(f"Datasets Loaded: {list(self.raw_data.keys())}\n")
            f.write(f"Datasets Processed: {list(self.processed_data.keys())}\n\n")
            
            for dataset_name, df in self.processed_data.items():
                f.write(f"{dataset_name}:\n")
                f.write(f"  - Shape: {df.shape}\n")
                f.write(f"  - Date Range: {df['Date'].min()} to {df['Date'].max()}\n" if 'Date' in df.columns else "")
                f.write(f"  - Countries: {df['Country/Region'].nunique()}\n" if 'Country/Region' in df.columns else "")
                f.write("\n")
            
            # Key Insights
            if 'eda' in self.analysis_results and 'insights' in self.analysis_results['eda']:
                f.write("KEY INSIGHTS\n")
                f.write("-" * 12 + "\n")
                for i, insight in enumerate(self.analysis_results['eda']['insights'], 1):
                    f.write(f"{i}. {insight}\n")
                f.write("\n")
            
            # Visualizations Created
            if 'visualizations' in self.analysis_results:
                f.write("VISUALIZATIONS CREATED\n")
                f.write("-" * 22 + "\n")
                for viz_type, path in self.analysis_results['visualizations'].items():
                    f.write(f"- {viz_type}: {os.path.basename(path)}\n")
                f.write("\n")
            
            # Machine Learning Results
            if 'machine_learning' in self.analysis_results:
                ml_results = self.analysis_results['machine_learning']
                f.write("MACHINE LEARNING RESULTS\n")
                f.write("-" * 25 + "\n")
                
                # Model performance summary
                if 'linear_models' in ml_results:
                    f.write("Linear Models Performance (Test R²):\n")
                    for model_name, model_info in ml_results['linear_models'].items():
                        r2_score = model_info['test_metrics']['r2']
                        f.write(f"  - {model_name}: {r2_score:.4f}\n")
                    f.write("\n")
                
                if 'ensemble_models' in ml_results:
                    f.write("Ensemble Models Performance (Test R²):\n")
                    for model_name, model_info in ml_results['ensemble_models'].items():
                        r2_score = model_info['test_metrics']['r2']
                        f.write(f"  - {model_name}: {r2_score:.4f}\n")
                    f.write("\n")
            
            # Configuration Used
            f.write("CONFIGURATION USED\n")
            f.write("-" * 18 + "\n")
            f.write(f"Target Countries: {self.config['target_countries']}\n")
            f.write(f"ML Target Column: {self.config['ml_options']['target_column']}\n")
            f.write(f"Test Size: {self.config['ml_options']['test_size']}\n")
            f.write(f"Forecast Days: {self.config['ml_options']['forecast_days']}\n")
        
        logger.info(f"Summary report created at {report_path}")
    
    def run_full_pipeline(self, quick_mode: bool = False) -> None:
        """
        Run the complete analysis pipeline.
        
        Args:
            quick_mode (bool): If True, skip some time-consuming analyses
        """
        logger.info("Starting full COVID-19 analysis pipeline")
        start_time = datetime.now()
        
        try:
            # Step 1: Load data
            self.load_data()
            
            # Step 2: Preprocess data
            self.preprocess_data()
            
            # Step 3: Run EDA
            if self.config['analysis_options']['run_eda']:
                self.run_exploratory_analysis()
            
            # Step 4: Create visualizations
            if self.config['analysis_options']['create_visualizations']:
                self.create_visualizations()
            
            # Step 5: Run ML analysis (skip in quick mode)
            if self.config['analysis_options']['run_ml_analysis'] and not quick_mode:
                self.run_machine_learning()
            
            # Step 6: Export results
            if self.config['analysis_options']['export_results']:
                self.export_results()
            
            end_time = datetime.now()
            duration = end_time - start_time
            
            logger.info(f"Full pipeline completed successfully in {duration}")
            print(f"\n🎉 COVID-19 Analysis Pipeline Completed Successfully! 🎉")
            print(f"⏱️  Total execution time: {duration}")
            print(f"📊 Check the 'output' directory for all results and visualizations")
            
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            print(f"\n❌ Pipeline failed: {e}")
            print("Check the log file for detailed error information.")


def load_config(config_path: str) -> Dict:
    """
    Load configuration from JSON file.
    
    Args:
        config_path (str): Path to configuration file
        
    Returns:
        Dict: Configuration dictionary
    """
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        logger.info(f"Configuration loaded from {config_path}")
        return config
    except Exception as e:
        logger.error(f"Failed to load configuration from {config_path}: {e}")
        return {}


def main():
    """
    Main function to run the COVID-19 analysis pipeline.
    """
    parser = argparse.ArgumentParser(description='COVID-19 Data Analysis Pipeline')
    parser.add_argument('--config', type=str, help='Path to configuration JSON file')
    parser.add_argument('--country', type=str, help='Focus analysis on specific country')
    parser.add_argument('--quick', action='store_true', help='Run in quick mode (skip ML analysis)')
    parser.add_argument('--no-download', action='store_true', help='Skip data download, use local files only')
    parser.add_argument('--dashboard', action='store_true', help='Launch Streamlit dashboard instead of running pipeline')
    
    args = parser.parse_args()
    
    # Load configuration
    config = {}
    if args.config and os.path.exists(args.config):
        config = load_config(args.config)
    
    # Override config with command line arguments
    if args.country:
        if 'target_countries' not in config:
            config['target_countries'] = []
        if args.country not in config['target_countries']:
            config['target_countries'].insert(0, args.country)
    
    # Launch dashboard if requested
    if args.dashboard:
        # Run Streamlit app
        try:
            import subprocess, sys as _sys
            app_path = os.path.join(os.path.dirname(__file__), 'streamlit_app.py')
            print("📊 Launching Streamlit dashboard in a new process...")
            subprocess.run([_sys.executable, '-m', 'streamlit', 'run', app_path], check=False)
            return
        except Exception as e:
            logger.error(f"Failed to launch Streamlit dashboard: {e}")
            print(f"Failed to launch Streamlit: {e}")

    # Initialize and run pipeline
    pipeline = COVID19AnalysisPipeline(config)

    print("🦠 COVID-19 Data Analysis Pipeline Starting...")
    print("=" * 50)

    if args.quick:
        print("🚀 Running in QUICK mode (ML analysis will be skipped)")

    pipeline.run_full_pipeline(quick_mode=args.quick)


if __name__ == "__main__":
    main()
