"""
COVID-19 Machine Learning Module

This module provides machine learning capabilities for COVID-19 data analysis.
It includes time series forecasting, trend prediction, and classification models.

Author: Your Name
Date: September 2025
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, TimeSeriesSplit
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.pipeline import Pipeline
import joblib
from typing import Dict, List, Optional, Tuple, Any, Union
import logging
import os
import warnings
from datetime import datetime, timedelta

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)


class COVID19MLPredictor:
    """
    A comprehensive class for machine learning analysis of COVID-19 data.
    
    This class provides methods for time series forecasting, trend prediction,
    and various regression models to analyze and predict COVID-19 patterns.
    """
    
    def __init__(self, output_dir: str = "output/models"):
        """
        Initialize the ML predictor.
        
        Args:
            output_dir (str): Directory to save trained models
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        self.models = {}
        self.scalers = {}
        self.feature_columns = []
        self.target_column = ""
        self.model_performance = {}
    
    def prepare_features(self, df: pd.DataFrame, 
                        target_col: str = 'Cases',
                        lag_days: List[int] = [1, 3, 7, 14],
                        rolling_windows: List[int] = [3, 7, 14]) -> pd.DataFrame:
        """
        Prepare features for machine learning models.
        
        This method creates lag features, rolling averages, and other engineered features
        that are useful for time series prediction.
        
        Args:
            df (pd.DataFrame): Input dataset
            target_col (str): Target column for prediction
            lag_days (List[int]): Days for lag features
            rolling_windows (List[int]): Window sizes for rolling averages
            
        Returns:
            pd.DataFrame: Dataset with engineered features
        """
        logger.info("Preparing features for machine learning")
        
        # Ensure data is sorted by date within each group
        if 'Country/Region' in df.columns and 'Date' in df.columns:
            df = df.sort_values(['Country/Region', 'Date']).reset_index(drop=True)
        elif 'Date' in df.columns:
            df = df.sort_values('Date').reset_index(drop=True)
        
        df_features = df.copy()
        
        # Group by country if the column exists
        group_col = 'Country/Region' if 'Country/Region' in df.columns else None
        
        # Create lag features
        logger.info(f"Creating lag features for days: {lag_days}")
        for lag in lag_days:
            if group_col:
                df_features[f'{target_col}_lag_{lag}'] = (
                    df_features.groupby(group_col)[target_col].shift(lag)
                )
            else:
                df_features[f'{target_col}_lag_{lag}'] = df_features[target_col].shift(lag)
        
        # Create rolling averages
        logger.info(f"Creating rolling averages for windows: {rolling_windows}")
        for window in rolling_windows:
            if group_col:
                df_features[f'{target_col}_rolling_{window}'] = (
                    df_features.groupby(group_col)[target_col]
                    .rolling(window=window, min_periods=1).mean()
                    .reset_index(level=0, drop=True)
                )
            else:
                df_features[f'{target_col}_rolling_{window}'] = (
                    df_features[target_col].rolling(window=window, min_periods=1).mean()
                )
        
        # Create growth rate features
        if group_col:
            df_features[f'{target_col}_pct_change'] = (
                df_features.groupby(group_col)[target_col].pct_change()
            )
        else:
            df_features[f'{target_col}_pct_change'] = df_features[target_col].pct_change()
        
        # Create difference features
        for lag in [1, 7]:
            if group_col:
                df_features[f'{target_col}_diff_{lag}'] = (
                    df_features.groupby(group_col)[target_col].diff(lag)
                )
            else:
                df_features[f'{target_col}_diff_{lag}'] = df_features[target_col].diff(lag)
        
        # Time-based features (if not already present)
        if 'Date' in df_features.columns:
            if 'DaysSinceStart' not in df_features.columns:
                min_date = df_features['Date'].min()
                df_features['DaysSinceStart'] = (df_features['Date'] - min_date).dt.days
            
            if 'DayOfWeek' not in df_features.columns:
                df_features['DayOfWeek'] = df_features['Date'].dt.dayofweek
            
            if 'Month' not in df_features.columns:
                df_features['Month'] = df_features['Date'].dt.month
            
            if 'Quarter' not in df_features.columns:
                df_features['Quarter'] = df_features['Date'].dt.quarter
        
        # Create seasonal features
        if 'DaysSinceStart' in df_features.columns:
            df_features['sin_yearly'] = np.sin(2 * np.pi * df_features['DaysSinceStart'] / 365.25)
            df_features['cos_yearly'] = np.cos(2 * np.pi * df_features['DaysSinceStart'] / 365.25)
            df_features['sin_weekly'] = np.sin(2 * np.pi * df_features['DaysSinceStart'] / 7)
            df_features['cos_weekly'] = np.cos(2 * np.pi * df_features['DaysSinceStart'] / 7)
        
        # Fill NaN values created by lag and rolling features
        df_features = df_features.fillna(0)
        
        logger.info(f"Feature engineering completed. Dataset shape: {df_features.shape}")
        return df_features
    
    def select_features(self, df: pd.DataFrame, 
                       target_col: str = 'Cases',
                       exclude_cols: Optional[List[str]] = None) -> List[str]:
        """
        Select relevant features for machine learning.
        
        Args:
            df (pd.DataFrame): Input dataset with features
            target_col (str): Target column name
            exclude_cols (Optional[List[str]]): Columns to exclude from features
            
        Returns:
            List[str]: List of selected feature column names
        """
        if exclude_cols is None:
            exclude_cols = ['Date', 'Country/Region', 'Province/State', 
                          'Lat', 'Long', 'MonthName', 'DayName']
        
        # Get all numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Remove target column and excluded columns
        feature_cols = [col for col in numeric_cols 
                       if col != target_col and col not in exclude_cols]
        
        logger.info(f"Selected {len(feature_cols)} features for modeling")
        self.feature_columns = feature_cols
        self.target_column = target_col
        
        return feature_cols
    
    def prepare_train_test_data(self, df: pd.DataFrame,
                               target_col: str = 'Cases',
                               test_size: float = 0.2,
                               time_based_split: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame, 
                                                                     pd.Series, pd.Series]:
        """
        Prepare training and testing datasets.
        
        Args:
            df (pd.DataFrame): Input dataset
            target_col (str): Target column name
            test_size (float): Proportion of data for testing
            time_based_split (bool): Whether to use time-based splitting
            
        Returns:
            Tuple of X_train, X_test, y_train, y_test
        """
        logger.info("Preparing train/test data")
        
        # Select features
        feature_cols = self.select_features(df, target_col)
        
        # Prepare feature matrix and target vector
        X = df[feature_cols].copy()
        y = df[target_col].copy()
        
        # Remove rows with NaN values
        valid_mask = ~(X.isnull().any(axis=1) | y.isnull())
        X = X[valid_mask]
        y = y[valid_mask]
        
        if time_based_split and 'Date' in df.columns:
            # Time-based split: use earlier data for training, later for testing
            df_clean = df[valid_mask].reset_index(drop=True)
            split_date = df_clean['Date'].quantile(1 - test_size)
            
            train_mask = df_clean['Date'] <= split_date
            test_mask = df_clean['Date'] > split_date
            
            X_train = X[train_mask]
            X_test = X[test_mask]
            y_train = y[train_mask]
            y_test = y[test_mask]
            
            logger.info(f"Time-based split: train data up to {split_date}")
        else:
            # Random split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )
        
        logger.info(f"Training set size: {X_train.shape[0]}, Test set size: {X_test.shape[0]}")
        return X_train, X_test, y_train, y_test
    
    def train_linear_models(self, X_train: pd.DataFrame, y_train: pd.Series,
                           X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
        """
        Train and evaluate linear regression models.
        
        Args:
            X_train (pd.DataFrame): Training features
            y_train (pd.Series): Training target
            X_test (pd.DataFrame): Test features
            y_test (pd.Series): Test target
            
        Returns:
            Dict[str, Any]: Model performance results
        """
        logger.info("Training linear regression models")
        
        models = {
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(alpha=1.0, random_state=42),
            'Lasso Regression': Lasso(alpha=1.0, random_state=42)
        }
        
        results = {}
        
        for name, model in models.items():
            logger.info(f"Training {name}")
            
            # Create pipeline with scaling
            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('model', model)
            ])
            
            # Train the model
            pipeline.fit(X_train, y_train)
            
            # Make predictions
            y_pred_train = pipeline.predict(X_train)
            y_pred_test = pipeline.predict(X_test)
            
            # Calculate metrics
            train_metrics = self._calculate_metrics(y_train, y_pred_train)
            test_metrics = self._calculate_metrics(y_test, y_pred_test)
            
            results[name] = {
                'model': pipeline,
                'train_metrics': train_metrics,
                'test_metrics': test_metrics,
                'predictions': {
                    'train': y_pred_train,
                    'test': y_pred_test
                }
            }
            
            # Save the model
            model_path = os.path.join(self.output_dir, f"{name.lower().replace(' ', '_')}_model.joblib")
            joblib.dump(pipeline, model_path)
            logger.info(f"Model saved to {model_path}")
        
        self.models.update(results)
        return results
    
    def train_ensemble_models(self, X_train: pd.DataFrame, y_train: pd.Series,
                            X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
        """
        Train and evaluate ensemble models.
        
        Args:
            X_train (pd.DataFrame): Training features
            y_train (pd.Series): Training target
            X_test (pd.DataFrame): Test features
            y_test (pd.Series): Test target
            
        Returns:
            Dict[str, Any]: Model performance results
        """
        logger.info("Training ensemble models")
        
        models = {
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
        }
        
        results = {}
        
        for name, model in models.items():
            logger.info(f"Training {name}")
            
            # Create pipeline with scaling (though tree-based models don't always need it)
            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('model', model)
            ])
            
            # Train the model
            pipeline.fit(X_train, y_train)
            
            # Make predictions
            y_pred_train = pipeline.predict(X_train)
            y_pred_test = pipeline.predict(X_test)
            
            # Calculate metrics
            train_metrics = self._calculate_metrics(y_train, y_pred_train)
            test_metrics = self._calculate_metrics(y_test, y_pred_test)
            
            # Feature importance (for tree-based models)
            if hasattr(model, 'feature_importances_'):
                feature_importance = pd.DataFrame({
                    'feature': self.feature_columns,
                    'importance': model.feature_importances_
                }).sort_values('importance', ascending=False)
            else:
                feature_importance = None
            
            results[name] = {
                'model': pipeline,
                'train_metrics': train_metrics,
                'test_metrics': test_metrics,
                'feature_importance': feature_importance,
                'predictions': {
                    'train': y_pred_train,
                    'test': y_pred_test
                }
            }
            
            # Save the model
            model_path = os.path.join(self.output_dir, f"{name.lower().replace(' ', '_')}_model.joblib")
            joblib.dump(pipeline, model_path)
            logger.info(f"Model saved to {model_path}")
        
        self.models.update(results)
        return results
    
    def _calculate_metrics(self, y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Calculate regression metrics.
        
        Args:
            y_true (pd.Series): True values
            y_pred (np.ndarray): Predicted values
            
        Returns:
            Dict[str, float]: Dictionary of metrics
        """
        metrics = {
            'mae': mean_absolute_error(y_true, y_pred),
            'mse': mean_squared_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'r2': r2_score(y_true, y_pred)
        }
        
        # Calculate MAPE (Mean Absolute Percentage Error)
        # Avoid division by zero
        y_true_nonzero = y_true[y_true != 0]
        y_pred_nonzero = y_pred[y_true != 0]
        
        if len(y_true_nonzero) > 0:
            mape = np.mean(np.abs((y_true_nonzero - y_pred_nonzero) / y_true_nonzero)) * 100
            metrics['mape'] = mape
        else:
            metrics['mape'] = np.inf
        
        return metrics
    
    def time_series_cross_validation(self, df: pd.DataFrame,
                                   target_col: str = 'Cases',
                                   n_splits: int = 5) -> Dict[str, Any]:
        """
        Perform time series cross-validation.
        
        Args:
            df (pd.DataFrame): Input dataset
            target_col (str): Target column name
            n_splits (int): Number of cross-validation splits
            
        Returns:
            Dict[str, Any]: Cross-validation results
        """
        logger.info(f"Performing time series cross-validation with {n_splits} splits")
        
        # Prepare features
        df_features = self.prepare_features(df, target_col)
        feature_cols = self.select_features(df_features, target_col)
        
        X = df_features[feature_cols]
        y = df_features[target_col]
        
        # Remove rows with NaN values
        valid_mask = ~(X.isnull().any(axis=1) | y.isnull())
        X = X[valid_mask]
        y = y[valid_mask]
        
        # Time series split
        tscv = TimeSeriesSplit(n_splits=n_splits)
        
        # Models to test
        models = {
            'Linear Regression': Pipeline([('scaler', StandardScaler()), 
                                         ('model', LinearRegression())]),
            'Ridge Regression': Pipeline([('scaler', StandardScaler()), 
                                        ('model', Ridge(alpha=1.0, random_state=42))]),
            'Random Forest': Pipeline([('scaler', StandardScaler()), 
                                     ('model', RandomForestRegressor(n_estimators=50, random_state=42))])
        }
        
        cv_results = {}
        
        for name, model in models.items():
            logger.info(f"Cross-validating {name}")
            
            # Perform cross-validation
            scores = cross_val_score(model, X, y, cv=tscv, 
                                   scoring='neg_mean_squared_error', n_jobs=-1)
            
            cv_results[name] = {
                'scores': -scores,  # Convert back to positive RMSE
                'mean_rmse': np.sqrt(-scores.mean()),
                'std_rmse': np.sqrt(scores.std()),
                'best_score': np.sqrt(-scores.max())
            }
        
        return cv_results
    
    def forecast_future(self, df: pd.DataFrame,
                       target_col: str = 'Cases',
                       days_ahead: int = 30,
                       model_name: str = 'Random Forest') -> pd.DataFrame:
        """
        Make future predictions using trained models.
        
        Args:
            df (pd.DataFrame): Input dataset
            target_col (str): Target column name
            days_ahead (int): Number of days to forecast
            model_name (str): Name of the model to use for forecasting
            
        Returns:
            pd.DataFrame: Future predictions
        """
        logger.info(f"Forecasting {days_ahead} days ahead using {model_name}")
        
        if model_name not in self.models:
            logger.error(f"Model {model_name} not found. Available models: {list(self.models.keys())}")
            return pd.DataFrame()
        
        model = self.models[model_name]['model']
        
        # Prepare the latest data point
        df_features = self.prepare_features(df, target_col)
        feature_cols = self.feature_columns
        
        # Get the latest complete record
        latest_data = df_features.dropna(subset=feature_cols).tail(1)
        
        if latest_data.empty:
            logger.error("No complete data available for forecasting")
            return pd.DataFrame()
        
        # Generate future dates
        last_date = df['Date'].max() if 'Date' in df.columns else pd.Timestamp.now()
        future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), 
                                   periods=days_ahead, freq='D')
        
        predictions = []
        current_features = latest_data[feature_cols].values.flatten()
        
        for i, future_date in enumerate(future_dates):
            # Make prediction
            pred = model.predict(current_features.reshape(1, -1))[0]
            predictions.append({
                'Date': future_date,
                'Predicted_Cases': max(0, pred),  # Ensure non-negative predictions
                'Day_Ahead': i + 1
            })
            
            # Note: For more sophisticated forecasting, you would update the features
            # based on the prediction and create new lag features. This is a simplified version.
        
        forecast_df = pd.DataFrame(predictions)
        logger.info(f"Generated {len(forecast_df)} future predictions")
        
        return forecast_df
    
    def generate_model_report(self, output_path: str) -> None:
        """
        Generate a comprehensive model performance report.
        
        Args:
            output_path (str): Path to save the report
        """
        logger.info(f"Generating model report at {output_path}")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("COVID-19 MACHINE LEARNING MODEL REPORT\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Report Generated: {datetime.now()}\n\n")
            
            # Feature information
            f.write("FEATURE INFORMATION\n")
            f.write("-" * 20 + "\n")
            f.write(f"Target Column: {self.target_column}\n")
            f.write(f"Number of Features: {len(self.feature_columns)}\n")
            f.write("Features Used:\n")
            for i, feature in enumerate(self.feature_columns, 1):
                f.write(f"  {i}. {feature}\n")
            f.write("\n")
            
            # Model performance
            f.write("MODEL PERFORMANCE\n")
            f.write("-" * 18 + "\n")
            
            for model_name, model_info in self.models.items():
                f.write(f"\n{model_name.upper()}\n")
                f.write("-" * len(model_name) + "\n")
                
                # Training metrics
                train_metrics = model_info['train_metrics']
                f.write("Training Metrics:\n")
                f.write(f"  R² Score: {train_metrics['r2']:.4f}\n")
                f.write(f"  RMSE: {train_metrics['rmse']:.2f}\n")
                f.write(f"  MAE: {train_metrics['mae']:.2f}\n")
                f.write(f"  MAPE: {train_metrics['mape']:.2f}%\n")
                
                # Test metrics
                test_metrics = model_info['test_metrics']
                f.write("Test Metrics:\n")
                f.write(f"  R² Score: {test_metrics['r2']:.4f}\n")
                f.write(f"  RMSE: {test_metrics['rmse']:.2f}\n")
                f.write(f"  MAE: {test_metrics['mae']:.2f}\n")
                f.write(f"  MAPE: {test_metrics['mape']:.2f}%\n")
                
                # Feature importance (if available)
                if 'feature_importance' in model_info and model_info['feature_importance'] is not None:
                    f.write("Top 10 Important Features:\n")
                    top_features = model_info['feature_importance'].head(10)
                    for idx, row in top_features.iterrows():
                        f.write(f"  {row['feature']}: {row['importance']:.4f}\n")
                
                f.write("\n")
        
        logger.info("Model report generated successfully")
    
    def comprehensive_ml_analysis(self, df: pd.DataFrame,
                                target_col: str = 'Cases',
                                test_size: float = 0.2) -> Dict[str, Any]:
        """
        Run a comprehensive machine learning analysis.
        
        Args:
            df (pd.DataFrame): Input dataset
            target_col (str): Target column name
            test_size (float): Proportion of data for testing
            
        Returns:
            Dict[str, Any]: Complete analysis results
        """
        logger.info("Running comprehensive ML analysis")
        
        # Prepare features
        df_features = self.prepare_features(df, target_col)
        
        # Prepare train/test data
        X_train, X_test, y_train, y_test = self.prepare_train_test_data(
            df_features, target_col, test_size
        )
        
        # Train linear models
        linear_results = self.train_linear_models(X_train, y_train, X_test, y_test)
        
        # Train ensemble models
        ensemble_results = self.train_ensemble_models(X_train, y_train, X_test, y_test)
        
        # Perform cross-validation
        cv_results = self.time_series_cross_validation(df, target_col)
        
        # Generate forecasts
        forecasts = {}
        for model_name in self.models.keys():
            forecast = self.forecast_future(df, target_col, days_ahead=30, model_name=model_name)
            forecasts[model_name] = forecast
        
        # Generate report
        report_path = os.path.join(self.output_dir, "ml_analysis_report.txt")
        self.generate_model_report(report_path)
        
        analysis_results = {
            'linear_models': linear_results,
            'ensemble_models': ensemble_results,
            'cross_validation': cv_results,
            'forecasts': forecasts,
            'feature_columns': self.feature_columns,
            'target_column': self.target_column,
            'model_report_path': report_path
        }
        
        logger.info("Comprehensive ML analysis completed")
        return analysis_results


def main():
    """
    Example usage of the COVID19MLPredictor class.
    """
    print("COVID-19 Machine Learning Module")
    print("This module provides comprehensive ML capabilities for COVID-19 data analysis.")
    print("Use it with preprocessed time series data to build predictive models.")


if __name__ == "__main__":
    main()
