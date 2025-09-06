"""
COVID-19 Data Analysis Package

This package provides comprehensive tools for COVID-19 data analysis including:
- Data loading and preprocessing
- Exploratory data analysis
- Visualization
- Machine learning models

Author: Your Name
Date: September 2025
"""

from .data_loader import COVID19DataLoader
from .data_preprocessor import COVID19DataPreprocessor
from .eda import COVID19EDA
from .visualization import COVID19Visualizer
from .ml_models import COVID19MLPredictor

__version__ = "1.0.0"
__author__ = "Your Name"

__all__ = [
    'COVID19DataLoader',
    'COVID19DataPreprocessor', 
    'COVID19EDA',
    'COVID19Visualizer',
    'COVID19MLPredictor'
]
