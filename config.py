"""
Central configuration for the COVID-19 Analysis project.

Edit these values to customize paths, data sources, and behavior. This
Python-based config keeps everything in one place and is importable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List
import os


def _p(path: str) -> str:
    """Resolve a project-relative path and ensure its directory exists when used.
    Note: Callers should create dirs as needed; see ensure_dirs below.
    """
    return os.path.normpath(path)


@dataclass
class Paths:
    data_dir: str = _p("data")
    raw_dir: str = _p("data/raw")
    processed_dir: str = _p("data/processed")
    output_root: str = _p("output")
    figures_dir: str = _p("output/figures")
    data_output_dir: str = _p("output/data")
    models_dir: str = _p("output/models")
    results_dir: str = _p("output/results")


@dataclass
class DataSources:
    confirmed_global: str = (
        "https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/"
        "csse_covid_19_data/csse_covid_19_time_series/"
        "time_series_covid19_confirmed_global.csv"
    )
    deaths_global: str = (
        "https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/"
        "csse_covid_19_data/csse_covid_19_time_series/"
        "time_series_covid19_deaths_global.csv"
    )
    recovered_global: str = (
        "https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/"
        "csse_covid_19_data/csse_covid_19_time_series/"
        "time_series_covid19_recovered_global.csv"
    )
    us_confirmed: str = (
        "https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/"
        "csse_covid_19_data/csse_covid_19_time_series/"
        "time_series_covid19_confirmed_US.csv"
    )
    vaccinations_owid: str = (
        "https://raw.githubusercontent.com/owid/covid-19-data/master/public/data/vaccinations/vaccinations.csv"
    )


@dataclass
class AnalysisOptions:
    run_eda: bool = True
    create_visualizations: bool = True
    run_ml_analysis: bool = True
    export_results: bool = True
    show_plots: bool = False  # Non-blocking: save only by default
    show_interactive: bool = False  # Plotly .show(); default off for CI/headless


@dataclass
class MLOptions:
    target_column: str = "Cases"
    test_size: float = 0.2
    forecast_days: int = 30


@dataclass
class CacheOptions:
    enable_cache: bool = True
    max_cache_age_days: int = 2  # Skip re-download if file is fresh


@dataclass
class AppConfig:
    paths: Paths = field(default_factory=Paths)
    data_sources: DataSources = field(default_factory=DataSources)
    analysis_options: AnalysisOptions = field(default_factory=AnalysisOptions)
    ml_options: MLOptions = field(default_factory=MLOptions)
    cache: CacheOptions = field(default_factory=CacheOptions)
    target_countries: List[str] = field(
        default_factory=lambda: [
            "United States",
            "India",
            "Brazil",
            "Russia",
            "United Kingdom",
            "France",
            "Germany",
            "Italy",
            "Spain",
            "Turkey",
        ]
    )
    datasets_to_load: List[str] = field(
        default_factory=lambda: [
            "global_daily",
            "global_deaths",
            # recovered dataset may be deprecated in JHU repo; keep optional
            "global_recovered",
            "vaccinations",
        ]
    )


def ensure_dirs(cfg: AppConfig) -> None:
    os.makedirs(cfg.paths.raw_dir, exist_ok=True)
    os.makedirs(cfg.paths.processed_dir, exist_ok=True)
    os.makedirs(cfg.paths.figures_dir, exist_ok=True)
    os.makedirs(cfg.paths.data_output_dir, exist_ok=True)
    os.makedirs(cfg.paths.models_dir, exist_ok=True)
    os.makedirs(cfg.paths.results_dir, exist_ok=True)


# A single exportable config instance
CONFIG = AppConfig()
