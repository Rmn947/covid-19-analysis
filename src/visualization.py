"""
COVID-19 Data Visualization Module

Static (matplotlib/seaborn) and interactive (Plotly) charts with
non-blocking display and automatic saving to output folders.
"""
from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from plotly.subplots import make_subplots

try:
    from config import CONFIG
except Exception:  # Fallback if CONFIG isn't available in import path
    CONFIG = None  # type: ignore

from .utils import make_path, save_matplotlib, save_plotly

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

plt.style.use("seaborn-v0_8")
sns.set_palette("husl")


class COVID19Visualizer:
    """Create and save COVID-19 visualizations.

    - Matplotlib figures are closed after save (non-blocking)
    - Plotly figures are saved to HTML and PNG (if kaleido is installed)
    """

    def __init__(self, output_dir: Optional[str] = None) -> None:
        self.output_dir = output_dir or (CONFIG.paths.figures_dir if CONFIG else "output/figures")
        os.makedirs(self.output_dir, exist_ok=True)
        self.show_static = CONFIG.analysis_options.show_plots if CONFIG else False
        self.show_interactive = CONFIG.analysis_options.show_interactive if CONFIG else False
        self.palette = [
            "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
            "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
        ]

    # -------------------- helpers --------------------
    @staticmethod
    def _has_cols(df: pd.DataFrame, cols: List[str]) -> bool:
        missing = [c for c in cols if c not in df.columns]
        if missing:
            logger.warning("Missing columns: %s", missing)
            return False
        return True

    # -------------------- static plots --------------------
    def plot_global_trends(self, df: pd.DataFrame, value_col: str = "Cases", title: str = "Global Trends", save_path: Optional[str] = None) -> None:
        if not self._has_cols(df, ["Date", value_col]):
            return
        daily = df.groupby("Date")[value_col].sum().reset_index().sort_values("Date")
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(daily["Date"], daily[value_col], color=self.palette[0], linewidth=2)
        ax.set(title=title, xlabel="Date", ylabel=f"Total {value_col}")
        ax.ticklabel_format(style="plain", axis="y")
        plt.xticks(rotation=45)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        save_matplotlib(fig, save_path or make_path(self.output_dir, "global_trends.png"), show=self.show_static)

    def plot_daily_changes(self, df: pd.DataFrame, value_col: str = "Daily_Cases", title: str = "Daily Changes", save_path: Optional[str] = None) -> None:
        if not self._has_cols(df, ["Date", value_col]):
            return
        daily = df.groupby("Date")[value_col].sum().reset_index().sort_values("Date")
        fig, ax = plt.subplots(figsize=(14, 6))
        colors = [self.palette[0] if x >= 0 else "#d62728" for x in daily[value_col]]
        ax.bar(daily["Date"], daily[value_col], color=colors, alpha=0.75, width=1)
        ax.set(title=title, xlabel="Date", ylabel=value_col)
        plt.xticks(rotation=45)
        ax.grid(True, alpha=0.3)
        if len(daily) > 7:
            daily["MA_7"] = daily[value_col].rolling(7).mean()
            ax.plot(daily["Date"], daily["MA_7"], color=self.palette[1], linewidth=2, label="7-day MA")
            ax.legend()
        plt.tight_layout()
        save_matplotlib(fig, save_path or make_path(self.output_dir, "daily_changes.png"), show=self.show_static)

    def plot_country_comparison(self, df: pd.DataFrame, countries: List[str], value_col: str = "Cases", title: str = "Country Comparison", save_path: Optional[str] = None) -> None:
        if not self._has_cols(df, ["Date", "Country/Region", value_col]):
            return
        subset = df[df["Country/Region"].isin(countries)]
        if subset.empty:
            logger.warning("No data for selected countries")
            return
        fig, ax = plt.subplots(figsize=(12, 8))
        for i, c in enumerate(countries):
            cdf = subset[subset["Country/Region"] == c]
            if cdf.empty:
                continue
            series = cdf.groupby("Date")[value_col].sum().reset_index().sort_values("Date")
            ax.plot(series["Date"], series[value_col], marker="o", markersize=3, linewidth=2, color=self.palette[i % len(self.palette)], label=c)
        ax.set(title=title, xlabel="Date", ylabel=f"Total {value_col}")
        ax.ticklabel_format(style="plain", axis="y")
        plt.xticks(rotation=45)
        ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        save_matplotlib(fig, save_path or make_path(self.output_dir, "country_comparison.png"), show=self.show_static)

    def plot_top_countries_bar(self, df: pd.DataFrame, value_col: str = "Cases", top_n: int = 20, title: str = "Top Countries", save_path: Optional[str] = None) -> None:
        if not self._has_cols(df, ["Country/Region", value_col]):
            return
        latest = df[df["Date"] == df["Date"].max()] if "Date" in df.columns else df
        totals = latest.groupby("Country/Region")[value_col].sum().reset_index().sort_values(value_col, ascending=True).tail(top_n)
        fig, ax = plt.subplots(figsize=(10, max(8, top_n * 0.4)))
        bars = ax.barh(totals["Country/Region"], totals[value_col], color=self.palette[0], alpha=0.85)
        ax.set(title=title, xlabel=f"Total {value_col}", ylabel="Country/Region")
        ax.ticklabel_format(style="plain", axis="x")
        for b in bars:
            w = b.get_width()
            ax.text(w, b.get_y() + b.get_height()/2, f"{int(w):,}", ha="left", va="center", fontsize=9)
        ax.grid(True, alpha=0.3, axis="x")
        plt.tight_layout()
        save_matplotlib(fig, save_path or make_path(self.output_dir, "top_countries.png"), show=self.show_static)

    def plot_heatmap_by_month(self, df: pd.DataFrame, value_col: str = "Daily_Cases", countries: Optional[List[str]] = None, title: str = "Monthly Heatmap", save_path: Optional[str] = None) -> None:
        if not self._has_cols(df, ["Country/Region", value_col, "Month"]):
            return
        if countries is None:
            countries = df.groupby("Country/Region")[value_col].sum().nlargest(15).index.tolist()
        hdf = df[df["Country/Region"].isin(countries)]
        monthly = hdf.groupby(["Country/Region", "Month"])[value_col].mean().reset_index()
        mat = monthly.pivot(index="Country/Region", columns="Month", values=value_col)
        fig, ax = plt.subplots(figsize=(12, max(6, len(countries) * 0.4)))
        sns.heatmap(mat, annot=True, fmt=".0f", cmap="YlOrRd", cbar_kws={"label": f"Avg {value_col}"}, ax=ax)
        ax.set(title=title, xlabel="Month", ylabel="Country/Region")
        try:
            month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
            ax.set_xticklabels([month_names[int(i) - 1] for i in mat.columns])
        except Exception:
            pass
        plt.tight_layout()
        save_matplotlib(fig, save_path or make_path(self.output_dir, "monthly_heatmap.png"), show=self.show_static)

    # -------------------- interactive --------------------
    def create_interactive_dashboard(self, df: pd.DataFrame, value_col: str = "Cases", countries: Optional[List[str]] = None, save_path: Optional[str] = None) -> None:
        # Filter data to 2018-2025 range to avoid old date artifacts
        if "Date" in df.columns:
            df = df.copy()
            df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
            # Filter to reasonable COVID-19 timeframe (2018-2025)
            df = df[(df['Date'] >= '2018-01-01') & (df['Date'] <= '2025-12-31')]
            logger.info(f"Filtered data to 2018-2025: {df.shape} rows, date range: {df['Date'].min()} to {df['Date'].max()}")
        
        if countries is None:
            if "Country/Region" in df.columns:
                countries = df.groupby("Country/Region")[value_col].sum().nlargest(10).index.tolist()
            else:
                logger.warning("No countries specified and Country/Region missing")
                return
        
        fig = make_subplots(
            rows=2, cols=2, 
            subplot_titles=("Global Trends", "Daily Changes", "Country Comparison", "Top Countries"),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        if "Date" in df.columns:
            g = df.groupby("Date")[value_col].sum().reset_index().sort_values("Date")
            fig.add_scatter(x=g["Date"], y=g[value_col], mode="lines", name="Global Total", row=1, col=1)
        dcol = f"Daily_{value_col}"
        if dcol in df.columns and "Date" in df.columns:
            dg = df.groupby("Date")[dcol].sum().reset_index().sort_values("Date")
            fig.add_bar(x=dg["Date"], y=dg[dcol], name="Daily New Cases", row=1, col=2)
        if "Date" in df.columns and "Country/Region" in df.columns:
            for i, c in enumerate(countries[:5]):
                cdf = df[df["Country/Region"] == c].groupby("Date")[value_col].sum().reset_index()
                fig.add_scatter(x=cdf["Date"], y=cdf[value_col], mode="lines+markers", name=c, row=2, col=1)
        if "Country/Region" in df.columns:
            latest = df[df["Date"] == df["Date"].max()] if "Date" in df.columns else df
            totals = latest.groupby("Country/Region")[value_col].sum().nlargest(10)
            fig.add_bar(x=totals.values, y=totals.index, orientation="h", name="Total Cases", row=2, col=2)
        fig.update_layout(
            title_text="COVID-19 Interactive Dashboard (2018-2025)", 
            title_x=0.5, 
            showlegend=True, 
            height=800, 
            template="plotly_white"
        )
        html_path = save_path or make_path(self.output_dir, "interactive_dashboard.html")
        save_plotly(fig, html_path, png_path=html_path.replace(".html", ".png"), show=self.show_interactive)

    # -------------------- report --------------------
    def create_comprehensive_report(self, df: pd.DataFrame, value_col: str = "Cases", countries: Optional[List[str]] = None, output_prefix: str = "covid19_analysis") -> Dict[str, str]:
        created: Dict[str, str] = {}
        if countries is None and "Country/Region" in df.columns:
            countries = df.groupby("Country/Region")[value_col].sum().nlargest(10).index.tolist()
        if "Date" in df.columns:
            p = os.path.join(self.output_dir, f"{output_prefix}_global_trends.png"); self.plot_global_trends(df, value_col, save_path=p); created["global_trends"] = p
        dcol = f"Daily_{value_col}"
        if dcol in df.columns:
            p = os.path.join(self.output_dir, f"{output_prefix}_daily_changes.png"); self.plot_daily_changes(df, dcol, save_path=p); created["daily_changes"] = p
        if countries and "Country/Region" in df.columns:
            p = os.path.join(self.output_dir, f"{output_prefix}_country_comparison.png"); self.plot_country_comparison(df, countries[:5], value_col, save_path=p); created["country_comparison"] = p
        if "Country/Region" in df.columns:
            p = os.path.join(self.output_dir, f"{output_prefix}_top_countries.png"); self.plot_top_countries_bar(df, value_col, save_path=p); created["top_countries"] = p
        if "Month" in df.columns and "Country/Region" in df.columns:
            p = os.path.join(self.output_dir, f"{output_prefix}_monthly_heatmap.png"); self.plot_heatmap_by_month(df, dcol if dcol in df.columns else value_col, countries, save_path=p); created["monthly_heatmap"] = p
        p = os.path.join(self.output_dir, f"{output_prefix}_dashboard.html"); self.create_interactive_dashboard(df, value_col, countries, save_path=p); created["interactive_dashboard_html"] = p; created["interactive_dashboard_png"] = p.replace(".html", ".png")
        return created


def main() -> None:
    print("Visualization module ready")


if __name__ == "__main__":
    main()
