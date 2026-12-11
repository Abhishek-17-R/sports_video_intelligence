"""Analytics and reporting package."""
from src.analytics.report_generator import generate_reports
from src.analytics.statistics import compute_match_statistics

__all__ = ["compute_match_statistics", "generate_reports"]
