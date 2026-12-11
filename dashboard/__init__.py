"""Streamlit dashboard views package."""
from dashboard.audio_analysis import render_audio_analysis
from dashboard.cricket_analytics import render_cricket_analytics
from dashboard.overview import render_overview
from dashboard.reports import render_reports
from dashboard.semantic_search import render_semantic_search
from dashboard.tracking import render_tracking
from dashboard.video_analysis import render_video_analysis

__all__ = [
    "render_overview",
    "render_video_analysis",
    "render_tracking",
    "render_cricket_analytics",
    "render_audio_analysis",
    "render_semantic_search",
    "render_reports",
]
