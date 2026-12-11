"""Application-wide settings and processing configuration."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _env_bool(key: str, default: bool) -> bool:
    raw = os.getenv(key)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class ProcessingConfig:
    """Configurable parameters for a video analysis pipeline run."""

    sampling_mode: str = "uniform"  # "uniform" (full-span distributed) or "dense_range" (fixed FPS in range)
    sample_fps: float = float(os.getenv("DEFAULT_SAMPLE_FPS", "1.0"))
    processing_width: int = int(os.getenv("DEFAULT_PROCESSING_WIDTH", "640"))
    max_frames: int = int(os.getenv("DEFAULT_MAX_FRAMES", "120"))
    confidence_threshold: float = float(os.getenv("DEFAULT_CONFIDENCE_THRESHOLD", "0.30"))
    iou_threshold: float = 0.45
    yolo_imgsz: int = 640
    detect_people: bool = True
    detect_coco_proxies: bool = True
    enable_small_object_tiling: bool = False
    tracker_mode: str = "auto"  # "auto", "bytetrack", or "iou_fallback"
    min_track_frames: int = 3
    max_track_time_gap_sec: float = 2.5
    yolo_model_name: str = "yolo11n.pt"
    whisper_model_size: str = os.getenv("WHISPER_MODEL_SIZE", "base")
    whisper_language: str | None = None  # None = automatic spoken language detection
    clip_model_name: str = os.getenv("CLIP_MODEL_NAME", "openai/clip-vit-base-patch32")
    clip_min_similarity: float = 0.20
    clip_dedup_threshold: float = 0.985
    device: str = os.getenv("DEVICE", "cpu")
    enable_detection: bool = True
    enable_tracking: bool = True
    enable_cricket_analytics: bool = True
    enable_audio: bool = _env_bool("ENABLE_AUDIO_TRANSCRIPTION", True)
    enable_transcription: bool = _env_bool("ENABLE_AUDIO_TRANSCRIPTION", True)
    enable_ast_audio_events: bool = True
    enable_clip_search: bool = _env_bool("ENABLE_CLIP_SEARCH", True)
    enable_annotated_video: bool = True
    use_cache: bool = True
    start_sec: float = 0.0
    end_sec: float | None = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Settings:
    """Filesystem paths and system-level limits."""

    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    input_videos_dir: Path = PROJECT_ROOT / "data" / "input_videos"
    extracted_frames_dir: Path = PROJECT_ROOT / "data" / "extracted_frames"
    audio_dir: Path = PROJECT_ROOT / "data" / "audio"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    indexes_dir: Path = PROJECT_ROOT / "data" / "indexes"
    models_dir: Path = PROJECT_ROOT / "models"
    outputs_dir: Path = PROJECT_ROOT / "outputs"
    annotated_videos_dir: Path = PROJECT_ROOT / "outputs" / "annotated_videos"
    previews_dir: Path = PROJECT_ROOT / "outputs" / "previews"
    reports_dir: Path = PROJECT_ROOT / "outputs" / "reports"
    heatmaps_dir: Path = PROJECT_ROOT / "outputs" / "heatmaps"
    exports_dir: Path = PROJECT_ROOT / "outputs" / "exports"
    supported_video_extensions: tuple[str, ...] = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v")
    max_upload_size_mb: int = 1024
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    default_processing: ProcessingConfig = field(default_factory=ProcessingConfig)


_SETTINGS: Settings | None = None


def ensure_directories(settings: Settings | None = None) -> Settings:
    """Ensure all required data, model, and output directories exist."""
    cfg = settings or get_settings()
    for path in (
        cfg.data_dir,
        cfg.input_videos_dir,
        cfg.extracted_frames_dir,
        cfg.audio_dir,
        cfg.processed_dir,
        cfg.indexes_dir,
        cfg.models_dir,
        cfg.outputs_dir,
        cfg.annotated_videos_dir,
        cfg.previews_dir,
        cfg.reports_dir,
        cfg.heatmaps_dir,
        cfg.exports_dir,
    ):
        path.mkdir(parents=True, exist_ok=True)
    return cfg


def get_settings() -> Settings:
    """Return singleton Settings instance."""
    global _SETTINGS
    if _SETTINGS is None:
        _SETTINGS = Settings()
    return _SETTINGS
