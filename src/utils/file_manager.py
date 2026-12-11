"""File management, JSON serialization, and per-video workspace helpers."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from config.settings import ensure_directories, get_settings


def sanitize_filename(name: str) -> str:
    """Convert an arbitrary filename stem into a safe Windows/POSIX slug."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("._")
    return cleaned or "video"


def compute_video_id(video_path: Path) -> str:
    """Compute a fast, deterministic cache identifier for a video file."""
    path = Path(video_path)
    stat = path.stat()
    hasher = hashlib.sha256()
    hasher.update(str(stat.st_size).encode("utf-8"))
    with path.open("rb") as fh:
        hasher.update(fh.read(1024 * 1024))
    short_hash = hasher.hexdigest()[:12]
    stem = sanitize_filename(path.stem)[:40]
    return f"{stem}_{short_hash}"


def compute_run_tag(config_dict: Dict[str, Any]) -> str:
    """Create a readable, deterministic run subfolder tag so Quick and Detailed runs stay isolated."""
    mode = "quick" if config_dict.get("sampling_mode", "uniform") == "uniform" else "detailed"
    start_s = int(round(float(config_dict.get("start_sec") or 0.0)))
    end_val = config_dict.get("end_sec")
    end_s = f"{int(round(float(end_val)))}s" if end_val is not None else "end"
    max_f = int(config_dict.get("max_frames") or 0)
    fps = float(config_dict.get("sample_fps") or 1.0)
    raw = json.dumps(
        {
            "sampling_mode": config_dict.get("sampling_mode"),
            "sample_fps": fps,
            "start_sec": config_dict.get("start_sec"),
            "end_sec": end_val,
            "max_frames": max_f,
            "processing_width": config_dict.get("processing_width"),
            "yolo_imgsz": config_dict.get("yolo_imgsz"),
            "confidence_threshold": config_dict.get("confidence_threshold"),
        },
        sort_keys=True,
    )
    short_h = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
    return f"{mode}_{start_s}s-{end_s}_f{max_f}_{short_h}"


def get_video_workspace(video_id: str, run_tag: str | None = None) -> Dict[str, Path]:
    """Create and return dedicated artifact directories for a video_id and optional run_tag."""
    settings = ensure_directories(get_settings())
    sub = f"{video_id}/{run_tag}" if run_tag else video_id
    paths = {
        "frames_dir": settings.extracted_frames_dir / sub,
        "audio_dir": settings.audio_dir / video_id,  # Reuse extracted audio across runs of same video
        "processed_dir": settings.processed_dir / sub,
        "indexes_dir": settings.indexes_dir / sub,
        "annotated_dir": settings.annotated_videos_dir / sub,
        "previews_dir": settings.previews_dir / sub,
        "reports_dir": settings.reports_dir / sub,
        "heatmaps_dir": settings.heatmaps_dir / sub,
        "exports_dir": settings.exports_dir / sub,
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


class _SafeJSONEncoder(json.JSONEncoder):
    """JSON encoder supporting Path and NumPy scalar/array types."""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, Path):
            return str(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def save_json(data: Any, output_path: Path) -> Path:
    """Write JSON data safely to disk with UTF-8 encoding."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, cls=_SafeJSONEncoder, ensure_ascii=False)
    return path


def load_json(input_path: Path) -> Any:
    """Load JSON data from disk."""
    with Path(input_path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def list_input_videos() -> List[Path]:
    """Return sorted list of supported video files in data/input_videos."""
    settings = ensure_directories(get_settings())
    videos: List[Path] = []
    for ext in settings.supported_video_extensions:
        videos.extend(settings.input_videos_dir.glob(f"*{ext}"))
    return sorted(set(videos), key=lambda p: p.name.lower())
