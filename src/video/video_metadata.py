"""Video metadata extraction using FFprobe and OpenCV fallback."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict

import cv2

from src.utils.file_manager import save_json
from src.utils.logging_config import get_logger

logger = get_logger("video.metadata")


def _parse_ratio(rate_str: str | None) -> float:
    if not rate_str or rate_str in {"0/0", "N/A"}:
        return 0.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        try:
            den_f = float(den)
            return float(num) / den_f if den_f > 0 else 0.0
        except ValueError:
            return 0.0
    try:
        return float(rate_str)
    except ValueError:
        return 0.0


def _probe_with_ffprobe(video_path: Path) -> Dict[str, Any]:
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return {}
    cmd = [
        ffprobe_bin,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
        if proc.returncode != 0 or not proc.stdout:
            return {}
        return json.loads(proc.stdout)
    except Exception as exc:
        logger.warning("ffprobe failed for %s: %s", video_path, exc)
        return {}


def extract_video_metadata(video_path: str | Path, save_to: Path | None = None) -> Dict[str, Any]:
    """Extract technical metadata for a video file using FFprobe and OpenCV."""
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")

    file_size = path.stat().st_size
    probe = _probe_with_ffprobe(path)

    video_stream = None
    audio_stream = None
    for stream in probe.get("streams", []):
        stype = stream.get("codec_type")
        if stype == "video" and video_stream is None:
            video_stream = stream
        elif stype == "audio" and audio_stream is None:
            audio_stream = stream

    fmt = probe.get("format", {})

    # OpenCV fallback/cross-check
    cap = cv2.VideoCapture(str(path))
    cv_width = cv_height = cv_frames = 0
    cv_fps = 0.0
    try:
        if cap.isOpened():
            cv_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            cv_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            cv_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            cv_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()

    width = int((video_stream or {}).get("width") or cv_width or 0)
    height = int((video_stream or {}).get("height") or cv_height or 0)
    fps = _parse_ratio((video_stream or {}).get("avg_frame_rate")) or _parse_ratio(
        (video_stream or {}).get("r_frame_rate")
    ) or cv_fps
    frame_count = int((video_stream or {}).get("nb_frames") or 0) or cv_frames

    duration_sec = 0.0
    for cand in ((video_stream or {}).get("duration"), fmt.get("duration")):
        if cand is not None:
            try:
                duration_sec = float(cand)
                break
            except (TypeError, ValueError):
                pass
    if duration_sec <= 0 and frame_count > 0 and fps > 0:
        duration_sec = frame_count / fps

    if frame_count <= 0 and duration_sec > 0 and fps > 0:
        frame_count = int(round(duration_sec * fps))

    metadata: Dict[str, Any] = {
        "filename": path.name,
        "file_path": str(path.resolve()),
        "file_size_bytes": file_size,
        "file_size_mb": round(file_size / (1024 * 1024), 2),
        "container_format": fmt.get("format_long_name") or path.suffix.lstrip(".").upper(),
        "duration_sec": round(duration_sec, 3),
        "fps": round(fps, 3),
        "width": width,
        "height": height,
        "resolution": f"{width}x{height}" if width and height else "unknown",
        "aspect_ratio": (video_stream or {}).get("display_aspect_ratio")
        or (f"{width}:{height}" if width and height else "unknown"),
        "frame_count": frame_count,
        "video_codec": (video_stream or {}).get("codec_name", "unknown"),
        "pixel_format": (video_stream or {}).get("pix_fmt", "unknown"),
        "bit_rate_kbps": round(float(fmt.get("bit_rate", 0) or 0) / 1000.0, 1),
        "has_audio": audio_stream is not None,
        "audio_codec": (audio_stream or {}).get("codec_name") if audio_stream else None,
        "audio_sample_rate": int((audio_stream or {}).get("sample_rate", 0) or 0) if audio_stream else 0,
        "audio_channels": int((audio_stream or {}).get("channels", 0) or 0) if audio_stream else 0,
    }

    if save_to is not None:
        save_json(metadata, save_to)

    return metadata
