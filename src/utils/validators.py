"""Input validation helpers for uploaded or local cricket videos."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import cv2

from config.settings import get_settings


@dataclass
class ValidationResult:
    """Outcome of video validation."""

    is_valid: bool
    path: Path
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    file_size_bytes: int = 0
    width: int = 0
    height: int = 0
    fps: float = 0.0
    frame_count: int = 0
    duration_sec: float = 0.0


def validate_video_file(
    video_path: str | Path,
    max_size_mb: Optional[int] = None,
) -> ValidationResult:
    """Validate that a file exists, has a supported video extension, and decodes frames."""
    settings = get_settings()
    path = Path(video_path)
    result = ValidationResult(is_valid=False, path=path)

    if not path.exists() or not path.is_file():
        result.errors.append(f"Video file does not exist: {path}")
        return result

    result.file_size_bytes = path.stat().st_size
    if result.file_size_bytes <= 0:
        result.errors.append("Video file is empty (0 bytes).")
        return result

    limit_mb = max_size_mb or settings.max_upload_size_mb
    size_mb = result.file_size_bytes / (1024 * 1024)
    if size_mb > limit_mb:
        result.errors.append(f"Video size ({size_mb:.1f} MB) exceeds limit ({limit_mb} MB).")
        return result

    if path.suffix.lower() not in settings.supported_video_extensions:
        result.errors.append(
            f"Unsupported video extension '{path.suffix}'. Supported: {', '.join(settings.supported_video_extensions)}"
        )
        return result

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            result.errors.append("OpenCV could not open the video file (file may be corrupted or codec unsupported).")
            return result

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            result.errors.append("Video opened, but failed to decode the first frame.")
            return result

        if width <= 0 or height <= 0:
            height, width = frame.shape[:2]

        if fps <= 0:
            result.warnings.append("Video FPS metadata missing or zero; defaulting to 25.0 FPS estimate.")
            fps = 25.0

        result.width = width
        result.height = height
        result.fps = fps
        result.frame_count = frame_count
        result.duration_sec = round(frame_count / fps, 3) if frame_count > 0 and fps > 0 else 0.0
        result.is_valid = True
        return result
    finally:
        cap.release()
