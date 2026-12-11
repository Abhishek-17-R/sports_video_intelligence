"""Audio extraction from video files via FFmpeg."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

from src.utils.logging_config import get_logger

logger = get_logger("audio.extractor")


def _video_has_audio_stream(video_path: Path) -> bool:
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return True  # Let ffmpeg attempt extraction
    try:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_streams",
                "-select_streams",
                "a",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            return False
        payload = json.loads(proc.stdout)
        return len(payload.get("streams", [])) > 0
    except Exception:
        return True


def extract_audio(
    video_path: str | Path,
    output_wav_path: str | Path,
    sample_rate: int = 16000,
    start_sec: float = 0.0,
    end_sec: Optional[float] = None,
) -> Dict[str, Any]:
    """Extract mono PCM WAV audio from a video file using FFmpeg.

    Handles videos without audio streams gracefully without raising.
    """
    src = Path(video_path)
    dst = Path(output_wav_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    if not src.exists():
        return {"has_audio": False, "status": "error", "error": f"Video not found: {src}", "audio_path": None}

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return {"has_audio": False, "status": "unavailable", "error": "FFmpeg executable not found on PATH.", "audio_path": None}

    if not _video_has_audio_stream(src):
        logger.info("No audio stream found in %s", src.name)
        return {"has_audio": False, "status": "no_audio_stream", "error": None, "audio_path": None}

    cmd = [ffmpeg_bin, "-y"]
    if start_sec > 0:
        cmd.extend(["-ss", str(start_sec)])
    if end_sec is not None and end_sec > start_sec:
        cmd.extend(["-t", str(end_sec - start_sec)])
    cmd.extend([
        "-i",
        str(src),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        str(dst),
    ])
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
        if proc.returncode != 0 or not dst.exists() or dst.stat().st_size == 0:
            err = (proc.stderr or "").strip().splitlines()[-1:] or ["FFmpeg audio extraction failed."]
            return {"has_audio": False, "status": "error", "error": err[0], "audio_path": None}

        return {
            "has_audio": True,
            "status": "ok",
            "audio_path": str(dst),
            "sample_rate": sample_rate,
            "channels": 1,
            "file_size_bytes": dst.stat().st_size,
            "error": None,
        }
    except Exception as exc:
        logger.exception("Audio extraction failed for %s", src)
        return {"has_audio": False, "status": "error", "error": str(exc), "audio_path": None}
