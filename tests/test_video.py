"""Automated tests for video validation, metadata extraction, and frame extraction."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.utils.validators import validate_video_file
from src.video.frame_extractor import extract_frames
from src.video.video_metadata import extract_video_metadata


def _create_synthetic_video(path: Path, frames: int = 20, fps: float = 10.0, width: int = 320, height: int = 180) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    try:
        for i in range(frames):
            img = np.zeros((height, width, 3), dtype=np.uint8)
            img[:, :] = (34, 110, 34)  # Green pitch-like background
            x = 40 + i * 8
            cv2.rectangle(img, (x, 60), (x + 24, 130), (240, 240, 240), -1)
            writer.write(img)
    finally:
        writer.release()
    return path


def test_validate_video_valid_and_invalid(tmp_path: Path) -> None:
    vid = _create_synthetic_video(tmp_path / "sample.mp4")
    res = validate_video_file(vid)
    assert res.is_valid
    assert res.width == 320
    assert res.height == 180
    assert res.frame_count == 20

    missing = validate_video_file(tmp_path / "does_not_exist.mp4")
    assert not missing.is_valid

    bad_ext = tmp_path / "not_video.txt"
    bad_ext.write_text("hello", encoding="utf-8")
    assert not validate_video_file(bad_ext).is_valid

    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"corrupted-bytes-not-a-video")
    assert not validate_video_file(corrupt).is_valid


def test_extract_metadata_and_frames(tmp_path: Path) -> None:
    vid = _create_synthetic_video(tmp_path / "match.mp4", frames=20, fps=10.0, width=640, height=360)
    meta_json = tmp_path / "meta.json"
    meta = extract_video_metadata(vid, save_to=meta_json)
    assert meta["width"] == 640
    assert meta["height"] == 360
    assert meta["frame_count"] == 20
    assert meta["duration_sec"] >= 1.9
    assert meta_json.exists()

    frames_dir = tmp_path / "frames"
    manifest = extract_frames(vid, frames_dir, sample_fps=2.0, target_width=320, max_frames=10, sampling_mode="dense_range")
    assert len(manifest) == 4
    assert all(Path(f["path"]).exists() for f in manifest)
    assert all(f["width"] == 320 for f in manifest)
    assert "_t" in manifest[0]["filename"]


def test_uniform_full_duration_sampling_and_cancel(tmp_path: Path) -> None:
    import pytest

    vid = _create_synthetic_video(tmp_path / "long.mp4", frames=100, fps=10.0, width=320, height=180)
    manifest = extract_frames(
        vid,
        tmp_path / "uniform_frames",
        target_width=320,
        max_frames=10,
        sampling_mode="uniform",
    )
    assert len(manifest) == 10
    assert manifest[0]["timestamp_sec"] == 0.0
    assert manifest[-1]["timestamp_sec"] >= 9.0
    timestamps = [f["timestamp_sec"] for f in manifest]
    assert timestamps == sorted(timestamps)

    range_manifest = extract_frames(
        vid,
        tmp_path / "range_frames",
        sample_fps=2.0,
        target_width=320,
        max_frames=20,
        start_sec=3.0,
        end_sec=6.0,
        sampling_mode="dense_range",
    )
    assert len(range_manifest) >= 5
    assert all(2.9 <= f["timestamp_sec"] <= 6.1 for f in range_manifest)

    calls = 0

    def _cancel_after_two() -> bool:
        nonlocal calls
        calls += 1
        return calls > 2

    with pytest.raises(InterruptedError):
        extract_frames(vid, tmp_path / "cancelled", max_frames=10, sampling_mode="uniform", cancel_check=_cancel_after_two)
