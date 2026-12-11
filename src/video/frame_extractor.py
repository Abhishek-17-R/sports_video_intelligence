"""Memory-safe sequential and interval-based video frame extraction."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple

import cv2
import numpy as np

from src.utils.logging_config import get_logger

logger = get_logger("video.frame_extractor")


def _resize_keep_aspect(frame: np.ndarray, target_width: int) -> np.ndarray:
    if target_width <= 0:
        return frame
    h, w = frame.shape[:2]
    if w <= target_width:
        return frame
    scale = target_width / float(w)
    new_h = max(2, int(round(h * scale)))
    # Ensure even height for H.264/MP4 compatibility
    if new_h % 2 != 0:
        new_h += 1
    return cv2.resize(frame, (target_width, new_h), interpolation=cv2.INTER_AREA)


def iter_video_frames(
    video_path: str | Path,
    sample_fps: float = 1.0,
    target_width: int = 640,
    max_frames: Optional[int] = 120,
    start_sec: float = 0.0,
    end_sec: Optional[float] = None,
    sampling_mode: str = "uniform",
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Generator[Tuple[int, int, float, np.ndarray], None, None]:
    """Yield (sample_index, source_frame_index, timestamp_sec, frame_bgr) without buffering video in RAM.

    - sampling_mode='uniform': distributes up to `max_frames` evenly across [start_sec, end_sec]
      (defaulting to the full video duration), using direct frame seeking for long spans.
    - sampling_mode='dense_range': samples sequentially at `sample_fps` within [start_sec, end_sec].
    """
    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video file: {path}")

    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if native_fps <= 0:
            native_fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        start_frame = max(0, int(round(start_sec * native_fps))) if start_sec > 0 else 0
        if end_sec is not None and end_sec > 0:
            end_frame = int(round(end_sec * native_fps))
            if total_frames > 0:
                end_frame = min(total_frames - 1, end_frame)
        elif total_frames > 0:
            end_frame = total_frames - 1
        else:
            end_frame = None

        use_uniform = (
            sampling_mode == "uniform"
            and max_frames is not None
            and max_frames > 0
            and end_frame is not None
            and end_frame >= start_frame
        )

        if use_uniform:
            span = end_frame - start_frame + 1
            count = min(int(max_frames), span)
            target_indices = np.unique(np.linspace(start_frame, end_frame, count, dtype=int))
            cur_pos = -1

            for sample_idx, target_idx in enumerate(target_indices):
                if cancel_check and cancel_check():
                    raise InterruptedError("Frame extraction cancelled by user.")

                t_idx = int(target_idx)
                if cur_pos < 0 or t_idx < cur_pos or (t_idx - cur_pos) > 8:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, t_idx)
                    cur_pos = t_idx
                else:
                    while cur_pos < t_idx:
                        if not cap.grab():
                            break
                        cur_pos += 1

                ok, frame = cap.read()
                if not ok or frame is None:
                    continue

                pos_after = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES) or (t_idx + 1)))
                actual_idx = max(0, pos_after - 1) if pos_after > 0 else t_idx
                pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                if pos_msec > 0 and t_idx > 0:
                    timestamp_sec = round(pos_msec / 1000.0, 3)
                else:
                    timestamp_sec = round(actual_idx / native_fps, 3)

                cur_pos = actual_idx + 1
                yield sample_idx, actual_idx, timestamp_sec, _resize_keep_aspect(frame, target_width)
            return

        # Dense sequential range sampling
        step = 1 if sample_fps <= 0 or sample_fps >= native_fps else max(1, int(round(native_fps / sample_fps)))
        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        frame_idx = start_frame
        sample_idx = 0

        while True:
            if cancel_check and cancel_check():
                raise InterruptedError("Frame extraction cancelled by user.")
            if max_frames is not None and sample_idx >= max_frames:
                break
            if end_frame is not None and frame_idx > end_frame:
                break

            ok, frame = cap.read()
            if not ok or frame is None:
                break

            if (frame_idx - start_frame) % step == 0:
                timestamp_sec = round(frame_idx / native_fps, 3)
                resized = _resize_keep_aspect(frame, target_width)
                yield sample_idx, frame_idx, timestamp_sec, resized
                sample_idx += 1

            frame_idx += 1
    finally:
        cap.release()


def extract_frames(
    video_path: str | Path,
    output_dir: str | Path,
    sample_fps: float = 1.0,
    target_width: int = 640,
    max_frames: Optional[int] = 120,
    start_sec: float = 0.0,
    end_sec: Optional[float] = None,
    sampling_mode: str = "uniform",
    jpeg_quality: int = 90,
    progress_cb: Optional[Callable[[int, Optional[int]], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> List[Dict[str, Any]]:
    """Extract sampled frames to disk with timestamped filenames and return frame manifest records."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Clear stale jpg frames in this specific video's extraction dir so re-runs stay consistent
    for stale in out_path.glob("frame_*.jpg"):
        try:
            stale.unlink()
        except OSError:
            pass

    manifest: List[Dict[str, Any]] = []
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]

    for sample_idx, source_idx, ts_sec, frame in iter_video_frames(
        video_path=video_path,
        sample_fps=sample_fps,
        target_width=target_width,
        max_frames=max_frames,
        start_sec=start_sec,
        end_sec=end_sec,
        sampling_mode=sampling_mode,
        cancel_check=cancel_check,
    ):
        filename = f"frame_{sample_idx:05d}_t{ts_sec:07.2f}s.jpg"
        frame_file = out_path / filename
        cv2.imwrite(str(frame_file), frame, encode_params)
        h, w = frame.shape[:2]
        manifest.append(
            {
                "sample_index": sample_idx,
                "source_frame_index": source_idx,
                "timestamp_sec": ts_sec,
                "filename": filename,
                "path": str(frame_file),
                "width": w,
                "height": h,
            }
        )
        if progress_cb is not None:
            progress_cb(sample_idx + 1, max_frames)

    logger.info("Extracted %d frames from %s into %s", len(manifest), video_path, out_path)
    return manifest
