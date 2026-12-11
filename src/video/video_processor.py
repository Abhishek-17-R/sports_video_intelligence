"""High-level video processing coordinator."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np

from config.settings import ProcessingConfig
from src.utils.file_manager import compute_video_id, get_video_workspace, save_json
from src.utils.logging_config import get_logger
from src.utils.validators import ValidationResult, validate_video_file
from src.video.frame_extractor import extract_frames
from src.video.video_metadata import extract_video_metadata

logger = get_logger("video.processor")


@dataclass
class VideoProcessingResult:
    """Structured result from validating, inspecting, and sampling a video."""

    video_id: str
    validation: ValidationResult
    metadata: Dict[str, Any]
    frames: List[Dict[str, Any]]
    workspace: Dict[str, Path]
    preview_grid_path: Optional[Path] = None
    summary: Dict[str, Any] = field(default_factory=dict)


def _create_preview_grid(frames: List[Dict[str, Any]], output_path: Path, max_tiles: int = 9) -> Optional[Path]:
    """Generate a compact 3x3 preview contact sheet from extracted frames."""
    if not frames:
        return None
    indices = np.linspace(0, len(frames) - 1, min(max_tiles, len(frames)), dtype=int)
    tiles: List[np.ndarray] = []
    tile_w, tile_h = 320, 180

    for idx in indices:
        img = cv2.imread(frames[idx]["path"])
        if img is None:
            continue
        resized = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        ts_label = f"t={frames[idx]['timestamp_sec']:.1f}s"
        cv2.rectangle(resized, (6, 6), (112, 30), (15, 23, 42), -1)
        cv2.putText(resized, ts_label, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (56, 189, 248), 1, cv2.LINE_AA)
        tiles.append(resized)

    if not tiles:
        return None

    cols = 3
    rows = (len(tiles) + cols - 1) // cols
    blank = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
    while len(tiles) < rows * cols:
        tiles.append(blank)

    row_imgs = [np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)]
    grid = np.vstack(row_imgs)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), grid)
    return output_path


class VideoProcessor:
    """Validates videos, extracts metadata, samples frames, and writes summaries."""

    def process(
        self,
        video_path: str | Path,
        config: Optional[ProcessingConfig] = None,
        progress_cb: Optional[Callable[[str, float], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
        workspace: Optional[Dict[str, Path]] = None,
    ) -> VideoProcessingResult:
        cfg = config or ProcessingConfig()
        path = Path(video_path)

        if progress_cb:
            progress_cb("Validating video file...", 0.05)

        validation = validate_video_file(path)
        if not validation.is_valid:
            raise ValueError("; ".join(validation.errors))

        video_id = compute_video_id(path)
        workspace = workspace or get_video_workspace(video_id)

        if progress_cb:
            progress_cb("Extracting video metadata...", 0.15)
        metadata = extract_video_metadata(path, save_to=workspace["processed_dir"] / "metadata.json")

        if progress_cb:
            progress_cb("Extracting sampled frames...", 0.25)

        def _frame_cb(done: int, total: Optional[int]) -> None:
            if progress_cb and total:
                frac = 0.25 + 0.65 * min(1.0, done / float(total))
                progress_cb(f"Extracted {done} frames...", frac)

        frames = extract_frames(
            video_path=path,
            output_dir=workspace["frames_dir"],
            sample_fps=cfg.sample_fps,
            target_width=cfg.processing_width,
            max_frames=cfg.max_frames,
            start_sec=cfg.start_sec,
            end_sec=cfg.end_sec,
            sampling_mode=cfg.sampling_mode,
            progress_cb=_frame_cb,
            cancel_check=cancel_check,
        )

        preview_path = _create_preview_grid(frames, workspace["previews_dir"] / "preview_grid.jpg")

        source_duration = float(metadata.get("duration_sec", 0.0) or 0.0)
        analyzed_start = float(frames[0]["timestamp_sec"]) if frames else 0.0
        analyzed_end = float(frames[-1]["timestamp_sec"]) if frames else 0.0
        analyzed_span = round(max(0.0, analyzed_end - analyzed_start), 3)
        coverage_pct = round(min(100.0, 100.0 * analyzed_span / source_duration), 1) if source_duration > 0 else 0.0
        effective_fps = round(len(frames) / analyzed_span, 4) if analyzed_span > 0 else cfg.sample_fps

        mode_label = (
            "Quick Analysis (Uniform Full-Match — sparse snapshots, not continuous tracking)"
            if cfg.sampling_mode == "uniform"
            else "Detailed Analysis (Consecutive/Dense Segment)"
        )
        summary = {
            "video_id": video_id,
            "filename": path.name,
            "analysis_mode_label": mode_label,
            "duration_sec": source_duration,
            "analyzed_start_sec": analyzed_start,
            "analyzed_end_sec": analyzed_end,
            "analyzed_span_sec": analyzed_span,
            "visual_coverage_pct": coverage_pct,
            "sampling_mode": cfg.sampling_mode,
            "effective_sample_fps": effective_fps,
            "resolution": metadata.get("resolution", "unknown"),
            "fps": metadata.get("fps", 0.0),
            "total_source_frames": metadata.get("frame_count", 0),
            "sampled_frames_count": len(frames),
            "sample_fps": cfg.sample_fps,
            "processing_width": cfg.processing_width,
            "has_audio": metadata.get("has_audio", False),
            "preview_grid_path": str(preview_path) if preview_path else None,
        }
        save_json(frames, workspace["processed_dir"] / "frames_manifest.json")
        save_json(summary, workspace["processed_dir"] / "video_summary.json")

        if progress_cb:
            progress_cb("Video processing complete.", 1.0)

        return VideoProcessingResult(
            video_id=video_id,
            validation=validation,
            metadata=metadata,
            frames=frames,
            workspace=workspace,
            preview_grid_path=preview_path,
            summary=summary,
        )
