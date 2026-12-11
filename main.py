"""CLI entry point for running the Cricket Multimodal Video Intelligence pipeline."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from config.settings import ProcessingConfig
from src.multimodal.multimodal_engine import SportsAnalysisPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI-Based Cricket Sports Video Intelligence Pipeline")
    parser.add_argument("--video", required=True, help="Path to input cricket video file (MP4/AVI/MOV/MKV)")
    parser.add_argument(
        "--sampling-mode",
        choices=["uniform", "dense_range"],
        default="uniform",
        help="Sampling strategy: 'uniform' across full duration or 'dense_range' at fixed FPS (default: uniform)",
    )
    parser.add_argument("--sample-fps", type=float, default=1.0, help="Frames per second for dense_range mode (default: 1.0)")
    parser.add_argument("--start-sec", type=float, default=0.0, help="Start timestamp in seconds (default: 0.0)")
    parser.add_argument("--end-sec", type=float, default=None, help="Optional end timestamp in seconds")
    parser.add_argument("--width", type=int, default=640, help="Processing resize width in pixels (default: 640)")
    parser.add_argument("--max-frames", type=int, default=60, help="Maximum sampled frames (default: 60)")
    parser.add_argument("--conf", type=float, default=0.30, help="YOLO confidence threshold (default: 0.30)")
    parser.add_argument("--no-audio", action="store_true", help="Skip audio extraction and transcription")
    parser.add_argument("--no-clip", action="store_true", help="Skip CLIP + FAISS semantic indexing")
    parser.add_argument("--no-cache", action="store_true", help="Force re-processing even if cached results exist")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    video_path = Path(args.video)
    if not video_path.exists():
        print(f"Error: video not found: {video_path}", file=sys.stderr)
        return 1

    cfg = ProcessingConfig(
        sampling_mode=args.sampling_mode,
        sample_fps=args.sample_fps,
        start_sec=args.start_sec,
        end_sec=args.end_sec,
        processing_width=args.width,
        max_frames=args.max_frames,
        confidence_threshold=args.conf,
        enable_audio=not args.no_audio,
        enable_transcription=not args.no_audio,
        enable_clip_search=not args.no_clip,
        use_cache=not args.no_cache,
    )
    pipeline = SportsAnalysisPipeline()
    result = pipeline.run(
        video_path=video_path,
        config=cfg,
        progress_cb=lambda msg, frac: print(f"[{int(frac * 100):3d}%] {msg}"),
    )
    print("\n=== Analysis Complete ===")
    for k, v in result.get("statistics", {}).items():
        print(f"  {k}: {v}")
    print("Reports:", result.get("report_paths"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
