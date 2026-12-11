"""Video processing package."""
from src.video.frame_extractor import extract_frames, iter_video_frames
from src.video.video_metadata import extract_video_metadata
from src.video.video_processor import VideoProcessingResult, VideoProcessor

__all__ = [
    "extract_frames",
    "iter_video_frames",
    "extract_video_metadata",
    "VideoProcessingResult",
    "VideoProcessor",
]
