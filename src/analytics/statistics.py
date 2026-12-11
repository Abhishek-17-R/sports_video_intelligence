"""Aggregate statistics calculator across video, vision, cricket, audio, and search modules."""
from __future__ import annotations

from typing import Any, Dict


def compute_match_statistics(analysis_result: Dict[str, Any]) -> Dict[str, Any]:
    """Summarize key metrics across all completed analysis stages."""
    meta = analysis_result.get("video_metadata", {})
    v_sum = analysis_result.get("video_summary", {})
    det = analysis_result.get("detection", {})
    trk = analysis_result.get("tracking", {})
    ann = analysis_result.get("annotations", {})
    cricket = analysis_result.get("cricket_analytics", {})
    p_stats = cricket.get("player_analytics", {})
    m_stats = cricket.get("movement_analysis", {})
    actions = cricket.get("action_recognition", {})
    events = cricket.get("event_timeline", {})
    audio_info = analysis_result.get("audio", {})
    audio_an = audio_info.get("analysis", {})
    trans = audio_info.get("transcription", {})
    search = analysis_result.get("semantic_search", {})
    timings = analysis_result.get("stage_timings", {})

    return {
        "video_filename": meta.get("filename", "unknown"),
        "duration_sec": meta.get("duration_sec", 0.0),
        "source_duration_sec": meta.get("duration_sec", 0.0),
        "analyzed_start_sec": v_sum.get("analyzed_start_sec", 0.0),
        "analyzed_end_sec": v_sum.get("analyzed_end_sec", 0.0),
        "video_analyzed_span_sec": v_sum.get("analyzed_span_sec", 0.0),
        "visual_coverage_pct": v_sum.get("visual_coverage_pct", 0.0),
        "sampling_mode": v_sum.get("sampling_mode", analysis_result.get("config", {}).get("sampling_mode", "uniform")),
        "resolution": meta.get("resolution", "unknown"),
        "fps": meta.get("fps", 0.0),
        "total_source_frames": meta.get("frame_count", 0),
        "sampled_frames": len(analysis_result.get("frames", [])),
        "annotated_preview_duration_sec": ann.get("annotated_preview_duration_sec", 0.0),
        "total_detections": det.get("total_detections", 0),
        "mean_detection_confidence": det.get("mean_confidence", 0.0),
        "avg_players_per_frame": p_stats.get("avg_players_per_frame", 0.0),
        "max_players_in_frame": p_stats.get("max_players_in_frame", 0),
        "unique_temporary_tracks": trk.get("unique_track_count", 0),
        "max_peak_speed_px_per_sec": m_stats.get("max_peak_speed_px_per_sec", 0.0),
        "experimental_action_candidates": actions.get("candidate_count", 0),
        "candidate_timeline_events": events.get("event_count", 0),
        "audio_duration_sec": audio_an.get("duration_sec", 0.0),
        "transcript_segments": trans.get("segment_count", 0),
        "indexed_clip_frames": search.get("indexed_count", 0),
        "total_processing_sec": timings.get("total_pipeline_sec", 0.0),
    }
