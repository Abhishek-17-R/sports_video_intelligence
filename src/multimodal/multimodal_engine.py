"""Central multimodal sports video analysis orchestrator."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from config.model_config import get_model_registry
from config.settings import ProcessingConfig
from src.analytics.report_generator import generate_reports
from src.analytics.statistics import compute_match_statistics
from src.audio.audio_analyzer import analyze_audio
from src.audio.audio_extractor import extract_audio
from src.audio.transcription import transcribe_audio
from src.cricket.action_recognition import detect_experimental_actions
from src.cricket.field_heatmap import generate_field_heatmap
from src.cricket.match_result import analyze_match_scorecard_and_result
from src.cricket.movement_analysis import analyze_player_movements
from src.cricket.player_analytics import compute_player_analytics
from src.multimodal.clip_encoder import CLIPFrameEncoder
from src.multimodal.multimodal_fusion import build_unified_multimodal_timeline
from src.multimodal.vector_search import FAISSFrameIndex
from src.utils.file_manager import compute_run_tag, compute_video_id, get_video_workspace, load_json, save_json
from src.utils.logging_config import get_logger
from src.video.video_processor import VideoProcessor
from src.vision.annotation import render_annotated_frames_and_video
from src.vision.frame_analyzer import analyze_frames_visuals
from src.vision.object_detector import YOLOObjectDetector
from src.vision.object_tracker import PlayerTracker

logger = get_logger("multimodal.engine")


class SportsAnalysisPipeline:
    """Runs or loads cached multimodal cricket match video analysis."""

    def __init__(self) -> None:
        self.video_processor = VideoProcessor()

    def run(
        self,
        video_path: str | Path,
        config: Optional[ProcessingConfig] = None,
        progress_cb: Optional[Callable[[str, float], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        cfg = config or ProcessingConfig()
        path = Path(video_path)
        start_time = time.perf_counter()
        stage_timings: Dict[str, float] = {}
        warnings: List[str] = []

        def _notify(msg: str, frac: float) -> None:
            if progress_cb is not None:
                progress_cb(msg, max(0.0, min(1.0, frac)))

        def _check_cancel() -> None:
            if cancel_check is not None and cancel_check():
                raise InterruptedError("Analysis cancelled by user.")

        video_id = compute_video_id(path)
        run_tag = compute_run_tag(cfg.to_dict())
        workspace = get_video_workspace(video_id, run_tag=run_tag)
        result_file = workspace["processed_dir"] / "analysis_result.json"

        # Check full config cache signature
        if cfg.use_cache and result_file.exists():
            try:
                cached = load_json(result_file)
                cached_cfg = cached.get("config", {})
                cache_keys = (
                    "sampling_mode",
                    "sample_fps",
                    "processing_width",
                    "max_frames",
                    "confidence_threshold",
                    "yolo_imgsz",
                    "detect_people",
                    "detect_coco_proxies",
                    "enable_small_object_tiling",
                    "min_track_frames",
                    "max_track_time_gap_sec",
                    "start_sec",
                    "end_sec",
                    "enable_detection",
                    "enable_tracking",
                    "enable_audio",
                    "enable_transcription",
                    "enable_ast_audio_events",
                    "enable_clip_search",
                    "clip_dedup_threshold",
                    "enable_annotated_video",
                    "yolo_model_name",
                    "whisper_model_size",
                    "whisper_language",
                )
                has_current_schema = (
                    isinstance(cached.get("cricket_analytics", {}).get("match_result_scorecard"), dict)
                    and isinstance(cached.get("cricket_analytics", {}).get("player_analytics", {}).get("player_performance_insights"), dict)
                    and (not cfg.enable_detection or isinstance(cached.get("detection", {}).get("separation_summary"), dict))
                    and (not cfg.enable_tracking or isinstance(cached.get("report_paths", {}).get("tracking_csv_report_path"), str))
                    and (not cfg.enable_clip_search or cached.get("semantic_search", {}).get("status") == "ok")
                    and (not cfg.enable_transcription or isinstance(cached.get("audio", {}).get("transcription", {}).get("commentary_nlp"), dict))
                )
                if has_current_schema and all(cached_cfg.get(k) == getattr(cfg, k) for k in cache_keys):
                    _notify("Loaded cached analysis results.", 1.0)
                    cached["loaded_from_cache"] = True
                    return cached
            except Exception:
                pass

        # 1. Video Processing
        _check_cancel()
        t0 = time.perf_counter()
        _notify("Stage 1/7: Validating video & extracting frames...", 0.05)
        video_res = self.video_processor.process(
            video_path=path,
            config=cfg,
            progress_cb=lambda m, f: _notify(f"Video: {m}", 0.05 + 0.15 * f),
            cancel_check=cancel_check,
            workspace=workspace,
        )
        stage_timings["video_processing_sec"] = round(time.perf_counter() - t0, 2)
        frames = video_res.frames
        if video_res.summary.get("visual_coverage_pct", 100.0) < 90.0:
            warnings.append(
                f"Partial visual timeline analyzed: {video_res.summary.get('analyzed_start_sec', 0.0):.1f}s–"
                f"{video_res.summary.get('analyzed_end_sec', 0.0):.1f}s "
                f"({video_res.summary.get('visual_coverage_pct', 0.0)}% of {video_res.summary.get('duration_sec', 0.0):.1f}s source video)."
            )

        # 2. Object Detection
        detection_payload: Dict[str, Any] = {"status": "skipped", "frames": [], "class_counts": {}, "total_detections": 0}
        if cfg.enable_detection and frames:
            t0 = time.perf_counter()
            _notify("Stage 2/7: Running YOLO object detection...", 0.22)
            try:
                detector = YOLOObjectDetector(
                    model_name_or_path=cfg.yolo_model_name,
                    device=cfg.device,
                    iou_threshold=cfg.iou_threshold,
                    detect_people=cfg.detect_people,
                    detect_coco_proxies=cfg.detect_coco_proxies,
                )
                detection_payload = detector.detect_frames(
                    frames_manifest=frames,
                    conf=cfg.confidence_threshold,
                    imgsz=cfg.yolo_imgsz,
                    enable_small_object_tiling=cfg.enable_small_object_tiling,
                    output_dir=workspace["processed_dir"],
                    progress_cb=lambda d, tot: _notify(f"Detecting objects ({d}/{tot})...", 0.22 + 0.16 * (d / max(1, tot))),
                    cancel_check=cancel_check,
                )
            except Exception as exc:
                logger.exception("Detection failed")
                warnings.append(f"Object detection failed: {exc}")
                detection_payload = {"status": "error", "error": str(exc), "frames": [], "class_counts": {}, "total_detections": 0}
            stage_timings["object_detection_sec"] = round(time.perf_counter() - t0, 2)

        # 3. Object Tracking
        tracking_payload: Dict[str, Any] = {"status": "skipped", "frames": [], "track_summaries": [], "trajectories": {}}
        if cfg.enable_tracking and frames:
            t0 = time.perf_counter()
            _notify("Stage 3/7: Tracking players across frames...", 0.40)
            try:
                tracker = PlayerTracker(model_name_or_path=cfg.yolo_model_name, device=cfg.device)
                if cfg.tracker_mode == "iou_fallback":
                    tracking_payload = tracker.track_from_detections(
                        detection_payload,
                        output_dir=workspace["processed_dir"],
                        frames_manifest=frames,
                        max_time_gap_sec=cfg.max_track_time_gap_sec,
                        min_track_frames=cfg.min_track_frames,
                    )
                else:
                    tracking_payload = tracker.track_frames_bytetrack(
                        frames_manifest=frames,
                        conf=cfg.confidence_threshold,
                        iou=cfg.iou_threshold,
                        sample_fps=cfg.sample_fps,
                        output_dir=workspace["processed_dir"],
                        fallback_detections=detection_payload if detection_payload.get("status") == "ok" else None,
                        max_time_gap_sec=cfg.max_track_time_gap_sec,
                        min_track_frames=cfg.min_track_frames,
                        progress_cb=lambda d, tot: _notify(f"Tracking players ({d}/{tot})...", 0.40 + 0.12 * (d / max(1, tot))),
                    )
                if not tracking_payload.get("continuity_supported", True):
                    warnings.append(tracking_payload.get("continuity_note", "Sparse sampling: continuous tracking disabled."))
            except Exception as exc:
                logger.exception("Tracking failed")
                warnings.append(f"Object tracking failed: {exc}")
                tracking_payload = {"status": "error", "error": str(exc), "frames": [], "track_summaries": [], "trajectories": {}}
            stage_timings["object_tracking_sec"] = round(time.perf_counter() - t0, 2)

        # 4. Visual Frame Analysis & Annotations
        _check_cancel()
        t0 = time.perf_counter()
        _notify("Stage 4/7: Analyzing frame visuals & rendering annotations...", 0.54)
        frame_visuals = analyze_frames_visuals(frames, detection_payload.get("frames"))
        annotation_result: Dict[str, Any] = {
            "annotated_frame_count": 0,
            "annotated_frames": [],
            "annotated_video_path": None,
            "annotated_playback_fps": 0.0,
            "annotated_preview_duration_sec": 0.0,
        }
        if frames and (cfg.enable_detection or cfg.enable_tracking):
            try:
                out_video = workspace["annotated_dir"] / f"{video_id}_annotated.mp4" if cfg.enable_annotated_video else None
                preview_fps = 3.0 if cfg.sampling_mode == "uniform" else max(2.0, min(10.0, cfg.sample_fps * 2.0))
                annotation_result = render_annotated_frames_and_video(
                    frames_manifest=frames,
                    detection_payload=detection_payload,
                    tracking_payload=tracking_payload,
                    annotated_frames_dir=workspace["previews_dir"] / "annotated_frames",
                    output_video_path=out_video,
                    playback_fps=preview_fps,
                )
            except Exception as exc:
                logger.warning("Annotation rendering failed: %s", exc)
                warnings.append(f"Annotation rendering failed: {exc}")
        stage_timings["visual_annotation_sec"] = round(time.perf_counter() - t0, 2)

        # 5. Cricket Analytics
        _check_cancel()
        t0 = time.perf_counter()
        _notify("Stage 5/7: Computing cricket analytics & heatmaps...", 0.66)
        player_analytics = compute_player_analytics(detection_payload, tracking_payload)
        movement_analysis = analyze_player_movements(
            tracking_payload,
            frame_width=cfg.processing_width,
            max_time_gap_sec=cfg.max_track_time_gap_sec,
        )
        heatmap_result = generate_field_heatmap(tracking_payload, frames, workspace["heatmaps_dir"])
        action_result = detect_experimental_actions(
            tracking_payload,
            frame_visuals,
            frames_manifest=frames,
            max_time_gap_sec=cfg.max_track_time_gap_sec,
        )
        stage_timings["cricket_analytics_sec"] = round(time.perf_counter() - t0, 2)

        # 6. Audio Extraction & Intelligence (synchronized with analyzed range + stage reuse)
        _check_cancel()
        audio_extract_res: Dict[str, Any] = {"has_audio": False, "status": "skipped", "audio_path": None}
        audio_analysis_res: Dict[str, Any] = {"status": "skipped", "sound_event_candidates": []}
        transcription_res: Dict[str, Any] = {"status": "skipped", "segments": [], "full_text": "", "commentary_highlights": []}
        if cfg.enable_audio:
            t0 = time.perf_counter()
            audio_start = float(cfg.start_sec or 0.0)
            audio_end = cfg.end_sec
            if cfg.sampling_mode == "dense_range" and audio_end is None and frames:
                # Align audio to dense visual span instead of extracting 45+ minutes unnecessarily
                audio_end = round(float(frames[-1]["timestamp_sec"]) + 1.0, 2)

            audio_cache_file = workspace["audio_dir"] / "audio_cache_v4.json"
            wav_path = workspace["audio_dir"] / f"{video_id}.wav"
            reused_audio = False

            if cfg.use_cache and audio_cache_file.exists():
                try:
                    acache = load_json(audio_cache_file)
                    if (
                        acache.get("audio_start") == audio_start
                        and acache.get("audio_end") == audio_end
                        and acache.get("enable_ast_audio_events") == cfg.enable_ast_audio_events
                        and (not acache.get("extraction", {}).get("has_audio") or wav_path.exists())
                    ):
                        audio_extract_res = acache["extraction"]
                        audio_analysis_res = acache["analysis"]
                        if not cfg.enable_transcription:
                            reused_audio = True
                        elif (
                            acache.get("whisper_model_size") == cfg.whisper_model_size
                            and acache.get("whisper_language") == cfg.whisper_language
                            and acache.get("transcription", {}).get("status") == "ok"
                        ):
                            transcription_res = acache["transcription"]
                            reused_audio = True
                except Exception:
                    reused_audio = False

            if not reused_audio:
                _notify("Stage 6/7: Extracting & analyzing match audio...", 0.76)
                audio_extract_res = extract_audio(
                    path,
                    wav_path,
                    start_sec=audio_start,
                    end_sec=audio_end,
                )
                if audio_extract_res.get("has_audio") and audio_extract_res.get("audio_path"):
                    audio_analysis_res = analyze_audio(
                        audio_extract_res["audio_path"],
                        waveform_output_path=workspace["audio_dir"] / "waveform.png",
                        time_offset_sec=audio_start,
                        enable_ast=cfg.enable_ast_audio_events,
                    )
                    if cfg.enable_transcription:
                        _check_cancel()
                        _notify("Stage 6/7: Transcribing commentary with Whisper...", 0.82)
                        transcription_res = transcribe_audio(
                            audio_extract_res["audio_path"],
                            model_size=cfg.whisper_model_size,
                            device=cfg.device,
                            language=cfg.whisper_language,
                            time_offset_sec=audio_start,
                        )
                        if transcription_res.get("status") not in {"ok", "skipped"}:
                            warnings.append(f"Transcription status ({transcription_res.get('status')}): {transcription_res.get('error')}")
                elif audio_extract_res.get("status") == "no_audio_stream":
                    warnings.append("Input video has no audio stream; audio modules were skipped.")
                elif audio_extract_res.get("error"):
                    warnings.append(f"Audio extraction warning: {audio_extract_res.get('error')}")

                save_json(
                    {
                        "audio_start": audio_start,
                        "audio_end": audio_end,
                        "whisper_model_size": cfg.whisper_model_size,
                        "whisper_language": cfg.whisper_language,
                        "enable_ast_audio_events": cfg.enable_ast_audio_events,
                        "extraction": audio_extract_res,
                        "analysis": audio_analysis_res,
                        "transcription": transcription_res,
                    },
                    audio_cache_file,
                )
            else:
                _notify("Stage 6/7: Reused cached audio & transcript...", 0.84)
            stage_timings["audio_intelligence_sec"] = round(time.perf_counter() - t0, 2)

        # 7. Multimodal CLIP + FAISS Indexing
        _check_cancel()
        search_index_status: Dict[str, Any] = {"status": "skipped", "indexed_count": 0}
        if cfg.enable_clip_search and frames:
            t0 = time.perf_counter()
            _notify("Stage 7/7: Building CLIP + FAISS semantic search index...", 0.88)
            encoder = CLIPFrameEncoder(model_name=cfg.clip_model_name, device=cfg.device)
            enc_res = encoder.encode_frames(
                frames,
                dedup_threshold=cfg.clip_dedup_threshold,
                cancel_check=cancel_check,
            )
            if enc_res.get("status") == "ok" and enc_res.get("embeddings") is not None:
                faiss_idx = FAISSFrameIndex(workspace["indexes_dir"])
                search_index_status = faiss_idx.build_and_save(
                    enc_res["embeddings"],
                    enc_res["metadata"],
                    video_id=video_id,
                    run_tag=run_tag,
                    model_name=cfg.clip_model_name,
                )
                search_index_status["model_name"] = cfg.clip_model_name
                search_index_status["total_input_frames"] = enc_res.get("total_input_frames", len(frames))
                search_index_status["skipped_duplicates"] = enc_res.get("skipped_duplicates", 0)
            else:
                search_index_status = {
                    "status": enc_res.get("status", "unavailable"),
                    "indexed_count": 0,
                    "model_name": cfg.clip_model_name,
                    "error": enc_res.get("error"),
                }
                if enc_res.get("error"):
                    warnings.append(f"Semantic search unavailable: {enc_res.get('error')}")
            stage_timings["multimodal_indexing_sec"] = round(time.perf_counter() - t0, 2)

        # Unified Multimodal Event Timeline & Alignment
        event_timeline = build_unified_multimodal_timeline(
            action_result=action_result,
            audio_analysis=audio_analysis_res,
            transcription=transcription_res,
            detection_payload=detection_payload,
            tracking_payload=tracking_payload,
            frames_manifest=frames,
        )
        aligned_timeline = event_timeline.pop("aligned_moments", [])
        player_analytics = compute_player_analytics(
            detection_payload,
            tracking_payload,
            action_result=action_result,
            event_timeline=event_timeline,
        )
        match_result_scorecard = analyze_match_scorecard_and_result(
            video_metadata=video_res.metadata,
            transcription=transcription_res,
            frames_manifest=frames,
            previews_dir=workspace["previews_dir"],
        )

        total_elapsed = round(time.perf_counter() - start_time, 2)
        stage_timings["total_pipeline_sec"] = total_elapsed

        limitations = [
            "Generic COCO-pretrained YOLO models reliably detect 'person' and only approximate 'sports ball'/'baseball bat'; they do not verify cricket balls, bats, or stumps.",
            "Player tracking assigns temporary numeric IDs across sampled frames without facial recognition or player identity verification.",
            "Movement distances in pixels are uncalibrated unless camera homography is supplied.",
            "Action recognition, acoustic spikes, and candidate event timeline markers are experimental heuristics and do not represent official scoring or umpiring decisions.",
        ]

        analysis_result: Dict[str, Any] = {
            "video_id": video_id,
            "loaded_from_cache": False,
            "config": cfg.to_dict(),
            "workspace": {k: str(v) for k, v in workspace.items()},
            "model_info": get_model_registry().get_model_summary(),
            "video_metadata": video_res.metadata,
            "video_summary": video_res.summary,
            "frames": frames,
            "detection": detection_payload,
            "tracking": tracking_payload,
            "frame_visuals": frame_visuals,
            "annotations": annotation_result,
            "cricket_analytics": {
                "match_result_scorecard": match_result_scorecard,
                "player_analytics": player_analytics,
                "movement_analysis": movement_analysis,
                "field_heatmap": heatmap_result,
                "action_recognition": action_result,
                "event_timeline": event_timeline,
            },
            "audio": {
                "extraction": audio_extract_res,
                "analysis": audio_analysis_res,
                "transcription": transcription_res,
            },
            "semantic_search": search_index_status,
            "multimodal_timeline": aligned_timeline,
            "stage_timings": stage_timings,
            "warnings": warnings,
            "limitations": limitations,
        }

        analysis_result["statistics"] = compute_match_statistics(analysis_result)
        report_paths = generate_reports(analysis_result, workspace["reports_dir"])
        analysis_result["report_paths"] = report_paths

        save_json(analysis_result, result_file)
        _notify("Analysis pipeline complete.", 1.0)
        return analysis_result
