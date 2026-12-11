"""End-to-end pipeline and Streamlit dashboard startup tests."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from streamlit.testing.v1 import AppTest

from config.settings import ProcessingConfig, get_settings
from src.multimodal.clip_encoder import CLIPFrameEncoder
from src.multimodal.multimodal_engine import SportsAnalysisPipeline
from src.multimodal.vector_search import FAISSFrameIndex


def test_streamlit_app_startup() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception


def test_e2e_pipeline_on_cricket_match_clip() -> None:
    settings = get_settings()
    sample_video = settings.input_videos_dir / "ab_de_villiers_47_17_ipl2012.mp4"
    if not sample_video.exists():
        # Fallback synthetic clip if real video is absent
        sample_video = settings.input_videos_dir / "synthetic_e2e.mp4"
        writer = cv2.VideoWriter(str(sample_video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 360))
        for i in range(20):
            img = np.full((360, 640, 3), (34, 125, 34), dtype=np.uint8)
            cv2.rectangle(img, (200 + i * 5, 120), (240 + i * 5, 220), (230, 230, 230), -1)
            writer.write(img)
        writer.release()

    cfg = ProcessingConfig(
        sampling_mode="dense_range",
        sample_fps=1.0,
        processing_width=640,
        max_frames=12,
        start_sec=0.0,
        end_sec=12.0,
        confidence_threshold=0.25,
        enable_detection=True,
        enable_tracking=True,
        enable_audio=True,
        enable_transcription=True,
        enable_clip_search=True,
        enable_annotated_video=True,
        use_cache=False,
    )
    pipeline = SportsAnalysisPipeline()
    result = pipeline.run(sample_video, config=cfg)

    assert result["statistics"]["sampled_frames"] > 0
    assert result["detection"]["status"] == "ok"
    assert result["tracking"]["status"] == "ok"
    assert "capability_report" in result["cricket_analytics"]["action_recognition"]
    assert "sentence_interpretations" in result["audio"]["transcription"].get("commentary_nlp", {})
    assert Path(result["report_paths"]["json_report_path"]).exists()
    assert Path(result["report_paths"]["html_report_path"]).exists()
    assert Path(result["report_paths"]["pdf_report_path"]).exists()
    assert Path(result["report_paths"]["events_csv_report_path"]).exists()
    assert Path(result["report_paths"]["summary_csv_report_path"]).exists()
    assert Path(result["report_paths"]["detection_csv_report_path"]).exists()
    assert Path(result["report_paths"]["tracking_csv_report_path"]).exists()
    assert Path(result["report_paths"]["transcript_txt_report_path"]).exists()
    assert Path(result["report_paths"]["transcript_csv_report_path"]).exists()
    assert Path(result["report_paths"]["transcript_json_report_path"]).exists()

    # Verify Streamlit dashboard renders cleanly across all tabs with populated E2E result
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.session_state["analysis_result"] = result
    at.session_state["active_video_path"] = str(sample_video)
    at.run()
    assert not at.exception

    # Verify CLIP + FAISS search query if available
    if result["semantic_search"].get("status") == "ok":
        idx = FAISSFrameIndex(Path(result["workspace"]["indexes_dir"]))
        assert idx.load()
        enc = CLIPFrameEncoder(model_name=cfg.clip_model_name, device="cpu")
        q = enc.encode_text("cricket batsman on pitch")
        assert q is not None
        hits = idx.search_vector(q, top_k=3)
        assert len(hits) > 0
        assert "relative_z_score" in hits[0]


def test_uniform_sampling_and_audio_sync_on_match_clip() -> None:
    settings = get_settings()
    src_video = settings.input_videos_dir / "ab_de_villiers_47_17_ipl2012.mp4"
    if not src_video.exists():
        return

    cfg = ProcessingConfig(
        sampling_mode="uniform",
        processing_width=640,
        max_frames=10,
        start_sec=0.0,
        end_sec=None,
        confidence_threshold=0.30,
        enable_detection=True,
        enable_tracking=True,
        enable_audio=True,
        enable_transcription=False,
        enable_ast_audio_events=True,
        enable_clip_search=True,
        enable_annotated_video=False,
        use_cache=False,
    )
    res = SportsAnalysisPipeline().run(src_video, config=cfg)
    assert res["statistics"]["sampled_frames"] == 10
    assert res["video_summary"]["analyzed_end_sec"] >= 200.0
    assert res["video_summary"]["visual_coverage_pct"] >= 90.0
    assert res["semantic_search"]["status"] == "ok"
    assert "skipped_duplicates" in res["semantic_search"]
