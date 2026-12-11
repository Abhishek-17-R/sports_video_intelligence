"""Automated tests for cricket analytics, FAISS search, report generation, and dashboard startup."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.analytics.report_generator import generate_reports
from src.analytics.statistics import compute_match_statistics
from src.cricket.action_recognition import detect_experimental_actions
from src.cricket.event_detection import build_candidate_event_timeline
from src.cricket.field_heatmap import generate_field_heatmap
from src.cricket.movement_analysis import analyze_player_movements
from src.cricket.player_analytics import compute_player_analytics
from src.multimodal.vector_search import FAISSFrameIndex


def test_cricket_analytics_and_reports(tmp_path: Path) -> None:
    frame_path = tmp_path / "frame_00000_t0000.00s.jpg"
    img = np.full((360, 640, 3), (34, 140, 34), dtype=np.uint8)
    cv2.imwrite(str(frame_path), img)
    frames_manifest = [{"sample_index": 0, "timestamp_sec": 0.0, "path": str(frame_path)}]

    det_payload = {
        "frames_processed": 1,
        "total_detections": 2,
        "mean_confidence": 0.85,
        "class_counts": {"person": 2},
        "frames": [
            {
                "sample_index": 0,
                "timestamp_sec": 0.0,
                "person_count": 2,
                "detection_count": 2,
                "detections": [],
            }
        ],
    }
    trk_payload = {
        "status": "ok",
        "tracker_backend": "bytetrack",
        "unique_track_count": 2,
        "frames_tracked": 2,
        "track_summaries": [
            {
                "track_id": 1,
                "frames_tracked": 2,
                "duration_sec": 1.0,
                "avg_confidence": 0.88,
                "total_displacement_px": 50.0,
                "avg_speed_px_per_sec": 50.0,
            }
        ],
        "trajectories": {
            "1": [
                {"sample_index": 0, "timestamp_sec": 0.0, "center_xy": [300, 180], "norm_xy": [0.47, 0.5]},
                {"sample_index": 1, "timestamp_sec": 1.0, "center_xy": [350, 180], "norm_xy": [0.55, 0.5]},
            ]
        },
        "frames": [
            {
                "sample_index": 0,
                "timestamp_sec": 0.0,
                "tracks": [{"track_id": 1, "center_xy": [300, 180], "norm_xy": [0.47, 0.5]}],
            },
            {
                "sample_index": 1,
                "timestamp_sec": 1.0,
                "tracks": [{"track_id": 1, "center_xy": [350, 180], "norm_xy": [0.55, 0.5]}],
            },
        ],
    }

    p_stats = compute_player_analytics(det_payload, trk_payload)
    assert p_stats["max_players_in_frame"] == 2

    m_stats = analyze_player_movements(trk_payload, frame_width=640)
    assert m_stats["tracks_with_motion"] == 1
    assert "approx_distance_m_uncalibrated" not in m_stats["per_track_motion"][0]

    hm = generate_field_heatmap(trk_payload, frames_manifest, tmp_path / "heatmaps")
    assert Path(hm["heatmap_image_path"]).exists()

    actions = detect_experimental_actions(trk_payload, {"frames": [{"sample_index": 0, "shot_framing": "wide_or_pitch_view", "green_turf_ratio": 0.6}]})
    timeline = build_candidate_event_timeline(actions, {"sound_event_candidates": []}, {"commentary_highlights": []})

    mock_result = {
        "video_id": "test_clip_123",
        "config": {"sample_fps": 1.0, "processing_width": 640, "confidence_threshold": 0.3, "device": "cpu"},
        "video_metadata": {"filename": "test.mp4", "duration_sec": 2.0, "resolution": "640x360", "fps": 25.0},
        "frames": frames_manifest,
        "detection": det_payload,
        "tracking": trk_payload,
        "cricket_analytics": {
            "player_analytics": p_stats,
            "movement_analysis": m_stats,
            "field_heatmap": hm,
            "action_recognition": actions,
            "event_timeline": timeline,
        },
        "audio": {"analysis": {"duration_sec": 2.0}, "transcription": {"status": "ok", "segment_count": 0, "full_text": "", "segments": []}},
        "semantic_search": {"indexed_count": 1},
        "stage_timings": {"total_pipeline_sec": 1.23},
        "warnings": [],
        "limitations": ["Test limitation."],
    }
    mock_result["statistics"] = compute_match_statistics(mock_result)
    reports = generate_reports(mock_result, tmp_path / "reports")
    assert Path(reports["json_report_path"]).exists()
    assert Path(reports["html_report_path"]).exists()
    assert Path(reports["pdf_report_path"]).exists()
    assert Path(reports["events_csv_report_path"]).exists()
    assert Path(reports["summary_csv_report_path"]).exists()


def test_multimodal_fusion_verification_tiers() -> None:
    # Single commentary mention without corroboration -> Experimental
    single = build_candidate_event_timeline(
        action_result={"candidates": []},
        audio_analysis={"sound_event_candidates": []},
        transcription={
            "commentary_highlights": [
                {"timestamp_sec": 20.0, "end_sec": 22.0, "keywords": ["six"], "claim_label": "Commentary claim: Six", "text": "Huge six!"}
            ]
        },
        detection_payload={"capabilities": {"supports_cricket_specific_classes": False}, "frames": []},
    )
    assert single["events"][0]["verification_status"] == "Experimental"

    # Commentary claim + aligned crowd cheer -> Probable (never fabricated as Confirmed)
    corroborated = build_candidate_event_timeline(
        action_result={"candidates": []},
        audio_analysis={
            "sound_event_candidates": [
                {"timestamp_sec": 21.0, "end_sec": 24.0, "event_type": "crowd_cheering", "confidence": 0.85, "source": "MIT/ast"}
            ]
        },
        transcription={
            "commentary_highlights": [
                {"timestamp_sec": 20.0, "end_sec": 22.0, "keywords": ["six"], "claim_label": "Commentary claim: Six", "text": "Huge six!"}
            ]
        },
        detection_payload={"capabilities": {"supports_cricket_specific_classes": False}, "frames": []},
    )
    assert corroborated["events"][0]["verification_status"] == "Probable"
    assert corroborated["verification_counts"]["Confirmed"] == 0


def test_faiss_index_roundtrip(tmp_path: Path) -> None:
    vecs = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    meta = [
        {"sample_index": 0, "timestamp_sec": 0.0, "frame_path": "f0.jpg"},
        {"sample_index": 1, "timestamp_sec": 1.0, "frame_path": "f1.jpg"},
    ]
    idx = FAISSFrameIndex(tmp_path / "idx")
    build_res = idx.build_and_save(vecs, meta)
    assert build_res["status"] == "ok"

    idx2 = FAISSFrameIndex(tmp_path / "idx")
    assert idx2.load()
    hits = idx2.search_vector(np.array([0.0, 0.99, 0.0, 0.0], dtype=np.float32), top_k=1)
    assert len(hits) == 1
    assert hits[0]["sample_index"] == 1
    # High similarity threshold filters out non-matching results cleanly
    none_hits = idx2.search_vector(np.array([0.0, 0.5, 0.0, 0.0], dtype=np.float32), top_k=5, min_similarity=0.80)
    assert none_hits == []


def test_temporal_actions_capability_evaluation_and_multimodal_conflicts() -> None:
    from src.cricket.action_recognition import evaluate_actions
    from src.multimodal.multimodal_fusion import build_unified_multimodal_timeline

    # Sparse frames (dt=50s) must disable continuous temporal windows instead of bridging across gaps
    sparse_trk = {
        "continuity_supported": False,
        "frames": [
            {"sample_index": 0, "timestamp_sec": 0.0, "camera_cut_before": False, "tracks": [{"track_id": 1, "center_xy": [300, 180], "norm_xy": [0.47, 0.5]}]},
            {"sample_index": 1, "timestamp_sec": 50.0, "camera_cut_before": False, "tracks": [{"track_id": 1, "center_xy": [350, 180], "norm_xy": [0.55, 0.5]}]},
        ],
    }
    sparse_act = detect_experimental_actions(sparse_trk, {"frames": []})
    assert sparse_act["temporal_continuity_available"] is False
    assert sparse_act["candidate_count"] == 0
    assert sparse_act["capability_report"]["unsupported_count"] >= 8

    # Per-class precision, recall, F1 evaluation on synthetic ground truth
    eval_res = evaluate_actions(
        predictions=[
            {"action_label": "cover_drive", "start_sec": 10.0, "end_sec": 12.0, "confidence": 0.9},
            {"action_label": "pull_shot", "start_sec": 20.0, "end_sec": 22.0, "confidence": 0.7},
        ],
        ground_truth=[
            {"action_label": "cover_drive", "start_sec": 10.2, "end_sec": 12.1},
            {"action_label": "wicket", "start_sec": 30.0, "end_sec": 32.0},
        ],
        time_iou_threshold=0.3,
    )
    assert eval_res["status"] == "evaluated"
    assert eval_res["per_class"]["cover_drive"]["f1"] == 1.0
    assert eval_res["per_class"]["pull_shot"]["precision"] == 0.0
    assert eval_res["per_class"]["wicket"]["recall"] == 0.0

    # Central multimodal fusion: replay comment + audio cheer must stay Experimental and log temporal conflict
    fused = build_unified_multimodal_timeline(
        action_result={"candidates": []},
        audio_analysis={"sound_event_candidates": [{"timestamp_sec": 21.0, "end_sec": 23.0, "event_type": "crowd_cheering", "confidence": 0.85, "source": "MIT/ast"}]},
        transcription={
            "commentary_highlights": [
                {"timestamp_sec": 20.0, "end_sec": 22.0, "keywords": ["six"], "claim_label": "Commentary claim: Six", "text": "Replay shows that huge six!"}
            ],
            "commentary_nlp": {
                "sentence_interpretations": [
                    {
                        "start_sec": 20.0,
                        "end_sec": 22.0,
                        "original_text": "Replay shows that huge six!",
                        "ai_interpretation": {
                            "plain_meaning": "Discusses a match replay focusing on sixes.",
                            "discussed_actions_events": ["sixes"],
                            "temporal_context": "replay",
                            "statement_type": "factual_announcement",
                        },
                    }
                ]
            },
        },
        detection_payload={"capabilities": {"supports_cricket_specific_classes": False}, "frames": []},
        tracking_payload={"continuity_supported": False, "frames": []},
        frames_manifest=[],
    )
    ev = fused["events"][0]
    assert ev["verification_status"] == "Experimental"
    assert ev["original_commentary"] and ev["ai_interpretation"] and ev["decision_explanation"]
    assert any("replay" in c.lower() for c in ev["conflicts_and_missing"])
    assert any("missing visual" in c.lower() for c in ev["conflicts_and_missing"])


def test_player_performance_insights_clip_isolation_and_failed_models(tmp_path: Path) -> None:
    from src.multimodal.clip_encoder import CLIPFrameEncoder
    from src.multimodal.vector_search import discover_saved_indexes
    from src.vision.object_detector import YOLOObjectDetector

    # 1. Player Performance Insights must never invent player identity or scoring stats
    det_payload = {
        "frames": [
            {"sample_index": 0, "timestamp_sec": 10.0, "frame_path": "f0.jpg", "person_count": 2, "detection_count": 2, "detections": []}
        ]
    }
    trk_payload = {
        "continuity_supported": True,
        "track_summaries": [
            {"track_id": 7, "label": "Track #7 (temporary ID)", "frames_tracked": 4, "is_short_track": False, "first_seen_sec": 10.0, "last_seen_sec": 11.0, "duration_sec": 1.0, "avg_confidence": 0.82, "total_displacement_px": 55.0, "avg_speed_px_per_sec": 55.0}
        ],
        "trajectories": {
            "7": [{"sample_index": 0, "timestamp_sec": 10.0, "center_xy": [320, 180], "norm_xy": [0.5, 0.5]}]
        },
        "frames": [],
    }
    pa = compute_player_analytics(det_payload, trk_payload, action_result={"candidates": [{"timestamp_sec": 10.0, "start_sec": 10.0, "end_sec": 11.0, "sample_index": 0, "category": "batting", "action_label": "other_batting_actions", "confidence": 0.55, "evidence": "Pitch view"}]}, event_timeline={"events": []})
    ppi = pa["player_performance_insights"]
    assert ppi["ground_truth_identity_linked"] is False
    assert ppi["verified_statistics"] == {}
    assert ppi["anonymous_track_observations"][0]["temporary_track_label"] == "Track #7 (temporary ID)"
    assert ppi["batting_activity_summary"]["batting_action_candidates_count"] == 1

    # 2. CLIP multi-video FAISS isolation & temporal diversity deduplication
    idx_a = FAISSFrameIndex(tmp_path / "indexes" / "vidA" / "run1")
    idx_b = FAISSFrameIndex(tmp_path / "indexes" / "vidB" / "run1")
    vecs_a = np.array([[1.0, 0.0, 0.0, 0.0], [0.99, 0.1, 0.0, 0.0], [0.95, 0.3, 0.0, 0.0]], dtype=np.float32)
    vecs_a /= np.linalg.norm(vecs_a, axis=1, keepdims=True)
    meta_a = [
        {"sample_index": 0, "timestamp_sec": 1.0, "frame_path": "a0.jpg"},
        {"sample_index": 1, "timestamp_sec": 1.5, "frame_path": "a1.jpg"},
        {"sample_index": 2, "timestamp_sec": 10.0, "frame_path": "a2.jpg"},
    ]
    idx_a.build_and_save(vecs_a, meta_a, video_id="vidA", run_tag="run1")
    idx_b.build_and_save(np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32), [{"sample_index": 0, "timestamp_sec": 5.0, "frame_path": "b0.jpg"}], video_id="vidB", run_tag="run1")

    discovered = discover_saved_indexes(tmp_path / "indexes")
    assert {d["video_id"] for d in discovered} == {"vidA", "vidB"}
    diverse_hits = idx_a.search_vector(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), top_k=3, min_time_gap_sec=3.0)
    assert [h["sample_index"] for h in diverse_hits] == [0, 2]
    assert all(h["video_id"] == "vidA" for h in diverse_hits)

    # 3. Failed/missing optional models fail gracefully without crashing
    clip_missing = CLIPFrameEncoder(model_name="nonexistent/clip-does-not-exist-xyz", device="cpu")
    res_clip = clip_missing.encode_frames([])
    assert res_clip["status"] == "empty"
    det_empty = YOLOObjectDetector(model_name_or_path="yolo11n.pt", device="cpu").detect_frames([])
    assert det_empty["total_detections"] == 0 and det_empty["frames_processed"] == 0


def test_cross_module_multimodal_synchronization_and_timeline(tmp_path: Path) -> None:
    """Integration test proving detections, tracks, actions, sound events, ASR, and NLP insights align cleanly."""
    from src.multimodal.multimodal_fusion import build_unified_multimodal_timeline

    f25 = tmp_path / "f25.jpg"
    f40 = tmp_path / "f40.jpg"
    f25.write_bytes(b"img")
    f40.write_bytes(b"img")

    frames = [
        {"sample_index": 0, "timestamp_sec": 25.0, "path": str(f25)},
        {"sample_index": 1, "timestamp_sec": 40.0, "path": str(f40)},
    ]
    detections = {
        "capabilities": {"supports_cricket_specific_classes": False},
        "frames": [
            {"sample_index": 0, "timestamp_sec": 25.0, "frame_path": str(f25), "person_count": 3, "detections": [{"class_name": "sports ball", "confidence": 0.4}]},
            {"sample_index": 1, "timestamp_sec": 40.0, "frame_path": str(f40), "person_count": 1, "detections": []},
        ],
    }
    tracks = {
        "continuity_supported": True,
        "frames": [
            {"sample_index": 0, "timestamp_sec": 25.0, "active_tracks": 3, "tracks": []},
            {"sample_index": 1, "timestamp_sec": 40.0, "active_tracks": 1, "tracks": []},
        ],
    }
    actions = {
        "candidates": [
            {"timestamp_sec": 24.5, "start_sec": 24.5, "end_sec": 25.8, "action_label": "running_between_wickets", "confidence": 0.72, "evidence": "2 central tracks running"}
        ]
    }
    audio_an = {
        "sound_event_candidates": [
            {"timestamp_sec": 26.0, "end_sec": 28.5, "event_type": "crowd_cheering", "confidence": 0.88, "source": "MIT/ast"},
            {"timestamp_sec": 41.0, "end_sec": 42.0, "event_type": "applause", "confidence": 0.65, "source": "MIT/ast"},
        ]
    }
    transcription = {
        "segments": [
            {"start_sec": 24.8, "end_sec": 27.0, "text": "Huge six over long on!", "is_hallucinated": False},
            {"start_sec": 39.5, "end_sec": 42.0, "text": "Looking at the replay of that wicket earlier.", "is_hallucinated": False},
        ],
        "commentary_highlights": [
            {"timestamp_sec": 24.8, "end_sec": 27.0, "keywords": ["six"], "claim_label": "Commentary claim: Six", "text": "Huge six over long on!", "is_low_confidence": False},
            {"timestamp_sec": 39.5, "end_sec": 42.0, "keywords": ["wicket"], "claim_label": "Commentary claim: Wicket", "text": "Looking at the replay of that wicket earlier.", "is_low_confidence": False},
        ],
        "commentary_nlp": {
            "sentence_interpretations": [
                {"start_sec": 24.8, "end_sec": 27.0, "original_text": "Huge six over long on!", "ai_interpretation": {"plain_meaning": "Live call of a six.", "discussed_actions_events": ["sixes"], "temporal_context": "current_event", "statement_type": "factual_announcement"}},
                {"start_sec": 39.5, "end_sec": 42.0, "original_text": "Looking at the replay of that wicket earlier.", "ai_interpretation": {"plain_meaning": "Discusses replay of an earlier wicket.", "discussed_actions_events": ["wickets"], "temporal_context": "replay", "statement_type": "factual_announcement"}},
            ]
        },
    }

    tl = build_unified_multimodal_timeline(actions, audio_an, transcription, detections, tracks, frames)
    assert tl["verification_counts"]["Confirmed"] == 0  # Never auto-confirm six/wicket without verified cricket ball/stumps
    assert tl["event_count"] == 2

    live_six = tl["events"][0]
    assert live_six["event_type"] == "six" and live_six["verification_status"] == "Probable"
    assert live_six["evidence_frame_path"] == str(f25)
    assert "crowd_cheering" in live_six["audio_evidence"]
    assert "Huge six" in live_six["original_commentary"]
    assert "Live call" in live_six["ai_interpretation"]
    assert live_six["decision_explanation"]

    replay_wkt = tl["events"][1]
    assert replay_wkt["event_type"] == "wicket" and replay_wkt["verification_status"] == "Experimental"
    assert any("replay" in c.lower() for c in replay_wkt["conflicts_and_missing"])

    moments = tl["aligned_moments"]
    assert len(moments) == 2
    assert moments[0]["player_count"] == 3 and moments[0]["active_tracks"] == 3
    assert "crowd_cheering" in moments[0]["sound_events"]
    assert "Huge six" in moments[0]["original_speech"]
    assert "six" in moments[0]["candidate_events"]


def test_match_scorecard_and_result_analysis_honest_cues() -> None:
    from src.cricket.match_result import analyze_match_scorecard_and_result

    meta = {"filename": "INDIA-VS-PAKISTAN-SnapYT.App.mp4", "duration_sec": 2921.0}
    trans = {
        "segments": [
            {"start_sec": 120.0, "end_sec": 125.0, "text": "Pakistan reach 120/2 in 14.2 overs. Rizwan hits four!", "is_hallucinated": False},
            {"start_sec": 2840.0, "end_sec": 2845.0, "text": "Virat Cole finishes it — India won by 4 wickets!", "is_hallucinated": False},
        ],
        "commentary_nlp": {
            "sentence_interpretations": [
                {"start_sec": 100.0, "original_text": "Babar leads early.", "ai_interpretation": {"players_mentioned": ["Kohli", "Babar"], "teams_mentioned": ["India", "Pakistan"]}}
            ]
        },
    }
    mr = analyze_match_scorecard_and_result(meta, trans)
    assert "India" in mr["teams_identified"] and "Pakistan" in mr["teams_identified"]
    assert mr["official_result_verified"] is False
    assert "Unverified Commentary Cue Only" in mr["winner_status"]
    assert len(mr["score_progression_cues"]) >= 1
    assert len(mr["winner_result_cues"]) >= 1
    p_names = [p["player_name"] for p in mr["player_scorecards"]]
    assert "Virat Kohli" in p_names and "Mohammad Rizwan" in p_names and "Babar Azam" in p_names

    # Filename highlight cue also populates player scorecard without fabricating unverified stats
    mr_ab = analyze_match_scorecard_and_result({"filename": "ab_de_villiers_47_17_ipl2012.mp4", "duration_sec": 225.0}, {"segments": []})
    ab_cards = mr_ab["player_scorecards"]
    assert len(ab_cards) == 1 and ab_cards[0]["player_name"] == "AB de Villiers"
    assert "47 (17)" in ab_cards[0]["score_figures"]
    assert "Official Scorecard" not in ab_cards[0]["provenance"]
