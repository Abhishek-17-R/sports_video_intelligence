"""Automated tests for player tracking and trajectory summaries."""
from __future__ import annotations

from pathlib import Path

from src.vision.object_tracker import IOUCentroidTracker, PlayerTracker


def test_iou_centroid_tracker_continuity_and_gap_handling() -> None:
    tracker = IOUCentroidTracker(max_age=2)

    # Frame 0: one player
    t0 = tracker.update(
        [{"class_name": "person", "confidence": 0.9, "bbox_xyxy": [100, 100, 140, 200], "center_xy": [120, 150]}],
        sample_index=0,
        timestamp_sec=0.0,
    )
    assert len(t0) == 1
    tid = t0[0]["track_id"]

    # Frame 1: missing detection (should coast without crashing)
    t1 = tracker.update([], sample_index=1, timestamp_sec=1.0)
    assert t1 == []

    # Frame 2: player reappears nearby -> keeps same temporary ID
    t2 = tracker.update(
        [{"class_name": "person", "confidence": 0.88, "bbox_xyxy": [110, 102, 150, 202], "center_xy": [130, 152]}],
        sample_index=2,
        timestamp_sec=2.0,
    )
    assert len(t2) == 1
    assert t2[0]["track_id"] == tid


def test_player_tracker_summary_from_detections(tmp_path: Path) -> None:
    detection_payload = {
        "frames": [
            {
                "sample_index": 0,
                "timestamp_sec": 0.0,
                "width": 640,
                "height": 360,
                "detections": [
                    {"class_name": "person", "confidence": 0.9, "bbox_xyxy": [100, 100, 140, 180], "center_xy": [120, 140]}
                ],
            },
            {
                "sample_index": 1,
                "timestamp_sec": 1.0,
                "width": 640,
                "height": 360,
                "detections": [
                    {"class_name": "person", "confidence": 0.85, "bbox_xyxy": [130, 100, 170, 180], "center_xy": [150, 140]}
                ],
            },
        ]
    }
    tracker = PlayerTracker()
    res = tracker.track_from_detections(detection_payload, output_dir=tmp_path)
    assert res["status"] == "ok"
    assert res["unique_track_count"] == 1
    assert res["track_summaries"][0]["total_displacement_px"] == 30.0
    assert (tmp_path / "tracking.json").exists()


def test_camera_cut_detection_resets_tracks(tmp_path: Path) -> None:
    import cv2
    import numpy as np
    from src.vision.object_tracker import detect_camera_cuts

    f0 = tmp_path / "f0.jpg"
    f1 = tmp_path / "f1.jpg"
    # Dark frame -> bright frame triggers a shot cut
    cv2.imwrite(str(f0), np.full((72, 128, 3), 20, dtype=np.uint8))
    cv2.imwrite(str(f1), np.full((72, 128, 3), 230, dtype=np.uint8))
    manifest = [
        {"sample_index": 0, "timestamp_sec": 0.0, "path": str(f0)},
        {"sample_index": 1, "timestamp_sec": 1.0, "path": str(f1)},
    ]
    cuts = detect_camera_cuts(manifest)
    assert len(cuts) == 1
    assert cuts[0]["sample_index"] == 1

    det_payload = {
        "frames": [
            {
                "sample_index": 0,
                "timestamp_sec": 0.0,
                "width": 640,
                "height": 360,
                "detections": [{"class_name": "person", "confidence": 0.9, "bbox_xyxy": [100, 100, 140, 180], "center_xy": [120, 140]}],
            },
            {
                "sample_index": 1,
                "timestamp_sec": 1.0,
                "width": 640,
                "height": 360,
                "detections": [{"class_name": "person", "confidence": 0.9, "bbox_xyxy": [100, 100, 140, 180], "center_xy": [120, 140]}],
            },
        ]
    }
    res = PlayerTracker().track_from_detections(det_payload, frames_manifest=manifest)
    assert res["camera_cuts_detected"] == 1
    # Because of camera cut, frame 1 receives a fresh temporary ID rather than falsely reusing ID 1
    assert res["unique_track_count"] == 2


def test_time_gap_prevents_fake_long_tracks_and_evaluates_consecutive() -> None:
    from src.vision.object_tracker import evaluate_tracking

    # Sparse Quick-Analysis gap (49.5s apart) must NOT link detections into a 49.5s track
    sparse_det = {
        "frames": [
            {
                "sample_index": 0,
                "timestamp_sec": 0.0,
                "width": 640,
                "height": 360,
                "detections": [{"class_name": "person", "confidence": 0.9, "bbox_xyxy": [100, 100, 140, 180], "center_xy": [120, 140]}],
            },
            {
                "sample_index": 1,
                "timestamp_sec": 49.5,
                "width": 640,
                "height": 360,
                "detections": [{"class_name": "person", "confidence": 0.9, "bbox_xyxy": [105, 102, 145, 182], "center_xy": [125, 142]}],
            },
        ]
    }
    sparse_res = PlayerTracker().track_from_detections(sparse_det, max_time_gap_sec=2.5, min_track_frames=3)
    assert sparse_res["continuity_supported"] is False
    assert sparse_res["valid_track_count"] == 0
    assert sparse_res["short_or_single_frame_track_count"] == 2
    assert all(t["duration_sec"] == 0.0 for t in sparse_res["track_summaries"])

    # Consecutive dense frames (0.2s apart) form a valid continuous track
    dense_det = {
        "frames": [
            {
                "sample_index": i,
                "timestamp_sec": round(i * 0.2, 2),
                "width": 640,
                "height": 360,
                "detections": [
                    {
                        "class_name": "person",
                        "confidence": 0.9,
                        "bbox_xyxy": [100 + i * 5, 100, 140 + i * 5, 180],
                        "center_xy": [120 + i * 5, 140],
                    }
                ],
            }
            for i in range(5)
        ]
    }
    dense_res = PlayerTracker().track_from_detections(dense_det, max_time_gap_sec=2.5, min_track_frames=3)
    assert dense_res["continuity_supported"] is True
    assert dense_res["valid_track_count"] == 1
    assert dense_res["valid_track_summaries"][0]["duration_sec"] == 0.8

    gt_frames = [
        {"sample_index": i, "tracks": [{"track_id": 99, "bbox_xyxy": [100 + i * 5, 100, 140 + i * 5, 180]}]}
        for i in range(5)
    ]
    eval_res = evaluate_tracking(dense_res["frames"], gt_frames)
    assert eval_res["status"] == "ok"
    assert eval_res["id_switches"] == 0
    assert eval_res["mota_approx"] == 1.0
