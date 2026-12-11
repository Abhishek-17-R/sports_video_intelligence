"""Automated tests for YOLO object detection interface and exports."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.vision.object_detector import YOLOObjectDetector


def test_detector_capabilities_and_inference(tmp_path: Path) -> None:
    detector = YOLOObjectDetector(model_name_or_path="yolo11n.pt", device="cpu")
    caps = detector.get_capabilities()
    assert caps["supports_cricket_specific_classes"] is False
    assert "person" in caps["verified_classes"]
    assert caps["model_class_count"] >= 80
    assert "cricket_ball" in caps["custom_cricket_dataset_spec"]["required_classes"]

    frame_path = tmp_path / "frame_00000_t0000.00s.jpg"
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    cv2.imwrite(str(frame_path), img)

    manifest = [
        {
            "sample_index": 0,
            "source_frame_index": 0,
            "timestamp_sec": 0.0,
            "path": str(frame_path),
            "width": 640,
            "height": 360,
        }
    ]
    out_dir = tmp_path / "det_out"
    res = detector.detect_frames(manifest, conf=0.30, imgsz=640, output_dir=out_dir)
    assert res["status"] == "ok"
    assert res["frames_processed"] == 1
    assert "actual_model_detections_count" in res["separation_summary"]
    assert "unverified_proxy_detections_count" in res["separation_summary"]
    assert set(res["confidence_summary"].keys()) == {"min", "p25", "median", "mean", "max"}
    assert (out_dir / "detections.json").exists()
    assert (out_dir / "detections.csv").exists()


def test_evaluate_detections_precision_recall_map() -> None:
    from src.vision.object_detector import evaluate_detections

    preds = {
        0: [
            {"class_name": "person", "confidence": 0.95, "bbox_xyxy": [10, 10, 50, 100]},
            {"class_name": "person", "confidence": 0.40, "bbox_xyxy": [200, 200, 220, 240]},
        ]
    }
    gt = {
        0: [
            {"class_name": "person", "bbox_xyxy": [12, 12, 48, 98]},
        ]
    }
    metrics = evaluate_detections(preds, gt, iou_threshold=0.50)
    assert metrics["status"] == "ok"
    assert metrics["mAP"] == 1.0
    assert metrics["per_class"]["person"]["tp"] == 1
    assert metrics["per_class"]["person"]["fp"] == 1
    assert metrics["per_class"]["person"]["recall"] == 1.0
    assert metrics["per_class"]["person"]["precision"] == 0.5


def test_small_object_tiling_deduplication_and_object_audit() -> None:
    from src.vision.object_detector import format_cricket_display_label, to_cricket_analysis_label

    detector = YOLOObjectDetector(model_name_or_path="yolo11n.pt", device="cpu")
    caps = detector.get_capabilities()
    obj_audit = caps.get("object_support_status", {})
    assert "Umpires" in obj_audit and "Stumps / Wickets / Bails" in obj_audit
    assert to_cricket_analysis_label("sports ball") == "Cricket Ball"
    assert to_cricket_analysis_label("baseball bat") == "Cricket Bat"
    assert "COCO" in format_cricket_display_label("sports ball", is_cricket_specific=False)

    dups = [
        {"class_name": "person", "confidence": 0.88, "bbox_xyxy": [100.0, 50.0, 160.0, 200.0]},
        {"class_name": "person", "confidence": 0.62, "bbox_xyxy": [102.0, 52.0, 158.0, 198.0]},
        {"class_name": "sports ball", "confidence": 0.45, "bbox_xyxy": [300.0, 210.0, 312.0, 222.0]},
    ]
    deduped = YOLOObjectDetector._deduplicate_detections(dups, iou_thresh=0.55)
    assert len(deduped) == 2
    assert deduped[0]["confidence"] == 0.88
