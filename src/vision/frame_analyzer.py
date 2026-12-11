"""Frame-level visual quality, turf/pitch/boundary spatial heuristics, and scene framing analyzer."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import cv2
import numpy as np


def _estimate_turf_and_pitch_regions(frame_bgr: np.ndarray) -> Dict[str, float]:
    """Estimate spatial green turf, sandy/brown pitch strip, and white boundary-line heuristics (non-semantic)."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    h, w = frame_bgr.shape[:2]
    total_px = float(max(1, h * w))

    # Green outfield turf
    green_mask = cv2.inRange(hsv, np.array([30, 35, 35], dtype=np.uint8), np.array([90, 255, 255], dtype=np.uint8))
    green_ratio = float(np.count_nonzero(green_mask)) / total_px

    # Sandy / tan pitch soil corridor in central strip [0.25W..0.75W, 0.20H..0.90H]
    cy1, cy2 = int(0.20 * h), int(0.90 * h)
    cx1, cx2 = int(0.25 * w), int(0.75 * w)
    central_hsv = hsv[cy1:cy2, cx1:cx2]
    central_px = float(max(1, central_hsv.shape[0] * central_hsv.shape[1]))
    pitch_mask = cv2.inRange(central_hsv, np.array([10, 20, 95], dtype=np.uint8), np.array([32, 130, 245], dtype=np.uint8))
    pitch_strip_ratio = float(np.count_nonzero(pitch_mask)) / central_px

    # Bright white pixels potentially corresponding to creases or boundary markings (unverified color heuristic)
    white_mask = cv2.inRange(hsv, np.array([0, 0, 200], dtype=np.uint8), np.array([180, 45, 255], dtype=np.uint8))
    boundary_marking_ratio = float(np.count_nonzero(white_mask)) / total_px

    return {
        "green_turf_ratio": round(green_ratio, 3),
        "pitch_strip_ratio": round(pitch_strip_ratio, 3),
        "white_marking_ratio": round(boundary_marking_ratio, 3),
    }


def analyze_frames_visuals(
    frames_manifest: List[Dict[str, Any]],
    detection_frames: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Compute brightness, sharpness, turf/pitch spatial heuristics, and approximate camera-shot framing per frame."""
    det_by_idx = {f["sample_index"]: f for f in (detection_frames or [])}
    per_frame: List[Dict[str, Any]] = []

    for item in frames_manifest:
        img = cv2.imread(str(item["path"]))
        if img is None:
            continue
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray))
        contrast = float(np.std(gray))
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        region_stats = _estimate_turf_and_pitch_regions(img)
        green_ratio = region_stats["green_turf_ratio"]
        pitch_ratio = region_stats["pitch_strip_ratio"]

        det_rec = det_by_idx.get(item["sample_index"], {})
        persons = [d for d in det_rec.get("detections", []) if d.get("class_name") == "person"]
        if persons:
            median_height_ratio = float(np.median([(d["bbox_xyxy"][3] - d["bbox_xyxy"][1]) / max(1, h) for d in persons]))
        else:
            median_height_ratio = 0.0

        if green_ratio >= 0.25 and (len(persons) >= 3 or (0.04 <= median_height_ratio <= 0.35)):
            shot_framing = "wide_or_pitch_view"
        elif median_height_ratio > 0.45:
            shot_framing = "close_up_or_celebration"
        elif green_ratio < 0.10:
            shot_framing = "crowd_graphics_or_replay_cut"
        else:
            shot_framing = "medium_action_view"

        per_frame.append(
            {
                "sample_index": item["sample_index"],
                "timestamp_sec": item["timestamp_sec"],
                "brightness": round(brightness, 2),
                "contrast": round(contrast, 2),
                "sharpness": round(sharpness, 2),
                "green_turf_ratio": green_ratio,
                "pitch_strip_ratio": pitch_ratio,
                "white_marking_ratio": region_stats["white_marking_ratio"],
                "median_person_height_ratio": round(median_height_ratio, 3),
                "shot_framing": shot_framing,
            }
        )

    framing_counts: Dict[str, int] = {}
    for rec in per_frame:
        sf = rec["shot_framing"]
        framing_counts[sf] = framing_counts.get(sf, 0) + 1

    return {
        "frames_analyzed": len(per_frame),
        "avg_brightness": round(float(np.mean([r["brightness"] for r in per_frame])), 2) if per_frame else 0.0,
        "avg_sharpness": round(float(np.mean([r["sharpness"] for r in per_frame])), 2) if per_frame else 0.0,
        "avg_green_turf_ratio": round(float(np.mean([r["green_turf_ratio"] for r in per_frame])), 3) if per_frame else 0.0,
        "avg_pitch_strip_ratio": round(float(np.mean([r["pitch_strip_ratio"] for r in per_frame])), 3) if per_frame else 0.0,
        "region_note": "Turf, pitch strip, and white marking ratios are HSV spatial heuristics, not semantic segmentation.",
        "framing_distribution": framing_counts,
        "frames": per_frame,
    }
