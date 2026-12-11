"""Image-space player movement kinematics (strictly without uncalibrated meter claims)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np


def analyze_player_movements(
    tracking_payload: Optional[Dict[str, Any]],
    frame_width: int = 640,
    max_time_gap_sec: float = 2.5,
) -> Dict[str, Any]:
    """Analyze per-track displacement and image-space pixel speed over continuous steps.

    Does not fabricate real-world meter distances or km/h speeds without camera homography calibration.
    """
    trajectories = (tracking_payload or {}).get("trajectories", {})
    per_track: List[Dict[str, Any]] = []
    time_series_speed: List[Dict[str, Any]] = []

    for tid_str, pts in trajectories.items():
        if len(pts) < 2:
            continue
        sorted_pts = sorted(pts, key=lambda p: p["sample_index"])
        step_speeds: List[float] = []
        total_px = 0.0
        continuous_steps = 0

        for i in range(1, len(sorted_pts)):
            p0, p1 = sorted_pts[i - 1], sorted_pts[i]
            dt = float(p1["timestamp_sec"] - p0["timestamp_sec"])
            if dt <= 0 or dt > max_time_gap_sec:
                continue
            dist_px = float(np.hypot(p1["center_xy"][0] - p0["center_xy"][0], p1["center_xy"][1] - p0["center_xy"][1]))
            speed_px = dist_px / dt
            total_px += dist_px
            continuous_steps += 1
            step_speeds.append(speed_px)
            time_series_speed.append(
                {
                    "timestamp_sec": p1["timestamp_sec"],
                    "track_id": int(tid_str),
                    "speed_px_per_sec": round(speed_px, 2),
                }
            )

        if continuous_steps == 0:
            continue

        net_dx = sorted_pts[-1]["center_xy"][0] - sorted_pts[0]["center_xy"][0]
        net_dy = sorted_pts[-1]["center_xy"][1] - sorted_pts[0]["center_xy"][1]
        net_disp_px = float(np.hypot(net_dx, net_dy))

        per_track.append(
            {
                "track_id": int(tid_str),
                "points_count": len(sorted_pts),
                "continuous_steps": continuous_steps,
                "total_distance_px": round(total_px, 1),
                "net_displacement_px": round(net_disp_px, 1),
                "peak_speed_px_per_sec": round(max(step_speeds), 2) if step_speeds else 0.0,
                "avg_speed_px_per_sec": round(float(np.mean(step_speeds)), 2) if step_speeds else 0.0,
            }
        )

    per_track.sort(key=lambda r: r["total_distance_px"], reverse=True)
    return {
        "calibration_note": (
            "All displacements and speeds are reported in uncalibrated image-space pixels (px, px/s). "
            "Real-world meter distances are not computed without field homography calibration; "
            f"steps across gaps > {max_time_gap_sec:.1f}s are excluded."
        ),
        "tracks_with_motion": len(per_track),
        "max_peak_speed_px_per_sec": max((r["peak_speed_px_per_sec"] for r in per_track), default=0.0),
        "per_track_motion": per_track,
        "speed_timeline": sorted(time_series_speed, key=lambda x: x["timestamp_sec"]),
    }
