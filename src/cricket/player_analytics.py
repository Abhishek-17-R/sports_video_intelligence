"""Cricket player counts, presence timelines, anonymous track insights, and separated movement vs batting/fielding activity."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np


def _zone_from_x(norm_x: float) -> str:
    if norm_x < 0.35:
        return "left_wing"
    if norm_x > 0.65:
        return "right_wing"
    return "central_pitch_corridor"


def _tracks_active_in_window(trk_frames: List[Dict[str, Any]], start_sec: float, end_sec: float) -> List[str]:
    tids: List[int] = []
    for fr in trk_frames:
        ts = float(fr.get("timestamp_sec", 0.0))
        if (start_sec - 0.5) <= ts <= (end_sec + 0.5):
            for tr in fr.get("tracks", []):
                tid = int(tr["track_id"])
                if tid not in tids:
                    tids.append(tid)
    return [f"Track #{t} (temporary ID)" for t in tids[:6]]


def compute_player_analytics(
    detection_payload: Optional[Dict[str, Any]],
    tracking_payload: Optional[Dict[str, Any]],
    action_result: Optional[Dict[str, Any]] = None,
    event_timeline: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute per-frame counts, factual movement telemetry, and unverified batting/fielding candidates.

    Strict rules:
    - Track IDs are temporary anonymous visual identifiers only, never player identities.
    - Observed movement (displacement/speed in px) is kept strictly separate from cricket batting/fielding action hypotheses.
    - Individual player statistics (runs, balls faced, strike rate, catches, wickets) are never invented.
    """
    det_frames = (detection_payload or {}).get("frames", [])
    trk_summaries = (tracking_payload or {}).get("track_summaries", [])
    trk_frames = (tracking_payload or {}).get("frames", [])
    trajectories = (tracking_payload or {}).get("trajectories", {})
    continuity_supported = bool((tracking_payload or {}).get("continuity_supported", False))
    action_cands = (action_result or {}).get("candidates", [])
    timeline_events = (event_timeline or {}).get("events", [])
    frame_path_by_idx = {f["sample_index"]: f.get("frame_path", "") for f in det_frames}

    per_frame_counts: List[Dict[str, Any]] = []
    counts: List[int] = []
    for fr in det_frames:
        p_count = int(fr.get("person_count", 0))
        counts.append(p_count)
        per_frame_counts.append(
            {
                "sample_index": fr["sample_index"],
                "timestamp_sec": fr["timestamp_sec"],
                "player_count": p_count,
                "total_detections": fr.get("detection_count", p_count),
            }
        )

    enriched_tracks: List[Dict[str, Any]] = []
    anonymous_track_observations: List[Dict[str, Any]] = []
    for tr in trk_summaries:
        speed = float(tr.get("avg_speed_px_per_sec", 0.0))
        is_short = bool(tr.get("is_short_track", False))
        if not continuity_supported or is_short:
            movement_state = "insufficient_temporal_continuity"
            verif = "Unverified (sparse/short observation)"
        elif speed >= 45.0:
            movement_state = "high_movement"
            verif = "Observed image movement only (action unverified)"
        elif speed >= 15.0:
            movement_state = "moderate_movement"
            verif = "Observed image movement only (action unverified)"
        else:
            movement_state = "stationary_or_low"
            verif = "Observed image movement only (action unverified)"
        enriched_tracks.append({**tr, "activity_tier": movement_state})

        tid_str = str(tr["track_id"])
        pts = trajectories.get(tid_str, [])
        zones = [_zone_from_x(float(p["norm_xy"][0])) for p in pts if p.get("norm_xy")]
        dom_zone = max(set(zones), key=zones.count) if zones else "unknown"
        ev_frames = [
            frame_path_by_idx[p["sample_index"]]
            for p in pts[:3]
            if p.get("sample_index") in frame_path_by_idx and frame_path_by_idx[p["sample_index"]]
        ]
        anonymous_track_observations.append(
            {
                "temporary_track_label": tr.get("label", f"Track #{tid_str} (temporary ID)"),
                "track_id": int(tr["track_id"]),
                "is_temporary_id_only": True,
                "frames_tracked": tr.get("frames_tracked", 0),
                "is_short_track": is_short,
                "time_span": f"{tr.get('first_seen_sec', 0.0):.2f}s–{tr.get('last_seen_sec', 0.0):.2f}s",
                "duration_sec": tr.get("duration_sec", 0.0),
                "displacement_px": tr.get("total_displacement_px", 0.0),
                "avg_speed_px_per_sec": tr.get("avg_speed_px_per_sec", 0.0),
                "dominant_zone": dom_zone,
                "observed_movement": movement_state,
                "activity_tier": movement_state,
                "observation_status": verif,
                "avg_confidence": tr.get("avg_confidence", 0.0),
                "evidence_frame": ev_frames[0] if ev_frames else "",
                "evidence_frames": ev_frames,
                "verified_player_statistics": "Unavailable (no GT player identity or match scorecard)",
            }
        )

    # Only report cricket batting/fielding action candidates when consecutive visual evidence supports them
    batting_cands = [
        a for a in action_cands
        if continuity_supported and (a.get("category") == "batting" or a.get("action_label") in {"other_batting_actions", "running_between_wickets"})
    ]
    ball_contact_cands = [
        ev for ev in timeline_events
        if ev.get("event_type") in {"bat_ball_contact", "batting_shot"}
    ]
    central_tracks = [t for t in anonymous_track_observations if t["dominant_zone"] == "central_pitch_corridor" and not t["is_short_track"] and continuity_supported]

    def _format_action_candidate(a: Dict[str, Any]) -> Dict[str, Any]:
        st_s = float(a.get("start_sec", a.get("timestamp_sec", 0.0)))
        en_s = float(a.get("end_sec", st_s))
        conf = float(a.get("confidence", 0.0))
        trk_ids = _tracks_active_in_window(trk_frames, st_s, en_s)
        status = (
            "Unverified / Experimental (visual heuristic)"
            if conf >= 0.50
            else "Unverified / Low Confidence (uncertain visual evidence)"
        )
        return {
            "start_sec": round(st_s, 2),
            "end_sec": round(en_s, 2),
            "temporary_track_ids": ", ".join(trk_ids) if trk_ids else "None",
            "label": a.get("action_label"),
            "confidence": round(conf, 2),
            "verification_status": status,
            "evidence": a.get("evidence", ""),
            "evidence_frame": frame_path_by_idx.get(a.get("sample_index"), ""),
        }

    batting_activity_summary = {
        "batting_action_candidates_count": len(batting_cands),
        "central_pitch_valid_tracks": len(central_tracks),
        "experimental_ball_contact_candidates": len(ball_contact_cands),
        "supported_stroke_categories": [a.get("action_label") for a in batting_cands[:10]] or ["None reliably classified without custom stroke model"],
        "unsupported_stroke_categories": ["cover_drive", "pull_shot", "cut_shot", "sweep", "defensive_shot (require custom stroke model)"],
        "candidate_timestamps": [_format_action_candidate(a) for a in batting_cands[:20]],
    }

    fielding_cands = [
        a for a in action_cands
        if continuity_supported and (a.get("category") == "fielding" or a.get("action_label") in {"stop", "celebration"})
    ]
    wing_tracks = [t for t in anonymous_track_observations if t["dominant_zone"] in {"left_wing", "right_wing"} and not t["is_short_track"] and continuity_supported]
    high_motion_tracks = [t for t in anonymous_track_observations if t["observed_movement"] == "high_movement" and not t["is_short_track"]]

    fielding_activity_summary = {
        "fielding_action_candidates_count": len(fielding_cands),
        "outfield_wing_valid_tracks": len(wing_tracks),
        "high_movement_valid_tracks": len(high_motion_tracks),
        "unsupported_fielding_classes": ["catch", "throw", "dive", "ball_pickup (require cricket_ball + pose/temporal classifier)"],
        "candidate_timestamps": [_format_action_candidate(a) for a in fielding_cands[:20]],
    }

    player_performance_insights = {
        "ground_truth_identity_linked": False,
        "continuity_supported": continuity_supported,
        "identity_policy": (
            "Track IDs (e.g. Track #3 (temporary ID)) are temporary anonymous visual tracking numbers only. "
            "Observed movement (px displacement/speed) is separated strictly from unverified batting/fielding hypotheses. "
            "Player names, runs, balls faced, strike rates, wickets, catches, dismissals, and bowling figures are NEVER invented."
        ),
        "batting_activity_summary": batting_activity_summary,
        "fielding_activity_summary": fielding_activity_summary,
        "anonymous_track_observations": anonymous_track_observations,
        "verified_statistics": {},
        "unverified_observations_note": (
            "Without verified player identity and ground-truth match linkage, all track insights remain anonymous "
            "and action hypotheses remain unverified/experimental."
        ),
    }

    return {
        "frames_evaluated": len(per_frame_counts),
        "avg_players_per_frame": round(float(np.mean(counts)), 2) if counts else 0.0,
        "max_players_in_frame": int(max(counts)) if counts else 0,
        "min_players_in_frame": int(min(counts)) if counts else 0,
        "unique_temporary_tracks": len(enriched_tracks),
        "longest_track_duration_sec": max((t["duration_sec"] for t in enriched_tracks), default=0.0),
        "per_frame_counts": per_frame_counts,
        "track_activity": enriched_tracks,
        "player_performance_insights": player_performance_insights,
    }
