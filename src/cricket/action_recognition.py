"""Modular temporal cricket action recognition, taxonomy capability mapping, and GT evaluation."""
from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.utils.logging_config import get_logger

logger = get_logger("cricket.action_recognition")


CRICKET_ACTION_TAXONOMY: Dict[str, Dict[str, Dict[str, str]]] = {
    "batting": {
        "cover_drive": {
            "status": "unsupported_without_custom_model",
            "reason": "Requires fine-grained bat/pose temporal VideoMAE/TimeSformer model trained on batting stroke datasets (e.g., CricShot10).",
        },
        "pull_shot": {
            "status": "unsupported_without_custom_model",
            "reason": "Requires stroke-specific temporal classifier + bat trajectory; cannot be inferred reliably from generic person boxes.",
        },
        "cut_shot": {
            "status": "unsupported_without_custom_model",
            "reason": "Requires stroke-specific temporal classifier trained on labeled cricket stroke clips.",
        },
        "sweep": {
            "status": "unsupported_without_custom_model",
            "reason": "Requires fine-grained batsman posture & bat sweep classifier.",
        },
        "defensive_shot": {
            "status": "unsupported_without_custom_model",
            "reason": "Cannot distinguish forward/back defense without bat/pose stroke model.",
        },
        "other_batting_actions": {
            "status": "experimental_heuristic",
            "reason": "Consecutive pitch-view frames with low lateral player displacement give Experimental pitch/batting setup cues only.",
        },
    },
    "bowling": {
        "run_up": {
            "status": "experimental_heuristic",
            "reason": "Consecutive pitch-corridor acceleration in wide view produces Experimental run-up/delivery candidate windows.",
        },
        "delivery": {
            "status": "experimental_heuristic",
            "reason": "Combined pitch-view consecutive motion burst + delivery setup gives Experimental delivery window only.",
        },
        "ball_release": {
            "status": "unsupported_without_custom_model",
            "reason": "Requires cricket ball detection + high-FPS (>25 FPS) wrist-release detection.",
        },
        "follow_through": {
            "status": "unsupported_without_custom_model",
            "reason": "Requires bowler skeleton keypoint sequence and ball-release anchor.",
        },
    },
    "fielding": {
        "catch": {
            "status": "unsupported_without_custom_model",
            "reason": "Requires verified cricket_ball detection and hand/catch temporal classifier.",
        },
        "throw": {
            "status": "unsupported_without_custom_model",
            "reason": "Requires throwing arm pose estimation + ball trajectory.",
        },
        "stop": {
            "status": "experimental_heuristic",
            "reason": "Consecutive outfield sprint deceleration may indicate Experimental fielding stop/sprint cue only.",
        },
        "dive": {
            "status": "unsupported_without_custom_model",
            "reason": "Requires horizontal/diving pose bounding-box aspect ratio + temporal classifier.",
        },
        "ball_pickup": {
            "status": "unsupported_without_custom_model",
            "reason": "Requires verified cricket_ball tracking.",
        },
    },
    "match_events": {
        "bat_ball_contact": {
            "status": "experimental_multimodal",
            "reason": "Only inferred experimentally from audio transient impulses paired with commentary/pitch framing; not visually verified.",
        },
        "running_between_wickets": {
            "status": "experimental_heuristic",
            "reason": "Two or more central pitch-corridor tracks moving simultaneously across consecutive frames form Experimental running candidates.",
        },
        "boundary": {
            "status": "experimental_multimodal",
            "reason": "Boundary cannot be verified visually without ball-rope tracking; flagged Probable/Experimental via multimodal fusion.",
        },
        "six": {
            "status": "experimental_multimodal",
            "reason": "Six cannot be verified visually from generic person YOLO; flagged Probable/Experimental via multimodal fusion.",
        },
        "wicket": {
            "status": "experimental_multimodal",
            "reason": "Wicket cannot be confirmed visually without verified stumps/bails/ball model.",
        },
        "appeal": {
            "status": "experimental_multimodal",
            "reason": "Inferred via commentary/audio keywords paired with pitch framing; never confirmed by sound alone.",
        },
        "celebration": {
            "status": "experimental_heuristic",
            "reason": "Close-up foreground player framing following a pitch sequence gives Experimental celebration cut candidates.",
        },
        "crowd_reaction": {
            "status": "experimental_multimodal",
            "reason": "Identified via AudioSet AST cheering/applause + RMS crowd energy surges.",
        },
    },
}


def build_action_capability_report(has_custom_temporal_model: bool = False, custom_model_labels: Optional[List[str]] = None) -> Dict[str, Any]:
    """Return an explicit audit of which cricket action classes are supported, experimental, or unsupported."""
    custom_set = {lbl.lower() for lbl in (custom_model_labels or [])}
    supported_model_classes: List[str] = []
    experimental_classes: List[str] = []
    unsupported_classes: List[Dict[str, str]] = []

    for cat, items in CRICKET_ACTION_TAXONOMY.items():
        for cls_name, meta in items.items():
            if has_custom_temporal_model and cls_name.lower() in custom_set:
                supported_model_classes.append(f"{cat}:{cls_name}")
            elif meta["status"] in {"experimental_heuristic", "experimental_multimodal"}:
                experimental_classes.append(f"{cat}:{cls_name}")
            else:
                unsupported_classes.append(
                    {
                        "category": cat,
                        "action_class": cls_name,
                        "reason": meta["reason"],
                    }
                )

    return {
        "has_custom_temporal_model": has_custom_temporal_model,
        "supported_model_classes": supported_model_classes,
        "experimental_heuristic_classes": experimental_classes,
        "unsupported_classes": unsupported_classes,
        "unsupported_count": len(unsupported_classes),
    }


def _try_run_local_temporal_model(
    frames_manifest: Sequence[Dict[str, Any]],
    window_indices: List[int],
    model_path: str,
) -> Optional[Tuple[str, float, str]]:
    """Run locally stored HuggingFace VideoMAE/TimeSformer checkpoint if configured via CUSTOM_CRICKET_ACTION_MODEL."""
    p = Path(model_path)
    if not p.exists():
        return None
    try:
        import torch
        from transformers import AutoImageProcessor, AutoModelForVideoClassification

        prev_offline = os.environ.get("HF_HUB_OFFLINE")
        try:
            os.environ["HF_HUB_OFFLINE"] = "1"
            processor = AutoImageProcessor.from_pretrained(str(p), local_files_only=True)
            model = AutoModelForVideoClassification.from_pretrained(str(p), local_files_only=True)
        finally:
            if prev_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_offline
        model.eval()
        rgb_frames = []
        for idx in window_indices[:16]:
            img = cv2.imread(str(frames_manifest[idx]["path"]))
            if img is not None:
                rgb_frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if len(rgb_frames) < 4:
            return None
        inputs = processor(rgb_frames, return_tensors="pt")
        with torch.no_grad():
            probs = torch.softmax(model(**inputs).logits, dim=-1)[0]
            top_p, top_i = torch.topk(probs, 1)
        label = str(model.config.id2label.get(int(top_i[0]), "unknown"))
        return label, round(float(top_p[0]), 3), str(p.name)
    except Exception as exc:
        logger.warning("Custom temporal model inference failed (%s): %s", model_path, exc)
        return None


def _split_consecutive_shot_runs(
    trk_frames: List[Dict[str, Any]],
    max_time_gap_sec: float = 2.5,
) -> List[List[Dict[str, Any]]]:
    """Partition tracked frames into continuous, unbroken shot segments without sparse or camera-cut bridges."""
    runs: List[List[Dict[str, Any]]] = []
    cur: List[Dict[str, Any]] = []
    for fr in trk_frames:
        ts = float(fr.get("timestamp_sec", 0.0))
        is_cut = bool(fr.get("camera_cut_before", False))
        if not cur:
            cur = [fr]
            continue
        prev_ts = float(cur[-1].get("timestamp_sec", 0.0))
        if is_cut or (ts - prev_ts) > max_time_gap_sec or (ts - prev_ts) <= 0.0:
            runs.append(cur)
            cur = [fr]
        else:
            cur.append(fr)
    if cur:
        runs.append(cur)
    return runs


def detect_experimental_actions(
    tracking_payload: Optional[Dict[str, Any]],
    frame_visuals: Optional[Dict[str, Any]] = None,
    frames_manifest: Optional[Sequence[Dict[str, Any]]] = None,
    max_time_gap_sec: float = 2.5,
    window_size: int = 4,
    custom_model_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Temporal sliding-window action recognition across unbroken consecutive-frame sequences.

    - Requires consecutive frames (no cross-gap stitching on sparse uniform sampling or camera cuts).
    - Keeps every cue explicitly tagged Experimental (or Unsupported for unconfigured fine-grained strokes).
    """
    trk_frames = (tracking_payload or {}).get("frames", [])
    vis_by_idx = {f["sample_index"]: f for f in (frame_visuals or {}).get("frames", [])}
    model_env = custom_model_path or os.getenv("CUSTOM_CRICKET_ACTION_MODEL")

    runs = _split_consecutive_shot_runs(trk_frames, max_time_gap_sec=max_time_gap_sec)
    consecutive_runs = [r for r in runs if len(r) >= 2]
    is_sparse = len(trk_frames) >= 2 and len(consecutive_runs) == 0

    candidates: List[Dict[str, Any]] = []

    if not is_sparse:
        for run in consecutive_runs:
            # Compute frame-to-frame kinematics strictly inside unbroken shot run
            win_len = max(2, min(window_size, len(run)))
            step = max(1, win_len // 2)
            for start_i in range(0, len(run) - 1, step):
                win = run[start_i : start_i + win_len]
                if len(win) < 2:
                    continue
                t_start = float(win[0]["timestamp_sec"])
                t_end = float(win[-1]["timestamp_sec"])
                if t_end <= t_start:
                    continue

                prev_centers: Dict[int, tuple[float, float, float]] = {}
                max_speeds: List[float] = []
                central_motion_speeds: List[float] = []
                central_counts: List[int] = []
                total_tracks_counts: List[int] = []
                green_ratios: List[float] = []
                framings: List[str] = []

                for fr in win:
                    s_idx = fr["sample_index"]
                    ts = float(fr["timestamp_sec"])
                    vis = vis_by_idx.get(s_idx, {})
                    framings.append(str(vis.get("shot_framing", "unknown")))
                    green_ratios.append(float(vis.get("green_turf_ratio", 0.0)))
                    tracks = fr.get("tracks", [])
                    total_tracks_counts.append(len(tracks))

                    frame_speeds: List[float] = []
                    central_cnt = 0
                    for tr in tracks:
                        tid = int(tr["track_id"])
                        cx, cy = tr["center_xy"]
                        nx, ny = tr["norm_xy"]
                        in_central = 0.28 <= nx <= 0.72 and 0.22 <= ny <= 0.88
                        if in_central:
                            central_cnt += 1
                        if tid in prev_centers:
                            px, py, pt = prev_centers[tid]
                            dt = ts - pt
                            if 0.0 < dt <= max_time_gap_sec:
                                spd = float(np.hypot(cx - px, cy - py)) / dt
                                frame_speeds.append(spd)
                                if in_central:
                                    central_motion_speeds.append(spd)
                        prev_centers[tid] = (cx, cy, ts)
                    central_counts.append(central_cnt)
                    if frame_speeds:
                        max_speeds.append(max(frame_speeds))

                avg_green = float(np.mean(green_ratios)) if green_ratios else 0.0
                avg_central = float(np.mean(central_counts)) if central_counts else 0.0
                avg_tracks = float(np.mean(total_tracks_counts)) if total_tracks_counts else 0.0
                peak_spd = max(max_speeds) if max_speeds else 0.0
                mean_spd = float(np.mean(max_speeds)) if max_speeds else 0.0
                dominant_framing = max(set(framings), key=framings.count) if framings else "unknown"

                # Optional pluggable local VideoMAE / TimeSformer inference
                model_pred = None
                if model_env and frames_manifest:
                    idx_list = [int(fr["sample_index"]) for fr in win if int(fr["sample_index"]) < len(frames_manifest)]
                    if idx_list:
                        model_pred = _try_run_local_temporal_model(frames_manifest, idx_list, model_env)

                if model_pred is not None:
                    lbl, conf, m_name = model_pred
                    cat = "batting" if any(k in lbl.lower() for k in ("drive", "pull", "cut", "sweep", "defense")) else "bowling" if "bowl" in lbl.lower() else "fielding"
                    candidates.append(
                        {
                            "timestamp_sec": round(t_start, 2),
                            "start_sec": round(t_start, 2),
                            "end_sec": round(t_end, 2),
                            "sample_index": win[0]["sample_index"],
                            "temporal_window_frames": len(win),
                            "category": cat,
                            "action_label": lbl,
                            "confidence": conf,
                            "verification_status": "Probable" if conf >= 0.70 else "Experimental",
                            "is_experimental": True,
                            "is_temporal_window": True,
                            "source": f"temporal_model:{m_name}",
                            "evidence": f"Local temporal model '{m_name}' over {len(win)} consecutive frames ({t_start:.2f}s–{t_end:.2f}s).",
                        }
                    )
                    continue

                # Honest temporal heuristics on unbroken shot windows
                if dominant_framing == "wide_or_pitch_view" and avg_central >= 2.0 and peak_spd >= 70.0 and len(central_motion_speeds) >= 2:
                    candidates.append(
                        {
                            "timestamp_sec": round(t_start, 2),
                            "start_sec": round(t_start, 2),
                            "end_sec": round(t_end, 2),
                            "sample_index": win[0]["sample_index"],
                            "temporal_window_frames": len(win),
                            "category": "match_events",
                            "action_label": "running_between_wickets",
                            "confidence": round(min(0.74, 0.44 + min(0.28, peak_spd / 350.0)), 2),
                            "verification_status": "Experimental",
                            "is_experimental": True,
                            "is_temporal_window": True,
                            "source": "temporal_motion_heuristic",
                            "evidence": (
                                f"Temporal window ({len(win)} frames, {t_start:.2f}s–{t_end:.2f}s): wide/pitch view "
                                f"with avg {avg_central:.1f} central players and peak speed {peak_spd:.1f} px/s."
                            ),
                        }
                    )
                elif dominant_framing == "wide_or_pitch_view" and avg_central >= 2.0 and peak_spd < 85.0:
                    candidates.append(
                        {
                            "timestamp_sec": round(t_start, 2),
                            "start_sec": round(t_start, 2),
                            "end_sec": round(t_end, 2),
                            "sample_index": win[0]["sample_index"],
                            "temporal_window_frames": len(win),
                            "category": "batting",
                            "action_label": "other_batting_actions",
                            "confidence": round(min(0.72, 0.42 + 0.28 * avg_green), 2),
                            "verification_status": "Experimental",
                            "is_experimental": True,
                            "is_temporal_window": True,
                            "source": "temporal_motion_heuristic",
                            "evidence": (
                                f"Temporal window ({len(win)} frames, {t_start:.2f}s–{t_end:.2f}s): steady pitch framing "
                                f"(green={avg_green:.2f}, central={avg_central:.1f}, mean_spd={mean_spd:.1f} px/s); "
                                "specific stroke type unsupported without stroke classifier."
                            ),
                        }
                    )
                elif peak_spd >= 110.0 and avg_tracks >= 2.0:
                    candidates.append(
                        {
                            "timestamp_sec": round(t_start, 2),
                            "start_sec": round(t_start, 2),
                            "end_sec": round(t_end, 2),
                            "sample_index": win[0]["sample_index"],
                            "temporal_window_frames": len(win),
                            "category": "fielding",
                            "action_label": "stop",
                            "confidence": round(min(0.70, 0.42 + min(0.25, peak_spd / 420.0)), 2),
                            "verification_status": "Experimental",
                            "is_experimental": True,
                            "is_temporal_window": True,
                            "source": "temporal_motion_heuristic",
                            "evidence": (
                                f"Temporal outfield/player sprint window ({len(win)} frames, {t_start:.2f}s–{t_end:.2f}s): "
                                f"peak displacement {peak_spd:.1f} px/s."
                            ),
                        }
                    )
                elif dominant_framing == "close_up_or_celebration" and avg_tracks >= 1.0:
                    candidates.append(
                        {
                            "timestamp_sec": round(t_start, 2),
                            "start_sec": round(t_start, 2),
                            "end_sec": round(t_end, 2),
                            "sample_index": win[0]["sample_index"],
                            "temporal_window_frames": len(win),
                            "category": "match_events",
                            "action_label": "celebration",
                            "confidence": 0.52,
                            "verification_status": "Experimental",
                            "is_experimental": True,
                            "is_temporal_window": True,
                            "source": "temporal_framing_heuristic",
                            "evidence": f"Consecutive close-up framing ({len(win)} frames, {t_start:.2f}s–{t_end:.2f}s).",
                        }
                    )

    # Merge adjacent identical temporal windows within 1.5s
    coalesced: List[Dict[str, Any]] = []
    for cand in candidates:
        if (
            coalesced
            and coalesced[-1]["action_label"] == cand["action_label"]
            and (cand["start_sec"] - coalesced[-1]["end_sec"]) <= 1.5
        ):
            coalesced[-1]["end_sec"] = max(coalesced[-1]["end_sec"], cand["end_sec"])
            coalesced[-1]["temporal_window_frames"] += cand["temporal_window_frames"]
            if cand["confidence"] > coalesced[-1]["confidence"]:
                coalesced[-1]["confidence"] = cand["confidence"]
                coalesced[-1]["evidence"] = cand["evidence"]
        else:
            coalesced.append(cand)

    counts: Dict[str, int] = {}
    for c in coalesced:
        lbl = c["action_label"]
        counts[lbl] = counts.get(lbl, 0) + 1

    capability_report = build_action_capability_report(has_custom_temporal_model=bool(model_env and Path(model_env).exists()))

    return {
        "disclaimer": (
            "Temporal action recognition requires consecutive same-shot frames. Generic motion/framing heuristics "
            "produce Experimental cues only; fine-grained batting strokes, ball release, and catches are marked "
            "Unsupported unless a trained VideoMAE/TimeSformer cricket checkpoint is supplied."
        ),
        "temporal_continuity_available": not is_sparse and len(consecutive_runs) > 0,
        "consecutive_shot_segments": len(consecutive_runs),
        "candidate_count": len(coalesced),
        "action_counts": counts,
        "candidates": coalesced,
        "capability_report": capability_report,
    }


def evaluate_actions(
    predictions: Sequence[Dict[str, Any]],
    ground_truth: Sequence[Dict[str, Any]],
    time_iou_threshold: float = 0.3,
) -> Dict[str, Any]:
    """Compute genuine per-class precision, recall, F1, and overall metrics when ground-truth intervals exist.

    Each item expects keys: {'action_label', 'start_sec', 'end_sec'}.
    """
    if not ground_truth:
        return {
            "status": "no_ground_truth",
            "per_class": {},
            "macro_precision": None,
            "macro_recall": None,
            "macro_f1": None,
            "note": "No ground-truth action intervals provided; accuracy metrics are not fabricated.",
        }

    def _tiou(a_s: float, a_e: float, b_s: float, b_e: float) -> float:
        inter = max(0.0, min(a_e, b_e) - max(a_s, b_s))
        union = max(a_e, b_e) - min(a_s, b_s)
        return (inter / union) if union > 0 else (1.0 if abs(a_s - b_s) <= 1.0 else 0.0)

    classes = sorted({str(x["action_label"]) for x in predictions} | {str(x["action_label"]) for x in ground_truth})
    per_class: Dict[str, Dict[str, Any]] = {}

    precs: List[float] = []
    recs: List[float] = []
    f1s: List[float] = []

    for cls in classes:
        preds_c = [p for p in predictions if str(p["action_label"]) == cls]
        gts_c = [g for g in ground_truth if str(g["action_label"]) == cls]
        matched_gt: set[int] = set()
        tp = 0
        fp = 0
        for p in sorted(preds_c, key=lambda x: float(x.get("confidence", 1.0)), reverse=True):
            best_i = -1
            best_iou = 0.0
            for gi, g in enumerate(gts_c):
                if gi in matched_gt:
                    continue
                iou = _tiou(float(p["start_sec"]), float(p["end_sec"]), float(g["start_sec"]), float(g["end_sec"]))
                if iou >= time_iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_i = gi
            if best_i >= 0:
                matched_gt.add(best_i)
                tp += 1
            else:
                fp += 1
        fn = len(gts_c) - len(matched_gt)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[cls] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support": len(gts_c),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
        if len(gts_c) > 0:
            precs.append(prec)
            recs.append(rec)
            f1s.append(f1)

    return {
        "status": "evaluated",
        "time_iou_threshold": time_iou_threshold,
        "per_class": per_class,
        "macro_precision": round(float(np.mean(precs)), 4) if precs else 0.0,
        "macro_recall": round(float(np.mean(recs)), 4) if recs else 0.0,
        "macro_f1": round(float(np.mean(f1s)), 4) if f1s else 0.0,
    }
