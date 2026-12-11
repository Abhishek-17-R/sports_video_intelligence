"""Multi-frame player tracking using ByteTrack (via Ultralytics) with an IOU/Centroid fallback."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from config.model_config import configure_cpu_runtime, get_model_registry
from src.utils.file_manager import save_json
from src.utils.logging_config import get_logger

logger = get_logger("vision.tracker")


def _compute_iou(box_a: List[float], box_b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(0.0, (bx2 - bx1) * (by2 - by1))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


@dataclass
class _TrackState:
    track_id: int
    bbox: List[float]
    last_seen_idx: int
    last_seen_ts: float
    missed: int = 0
    points: List[Dict[str, Any]] = field(default_factory=list)


def detect_camera_cuts(frames_manifest: List[Dict[str, Any]], hist_thresh: float = 0.62) -> List[Dict[str, Any]]:
    """Identify abrupt shot transitions / camera cuts across consecutive sampled frames."""
    cuts: List[Dict[str, Any]] = []
    prev_hist = None
    for item in frames_manifest:
        p = item.get("path")
        if not p or not Path(p).exists():
            continue
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        small = cv2.resize(img, (128, 72), interpolation=cv2.INTER_AREA)
        hist = cv2.calcHist([small], [0], None, [32], [0, 256])
        cv2.normalize(hist, hist)
        if prev_hist is not None:
            corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
            if corr < hist_thresh:
                cuts.append(
                    {
                        "sample_index": item["sample_index"],
                        "timestamp_sec": item["timestamp_sec"],
                        "hist_correlation": round(corr, 3),
                    }
                )
        prev_hist = hist
    return cuts


class IOUCentroidTracker:
    """Two-stage (ByteTrack-inspired) IoU + centroid + aspect-ratio tracker for CPU/low-FPS continuity."""

    def __init__(
        self,
        iou_threshold: float = 0.20,
        max_distance_px: float = 120.0,
        max_age: int = 4,
        max_time_gap_sec: float = 2.5,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_distance_px = max_distance_px
        self.max_age = max_age
        self.max_time_gap_sec = max_time_gap_sec
        self._next_id = 1
        self._active: Dict[int, _TrackState] = {}

    def reset_active_on_cut(self) -> None:
        """Drop active track hypotheses at a hard broadcast camera cut to avoid false cross-shot ID linking."""
        self._active.clear()

    @staticmethod
    def _deduplicate_person_dets(dets: List[Dict[str, Any]], iou_thresh: float = 0.62) -> List[Dict[str, Any]]:
        if len(dets) <= 1:
            return dets
        ordered = sorted(dets, key=lambda d: float(d.get("confidence", 0.0)), reverse=True)
        kept: List[Dict[str, Any]] = []
        for d in ordered:
            if not any(_compute_iou(d["bbox_xyxy"], k["bbox_xyxy"]) >= iou_thresh for k in kept):
                kept.append(d)
        return kept

    def update(
        self,
        detections: List[Dict[str, Any]],
        sample_index: int,
        timestamp_sec: float,
        frame_width: int = 640,
        frame_height: int = 360,
        high_conf_thresh: float = 0.45,
    ) -> List[Dict[str, Any]]:
        """Global-score bipartite IoU + centroid association with camera-pan awareness and time-gap expiration."""
        # Expire stale hypotheses if time gap exceeds max_time_gap_sec (prevents linking players 49s apart)
        for tid in list(self._active.keys()):
            if (timestamp_sec - self._active[tid].last_seen_ts) > self.max_time_gap_sec:
                del self._active[tid]

        person_dets = self._deduplicate_person_dets(
            [d for d in detections if d.get("class_name") == "person"]
        )
        high_dets = [d for d in person_dets if float(d.get("confidence", 0.0)) >= high_conf_thresh]
        low_dets = [d for d in person_dets if float(d.get("confidence", 0.0)) < high_conf_thresh]

        unmatched_tracks = set(self._active.keys())
        assigned: List[Tuple[int, Dict[str, Any]]] = []

        def _match_stage(stage_dets: List[Dict[str, Any]], allow_new: bool) -> None:
            if not stage_dets:
                return
            # Build all feasible (score, tid, det_idx) pairs sorted best-first to prevent ID stealing
            pairs: List[Tuple[float, int, int]] = []
            for d_idx, det in enumerate(stage_dets):
                det_box = det["bbox_xyxy"]
                dcx, dcy = det["center_xy"]
                dw = max(1.0, det_box[2] - det_box[0])
                dh = max(1.0, det_box[3] - det_box[1])
                dar = dw / dh
                det_diag = float(np.hypot(dw, dh))
                for tid in unmatched_tracks:
                    tr = self._active[tid]
                    iou = _compute_iou(tr.bbox, det_box)
                    tcx = (tr.bbox[0] + tr.bbox[2]) / 2.0
                    tcy = (tr.bbox[1] + tr.bbox[3]) / 2.0
                    tw = max(1.0, tr.bbox[2] - tr.bbox[0])
                    th = max(1.0, tr.bbox[3] - tr.bbox[1])
                    tar = tw / th
                    ar_sim = 1.0 - min(1.0, abs(dar - tar) / max(dar, tar, 1.0))
                    dist = float(np.hypot(dcx - tcx, dcy - tcy))
                    adaptive_dist = max(self.max_distance_px, 1.4 * det_diag)
                    if iou >= self.iou_threshold or dist <= adaptive_dist:
                        score = iou * 2.2 + max(0.0, 1.0 - dist / max(1.0, adaptive_dist)) + 0.35 * ar_sim
                        pairs.append((score, tid, d_idx))

            pairs.sort(key=lambda item: item[0], reverse=True)
            matched_det_idxs: set[int] = set()
            det_to_tid: Dict[int, int] = {}
            for _score, tid, d_idx in pairs:
                if tid in unmatched_tracks and d_idx not in matched_det_idxs:
                    unmatched_tracks.remove(tid)
                    matched_det_idxs.add(d_idx)
                    det_to_tid[d_idx] = tid

            for d_idx, det in enumerate(stage_dets):
                if d_idx in det_to_tid:
                    tid = det_to_tid[d_idx]
                    tr = self._active[tid]
                    tr.bbox = det["bbox_xyxy"]
                    tr.last_seen_idx = sample_index
                    tr.last_seen_ts = timestamp_sec
                    tr.missed = 0
                    assigned.append((tid, det))
                elif allow_new:
                    new_tid = self._next_id
                    self._next_id += 1
                    self._active[new_tid] = _TrackState(
                        track_id=new_tid,
                        bbox=det["bbox_xyxy"],
                        last_seen_idx=sample_index,
                        last_seen_ts=timestamp_sec,
                    )
                    assigned.append((new_tid, det))

        # Stage 1: high-confidence detections; Stage 2: low-confidence recovery
        _match_stage(high_dets, allow_new=True)
        _match_stage(low_dets, allow_new=True)

        # Age unmatched tracks
        for tid in list(unmatched_tracks):
            self._active[tid].missed += 1
            if self._active[tid].missed > self.max_age:
                del self._active[tid]

        tracked_items: List[Dict[str, Any]] = []
        w = max(1, frame_width)
        h = max(1, frame_height)
        for tid, det in assigned:
            cx, cy = det["center_xy"]
            point = {
                "sample_index": sample_index,
                "timestamp_sec": timestamp_sec,
                "track_id": tid,
                "class_name": det["class_name"],
                "confidence": det["confidence"],
                "bbox_xyxy": det["bbox_xyxy"],
                "center_xy": [cx, cy],
                "norm_xy": [round(cx / w, 4), round(cy / h, 4)],
            }
            self._active[tid].points.append(point)
            tracked_items.append(point)
        return tracked_items


class PlayerTracker:
    """Tracks players across sampled frames using ByteTrack with graceful IOU fallback."""

    def __init__(self, model_name_or_path: Optional[str] = None, device: str = "cpu") -> None:
        configure_cpu_runtime()
        self.registry = get_model_registry()
        self.spec = self.registry.resolve_yolo_model(preferred=model_name_or_path)
        self.device = device

    def _summarize_tracks(
        self,
        frame_tracks: List[Dict[str, Any]],
        tracker_backend: str,
        output_dir: Optional[Path] = None,
        camera_cuts: Optional[List[Dict[str, Any]]] = None,
        min_track_frames: int = 3,
        max_time_gap_sec: float = 2.5,
    ) -> Dict[str, Any]:
        trajectories: Dict[str, List[Dict[str, Any]]] = {}
        for fr in frame_tracks:
            for item in fr["tracks"]:
                key = str(item["track_id"])
                trajectories.setdefault(key, []).append(
                    {
                        "sample_index": fr["sample_index"],
                        "timestamp_sec": fr["timestamp_sec"],
                        "center_xy": item["center_xy"],
                        "norm_xy": item["norm_xy"],
                        "bbox_xyxy": item["bbox_xyxy"],
                        "confidence": item["confidence"],
                    }
                )

        frame_dts = [
            float(frame_tracks[i]["timestamp_sec"] - frame_tracks[i - 1]["timestamp_sec"])
            for i in range(1, len(frame_tracks))
            if float(frame_tracks[i]["timestamp_sec"] - frame_tracks[i - 1]["timestamp_sec"]) > 0
        ]
        median_dt = float(np.median(frame_dts)) if frame_dts else 0.0
        continuity_supported = len(frame_tracks) >= 2 and median_dt <= max_time_gap_sec
        continuity_note = (
            f"Continuous tracking active (median frame step {median_dt:.2f}s <= {max_time_gap_sec:.1f}s)."
            if continuity_supported
            else f"Sparse sampling detected (median frame step {median_dt:.1f}s > {max_time_gap_sec:.1f}s). "
            "Tracks are not linked across multi-second gaps; use Detailed Analysis (consecutive frames) for continuous player tracking."
        )

        track_summaries: List[Dict[str, Any]] = []
        for tid_str, pts in trajectories.items():
            pts.sort(key=lambda p: p["sample_index"])
            total_dist_px = 0.0
            continuous_dur = 0.0
            for i in range(1, len(pts)):
                dt = float(pts[i]["timestamp_sec"] - pts[i - 1]["timestamp_sec"])
                if 0 < dt <= max_time_gap_sec:
                    dx = pts[i]["center_xy"][0] - pts[i - 1]["center_xy"][0]
                    dy = pts[i]["center_xy"][1] - pts[i - 1]["center_xy"][1]
                    total_dist_px += float(np.hypot(dx, dy))
                    continuous_dur += dt

            start_t = pts[0]["timestamp_sec"]
            end_t = pts[-1]["timestamp_sec"]
            duration = round(continuous_dur, 2)
            avg_conf = float(np.mean([p["confidence"] for p in pts]))
            is_short = len(pts) < min_track_frames
            id_lbl = (
                f"Snapshot Detection #{tid_str} (unlinked, no temporal continuity)"
                if not continuity_supported
                else f"Track #{tid_str} (temporary ID)"
            )
            track_summaries.append(
                {
                    "track_id": int(tid_str),
                    "label": id_lbl,
                    "frames_tracked": len(pts),
                    "is_short_track": is_short,
                    "first_seen_sec": start_t,
                    "last_seen_sec": end_t,
                    "duration_sec": duration,
                    "avg_confidence": round(avg_conf, 3),
                    "total_displacement_px": round(total_dist_px, 1),
                    "avg_speed_px_per_sec": round(total_dist_px / duration, 2) if duration > 0 else 0.0,
                }
            )

        track_summaries.sort(key=lambda s: s["frames_tracked"], reverse=True)
        valid_summaries = [s for s in track_summaries if not s["is_short_track"]]
        short_count = len(track_summaries) - len(valid_summaries)
        cuts = camera_cuts or []
        avg_dur = round(float(np.mean([t["duration_sec"] for t in valid_summaries])), 2) if valid_summaries else 0.0
        result: Dict[str, Any] = {
            "status": "ok",
            "tracker_backend": tracker_backend,
            "continuity_supported": continuity_supported,
            "continuity_note": continuity_note,
            "median_frame_dt_sec": round(median_dt, 3),
            "min_track_frames": min_track_frames,
            "identity_disclaimer": (
                "Track IDs are temporary multi-frame visual tracking numbers only; "
                "no facial recognition or real player identity attribution is performed."
            ),
            "tracking_limitations": (
                "Broadcast camera cuts, zoom changes, and player occlusions break visual continuity and cause "
                "temporary track ID resets. All distances/speeds are uncalibrated image-space pixels (px), not meters."
            ),
            "unique_track_count": len(track_summaries),
            "valid_track_count": len(valid_summaries),
            "short_or_single_frame_track_count": short_count,
            "tracking_continuity_rate": round(len(valid_summaries) / max(1, len(track_summaries)), 3),
            "frames_tracked": len(frame_tracks),
            "avg_track_duration_sec": avg_dur,
            "camera_cuts_detected": len(cuts),
            "camera_cuts": cuts,
            "valid_track_summaries": valid_summaries,
            "track_summaries": track_summaries,
            "trajectories": trajectories,
            "frames": frame_tracks,
        }
        if output_dir is not None:
            import csv

            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            save_json(result, out / "tracking.json")
            result["tracking_json_path"] = str(out / "tracking.json")

            tracks_csv = out / "tracks.csv"
            with tracks_csv.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(
                    [
                        "track_id",
                        "label",
                        "frames_tracked",
                        "is_short_track",
                        "first_seen_sec",
                        "last_seen_sec",
                        "duration_sec",
                        "avg_confidence",
                        "total_displacement_px",
                        "avg_speed_px_per_sec",
                    ]
                )
                for ts_row in track_summaries:
                    writer.writerow(
                        [
                            ts_row["track_id"],
                            ts_row.get("label", f"Track #{ts_row['track_id']} (temporary ID)"),
                            ts_row["frames_tracked"],
                            ts_row.get("is_short_track", False),
                            ts_row["first_seen_sec"],
                            ts_row["last_seen_sec"],
                            ts_row["duration_sec"],
                            ts_row["avg_confidence"],
                            ts_row["total_displacement_px"],
                            ts_row["avg_speed_px_per_sec"],
                        ]
                    )
            result["tracking_csv_path"] = str(tracks_csv)
        return result

    def track_from_detections(
        self,
        detection_payload: Dict[str, Any],
        output_dir: Optional[Path] = None,
        backend_label: str = "two_stage_iou_centroid",
        frames_manifest: Optional[List[Dict[str, Any]]] = None,
        max_time_gap_sec: float = 2.5,
        min_track_frames: int = 3,
    ) -> Dict[str, Any]:
        """Run deterministic two-stage IOU+centroid tracking over existing frame detections."""
        cuts = detect_camera_cuts(frames_manifest) if frames_manifest else []
        cut_indices = {c["sample_index"] for c in cuts}
        tracker = IOUCentroidTracker(max_time_gap_sec=max_time_gap_sec)
        frame_tracks: List[Dict[str, Any]] = []
        for fr in detection_payload.get("frames", []):
            if fr["sample_index"] in cut_indices:
                tracker.reset_active_on_cut()
            w = int(fr.get("width") or 640)
            h = int(fr.get("height") or 360)
            items = tracker.update(
                detections=fr.get("detections", []),
                sample_index=fr["sample_index"],
                timestamp_sec=fr["timestamp_sec"],
                frame_width=w,
                frame_height=h,
            )
            frame_tracks.append(
                {
                    "sample_index": fr["sample_index"],
                    "timestamp_sec": fr["timestamp_sec"],
                    "frame_path": fr.get("frame_path", ""),
                    "camera_cut_detected": fr["sample_index"] in cut_indices,
                    "active_tracks": len(items),
                    "tracks": items,
                }
            )
        return self._summarize_tracks(
            frame_tracks,
            tracker_backend=backend_label,
            output_dir=output_dir,
            camera_cuts=cuts,
            min_track_frames=min_track_frames,
            max_time_gap_sec=max_time_gap_sec,
        )

    def track_frames_bytetrack(
        self,
        frames_manifest: List[Dict[str, Any]],
        conf: float = 0.30,
        iou: float = 0.45,
        sample_fps: float = 1.0,
        output_dir: Optional[Path] = None,
        fallback_detections: Optional[Dict[str, Any]] = None,
        max_time_gap_sec: float = 2.5,
        min_track_frames: int = 3,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> Dict[str, Any]:
        """Run Ultralytics ByteTrack across consecutive frames; enforce time-gap reset on sparse runs."""
        cuts = detect_camera_cuts(frames_manifest)
        cut_indices = {c["sample_index"] for c in cuts}
        dts = [
            float(frames_manifest[i]["timestamp_sec"] - frames_manifest[i - 1]["timestamp_sec"])
            for i in range(1, len(frames_manifest))
        ]
        median_dt = float(np.median(dts)) if dts else 0.0
        eff_fps = (1.0 / median_dt) if median_dt > 0 else sample_fps

        if (eff_fps < 4.5 or median_dt > max_time_gap_sec) and fallback_detections is not None:
            logger.info(
                "Using time-gap-guarded IoU+centroid tracker (effective fps=%.2f, median_dt=%.2fs).",
                eff_fps,
                median_dt,
            )
            return self.track_from_detections(
                fallback_detections,
                output_dir=output_dir,
                backend_label="two_stage_iou_centroid_low_fps",
                frames_manifest=frames_manifest,
                max_time_gap_sec=max_time_gap_sec,
                min_track_frames=min_track_frames,
            )

        try:
            from ultralytics import YOLO

            load_target = str(self.spec.path) if self.spec.path.exists() else self.spec.name
            model = YOLO(load_target)
            frame_tracks: List[Dict[str, Any]] = []
            total = len(frames_manifest)
            id_offset = 0
            max_seen_raw_id = 0

            for idx, item in enumerate(frames_manifest):
                if item["sample_index"] in cut_indices and idx > 0:
                    # Reset Ultralytics ByteTrack state on hard camera cut & bump ID offset
                    model = YOLO(load_target)
                    id_offset += max_seen_raw_id
                    max_seen_raw_id = 0
                frame_bgr = cv2.imread(str(item["path"]))
                tracks_in_frame: List[Dict[str, Any]] = []
                if frame_bgr is not None:
                    h, w = frame_bgr.shape[:2]
                    results = model.track(
                        source=frame_bgr,
                        persist=True,
                        tracker="bytetrack.yaml",
                        conf=conf,
                        iou=iou,
                        classes=[0],  # Track people/players
                        device=self.device,
                        verbose=False,
                    )
                    if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                        boxes = results[0].boxes
                        xyxy_arr = boxes.xyxy.cpu().numpy()
                        conf_arr = boxes.conf.cpu().numpy()
                        id_arr = (
                            boxes.id.cpu().numpy().astype(int)
                            if boxes.id is not None
                            else np.arange(1, len(xyxy_arr) + 1)
                        )
                        for xyxy, score, tid in zip(xyxy_arr, conf_arr, id_arr):
                            raw_tid = int(tid)
                            if raw_tid > max_seen_raw_id:
                                max_seen_raw_id = raw_tid
                            x1, y1, x2, y2 = [round(float(v), 2) for v in xyxy]
                            cx = round((x1 + x2) / 2.0, 2)
                            cy = round((y1 + y2) / 2.0, 2)
                            tracks_in_frame.append(
                                {
                                    "sample_index": item["sample_index"],
                                    "timestamp_sec": item["timestamp_sec"],
                                    "track_id": raw_tid + id_offset,
                                    "class_name": "person",
                                    "confidence": round(float(score), 4),
                                    "bbox_xyxy": [x1, y1, x2, y2],
                                    "center_xy": [cx, cy],
                                    "norm_xy": [round(cx / max(1, w), 4), round(cy / max(1, h), 4)],
                                }
                            )

                frame_tracks.append(
                    {
                        "sample_index": item["sample_index"],
                        "timestamp_sec": item["timestamp_sec"],
                        "frame_path": str(item["path"]),
                        "camera_cut_detected": item["sample_index"] in cut_indices,
                        "active_tracks": len(tracks_in_frame),
                        "tracks": tracks_in_frame,
                    }
                )
                if progress_cb is not None:
                    progress_cb(idx + 1, total)

            total_tracked = sum(ft["active_tracks"] for ft in frame_tracks)
            total_det_persons = sum(
                fr.get("person_count", 0) for fr in (fallback_detections or {}).get("frames", [])
            )
            frames_with_major_drops = sum(
                1
                for ft, fr in zip(frame_tracks, (fallback_detections or {}).get("frames", []))
                if fr.get("person_count", 0) >= 2 and ft["active_tracks"] <= max(1, fr.get("person_count", 0) // 2)
            )
            if fallback_detections is not None and total_det_persons > 0 and (
                total_tracked < (0.80 * total_det_persons) or frames_with_major_drops >= 2
            ):
                logger.warning(
                    "ByteTrack retained %d/%d person detections (frames with major drops=%d); switching to global two-stage IoU+centroid tracker.",
                    total_tracked,
                    total_det_persons,
                    frames_with_major_drops,
                )
                return self.track_from_detections(
                    fallback_detections,
                    output_dir=output_dir,
                    backend_label="two_stage_iou_centroid_fallback",
                    frames_manifest=frames_manifest,
                    max_time_gap_sec=max_time_gap_sec,
                    min_track_frames=min_track_frames,
                )

            return self._summarize_tracks(
                frame_tracks,
                tracker_backend="bytetrack",
                output_dir=output_dir,
                camera_cuts=cuts,
                min_track_frames=min_track_frames,
                max_time_gap_sec=max_time_gap_sec,
            )
        except Exception as exc:
            logger.warning("ByteTrack failed (%s); falling back to IOU/centroid tracker.", exc)
            if fallback_detections is not None:
                return self.track_from_detections(
                    fallback_detections,
                    output_dir=output_dir,
                    frames_manifest=frames_manifest,
                    max_time_gap_sec=max_time_gap_sec,
                    min_track_frames=min_track_frames,
                )
            raise


def evaluate_tracking(
    pred_frames: List[Dict[str, Any]],
    gt_frames: List[Dict[str, Any]],
    iou_threshold: float = 0.50,
) -> Dict[str, Any]:
    """Compute MOT-style recall, precision, ID switches, and match rate when GT tracks are supplied."""
    if not gt_frames:
        return {"status": "no_ground_truth", "mota_approx": None, "id_switches": 0}

    gt_by_idx = {f["sample_index"]: f.get("tracks", []) for f in gt_frames}
    pred_by_idx = {f["sample_index"]: f.get("tracks", []) for f in pred_frames}
    all_indices = sorted(set(gt_by_idx.keys()) | set(pred_by_idx.keys()))

    total_gt = 0
    total_tp = 0
    total_fp = 0
    total_fn = 0
    id_switches = 0
    last_pred_for_gt: Dict[int, int] = {}

    for s_idx in all_indices:
        gts = gt_by_idx.get(s_idx, [])
        preds = pred_by_idx.get(s_idx, [])
        total_gt += len(gts)

        used_preds: set[int] = set()
        matched_gt = 0
        for g in gts:
            best_iou = 0.0
            best_pi = -1
            for pi, p in enumerate(preds):
                if pi in used_preds:
                    continue
                ov = _compute_iou(g["bbox_xyxy"], p["bbox_xyxy"])
                if ov > best_iou:
                    best_iou = ov
                    best_pi = pi
            if best_iou >= iou_threshold and best_pi >= 0:
                used_preds.add(best_pi)
                matched_gt += 1
                total_tp += 1
                gt_id = int(g["track_id"])
                pred_id = int(preds[best_pi]["track_id"])
                if gt_id in last_pred_for_gt and last_pred_for_gt[gt_id] != pred_id:
                    id_switches += 1
                last_pred_for_gt[gt_id] = pred_id
            else:
                total_fn += 1
        total_fp += max(0, len(preds) - len(used_preds))

    precision = total_tp / max(1, total_tp + total_fp)
    recall = total_tp / max(1, total_gt)
    mota_approx = 1.0 - ((total_fn + total_fp + id_switches) / max(1, total_gt))
    return {
        "status": "ok",
        "gt_observations": total_gt,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "id_switches": id_switches,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "mota_approx": round(mota_approx, 4),
    }
