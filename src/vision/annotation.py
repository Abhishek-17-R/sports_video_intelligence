"""Frame and video annotation utilities with browser-playable H.264 transcoding."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.utils.logging_config import get_logger

logger = get_logger("vision.annotation")

_PALETTE: List[Tuple[int, int, int]] = [
    (56, 189, 248),   # cyan-sky (BGR-adjusted below via helper)
    (74, 222, 128),   # emerald
    (251, 191, 36),   # amber
    (244, 114, 182),  # pink
    (167, 139, 250),  # violet
    (248, 113, 113),  # coral
]


def _color_for_id(track_id: int) -> Tuple[int, int, int]:
    r, g, b = _PALETTE[track_id % len(_PALETTE)]
    return (b, g, r)  # OpenCV uses BGR


def annotate_frame(
    frame_bgr: np.ndarray,
    detections: List[Dict[str, Any]],
    tracks: Optional[List[Dict[str, Any]]] = None,
    trajectories: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    timestamp_sec: float = 0.0,
    sample_index: int = 0,
) -> np.ndarray:
    """Draw detections, temporary track IDs, motion trails, and HUD onto a frame copy."""
    canvas = frame_bgr.copy()

    # Draw trajectories up to current sample_index
    if trajectories and tracks:
        active_ids = {t["track_id"] for t in tracks}
        for tid in active_ids:
            pts = [
                p["center_xy"]
                for p in trajectories.get(str(tid), [])
                if p["sample_index"] <= sample_index
            ][-12:]
            if len(pts) >= 2:
                color = _color_for_id(tid)
                poly = np.array([[int(p[0]), int(p[1])] for p in pts], dtype=np.int32)
                cv2.polylines(canvas, [poly], False, color, 2, cv2.LINE_AA)

    # Draw non-person proxy detections lightly with explicit Cricket Ball / Cricket Bat proxy label
    _CRICKET_MAP = {"sports ball": "Cricket Ball", "baseball bat": "Cricket Bat", "person": "Player"}
    for det in detections:
        if det.get("class_name") == "person" and tracks:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox_xyxy"]]
        color = (0, 215, 255) if det.get("class_name") == "person" else (80, 180, 255)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        c_lbl = det.get("cricket_class") or _CRICKET_MAP.get(str(det.get("class_name", "")).lower(), det["class_name"])
        suffix = " (proxy)" if det.get("is_coco_proxy") else ""
        label = f"{c_lbl}{suffix} {det['confidence']:.2f}"
        cv2.putText(canvas, label, (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 1, cv2.LINE_AA)

    # Draw tracked player boxes with IDs
    for tr in (tracks or []):
        tid = int(tr["track_id"])
        x1, y1, x2, y2 = [int(round(v)) for v in tr["bbox_xyxy"]]
        color = _color_for_id(tid)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f"ID #{tid} | {tr['confidence']:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        top_y = max(th + 6, y1)
        cv2.rectangle(canvas, (x1, top_y - th - 6), (x1 + tw + 8, top_y), color, -1)
        cv2.putText(canvas, label, (x1 + 4, top_y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (15, 23, 42), 1, cv2.LINE_AA)

    # HUD banner
    hud = f"t={timestamp_sec:.2f}s | Players tracked: {len(tracks or [])} | Frame #{sample_index}"
    cv2.rectangle(canvas, (8, 8), (430, 34), (11, 17, 32), -1)
    cv2.putText(canvas, hud, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (226, 232, 240), 1, cv2.LINE_AA)
    return canvas


def _transcode_for_browser(raw_mp4: Path, final_mp4: Path) -> Path:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raw_mp4.replace(final_mp4)
        return final_mp4
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(raw_mp4),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(final_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
    if proc.returncode == 0 and final_mp4.exists() and final_mp4.stat().st_size > 0:
        try:
            raw_mp4.unlink()
        except OSError:
            pass
        return final_mp4
    raw_mp4.replace(final_mp4)
    return final_mp4


def render_annotated_frames_and_video(
    frames_manifest: List[Dict[str, Any]],
    detection_payload: Optional[Dict[str, Any]],
    tracking_payload: Optional[Dict[str, Any]],
    annotated_frames_dir: Path,
    output_video_path: Optional[Path] = None,
    playback_fps: float = 4.0,
) -> Dict[str, Any]:
    """Save annotated JPEG frames and optionally render an MP4 summary video."""
    annotated_frames_dir.mkdir(parents=True, exist_ok=True)
    for stale in annotated_frames_dir.glob("annotated_*.jpg"):
        try:
            stale.unlink()
        except OSError:
            pass

    det_by_idx = {f["sample_index"]: f.get("detections", []) for f in (detection_payload or {}).get("frames", [])}
    trk_by_idx = {f["sample_index"]: f.get("tracks", []) for f in (tracking_payload or {}).get("frames", [])}
    trajectories = (tracking_payload or {}).get("trajectories", {})

    annotated_paths: List[Dict[str, Any]] = []
    writer = None
    raw_video_path: Optional[Path] = None
    if output_video_path is not None:
        output_video_path.parent.mkdir(parents=True, exist_ok=True)
        raw_video_path = output_video_path.with_name(output_video_path.stem + "_raw.mp4")

    try:
        for item in frames_manifest:
            img = cv2.imread(str(item["path"]))
            if img is None:
                continue
            s_idx = item["sample_index"]
            annotated = annotate_frame(
                frame_bgr=img,
                detections=det_by_idx.get(s_idx, []),
                tracks=trk_by_idx.get(s_idx, []),
                trajectories=trajectories,
                timestamp_sec=item["timestamp_sec"],
                sample_index=s_idx,
            )
            out_img = annotated_frames_dir / f"annotated_{s_idx:05d}.jpg"
            cv2.imwrite(str(out_img), annotated)
            annotated_paths.append(
                {
                    "sample_index": s_idx,
                    "timestamp_sec": item["timestamp_sec"],
                    "path": str(out_img),
                }
            )

            if raw_video_path is not None:
                h, w = annotated.shape[:2]
                if writer is None:
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(raw_video_path), fourcc, max(1.0, float(playback_fps)), (w, h))
                writer.write(annotated)
    finally:
        if writer is not None:
            writer.release()

    final_video_str: Optional[str] = None
    if raw_video_path is not None and raw_video_path.exists() and output_video_path is not None:
        final_video = _transcode_for_browser(raw_video_path, output_video_path)
        final_video_str = str(final_video)

    fps_used = max(1.0, float(playback_fps))
    preview_dur = round(len(annotated_paths) / fps_used, 2) if final_video_str else 0.0

    return {
        "annotated_frame_count": len(annotated_paths),
        "annotated_frames": annotated_paths,
        "annotated_video_path": final_video_str,
        "annotated_playback_fps": fps_used if final_video_str else 0.0,
        "annotated_preview_duration_sec": preview_dur,
    }
