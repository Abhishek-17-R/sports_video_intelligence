"""YOLO-based CPU object detection and extensible cricket detector interface."""
from __future__ import annotations

import csv
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np

from config.model_config import configure_cpu_runtime, get_model_registry
from src.utils.file_manager import save_json
from src.utils.logging_config import get_logger

logger = get_logger("vision.detector")

_YOLO_MODEL_CACHE: Dict[str, Any] = {}


_CRICKET_PROXY_MAP: Dict[str, str] = {
    "sports ball": "Cricket Ball",
    "baseball bat": "Cricket Bat",
    "person": "Player / Person",
}


def to_cricket_analysis_label(raw_class_name: str, is_cricket_specific: bool = False) -> str:
    """Map raw detector class names to cricket analysis labels while keeping proxy provenance."""
    raw = str(raw_class_name or "").strip()
    mapped = _CRICKET_PROXY_MAP.get(raw.lower())
    if mapped:
        if is_cricket_specific or raw.lower() == "person":
            return mapped
        return mapped
    return raw.title() if raw else "Object"


def format_cricket_display_label(raw_class_name: str, is_cricket_specific: bool = False) -> str:
    """Format a clear display label pairing Cricket Ball/Bat analysis role with honest COCO provenance."""
    raw = str(raw_class_name or "").strip()
    cricket_role = to_cricket_analysis_label(raw, is_cricket_specific=is_cricket_specific)
    if is_cricket_specific:
        return cricket_role
    if raw.lower() == "person":
        return "Player / Person (COCO — role unverified)"
    if raw.lower() in {"sports ball", "baseball bat"}:
        return f"{cricket_role} (COCO '{raw}' proxy — unverified)"
    return f"{raw} (COCO proxy — unverified)"


class BaseCricketDetector(ABC):
    """Extensible interface for generic or custom cricket-trained object detectors."""

    @abstractmethod
    def detect_frame(self, frame_bgr: np.ndarray, conf: float = 0.30) -> List[Dict[str, Any]]:
        """Run object detection on a single BGR frame and return structured detections."""

    @abstractmethod
    def get_capabilities(self) -> Dict[str, Any]:
        """Describe supported classes and whether cricket-specific classes are verified."""


class YOLOObjectDetector(BaseCricketDetector):
    """CPU-friendly Ultralytics YOLO detector with honest class-capability reporting."""

    def __init__(
        self,
        model_name_or_path: Optional[str] = None,
        device: str = "cpu",
        iou_threshold: float = 0.45,
        target_classes: Optional[List[int]] = None,
        detect_people: bool = True,
        detect_coco_proxies: bool = True,
    ) -> None:
        configure_cpu_runtime()
        registry = get_model_registry()
        self.spec = registry.resolve_yolo_model(preferred=model_name_or_path)
        self.device = device
        self.iou_threshold = iou_threshold
        if target_classes is not None:
            self.target_classes = target_classes
        else:
            cls_list: List[int] = []
            if detect_people:
                cls_list.append(0)
            if detect_coco_proxies:
                cls_list.extend([32, 34])  # sports ball, baseball bat (unverified COCO proxies)
            self.target_classes = cls_list or [0]
        self._model = None

    def _load_model(self) -> Any:
        cache_key = str(self.spec.path)
        if cache_key in _YOLO_MODEL_CACHE:
            return _YOLO_MODEL_CACHE[cache_key]

        from ultralytics import YOLO

        load_target = str(self.spec.path) if self.spec.path.exists() else self.spec.name
        logger.info("Loading YOLO model from %s on %s", load_target, self.device)
        model = YOLO(load_target)
        _YOLO_MODEL_CACHE[cache_key] = model
        return model

    def get_capabilities(self) -> Dict[str, Any]:
        if self._model is None and self.spec.path.exists():
            try:
                self._model = self._load_model()
            except Exception:
                pass
        raw_names = getattr(self._model, "names", None) or {}
        model_classes = [str(v) for _, v in sorted(raw_names.items())] if isinstance(raw_names, dict) else []
        return {
            "model_name": self.spec.name,
            "model_path": str(self.spec.path),
            "exists_locally": self.spec.path.exists(),
            "model_class_count": len(model_classes),
            "supported_model_classes": model_classes,
            "supports_cricket_specific_classes": self.spec.supports_cricket_specific,
            "verified_classes": list(self.spec.cricket_classes) if self.spec.supports_cricket_specific else ["person"],
            "proxy_coco_classes": ["sports ball", "baseball bat"] if not self.spec.supports_cricket_specific else [],
            "object_support_status": {
                "Players (batsman/bowler/fielder/keeper role unverified)": "Supported via COCO 'person' (role distinction unsupported without custom model)",
                "Umpires": "Unsupported (grouped inside generic 'person'; cannot distinguish uniform without custom classifier)",
                "Cricket bat": "Unsupported directly (unverified COCO proxy 'baseball bat' only)" if not self.spec.supports_cricket_specific else "Supported",
                "Cricket ball": "Unsupported directly (unverified COCO proxy 'sports ball' only; small fast ball often missed)" if not self.spec.supports_cricket_specific else "Supported",
                "Stumps / Wickets / Bails": "Unsupported without custom cricket weights",
                "Pitch and field regions": "Spatial HSV turf/soil ratio heuristic (non-semantic)",
                "Boundary markings": "Spatial bright-line white pixel heuristic only (not rope segmentation)",
            },
            "limitation_note": self.spec.notes,
            "custom_cricket_dataset_spec": {
                "required_classes": [
                    "batsman",
                    "bowler",
                    "fielder",
                    "wicketkeeper",
                    "umpire",
                    "cricket_bat",
                    "cricket_ball",
                    "stumps",
                ],
                "annotation_format": "YOLO normalized bounding boxes (class_id x_center y_center width height) at >= 720p/1280px",
                "recommended_training": "Fine-tune YOLO11n/YOLO11s on broadcast cricket frames with small-object augmentation (imgsz=960-1280).",
                "evaluation_metrics": ["Precision", "Recall", "mAP@50", "mAP@50-95", "Per-class cricket ball/bat AP"],
            },
        }

    @staticmethod
    def _deduplicate_detections(detections: List[Dict[str, Any]], iou_thresh: float = 0.55) -> List[Dict[str, Any]]:
        """Suppress overlapping duplicate detections of the same class (preserving highest confidence)."""
        if len(detections) <= 1:
            return detections
        ordered = sorted(detections, key=lambda d: float(d["confidence"]), reverse=True)
        kept: List[Dict[str, Any]] = []
        for cand in ordered:
            duplicate = False
            for prev in kept:
                if cand["class_name"] == prev["class_name"] and _box_iou(cand["bbox_xyxy"], prev["bbox_xyxy"]) >= iou_thresh:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(cand)
        return kept

    def _run_predict_on_image(
        self,
        img_bgr: np.ndarray,
        conf: float,
        selected_classes: Optional[List[int]],
        imgsz: int,
        x_offset: int = 0,
        y_offset: int = 0,
        tag_tile: bool = False,
    ) -> List[Dict[str, Any]]:
        results = self._model.predict(
            source=img_bgr,
            conf=conf,
            iou=self.iou_threshold,
            imgsz=int(imgsz),
            classes=selected_classes,
            device=self.device,
            verbose=False,
        )
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return []
        res = results[0]
        names = res.names or {}
        boxes = res.boxes
        detections: List[Dict[str, Any]] = []
        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy().astype(int)
        for xyxy, score, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
            x1, y1, x2, y2 = [round(float(v), 2) for v in xyxy]
            x1 += x_offset
            x2 += x_offset
            y1 += y_offset
            y2 += y_offset
            w = max(0.0, round(x2 - x1, 2))
            h = max(0.0, round(y2 - y1, 2))
            cx = round(x1 + w / 2.0, 2)
            cy = round(y1 + h / 2.0, 2)
            raw_name = str(names.get(int(cls_id), str(cls_id)))
            is_proxy = (not self.spec.supports_cricket_specific) and raw_name != "person"
            cricket_class = to_cricket_analysis_label(
                raw_name, is_cricket_specific=self.spec.supports_cricket_specific
            )
            display_label = format_cricket_display_label(
                raw_name, is_cricket_specific=self.spec.supports_cricket_specific
            )

            plausibility_note = None
            if is_proxy and raw_name == "sports ball":
                img_w = float(img_bgr.shape[1]) if img_bgr is not None else 640.0
                max_dim_ratio = max(w, h) / max(1.0, img_w)
                ar = max(w / max(1.0, h), h / max(1.0, w))
                if max_dim_ratio > 0.055 or ar > 2.2:
                    plausibility_note = (
                        f"Likely false-positive proxy: oversized/non-spherical box ({w:.0f}x{h:.0f}px) for broadcast Cricket Ball"
                    )

            detections.append(
                {
                    "class_id": int(cls_id),
                    "class_name": raw_name,
                    "cricket_class": cricket_class,
                    "display_label": display_label,
                    "confidence": round(float(score), 4),
                    "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                    "bbox_xywh": [round(x1, 2), round(y1, 2), w, h],
                    "center_xy": [cx, cy],
                    "area_px": round(w * h, 1),
                    "is_coco_proxy": is_proxy,
                    "is_verified_cricket_object": bool(self.spec.supports_cricket_specific),
                    "plausibility_note": plausibility_note,
                    "from_pitch_tile": tag_tile,
                }
            )
        return detections

    def detect_frame(
        self,
        frame_bgr: np.ndarray,
        conf: float = 0.30,
        classes: Optional[List[int]] = None,
        imgsz: int = 640,
        enable_small_object_tiling: bool = False,
    ) -> List[Dict[str, Any]]:
        if self._model is None:
            self._model = self._load_model()

        selected_classes = classes if classes is not None else (
            None if self.spec.supports_cricket_specific else self.target_classes
        )
        detections = self._run_predict_on_image(frame_bgr, conf=conf, selected_classes=selected_classes, imgsz=imgsz)

        # Optional central pitch zoom tile for preserving small cricket ball / bat opportunities
        if enable_small_object_tiling and frame_bgr.shape[0] >= 180 and frame_bgr.shape[1] >= 240:
            h, w = frame_bgr.shape[:2]
            tx1, tx2 = int(0.20 * w), int(0.80 * w)
            ty1, ty2 = int(0.15 * h), int(0.90 * h)
            tile = frame_bgr[ty1:ty2, tx1:tx2]
            small_classes = [c for c in (selected_classes or []) if c != 0] if not self.spec.supports_cricket_specific else selected_classes
            if small_classes or self.spec.supports_cricket_specific:
                tile_dets = self._run_predict_on_image(
                    tile,
                    conf=max(0.15, float(conf) - 0.12),
                    selected_classes=small_classes,
                    imgsz=int(imgsz),
                    x_offset=tx1,
                    y_offset=ty1,
                    tag_tile=True,
                )
                detections.extend(tile_dets)

        return self._deduplicate_detections(detections)

    def detect_frames(
        self,
        frames_manifest: List[Dict[str, Any]],
        conf: float = 0.30,
        imgsz: int = 640,
        enable_small_object_tiling: bool = False,
        output_dir: Optional[Path] = None,
        progress_cb: Optional[Callable[[int, int], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """Run detection across extracted frame files and export JSON/CSV summaries."""
        frame_records: List[Dict[str, Any]] = []
        class_counts: Dict[str, int] = {}
        cricket_class_counts: Dict[str, int] = {}
        conf_values: List[float] = []
        total = len(frames_manifest)

        for idx, item in enumerate(frames_manifest):
            if cancel_check is not None and cancel_check():
                raise InterruptedError("Object detection cancelled by user.")
            frame_path = Path(item["path"])
            frame_bgr = cv2.imread(str(frame_path))
            if frame_bgr is None:
                detections = []
            else:
                detections = self.detect_frame(
                    frame_bgr,
                    conf=conf,
                    imgsz=imgsz,
                    enable_small_object_tiling=enable_small_object_tiling,
                )

            for det in detections:
                cname = det["class_name"]
                class_counts[cname] = class_counts.get(cname, 0) + 1
                cc_name = det.get("cricket_class") or to_cricket_analysis_label(cname, self.spec.supports_cricket_specific)
                cricket_class_counts[cc_name] = cricket_class_counts.get(cc_name, 0) + 1
                conf_values.append(det["confidence"])

            frame_records.append(
                {
                    "sample_index": item["sample_index"],
                    "source_frame_index": item.get("source_frame_index", item["sample_index"]),
                    "timestamp_sec": item["timestamp_sec"],
                    "frame_path": str(frame_path),
                    "width": item.get("width", 0),
                    "height": item.get("height", 0),
                    "detection_count": len(detections),
                    "person_count": sum(1 for d in detections if d["class_name"] == "person"),
                    "detections": detections,
                }
            )
            if progress_cb is not None:
                progress_cb(idx + 1, total)

        conf_summary = (
            {
                "min": round(float(np.min(conf_values)), 4),
                "p25": round(float(np.percentile(conf_values, 25)), 4),
                "median": round(float(np.median(conf_values)), 4),
                "mean": round(float(np.mean(conf_values)), 4),
                "max": round(float(np.max(conf_values)), 4),
            }
            if conf_values
            else {"min": 0.0, "p25": 0.0, "median": 0.0, "mean": 0.0, "max": 0.0}
        )

        actual_model_det_count = sum(
            1 for fr in frame_records for d in fr["detections"] if not d.get("is_coco_proxy")
        )
        proxy_det_count = sum(
            1 for fr in frame_records for d in fr["detections"] if d.get("is_coco_proxy")
        )
        plausibility_flagged_count = sum(
            1 for fr in frame_records for d in fr["detections"] if d.get("plausibility_note")
        )

        payload: Dict[str, Any] = {
            "status": "ok",
            "capabilities": self.get_capabilities(),
            "confidence_threshold": conf,
            "inference_imgsz": int(imgsz),
            "frames_processed": len(frame_records),
            "total_detections": sum(class_counts.values()),
            "separation_summary": {
                "actual_model_detections_count": actual_model_det_count,
                "unverified_proxy_detections_count": proxy_det_count,
                "plausibility_flagged_proxy_count": plausibility_flagged_count,
                "cricket_ball_proxy_count": class_counts.get("sports ball", 0),
                "cricket_bat_proxy_count": class_counts.get("baseball bat", 0),
                "note": (
                    "COCO 'person' is mapped to 'Player / Person' (without cricket role/umpire distinction). "
                    "'sports ball' -> 'Cricket Ball (COCO proxy)' and 'baseball bat' -> 'Cricket Bat (COCO proxy)' remain unverified proxies unless custom cricket weights are supplied."
                ),
            },
            "class_counts": class_counts,
            "cricket_class_counts": cricket_class_counts,
            "mean_confidence": conf_summary["mean"],
            "confidence_summary": conf_summary,
            "frames": frame_records,
        }

        if output_dir is not None:
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            save_json(payload, out / "detections.json")
            csv_path = out / "detections.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(
                    [
                        "sample_index",
                        "frame_number",
                        "timestamp_sec",
                        "class_name",
                        "display_label",
                        "is_coco_proxy",
                        "confidence",
                        "x1",
                        "y1",
                        "x2",
                        "y2",
                        "cx",
                        "cy",
                    ]
                )
                for fr in frame_records:
                    for det in fr["detections"]:
                        x1, y1, x2, y2 = det["bbox_xyxy"]
                        cx, cy = det["center_xy"]
                        writer.writerow(
                            [
                                fr["sample_index"],
                                fr.get("source_frame_index", fr["sample_index"]),
                                fr["timestamp_sec"],
                                det["class_name"],
                                det.get("display_label", det["class_name"]),
                                det.get("is_coco_proxy", False),
                                det["confidence"],
                                x1,
                                y1,
                                x2,
                                y2,
                                cx,
                                cy,
                            ]
                        )
            payload["detections_json_path"] = str(out / "detections.json")
            payload["detections_csv_path"] = str(csv_path)

        return payload


def _box_iou(a: List[float], b: List[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def evaluate_detections(
    predictions_by_frame: Dict[int, List[Dict[str, Any]]],
    ground_truth_by_frame: Dict[int, List[Dict[str, Any]]],
    iou_threshold: float = 0.50,
) -> Dict[str, Any]:
    """Compute genuine per-class Precision, Recall, F1, AP, and mAP@IoU when ground-truth annotations exist."""
    if not ground_truth_by_frame:
        return {"status": "no_ground_truth", "mAP": None, "per_class": {}}

    classes = sorted(
        {
            d["class_name"]
            for frame_list in (predictions_by_frame, ground_truth_by_frame)
            for dets in frame_list.values()
            for d in dets
        }
    )

    per_class: Dict[str, Dict[str, Any]] = {}
    aps: List[float] = []

    for cls_name in classes:
        preds: List[tuple[int, float, List[float]]] = []
        gt_by_frame: Dict[int, List[List[float]]] = {}
        total_gt = 0

        for f_idx, gts in ground_truth_by_frame.items():
            cls_gts = [g["bbox_xyxy"] for g in gts if g["class_name"] == cls_name]
            if cls_gts:
                gt_by_frame[f_idx] = cls_gts
                total_gt += len(cls_gts)

        for f_idx, p_dets in predictions_by_frame.items():
            for p in p_dets:
                if p["class_name"] == cls_name:
                    preds.append((f_idx, float(p["confidence"]), p["bbox_xyxy"]))

        preds.sort(key=lambda x: x[1], reverse=True)
        matched: Dict[int, set[int]] = {f: set() for f in gt_by_frame}
        tp = np.zeros(len(preds), dtype=np.float32)
        fp = np.zeros(len(preds), dtype=np.float32)

        for i, (f_idx, _conf, p_box) in enumerate(preds):
            candidates = gt_by_frame.get(f_idx, [])
            best_iou = 0.0
            best_j = -1
            for j, g_box in enumerate(candidates):
                if j in matched.get(f_idx, set()):
                    continue
                ov = _box_iou(p_box, g_box)
                if ov > best_iou:
                    best_iou = ov
                    best_j = j
            if best_iou >= iou_threshold and best_j >= 0:
                tp[i] = 1.0
                matched[f_idx].add(best_j)
            else:
                fp[i] = 1.0

        cum_tp = np.cumsum(tp)
        cum_fp = np.cumsum(fp)
        recalls = cum_tp / max(1, total_gt)
        precisions = cum_tp / np.maximum(1.0, cum_tp + cum_fp)

        # Continuous precision-envelope AP
        mrec = np.concatenate(([0.0], recalls, [1.0]))
        mpre = np.concatenate(([0.0], precisions, [0.0]))
        for i in range(len(mpre) - 1, 0, -1):
            mpre[i - 1] = max(mpre[i - 1], mpre[i])
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])) if total_gt > 0 else 0.0

        tp_total = int(np.sum(tp))
        fp_total = int(np.sum(fp))
        fn_total = max(0, total_gt - tp_total)
        prec_final = tp_total / max(1, tp_total + fp_total)
        rec_final = tp_total / max(1, total_gt)
        f1 = (2 * prec_final * rec_final / (prec_final + rec_final)) if (prec_final + rec_final) > 0 else 0.0

        per_class[cls_name] = {
            "gt_count": total_gt,
            "pred_count": len(preds),
            "tp": tp_total,
            "fp": fp_total,
            "fn": fn_total,
            "precision": round(prec_final, 4),
            "recall": round(rec_final, 4),
            "f1": round(f1, 4),
            "ap": round(ap, 4),
        }
        if total_gt > 0:
            aps.append(ap)

    return {
        "status": "ok",
        "iou_threshold": iou_threshold,
        "mAP": round(float(np.mean(aps)), 4) if aps else 0.0,
        "per_class": per_class,
    }
