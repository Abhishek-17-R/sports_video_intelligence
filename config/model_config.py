"""Model configuration, local cache discovery, and CPU runtime tuning."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from config.settings import get_settings


@dataclass
class YOLOModelSpec:
    """Metadata describing an object detection model."""

    name: str
    path: Path
    supports_cricket_specific: bool = False
    cricket_classes: tuple[str, ...] = ()
    coco_sports_classes: tuple[str, ...] = ("person", "sports ball", "baseball bat")
    notes: str = (
        "Generic COCO-pretrained YOLO reliably detects 'person' and occasionally "
        "'sports ball'/'baseball bat' as approximate proxies, NOT verified cricket bats, "
        "cricket balls, stumps, or wickets unless a cricket-trained model is configured."
    )


@dataclass
class ModelRegistry:
    """Registry of CPU-compatible local vision, audio, and multimodal models."""

    models_dir: Path
    yolo_candidates: List[str] = field(default_factory=lambda: ["yolo11n.pt", "yolov8n.pt"])
    custom_cricket_model_path: Optional[Path] = None
    whisper_model_sizes: tuple[str, ...] = ("tiny", "base", "small")
    default_whisper_size: str = "base"
    clip_model_name: str = "openai/clip-vit-base-patch32"
    device: str = "cpu"

    def resolve_yolo_model(self, preferred: Optional[str] = None) -> YOLOModelSpec:
        """Resolve the best available local YOLO weights without forcing downloads."""
        if self.custom_cricket_model_path and self.custom_cricket_model_path.exists():
            return YOLOModelSpec(
                name=self.custom_cricket_model_path.name,
                path=self.custom_cricket_model_path,
                supports_cricket_specific=True,
                cricket_classes=("batsman", "bowler", "fielder", "wicketkeeper", "ball", "bat", "stumps"),
                notes="Custom cricket-trained YOLO weights configured.",
            )

        candidates = []
        if preferred:
            candidates.append(preferred)
        candidates.extend(c for c in self.yolo_candidates if c != preferred)

        for candidate in candidates:
            cand_path = Path(candidate)
            if not cand_path.is_absolute():
                cand_path = self.models_dir / candidate
            if cand_path.exists():
                return YOLOModelSpec(name=cand_path.name, path=cand_path)

        fallback_name = preferred or self.yolo_candidates[0]
        return YOLOModelSpec(
            name=fallback_name,
            path=self.models_dir / fallback_name,
            notes="Model file not found locally in models/; Ultralytics would need download or local placement.",
        )

    def get_model_summary(self) -> Dict[str, str]:
        """Return a human-readable summary of configured models."""
        yolo = self.resolve_yolo_model()
        return {
            "yolo_model": yolo.name,
            "yolo_path": str(yolo.path),
            "yolo_exists_locally": str(yolo.path.exists()),
            "cricket_custom_model": str(self.custom_cricket_model_path) if self.custom_cricket_model_path else "None (generic COCO)",
            "whisper_default": self.default_whisper_size,
            "clip_model": self.clip_model_name,
            "device": self.device,
        }


CRICKET_DETECTION_CATALOG: Dict[str, Any] = {
    "current_model_limitations": (
        "Pretrained COCO YOLO models (yolo11n.pt / yolov8n.pt) contain 80 generic classes. "
        "They detect 'person' reliably and offer unverified COCO proxies ('sports ball', 'baseball bat'), "
        "but do NOT contain cricket_ball, cricket_bat, stumps, bails, umpire, or wicketkeeper classes."
    ),
    "candidate_datasets_and_licensing": [
        {
            "name": "Roboflow Universe Cricket Object Detection (Ball / Bat / Stumps)",
            "license": "Typically CC BY 4.0 (verify individual workspace license before commercial use)",
            "estimated_storage": "300 MB – 1.8 GB (YOLO format images + labels)",
            "recommended_classes": ["cricket_ball", "cricket_bat", "stumps", "bails", "batsman", "bowler", "umpire", "wicketkeeper"],
        },
        {
            "name": "Open-Source Cricket Broadcast Action / Player Datasets (Research / Academic)",
            "license": "Academic / Research-only (check terms before redistribution)",
            "estimated_storage": "1.5 GB – 6 GB",
            "recommended_classes": ["batsman", "bowler", "fielder", "umpire", "cricket_ball"],
        },
    ],
    "training_and_runtime_requirements": {
        "ram_needed": "8–16 GB system RAM (training on CPU is not recommended; use free Colab/Kaggle T4 GPU with >=12 GB VRAM)",
        "estimated_training_time": "~15–30 minutes on T4 GPU for 50 epochs of YOLO11n/YOLO11s at imgsz=960",
        "cpu_inference_time": "~35–75 ms/frame on Windows 11 CPU at imgsz=640 (~90–180 ms/frame at imgsz=960)",
        "integration_env_var": "CUSTOM_CRICKET_YOLO_PATH=/path/to/cricket_best.pt",
    },
}


CRICKET_ACTION_CATALOG: Dict[str, Any] = {
    "current_capability_summary": (
        "No cricket-action-trained temporal classifier (VideoMAE/TimeSformer/SlowFast) is shipped in models/ by default. "
        "Consecutive-frame sliding windows provide Experimental motion/framing cues (pitch setup, delivery cadence, running between wickets, "
        "fielding sprint, celebration close-up), while fine-grained strokes, ball release, and catches are marked Unsupported unless a "
        "trained temporal model is configured via CUSTOM_CRICKET_ACTION_MODEL."
    ),
    "candidate_datasets": [
        {
            "name": "CricShot10 (Cricket Stroke Video Benchmark)",
            "coverage": "10 batting strokes (cover drive, pull, sweep, cut, straight drive, flick, hook, lofted, late cut, square cut)",
            "license": "Academic / Research-only (verify paper & redistribution rights before non-research use)",
            "storage_and_format": "~1.2–2.5 GB, short trimmed .mp4/.avi broadcast clips",
        },
        {
            "name": "Hugging Face Community `vicky521/cricket-shot` & Kaggle Cricket Shots / Bowling Action Datasets",
            "coverage": "Batting shots and legal/fast/spin bowling action subsets",
            "license": "Mixed (MIT / CC0 / CC BY-SA 4.0 / Custom Educational); broadcast-scraped clips carry copyright caveats",
            "storage_and_format": "~300 MB – 2.0 GB clips or extracted frames",
        },
        {
            "name": "Roboflow Universe Cricket Bat/Ball/Stump Pose & Action Benchmarks",
            "coverage": "Spatial keyframe object & player posture annotations for crop-then-classify temporal pipelines",
            "license": "Creator-specific (typically CC BY 4.0 on public Roboflow Universe workspaces)",
            "storage_and_format": "~400 MB – 1.8 GB (COCO/YOLO)",
        },
    ],
    "pretrained_temporal_backbones": [
        {
            "model": "MCG-NJU/videomae-base (and community checkpoints e.g. tahawarsi360/videomae-base-finetuned-cricket-classification)",
            "architecture": "VideoMAE (16-frame spatio-temporal tubelet masking transformer)",
            "runtime_notes": "Requires 16 consecutive frames; ~350 MB weights, CPU inference ~1.2–2.5s per 16-frame clip, GPU recommended for fine-tuning",
        },
        {
            "model": "facebook/timesformer-base-finetuned-k400",
            "architecture": "TimeSformer (divided space-time attention transformer, Kinetics-400 pretrained)",
            "runtime_notes": "Generic human actions (not cricket-specific strokes until fine-tuned on cricket datasets)",
        },
    ],
    "integration_env_var": "CUSTOM_CRICKET_ACTION_MODEL=/path/to/videomae_or_timesformer_cricket_dir",
}


def configure_cpu_runtime(num_threads: Optional[int] = None) -> None:
    """Configure CPU threading safely for Windows 11 16GB laptops."""
    threads = num_threads or max(2, min(6, (os.cpu_count() or 4) // 2))
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(threads))
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    try:
        import torch

        torch.set_num_threads(threads)
    except Exception:
        pass


def get_model_registry() -> ModelRegistry:
    """Construct a ModelRegistry anchored to Settings.models_dir."""
    settings = get_settings()
    custom_env = os.getenv("CUSTOM_CRICKET_YOLO_PATH")
    custom_path = Path(custom_env) if custom_env else None
    return ModelRegistry(
        models_dir=settings.models_dir,
        custom_cricket_model_path=custom_path,
        default_whisper_size=os.getenv("WHISPER_MODEL_SIZE", "base"),
        clip_model_name=os.getenv("CLIP_MODEL_NAME", "openai/clip-vit-base-patch32"),
        device=os.getenv("DEVICE", "cpu"),
    )
