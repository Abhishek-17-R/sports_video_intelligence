"""CPU-compatible CLIP image-text encoder using HuggingFace Transformers."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from PIL import Image

from config.model_config import configure_cpu_runtime
from src.utils.logging_config import get_logger

logger = get_logger("multimodal.clip")

_CLIP_MODEL_CACHE: Dict[str, tuple[Any, Any]] = {}


def _extract_tensor(output: Any, kind: str) -> Any:
    """Handle both raw Tensor returns (transformers 4.x) and ModelOutput objects (transformers 5.x)."""
    import torch

    if isinstance(output, torch.Tensor):
        return output
    for attr in (f"{kind}_embeds", "pooler_output", "last_hidden_state"):
        val = getattr(output, attr, None)
        if val is not None and isinstance(val, torch.Tensor):
            if val.ndim == 3:
                return val[:, 0, :]
            return val
    raise TypeError(f"Unsupported CLIP feature output type: {type(output)}")


class CLIPFrameEncoder:
    """Generates L2-normalized CLIP embeddings for video frames and text queries."""

    DEFAULT_MODEL = "openai/clip-vit-base-patch32"

    def __init__(self, model_name: Optional[str] = "openai/clip-vit-base-patch32", device: str = "cpu") -> None:
        configure_cpu_runtime()
        cleaned = str(model_name or "").strip()
        if not cleaned or cleaned.lower() in {"unknown", "none"}:
            cleaned = self.DEFAULT_MODEL
        self.model_name = cleaned
        self.device = device
        self._model = None
        self._processor = None
        self.available = False
        self.unavailable_reason: Optional[str] = None

    @staticmethod
    def _import_clip_classes():
        try:
            from transformers import CLIPModel, CLIPProcessor
            return CLIPModel, CLIPProcessor
        except Exception:
            from transformers.models.clip import CLIPModel, CLIPProcessor
            return CLIPModel, CLIPProcessor

    def _find_local_hf_snapshot(self) -> Optional[Path]:
        if Path(self.model_name).exists():
            return Path(self.model_name)
        hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
        repo_dir = hub_dir / f"models--{self.model_name.replace('/', '--')}" / "snapshots"
        if repo_dir.exists():
            snaps = sorted((p for p in repo_dir.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True)
            for snap in snaps:
                if (snap / "config.json").exists():
                    return snap
        return None

    def ensure_loaded(self) -> bool:
        if self._model is not None and self._processor is not None:
            self.available = True
            return True

        if self.model_name in _CLIP_MODEL_CACHE:
            self._model, self._processor = _CLIP_MODEL_CACHE[self.model_name]
            self.available = True
            return True

        try:
            import os
            import torch

            CLIPModel, CLIPProcessor = self._import_clip_classes()
            local_snap = self._find_local_hf_snapshot()

            prev_offline = os.environ.get("HF_HUB_OFFLINE")
            try:
                os.environ["HF_HUB_OFFLINE"] = "1"
                load_ref = str(local_snap) if local_snap is not None else self.model_name
                processor = CLIPProcessor.from_pretrained(load_ref, local_files_only=True)
                model = CLIPModel.from_pretrained(load_ref, local_files_only=True)
            except Exception:
                if prev_offline is None:
                    os.environ.pop("HF_HUB_OFFLINE", None)
                else:
                    os.environ["HF_HUB_OFFLINE"] = prev_offline
                processor = CLIPProcessor.from_pretrained(self.model_name)
                model = CLIPModel.from_pretrained(self.model_name)
            finally:
                if prev_offline is None:
                    os.environ.pop("HF_HUB_OFFLINE", None)
                else:
                    os.environ["HF_HUB_OFFLINE"] = prev_offline

            model.to(self.device)
            model.eval()
            _CLIP_MODEL_CACHE[self.model_name] = (model, processor)
            self._model = model
            self._processor = processor
            self.available = True
            self.unavailable_reason = None
            return True
        except Exception as exc:
            self.available = False
            self.unavailable_reason = str(exc)
            logger.warning("CLIP encoder unavailable (%s): %s", self.model_name, exc)
            return False

    def encode_frames(
        self,
        frames_manifest: List[Dict[str, Any]],
        batch_size: int = 8,
        dedup_threshold: float = 0.985,
        progress_cb: Optional[Callable[[int, int], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """Encode sampled frame files into L2-normalized float32 embeddings, deduplicating near-identical frames."""
        if not frames_manifest:
            return {"status": "empty", "embeddings": None, "metadata": [], "error": "No frames provided."}
        if not self.ensure_loaded():
            return {
                "status": "unavailable",
                "embeddings": None,
                "metadata": [],
                "error": self.unavailable_reason or "CLIP model could not be loaded.",
            }

        import torch

        all_vecs: List[np.ndarray] = []
        valid_meta: List[Dict[str, Any]] = []
        total = len(frames_manifest)

        for start in range(0, total, batch_size):
            if cancel_check is not None and cancel_check():
                raise InterruptedError("CLIP frame encoding cancelled by user.")
            batch = frames_manifest[start : start + batch_size]
            images = []
            batch_meta = []
            for item in batch:
                p = Path(item["path"])
                if not p.exists():
                    continue
                try:
                    img = Image.open(p).convert("RGB")
                    images.append(img)
                    batch_meta.append(
                        {
                            "sample_index": item["sample_index"],
                            "timestamp_sec": item["timestamp_sec"],
                            "frame_path": str(p),
                            "filename": item.get("filename", p.name),
                        }
                    )
                except Exception:
                    continue

            if not images:
                continue

            inputs = self._processor(images=images, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                raw_out = self._model.get_image_features(**inputs)
                feats = _extract_tensor(raw_out, "image")
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            all_vecs.append(feats.cpu().numpy().astype(np.float32))
            valid_meta.extend(batch_meta)

            if progress_cb is not None:
                progress_cb(min(total, start + len(batch)), total)

        if not all_vecs:
            return {"status": "empty", "embeddings": None, "metadata": [], "error": "No readable frames."}

        raw_matrix = np.vstack(all_vecs).astype(np.float32)

        # Deduplicate consecutive nearly identical frames (cosine >= dedup_threshold)
        kept_vecs: List[np.ndarray] = []
        kept_meta: List[Dict[str, Any]] = []
        skipped_dups = 0
        for vec, meta in zip(raw_matrix, valid_meta):
            if kept_vecs and dedup_threshold < 1.0:
                sim_prev = float(np.dot(vec, kept_vecs[-1]))
                if sim_prev >= dedup_threshold:
                    skipped_dups += 1
                    continue
            kept_vecs.append(vec)
            kept_meta.append(meta)

        matrix = np.vstack(kept_vecs).astype(np.float32) if kept_vecs else raw_matrix
        return {
            "status": "ok",
            "model_name": self.model_name,
            "embedding_dim": int(matrix.shape[1]),
            "total_input_frames": len(valid_meta),
            "count": int(matrix.shape[0]),
            "skipped_duplicates": skipped_dups,
            "embeddings": matrix,
            "metadata": kept_meta if kept_meta else valid_meta,
            "error": None,
        }

    def encode_text(self, query: str) -> Optional[np.ndarray]:
        """Encode a single text search query into an L2-normalized float32 vector."""
        if not query or not query.strip():
            return None
        if not self.ensure_loaded():
            return None

        import torch

        inputs = self._processor(text=[query.strip()], return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            raw_out = self._model.get_text_features(**inputs)
            feats = _extract_tensor(raw_out, "text")
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        return feats.cpu().numpy().astype(np.float32)
