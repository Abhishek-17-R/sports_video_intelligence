"""FAISS vector index persistence, multi-video registry, and similarity search over video frame embeddings."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from src.utils.file_manager import load_json, save_json
from src.utils.logging_config import get_logger

logger = get_logger("multimodal.vector_search")


def discover_saved_indexes(indexes_root: Path) -> List[Dict[str, Any]]:
    """Discover all saved per-video/per-run CLIP FAISS indexes without mixing vectors."""
    root = Path(indexes_root)
    if not root.exists():
        return []
    found: List[Dict[str, Any]] = []
    for meta_file in sorted(root.rglob("frames_clip_meta.json")):
        idx_file = meta_file.parent / "frames_clip.index"
        if not idx_file.exists():
            continue
        try:
            payload = load_json(meta_file)
            items = payload.get("items", [])
            raw_model = payload.get("model_name")
            safe_model = raw_model if (raw_model and str(raw_model).strip().lower() not in {"unknown", "none", ""}) else None
            found.append(
                {
                    "index_dir": str(meta_file.parent),
                    "video_id": payload.get("video_id", meta_file.parent.parent.name),
                    "run_tag": payload.get("run_tag", meta_file.parent.name),
                    "model_name": safe_model,
                    "count": int(payload.get("count", len(items))),
                    "start_sec": min((it.get("timestamp_sec", 0.0) for it in items), default=0.0),
                    "end_sec": max((it.get("timestamp_sec", 0.0) for it in items), default=0.0),
                }
            )
        except Exception:
            continue
    return found


class FAISSFrameIndex:
    """Stores normalized frame embeddings in a FAISS IndexFlatIP (cosine similarity)."""

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = Path(index_dir)
        self.index_path = self.index_dir / "frames_clip.index"
        self.meta_path = self.index_dir / "frames_clip_meta.json"
        self._index = None
        self.metadata: List[Dict[str, Any]] = []
        self.embedding_dim: int = 0
        self.video_id: Optional[str] = None
        self.run_tag: Optional[str] = None

    def build_and_save(
        self,
        embeddings: np.ndarray,
        metadata: List[Dict[str, Any]],
        video_id: Optional[str] = None,
        run_tag: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Create a FAISS inner-product index from L2-normalized vectors and save to disk."""
        try:
            import faiss
        except ImportError as exc:
            return {"status": "unavailable", "error": f"faiss-cpu is not installed: {exc}", "indexed_count": 0}

        if embeddings is None or len(embeddings) == 0:
            return {"status": "empty", "error": "No embeddings to index.", "indexed_count": 0}

        vecs = np.ascontiguousarray(embeddings.astype(np.float32))
        dim = int(vecs.shape[1])
        index = faiss.IndexFlatIP(dim)
        index.add(vecs)

        enriched_meta = [
            {
                **item,
                "video_id": item.get("video_id") or video_id,
                "run_tag": item.get("run_tag") or run_tag,
            }
            for item in metadata
        ]

        self.index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(self.index_path))
        save_json(
            {
                "video_id": video_id,
                "run_tag": run_tag,
                "model_name": model_name,
                "embedding_dim": dim,
                "count": len(enriched_meta),
                "items": enriched_meta,
            },
            self.meta_path,
        )

        self._index = index
        self.metadata = enriched_meta
        self.embedding_dim = dim
        self.video_id = video_id
        self.run_tag = run_tag

        return {
            "status": "ok",
            "video_id": video_id,
            "run_tag": run_tag,
            "indexed_count": len(enriched_meta),
            "embedding_dim": dim,
            "index_path": str(self.index_path),
            "meta_path": str(self.meta_path),
            "error": None,
        }

    def load(self) -> bool:
        """Load an existing FAISS index and frame metadata from disk."""
        if not self.index_path.exists() or not self.meta_path.exists():
            return False
        try:
            import faiss

            self._index = faiss.read_index(str(self.index_path))
            payload = load_json(self.meta_path)
            self.metadata = payload.get("items", [])
            self.embedding_dim = int(payload.get("embedding_dim", 0))
            self.video_id = payload.get("video_id")
            self.run_tag = payload.get("run_tag")
            return True
        except Exception as exc:
            logger.warning("Failed to load FAISS index from %s: %s", self.index_dir, exc)
            return False

    def search_vector(
        self,
        query_vec: np.ndarray,
        top_k: int = 8,
        min_similarity: float = 0.0,
        min_time_gap_sec: float = 0.0,
    ) -> List[Dict[str, Any]]:
        """Search the FAISS index with min_similarity and optional temporal diversity filtering."""
        if self._index is None and not self.load():
            return []
        if query_vec is None or len(self.metadata) == 0:
            return []

        q = np.ascontiguousarray(query_vec.astype(np.float32))
        if q.ndim == 1:
            q = q.reshape(1, -1)

        total_indexed = len(self.metadata)
        scores, indices = self._index.search(q, total_indexed)
        score_arr = scores[0]
        valid_scores = [float(s) for s, i in zip(score_arr, indices[0]) if 0 <= int(i) < total_indexed]
        mean_sim = float(np.mean(valid_scores)) if valid_scores else 0.0
        std_sim = float(np.std(valid_scores)) if valid_scores else 0.0

        results: List[Dict[str, Any]] = []
        chosen_times: List[float] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= total_indexed:
                continue
            sim = float(score)
            if sim < float(min_similarity):
                continue
            raw_item = self.metadata[int(idx)]
            ts = float(raw_item.get("timestamp_sec", 0.0))
            if min_time_gap_sec > 0.0 and any(abs(ts - ct) < min_time_gap_sec for ct in chosen_times):
                continue

            item = dict(raw_item)
            item["rank"] = len(results) + 1
            item["similarity_score"] = round(sim, 4)
            item["relative_z_score"] = round((sim - mean_sim) / std_sim, 2) if std_sim > 1e-6 else 0.0
            results.append(item)
            chosen_times.append(ts)
            if len(results) >= max(1, int(top_k)):
                break
        return results
