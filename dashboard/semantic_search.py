"""Multimodal Visual-Text Search dashboard view using CLIP + FAISS."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st

from config.settings import get_settings
from src.multimodal.clip_encoder import CLIPFrameEncoder
from src.multimodal.vector_search import FAISSFrameIndex, discover_saved_indexes

_PRESET_QUERIES = [
    "a batsman playing a cricket shot",
    "a bowler delivering the cricket ball",
    "a cricket bat hitting a cricket ball",
    "a wicketkeeper and stumps on the cricket pitch",
    "players celebrating on the cricket field",
    "a group of fielders on a green cricket ground",
    "Virat Kohli batting on cricket pitch",
    "broadcast match scoreboard overlay on cricket screen",
]


@st.cache_resource(show_spinner=False)
def _get_cached_clip_encoder(model_name: str, device: str) -> CLIPFrameEncoder:
    return CLIPFrameEncoder(model_name=model_name, device=device)


@st.cache_data(show_spinner=False)
def _cached_saved_indexes(indexes_root_str: str) -> List[Dict[str, Any]]:
    return discover_saved_indexes(Path(indexes_root_str))


def _on_preset_change() -> None:
    chosen = st.session_state.get("clip_preset_sel", "(Custom query)")
    if chosen and chosen != "(Custom query)":
        st.session_state["clip_text_query"] = chosen
        st.session_state["clip_search_triggered"] = True


def _on_query_change() -> None:
    if str(st.session_state.get("clip_text_query", "")).strip():
        st.session_state["clip_search_triggered"] = True


def _find_aligned_commentary(ts: float, transcription: Dict[str, Any], tol: float = 4.0) -> str:
    hits = [
        s["text"]
        for s in transcription.get("segments", [])
        if (not s.get("is_hallucinated"))
        and ((float(s["start_sec"]) - tol) <= ts <= (float(s["end_sec"]) + tol))
    ]
    return " | ".join(hits[:2])


def _find_aligned_events(ts: float, timeline: Dict[str, Any], tol: float = 4.0) -> List[str]:
    out = []
    for ev in timeline.get("events", []):
        st_s = float(ev.get("start_sec", ev.get("timestamp_sec", 0.0)))
        en_s = float(ev.get("end_sec", st_s))
        if (st_s - tol) <= ts <= (en_s + tol):
            out.append(f"{ev.get('event_name', ev.get('event_type'))} [{ev.get('verification_status')}]")
    return out[:2]


def _build_index_for_active_run(result: Dict[str, Any]) -> None:
    frames = result.get("frames", [])
    if not frames:
        st.warning("Active run has no extracted frames to index.")
        return
    cfg = result.get("config", {})
    model_name = cfg.get("clip_model_name") or CLIPFrameEncoder.DEFAULT_MODEL
    device = cfg.get("device", "cpu")
    encoder = _get_cached_clip_encoder(model_name, device)
    with st.spinner(f"Encoding {len(frames)} sampled frames with {model_name}..."):
        enc_res = encoder.encode_frames(
            frames,
            dedup_threshold=float(cfg.get("clip_dedup_threshold", 0.985)),
        )
    if enc_res.get("status") != "ok" or enc_res.get("embeddings") is None:
        st.warning(f"Could not build CLIP index: {enc_res.get('error') or enc_res.get('status')}")
        return

    idx_dir = Path(result["workspace"]["indexes_dir"])
    faiss_idx = FAISSFrameIndex(idx_dir)
    build_res = faiss_idx.build_and_save(
        enc_res["embeddings"],
        enc_res["metadata"],
        video_id=result.get("video_id"),
        run_tag=idx_dir.name,
        model_name=model_name,
    )
    build_res["model_name"] = model_name
    build_res["total_input_frames"] = enc_res.get("total_input_frames", len(frames))
    build_res["skipped_duplicates"] = enc_res.get("skipped_duplicates", 0)
    result["semantic_search"] = build_res
    st.session_state["analysis_result"] = result
    _cached_saved_indexes.clear()
    st.success(f"Built FAISS index with {build_res.get('indexed_count', 0)} frames.")


def render_semantic_search(result: Dict[str, Any] | None, active_video_path: Path | None) -> None:
    st.markdown("## Multimodal Visual-Text Search (CLIP + FAISS)")

    if importlib.util.find_spec("transformers") is None:
        st.warning(
            f"`transformers` / `CLIPModel` is not installed in this Python interpreter (`{sys.executable}`). "
            "Launch the dashboard using the project `.venv`: `.venv\\Scripts\\python.exe -m streamlit run app.py`."
        )
        return

    if result and result.get("frames") and result.get("semantic_search", {}).get("status") != "ok":
        st.info(f"Active run has **{len(result['frames'])}** extracted frames ready without a FAISS index yet.")
        if st.button("Build CLIP + FAISS Index for Active Run Now", key="build_clip_now_btn"):
            _build_index_for_active_run(result)

    saved_indexes = _cached_saved_indexes(str(get_settings().indexes_dir))
    current_idx_dir = (result or {}).get("workspace", {}).get("indexes_dir")
    idx_choices: List[Dict[str, Any]] = []
    if result and result.get("semantic_search", {}).get("status") == "ok" and current_idx_dir:
        idx_choices.append(
            {
                "label": f"Active Run: {result.get('video_id')} ({Path(current_idx_dir).name})",
                "index_dir": current_idx_dir,
                "is_active": True,
                "model_name": result.get("semantic_search", {}).get("model_name") or CLIPFrameEncoder.DEFAULT_MODEL,
                "count": result.get("semantic_search", {}).get("indexed_count", 0),
                "skipped_duplicates": result.get("semantic_search", {}).get("skipped_duplicates", 0),
                "start_sec": result.get("video_summary", {}).get("analyzed_start_sec", 0.0),
                "end_sec": result.get("video_summary", {}).get("analyzed_end_sec", 0.0),
            }
        )
    for item in saved_indexes:
        if item["index_dir"] != current_idx_dir:
            idx_choices.append(
                {
                    "label": f"Saved Index: {item['video_id']} / {item['run_tag']} ({item['count']} frames)",
                    "index_dir": item["index_dir"],
                    "is_active": False,
                    "model_name": item.get("model_name") or CLIPFrameEncoder.DEFAULT_MODEL,
                    "count": item["count"],
                    "skipped_duplicates": 0,
                    "start_sec": item["start_sec"],
                    "end_sec": item["end_sec"],
                }
            )

    if not idx_choices:
        st.info("Run the analysis pipeline with CLIP + FAISS enabled (or click Build CLIP Index above) to search video frames by text.")
        return

    sel_label = st.selectbox(
        "Target Video Index (Isolated per Video & Run)",
        [c["label"] for c in idx_choices],
        key="clip_target_index_sel",
    )
    selected_idx = idx_choices[[c["label"] for c in idx_choices].index(sel_label)]
    resolved_model = selected_idx.get("model_name") or CLIPFrameEncoder.DEFAULT_MODEL

    st.caption(
        f"Index ready (`{Path(selected_idx['index_dir']).name}`): **{selected_idx['count']}** unique frames spanning "
        f"`{selected_idx['start_sec']:.1f}s–{selected_idx['end_sec']:.1f}s` using `{resolved_model}`. "
        "CLIP cosine similarity measures **visual likeness only**, not verified identity or official match events."
    )

    if "clip_text_query" not in st.session_state:
        st.session_state["clip_text_query"] = _PRESET_QUERIES[0]

    col_q, col_k, col_t, col_d = st.columns([2.2, 0.9, 1.0, 1.0])
    with col_q:
        st.selectbox(
            "Quick Cricket Search Prompts",
            ["(Custom query)"] + _PRESET_QUERIES,
            index=1,
            on_change=_on_preset_change,
            key="clip_preset_sel",
        )
        query = st.text_input(
            "Search video frames by natural language",
            placeholder="e.g. a batter playing a cover drive",
            on_change=_on_query_change,
            key="clip_text_query",
        )
        search_clicked = st.button("🔍 Search Video Frames", type="primary", key="clip_search_submit_btn")
    with col_k:
        top_k = st.slider("Top-K", min_value=1, max_value=12, value=6, key="clip_topk_slider")
    with col_t:
        min_sim = st.slider("Min Similarity", min_value=0.10, max_value=0.35, value=0.18, step=0.01, key="clip_minsim_slider")
    with col_d:
        min_time_gap = st.slider("Min Gap (s)", min_value=0.0, max_value=30.0, value=2.0, step=1.0, key="clip_mingap_slider")

    if search_clicked and query.strip():
        st.session_state["clip_search_triggered"] = True

    if st.session_state.get("clip_search_triggered") and query.strip():
        index = FAISSFrameIndex(Path(selected_idx["index_dir"]))
        if not index.load():
            st.warning("Could not load FAISS index files from disk for the selected run.")
            return

        encoder = _get_cached_clip_encoder(
            resolved_model,
            (result or {}).get("config", {}).get("device", "cpu"),
        )
        with st.spinner("Searching video frames with CLIP + FAISS..."):
            q_vec = encoder.encode_text(query)
        if q_vec is None:
            st.warning(f"CLIP text encoder could not initialize: {encoder.unavailable_reason}")
            return

        matches = index.search_vector(
            q_vec,
            top_k=top_k,
            min_similarity=min_sim,
            min_time_gap_sec=min_time_gap,
        )
        st.session_state["clip_last_matches"] = (query.strip(), matches)
    elif not st.session_state.get("clip_search_triggered"):
        st.info("Click **🔍 Search Video Frames** or pick any **Quick Cricket Search Prompt** above to retrieve matching moments.")

    cached_out = st.session_state.get("clip_last_matches")
    if cached_out:
        last_q, matches = cached_out
        if not matches:
            st.warning(
                f"No indexed frames met similarity >= `{min_sim:.2f}` for \"{last_q}\". "
                "Lower `Min Similarity` slightly or try another cricket prompt."
            )
            return

        trans = (result or {}).get("audio", {}).get("transcription", {}) if selected_idx["is_active"] else {}
        timeline = (result or {}).get("cricket_analytics", {}).get("event_timeline", {}) if selected_idx["is_active"] else {}

        st.subheader(f"Top {len(matches)} Visual Matches for \"{last_q}\"")
        cols = st.columns(3)
        for i, m in enumerate(matches):
            with cols[i % 3]:
                ts = float(m["timestamp_sec"])
                if isinstance(m.get("frame_path"), str) and Path(m["frame_path"]).exists():
                    z_val = m.get("relative_z_score")
                    z_txt = f" | {z_val:+.1f}σ" if z_val is not None else ""
                    st.image(
                        m["frame_path"],
                        caption=f"#{m['rank']} | t={ts:.2f}s | Cosine={m['similarity_score']:.3f}{z_txt}",
                        width="stretch",
                    )
                if selected_idx["is_active"]:
                    comm = _find_aligned_commentary(ts, trans)
                    evs = _find_aligned_events(ts, timeline)
                    if comm:
                        st.caption(f"Commentary (±4s): {comm[:140]}")
                    if evs:
                        st.caption(f"Events (±4s): {', '.join(evs)}")
                if st.button(f"▶ Jump to {ts:.1f}s", key=f"jump_btn_{i}_{m['sample_index']}"):
                    st.session_state["jump_timestamp_sec"] = int(max(0, round(ts)))

    jump_ts = st.session_state.get("jump_timestamp_sec")
    src_video = (result or {}).get("video_metadata", {}).get("file_path") or (str(active_video_path) if active_video_path else None)
    if jump_ts is not None and selected_idx["is_active"] and src_video and Path(src_video).exists():
        st.markdown("---")
        st.subheader(f"Video Playback at Matched Moment (t = {jump_ts}s)")
        st.video(src_video, start_time=int(jump_ts))
