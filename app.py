"""Primary Streamlit entry point for the AI-Based Sports Video Intelligence System (Cricket)."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from config.settings import ProcessingConfig, ensure_directories, get_settings
from dashboard.audio_analysis import render_audio_analysis
from dashboard.cricket_analytics import render_cricket_analytics
from dashboard.overview import render_overview
from dashboard.reports import render_reports
from dashboard.semantic_search import render_semantic_search
from dashboard.tracking import render_tracking
from dashboard.video_analysis import render_video_analysis
from src.multimodal.multimodal_engine import SportsAnalysisPipeline
from src.utils.file_manager import list_input_videos, load_json, sanitize_filename
from src.utils.validators import validate_video_file


def _discover_saved_runs() -> list[dict]:
    root = get_settings().processed_dir
    if not root.exists():
        return []
    runs = []
    for p in root.rglob("analysis_result.json"):
        try:
            runs.append(
                {
                    "label": f"{p.parent.parent.name if p.parent.parent != root else p.parent.name} / {p.parent.name}",
                    "path": p,
                    "mtime": p.stat().st_mtime,
                }
            )
        except OSError:
            continue
    runs.sort(key=lambda r: r["mtime"], reverse=True)
    return runs


@st.cache_data(show_spinner=False)
def _probe_video_summary(path_str: str, size_bytes: int, mtime_ns: int) -> dict:
    res = validate_video_file(path_str)
    return {
        "is_valid": res.is_valid,
        "duration_sec": res.duration_sec,
        "resolution": f"{res.width}x{res.height}" if res.width and res.height else "unknown",
        "fps": round(res.fps, 2),
        "frame_count": res.frame_count,
        "errors": res.errors,
    }

st.set_page_config(
    page_title="Cricket Video Intelligence",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dark Sports-Analytics Custom Styling
st.markdown(
    """
<style>
  .stApp {
    background-color: #0B1120;
    color: #F8FAFC;
  }
  [data-testid="stSidebar"] {
    background-color: #0F172A;
    border-right: 1px solid #1E293B;
  }
  [data-testid="stMetric"] {
    background-color: #111827;
    border: 1px solid #1E293B;
    padding: 12px 14px;
    border-radius: 10px;
  }
  [data-testid="stMetricLabel"] {
    color: #94A3B8;
  }
  [data-testid="stMetricValue"] {
    color: #38BDF8;
  }
  .hero-banner {
    background: linear-gradient(135deg, #0F172A 0%, #111827 60%, #082F49 100%);
    border: 1px solid #1E293B;
    border-radius: 12px;
    padding: 18px 22px;
    margin-bottom: 18px;
  }
  .hero-title {
    font-size: 1.55rem;
    font-weight: 700;
    color: #F8FAFC;
    margin: 0;
  }
  .hero-sub {
    color: #94A3B8;
    font-size: 0.92rem;
    margin-top: 4px;
  }
</style>
""",
    unsafe_allow_html=True,
)


def _save_uploaded_video(uploaded_file) -> Path:
    settings = ensure_directories(get_settings())
    safe_stem = sanitize_filename(Path(uploaded_file.name).stem)
    ext = Path(uploaded_file.name).suffix.lower() or ".mp4"
    dest = settings.input_videos_dir / f"{safe_stem}{ext}"
    if not dest.exists() or dest.stat().st_size != uploaded_file.size:
        with dest.open("wb") as fh:
            fh.write(uploaded_file.getbuffer())
    return dest


def main() -> None:
    ensure_directories(get_settings())

    st.markdown(
        """
        <div class="hero-banner">
          <div class="hero-title">🏏 AI-Based Sports Video Intelligence System</div>
          <div class="hero-sub">Cricket Video Analysis Dashboard • OpenCV • YOLO11n • ByteTrack • Whisper • CLIP + FAISS • Reports</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("1. Video Source")
        uploaded = st.file_uploader(
            "Upload Cricket Match Video",
            type=["mp4", "avi", "mov", "mkv", "webm"],
            help="Uploaded videos are saved to data/input_videos/",
        )
        existing_videos = list_input_videos()

        active_video_path: Path | None = None
        if uploaded is not None:
            active_video_path = _save_uploaded_video(uploaded)
            st.success(f"Uploaded: {active_video_path.name}")
        elif existing_videos:
            selected_name = st.selectbox(
                "Or select workspace video",
                [v.name for v in existing_videos],
            )
            active_video_path = next((v for v in existing_videos if v.name == selected_name), None)
        else:
            st.warning("No videos found in data/input_videos/. Upload a video above.")

        st.markdown("---")
        st.header("2. Sampling & CPU Controls")
        video_dur_sec = 0.0
        if active_video_path is not None and active_video_path.exists():
            st_stat = active_video_path.stat()
            probe = _probe_video_summary(str(active_video_path), st_stat.st_size, st_stat.st_mtime_ns)
            if probe["is_valid"]:
                video_dur_sec = float(probe["duration_sec"] or 0.0)
                mins, secs = divmod(int(round(video_dur_sec)), 60)
                st.caption(
                    f"Source: {mins}m {secs:02d}s ({video_dur_sec:.1f}s) • {probe['resolution']} • {probe['fps']} FPS"
                )
            elif probe["errors"]:
                st.error("; ".join(probe["errors"]))

        sampling_label = st.radio(
            "Processing Mode",
            ["Quick Analysis (Uniform Full-Match)", "Detailed Analysis (Consecutive Segment)"],
            index=0,
            help="Quick Analysis samples frames evenly across the full match (overview & CLIP search, NOT continuous tracking). Detailed Analysis processes consecutive frames inside a chosen time window for continuous ByteTrack tracking.",
        )
        sampling_mode = "uniform" if sampling_label.startswith("Quick Analysis") else "dense_range"

        start_sec = 0.0
        end_sec: float | None = None
        sample_fps = 1.0
        if sampling_mode == "dense_range":
            max_dur = max(10.0, round(video_dur_sec, 1)) if video_dur_sec > 0 else 3600.0
            default_end = min(max_dur, 15.0)
            c_s, c_e = st.columns(2)
            start_sec = float(c_s.number_input("Start (s)", min_value=0.0, max_value=max_dur, value=0.0, step=5.0))
            end_sec = float(c_e.number_input("End (s)", min_value=1.0, max_value=max_dur, value=default_end, step=5.0))
            if end_sec <= start_sec:
                end_sec = min(max_dur, start_sec + 10.0)
            sample_fps = st.slider("Consecutive Sample Rate (FPS)", 1.0, 15.0, 5.0, 1.0)
        else:
            st.caption("Quick Analysis uses sparse uniform snapshots across the match; use Detailed Analysis for continuous player tracking.")

        processing_width = st.select_slider("Resize Width (px)", options=[480, 640, 800, 960], value=640)
        max_frames = st.slider("Max Sampled Frames", 10, 300, 60, 10)
        conf_thresh = st.slider("Detection Confidence", 0.15, 0.75, 0.30, 0.05)
        yolo_imgsz = st.select_slider("YOLO Inference Size (px)", options=[640, 960], value=640)
        detect_coco_proxies = st.checkbox("Include COCO ball/bat proxies", value=True)
        enable_small_object_tiling = st.checkbox(
            "Small-object pitch zoom tiling",
            value=False,
            help="Adds a central pitch crop pass to improve small ball/bat proxy detection opportunities.",
        )

        st.header("3. Analysis Modules")
        enable_detection = st.checkbox("YOLO Object Detection", value=True)
        enable_tracking = st.checkbox("Player Tracking", value=True)
        enable_annotated_video = st.checkbox("Render Annotated Video", value=True)
        enable_audio = st.checkbox("Audio Extraction & Waveform", value=True)
        enable_ast = st.checkbox("AudioSet Sound-Event Classifier", value=True, disabled=not enable_audio)
        enable_transcription = st.checkbox("Whisper Commentary Transcript", value=True, disabled=not enable_audio)
        whisper_size = st.selectbox("Whisper Model Size", ["base", "small", "tiny"], index=0, disabled=not (enable_audio and enable_transcription))
        enable_clip = st.checkbox("CLIP + FAISS Semantic Search", value=True)
        use_cache = st.checkbox("Use Cached Results if Available", value=True)

        btn_col1, btn_col2 = st.columns([2, 1])
        run_clicked = btn_col1.button("🚀 Run Analysis", type="primary", width="stretch")
        stop_clicked = btn_col2.button("⏹ Stop", width="stretch")

        saved_runs = _discover_saved_runs()
        if saved_runs:
            st.markdown("---")
            st.header("4. Saved Results Loader")
            run_labels = [r["label"] for r in saved_runs]
            sel_saved = st.selectbox("Load previous analysis run", run_labels, key="saved_run_sel")
            if st.button("📂 Load Selected Result", width="stretch", key="load_saved_run_btn"):
                chosen_p = saved_runs[run_labels.index(sel_saved)]["path"]
                try:
                    loaded_res = load_json(chosen_p)
                    loaded_res["loaded_from_cache"] = True
                    st.session_state["analysis_result"] = loaded_res
                    vid_p = loaded_res.get("video_metadata", {}).get("file_path")
                    if vid_p:
                        st.session_state["active_video_path"] = vid_p
                except Exception as exc:
                    st.warning(f"Could not load saved run: {exc}")

    cancel_flag = get_settings().processed_dir / ".cancel_requested"
    if stop_clicked:
        cancel_flag.write_text("1", encoding="utf-8")
        st.warning("Stop signal recorded. Active run will halt at the next safe checkpoint.")

    if run_clicked:
        cancel_flag.unlink(missing_ok=True)
        if active_video_path is None or not active_video_path.exists():
            st.error("Please upload or select a valid video file before running analysis.")
        else:
            cfg = ProcessingConfig(
                sampling_mode=sampling_mode,
                sample_fps=float(sample_fps),
                start_sec=float(start_sec),
                end_sec=end_sec,
                processing_width=int(processing_width),
                max_frames=int(max_frames),
                confidence_threshold=float(conf_thresh),
                yolo_imgsz=int(yolo_imgsz),
                detect_coco_proxies=detect_coco_proxies,
                enable_small_object_tiling=enable_small_object_tiling,
                whisper_model_size=whisper_size,
                whisper_language=None,
                enable_detection=enable_detection,
                enable_tracking=enable_tracking,
                enable_annotated_video=enable_annotated_video,
                enable_audio=enable_audio,
                enable_ast_audio_events=enable_audio and enable_ast,
                enable_transcription=enable_audio and enable_transcription,
                enable_clip_search=enable_clip,
                use_cache=use_cache,
            )
            progress_bar = st.progress(0, text="Initializing multimodal pipeline...")
            status_box = st.empty()

            def _on_progress(msg: str, frac: float) -> None:
                progress_bar.progress(int(frac * 100), text=msg)
                status_box.caption(msg)

            try:
                pipeline = SportsAnalysisPipeline()
                res = pipeline.run(
                    active_video_path,
                    config=cfg,
                    progress_cb=_on_progress,
                    cancel_check=lambda: cancel_flag.exists(),
                )
                st.session_state["analysis_result"] = res
                st.session_state["active_video_path"] = str(active_video_path)
                st.session_state.pop("jump_timestamp_sec", None)
                progress_bar.progress(100, text="Analysis complete!")
            except InterruptedError:
                st.warning("Processing stopped safely at user request.")
            except Exception as exc:
                st.error(f"Analysis pipeline failed: {exc}")

    if "analysis_result" not in st.session_state and not run_clicked:
        latest_runs = _discover_saved_runs()
        if latest_runs:
            try:
                latest_res = load_json(latest_runs[0]["path"])
                latest_res["loaded_from_cache"] = True
                st.session_state["analysis_result"] = latest_res
                vid_p = latest_res.get("video_metadata", {}).get("file_path")
                if vid_p:
                    st.session_state["active_video_path"] = vid_p
            except Exception:
                pass

    result = st.session_state.get("analysis_result")

    tabs = st.tabs(
        [
            "🎯 Object Detection & Video",
            "🏃 Player Tracking",
            "🏏 Cricket & Match Result",
            "🔊 Audio Intelligence",
            "🔍 Multimodal Visual Search",
            "📊 Results Dashboard",
            "📄 Reports & Exports",
        ]
    )
    with tabs[0]:
        render_video_analysis(result, active_video_path)
    with tabs[1]:
        render_tracking(result)
    with tabs[2]:
        render_cricket_analytics(result, active_video_path)
    with tabs[3]:
        render_audio_analysis(result, active_video_path)
    with tabs[4]:
        render_semantic_search(result, active_video_path)
    with tabs[5]:
        render_overview(result, active_video_path)
    with tabs[6]:
        render_reports(result)


if __name__ == "__main__":
    main()
