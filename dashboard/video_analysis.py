"""Cricket Object Detection page: model metadata, large annotated viewer, charts, and filtered results table."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd
import plotly.express as px
import streamlit as st


def render_video_analysis(result: Dict[str, Any] | None, active_video_path: Path | None) -> None:
    st.markdown("## Cricket Object Detection")
    st.caption(
        "Detects objects across sampled cricket match frames using the configured pretrained YOLO model, "
        "preserving raw COCO labels, confidence scores, bounding boxes, and annotated frame evidence."
    )

    if not isinstance(result, dict) or not result:
        st.info(
            "No detection results loaded yet. Upload or select a video in the sidebar (or load a previously processed "
            "run in **4. Saved Results Loader**) and click **Run Analysis**."
        )
        if active_video_path and Path(active_video_path).exists():
            st.markdown(f"**Selected input video ready:** `{Path(active_video_path).name}`")
            st.video(str(active_video_path))
        return

    meta = result.get("video_metadata", {})
    cfg = result.get("config", {})
    model_info = result.get("model_info", {})
    det = result.get("detection", {})
    caps = det.get("capabilities", {})
    ann = result.get("annotations", {})

    det_status = det.get("status", "skipped")
    if det_status == "error":
        st.warning(f"Object detection did not complete cleanly: {det.get('error') or 'unknown error'}")
        return
    if det_status == "skipped":
        st.info("Object detection was disabled or skipped for this run.")
        return

    # 2. Model Information Card (Dynamic from actual app configuration)
    st.subheader("Detection Model Information & Status")
    m_name_raw = caps.get("model_name") or model_info.get("yolo_model") or cfg.get("yolo_model_name", "yolo11n.pt")
    m_label = "YOLO11n" if "yolo11n" in str(m_name_raw).lower() else str(m_name_raw)
    m_type = (
        "Custom cricket-trained YOLO model"
        if caps.get("supports_cricket_specific_classes")
        else "Generic pretrained object detection model (COCO — NOT custom-trained on cricket data)"
    )
    exec_device = str(cfg.get("device") or model_info.get("device") or "cpu").upper()
    conf_thresh = det.get("confidence_threshold", cfg.get("confidence_threshold", 0.30))
    supported_classes = caps.get("supported_model_classes", [])

    mi1, mi2, mi3, mi4 = st.columns(4)
    mi1.metric("Model", m_label, str(m_name_raw))
    mi2.metric("Execution Device", exec_device, f"imgsz={det.get('inference_imgsz', cfg.get('yolo_imgsz', 640))}")
    mi3.metric("Confidence Threshold", f"{float(conf_thresh):.2f}", f"status={det_status}")
    mi4.metric("Model Classes", len(supported_classes) or caps.get("model_class_count", 80), "Pretrained COCO" if not caps.get("supports_cricket_specific_classes") else "Cricket Custom")

    st.caption(f"**Model Type:** {m_type} | **Source Video:** `{meta.get('filename', 'n/a')}`")

    with st.expander("Supported Detection Classes & Honest Capability Audit", expanded=False):
        from config.model_config import CRICKET_DETECTION_CATALOG

        if supported_classes:
            st.write(f"**Actual Supported Model Classes ({len(supported_classes)}):** {', '.join(supported_classes)}")
        st.write(
            f"**Active Filter Classes:** `{caps.get('verified_classes', [])}` | "
            f"**Unverified Proxy Classes:** `{caps.get('proxy_coco_classes', [])}`"
        )
        obj_status = caps.get("object_support_status", {})
        if obj_status:
            st.dataframe(
                pd.DataFrame([{"Object Category": k, "Current Model Support": v} for k, v in obj_status.items()]),
                width="stretch",
                hide_index=True,
            )
        st.json(CRICKET_DETECTION_CATALOG)

    # 6. Required Cricket-Specific Limitations Disclosure
    st.info(
        "The current implementation uses a generic pretrained YOLO11n model. It detects only classes supported by "
        "its pretrained configuration. Reliable detection of cricket-specific objects such as bats, balls, stumps and "
        "bails requires dedicated training and experimental verification."
    )

    # 4. Detection Summary Metrics & Charts (calculated strictly from actual records)
    from src.vision.object_detector import to_cricket_analysis_label

    st.markdown("---")
    st.subheader("Detection Summary Metrics (Cricket Analysis Mapping)")
    class_counts = det.get("class_counts", {})
    sep_sum = det.get("separation_summary", {})
    is_custom_cricket = bool(caps.get("supports_cricket_specific_classes"))
    cricket_ball_cnt = class_counts.get("sports ball", 0) + class_counts.get("cricket_ball", 0)
    cricket_bat_cnt = class_counts.get("baseball bat", 0) + class_counts.get("cricket_bat", 0)
    person_cnt = class_counts.get("person", 0)

    s1, s2, s3, s4, s5, s6 = st.columns(6)
    s1.metric("Sampled Frames", det.get("frames_processed", 0))
    s2.metric("Total Detections", det.get("total_detections", 0))
    s3.metric("Players / Persons", person_cnt, "COCO 'person'")
    s4.metric("Cricket Ball (Proxy)", cricket_ball_cnt, "COCO 'sports ball'" if not is_custom_cricket else "Verified")
    s5.metric("Cricket Bat (Proxy)", cricket_bat_cnt, "COCO 'baseball bat'" if not is_custom_cricket else "Verified")
    s6.metric("Avg Confidence", f"{det.get('mean_confidence', 0.0):.3f}", f"{sep_sum.get('plausibility_flagged_proxy_count', 0)} scale warnings")

    if class_counts:
        c_bar, c_hist = st.columns(2)
        with c_bar:
            df_cls = pd.DataFrame(
                [
                    {
                        "Cricket Analysis Class": to_cricket_analysis_label(k, is_custom_cricket),
                        "Raw Model Class": k,
                        "Count": v,
                    }
                    for k, v in sorted(class_counts.items(), key=lambda kv: kv[1], reverse=True)
                ]
            )
            fig = px.bar(
                df_cls,
                x="Cricket Analysis Class",
                y="Count",
                color="Cricket Analysis Class",
                hover_data=["Raw Model Class"],
                text="Count",
                template="plotly_dark",
                title="Detection Count by Cricket Analysis Class (With COCO Proxy Provenance)",
            )
            fig.update_layout(paper_bgcolor="#111827", plot_bgcolor="#0B1120", showlegend=False)
            st.plotly_chart(fig, width="stretch")
        with c_hist:
            all_confs = [
                {
                    "Confidence": d["confidence"],
                    "Cricket Class": to_cricket_analysis_label(d["class_name"], is_custom_cricket),
                }
                for fr in det.get("frames", [])
                for d in fr.get("detections", [])
            ]
            if all_confs:
                fig_h = px.histogram(
                    pd.DataFrame(all_confs),
                    x="Confidence",
                    color="Cricket Class",
                    nbins=15,
                    template="plotly_dark",
                    title="Detection Confidence Distribution (Confidence, Not Accuracy)",
                )
                fig_h.update_layout(paper_bgcolor="#111827", plot_bgcolor="#0B1120")
                st.plotly_chart(fig_h, width="stretch")

    # 3. Large Classroom-Projector Annotated Frame Viewer
    st.markdown("---")
    st.subheader("Annotated Frame Viewer")
    det_frames = det.get("frames", [])
    ann_frames = {f["sample_index"]: f["path"] for f in ann.get("annotated_frames", [])}

    if not det_frames:
        st.info("No sampled detection frames available.")
        return

    nav_l, nav_r = st.columns([2.2, 1.0])
    selected_idx = nav_l.slider(
        "Select Sampled Frame to Inspect",
        min_value=0,
        max_value=len(det_frames) - 1,
        value=0,
        key="video_intel_frame_slider",
    )
    view_mode = nav_r.radio(
        "Viewer Layout",
        ["Large Annotated View", "Raw vs Annotated Side-by-Side"],
        index=0,
        horizontal=True,
        key="det_viewer_layout",
    )
    rec = det_frames[selected_idx]
    s_idx = rec["sample_index"]
    ann_img = ann_frames.get(s_idx)

    if view_mode == "Large Annotated View":
        show_p = ann_img if (ann_img and Path(ann_img).exists()) else rec.get("frame_path")
        if show_p and Path(show_p).exists():
            st.image(
                show_p,
                caption=(
                    f"Annotated Frame #{s_idx} (Source Frame #{rec.get('source_frame_index', s_idx)}, "
                    f"t={rec['timestamp_sec']:.2f}s) — {rec.get('detection_count', 0)} detections"
                ),
                width="stretch",
            )
        else:
            st.info("Processed frame image unavailable on disk.")
    else:
        f_col1, f_col2 = st.columns(2)
        with f_col1:
            if rec.get("frame_path") and Path(rec["frame_path"]).exists():
                st.image(rec["frame_path"], caption=f"Raw Frame #{s_idx} (t={rec['timestamp_sec']:.2f}s)", width="stretch")
        with f_col2:
            if ann_img and Path(ann_img).exists():
                st.image(ann_img, caption=f"Annotated Frame #{s_idx} (t={rec['timestamp_sec']:.2f}s)", width="stretch")
            else:
                st.info("Annotated frame image unavailable.")

    # Quick gallery strip of representative annotated frames
    ann_list = ann.get("annotated_frames", [])
    if ann_list:
        with st.expander("Annotated Detection Gallery (Sampled Frames Overview)", expanded=False):
            step = max(1, len(ann_list) // 6)
            gallery_items = [item for idx, item in enumerate(ann_list) if idx % step == 0][:6]
            det_count_by_idx = {f["sample_index"]: f.get("detection_count", 0) for f in det_frames}
            g_cols = st.columns(3)
            for gi, g_item in enumerate(gallery_items):
                if Path(g_item["path"]).exists():
                    with g_cols[gi % 3]:
                        st.image(
                            g_item["path"],
                            caption=f"Frame #{g_item['sample_index']} | t={g_item['timestamp_sec']:.2f}s | Dets={det_count_by_idx.get(g_item['sample_index'], 0)}",
                            width="stretch",
                        )

    # 5. Filterable Detection Results Table
    st.markdown("---")
    st.subheader("Detection Results Table (Cricket Ball, Cricket Bat & Players)")
    tf1, tf2 = st.columns([1.2, 1.8])
    table_scope = tf1.radio(
        "Table Scope",
        ["Selected Frame Only", "All Sampled Frames"],
        index=1,
        horizontal=True,
        key="det_table_scope",
    )
    all_cricket_classes = sorted({to_cricket_analysis_label(c, is_custom_cricket) for c in class_counts.keys()})
    selected_cricket_classes = tf2.multiselect(
        "Filter by Cricket Analysis Class",
        all_cricket_classes,
        default=all_cricket_classes,
        key="det_class_filter",
    )

    target_frames = [rec] if table_scope == "Selected Frame Only" else det_frames
    rows = []
    for fr in target_frames:
        for d in fr.get("detections", []):
            c_lbl = d.get("cricket_class") or to_cricket_analysis_label(d["class_name"], is_custom_cricket)
            if selected_cricket_classes and c_lbl not in selected_cricket_classes:
                continue
            rows.append(
                {
                    "Frame #": fr.get("source_frame_index", fr["sample_index"]),
                    "Timestamp (s)": fr["timestamp_sec"],
                    "Cricket Analysis Class": c_lbl,
                    "Raw YOLO Class": d["class_name"],
                    "Confidence": d["confidence"],
                    "BBox [x1, y1, x2, y2]": str(d["bbox_xyxy"]),
                    "Verification / Proxy": "COCO proxy (unverified)" if d.get("is_coco_proxy") else "COCO 'person' (role unverified)",
                    "Plausibility": d.get("plausibility_note") or "OK",
                }
            )
    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    else:
        st.info("No detections match the active scope and class filter.")

    # Original vs Annotated Video Comparison
    st.markdown("---")
    st.subheader("Source vs Annotated Summary Video Comparison")
    v_col1, v_col2 = st.columns(2)
    src_path = meta.get("file_path") or (str(active_video_path) if active_video_path else None)
    with v_col1:
        if src_path and Path(src_path).exists():
            if st.button(f"▶ Jump Source Video to t={rec['timestamp_sec']:.1f}s", key="vid_frame_jump_btn"):
                st.session_state["video_frame_jump_sec"] = int(max(0, round(float(rec["timestamp_sec"]))))
            st.video(src_path, start_time=int(st.session_state.get("video_frame_jump_sec") or 0))
        else:
            st.info("Source video file unavailable.")
    with v_col2:
        ann_video = ann.get("annotated_video_path")
        if ann_video and Path(ann_video).exists():
            v_sum = result.get("video_summary", {})
            st.caption(
                f"Preview: {ann.get('annotated_frame_count', 0)} sampled frames @ "
                f"{ann.get('annotated_playback_fps', 2.0):.1f} FPS ({ann.get('annotated_preview_duration_sec', 0.0):.1f}s) "
                f"spanning {v_sum.get('analyzed_start_sec', 0.0):.1f}s–{v_sum.get('analyzed_end_sec', 0.0):.1f}s."
            )
            st.video(ann_video)
        else:
            st.info("Annotated summary video was not generated for this run.")
