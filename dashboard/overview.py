"""Results Dashboard view: KPI summary, detection & tracking charts, visual Analysis Results gallery, and exports."""
from __future__ import annotations

import os
import platform
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


def _fmt_dur(seconds: float) -> str:
    sec = max(0, int(round(float(seconds or 0.0))))
    hrs, rem = divmod(sec, 3600)
    mins, s = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs}h {mins:02d}m {s:02d}s"
    if mins > 0:
        return f"{mins}m {s:02d}s"
    return f"{float(seconds or 0.0):.1f}s"


def render_overview(result: Dict[str, Any] | None, active_video_path: Path | None) -> None:
    st.markdown("## Cricket Video Analysis Dashboard")

    if not isinstance(result, dict) or not result:
        st.info(
            "No processed results are currently loaded. Select or upload a cricket match video in the sidebar, "
            "or choose a saved result under **4. Saved Results Loader**, then click **Run Analysis**."
        )
        if active_video_path and Path(active_video_path).exists():
            st.markdown(f"**Selected input video:** `{Path(active_video_path).name}`")
            st.video(str(active_video_path))
        return

    meta = result.get("video_metadata", {})
    v_sum = result.get("video_summary", {})
    stats = result.get("statistics", {})
    timings = result.get("stage_timings", {})
    warnings = result.get("warnings", [])
    det = result.get("detection", {})
    trk = result.get("tracking", {})
    cricket = result.get("cricket_analytics", {})
    ann = result.get("annotations", {})
    cfg = result.get("config", {})
    model_info = result.get("model_info", {})

    source_dur = float(meta.get("duration_sec", 0.0) or 0.0)
    analyzed_start = float(v_sum.get("analyzed_start_sec", 0.0) or 0.0)
    analyzed_end = float(v_sum.get("analyzed_end_sec", 0.0) or 0.0)
    analyzed_span = float(v_sum.get("analyzed_span_sec", max(0.0, analyzed_end - analyzed_start)) or 0.0)
    coverage_pct = float(v_sum.get("visual_coverage_pct", 0.0) or 0.0)
    class_counts = det.get("class_counts", {})

    # 1. Selected Video & Processing Status Banner
    status_txt = (
        "Loaded cached results"
        if result.get("loaded_from_cache")
        else f"Completed in {timings.get('total_pipeline_sec', 0.0)}s"
    )
    st.success(
        f"**Selected Video:** `{meta.get('filename', 'unknown')}` ({_fmt_dur(source_dur)}, "
        f"{meta.get('resolution', 'n/a')} @ {meta.get('fps', 0.0):.1f} FPS) | **Status:** {status_txt}"
    )

    if source_dur > 0 and coverage_pct < 90.0:
        st.warning(
            f"Partial visual coverage: sampled frames span **{analyzed_start:.1f}s – {analyzed_end:.1f}s** "
            f"({coverage_pct:.1f}% of source {_fmt_dur(source_dur)})."
        )

    # 2. Key Performance Metrics (Strictly Calculated from Real Records; Never Fabricated Accuracy)
    st.subheader("Key Performance Metrics")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Sampled Frames", f"{stats.get('sampled_frames', len(result.get('frames', [])))}")
    k2.metric("Total Object Detections", f"{det.get('total_detections', stats.get('total_detections', 0))}")
    k3.metric(
        "Avg Detection Confidence",
        f"{det.get('mean_confidence', stats.get('mean_detection_confidence', 0.0)):.3f}",
        "Confidence score (NOT accuracy)",
    )
    k4.metric("Number of Detected Classes", f"{len(class_counts)}")
    trk_ids_cnt = trk.get("unique_track_count", stats.get("unique_temporary_tracks", 0))
    k5.metric(
        "Reported Tracking IDs",
        f"{trk_ids_cnt}" if trk.get("status") == "ok" else "N/A",
        "Temporary IDs (NOT unique players)",
    )
    st.caption(
        "Honesty Note: Average confidence is the model softmax score, not Precision/Recall/mAP. "
        "No ground-truth annotations are loaded, so classification/tracking accuracy metrics are not reported."
    )

    # Compact Match Context & Result Scorecard Summary
    from src.cricket.match_result import analyze_match_scorecard_and_result

    match_sc = cricket.get("match_result_scorecard")
    if not match_sc:
        prev_dir = result.get("workspace", {}).get("previews_dir")
        match_sc = analyze_match_scorecard_and_result(
            video_metadata=meta,
            transcription=result.get("audio", {}).get("transcription"),
            frames_manifest=result.get("frames"),
            previews_dir=Path(prev_dir) if isinstance(prev_dir, str) else None,
        )
        cricket["match_result_scorecard"] = match_sc
    teams_str = " vs ".join(match_sc.get("teams_identified", [])[:2]) or "Unidentified from title/speech"
    st.info(
        f"**Match Scorecard & Outcome Summary ({teams_str}):** {match_sc.get('winner_summary', '')} "
        f"(Score cues: {len(match_sc.get('score_progression_cues', []))} | Winner cues: {len(match_sc.get('winner_result_cues', []))} — see **Cricket & Match Result** tab for broadcast scoreboard crops)."
    )

    with st.expander("All Processed Matches Scorecard & Results Summary", expanded=False):
        from config.settings import get_settings
        from src.cricket.match_result import summarize_all_processed_matches

        all_match_rows = summarize_all_processed_matches(get_settings().processed_dir)
        if all_match_rows:
            st.dataframe(pd.DataFrame(all_match_rows), width="stretch", hide_index=True)

    # Interactive Players List & Scorecard Search inside Results Dashboard
    from src.cricket.match_result import aggregate_all_players_across_matches, build_player_scorecards

    player_cards = match_sc.get("player_scorecards") or build_player_scorecards(
        video_metadata=meta,
        transcription=result.get("audio", {}).get("transcription"),
        official_scorecard=match_sc.get("official_scorecard"),
    )
    match_sc["player_scorecards"] = player_cards

    st.markdown("---")
    st.subheader("Players List, Scorecards & Player Search")
    ov_p1, ov_p2 = st.columns([1.5, 1.5])
    ov_player_q = ov_p1.text_input(
        "🔍 Search Player Name (Active Match or Cross-Match)",
        value="",
        placeholder="e.g. Kohli, Rizwan, Buttler, AB de Villiers...",
        key="ov_player_search_input",
    )
    ov_all_scope = ov_p2.checkbox(
        "Show Players Across ALL Processed Matches",
        value=False,
        key="ov_player_all_scope",
    )

    if ov_all_scope:
        from config.settings import get_settings

        all_p = aggregate_all_players_across_matches(get_settings().processed_dir)
        ql = ov_player_q.strip().lower()
        all_p_filt = [r for r in all_p if (not ql) or ql in str(r.get("Player", "")).lower() or ql in str(r.get("Match Video", "")).lower()]
        if all_p_filt:
            st.dataframe(pd.DataFrame(all_p_filt), width="stretch", hide_index=True)
        else:
            st.info("No player records match that search across saved runs.")
    else:
        ql = ov_player_q.strip().lower()
        filt_cards = [c for c in player_cards if (not ql) or ql in c["player_name"].lower()]
        if filt_cards:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Player": c["player_name"],
                            "Team Cue": c["team_cue"],
                            "Role / Cues": c["role_cues"],
                            "Score / Figure Cues": c["score_figures"],
                            "Mentions": c["commentary_mentions"],
                            "Batting Cues": c["batting_shot_cues"],
                            "Bowling/Wicket Cues": c["bowling_wicket_cues"],
                            "Timestamps": c["timestamps_preview"],
                            "Provenance": c["provenance"],
                        }
                        for c in filt_cards
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("No named player scorecard cues detected in this clip's speech/title. Toggle **Show Players Across ALL Processed Matches** to browse all matches.")

    # 3. Detection Analytics (4 Panels from Actual Records, Cricket Ball / Cricket Bat Mapped)
    from src.vision.object_detector import to_cricket_analysis_label

    is_custom_cricket = bool(det.get("capabilities", {}).get("supports_cricket_specific_classes"))
    cricket_counts: Dict[str, int] = {}
    for k, v in class_counts.items():
        ck = to_cricket_analysis_label(k, is_custom_cricket)
        cricket_counts[ck] = cricket_counts.get(ck, 0) + int(v)

    st.markdown("---")
    st.subheader("Detection Analytics (Cricket Ball, Cricket Bat & Players)")
    det_frames = det.get("frames", [])
    if det_frames:
        row1_l, row1_r = st.columns(2)
        with row1_l:
            if cricket_counts:
                df_dist = pd.DataFrame(
                    [{"Cricket Class": k, "Count": v} for k, v in sorted(cricket_counts.items(), key=lambda kv: kv[1], reverse=True)]
                )
                fig_dist = px.bar(
                    df_dist,
                    x="Cricket Class",
                    y="Count",
                    color="Cricket Class",
                    text="Count",
                    template="plotly_dark",
                    title="A. Detection Distribution (Cricket Ball & Bat Mapped from COCO Proxies)",
                )
                fig_dist.update_layout(paper_bgcolor="#111827", plot_bgcolor="#0B1120", showlegend=False)
                st.plotly_chart(fig_dist, width="stretch")
            else:
                st.info("No detections above confidence threshold across sampled frames.")
        with row1_r:
            conf_rows = [
                {"Confidence": d["confidence"], "Cricket Class": d.get("cricket_class") or to_cricket_analysis_label(d["class_name"], is_custom_cricket)}
                for fr in det_frames
                for d in fr.get("detections", [])
            ]
            if conf_rows:
                fig_conf = px.histogram(
                    pd.DataFrame(conf_rows),
                    x="Confidence",
                    color="Cricket Class",
                    nbins=15,
                    template="plotly_dark",
                    title="B. Detection Confidence Analysis (Not Model Accuracy)",
                )
                fig_conf.update_layout(paper_bgcolor="#111827", plot_bgcolor="#0B1120")
                st.plotly_chart(fig_conf, width="stretch")
            else:
                st.info("No detection confidence scores to plot.")

        row2_l, row2_r = st.columns(2)
        with row2_l:
            df_fw = pd.DataFrame(
                [
                    {
                        "Timestamp (s)": fr["timestamp_sec"],
                        "Total Detections": fr.get("detection_count", 0),
                        "Players / Person Detections": fr.get("person_count", 0),
                    }
                    for fr in det_frames
                ]
            )
            fig_fw = px.line(
                df_fw,
                x="Timestamp (s)",
                y=["Total Detections", "Players / Person Detections"],
                markers=True,
                template="plotly_dark",
                title="C. Frame-Wise Detections Over Match Timeline",
            )
            fig_fw.update_layout(paper_bgcolor="#111827", plot_bgcolor="#0B1120")
            st.plotly_chart(fig_fw, width="stretch")

        with row2_r:
            st.markdown("**D. Cricket Analysis Object Breakdown**")
            cls_summary = []
            for cls_name in sorted(class_counts.keys()):
                cls_confs = [
                    float(d["confidence"])
                    for fr in det_frames
                    for d in fr.get("detections", [])
                    if d["class_name"] == cls_name
                ]
                cls_summary.append(
                    {
                        "Cricket Analysis Label": to_cricket_analysis_label(cls_name, is_custom_cricket),
                        "Raw YOLO Class": cls_name,
                        "Total Detections": len(cls_confs),
                        "Mean Conf": round(float(np.mean(cls_confs)), 3) if cls_confs else 0.0,
                        "Max Conf": round(float(np.max(cls_confs)), 3) if cls_confs else 0.0,
                        "Status": "Verified" if is_custom_cricket else ("COCO Proxy (Unverified)" if cls_name != "person" else "COCO Class (Role Unverified)"),
                    }
                )
            if cls_summary:
                st.dataframe(pd.DataFrame(cls_summary), width="stretch", hide_index=True)
            else:
                st.info("Zero object detections recorded.")
    else:
        st.info("Detection was skipped or produced zero frame records.")

    # 4. Player Tracking Analytics
    st.markdown("---")
    st.subheader("Player Tracking Analytics")
    if trk.get("status") == "ok" and trk.get("track_summaries"):
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Reported Track IDs", trk.get("unique_track_count", 0))
        t2.metric("Valid Tracks (>=3 obs)", trk.get("valid_track_count", 0))
        t3.metric("Short/1-Frame IDs", trk.get("short_or_single_frame_track_count", 0))
        t4.metric("Avg Track Duration", f"{trk.get('avg_track_duration_sec', 0.0):.2f}s")

        st.info(
            trk.get(
                "identity_disclaimer",
                "Tracking IDs are temporary anonymous identifiers and do NOT represent verified real player identities.",
            )
        )

        trk_l, trk_r = st.columns(2)
        with trk_l:
            summaries = trk.get("track_summaries", [])
            df_trk = pd.DataFrame(
                [
                    {
                        "Track ID": s.get("label", f"Track #{s['track_id']}"),
                        "Observations": s["frames_tracked"],
                        "Duration (s)": s["duration_sec"],
                        "Avg Conf": s["avg_confidence"],
                        "Displacement (px)": s["total_displacement_px"],
                    }
                    for s in summaries[:20]
                ]
            )
            st.dataframe(df_trk, width="stretch", hide_index=True)
        with trk_r:
            trajs = trk.get("trajectories", {})
            top_ids = [str(s["track_id"]) for s in (trk.get("valid_track_summaries") or summaries)[:8]]
            fig_tj = go.Figure()
            for tid in top_ids:
                pts = trajs.get(tid, [])
                if len(pts) >= 2:
                    fig_tj.add_trace(
                        go.Scatter(
                            x=[p["norm_xy"][0] for p in pts],
                            y=[p["norm_xy"][1] for p in pts],
                            mode="lines+markers",
                            name=f"ID #{tid}",
                        )
                    )
            if fig_tj.data:
                fig_tj.update_yaxes(autorange="reversed", range=[0, 1], title="Norm Y")
                fig_tj.update_xaxes(range=[0, 1], title="Norm X")
                fig_tj.update_layout(
                    template="plotly_dark",
                    title="Player Trajectory Coordinates (Normalized Frame Space)",
                    paper_bgcolor="#111827",
                    plot_bgcolor="#0B1120",
                    height=330,
                )
                st.plotly_chart(fig_tj, width="stretch")
            else:
                st.info("No continuous multi-frame trajectory coordinates under current sampling rate.")
    else:
        st.info("Tracking data is unavailable or skipped for this run.")

    # 5. Visual Results Gallery ("Analysis Results")
    st.markdown("---")
    st.subheader("Analysis Results")
    ann_frames = ann.get("annotated_frames", [])
    hm_path = cricket.get("field_heatmap", {}).get("heatmap_image_path")
    grid_path = v_sum.get("preview_grid_path")

    if ann_frames:
        pick_idx = st.slider(
            "Select Annotated Detection & Tracking Frame",
            0,
            len(ann_frames) - 1,
            0,
            key="res_dash_ann_slider",
        )
        chosen_ann = ann_frames[pick_idx]
    else:
        chosen_ann = None

    g1, g2 = st.columns(2)
    with g1:
        if chosen_ann and Path(chosen_ann["path"]).exists():
            st.image(
                chosen_ann["path"],
                caption=f"Actual Annotated Detection & Tracking Frame (#{chosen_ann['sample_index']}, t={chosen_ann['timestamp_sec']:.2f}s)",
                width="stretch",
            )
        else:
            st.info("No annotated detection/tracking frame images generated for this run.")
    with g2:
        if hm_path and Path(hm_path).exists():
            st.image(hm_path, caption="Actual Spatial Field Occupancy Heatmap (Image Coordinates)", width="stretch")
        elif grid_path and Path(grid_path).exists():
            st.image(grid_path, caption="Sampled Match Contact Sheet Grid", width="stretch")
        else:
            st.info("Heatmap image unavailable for this run.")

    if hm_path and Path(hm_path).exists() and grid_path and Path(grid_path).exists():
        st.image(grid_path, caption="Sampled Match Timeline Preview Grid (Actual Extracted Frames)", width="stretch")

    # 6. Processing Information (Collapsible)
    with st.expander("Processing Information, Hardware Profile & Warnings", expanded=False):
        p_col1, p_col2 = st.columns(2)
        with p_col1:
            info_rows = [
                ("Input Filename", meta.get("filename")),
                ("Duration", _fmt_dur(source_dur)),
                ("Resolution / FPS", f"{meta.get('resolution', 'n/a')} @ {meta.get('fps', 0.0):.2f} FPS"),
                ("Sampled Frames", f"{stats.get('sampled_frames', 0)} ({v_sum.get('sampling_mode', 'uniform')})"),
                ("Analyzed Span", f"{analyzed_start:.1f}s – {analyzed_end:.1f}s ({coverage_pct:.1f}%)"),
                ("YOLO Model / Conf", f"{model_info.get('yolo_model', cfg.get('yolo_model_name'))} @ conf>={cfg.get('confidence_threshold')}"),
                ("Device & Runtime", f"{str(cfg.get('device', 'cpu')).upper()} ({os.cpu_count() or 1} CPUs, Python {platform.python_version()})"),
                ("Processing Time", f"{timings.get('total_pipeline_sec', 0.0)}s ({status_txt})"),
            ]
            st.table({"Property": [r[0] for r in info_rows], "Value": [str(r[1]) for r in info_rows]})
        with p_col2:
            if warnings:
                st.markdown("**Warnings & Notices:**")
                for w in warnings:
                    st.warning(w)
            st.markdown("**System Limitations:**")
            for lim in result.get("limitations", []):
                st.markdown(f"- {lim}")

    # 7. Export & Reporting (Functional Downloads Only)
    st.markdown("---")
    st.subheader("Quick Report & CSV Exports")
    rp = result.get("report_paths", {})
    vid_id = result.get("video_id", "match")
    export_specs = [
        ("Detection Results CSV", rp.get("detection_csv_report_path") or det.get("detections_csv_path"), f"{vid_id}_detections.csv", "text/csv"),
        ("Detection Summary CSV", rp.get("summary_csv_report_path"), f"{vid_id}_summary.csv", "text/csv"),
        ("Tracking CSV", rp.get("tracking_csv_report_path") or trk.get("tracking_csv_path"), f"{vid_id}_tracks.csv", "text/csv"),
        ("Analysis Report (HTML)", rp.get("html_report_path"), f"{vid_id}_report.html", "text/html"),
        ("Analysis Report (PDF)", rp.get("pdf_report_path"), f"{vid_id}_report.pdf", "application/pdf"),
    ]
    avail = [(lbl, Path(p), fn, mime) for (lbl, p, fn, mime) in export_specs if p and Path(p).exists()]
    if avail:
        e_cols = st.columns(len(avail))
        for col, (lbl, fp, fn, mime) in zip(e_cols, avail):
            col.download_button(lbl, data=fp.read_bytes(), file_name=fn, mime=mime, width="stretch", key=f"ov_dl_{fn}")
    else:
        st.info("No generated export files found for this result yet.")
