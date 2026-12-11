"""Player Tracking dashboard view: temporary IDs, trajectories, and movement summaries."""
from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


def render_tracking(result: Dict[str, Any] | None) -> None:
    st.markdown("## Player Tracking & Movement Trajectories")

    if result is None:
        st.info("Run the analysis pipeline first to inspect player tracking IDs and trajectories.")
        return

    trk = result.get("tracking", {})
    if trk.get("status") not in {"ok"}:
        st.warning(f"Tracking unavailable or skipped (status: {trk.get('status')}).")
        return

    st.caption(trk.get("identity_disclaimer", "Temporary visual track IDs only."))
    if trk.get("continuity_supported") is False and trk.get("continuity_note"):
        st.warning(trk["continuity_note"])
    if trk.get("tracking_limitations"):
        st.info(trk["tracking_limitations"])

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Continuity Mode", "Continuous" if trk.get("continuity_supported", True) else "Sparse Snapshots")
    k2.metric("Valid Tracks (>=3 obs)", trk.get("valid_track_count", trk.get("unique_track_count", 0)))
    k3.metric("Short/1-Frame Tracks", trk.get("short_or_single_frame_track_count", 0))
    k4.metric("Avg Track Duration", f"{trk.get('avg_track_duration_sec', 0.0):.2f}s")
    k5.metric("Camera Cuts Detected", trk.get("camera_cuts_detected", 0))

    # Active tracks over time
    frames = trk.get("frames", [])
    if frames:
        df_active = pd.DataFrame(
            [{"Timestamp (s)": f["timestamp_sec"], "Active Tracks": f["active_tracks"]} for f in frames]
        )
        fig_cnt = px.area(
            df_active,
            x="Timestamp (s)",
            y="Active Tracks",
            template="plotly_dark",
            title="Tracked Players Over Match Timeline",
        )
        fig_cnt.update_layout(paper_bgcolor="#111827", plot_bgcolor="#0B1120")
        st.plotly_chart(fig_cnt, width="stretch")

    # Trajectory scatter/path plot in normalized frame coordinates
    trajectories = trk.get("trajectories", {})
    all_summaries = trk.get("track_summaries", [])
    valid_summaries = trk.get("valid_track_summaries") or [s for s in all_summaries if not s.get("is_short_track")]

    show_short = st.checkbox("Include short/single-frame tracks (<3 observations)", value=False, key="show_short_tracks")
    summaries = all_summaries if show_short else valid_summaries

    if trajectories and summaries:
        top_ids = [str(s["track_id"]) for s in summaries[:12]]
        fig_traj = go.Figure()
        for tid in top_ids:
            pts = trajectories.get(tid, [])
            if not pts:
                continue
            fig_traj.add_trace(
                go.Scatter(
                    x=[p["norm_xy"][0] for p in pts],
                    y=[p["norm_xy"][1] for p in pts],
                    mode="lines+markers",
                    name=f"Track #{tid}",
                    text=[f"t={p['timestamp_sec']}s" for p in pts],
                )
            )
        fig_traj.update_yaxes(autorange="reversed", range=[0, 1], title="Normalized Frame Y")
        fig_traj.update_xaxes(range=[0, 1], title="Normalized Frame X")
        fig_traj.update_layout(
            template="plotly_dark",
            title="Top Multi-Frame Temporary Track Trajectories (Normalized Image Space)",
            paper_bgcolor="#111827",
            plot_bgcolor="#0B1120",
            height=440,
        )
        st.plotly_chart(fig_traj, width="stretch")
    else:
        st.info("No multi-frame tracks met the minimum continuity threshold (>=3 consecutive observations). Use Detailed Analysis (consecutive frames) for continuous player tracking.")

    # Individual Trajectory Inspector
    if summaries:
        st.markdown("---")
        st.subheader("Individual Trajectory & Speed Inspector")
        track_options = [f"Track #{s['track_id']} ({s['frames_tracked']} obs, {s['duration_sec']:.2f}s)" for s in summaries[:40]]
        chosen_lbl = st.selectbox("Select Temporary Track ID", track_options, key="indiv_track_select")
        chosen_tid = str(summaries[track_options.index(chosen_lbl)]["track_id"])
        pts = trajectories.get(chosen_tid, [])
        if pts:
            col_p, col_t = st.columns([1.2, 1.0])
            with col_p:
                fig_ind = go.Figure(
                    go.Scatter(
                        x=[p["norm_xy"][0] for p in pts],
                        y=[p["norm_xy"][1] for p in pts],
                        mode="lines+markers+text",
                        text=[f"{p['timestamp_sec']:.1f}s" for p in pts],
                        textposition="top center",
                        marker=dict(size=9, color="#38BDF8"),
                        line=dict(color="#22C55E", width=2),
                    )
                )
                fig_ind.update_yaxes(autorange="reversed", range=[0, 1], title="Norm Y")
                fig_ind.update_xaxes(range=[0, 1], title="Norm X")
                fig_ind.update_layout(
                    template="plotly_dark",
                    title=f"Track #{chosen_tid} Image-Space Path",
                    paper_bgcolor="#111827",
                    plot_bgcolor="#0B1120",
                    height=340,
                )
                st.plotly_chart(fig_ind, width="stretch")
            with col_t:
                st.dataframe(pd.DataFrame(pts), width="stretch", hide_index=True)

    # Frame-by-Frame Track Inspector
    if frames:
        st.markdown("---")
        st.subheader("Frame-by-Frame Track Inspector")
        ann_frames = {f["sample_index"]: f["path"] for f in result.get("annotations", {}).get("annotated_frames", [])}
        f_idx = st.slider("Inspect Frame Tracks", 0, len(frames) - 1, 0, key="trk_frame_slider")
        fr = frames[f_idx]
        c_img, c_tbl = st.columns([1.1, 1.0])
        with c_img:
            from pathlib import Path
            img_p = ann_frames.get(fr["sample_index"]) or fr.get("frame_path")
            if img_p and Path(img_p).exists():
                cut_note = " [CAMERA CUT]" if fr.get("camera_cut_detected") else ""
                st.image(img_p, caption=f"Frame #{fr['sample_index']} (t={fr['timestamp_sec']:.2f}s){cut_note}", width="stretch")
        with c_tbl:
            if fr.get("tracks"):
                st.dataframe(pd.DataFrame(fr["tracks"]), width="stretch", hide_index=True)
            else:
                st.info("No active tracks in this frame.")

    st.subheader("Player Track Search & Scorecards (Temporary IDs)")
    trk_search = st.text_input(
        "🔍 Search Temporary Track ID (e.g. '3' or 'Track #3')",
        value="",
        key="trk_search_query",
    )
    filtered_summaries = summaries
    if trk_search.strip():
        q = trk_search.strip().lower().replace("track", "").replace("#", "").strip()
        filtered_summaries = [
            s for s in summaries
            if q in str(s.get("track_id", "")).lower() or q in str(s.get("label", "")).lower()
        ]
    if filtered_summaries:
        df_sum = pd.DataFrame(filtered_summaries)
        st.dataframe(df_sum, width="stretch", hide_index=True)
    else:
        st.info("No tracks match the active filter or search query.")
