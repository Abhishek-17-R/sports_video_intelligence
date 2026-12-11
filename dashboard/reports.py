"""Reports & Export dashboard view supporting all 9 structured exports."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd
import streamlit as st


def render_reports(result: Dict[str, Any] | None) -> None:
    st.markdown("## Automated Analysis Reports & Exports")

    if result is None:
        st.info("Run the analysis pipeline first to generate JSON, HTML, PDF, CSV, and TXT reports.")
        return

    report_paths = result.get("report_paths", {})
    vid_id = result.get("video_id", "match")

    json_p = report_paths.get("json_report_path")
    html_p = report_paths.get("html_report_path")
    pdf_p = report_paths.get("pdf_report_path")
    ev_csv_p = report_paths.get("events_csv_report_path")
    sum_csv_p = report_paths.get("summary_csv_report_path")
    det_csv_p = report_paths.get("detection_csv_report_path") or result.get("detection", {}).get("detections_csv_path")
    trk_csv_p = report_paths.get("tracking_csv_report_path") or result.get("tracking", {}).get("tracking_csv_path")
    tr_txt_p = report_paths.get("transcript_txt_report_path")
    tr_csv_p = report_paths.get("transcript_csv_report_path")
    tr_json_p = report_paths.get("transcript_json_report_path")

    st.subheader("1. Core Structured Reports (PDF / HTML / JSON)")
    d1, d2, d3 = st.columns(3)
    with d1:
        if pdf_p and Path(pdf_p).exists():
            st.download_button("Download PDF Report", data=Path(pdf_p).read_bytes(), file_name=f"{vid_id}_report.pdf", mime="application/pdf", width="stretch")
        else:
            st.info("PDF report unavailable.")
    with d2:
        if html_p and Path(html_p).exists():
            st.download_button("Download HTML Report", data=Path(html_p).read_bytes(), file_name=f"{vid_id}_report.html", mime="text/html", width="stretch")
    with d3:
        if json_p and Path(json_p).exists():
            st.download_button("Download Full JSON Report", data=Path(json_p).read_bytes(), file_name=f"{vid_id}_report.json", mime="application/json", width="stretch")

    st.subheader("2. Vision & Event Tabular Exports (CSV)")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        if det_csv_p and Path(det_csv_p).exists():
            st.download_button("Detection CSV", data=Path(det_csv_p).read_bytes(), file_name=f"{vid_id}_detections.csv", mime="text/csv", width="stretch")
        else:
            st.caption("Detection CSV unavailable.")
    with c2:
        if trk_csv_p and Path(trk_csv_p).exists():
            st.download_button("Tracking CSV", data=Path(trk_csv_p).read_bytes(), file_name=f"{vid_id}_tracks.csv", mime="text/csv", width="stretch")
        else:
            st.caption("Tracking CSV unavailable.")
    with c3:
        if ev_csv_p and Path(ev_csv_p).exists():
            st.download_button("Event CSV", data=Path(ev_csv_p).read_bytes(), file_name=f"{vid_id}_events.csv", mime="text/csv", width="stretch")
    with c4:
        if sum_csv_p and Path(sum_csv_p).exists():
            st.download_button("Summary Metrics CSV", data=Path(sum_csv_p).read_bytes(), file_name=f"{vid_id}_summary.csv", mime="text/csv", width="stretch")

    st.subheader("3. Commentary Transcript Exports (TXT / CSV / JSON)")
    t1, t2, t3 = st.columns(3)
    with t1:
        if tr_txt_p and Path(tr_txt_p).exists():
            st.download_button("Transcript TXT", data=Path(tr_txt_p).read_bytes(), file_name=f"{vid_id}_transcript.txt", mime="text/plain", width="stretch")
        else:
            st.caption("Transcript TXT not generated (transcription skipped or empty).")
    with t2:
        if tr_csv_p and Path(tr_csv_p).exists():
            st.download_button("Transcript CSV", data=Path(tr_csv_p).read_bytes(), file_name=f"{vid_id}_transcript.csv", mime="text/csv", width="stretch")
        else:
            st.caption("Transcript CSV unavailable.")
    with t3:
        if tr_json_p and Path(tr_json_p).exists():
            st.download_button("Transcript JSON", data=Path(tr_json_p).read_bytes(), file_name=f"{vid_id}_transcript.json", mime="application/json", width="stretch")
        else:
            st.caption("Transcript JSON unavailable.")

    st.markdown("---")
    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Combined Statistics Summary")
        stats = result.get("statistics", {})
        st.dataframe(pd.DataFrame([{"Metric": k, "Value": str(v)} for k, v in stats.items()]), width="stretch", hide_index=True)

    with c_right:
        st.subheader("Stage Execution Timings")
        timings = result.get("stage_timings", {})
        st.dataframe(pd.DataFrame([{"Stage": k, "Duration (s)": v} for k, v in timings.items()]), width="stretch", hide_index=True)

    st.subheader("Evaluation Metrics & Model Configuration Status")
    st.info(
        "Ground-Truth Evaluation Status: **No external GT annotations loaded** — Precision, Recall, F1, mAP, IDF1/MOTA, "
        "and WER are never fabricated for real match videos unless reference annotations are supplied."
    )
    st.subheader("System Limitations & Model Notes")
    for lim in result.get("limitations", []):
        st.markdown(f"- {lim}")
