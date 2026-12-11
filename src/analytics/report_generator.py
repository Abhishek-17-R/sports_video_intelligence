"""Automated JSON, HTML, and PDF report generation for cricket video analysis."""
from __future__ import annotations

import html
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from src.utils.file_manager import save_json
from src.utils.logging_config import get_logger

logger = get_logger("analytics.report_generator")


def _build_html_report(result: Dict[str, Any]) -> str:
    meta = result.get("video_metadata", {})
    stats = result.get("statistics", {})
    cfg = result.get("config", {})
    det = result.get("detection", {})
    trk = result.get("tracking", {})
    cricket = result.get("cricket_analytics", {})
    trans = result.get("audio", {}).get("transcription", {})
    events = cricket.get("event_timeline", {}).get("events", [])
    timings = result.get("stage_timings", {})
    limitations = result.get("limitations", [])
    warnings = result.get("warnings", [])

    def esc(val: Any) -> str:
        return html.escape(str(val))

    kpi_rows = "".join(
        f"<tr><td>{esc(k)}</td><td><strong>{esc(v)}</strong></td></tr>"
        for k, v in stats.items()
    )
    timing_rows = "".join(
        f"<tr><td>{esc(k)}</td><td>{esc(v)} s</td></tr>"
        for k, v in timings.items()
    )
    track_rows = "".join(
        f"<tr><td>#{esc(t['track_id'])}</td><td>{esc(t['frames_tracked'])}</td>"
        f"<td>{esc(t['duration_sec'])}s</td><td>{esc(t['avg_confidence'])}</td>"
        f"<td>{esc(t['total_displacement_px'])} px</td></tr>"
        for t in trk.get("track_summaries", [])[:15]
    )
    event_rows = "".join(
        f"<tr><td>{esc(e.get('start_sec', e['timestamp_sec']))}s–{esc(e.get('end_sec', e['timestamp_sec']))}s</td>"
        f"<td>{esc(e.get('event_name', e['event_type']))}</td><td>{esc(e.get('verification_status', 'Experimental'))}</td>"
        f"<td>{esc(e['confidence'])}</td><td>{esc(e.get('video_evidence', ''))}</td>"
        f"<td>{esc(e.get('audio_evidence', ''))}</td><td>{esc(e.get('original_commentary', ''))}</td>"
        f"<td>{esc(e.get('ai_interpretation', ''))}</td><td>{esc(e.get('decision_explanation', e.get('details', '')))}</td></tr>"
        for e in events[:30]
    )
    transcript_rows = "".join(
        f"<tr><td>{esc(s['start_sec'])}s - {esc(s['end_sec'])}s</td><td>{esc(s['text'])}</td></tr>"
        for s in trans.get("segments", [])[:40]
    )
    limitation_items = "".join(f"<li>{esc(item)}</li>" for item in limitations)
    warning_items = "".join(f"<li>{esc(w)}</li>" for w in warnings) or "<li>None</li>"
    ppi = cricket.get("player_analytics", {}).get("player_performance_insights", {})
    bat_sum = ppi.get("batting_activity_summary", {})
    fld_sum = ppi.get("fielding_activity_summary", {})
    msc = cricket.get("match_result_scorecard", {})

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Cricket Video Intelligence Report - {esc(meta.get('filename', 'Video'))}</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; background: #0B1120; color: #E2E8F0; margin: 0; padding: 28px; }}
  .container {{ max-width: 1100px; margin: 0 auto; }}
  h1, h2 {{ color: #38BDF8; border-bottom: 1px solid #1E293B; padding-bottom: 6px; }}
  .card {{ background: #111827; border: 1px solid #1E293B; border-radius: 10px; padding: 18px; margin-bottom: 20px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 14px; }}
  th, td {{ border-bottom: 1px solid #1E293B; padding: 8px 10px; text-align: left; }}
  th {{ color: #94A3B8; text-transform: uppercase; font-size: 12px; }}
  .badge {{ display: inline-block; padding: 3px 8px; border-radius: 6px; background: #1E293B; color: #38BDF8; font-size: 12px; }}
  .warn {{ color: #FBBF24; }}
</style>
</head>
<body>
<div class="container">
  <h1>AI Sports Video Intelligence Report (Cricket)</h1>
  <p>Generated: {esc(datetime.now().strftime('%Y-%m-%d %H:%M:%S'))} | Video ID: <span class="badge">{esc(result.get('video_id'))}</span></p>

  <div class="card">
    <h2>1. Input Video, Model Stack &amp; Analysis Settings</h2>
    <table>{kpi_rows}</table>
    <p><small>Models: YOLO `{esc(result.get('model_info', {}).get('yolo_model', 'n/a'))}` | Tracker `{esc(trk.get('tracker_backend', 'n/a'))}` | Whisper `{esc(cfg.get('whisper_model_size', 'base'))}` | AST AudioSet `{esc(result.get('audio', {}).get('analysis', {}).get('ast_model_name') or 'n/a')}` | CLIP Search: Future Work</small></p>
    <p><small>Sampling Mode: {esc(cfg.get('sampling_mode', 'uniform'))} | Window: {esc(cfg.get('start_sec', 0.0))}s–{esc(cfg.get('end_sec') or meta.get('duration_sec', 'end'))}s | Sample FPS: {esc(cfg.get('sample_fps'))} | Width: {esc(cfg.get('processing_width'))}px | Confidence Threshold: {esc(cfg.get('confidence_threshold'))} | Small-Object Tiling: {esc(cfg.get('enable_small_object_tiling', False))} | Device: {esc(cfg.get('device'))}</small></p>
  </div>

  <div class="card">
    <h2>2. Object Detection &amp; Temporary Player Tracking</h2>
    <p>Detection Class Counts: {esc(det.get('class_counts', {}))} | Tracker Backend: <span class="badge">{esc(trk.get('tracker_backend', 'n/a'))}</span></p>
    <table>
      <thead><tr><th>Track ID</th><th>Frames</th><th>Duration</th><th>Avg Conf</th><th>Displacement</th></tr></thead>
      <tbody>{track_rows or '<tr><td colspan="5">No player tracks recorded.</td></tr>'}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>3. Unified Multimodal Candidate Event Timeline &amp; Evidence</h2>
    <table>
      <thead><tr><th>Window</th><th>Event</th><th>Status</th><th>Conf</th><th>Video Evidence</th><th>Audio Evidence</th><th>Original Speech</th><th>AI Interpretation</th><th>Decision Explanation</th></tr></thead>
      <tbody>{event_rows or '<tr><td colspan="9">No candidate events recorded.</td></tr>'}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>4. Commentary Transcription ({esc(trans.get('status', 'skipped'))})</h2>
    <table>
      <thead><tr><th>Window</th><th>Transcript</th></tr></thead>
      <tbody>{transcript_rows or '<tr><td colspan="2">No transcript segments available.</td></tr>'}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>5. Player Performance Insights &amp; Match Result Cues</h2>
    <p>{esc(ppi.get('identity_policy', 'Track IDs are temporary anonymous IDs; no official player statistics invented.'))}</p>
    <p><strong>Batting Action Candidates:</strong> {esc(bat_sum.get('batting_action_candidates_count', 0))} |
       <strong>Central Pitch Valid Tracks:</strong> {esc(bat_sum.get('central_pitch_valid_tracks', 0))} |
       <strong>Fielding Candidates:</strong> {esc(fld_sum.get('fielding_action_candidates_count', 0))} |
       <strong>Verified Player Statistics:</strong> Unavailable (no GT identity/match data)</p>
    <p><strong>Teams Identified:</strong> {esc(', '.join(msc.get('teams_identified', [])) or 'n/a')} |
       <strong>Result Summary:</strong> {esc(msc.get('winner_summary', 'Not determined from analyzed clip.'))}</p>
  </div>

  <div class="card">
    <h2>6. Processing Timings &amp; Warnings</h2>
    <table>{timing_rows}</table>
    <p><strong>Model Evaluation Metrics:</strong> Ground-truth annotations not supplied (Precision/Recall/mAP/IDF1/WER not fabricated).</p>
    <h3 class="warn">Warnings</h3>
    <ul>{warning_items}</ul>
  </div>

  <div class="card">
    <h2>7. Limitations &amp; Responsible Interpretation</h2>
    <ul>{limitation_items}</ul>
  </div>
</div>
</body>
</html>
"""


def _build_pdf_report(result: Dict[str, Any], pdf_path: Path) -> Optional[Path]:
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    except ImportError:
        logger.warning("reportlab not installed; skipping PDF report generation.")
        return None

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()
    story: List[Any] = []

    meta = result.get("video_metadata", {})
    stats = result.get("statistics", {})
    timings = result.get("stage_timings", {})
    trk = result.get("tracking", {})
    trans = result.get("audio", {}).get("transcription", {})
    cricket = result.get("cricket_analytics", {})

    story.append(Paragraph("AI-Based Sports Video Intelligence Report (Cricket)", styles["Title"]))
    cfg = result.get("config", {})
    m_info = result.get("model_info", {})
    story.append(
        Paragraph(
            f"Video: {meta.get('filename', 'unknown')} | Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | "
            f"YOLO: {m_info.get('yolo_model', 'n/a')} | Tracker: {trk.get('tracker_backend', 'n/a')} | "
            f"Whisper: {cfg.get('whisper_model_size', 'base')} | Sampling: {cfg.get('sampling_mode', 'uniform')} "
            f"({cfg.get('start_sec', 0.0)}s-{cfg.get('end_sec') or 'end'})",
            styles["Normal"],
        )
    )
    story.append(Spacer(1, 12))

    # Summary KPI table
    story.append(Paragraph("1. Summary Statistics & Evaluation Status", styles["Heading2"]))
    kpi_data = [["Metric", "Value"]] + [[str(k), str(v)] for k, v in stats.items()]
    tbl = Table(kpi_data, colWidths=[230, 270])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ]
        )
    )
    story.append(tbl)
    story.append(Spacer(1, 12))

    # Unified Multimodal Event Evidence table
    events = cricket.get("event_timeline", {}).get("events", [])
    if events:
        story.append(Paragraph("1b. Unified Multimodal Event Evidence", styles["Heading2"]))
        ev_rows = [["Window (s)", "Event", "Status", "Conf", "Decision Explanation"]]
        for ev in events[:15]:
            ev_rows.append(
                [
                    f"{ev.get('start_sec', ev.get('timestamp_sec'))}-{ev.get('end_sec', ev.get('timestamp_sec'))}",
                    str(ev.get("event_name", ev.get("event_type")))[:26],
                    str(ev.get("verification_status", "Experimental")),
                    str(ev.get("confidence", "")),
                    str(ev.get("decision_explanation", ev.get("details", "")))[:65],
                ]
            )
        etbl = Table(ev_rows, colWidths=[65, 110, 65, 35, 225])
        etbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ]
            )
        )
        story.append(etbl)
        story.append(Spacer(1, 12))

    # Visuals (Heatmap & Waveform) if generated
    heatmap_img = cricket.get("field_heatmap", {}).get("heatmap_image_path")
    if heatmap_img and Path(heatmap_img).exists():
        story.append(Paragraph("2. Spatial Field Presence Heatmap", styles["Heading2"]))
        story.append(RLImage(heatmap_img, width=460, height=255))
        story.append(Spacer(1, 10))

    waveform_img = result.get("audio", {}).get("analysis", {}).get("waveform_image_path")
    if waveform_img and Path(waveform_img).exists():
        story.append(Paragraph("3. Audio Waveform & Energy Envelope", styles["Heading2"]))
        story.append(RLImage(waveform_img, width=460, height=195))
        story.append(Spacer(1, 10))

    # Top tracks
    story.append(Paragraph("4. Top Temporary Player Tracks", styles["Heading2"]))
    track_rows = [["Track ID", "Frames", "Duration (s)", "Avg Conf", "Displacement (px)"]]
    for tr in trk.get("track_summaries", [])[:10]:
        track_rows.append(
            [f"#{tr['track_id']}", tr["frames_tracked"], tr["duration_sec"], tr["avg_confidence"], tr["total_displacement_px"]]
        )
    if len(track_rows) == 1:
        track_rows.append(["None", "-", "-", "-", "-"])
    ttbl = Table(track_rows, colWidths=[80, 75, 95, 95, 155])
    ttbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ]
        )
    )
    story.append(ttbl)
    story.append(Spacer(1, 12))

    # Transcript excerpt
    story.append(Paragraph("5. Commentary Transcript Excerpt", styles["Heading2"]))
    full_text = (trans.get("full_text") or "").strip()
    if full_text:
        story.append(Paragraph(html.escape(full_text[:1800]), styles["Normal"]))
    else:
        story.append(Paragraph(f"Transcript unavailable ({trans.get('status', 'skipped')}).", styles["Normal"]))
    story.append(Spacer(1, 12))

    # Player Performance Insights (Anonymous Tracks)
    ppi = cricket.get("player_analytics", {}).get("player_performance_insights", {})
    bat_sum = ppi.get("batting_activity_summary", {})
    fld_sum = ppi.get("fielding_activity_summary", {})
    msc = cricket.get("match_result_scorecard", {})
    story.append(Paragraph("6. Player Performance Insights (Anonymous Track Activity)", styles["Heading2"]))
    story.append(Paragraph(html.escape(ppi.get("identity_policy", "Track IDs are temporary anonymous IDs only.")), styles["Normal"]))
    story.append(
        Paragraph(
            f"Batting Candidates: {bat_sum.get('batting_action_candidates_count', 0)} | "
            f"Central Pitch Valid Tracks: {bat_sum.get('central_pitch_valid_tracks', 0)} | "
            f"Fielding Candidates: {fld_sum.get('fielding_action_candidates_count', 0)} | "
            "Verified Official Player Stats: Unavailable (no GT match link).",
            styles["Normal"],
        )
    )
    story.append(Spacer(1, 12))

    # Timings, Evaluation Status & Limitations
    story.append(Paragraph("7. Evaluation Status, Timings & Limitations", styles["Heading2"]))
    story.append(Paragraph("Evaluation Metrics: No ground-truth annotations provided (Precision/Recall/mAP/IDF1/WER not fabricated).", styles["Normal"]))
    story.append(Paragraph("Stage Timings (s): " + ", ".join(f"{k}={v}" for k, v in timings.items()), styles["Normal"]))
    story.append(Spacer(1, 6))
    for lim in result.get("limitations", []):
        story.append(Paragraph(f"• {html.escape(lim)}", styles["Normal"]))

    doc.build(story)
    return pdf_path


def _write_csv_reports(analysis_result: Dict[str, Any], out_dir: Path) -> Dict[str, str]:
    import csv

    stats_csv = out_dir / "analysis_summary.csv"
    with stats_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "value"])
        for k, v in analysis_result.get("statistics", {}).items():
            w.writerow([k, v])

    events_csv = out_dir / "analysis_events.csv"
    events = analysis_result.get("cricket_analytics", {}).get("event_timeline", {}).get("events", [])
    with events_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "start_sec",
                "end_sec",
                "event_name",
                "event_type",
                "verification_status",
                "confidence",
                "source",
                "video_evidence",
                "audio_evidence",
                "original_commentary",
                "ai_interpretation",
                "decision_explanation",
            ]
        )
        for ev in events:
            w.writerow(
                [
                    ev.get("start_sec", ev.get("timestamp_sec")),
                    ev.get("end_sec", ev.get("timestamp_sec")),
                    ev.get("event_name", ev.get("event_type")),
                    ev.get("event_type"),
                    ev.get("verification_status", "Experimental"),
                    ev.get("confidence"),
                    ev.get("source"),
                    ev.get("video_evidence", ""),
                    ev.get("audio_evidence", ""),
                    ev.get("original_commentary", ev.get("commentary_reference", "")),
                    ev.get("ai_interpretation", ""),
                    ev.get("decision_explanation", ev.get("details", "")),
                ]
            )
    return {
        "summary_csv_report_path": str(stats_csv),
        "events_csv_report_path": str(events_csv),
    }


def generate_reports(analysis_result: Dict[str, Any], reports_dir: Path) -> Dict[str, Optional[str]]:
    """Generate JSON, HTML, PDF, and CSV analysis reports in outputs/reports/<video_id>."""
    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = save_json(analysis_result, out_dir / "analysis_report.json")
    html_path = out_dir / "analysis_report.html"
    html_path.write_text(_build_html_report(analysis_result), encoding="utf-8")

    pdf_path = _build_pdf_report(analysis_result, out_dir / "analysis_report.pdf")
    csv_paths = _write_csv_reports(analysis_result, out_dir)

    # Export Transcript TXT, CSV, and JSON cleanly inside reports_dir
    trans = analysis_result.get("audio", {}).get("transcription", {})
    tr_txt_path: Optional[Path] = None
    tr_csv_path: Optional[Path] = None
    tr_json_path: Optional[Path] = None
    if trans and trans.get("status") in {"ok", "error", "unavailable", "missing", "skipped"}:
        from src.audio.transcription import export_transcript_csv, export_transcript_json, export_transcript_txt

        segs = trans.get("segments", [])
        pars = trans.get("paragraphs", [])
        tr_txt_path = out_dir / "transcript.txt"
        tr_txt_path.write_text(export_transcript_txt(segs, paragraphs=pars) or "(No spoken transcript segments.)", encoding="utf-8")
        tr_csv_path = out_dir / "transcript.csv"
        tr_csv_path.write_text(export_transcript_csv(segs), encoding="utf-8")
        tr_json_path = out_dir / "transcript.json"
        tr_json_path.write_text(export_transcript_json(trans), encoding="utf-8")

    det_csv_p = analysis_result.get("detection", {}).get("detections_csv_path")
    trk_csv_p = analysis_result.get("tracking", {}).get("tracking_csv_path")

    return {
        "json_report_path": str(json_path),
        "html_report_path": str(html_path),
        "pdf_report_path": str(pdf_path) if pdf_path else None,
        "detection_csv_report_path": det_csv_p,
        "tracking_csv_report_path": trk_csv_p,
        "transcript_txt_report_path": str(tr_txt_path) if tr_txt_path else None,
        "transcript_csv_report_path": str(tr_csv_path) if tr_csv_path else None,
        "transcript_json_report_path": str(tr_json_path) if tr_json_path else None,
        **csv_paths,
    }
