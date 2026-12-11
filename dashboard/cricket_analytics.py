"""Cricket Analytics dashboard view: player counts, heatmaps, action capabilities, and unified multimodal event timeline."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd
import plotly.express as px
import streamlit as st

from config.model_config import CRICKET_ACTION_CATALOG


def render_cricket_analytics(result: Dict[str, Any] | None, active_video_path: Path | None = None) -> None:
    st.markdown("## Cricket & Match Result Analytics")

    if not isinstance(result, dict) or not result:
        st.info("Run the analysis pipeline first to view match result cues, player insights, heatmaps, and candidate events.")
        return

    from src.cricket.match_result import analyze_match_scorecard_and_result

    cricket = result.get("cricket_analytics", {})
    p_stats = cricket.get("player_analytics", {})
    m_stats = cricket.get("movement_analysis", {})
    heatmap = cricket.get("field_heatmap", {})
    actions = cricket.get("action_recognition", {})
    timeline = cricket.get("event_timeline", {})

    match_sc = cricket.get("match_result_scorecard")
    if not match_sc:
        prev_dir = result.get("workspace", {}).get("previews_dir")
        match_sc = analyze_match_scorecard_and_result(
            video_metadata=result.get("video_metadata"),
            transcription=result.get("audio", {}).get("transcription"),
            frames_manifest=result.get("frames"),
            previews_dir=Path(prev_dir) if isinstance(prev_dir, str) else None,
        )
        cricket["match_result_scorecard"] = match_sc

    # Match Result, Teams & Broadcast Scorecard Strips Section
    st.subheader("Match Result, Teams & Scorecard Cues")
    teams = match_sc.get("teams_identified", [])
    tm_counts = match_sc.get("team_mention_counts", {})
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Teams Identified", " vs ".join(teams[:2]) if len(teams) >= 2 else (teams[0] if teams else "Not identified"))
    m2.metric("Winner Verification Status", "Verified GT" if match_sc.get("official_result_verified") else "Unverified Cues Only")
    m3.metric("Score / Target Mentions", len(match_sc.get("score_progression_cues", [])))
    m4.metric("Winner / Result Mentions", len(match_sc.get("winner_result_cues", [])))

    st.info(f"**Match Result Analysis:** {match_sc.get('winner_summary', '')}")
    st.caption(match_sc.get("disclaimer", ""))

    strips = match_sc.get("scoreboard_strips", [])
    if strips:
        with st.expander(f"Broadcast Lower-Third Scoreboard Captures ({len(strips)} real video crops)", expanded=True):
            s_cols = st.columns(min(2, len(strips)))
            for si, st_item in enumerate(strips[:4]):
                sp = st_item.get("strip_path")
                if isinstance(sp, str) and Path(sp).exists():
                    with s_cols[si % min(2, len(strips))]:
                        st.image(
                            sp,
                            caption=f"Scoreboard Strip at t={st_item.get('timestamp_sec', 0):.2f}s (cropped from real broadcast frame)",
                            width="stretch",
                        )

    sc_l, sc_r = st.columns(2)
    with sc_l:
        if tm_counts:
            st.markdown("**Team Commentary Mentions**")
            st.dataframe(
                pd.DataFrame([{"Team": k, "Commentary Mentions": v} for k, v in sorted(tm_counts.items(), key=lambda kv: kv[1], reverse=True)]),
                width="stretch",
                hide_index=True,
            )
        win_cues = match_sc.get("winner_result_cues", [])
        if win_cues:
            st.markdown("**Match Result / Winner Statements (Verbatim ASR)**")
            st.dataframe(pd.DataFrame(win_cues[:15]), width="stretch", hide_index=True)
    with sc_r:
        sc_cues = match_sc.get("score_progression_cues", [])
        if sc_cues:
            st.markdown("**Score & Target Progression Cues (Commentary)**")
            st.dataframe(pd.DataFrame(sc_cues[:20]), width="stretch", hide_index=True)
        else:
            st.caption("No explicit score/target numbers matched in spoken commentary.")

    # Players List, Scorecards & Interactive Player Search
    from config.settings import get_settings
    from src.cricket.match_result import (
        aggregate_all_players_across_matches,
        build_player_scorecards,
        summarize_all_processed_matches,
    )

    player_cards = match_sc.get("player_scorecards") or build_player_scorecards(
        video_metadata=result.get("video_metadata"),
        transcription=result.get("audio", {}).get("transcription"),
        official_scorecard=match_sc.get("official_scorecard"),
    )
    match_sc["player_scorecards"] = player_cards

    st.markdown("---")
    st.subheader("Players List, Match Scorecards & Player Search")
    st.caption(
        "Lists players detected in commentary/filename (plus verified `.scorecard.json` if supplied). "
        "Note: Spoken mention/score cues without local OCR are clearly tagged so official runs/wickets are never fabricated."
    )

    ps_l, ps_r = st.columns([1.4, 1.6])
    player_search_q = ps_l.text_input(
        "🔍 Search Player Name (Active Match & Scorecards)",
        value="",
        placeholder="e.g. Virat Kohli, Rizwan, AB de Villiers, Buttler, Gayle...",
        key="ca_player_search_input",
    )
    scope_all_matches = ps_r.checkbox(
        "Search across ALL processed matches (All-Matches Players Directory)",
        value=False,
        key="ca_player_search_all_matches",
    )

    if scope_all_matches:
        all_player_rows = aggregate_all_players_across_matches(get_settings().processed_dir)
        q_low = player_search_q.strip().lower()
        shown_all = [
            r for r in all_player_rows
            if (not q_low) or q_low in str(r.get("Player", "")).lower() or q_low in str(r.get("Match Video", "")).lower()
        ]
        if shown_all:
            st.dataframe(pd.DataFrame(shown_all), width="stretch", hide_index=True)
        else:
            st.info(f"No players matching '{player_search_q}' found across processed matches.")
    else:
        q_low = player_search_q.strip().lower()
        filtered_cards = [
            c for c in player_cards
            if (not q_low) or q_low in c["player_name"].lower() or any(q_low in eq["quote"].lower() for eq in c.get("evidence_quotes", []))
        ]
        if filtered_cards:
            df_pc = pd.DataFrame(
                [
                    {
                        "Player": c["player_name"],
                        "Team Cue": c["team_cue"],
                        "Role / Cues": c["role_cues"],
                        "Score / Figures": c["score_figures"],
                        "Mentions": c["commentary_mentions"],
                        "Batting Cues": c["batting_shot_cues"],
                        "Bowling/Wicket Cues": c["bowling_wicket_cues"],
                        "Timestamps": c["timestamps_preview"],
                        "Provenance": c["provenance"],
                    }
                    for c in filtered_cards
                ]
            )
            st.dataframe(df_pc, width="stretch", hide_index=True)

            pick_options = [c["player_name"] for c in filtered_cards]
            chosen_p = st.selectbox("Inspect Player Scorecard & Speech/Visual Evidence", pick_options, key="ca_player_pick")
            card = filtered_cards[pick_options.index(chosen_p)]

            pm1, pm2, pm3, pm4 = st.columns(4)
            pm1.metric("Player", card["player_name"], card["provenance"][:30])
            pm2.metric("Commentary Mentions", card["commentary_mentions"])
            pm3.metric("Batting / Shot Cues", card["batting_shot_cues"])
            pm4.metric("Bowling / Wicket Cues", card["bowling_wicket_cues"])
            st.info(f"**Score / Figures Status:** {card['score_figures']} | **Role Cues:** {card['role_cues']} | **Team Cue:** {card['team_cue']}")

            quotes = card.get("evidence_quotes", [])
            if quotes:
                st.dataframe(pd.DataFrame(quotes), width="stretch", hide_index=True)
                ann_by_ts = {
                    round(float(f["timestamp_sec"]), 2): f["path"]
                    for f in result.get("annotations", {}).get("annotated_frames", [])
                    if isinstance(f.get("path"), str)
                }
                if not ann_by_ts:
                    ann_by_ts = {
                        round(float(f["timestamp_sec"]), 2): f["path"]
                        for f in result.get("frames", [])
                        if isinstance(f.get("path"), str)
                    }
                if ann_by_ts and card.get("timestamps_sec"):
                    target_ts = float(card["timestamps_sec"][0])
                    near_ts = min(ann_by_ts.keys(), key=lambda t: abs(t - target_ts))
                    if Path(ann_by_ts[near_ts]).exists():
                        st.image(
                            ann_by_ts[near_ts],
                            caption=f"Closest sampled frame (t={near_ts:.1f}s) near {card['player_name']} mention at t={target_ts:.1f}s (visual context only — anonymous track IDs are not identity-matched)",
                            width=520,
                        )
        else:
            st.info(
                "No named cricket players matched in the current clip's speech/title"
                + (f" for query '{player_search_q}'" if player_search_q.strip() else "")
                + ". Toggle **Search across ALL processed matches** above or check anonymous visual tracks below."
            )

    with st.expander("All Processed Matches Comparison (Teams, Players, Score Cues & Result Summary)", expanded=False):
        all_rows = summarize_all_processed_matches(get_settings().processed_dir)
        if all_rows:
            st.dataframe(pd.DataFrame(all_rows), width="stretch", hide_index=True)
        else:
            st.info("No processed match summaries found yet.")

    st.markdown("---")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg Players / Frame", f"{p_stats.get('avg_players_per_frame', 0.0):.2f}")
    c2.metric("Peak Players / Frame", p_stats.get("max_players_in_frame", 0))
    c3.metric("Peak Speed (px/s)", f"{m_stats.get('max_peak_speed_px_per_sec', 0.0):.1f}")
    c4.metric("Candidate Events", timeline.get("event_count", 0))

    # Player counts & heatmap row
    col_l, col_r = st.columns(2)
    with col_l:
        st.subheader("Frame-by-Frame Player Counts")
        per_frame = p_stats.get("per_frame_counts", [])
        if per_frame:
            df_pf = pd.DataFrame(per_frame)
            fig_pf = px.line(
                df_pf,
                x="timestamp_sec",
                y="player_count",
                template="plotly_dark",
                markers=True,
                title="Detected Players vs Match Timestamp",
            )
            fig_pf.update_layout(paper_bgcolor="#111827", plot_bgcolor="#0B1120")
            st.plotly_chart(fig_pf, width="stretch")
        else:
            st.info("No player count series available.")

    with col_r:
        st.subheader("Field Occupancy Heatmap")
        hm_path = heatmap.get("heatmap_image_path")
        if hm_path and Path(hm_path).exists():
            st.image(hm_path, caption="Spatial player presence density (image coordinates)", width="stretch")
        zones = heatmap.get("zone_counts", {})
        if zones:
            st.caption(
                f"Zone detections — Left Wing: {zones.get('left_wing', 0)} | "
                f"Central Pitch Corridor: {zones.get('central_pitch_corridor', 0)} | "
                f"Right Wing: {zones.get('right_wing', 0)}"
            )

    # Movement Analytics
    st.subheader("Movement Kinematics (Image Space)")
    st.caption(m_stats.get("calibration_note", ""))
    motion_rows = m_stats.get("per_track_motion", [])
    if motion_rows:
        st.dataframe(pd.DataFrame(motion_rows[:20]), width="stretch", hide_index=True)
    else:
        st.info("No multi-frame continuous movement trajectories available under current sampling.")

    # Dedicated Player Performance Insights Section (Anonymous Track IDs only; no invented stats)
    ppi = p_stats.get("player_performance_insights", {})
    if ppi:
        st.markdown("---")
        st.subheader("Player Performance Insights (Anonymous Track-Level Activity)")
        st.info(ppi.get("identity_policy", ""))
        bat_s = ppi.get("batting_activity_summary", {})
        fld_s = ppi.get("fielding_activity_summary", {})
        pi1, pi2, pi3, pi4 = st.columns(4)
        pi1.metric("Batting Action Candidates", bat_s.get("batting_action_candidates_count", 0))
        pi2.metric("Central Pitch Valid Tracks", bat_s.get("central_pitch_valid_tracks", 0))
        pi3.metric("Experimental Ball-Contact Cues", bat_s.get("experimental_ball_contact_candidates", 0))
        pi4.metric("Fielding / Outfield Valid Tracks", fld_s.get("outfield_wing_valid_tracks", 0))

        with st.expander("Batting & Fielding Activity Breakdown + Evidence Timestamps", expanded=False):
            st.markdown(f"**Supported / Observed Batting Categories:** `{bat_s.get('supported_stroke_categories', [])}`")
            st.markdown(f"**Unsupported Stroke Categories (without custom model):** `{bat_s.get('unsupported_stroke_categories', [])}`")
            st.markdown(f"**Unsupported Fielding Classes:** `{fld_s.get('unsupported_fielding_classes', [])}`")
            bat_ts = bat_s.get("candidate_timestamps", [])
            if bat_ts:
                st.markdown("**Batting / Pitch Activity Candidates:**")
                st.dataframe(pd.DataFrame(bat_ts), width="stretch", hide_index=True)
            fld_ts = fld_s.get("candidate_timestamps", [])
            if fld_ts:
                st.markdown("**Fielding / Movement Activity Candidates:**")
                st.dataframe(pd.DataFrame(fld_ts), width="stretch", hide_index=True)

        anon_obs = ppi.get("anonymous_track_observations", [])
        if anon_obs:
            st.markdown("**Observed Movement & Anonymous Track Telemetry (Strictly Not Player Identity):**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Temporary Track": o["temporary_track_label"],
                            "Frames": o["frames_tracked"],
                            "Short (<min)": "Yes" if o["is_short_track"] else "No",
                            "Time Span": o["time_span"],
                            "Duration (s)": o["duration_sec"],
                            "Displacement (px)": o["displacement_px"],
                            "Dominant Zone": o["dominant_zone"],
                            "Observed Movement": o.get("observed_movement", o["activity_tier"]),
                            "Status": o.get("observation_status", "Unverified"),
                            "Evidence Frame": Path(o["evidence_frame"]).name if o.get("evidence_frame") else "-",
                            "Verified Statistics": o["verified_player_statistics"],
                        }
                        for o in anon_obs[:25]
                    ]
                ),
                width="stretch",
                hide_index=True,
            )

    # Temporal Action Recognition & Capability Disclosure
    st.markdown("---")
    st.subheader("Temporal Cricket Action Recognition & Class Capability Audit")
    st.warning(actions.get("disclaimer", "Experimental temporal cues only."))
    st.caption(
        f"Temporal Continuity Available: **{'Yes' if actions.get('temporal_continuity_available') else 'No (Sparse sampling)'}** | "
        f"Consecutive Shot Segments: **{actions.get('consecutive_shot_segments', 0)}** | "
        f"Action Windows Flagged: **{actions.get('candidate_count', 0)}**"
    )

    cap_rep = actions.get("capability_report", {})
    with st.expander("Supported vs Unsupported Cricket Action Taxonomy & Research Catalog", expanded=False):
        st.markdown(f"**Temporal Pipeline Status:** {CRICKET_ACTION_CATALOG['current_capability_summary']}")
        st.write(f"**Experimental Heuristic / Multimodal Classes:** `{cap_rep.get('experimental_heuristic_classes', [])}`")
        unsup = cap_rep.get("unsupported_classes", [])
        if unsup:
            st.markdown(f"**Explicitly Unsupported Classes Without Fine-Tuned Temporal Model ({len(unsup)}):**")
            st.dataframe(pd.DataFrame(unsup), width="stretch", hide_index=True)
        st.markdown("**Candidate Open-Source Action Datasets & Licenses:**")
        st.dataframe(pd.DataFrame(CRICKET_ACTION_CATALOG["candidate_datasets"]), width="stretch", hide_index=True)
        st.markdown("**Pretrained Temporal Backbones (CPU/GPU Reference):**")
        st.dataframe(pd.DataFrame(CRICKET_ACTION_CATALOG["pretrained_temporal_backbones"]), width="stretch", hide_index=True)

    # Unified Searchable Multimodal Match-Event Timeline
    st.markdown("---")
    st.subheader("Unified Searchable Match-Event Timeline")
    st.caption(timeline.get("disclaimer", ""))
    ev_list = timeline.get("events", [])
    if not ev_list:
        st.info("No candidate events triggered under current thresholds.")
        return

    ver_counts = timeline.get("verification_counts", {})
    v1, v2, v3, v4 = st.columns(4)
    v1.metric("Confirmed", ver_counts.get("Confirmed", 0))
    v2.metric("Probable", ver_counts.get("Probable", 0))
    v3.metric("Experimental", ver_counts.get("Experimental", len(ev_list)))
    v4.metric("Conflicts / Missing Flags", timeline.get("conflict_count", 0))

    df_ev = pd.DataFrame(ev_list)

    # Event filtering & timeline navigation
    f1, f2, f3 = st.columns([1.2, 1.2, 1.6])
    all_statuses = sorted(df_ev["verification_status"].dropna().unique().tolist())
    sel_statuses = f1.multiselect("Filter Verification Status", all_statuses, default=all_statuses, key="ev_status_filter")
    all_types = sorted(df_ev["event_type"].dropna().unique().tolist())
    sel_types = f2.multiselect("Filter Event Type", all_types, default=all_types, key="ev_type_filter")
    search_ev = f3.text_input("Search timeline (speech, AI interpretation, evidence)", value="", key="ev_search_kw")

    mask = df_ev["verification_status"].isin(sel_statuses) & df_ev["event_type"].isin(sel_types)
    if search_ev.strip():
        q = search_ev.strip().lower()
        search_cols = [c for c in ["event_name", "event_type", "video_evidence", "audio_evidence", "original_commentary", "ai_interpretation", "decision_explanation"] if c in df_ev.columns]
        text_match = df_ev[search_cols].fillna("").astype(str).agg(" ".join, axis=1).str.lower().str.contains(q, regex=False)
        mask = mask & text_match

    df_filtered = df_ev[mask].copy()
    if df_filtered.empty:
        st.info("No timeline events match the current filters.")
        return

    fig_ev = px.scatter(
        df_filtered,
        x="timestamp_sec",
        y="event_type",
        color="verification_status",
        size="confidence",
        hover_data=[c for c in ["event_name", "video_evidence", "audio_evidence", "original_commentary", "decision_explanation"] if c in df_filtered.columns],
        template="plotly_dark",
        title="Unified Multimodal Cricket Event Timeline (Filtered)",
    )
    fig_ev.update_layout(paper_bgcolor="#111827", plot_bgcolor="#0B1120", height=380)
    st.plotly_chart(fig_ev, width="stretch")

    display_cols = [
        c
        for c in [
            "event_name",
            "start_sec",
            "end_sec",
            "verification_status",
            "confidence",
            "video_evidence",
            "audio_evidence",
            "original_commentary",
            "ai_interpretation",
            "decision_explanation",
        ]
        if c in df_filtered.columns
    ]
    st.dataframe(df_filtered[display_cols], width="stretch", hide_index=True)

    # Timeline Event Detail Inspector & Video Jump
    st.subheader("Event Evidence Comparison & Timeline Navigation")
    filtered_records = df_filtered.to_dict("records")
    ev_labels = [
        f"[{r.get('start_sec', 0):.2f}s–{r.get('end_sec', 0):.2f}s] {r.get('event_name', r.get('event_type'))} ({r.get('verification_status')}, conf={r.get('confidence')})"
        for r in filtered_records[:200]
    ]
    sel_lbl = st.selectbox("Inspect candidate event & modality comparison", ev_labels, key="ev_detail_select")
    chosen_ev = filtered_records[ev_labels.index(sel_lbl)]

    det_l, det_r = st.columns(2)
    with det_l:
        st.markdown(f"**Verification Status:** `{chosen_ev.get('verification_status')}` (Confidence: `{chosen_ev.get('confidence')}`)")
        st.markdown(f"**Decision Explanation:** {chosen_ev.get('decision_explanation', chosen_ev.get('details', ''))}")
        st.markdown(f"**Video Evidence:** {chosen_ev.get('video_evidence', 'None')}")
        st.markdown(f"**Audio Evidence:** {chosen_ev.get('audio_evidence', 'None')}")
    with det_r:
        st.markdown(f"**Original Commentary:** {chosen_ev.get('original_commentary') or '(None aligned)'}")
        st.markdown(f"**AI-Generated Interpretation:** {chosen_ev.get('ai_interpretation') or '(None)'}")
        st.markdown(f"**Visual vs Commentary:** {chosen_ev.get('visual_vs_commentary', 'n/a')}")
        st.markdown(f"**Audio vs Visual:** {chosen_ev.get('audio_vs_visual', 'n/a')}")
        conflicts = chosen_ev.get("conflicts_and_missing", [])
        if conflicts:
            st.warning("Conflicts / Missing Evidence: " + " | ".join(conflicts))

    if chosen_ev.get("raw_model_evidence"):
        with st.expander("Raw Model Outputs & Confidence Snapshot", expanded=False):
            st.json(chosen_ev["raw_model_evidence"])

    # Visual Evidence Frame paired directly with selected candidate event
    raw_ev_img = chosen_ev.get("evidence_frame_path")
    ev_img_path = raw_ev_img if isinstance(raw_ev_img, str) and raw_ev_img.strip() else None
    ann_by_ts = {round(float(f["timestamp_sec"]), 2): f["path"] for f in result.get("annotations", {}).get("annotated_frames", []) if isinstance(f.get("path"), str)}
    closest_ann = None
    if ann_by_ts:
        ev_ts = float(chosen_ev.get("start_sec", chosen_ev.get("timestamp_sec", 0.0)))
        near_ts = min(ann_by_ts.keys(), key=lambda t: abs(t - ev_ts))
        if abs(near_ts - ev_ts) <= 5.0:
            closest_ann = ann_by_ts[near_ts]
    show_img = (
        closest_ann
        if (isinstance(closest_ann, str) and Path(closest_ann).exists())
        else (ev_img_path if (isinstance(ev_img_path, str) and Path(ev_img_path).exists()) else None)
    )
    if show_img:
        st.image(show_img, caption=f"Visual Evidence Frame near t={chosen_ev.get('start_sec', 0):.2f}s", width=540)

    src_video = result.get("video_metadata", {}).get("file_path") or (str(active_video_path) if active_video_path else None)
    if src_video and Path(src_video).exists():
        if st.button(f"▶ Jump Video to Event ({chosen_ev.get('start_sec', 0):.1f}s)", key="ev_jump_btn"):
            st.session_state["event_jump_sec"] = int(max(0, round(float(chosen_ev.get("start_sec", 0)))))
        ev_jump = st.session_state.get("event_jump_sec")
        if ev_jump is not None:
            st.video(src_video, start_time=int(ev_jump))
