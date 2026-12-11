"""Audio Intelligence dashboard view: spoken transcript, commentary understanding, cricket insights, sound events, WER, and playback."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd
import plotly.express as px
import streamlit as st

from src.audio.audio_analyzer import export_sound_events_csv
from src.audio.transcription import (
    compute_wer,
    export_insights_csv,
    export_transcript_csv,
    export_transcript_json,
    export_transcript_srt,
    export_transcript_txt,
)


def render_audio_analysis(result: Dict[str, Any] | None, active_video_path: Path | None = None) -> None:
    st.markdown("## Audio Intelligence, Commentary Understanding & Sound Events")

    if result is None:
        st.info("Run the analysis pipeline first to inspect waveforms, sound events, verbatim transcripts, and commentary NLP insights.")
        return

    audio_pkg = result.get("audio", {})
    ext = audio_pkg.get("extraction", {})
    ana = audio_pkg.get("analysis", {})
    trans = audio_pkg.get("transcription", {})

    if not ext.get("has_audio"):
        st.info(f"Audio unavailable or skipped (status: {ext.get('status', 'skipped')}). {ext.get('error') or ''}")
        return

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Audio Duration", f"{ana.get('duration_sec', 0.0):.1f}s")
    c2.metric("Sample Rate", f"{ana.get('sample_rate', 0)} Hz")
    c3.metric("Dynamic Range", f"{ana.get('dynamic_range_db', 0.0):.1f} dB")
    c4.metric("Transcript Segments", trans.get("segment_count", 0))
    c5.metric("Detected Language", f"{trans.get('language', 'n/a')} ({trans.get('language_probability', 0.0):.2f})")

    audio_path = ext.get("audio_path")
    if audio_path and Path(audio_path).exists():
        st.audio(audio_path)

    wf_img = ana.get("waveform_image_path")
    if wf_img and Path(wf_img).exists():
        st.image(wf_img, caption="Extracted Audio Waveform & RMS Energy Envelope", width="stretch")

    ts = ana.get("timeline_timestamps", [])
    rms = ana.get("timeline_rms", [])
    if ts and rms:
        df_rms = pd.DataFrame({"Timestamp (s)": ts, "RMS Energy": rms})
        fig_rms = px.area(
            df_rms,
            x="Timestamp (s)",
            y="RMS Energy",
            template="plotly_dark",
            title="Interactive Audio Energy Timeline",
        )
        fig_rms.update_layout(paper_bgcolor="#111827", plot_bgcolor="#0B1120")
        st.plotly_chart(fig_rms, width="stretch")

    # Section E: Separated Sound-Event Detection
    st.markdown("---")
    st.subheader("Sound-Event Detection (Separated from Speech Recognition)")
    ast_status = ana.get("ast_classifier_status", "skipped")
    st.caption(
        f"AudioSet AST Classifier: `{ana.get('ast_model_name') or 'Not run'}` (status={ast_status}). "
        "Crowd cheering or acoustic peaks alone do not confirm boundaries or wickets."
    )
    snd_events = ana.get("sound_event_candidates", [])
    if snd_events:
        vid_id = result.get("video_id", "match")
        df_snd = pd.DataFrame(
            [
                {
                    "Timestamp (s)": e.get("timestamp_sec"),
                    "End (s)": e.get("end_sec", e.get("timestamp_sec")),
                    "Duration (s)": e.get("duration_sec", 0.5),
                    "Event Type": e.get("event_type"),
                    "Confidence": e.get("confidence"),
                    "Raw Model Label": e.get("raw_audioset_label", ""),
                    "Source / Model": e.get("source"),
                    "Note": e.get("note", ""),
                }
                for e in snd_events
            ]
        )
        fig_snd = px.scatter(
            df_snd,
            x="Timestamp (s)",
            y="Event Type",
            color="Source / Model",
            size="Confidence",
            hover_data=["Duration (s)", "Raw Model Label", "Note"],
            template="plotly_dark",
            title="Sound-Event Timeline",
        )
        fig_snd.update_layout(paper_bgcolor="#111827", plot_bgcolor="#0B1120", height=300)
        st.plotly_chart(fig_snd, width="stretch")
        st.dataframe(df_snd, width="stretch", hide_index=True)
        st.download_button(
            "Download Sound-Event Timeline (.CSV)",
            data=export_sound_events_csv(snd_events).encode("utf-8"),
            file_name=f"{vid_id}_sound_events.csv",
            mime="text/csv",
        )
    else:
        st.info("No notable acoustic events detected.")

    # Section A & B: Spoken Transcription, Reconstruction & Exports
    st.markdown("---")
    st.subheader(f"Spoken Commentary Transcription (Status: {trans.get('status', 'skipped')})")
    if trans.get("status") != "ok":
        st.warning(f"Speech transcription was not completed: {trans.get('error') or trans.get('status')}")
        return

    wav_audit = trans.get("wav_audit", {})
    st.caption(
        f"Model: `{trans.get('model_name', trans.get('model_size'))}` | VAD: `{trans.get('vad_engine', 'silero_vad')}` | "
        f"WAV: `{wav_audit.get('sample_rate', ana.get('sample_rate', 16000))} Hz` ({'mono' if wav_audit.get('channels', 1) == 1 else wav_audit.get('channels')}) | "
        f"Language: `{trans.get('language')}` (prob={trans.get('language_probability')}) | "
        f"Low-Confidence: `{trans.get('low_confidence_count', 0)}` | Hallucination/Noise Flagged: `{trans.get('hallucination_flagged_count', 0)}`"
    )

    segments = trans.get("segments", [])
    paragraphs = trans.get("paragraphs", [])
    sentences = trans.get("reconstructed_sentences", [])
    nlp_data = trans.get("commentary_nlp", {})
    insights_list = nlp_data.get("structured_insights", [])
    vid_id = result.get("video_id", "transcript")

    if segments:
        dl1, dl2, dl3, dl4, dl5 = st.columns(5)
        dl1.download_button(
            "Transcript (.TXT)",
            data=export_transcript_txt(segments, paragraphs=paragraphs).encode("utf-8"),
            file_name=f"{vid_id}_transcript.txt",
            mime="text/plain",
            width="stretch",
        )
        dl2.download_button(
            "Segments (.CSV)",
            data=export_transcript_csv(segments).encode("utf-8"),
            file_name=f"{vid_id}_transcript.csv",
            mime="text/csv",
            width="stretch",
        )
        dl3.download_button(
            "Insights (.CSV)",
            data=export_insights_csv(insights_list).encode("utf-8"),
            file_name=f"{vid_id}_commentary_insights.csv",
            mime="text/csv",
            width="stretch",
        )
        dl4.download_button(
            "Subtitles (.SRT)",
            data=export_transcript_srt(segments).encode("utf-8"),
            file_name=f"{vid_id}_transcript.srt",
            mime="application/x-subrip",
            width="stretch",
        )
        dl5.download_button(
            "Full Audio (.JSON)",
            data=export_transcript_json(trans).encode("utf-8"),
            file_name=f"{vid_id}_transcript.json",
            mime="application/json",
            width="stretch",
        )

    # Full Readable Commentary Display (Paragraphs + Full Text)
    with st.expander("Full Readable Commentary Paragraphs (Punctuated & Reconstructed)", expanded=True):
        if paragraphs:
            for p in paragraphs[:60]:
                st.markdown(f"**[{p['start_sec']:.1f}s – {p['end_sec']:.1f}s]** {p['text']}")
        else:
            st.write(trans.get("full_text", "") or "(No intelligible speech transcribed.)")

    # Search & filter verbatim segments + jump to video timestamp
    col_f1, col_f2 = st.columns([2, 1])
    filter_kw = col_f1.text_input("Search or filter spoken transcript by keyword", value="", key="transcript_filter")
    hide_flagged = col_f2.checkbox("Hide hallucination/noise-flagged lines", value=False, key="hide_hall_seg")

    filtered = segments
    if hide_flagged:
        filtered = [s for s in filtered if not s.get("is_hallucinated")]
    if filter_kw.strip():
        filtered = [s for s in filtered if filter_kw.lower() in s["text"].lower()]

    if filtered:
        df_tr = pd.DataFrame(
            [
                {
                    "Start (s)": s["start_sec"],
                    "End (s)": s["end_sec"],
                    "Verbatim Words": s["text"],
                    "Language": trans.get("language", "n/a"),
                    "LogProb": s.get("avg_logprob"),
                    "NoSpeechProb": s.get("no_speech_prob"),
                    "Uncertain": "Yes" if s.get("is_low_confidence") else "No",
                    "Flagged Noise": s.get("hallucination_reason") or ("Yes" if s.get("is_hallucinated") else "No"),
                }
                for s in filtered
            ]
        )
        st.dataframe(df_tr, width="stretch", hide_index=True)

        seg_labels = [f"[{s['start_sec']:.2f}s–{s['end_sec']:.2f}s] {s['text'][:85]}" for s in filtered[:150]]
        chosen_label = st.selectbox("Select transcript segment to jump video playback", seg_labels, key="audio_seg_jump")
        chosen_seg = filtered[seg_labels.index(chosen_label)]
        if st.button(f"▶ Jump Video to {chosen_seg['start_sec']:.1f}s", key="audio_jump_btn"):
            st.session_state["audio_jump_sec"] = int(max(0, round(chosen_seg["start_sec"])))

        if chosen_seg.get("words"):
            with st.expander("Word-Level Timestamps for Selected Segment", expanded=False):
                st.dataframe(pd.DataFrame(chosen_seg["words"]), width="stretch", hide_index=True)

        jump_s = st.session_state.get("audio_jump_sec")
        src_video = result.get("video_metadata", {}).get("file_path") or (str(active_video_path) if active_video_path else None)
        if jump_s is not None and src_video and Path(src_video).exists():
            st.video(src_video, start_time=int(jump_s))
    else:
        st.info("No matching transcript segments.")

    # Section C: Separate Commentary Understanding (NLP Interpretation Layer)
    st.markdown("---")
    st.subheader("Commentary Understanding (AI NLP Interpretation — Verbatim Words Unmodified)")
    st.caption(nlp_data.get("disclaimer", "Original spoken sentences reflect verbatim ASR output; AI meanings are separate NLP interpretations."))
    interps = nlp_data.get("sentence_interpretations", [])
    if interps:
        nlp_rows = [
            {
                "Start (s)": it["start_sec"],
                "End (s)": it["end_sec"],
                "What Commentator Said (Verbatim)": it["original_text"],
                "What It Means (AI NLP)": it["ai_interpretation"]["plain_meaning"],
                "Cricket Topic / Action": ", ".join(it["ai_interpretation"]["discussed_actions_events"]),
                "Players Mentioned": ", ".join(it["ai_interpretation"]["players_mentioned"]) or "-",
                "Temporal Context": it["ai_interpretation"]["temporal_context"],
                "Statement Type": it["ai_interpretation"]["statement_type"],
                "Low Conf": "Yes" if it["is_low_confidence"] else "No",
            }
            for it in interps
        ]
        st.dataframe(pd.DataFrame(nlp_rows), width="stretch", hide_index=True)
    else:
        st.caption(f"{len(sentences)} reconstructed sentences available; no non-empty interpretations generated.")

    # Section D: Structured Cricket Commentary Insights (14 categories)
    st.markdown("---")
    st.subheader("Audio Commentary Insights")
    if trans.get("commentary_summary"):
        st.info(trans["commentary_summary"])

    if insights_list:
        df_ins = pd.DataFrame(insights_list)
        all_cats = sorted(df_ins["category"].unique().tolist())
        sel_cats = st.multiselect("Filter Insight Categories", all_cats, default=all_cats, key="insight_cat_filter")
        df_ins_filt = df_ins[df_ins["category"].isin(sel_cats)]
        st.dataframe(
            df_ins_filt[
                [
                    "timestamp_sec",
                    "end_sec",
                    "category",
                    "matched_terms",
                    "original_sentence",
                    "ai_meaning",
                    "temporal_context",
                    "statement_type",
                ]
            ],
            width="stretch",
            hide_index=True,
        )
    else:
        highlights = trans.get("commentary_highlights", [])
        if highlights:
            df_hl = pd.DataFrame(
                [
                    {
                        "Timestamp (s)": h["timestamp_sec"],
                        "Commentary Claim": h.get("claim_label", ", ".join(h.get("keywords", []))),
                        "Exact Spoken Sentence": h["text"],
                        "Verification": h.get("verification_note", "Commentator mention only"),
                    }
                    for h in highlights
                ]
            )
            st.dataframe(df_hl, width="stretch", hide_index=True)
        else:
            st.caption("No cricket-event insights were matched in the spoken transcript.")

    # Section G: Manual Reference WER Evaluation Tool
    with st.expander("Validate Transcription Accuracy (Word Error Rate vs Manual Reference)", expanded=False):
        st.caption("Paste a manually verified human reference transcript below to compute genuine WER against this run's Whisper output.")
        ref_txt = st.text_area("Reference Transcript Text", value="", key="wer_ref_input")
        if ref_txt.strip():
            wer_res = compute_wer(ref_txt, trans.get("raw_concatenated_text") or trans.get("full_text", ""))
            w1, w2, w3 = st.columns(3)
            w1.metric("Word Error Rate (WER)", f"{wer_res.get('wer_pct', 0.0):.2f}%")
            w2.metric("Word Accuracy", f"{wer_res.get('word_accuracy_pct', 0.0):.2f}%")
            w3.metric("Word Edits / Ref Words", f"{wer_res.get('edit_distance', 0)} / {wer_res.get('ref_words', 0)}")
