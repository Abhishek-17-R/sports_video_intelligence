"""Central Multimodal Intelligence Layer: unified schema, cross-modal alignment, conflict detection, and verification."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class UnifiedTimelineEvent:
    """Canonical cross-modal event record separating raw model outputs from AI interpretations."""

    timestamp_sec: float
    start_sec: float
    end_sec: float
    event_name: str
    event_type: str
    verification_status: str  # Confirmed | Probable | Experimental | Unsupported
    confidence: float
    video_evidence: str
    audio_evidence: str
    original_commentary: str
    ai_interpretation: str
    decision_explanation: str
    visual_vs_commentary: str
    audio_vs_visual: str
    conflicts_and_missing: List[str] = field(default_factory=list)
    evidence_frame_path: Optional[str] = None
    source: str = "multimodal_fusion"
    is_experimental: bool = True
    raw_model_evidence: Dict[str, Any] = field(default_factory=dict)

    # Backwards-compatible aliases used by existing dashboard & CSV exports
    commentary_reference: str = ""
    details: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _map_commentary_to_event_type(keywords: List[str], categories: Optional[List[str]] = None) -> tuple[str, str]:
    joined = " ".join(keywords).lower()
    cats = set(categories or [])
    if "six" in joined or "sixes" in cats:
        return "six", "Six (Candidate)"
    if "boundary" in joined or "four" in joined or "boundaries" in cats:
        return "boundary", "Boundary / Four (Candidate)"
    if any(k in joined for k in ("wicket", "bowled", "lbw", "stumped", "hat-trick")) or "wickets" in cats:
        return "wicket", "Wicket (Candidate)"
    if "caught" in joined or "catches" in cats:
        return "catch", "Catch (Candidate)"
    if "run out" in joined or "run_outs" in cats:
        return "run_out", "Run-Out (Candidate)"
    if any(k in joined for k in ("appeal", "umpire", "drs")) or "appeals" in cats:
        return "appeal", "Appeal / Review (Candidate)"
    if any(k in joined for k in ("yorker", "bouncer", "no ball", "wide ball", "free hit")) or "ball_delivery" in cats:
        return "ball_delivery", "Ball Delivery (Mentioned)"
    if any(k in joined for k in ("cover drive", "pull shot", "cut shot", "sweep", "reverse sweep")) or "batting_shots" in cats:
        return "batting_shot", "Batting Shot (Mentioned)"
    return "commentary_mention", "Commentary Mention"


def _map_action_to_event_type(action_label: str) -> tuple[str, str]:
    low = action_label.lower()
    if "running_between_wickets" in low:
        return "running_between_wickets", "Running Between Wickets (Visual Heuristic)"
    if "celebration" in low or "closeup" in low:
        return "celebration", "Celebration / Close-Up (Visual Heuristic)"
    if "batting" in low or "pitch_setup" in low:
        return "other_batting_actions", "Pitch / Batting Setup (Visual Heuristic)"
    if low in {"stop", "run_up", "delivery", "cover_drive", "pull_shot", "cut_shot", "sweep", "defensive_shot"}:
        return low, f"{low.replace('_', ' ').title()} (Visual)"
    return "fielding_action", f"{action_label.replace('_', ' ').title()} (Visual Heuristic)"


def _window_overlaps(a_start: float, a_end: float, b_start: float, b_end: float, tol: float = 3.5) -> bool:
    return (a_start - tol) <= b_end and (a_end + tol) >= b_start


def build_unified_multimodal_timeline(
    action_result: Optional[Dict[str, Any]] = None,
    audio_analysis: Optional[Dict[str, Any]] = None,
    transcription: Optional[Dict[str, Any]] = None,
    detection_payload: Optional[Dict[str, Any]] = None,
    tracking_payload: Optional[Dict[str, Any]] = None,
    frames_manifest: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Connect video detections, tracks, temporal actions, sound events, verbatim speech, and NLP insights."""
    actions = (action_result or {}).get("candidates", [])
    sound_events = (audio_analysis or {}).get("sound_event_candidates", [])
    trans = transcription or {}
    nlp_interps = (trans.get("commentary_nlp") or {}).get("sentence_interpretations", [])
    highlights = trans.get("commentary_highlights", [])
    det_frames = (detection_payload or {}).get("frames", [])
    trk_frames = (tracking_payload or {}).get("frames", [])
    supports_verified_cricket = bool(
        (detection_payload or {}).get("capabilities", {}).get("supports_cricket_specific_classes", False)
    )
    continuity_supported = bool((tracking_payload or {}).get("continuity_supported", False))

    det_by_idx = {f["sample_index"]: f for f in det_frames}
    trk_by_idx = {f["sample_index"]: f for f in trk_frames}

    def _nearby_detections(st: float, en: float, tol: float = 4.0) -> List[Dict[str, Any]]:
        return [
            fr for fr in det_frames
            if (st - tol) <= float(fr.get("timestamp_sec", 0.0)) <= (en + tol)
        ]

    def _nearby_audio(st: float, en: float, tol: float = 4.0) -> List[Dict[str, Any]]:
        out = []
        for s in sound_events:
            s_st = float(s.get("timestamp_sec", 0.0))
            s_en = float(s.get("end_sec", s_st))
            if _window_overlaps(st, en, s_st, s_en, tol=tol) and s.get("event_type") in {
                "crowd_or_applause_surge",
                "crowd_cheering",
                "applause",
                "bat_ball_impact_candidate",
                "whistle",
                "music",
            }:
                out.append(s)
        return out

    def _nearby_visual_actions(st: float, en: float, tol: float = 4.0) -> List[Dict[str, Any]]:
        out = []
        for a in actions:
            a_st = float(a.get("start_sec", a.get("timestamp_sec", 0.0)))
            a_en = float(a.get("end_sec", a_st))
            if _window_overlaps(st, en, a_st, a_en, tol=tol):
                out.append(a)
        return out

    def _find_matching_nlp(st: float, en: float) -> Optional[Dict[str, Any]]:
        for item in nlp_interps:
            if _window_overlaps(st, en, float(item["start_sec"]), float(item["end_sec"]), tol=1.0):
                return item
        return None

    def _closest_frame_path(ts: float, max_tol: float = 5.0) -> Optional[str]:
        candidates_fr = det_frames or (frames_manifest or [])
        if not candidates_fr:
            return None
        best = min(candidates_fr, key=lambda fr: abs(float(fr.get("timestamp_sec", 0.0)) - ts))
        if abs(float(best.get("timestamp_sec", 0.0)) - ts) <= max_tol:
            return str(best.get("frame_path") or best.get("path") or "") or None
        return None

    events: List[UnifiedTimelineEvent] = []
    consumed_audio_keys: set[tuple[float, str]] = set()
    consumed_visual_keys: set[tuple[float, str]] = set()

    # 1. Commentary-anchored multimodal events (preserving verbatim ASR vs AI NLP interpretation)
    for hl in highlights:
        st = float(hl.get("timestamp_sec", 0.0))
        en = float(hl.get("end_sec", st))
        nlp_item = _find_matching_nlp(st, en)
        ai_obj = (nlp_item or {}).get("ai_interpretation", {})
        discussed_cats = ai_obj.get("discussed_actions_events", [])
        ev_type, ev_name = _map_commentary_to_event_type(hl.get("keywords", []), discussed_cats)

        aud_hits = _nearby_audio(st, en)
        vis_hits = _nearby_visual_actions(st, en)
        det_hits = _nearby_detections(st, en)
        cricket_ball_hits = [
            d for fr in det_hits for d in fr.get("detections", [])
            if d.get("class_name") in {"cricket_ball", "ball"}
        ]
        proxy_ball_hits = [
            d for fr in det_hits for d in fr.get("detections", [])
            if d.get("class_name") == "sports ball"
        ]

        for a in aud_hits:
            consumed_audio_keys.add((float(a["timestamp_sec"]), str(a.get("event_type", ""))))
        for v in vis_hits:
            consumed_visual_keys.add((float(v.get("start_sec", v.get("timestamp_sec", 0.0))), str(v.get("action_label", ""))))

        # Cross-modal comparisons & conflict/missing evidence checks
        conflicts: List[str] = []
        temporal_ctx = ai_obj.get("temporal_context", "current_event")
        stmt_type = ai_obj.get("statement_type", "factual_announcement")

        if temporal_ctx in {"replay", "past_event"}:
            conflicts.append(f"Temporal context is '{temporal_ctx}' (commentator discussing replay or earlier play, not live frame).")
        if stmt_type in {"prediction", "opinion"}:
            conflicts.append(f"Commentary classified as '{stmt_type}', not an objective event observation.")
        if not det_hits:
            conflicts.append("Missing visual sample near timestamp (sparse sampling window did not capture a frame within ±4.0s).")
        elif not supports_verified_cricket and ev_type in {"six", "boundary", "wicket", "catch", "run_out", "bat_ball_contact"}:
            conflicts.append("Generic COCO model lacks verified cricket_ball, cricket_bat, or stumps classes.")
        if not aud_hits:
            conflicts.append("No corroborating crowd cheer, applause, or impact transient detected near this commentary timestamp.")
        if not continuity_supported and not vis_hits:
            conflicts.append("Continuous temporal action tracking unavailable under sparse sampling.")

        # Modality comparison summaries
        if vis_hits and det_hits:
            visual_vs_commentary = (
                f"Visual action cues aligned ({', '.join(v.get('action_label', '') for v in vis_hits[:2])}); "
                f"frame objects present across {len(det_hits)} frame(s)."
            )
        elif det_hits:
            visual_vs_commentary = (
                f"{len(det_hits)} video frame(s) nearby (people/proxies detected), but no specific '{ev_type}' "
                "visual classification from generic model."
            )
        else:
            visual_vs_commentary = "No sampled video frames align inside ±4.0s of this speech segment."

        if aud_hits and (vis_hits or det_hits):
            audio_vs_visual = (
                f"Audio cues ({', '.join(a['event_type'] for a in aud_hits[:2])}) align temporally with "
                f"{len(det_hits)} visual frame(s) and {len(vis_hits)} action window(s)."
            )
        elif aud_hits:
            audio_vs_visual = f"Audio cues ({', '.join(a['event_type'] for a in aud_hits[:2])}) present without visual action confirmation."
        else:
            audio_vs_visual = "No strong crowd/impact acoustic peak aligned with visual timeline here."

        # Conservative verification status + explanation
        # NEVER confirm wicket/boundary/six/scoring event from commentary or crowd noise alone
        scoring_or_dismissal = ev_type in {"six", "boundary", "wicket", "catch", "run_out", "appeal"}
        independent_modalities = 1 + (1 if aud_hits else 0) + (1 if (vis_hits or cricket_ball_hits) else 0)

        if supports_verified_cricket and cricket_ball_hits and aud_hits and temporal_ctx == "current_event":
            status = "Confirmed"
            explanation = (
                "Confirmed: Cricket-specific visual object evidence, aligned acoustic signal, and live commentary agree."
            )
        elif independent_modalities >= 2 and temporal_ctx == "current_event" and not hl.get("is_low_confidence"):
            status = "Probable"
            explanation = (
                f"Probable ({independent_modalities} modalities aligned): Speech claim corroborated by "
                + ("acoustic cheer/impact" if aud_hits else "consecutive visual cue")
                + ("; held below Confirmed because cricket-specific ball/stumps verification is absent." if scoring_or_dismissal else ".")
            )
        else:
            status = "Experimental"
            explanation = (
                "Experimental: Uncorroborated single-modality commentary mention"
                + (f" ({'; '.join(conflicts[:2])})" if conflicts else "")
                + "."
            )

        base_conf = 0.50 + (0.14 if aud_hits else 0.0) + (0.12 if vis_hits else 0.0) - (0.10 if hl.get("is_low_confidence") else 0.0)
        cap = 0.86 if status == "Probable" else (0.95 if status == "Confirmed" else 0.65)
        conf = round(max(0.25, min(cap, base_conf)), 2)

        video_ev = (
            "; ".join(v.get("evidence", "") for v in vis_hits[:2])
            or (f"{len(det_hits)} frame(s) nearby (people/proxies; proxy_ball={len(proxy_ball_hits)})" if det_hits else "None aligned")
        )
        audio_ev = (
            "; ".join(f"{a['event_type']} (conf={a.get('confidence', 0):.2f})" for a in aud_hits[:2])
            or "None aligned"
        )
        orig_speech = f"[{st:.2f}s–{en:.2f}s] {hl.get('text', '')}"
        ai_meaning = ai_obj.get("plain_meaning", hl.get("claim_label", "Commentary topic matched."))

        events.append(
            UnifiedTimelineEvent(
                timestamp_sec=round(st, 2),
                start_sec=round(st, 2),
                end_sec=round(en, 2),
                event_name=ev_name,
                event_type=ev_type,
                verification_status=status,
                confidence=conf,
                video_evidence=video_ev,
                audio_evidence=audio_ev,
                original_commentary=orig_speech,
                ai_interpretation=ai_meaning,
                decision_explanation=explanation,
                visual_vs_commentary=visual_vs_commentary,
                audio_vs_visual=audio_vs_visual,
                conflicts_and_missing=conflicts,
                evidence_frame_path=_closest_frame_path(st),
                source="multimodal_fusion" if independent_modalities >= 2 else "speech_transcript",
                is_experimental=(status != "Confirmed"),
                raw_model_evidence={
                    "speech_keywords": hl.get("keywords", []),
                    "speech_low_confidence": bool(hl.get("is_low_confidence", False)),
                    "audio_raw": [{"event_type": a.get("event_type"), "confidence": a.get("confidence"), "source": a.get("source")} for a in aud_hits[:3]],
                    "visual_actions_raw": [{"label": v.get("action_label"), "confidence": v.get("confidence")} for v in vis_hits[:3]],
                    "yolo_proxy_ball_count": len(proxy_ball_hits),
                    "yolo_verified_ball_count": len(cricket_ball_hits),
                },
                commentary_reference=orig_speech,
                details=explanation,
            )
        )

    # 2. Temporal visual action candidates not already absorbed by commentary anchors
    for act in actions:
        a_st = float(act.get("start_sec", act.get("timestamp_sec", 0.0)))
        a_en = float(act.get("end_sec", a_st))
        key = (a_st, str(act.get("action_label", "")))
        if key in consumed_visual_keys:
            continue
        aud_hits = _nearby_audio(a_st, a_en, tol=3.0)
        for a in aud_hits:
            consumed_audio_keys.add((float(a["timestamp_sec"]), str(a.get("event_type", ""))))

        ev_type, ev_name = _map_action_to_event_type(act["action_label"])
        status = act.get("verification_status", "Probable" if aud_hits else "Experimental")
        if status == "Confirmed" and not supports_verified_cricket:
            status = "Probable"
        elif aud_hits and status == "Experimental":
            status = "Probable"

        conflicts: List[str] = []
        if not aud_hits:
            conflicts.append("No aligned crowd cheer or acoustic transient.")
        conflicts.append("No cricket-specific commentary keywords matched within ±4.0s.")

        explanation = (
            f"Visual temporal sequence ({act.get('temporal_window_frames', 1)} frames) corroborated by audio."
            if aud_hits
            else f"Experimental visual cue only from {act.get('source', 'temporal_motion_heuristic')}."
        )
        conf = round(min(0.82, float(act.get("confidence", 0.5)) + (0.08 if aud_hits else 0.0)), 2)

        events.append(
            UnifiedTimelineEvent(
                timestamp_sec=round(a_st, 2),
                start_sec=round(a_st, 2),
                end_sec=round(a_en, 2),
                event_name=ev_name,
                event_type=ev_type,
                verification_status=status,
                confidence=conf,
                video_evidence=act.get("evidence", ""),
                audio_evidence="; ".join(f"{a['event_type']} ({a.get('confidence', 0):.2f})" for a in aud_hits[:2]) or "None aligned",
                original_commentary="",
                ai_interpretation="Visual sequence candidate without explicit commentary event mention.",
                decision_explanation=explanation,
                visual_vs_commentary="Visual cue detected without matching cricket commentary keywords.",
                audio_vs_visual="Acoustic spike aligns with visual sequence." if aud_hits else "Audio calm near visual window.",
                conflicts_and_missing=conflicts,
                evidence_frame_path=_closest_frame_path(a_st),
                source="multimodal_fusion" if aud_hits else act.get("source", "vision_heuristic"),
                is_experimental=(status != "Confirmed"),
                raw_model_evidence={
                    "visual_actions_raw": [{"label": act.get("action_label"), "confidence": act.get("confidence")}],
                    "audio_raw": [{"event_type": a.get("event_type"), "confidence": a.get("confidence")} for a in aud_hits[:3]],
                },
                commentary_reference="",
                details=explanation,
            )
        )

    # 3. Remaining sound-event candidates not absorbed above
    for snd in sound_events:
        s_st = float(snd.get("timestamp_sec", 0.0))
        s_en = float(snd.get("end_sec", s_st))
        s_type = str(snd.get("event_type", ""))
        if (s_st, s_type) in consumed_audio_keys:
            continue
        if s_type in {"speech", "stadium_ambience", "stadium_noise", "other_acoustic_event"}:
            continue
        ev_type = "crowd_reaction" if ("crowd" in s_type or s_type == "applause") else s_type
        ev_name = ev_type.replace("_", " ").title() + " (Audio Only)"
        det_hits = _nearby_detections(s_st, s_en, tol=2.0)
        conflicts = ["No corroborating visual action window or cricket commentary claim."]
        if not det_hits:
            conflicts.append("No sampled video frame within ±2.0s of audio spike.")

        explanation = f"Experimental acoustic candidate from {snd.get('source', 'audio_energy_heuristic')}; audio alone cannot confirm match events."
        events.append(
            UnifiedTimelineEvent(
                timestamp_sec=round(s_st, 2),
                start_sec=round(s_st, 2),
                end_sec=round(s_en, 2),
                event_name=ev_name,
                event_type=ev_type,
                verification_status="Experimental",
                confidence=round(float(snd.get("confidence", 0.5)), 2),
                video_evidence=f"{len(det_hits)} nearby frame(s)" if det_hits else "None aligned",
                audio_evidence=f"{s_type} (conf={snd.get('confidence', 0):.2f}, {snd.get('source', 'audio')})",
                original_commentary="",
                ai_interpretation="Acoustic highlight candidate only; speech & vision did not corroborate a specific cricket event.",
                decision_explanation=explanation,
                visual_vs_commentary="Neither vision nor commentary produced a matched event.",
                audio_vs_visual="Acoustic spike occurred without visual action corroboration.",
                conflicts_and_missing=conflicts,
                evidence_frame_path=_closest_frame_path(s_st),
                source=snd.get("source", "audio_energy_heuristic"),
                is_experimental=True,
                raw_model_evidence={"audio_raw": [{"event_type": s_type, "confidence": snd.get("confidence"), "source": snd.get("source")}]},
                commentary_reference="",
                details=explanation,
            )
        )

    event_dicts = [e.to_dict() for e in sorted(events, key=lambda x: x.timestamp_sec)]
    status_counts: Dict[str, int] = {"Confirmed": 0, "Probable": 0, "Experimental": 0}
    for ev in event_dicts:
        st_lbl = ev["verification_status"]
        status_counts[st_lbl] = status_counts.get(st_lbl, 0) + 1

    # Also compute aligned multimodal frame snapshots if frames_manifest provided
    aligned_moments: List[Dict[str, Any]] = []
    segments = trans.get("segments", [])
    nlp_sentences = (trans.get("commentary_nlp") or {}).get("sentence_interpretations", [])
    for item in frames_manifest or []:
        s_idx = item["sample_index"]
        ts = float(item["timestamp_sec"])
        det_rec = det_by_idx.get(s_idx, {})
        trk_rec = trk_by_idx.get(s_idx, {})
        overlapping_speech = [
            seg["text"]
            for seg in segments
            if (not seg.get("is_hallucinated"))
            and (float(seg["start_sec"]) <= ts <= float(seg["end_sec"]) or abs(float(seg["start_sec"]) - ts) <= 1.2)
        ]
        nearby_ai = [
            it["ai_interpretation"]["plain_meaning"]
            for it in nlp_sentences
            if float(it["start_sec"]) <= ts <= float(it["end_sec"]) or abs(float(it["start_sec"]) - ts) <= 1.5
        ]
        nearby_snd = [
            f"{s['event_type']} ({s.get('confidence', 0):.2f})"
            for s in sound_events
            if float(s.get("timestamp_sec", 0.0)) - 1.5 <= ts <= float(s.get("end_sec", s.get("timestamp_sec", 0.0))) + 1.5
            and s.get("event_type") != "speech"
        ]
        nearby_events = [
            ev["event_type"]
            for ev in event_dicts
            if ev["start_sec"] - 1.0 <= ts <= ev["end_sec"] + 1.0
        ]
        aligned_moments.append(
            {
                "sample_index": s_idx,
                "timestamp_sec": ts,
                "frame_path": item["path"],
                "player_count": det_rec.get("person_count", 0),
                "active_tracks": trk_rec.get("active_tracks", 0),
                "sound_events": "; ".join(nearby_snd[:3]),
                "original_speech": " | ".join(overlapping_speech),
                "ai_interpretation": " | ".join(nearby_ai[:2]),
                "candidate_events": nearby_events,
                # Legacy key alias
                "speech_context": " | ".join(overlapping_speech),
            }
        )

    return {
        "disclaimer": (
            "Candidate events are categorized as Confirmed, Probable, or Experimental. Wickets, boundaries, "
            "sixes, and scoring events are NEVER automatically confirmed from commentary or crowd noise alone."
        ),
        "event_count": len(event_dicts),
        "verification_counts": status_counts,
        "conflict_count": sum(1 for e in event_dicts if e.get("conflicts_and_missing")),
        "events": event_dicts,
        "aligned_moments": aligned_moments,
    }
