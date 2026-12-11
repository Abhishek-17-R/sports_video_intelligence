"""Honest cricket match scorecard, team identification, broadcast overlay strip capture, and winner-cue extraction."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2

_TEAM_ALIASES = {
    "india": "India",
    "ind": "India",
    "pakistan": "Pakistan",
    "pak": "Pakistan",
    "australia": "Australia",
    "aus": "Australia",
    "england": "England",
    "eng": "England",
    "south africa": "South Africa",
    "new zealand": "New Zealand",
    "sri lanka": "Sri Lanka",
    "bangladesh": "Bangladesh",
    "west indies": "West Indies",
    "afghanistan": "Afghanistan",
    "rcb": "Royal Challengers Bangalore (RCB)",
    "royal challengers": "Royal Challengers Bangalore (RCB)",
    "royal challenges": "Royal Challengers Bangalore (RCB)",
    "bangalore": "Royal Challengers Bangalore (RCB)",
    "gujarat lions": "Gujarat Lions",
    "good red lines": "Gujarat Lions",
    "pune warriors": "Pune Warriors India",
    "sunrisers": "Sunrisers Hyderabad (SRH)",
    "srh": "Sunrisers Hyderabad (SRH)",
    "delhi daredevils": "Delhi Daredevils",
    "kings xi": "Kings XI Punjab",
    "rajasthan royals": "Rajasthan Royals",
    "csk": "Chennai Super Kings (CSK)",
    "mi": "Mumbai Indians (MI)",
    "kkr": "Kolkata Knight Riders (KKR)",
}

_SCORE_CUES_RE = re.compile(
    r"\b(\d{1,3}\s*(?:/|for|-)\s*\d{1,2}|\d{1,3}\s+from\s+\d{1,3}|\d{1,3}\s+runs?|need(?:s|ed)?\s+(?:\d+|one|two|three|four|six)\b|"
    r"target\s+(?:of\s+)?\d+|chase(?:d|s|ing)?)\b",
    re.IGNORECASE,
)
_OVER_CUES_RE = re.compile(r"\b(\d{1,2}\.\d\s+overs?|\d{1,2}(?:st|nd|rd|th)?\s+over|final\s+over|last\s+over|powerplay)\b", re.IGNORECASE)
_RESULT_WIN_RE = re.compile(
    r"\b(?:won\s+by\s+\d+\s+(?:runs?|wickets?)|(?:india|pakistan|australia|england|rcb|csk|south\s+africa|new\s+zealand)\s+"
    r"(?:win|wins|won|victorious|just\s+need(?:ed)?\s+\w+|bounce(?:d)?\s+back|bound['’]?s?\s+back)|"
    r"great\s+win|sealed\s+(?:the\s+)?win|it['’]?s\s+all\s+over|match\s+winner|stunning\s+performance)\b",
    re.IGNORECASE,
)


def _extract_teams_from_filename(filename: str) -> List[str]:
    low = filename.lower()
    hits: List[tuple[int, str]] = []
    seen: set[str] = set()
    for key in sorted(_TEAM_ALIASES.keys(), key=len, reverse=True):
        m = re.search(rf"(?<![a-z]){re.escape(key)}(?![a-z])", low)
        if m:
            canon = _TEAM_ALIASES[key]
            if canon not in seen:
                seen.add(canon)
                hits.append((m.start(), canon))
    hits.sort(key=lambda x: x[0])
    return [c for _, c in hits]


def _extract_scoreboard_strips(frames_manifest: List[Dict[str, Any]], output_dir: Optional[Path]) -> List[Dict[str, Any]]:
    """Crop bottom broadcast scoreboard overlay strips (y >= 0.80*H) from up to 4 representative frames."""
    if not frames_manifest or output_dir is None:
        return []
    readable = [f for f in frames_manifest if f.get("path") and Path(str(f["path"])).exists()]
    if not readable:
        return []

    n = len(readable)
    indices = sorted({0, max(0, n // 3), max(0, (2 * n) // 3), n - 1})[:4]
    out_dir = Path(output_dir) / "scoreboard_strips"
    out_dir.mkdir(parents=True, exist_ok=True)
    strips: List[Dict[str, Any]] = []
    for idx in indices:
        item = readable[idx]
        ts_val = round(float(item.get("timestamp_sec", 0.0)), 2)
        dst = out_dir / f"scoreboard_t{ts_val:07.2f}s.jpg"
        if not dst.exists():
            img = cv2.imread(str(item["path"]))
            if img is None:
                continue
            h, w = img.shape[:2]
            y1 = int(0.80 * h)
            crop = img[y1:h, 0:w]
            if crop.size == 0:
                continue
            cv2.imwrite(str(dst), crop)
        strips.append(
            {
                "timestamp_sec": ts_val,
                "sample_index": item.get("sample_index", idx),
                "strip_path": str(dst),
                "source_frame_path": str(item["path"]),
            }
        )
    return strips


_BATTING_CONTEXT_RE = re.compile(
    r"\b(four|six|boundary|drive|pull|cut|sweep|lofted|shot|bat|batting|batter|batsman|runs?|fifty|hundred|century|strike)\b",
    re.IGNORECASE,
)
_BOWLING_WICKET_CONTEXT_RE = re.compile(
    r"\b(bowl(?:er|ing|ed)?|delivery|yorker|bouncer|wicket|caught|lbw|stumped|out|dismissed|over|spell|pace|spin)\b",
    re.IGNORECASE,
)


def _extract_filename_player_cues(filename: str) -> List[Dict[str, Any]]:
    """Extract canonical player name & title figure cues from video filename cleanly without fabricating stats."""
    from src.audio.commentary_nlp import extract_players_from_text

    stem = Path(str(filename or "")).stem.replace("_", " ").replace("-", " ")
    players = extract_players_from_text(stem)
    out: List[Dict[str, Any]] = []
    if not players:
        return out
    # Look for explicit title score figure like '47 17' right after player name in highlight filenames
    m_fig = re.search(r"\b(\d{1,3})\s+(\d{1,3})\b", stem)
    fig_str = f"{m_fig.group(1)} ({m_fig.group(2)}) [Filename title cue]" if m_fig else ""
    for p in players:
        out.append({"player_name": p, "figure_cue": fig_str, "source_filename": filename})
    return out


def build_player_scorecards(
    video_metadata: Optional[Dict[str, Any]],
    transcription: Optional[Dict[str, Any]],
    official_scorecard: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Aggregate canonical player commentary/metadata/official scorecard entries honestly."""
    from src.audio.commentary_nlp import canonicalize_player_name, extract_players_from_text

    meta = video_metadata or {}
    filename = str(meta.get("filename") or "")
    segments = (transcription or {}).get("segments", [])
    nlp_interps = ((transcription or {}).get("commentary_nlp") or {}).get("sentence_interpretations", [])

    by_player: Dict[str, Dict[str, Any]] = {}

    def _ensure(name: str) -> Dict[str, Any]:
        canon = canonicalize_player_name(name) or str(name).strip()
        if canon not in by_player:
            by_player[canon] = {
                "player_name": canon,
                "team_cue": "Unconfirmed (Audio/Title only)",
                "commentary_mentions": 0,
                "batting_shot_cues": 0,
                "bowling_wicket_cues": 0,
                "figure_cues": [],
                "timestamps_sec": [],
                "evidence_quotes": [],
                "from_filename": False,
                "official_stats": None,
            }
        return by_player[canon]

    # 1. Filename cues
    for fc in _extract_filename_player_cues(filename):
        rec = _ensure(fc["player_name"])
        rec["from_filename"] = True
        if fc["figure_cue"] and fc["figure_cue"] not in rec["figure_cues"]:
            rec["figure_cues"].append(fc["figure_cue"])

    # 2. Spoken Whisper segments (re-scans raw verbatim speech so expanded aliases work even on cached runs)
    seen_seg_player: set[tuple[str, float]] = set()
    for seg in segments:
        if seg.get("is_hallucinated"):
            continue
        txt = str(seg.get("text", "")).strip()
        ts = round(float(seg.get("start_sec", 0.0)), 2)
        for p_name in extract_players_from_text(txt):
            key = (p_name, ts)
            if key in seen_seg_player:
                continue
            seen_seg_player.add(key)
            rec = _ensure(p_name)
            rec["commentary_mentions"] += 1
            rec["timestamps_sec"].append(ts)
            is_bat = bool(_BATTING_CONTEXT_RE.search(txt))
            is_bowl = bool(_BOWLING_WICKET_CONTEXT_RE.search(txt))
            if is_bat:
                rec["batting_shot_cues"] += 1
            if is_bowl:
                rec["bowling_wicket_cues"] += 1
            figs = _SCORE_CUES_RE.findall(txt)
            for fg in figs:
                fg_s = f"{fg} [ASR @ {ts:.1f}s]"
                if fg_s not in rec["figure_cues"]:
                    rec["figure_cues"].append(fg_s)
            tags = []
            if is_bat:
                tags.append("Batting/Shot cue")
            if is_bowl:
                tags.append("Bowling/Wicket cue")
            if figs:
                tags.append("Score cue")
            if not tags:
                tags.append("Mention")
            rec["evidence_quotes"].append(
                {"timestamp_sec": ts, "quote": txt, "cue_tags": ", ".join(tags)}
            )

    # Also merge any precomputed NLP entities if not already counted from segments
    for it in nlp_interps:
        ts = round(float(it.get("start_sec", 0.0)), 2)
        txt = str(it.get("original_text", "")).strip()
        for raw_p in it.get("ai_interpretation", {}).get("players_mentioned", []):
            p_name = canonicalize_player_name(raw_p)
            if p_name and (p_name, ts) not in seen_seg_player:
                seen_seg_player.add((p_name, ts))
                rec = _ensure(p_name)
                rec["commentary_mentions"] += 1
                rec["timestamps_sec"].append(ts)
                rec["evidence_quotes"].append(
                    {"timestamp_sec": ts, "quote": txt, "cue_tags": "Commentary NLP"}
                )

    # 3. Optional verified official external scorecard (.scorecard.json sidecar)
    if isinstance(official_scorecard, dict):
        for entry in official_scorecard.get("players", []) or []:
            pname = str(entry.get("name") or entry.get("player_name") or "").strip()
            if not pname:
                continue
            rec = _ensure(pname)
            rec["official_stats"] = entry
            if entry.get("team"):
                rec["team_cue"] = str(entry["team"])

    scorecards: List[Dict[str, Any]] = []
    for rec in sorted(
        by_player.values(),
        key=lambda r: (1 if r["official_stats"] else 0, r["commentary_mentions"], 1 if r["from_filename"] else 0),
        reverse=True,
    ):
        bat_c = rec["batting_shot_cues"]
        bowl_c = rec["bowling_wicket_cues"]
        if bat_c > 0 and bowl_c > 0:
            role_cue = "Batting & Bowling cues"
        elif bat_c > 0:
            role_cue = "Batting / Shot cues"
        elif bowl_c > 0:
            role_cue = "Bowling / Wicket cues"
        elif rec["from_filename"]:
            role_cue = "Highlight Subject (Title cue)"
        else:
            role_cue = "Commentary Mention"

        if rec["official_stats"]:
            off = rec["official_stats"]
            runs = off.get("runs", "-")
            balls = off.get("balls", "-")
            wkts = off.get("wickets", "-")
            figures_str = f"Runs: {runs} ({balls}b) | Wkts: {wkts}"
            provenance = "Verified External Scorecard"
        elif rec["figure_cues"]:
            figures_str = "; ".join(rec["figure_cues"][:3])
            provenance = (
                "Filename + Audio Cue Only (OCR unavailable)"
                if rec["from_filename"]
                else "Audio Commentary Cue Only (OCR unavailable)"
            )
        elif rec["from_filename"]:
            figures_str = "Mentioned in clip title (live runs require OCR)"
            provenance = "Filename + Audio Cue Only (Not Official Stats)"
        else:
            figures_str = "Unavailable (OCR required for live broadcast runs)"
            provenance = "Audio Commentary Cue Only (Not Official Stats)"

        ts_sorted = sorted(set(rec["timestamps_sec"]))
        scorecards.append(
            {
                "player_name": rec["player_name"],
                "team_cue": rec["team_cue"],
                "role_cues": role_cue,
                "score_figures": figures_str,
                "commentary_mentions": rec["commentary_mentions"],
                "batting_shot_cues": bat_c,
                "bowling_wicket_cues": bowl_c,
                "first_mention_sec": ts_sorted[0] if ts_sorted else None,
                "timestamps_preview": ", ".join(f"{t:.1f}s" for t in ts_sorted[:5]) or ("Title" if rec["from_filename"] else "-"),
                "timestamps_sec": ts_sorted,
                "provenance": provenance,
                "evidence_quotes": rec["evidence_quotes"],
            }
        )
    return scorecards


def aggregate_all_players_across_matches(processed_root: Path) -> List[Dict[str, Any]]:
    """Aggregate detected Players & Scorecard rows across every unique processed match video."""
    import json

    root = Path(processed_root)
    if not root.exists():
        return []

    best_by_video: Dict[str, tuple[tuple[int, int, int, float], Dict[str, Any]]] = {}
    for ar_path in root.rglob("analysis_result.json"):
        try:
            d = json.loads(ar_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        vid = str(d.get("video_id") or ar_path.parent.name)
        if vid.startswith(("synthetic_", "uniform_sync_")):
            continue
        tr = d.get("audio", {}).get("transcription", {})
        ss = d.get("semantic_search", {})
        score_key = (
            1 if tr.get("status") == "ok" else 0,
            int(tr.get("segment_count", 0)),
            1 if ss.get("status") == "ok" else 0,
            float(ar_path.stat().st_mtime),
        )
        if vid not in best_by_video or score_key > best_by_video[vid][0]:
            best_by_video[vid] = (score_key, d)

    out_rows: List[Dict[str, Any]] = []
    for vid, (_sk, d) in sorted(best_by_video.items()):
        meta = d.get("video_metadata", {})
        tr = d.get("audio", {}).get("transcription", {})
        msc = d.get("cricket_analytics", {}).get("match_result_scorecard") or analyze_match_scorecard_and_result(
            video_metadata=meta, transcription=tr
        )
        cards = build_player_scorecards(
            video_metadata=meta,
            transcription=tr,
            official_scorecard=msc.get("official_scorecard"),
        )
        teams = " vs ".join(msc.get("teams_identified", [])[:2]) or "Unidentified"
        for card in cards:
            out_rows.append(
                {
                    "Player": card["player_name"],
                    "Match Video": meta.get("filename", vid),
                    "Match Teams": teams,
                    "Role / Cues": card["role_cues"],
                    "Score / Figure Cues": card["score_figures"],
                    "Mentions": card["commentary_mentions"],
                    "Batting Cues": card["batting_shot_cues"],
                    "Bowling/Wicket Cues": card["bowling_wicket_cues"],
                    "Timestamps": card["timestamps_preview"],
                    "Provenance": card["provenance"],
                }
            )
    out_rows.sort(key=lambda r: (r["Mentions"], r["Batting Cues"] + r["Bowling/Wicket Cues"]), reverse=True)
    return out_rows


def analyze_match_scorecard_and_result(
    video_metadata: Optional[Dict[str, Any]],
    transcription: Optional[Dict[str, Any]],
    frames_manifest: Optional[List[Dict[str, Any]]] = None,
    previews_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Summarize teams, commentary score/over cues, winner mentions, and broadcast scoreboard strips honestly.

    Never fabricates runs, wickets, official scorecard tables, or final match winners.
    """
    meta = video_metadata or {}
    filename = str(meta.get("filename") or "")
    segments = (transcription or {}).get("segments", [])
    duration_sec = float(meta.get("duration_sec", 0.0) or 0.0)

    title_teams = _extract_teams_from_filename(filename)

    team_mention_counts: Dict[str, int] = {t: 0 for t in title_teams}
    score_cues: List[Dict[str, Any]] = []
    over_cues: List[Dict[str, Any]] = []
    winner_cues: List[Dict[str, Any]] = []
    player_mention_counts: Dict[str, int] = {}

    from src.audio.commentary_nlp import canonicalize_player_name, extract_players_from_text

    nlp_interps = ((transcription or {}).get("commentary_nlp") or {}).get("sentence_interpretations", [])
    for it in nlp_interps:
        ai = it.get("ai_interpretation", {})
        for pl in ai.get("players_mentioned", []):
            canon_p = canonicalize_player_name(pl)
            if canon_p:
                player_mention_counts[canon_p] = player_mention_counts.get(canon_p, 0) + 1
        for tm in ai.get("teams_mentioned", []):
            canon = _TEAM_ALIASES.get(tm.lower(), tm)
            team_mention_counts[canon] = team_mention_counts.get(canon, 0) + 1

    seen_seg_mentions: set[tuple[str, float]] = set()
    for seg in segments:
        if seg.get("is_hallucinated"):
            continue
        txt = str(seg.get("text", "")).strip()
        ts = round(float(seg.get("start_sec", 0.0)), 2)

        for p_name in extract_players_from_text(txt):
            if (p_name, ts) not in seen_seg_mentions:
                seen_seg_mentions.add((p_name, ts))
                player_mention_counts[p_name] = player_mention_counts.get(p_name, 0) + 1

        for key, canon in _TEAM_ALIASES.items():
            if len(key) <= 3:
                if re.search(rf"\b{re.escape(key)}\b", txt, re.IGNORECASE):
                    team_mention_counts[canon] = team_mention_counts.get(canon, 0) + 1
            elif key in txt.lower():
                team_mention_counts[canon] = team_mention_counts.get(canon, 0) + 1

        sc_hits = _SCORE_CUES_RE.findall(txt)
        if sc_hits:
            score_cues.append({"timestamp_sec": ts, "cues": ", ".join(sorted(set(sc_hits))), "commentary_quote": txt})

        ov_hits = _OVER_CUES_RE.findall(txt)
        if ov_hits:
            over_cues.append({"timestamp_sec": ts, "overs_cue": ", ".join(sorted(set(ov_hits))), "commentary_quote": txt})

        win_hits = _RESULT_WIN_RE.findall(txt)
        if win_hits:
            winner_cues.append(
                {
                    "timestamp_sec": ts,
                    "matched_phrase": ", ".join(sorted(set(win_hits))),
                    "in_closing_stage": bool(duration_sec > 0 and ts >= 0.80 * duration_sec),
                    "commentary_quote": txt,
                }
            )

    if len(title_teams) >= 2:
        all_teams = title_teams
    else:
        mentioned = [t for t, cnt in sorted(team_mention_counts.items(), key=lambda kv: kv[1], reverse=True) if cnt >= 2]
        all_teams = list(dict.fromkeys(title_teams + mentioned)) or title_teams or [t for t, _ in sorted(team_mention_counts.items(), key=lambda kv: kv[1], reverse=True)][:2]

    # Check if an external verified scorecard JSON exists next to input video
    official_scorecard: Optional[Dict[str, Any]] = None
    file_path = meta.get("file_path")
    if file_path:
        sc_sidecar = Path(file_path).with_suffix(".scorecard.json")
        if sc_sidecar.exists():
            try:
                import json

                official_scorecard = json.loads(sc_sidecar.read_text(encoding="utf-8"))
            except Exception:
                official_scorecard = None

    scoreboard_strips = _extract_scoreboard_strips(frames_manifest or [], previews_dir)

    if official_scorecard:
        winner_status = "Verified (External Official Scorecard)"
        winner_summary = str(official_scorecard.get("result_summary") or official_scorecard.get("winner") or "Loaded from scorecard sidecar.")
    elif winner_cues:
        late_cues = [w for w in winner_cues if w["in_closing_stage"]]
        focus_cue = late_cues[-1] if late_cues else winner_cues[-1]
        winner_status = "Unverified Commentary Cue Only (OCR & Official Scorecard Unavailable)"
        winner_summary = (
            f"Candidate result/win commentary at t={focus_cue['timestamp_sec']:.1f}s: "
            f"\"{focus_cue['commentary_quote']}\" — requires broadcast scoreboard visual confirmation or official scorecard."
        )
    else:
        winner_status = "Not Determined from Analyzed Clip"
        winner_summary = (
            "No explicit match-winner or end-of-match result statement was verified in speech transcripts, "
            "and local scoreboard OCR is unavailable. Winner and full batting/bowling scorecard totals are never fabricated."
        )

    player_scorecards = build_player_scorecards(
        video_metadata=meta,
        transcription=transcription,
        official_scorecard=official_scorecard,
    )
    top_players = [
        {"player_name": p["player_name"], "commentary_mentions": p["commentary_mentions"], "note": "Audio/Title mention count only (NOT track ID identity or runs)"}
        for p in player_scorecards
    ]

    return {
        "official_result_verified": bool(official_scorecard),
        "ocr_available": False,
        "teams_identified": all_teams,
        "title_teams": title_teams,
        "team_mention_counts": team_mention_counts,
        "winner_status": winner_status,
        "winner_summary": winner_summary,
        "winner_result_cues": winner_cues,
        "score_progression_cues": score_cues,
        "over_cues": over_cues,
        "player_commentary_mentions": top_players,
        "player_scorecards": player_scorecards,
        "scoreboard_strips": scoreboard_strips,
        "official_scorecard": official_scorecard,
        "disclaimer": (
            "Team/score/winner insights combine filename metadata, verbatim Whisper commentary cues, and cropped lower-third "
            "broadcast scoreboard strips. Official final scores and winning margins are NOT claimed unless a verified "
            "external `.scorecard.json` file is supplied."
        ),
    }


def summarize_all_processed_matches(processed_root: Path) -> List[Dict[str, Any]]:
    """Aggregate match result, teams, scorecard cues, detections, and CLIP status across all processed videos."""
    import json

    root = Path(processed_root)
    if not root.exists():
        return []

    best_by_video: Dict[str, tuple[tuple[int, int, int, float], Dict[str, Any]]] = {}
    for ar_path in root.rglob("analysis_result.json"):
        try:
            d = json.loads(ar_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        vid = str(d.get("video_id") or ar_path.parent.name)
        if vid.startswith(("synthetic_", "uniform_sync_")):
            continue
        tr = d.get("audio", {}).get("transcription", {})
        ss = d.get("semantic_search", {})
        score_key = (
            1 if tr.get("status") == "ok" else 0,
            int(tr.get("segment_count", 0)),
            1 if ss.get("status") == "ok" else 0,
            float(ar_path.stat().st_mtime),
        )
        if vid not in best_by_video or score_key > best_by_video[vid][0]:
            best_by_video[vid] = (score_key, d)

    rows: List[Dict[str, Any]] = []
    for vid, (_sk, d) in sorted(best_by_video.items()):
        meta = d.get("video_metadata", {})
        stats = d.get("statistics", {})
        tr = d.get("audio", {}).get("transcription", {})
        ss = d.get("semantic_search", {})
        msc = d.get("cricket_analytics", {}).get("match_result_scorecard")
        if not msc:
            prev_dir = d.get("workspace", {}).get("previews_dir")
            msc = analyze_match_scorecard_and_result(
                video_metadata=meta,
                transcription=tr,
                frames_manifest=None,
                previews_dir=Path(prev_dir) if isinstance(prev_dir, str) else None,
            )
        teams = msc.get("teams_identified", [])
        p_cards = msc.get("player_scorecards") or build_player_scorecards(
            video_metadata=meta,
            transcription=tr,
            official_scorecard=msc.get("official_scorecard"),
        )
        players_preview = ", ".join(p["player_name"] for p in p_cards[:5]) or "None identified in audio"
        rows.append(
            {
                "Match Video": meta.get("filename", vid),
                "Duration (s)": round(float(meta.get("duration_sec", 0.0) or 0.0), 1),
                "Teams Identified": " vs ".join(teams[:2]) if len(teams) >= 2 else (teams[0] if teams else "Unidentified"),
                "Players Detected": players_preview,
                "Winner / Result Status": msc.get("winner_status", "Not determined"),
                "Result / Cue Summary": msc.get("winner_summary", "")[:140],
                "Score Cues": len(msc.get("score_progression_cues", [])),
                "Transcript Segs": tr.get("segment_count", 0),
                "Detections": stats.get("total_detections", 0),
                "CLIP Indexed": ss.get("indexed_count", 0) if ss.get("status") == "ok" else 0,
            }
        )
    return rows
