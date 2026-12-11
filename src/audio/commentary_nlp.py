"""Separate NLP interpretation layer for spoken cricket commentary.

Strictly separates verbatim ASR speech from AI-generated interpretations and never
modifies the original transcript words.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

# 14 requested cricket insight categories + keyword/regex matchers
_INSIGHT_PATTERNS: Dict[str, Tuple[str, re.Pattern[str]]] = {
    "ball_delivery": (
        "Ball Delivery",
        re.compile(
            r"\b(yorker|bouncer|full\s+toss|good\s+length|short\s+ball|length\s+ball|googly|doosra|"
            r"inswinger|outswinger|off\s+cutter|leg\s+cutter|slower\s+ball|no[\s-]ball|wide(?:\s+ball)?|"
            r"free\s+hit|beaming|delivery|seamer|spin(?:ner)?)\b",
            re.IGNORECASE,
        ),
    ),
    "batting_shots": (
        "Batting Shots",
        re.compile(
            r"\b(cover\s+drive|straight\s+drive|on\s+drive|off\s+drive|pull\s+shot|hook\s+shot|"
            r"cut\s+shot|square\s+cut|late\s+cut|upper\s+cut|reverse\s+sweep|sweep\s+shot|slog\s+sweep|"
            r"defensive\s+shot|forward\s+defense|backfoot\s+defense|lofted|scoop|ramp\s+shot|flick|"
            r"glance|edged|inside\s+edge|outside\s+edge|drive|pull|sweep)\b",
            re.IGNORECASE,
        ),
    ),
    "boundaries": (
        "Boundaries (Four)",
        re.compile(r"\b(boundary|four\s+runs|hit\s+for\s+four|racing\s+away\s+for\s+four|another\s+four|crashes\s+for\s+four|to\s+the\s+fence|rope)\b", re.IGNORECASE),
    ),
    "sixes": (
        "Sixes",
        re.compile(r"\b(huge\s+six|massive\s+six|sixer|maximum|hit\s+for\s+six|into\s+the\s+crowd|over\s+the\s+rope|six\s+runs|sailed\s+over)\b", re.IGNORECASE),
    ),
    "wickets": (
        "Wickets / Dismissals",
        re.compile(r"\b(wicket|clean\s+bowled|bowled\s+him|bowled|lbw|stumped|timber|middle\s+stump|off\s+stump|leg\s+stump|depart(?:s|ed)?|gone!|out!|dismissed|hat-trick)\b", re.IGNORECASE),
    ),
    "catches": (
        "Catches",
        re.compile(r"\b(caught\s+behind|caught\s+and\s+bowled|caught|catch|simple\s+catch|screamer|diving\s+catch|dropped\s+catch|slip\s+catch)\b", re.IGNORECASE),
    ),
    "run_outs": (
        "Run-Outs",
        re.compile(r"\b(run[\s-]out|direct\s+hit|short\s+of\s+(?:his|her|the)\s+ground|crease|third\s+umpire)\b", re.IGNORECASE),
    ),
    "fielding_actions": (
        "Fielding Actions",
        re.compile(r"\b(diving\s+stop|dive|fielding|throw|relay\s+throw|misfield|overthrow|boundary\s+save|pickup|chase|fielder|wicketkeeper|keeper)\b", re.IGNORECASE),
    ),
    "appeals": (
        "Appeals & Reviews",
        re.compile(r"\b(appeal|loud\s+appeal|howzat|how\s+is\s+that|umpire|drs|review|ball[\s-]tracking|ultra[\s-]edge|snicko|decision\s+pending)\b", re.IGNORECASE),
    ),
}

_SCORE_RE = re.compile(r"\b(\d{1,3}\s*(?:/|for)\s*\d{1,2}|\d{1,3}\s+runs?)\b", re.IGNORECASE)
_OVERS_RE = re.compile(r"\b(\d{1,2}\.\d\s+overs?|\d{1,2}(?:st|nd|rd|th)?\s+over|powerplay|death\s+overs)\b", re.IGNORECASE)
_BOWLING_STATS_RE = re.compile(
    r"\b(\d{1,2}\s*(?:/|for)\s*\d{1,3}\s+in\s+\d+(?:\.\d)?\s+overs?|economy\s+(?:rate\s+)?\d+(?:\.\d+)?|\d{2,3}\s*(?:kph|kmph|mph))\b",
    re.IGNORECASE,
)

_KNOWN_TEAM_PATTERNS = re.compile(
    r"\b(India|Pakistan|Australia|England|South\s+Africa|New\s+Zealand|Sri\s+Lanka|Bangladesh|West\s+Indies|"
    r"Afghanistan|Ireland|Zimbabwe|Netherlands|RCB|Royal\s+Challengers|CSK|Super\s+Kings|MI|Mumbai\s+Indians|"
    r"KKR|Knight\s+Riders|DC|SRH|RR|PBKS|GT|LSG)\b",
    re.IGNORECASE,
)

# Known cricket players (including common Whisper phonetic transcriptions) -> canonical mapping
_COMMON_CRICKET_PLAYERS = re.compile(
    r"\b(Virat\s+Kohli|Virat\s+Cole|Kohli|Virat|Rohit\s+Sharma|Rohit|Babar\s+Azam|Babar|"
    r"Mohammad\s+Rizwan|Rizwan|AB\s+de\s+Villiers|de\s+Villiers|Devilleus|Debenias|"
    r"MS\s+Dhoni|Dhoni|Hardik\s+Pandya|Pandya|Jasprit\s+Bumrah|Bumrah|Ravichandran\s+Ashwin|Ashwin|"
    r"Shaheen\s+Afridi|Shaheen|Naseem\s+Shah|Naseem|Shadab\s+Khan|Shadab|Haris\s+Rauf|Rauf|Iftikhar|"
    r"Steve\s+Smith|David\s+Warner|Warner|Pat\s+Cummins|Cummins|Mitchell\s+Starc|Starc|Glenn\s+Maxwell|Maxwell|"
    r"Mitchell\s+Marsh|Mitch\s+Marsh|Marsh|Sam\s+Harper|Lockie\s+Shaw|Joel\s+Davies|"
    r"Jos\s+Buttler|Buttler|Butler|Phil\s+Salt|Salt|Jacob\s+Bethell|Bethell|Bethel|"
    r"Ben\s+Stokes|Stokes|Jofra\s+Archer|Archer|Sam\s+Curran|Sam\s+Curren|Curran|Donovan\s+Ferreira|Luke\s+Wood|"
    r"Rashid\s+Khan|Suryakumar|Shubman\s+Gill|Gill|KL\s+Rahul|"
    r"Chris\s+Gayle|Gayle|Gail|Shane\s+Watson|Watson|Shahid\s+Afridi|Afridi|Dale\s+Steyn|Dale\s+Stain|Steyn)\b",
    re.IGNORECASE,
)

_PLAYER_CANONICAL_MAP: Dict[str, str] = {
    "virat kohli": "Virat Kohli",
    "virat cole": "Virat Kohli",
    "kohli": "Virat Kohli",
    "virat": "Virat Kohli",
    "rohit sharma": "Rohit Sharma",
    "rohit": "Rohit Sharma",
    "babar azam": "Babar Azam",
    "babar": "Babar Azam",
    "mohammad rizwan": "Mohammad Rizwan",
    "rizwan": "Mohammad Rizwan",
    "ab de villiers": "AB de Villiers",
    "de villiers": "AB de Villiers",
    "devilleus": "AB de Villiers",
    "debenias": "AB de Villiers",
    "ms dhoni": "MS Dhoni",
    "dhoni": "MS Dhoni",
    "hardik pandya": "Hardik Pandya",
    "pandya": "Hardik Pandya",
    "jasprit bumrah": "Jasprit Bumrah",
    "bumrah": "Jasprit Bumrah",
    "ravichandran ashwin": "Ravichandran Ashwin",
    "ashwin": "Ravichandran Ashwin",
    "shaheen afridi": "Shaheen Afridi",
    "shaheen": "Shaheen Afridi",
    "afridi": "Shaheen Afridi",
    "shahid afridi": "Shahid Afridi",
    "naseem shah": "Naseem Shah",
    "naseem": "Naseem Shah",
    "shadab khan": "Shadab Khan",
    "shadab": "Shadab Khan",
    "haris rauf": "Haris Rauf",
    "rauf": "Haris Rauf",
    "iftikhar": "Iftikhar Ahmed",
    "steve smith": "Steve Smith",
    "david warner": "David Warner",
    "warner": "David Warner",
    "pat cummins": "Pat Cummins",
    "cummins": "Pat Cummins",
    "mitchell starc": "Mitchell Starc",
    "starc": "Mitchell Starc",
    "glenn maxwell": "Glenn Maxwell",
    "maxwell": "Glenn Maxwell",
    "mitchell marsh": "Mitchell Marsh",
    "mitch marsh": "Mitchell Marsh",
    "marsh": "Mitchell Marsh",
    "sam harper": "Sam Harper",
    "lockie shaw": "Lockie Shaw",
    "joel davies": "Joel Davies",
    "jos buttler": "Jos Buttler",
    "buttler": "Jos Buttler",
    "butler": "Jos Buttler",
    "phil salt": "Phil Salt",
    "salt": "Phil Salt",
    "jacob bethell": "Jacob Bethell",
    "bethell": "Jacob Bethell",
    "bethel": "Jacob Bethell",
    "ben stokes": "Ben Stokes",
    "stokes": "Ben Stokes",
    "jofra archer": "Jofra Archer",
    "archer": "Jofra Archer",
    "sam curran": "Sam Curran",
    "sam curren": "Sam Curran",
    "curran": "Sam Curran",
    "donovan ferreira": "Donovan Ferreira",
    "luke wood": "Luke Wood",
    "rashid khan": "Rashid Khan",
    "suryakumar": "Suryakumar Yadav",
    "shubman gill": "Shubman Gill",
    "gill": "Shubman Gill",
    "kl rahul": "KL Rahul",
    "chris gayle": "Chris Gayle",
    "gayle": "Chris Gayle",
    "gail": "Chris Gayle",
    "shane watson": "Shane Watson",
    "watson": "Shane Watson",
    "dale steyn": "Dale Steyn",
    "dale stain": "Dale Steyn",
    "steyn": "Dale Steyn",
}


def canonicalize_player_name(raw_name: str) -> str:
    """Normalize ASR/commentary player name variations into canonical player names."""
    cleaned = re.sub(r"\s+", " ", str(raw_name or "")).strip()
    if not cleaned:
        return ""
    return _PLAYER_CANONICAL_MAP.get(cleaned.lower(), cleaned.title())


def extract_players_from_text(text: str) -> List[str]:
    """Extract canonical cricket player names mentioned in a text string."""
    raw_hits = [m.group(0).strip() for m in _COMMON_CRICKET_PLAYERS.finditer(text or "")]
    return sorted({canonicalize_player_name(h) for h in raw_hits if canonicalize_player_name(h)})

_REPLAY_CUES = re.compile(r"\b(replay|replays|look\s+again|slow\s+motion|ultra[\s-]motion|check\s+that|review\s+again)\b", re.IGNORECASE)
_PAST_CUES = re.compile(r"\b(earlier|last\s+over|previous\s+ball|previous\s+over|last\s+match|used\s+to|in\s+20\d{2}|yesterday|had\s+scored|was\s+bowled)\b", re.IGNORECASE)
_PREDICTION_CUES = re.compile(
    r"\b(will\s+likely|will\s+(?:win|lose|need|try|bowl|bat|be)|going\s+to|(?:might|could|may)\s+(?:be|take|get|win|lose|hit|score|go|look|have)|"
    r"expect(?:ing)?|looking\s+to|should\s+chase|needs?\s+\d+\s+to\s+win|favor(?:ite)?s|probably|chances\s+are|predict)\b",
    re.IGNORECASE,
)
_OPINION_CUES = re.compile(r"\b(brilliant|magnificent|superb|terrible|poor\s+shot|what\s+a\s+shot|amazing|incredible|unbelievable|i\s+think|crucial|genius|wonderful)\b", re.IGNORECASE)


def _classify_temporal_context(text: str) -> str:
    if _REPLAY_CUES.search(text):
        return "replay"
    if _PAST_CUES.search(text):
        return "past_event"
    return "current_event"


def _classify_statement_type(text: str) -> str:
    if _PREDICTION_CUES.search(text):
        return "prediction"
    if _OPINION_CUES.search(text):
        return "opinion"
    return "factual_announcement"


def interpret_commentary_sentence(sentence_obj: Dict[str, Any]) -> Dict[str, Any]:
    """Generate a non-destructive NLP interpretation alongside exact verbatim commentary."""
    text = str(sentence_obj.get("text", "")).strip()
    start_sec = float(sentence_obj.get("start_sec", 0.0))
    end_sec = float(sentence_obj.get("end_sec", start_sec))

    matched_categories: List[str] = []
    matched_terms: Dict[str, List[str]] = {}
    for cat_key, (_label, pat) in _INSIGHT_PATTERNS.items():
        hits = sorted(set(m.group(0).strip() for m in pat.finditer(text)))
        if hits:
            matched_categories.append(cat_key)
            matched_terms[cat_key] = hits

    scores = sorted(set(m.group(0).strip() for m in _SCORE_RE.finditer(text)))
    overs = sorted(set(m.group(0).strip() for m in _OVERS_RE.finditer(text)))
    bowling_stats = sorted(set(m.group(0).strip() for m in _BOWLING_STATS_RE.finditer(text)))
    teams = sorted(set(m.group(0).strip() for m in _KNOWN_TEAM_PATTERNS.finditer(text)))
    players = sorted(set(m.group(0).strip() for m in _COMMON_CRICKET_PLAYERS.finditer(text)))
    canonical_players = extract_players_from_text(text)

    if scores:
        matched_categories.append("scores")
        matched_terms["scores"] = scores
    if overs:
        matched_categories.append("overs")
        matched_terms["overs"] = overs
    if bowling_stats:
        matched_categories.append("bowling_stats")
        matched_terms["bowling_stats"] = bowling_stats
    if teams:
        matched_terms["team_names"] = teams
    if players:
        matched_terms["player_names"] = players

    temporal_context = _classify_temporal_context(text)
    statement_type = _classify_statement_type(text)

    primary_action = matched_categories[0] if matched_categories else "general_commentary"
    summary_bits: List[str] = []
    if temporal_context == "replay":
        summary_bits.append("Discusses a match replay")
    elif temporal_context == "past_event":
        summary_bits.append("References an earlier match moment")
    else:
        summary_bits.append("Describes live/current play")

    if players:
        summary_bits.append(f"mentioning player(s): {', '.join(players)}")
    if teams:
        summary_bits.append(f"team(s): {', '.join(teams)}")
    if matched_categories:
        summary_bits.append(f"focusing on {', '.join(c.replace('_', ' ') for c in matched_categories[:4])}")
    else:
        summary_bits.append("providing general match context")
    if scores:
        summary_bits.append(f"score reference ({', '.join(scores)})")
    if overs:
        summary_bits.append(f"over context ({', '.join(overs)})")

    plain_meaning = "; ".join(summary_bits) + "."
    if sentence_obj.get("is_low_confidence"):
        plain_meaning += " Note: ASR confidence is low on this clip—verify audio before quoting."

    return {
        "start_sec": round(start_sec, 2),
        "end_sec": round(end_sec, 2),
        "original_text": text,  # Never modified
        "is_low_confidence": bool(sentence_obj.get("is_low_confidence", False)),
        "is_hallucinated": bool(sentence_obj.get("is_hallucinated", False)),
        "avg_logprob": sentence_obj.get("avg_logprob"),
        "ai_interpretation": {
            "what_commentator_said": text,
            "plain_meaning": plain_meaning,
            "discussed_actions_events": matched_categories or ["general_commentary"],
            "primary_topic": primary_action,
            "matched_terms": matched_terms,
            "players_mentioned": players,
            "canonical_players_mentioned": canonical_players,
            "teams_mentioned": teams,
            "scores_mentioned": scores,
            "overs_mentioned": overs,
            "bowling_stats_mentioned": bowling_stats,
            "temporal_context": temporal_context,
            "statement_type": statement_type,
            "source": "rule_nlp_commentary_analyzer",
            "verification_note": "AI NLP interpretation derived solely from spoken text; not visual or official proof.",
        },
    }


def analyze_commentary_nlp(sentences: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Run commentary understanding + extract structured cricket insights across 14 categories."""
    interpretations: List[Dict[str, Any]] = []
    structured_insights: List[Dict[str, Any]] = []
    category_counts: Dict[str, int] = {}

    display_map = {k: v[0] for k, v in _INSIGHT_PATTERNS.items()}
    display_map.update(
        {
            "player_names": "Player Names",
            "team_names": "Team Names",
            "scores": "Scores",
            "overs": "Overs",
            "bowling_stats": "Bowling Statistics",
        }
    )

    for sent in sentences:
        if sent.get("is_hallucinated"):
            continue
        interp = interpret_commentary_sentence(sent)
        interpretations.append(interp)
        ai = interp["ai_interpretation"]
        for cat_key, terms in ai["matched_terms"].items():
            label = display_map.get(cat_key, cat_key.replace("_", " ").title())
            category_counts[label] = category_counts.get(label, 0) + 1
            structured_insights.append(
                {
                    "timestamp_sec": interp["start_sec"],
                    "end_sec": interp["end_sec"],
                    "category": label,
                    "category_key": cat_key,
                    "matched_terms": ", ".join(terms),
                    "original_sentence": interp["original_text"],
                    "ai_meaning": ai["plain_meaning"],
                    "temporal_context": ai["temporal_context"],
                    "statement_type": ai["statement_type"],
                    "is_low_confidence": interp["is_low_confidence"],
                }
            )

    return {
        "disclaimer": (
            "Original spoken sentences reflect verbatim Faster-Whisper output; AI interpretations and cricket "
            "insights are extracted by deterministic NLP rules and do not constitute visual verification."
        ),
        "interpreted_sentence_count": len(interpretations),
        "insight_count": len(structured_insights),
        "category_counts": category_counts,
        "sentence_interpretations": interpretations,
        "structured_insights": structured_insights,
    }
