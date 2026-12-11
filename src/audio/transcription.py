"""CPU-compatible speech-to-text transcription using faster-whisper, sentence reconstruction, hallucination guards, and WER validation."""
from __future__ import annotations

import csv
import io
import json
import re
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from src.audio.commentary_nlp import analyze_commentary_nlp
from src.utils.logging_config import get_logger

logger = get_logger("audio.transcription")

_COMMENTARY_CLAIM_MAP = {
    "six": "Commentary claim: Six",
    "sixer": "Commentary claim: Six",
    "hit for six": "Commentary claim: Six",
    "maximum": "Commentary claim: Six",
    "boundary": "Commentary claim: Boundary",
    "four runs": "Commentary claim: Boundary / Four",
    "hit for four": "Commentary claim: Boundary / Four",
    "wicket": "Commentary claim: Wicket",
    "bowled": "Commentary claim: Wicket (Bowled)",
    "caught": "Commentary claim: Wicket (Caught)",
    "lbw": "Commentary claim: Wicket / Appeal (LBW)",
    "stumped": "Commentary claim: Wicket (Stumped)",
    "run out": "Commentary claim: Wicket (Run Out)",
    "appeal": "Commentary claim: Appeal",
    "umpire": "Commentary claim: Umpire / Decision",
    "drs": "Commentary claim: DRS Review",
    "no ball": "Commentary claim: No Ball",
    "wide ball": "Commentary claim: Wide Ball",
    "free hit": "Commentary claim: Free Hit",
    "yorker": "Commentary claim: Delivery (Yorker)",
    "bouncer": "Commentary claim: Delivery (Bouncer)",
    "hat-trick": "Commentary claim: Hat-Trick",
    "powerplay": "Commentary claim: Powerplay",
    "innings": "Commentary claim: Innings",
    "century": "Commentary claim: Milestone (Century)",
    "half-century": "Commentary claim: Milestone (Half-Century)",
    "cover drive": "Commentary claim: Batting Shot (Cover Drive)",
    "pull shot": "Commentary claim: Batting Shot (Pull Shot)",
    "cut shot": "Commentary claim: Batting Shot (Cut Shot)",
    "sweep": "Commentary claim: Batting Shot (Sweep)",
    "reverse sweep": "Commentary claim: Batting Shot (Reverse Sweep)",
}

_COMMENTARY_KEYWORDS = tuple(_COMMENTARY_CLAIM_MAP.keys())

_WHISPER_HALLUCINATION_PHRASES = (
    "thank you for watching",
    "thanks for watching",
    "please subscribe",
    "like and subscribe",
    "subtitles by",
    "transcribed by",
    "amara.org",
    "mbc news",
    "all rights reserved",
)

_WHISPER_CACHE: Dict[str, Any] = {}


def _get_whisper_model(model_size: str, device: str) -> Any:
    cache_key = f"{model_size}:{device}"
    if cache_key in _WHISPER_CACHE:
        return _WHISPER_CACHE[cache_key]

    from faster_whisper import WhisperModel

    try:
        model = WhisperModel(model_size, device=device, compute_type="int8", local_files_only=True)
    except Exception:
        model = WhisperModel(model_size, device=device, compute_type="int8")

    _WHISPER_CACHE[cache_key] = model
    return model


def inspect_wav_audio(audio_path: Path) -> Dict[str, Any]:
    """Audit WAV sample rate, channels, duration, and signal level before transcription."""
    try:
        with wave.open(str(audio_path), "rb") as wf:
            sr = wf.getframerate()
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            n_frames = wf.getnframes()
        duration_sec = round(n_frames / float(sr), 3) if sr > 0 else 0.0
        return {
            "sample_rate": sr,
            "channels": channels,
            "sample_width_bytes": sampwidth,
            "duration_sec": duration_sec,
            "is_16khz_mono": (sr == 16000 and channels == 1),
        }
    except Exception as exc:
        return {"sample_rate": 0, "channels": 0, "duration_sec": 0.0, "is_16khz_mono": False, "error": str(exc)}


def _is_likely_hallucination(
    text: str,
    avg_logprob: float,
    no_speech_prob: float,
    compression_ratio: float = 1.0,
) -> tuple[bool, Optional[str]]:
    """Detect common Whisper silence hallucinations or degenerate repetition loops."""
    low = text.strip().lower()
    if not low:
        return True, "empty_text"
    for phrase in _WHISPER_HALLUCINATION_PHRASES:
        if phrase in low:
            return True, f"boilerplate_phrase:{phrase}"
    tokens = re.findall(r"\w+", low)
    if len(tokens) >= 6:
        unique_ratio = len(set(tokens)) / float(len(tokens))
        if unique_ratio <= 0.25:
            return True, f"excessive_token_repetition(unique_ratio={unique_ratio:.2f})"
    if compression_ratio > 2.4 and avg_logprob < -0.9:
        return True, f"high_compression_low_logprob(cr={compression_ratio:.2f})"
    if no_speech_prob > 0.78 and avg_logprob < -1.0:
        return True, f"likely_non_speech(nsp={no_speech_prob:.2f})"
    if avg_logprob < -1.35:
        return True, f"extremely_low_logprob({avg_logprob:.2f})"
    return False, None


def _normalize_sentence_punctuation(text: str) -> str:
    """Clean minor spacing punctuation artifacts without changing actual transcribed words."""
    s = re.sub(r"\s+([,.!?;:])", r"\1", text.strip())
    s = re.sub(r"\s{2,}", " ", s)
    if s and s[0].islower():
        s = s[0].upper() + s[1:]
    return s


def reconstruct_sentences_and_paragraphs(
    segments: Sequence[Dict[str, Any]],
    max_pause_gap_sec: float = 1.6,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Reconstruct coherent punctuated sentences and timed paragraphs while preserving raw ASR segments."""
    sentences: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = None

    for seg in segments:
        if seg.get("is_hallucinated"):
            continue
        raw_txt = str(seg.get("text", "")).strip()
        if not raw_txt:
            continue
        st = float(seg["start_sec"])
        en = float(seg["end_sec"])
        lp = float(seg.get("avg_logprob", -0.5))
        low_conf = bool(seg.get("is_low_confidence", False))

        if cur is None:
            cur = {
                "start_sec": st,
                "end_sec": en,
                "parts": [raw_txt],
                "segment_ids": [seg.get("id")],
                "logprobs": [lp],
                "any_low_conf": low_conf,
            }
        else:
            gap = st - cur["end_sec"]
            prev_text = cur["parts"][-1]
            ends_terminal = bool(re.search(r"[.!?]$", prev_text))
            # Avoid deduplicated boundary overlap repetition
            if raw_txt.lower() == prev_text.lower() and gap <= 1.0:
                cur["end_sec"] = max(cur["end_sec"], en)
                continue
            if not ends_terminal and 0.0 <= gap <= max_pause_gap_sec and len(" ".join(cur["parts"]).split()) < 42:
                cur["parts"].append(raw_txt)
                cur["end_sec"] = max(cur["end_sec"], en)
                cur["segment_ids"].append(seg.get("id"))
                cur["logprobs"].append(lp)
                cur["any_low_conf"] = cur["any_low_conf"] or low_conf
            else:
                joined = _normalize_sentence_punctuation(" ".join(cur["parts"]))
                if joined and not re.search(r"[.!?]$", joined):
                    joined += "."
                sentences.append(
                    {
                        "start_sec": round(cur["start_sec"], 2),
                        "end_sec": round(cur["end_sec"], 2),
                        "text": joined,
                        "segment_count": len(cur["parts"]),
                        "avg_logprob": round(float(np.mean(cur["logprobs"])), 3),
                        "is_low_confidence": cur["any_low_conf"],
                        "is_hallucinated": False,
                    }
                )
                cur = {
                    "start_sec": st,
                    "end_sec": en,
                    "parts": [raw_txt],
                    "segment_ids": [seg.get("id")],
                    "logprobs": [lp],
                    "any_low_conf": low_conf,
                }

    if cur is not None:
        joined = _normalize_sentence_punctuation(" ".join(cur["parts"]))
        if joined and not re.search(r"[.!?]$", joined):
            joined += "."
        sentences.append(
            {
                "start_sec": round(cur["start_sec"], 2),
                "end_sec": round(cur["end_sec"], 2),
                "text": joined,
                "segment_count": len(cur["parts"]),
                "avg_logprob": round(float(np.mean(cur["logprobs"])), 3),
                "is_low_confidence": cur["any_low_conf"],
                "is_hallucinated": False,
            }
        )

    paragraphs: List[Dict[str, Any]] = []
    cur_p: List[Dict[str, Any]] = []
    for sent in sentences:
        if not cur_p:
            cur_p = [sent]
            continue
        pause = float(sent["start_sec"]) - float(cur_p[-1]["end_sec"])
        if pause > 6.0 or len(cur_p) >= 4:
            paragraphs.append(
                {
                    "start_sec": cur_p[0]["start_sec"],
                    "end_sec": cur_p[-1]["end_sec"],
                    "text": " ".join(x["text"] for x in cur_p),
                    "sentence_count": len(cur_p),
                }
            )
            cur_p = [sent]
        else:
            cur_p.append(sent)
    if cur_p:
        paragraphs.append(
            {
                "start_sec": cur_p[0]["start_sec"],
                "end_sec": cur_p[-1]["end_sec"],
                "text": " ".join(x["text"] for x in cur_p),
                "sentence_count": len(cur_p),
            }
        )
    return sentences, paragraphs


def compute_wer(reference_text: str, hypothesis_text: str) -> Dict[str, Any]:
    """Compute Word Error Rate (WER) via exact token Levenshtein distance against a reference transcript."""
    def _tok(s: str) -> List[str]:
        return re.findall(r"[a-z0-9']+", s.lower())

    ref = _tok(reference_text)
    hyp = _tok(hypothesis_text)
    if not ref:
        return {
            "status": "empty_reference",
            "wer": None,
            "ref_words": 0,
            "hyp_words": len(hyp),
            "note": "Reference transcript is empty; WER undefined.",
        }

    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        r_w = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if r_w == hyp[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,       # deletion
                dp[i][j - 1] + 1,       # insertion
                dp[i - 1][j - 1] + cost,  # substitution
            )
    edits = dp[n][m]
    wer = edits / float(n)
    return {
        "status": "evaluated",
        "wer": round(wer, 4),
        "wer_pct": round(wer * 100.0, 2),
        "word_accuracy_pct": round(max(0.0, 1.0 - wer) * 100.0, 2),
        "edit_distance": edits,
        "ref_words": n,
        "hyp_words": m,
    }


def _find_commentary_highlights(segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    highlights: List[Dict[str, Any]] = []
    ordered = sorted(_COMMENTARY_KEYWORDS, key=len, reverse=True)
    pattern = re.compile(r"\b(" + "|".join(re.escape(k) for k in ordered) + r")\b", re.IGNORECASE)
    for seg in segments:
        if seg.get("is_hallucinated"):
            continue
        matches = sorted(set(m.group(1).lower() for m in pattern.finditer(seg["text"])))
        if matches:
            claims = sorted(set(_COMMENTARY_CLAIM_MAP.get(k, f"Commentary mention: {k}") for k in matches))
            highlights.append(
                {
                    "timestamp_sec": seg["start_sec"],
                    "end_sec": seg["end_sec"],
                    "keywords": matches,
                    "claim_labels": claims,
                    "claim_label": "; ".join(claims),
                    "text": seg["text"],
                    "is_low_confidence": bool(seg.get("is_low_confidence", False)),
                    "verification_note": "Commentator mention only (not independently verified by audio alone)",
                    "source": "speech_transcript",
                }
            )
    return highlights


def _build_commentary_summary(
    segments: List[Dict[str, Any]],
    highlights: List[Dict[str, Any]],
    language: str,
    hallucination_count: int = 0,
) -> str:
    valid_segs = [s for s in segments if not s.get("is_hallucinated")]
    if not valid_segs:
        return "No intelligible spoken commentary segments were detected in the analyzed audio."
    total_words = sum(len(s.get("text", "").split()) for s in valid_segs)
    low_conf_cnt = sum(1 for s in valid_segs if s.get("is_low_confidence"))
    span_start = valid_segs[0]["start_sec"]
    span_end = valid_segs[-1]["end_sec"]
    claim_counts: Dict[str, int] = {}
    for hl in highlights:
        for lbl in hl.get("claim_labels", []):
            claim_counts[lbl] = claim_counts.get(lbl, 0) + 1
    top_claims = sorted(claim_counts.items(), key=lambda kv: kv[1], reverse=True)[:5]
    claims_txt = (
        ", ".join(f"{lbl} ({cnt}x)" for lbl, cnt in top_claims)
        if top_claims
        else "no explicit cricket-event keywords matched"
    )
    return (
        f"Transcribed {len(valid_segs)} spoken segments ({total_words} words, detected language '{language}') "
        f"spanning {span_start:.1f}s–{span_end:.1f}s ({low_conf_cnt} low-confidence, "
        f"{hallucination_count} likely noise/hallucination flagged). "
        f"Unverified commentary keyword mentions: {claims_txt}."
    )


def _fmt_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(float(seconds) * 1000)))
    hrs, rem = divmod(ms_total, 3600000)
    mins, rem = divmod(rem, 60000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def export_transcript_txt(segments: List[Dict[str, Any]], paragraphs: Optional[List[Dict[str, Any]]] = None) -> str:
    """Format timestamped transcript segments (and reconstructed paragraphs when available) as UTF-8 TXT."""
    lines: List[str] = []
    if paragraphs:
        lines.append("=== READABLE COMMENTARY PARAGRAPHS ===")
        for p in paragraphs:
            lines.append(f"[{p['start_sec']:.2f}s -> {p['end_sec']:.2f}s] {p['text']}")
        lines.append("")
        lines.append("=== RAW TIMESTAMPED ASR SEGMENTS ===")
    for seg in segments:
        tags = []
        if seg.get("is_low_confidence"):
            tags.append("uncertain")
        if seg.get("is_hallucinated"):
            tags.append("flagged-noise")
        tag_str = f" [{' | '.join(tags)}]" if tags else ""
        lines.append(f"[{seg['start_sec']:7.2f}s -> {seg['end_sec']:7.2f}s]{tag_str} {seg['text']}")
    return "\n".join(lines)


def export_transcript_csv(segments: List[Dict[str, Any]]) -> str:
    """Export raw transcript segments with timestamps and confidence flags as CSV."""
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "start_sec", "end_sec", "text", "avg_logprob", "no_speech_prob", "is_low_confidence", "is_hallucinated", "hallucination_reason"])
    for seg in segments:
        w.writerow([
            seg.get("id"),
            seg.get("start_sec"),
            seg.get("end_sec"),
            seg.get("text", ""),
            seg.get("avg_logprob"),
            seg.get("no_speech_prob"),
            seg.get("is_low_confidence", False),
            seg.get("is_hallucinated", False),
            seg.get("hallucination_reason", ""),
        ])
    return buf.getvalue()


def export_insights_csv(insights: List[Dict[str, Any]]) -> str:
    """Export structured commentary insights (verbatim sentence + AI meaning) as CSV."""
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["timestamp_sec", "end_sec", "category", "matched_terms", "temporal_context", "statement_type", "original_sentence", "ai_meaning", "is_low_confidence"])
    for ins in insights:
        w.writerow([
            ins.get("timestamp_sec"),
            ins.get("end_sec"),
            ins.get("category"),
            ins.get("matched_terms"),
            ins.get("temporal_context"),
            ins.get("statement_type"),
            ins.get("original_sentence"),
            ins.get("ai_meaning"),
            ins.get("is_low_confidence"),
        ])
    return buf.getvalue()


def export_transcript_srt(segments: List[Dict[str, Any]]) -> str:
    """Format transcript segments as SubRip (.srt) subtitles."""
    blocks = []
    for idx, seg in enumerate(segments, start=1):
        blocks.append(f"{idx}\n{_fmt_srt_time(seg['start_sec'])} --> {_fmt_srt_time(seg['end_sec'])}\n{seg['text']}\n")
    return "\n".join(blocks)


def export_transcript_json(transcription_payload: Dict[str, Any]) -> str:
    """Serialize full transcription and commentary NLP payload cleanly to UTF-8 JSON."""
    return json.dumps(transcription_payload, indent=2, ensure_ascii=False)


def transcribe_audio(
    audio_path: str | Path,
    model_size: str = "base",
    device: str = "cpu",
    language: str | None = None,
    time_offset_sec: float = 0.0,
) -> Dict[str, Any]:
    """Transcribe WAV audio with Silero VAD chunking, hallucination guards, sentence reconstruction, and NLP insights."""
    path = Path(audio_path)
    if not path.exists():
        return {"status": "missing", "segments": [], "full_text": "", "error": f"Audio file not found: {path}"}

    wav_audit = inspect_wav_audio(path)

    try:
        model = _get_whisper_model(model_size=model_size, device=device)
    except ImportError:
        return {
            "status": "unavailable",
            "model_size": model_size,
            "wav_audit": wav_audit,
            "segments": [],
            "reconstructed_sentences": [],
            "paragraphs": [],
            "full_text": "",
            "commentary_highlights": [],
            "commentary_nlp": analyze_commentary_nlp([]),
            "commentary_summary": "Transcription unavailable (faster-whisper not installed).",
            "error": "faster-whisper is not installed in the current environment.",
        }
    except Exception as exc:
        logger.warning("Failed to load Whisper model (%s): %s", model_size, exc)
        return {
            "status": "unavailable",
            "model_size": model_size,
            "wav_audit": wav_audit,
            "segments": [],
            "reconstructed_sentences": [],
            "paragraphs": [],
            "full_text": "",
            "commentary_highlights": [],
            "commentary_nlp": analyze_commentary_nlp([]),
            "commentary_summary": f"Transcription unavailable ({exc}).",
            "error": str(exc),
        }

    try:
        lang_arg = None if (language is None or str(language).strip().lower() in {"", "auto"}) else language
        segments_iter, info = model.transcribe(
            str(path),
            language=lang_arg,
            vad_filter=True,
            vad_parameters={
                "min_silence_duration_ms": 450,
                "speech_pad_ms": 250,
            },
            word_timestamps=True,
            condition_on_previous_text=False,
            compression_ratio_threshold=2.4,
            log_prob_threshold=-1.0,
            no_speech_threshold=0.6,
            chunk_length=28,
            beam_size=2 if model_size in {"base", "small"} else 1,
        )
        segments: List[Dict[str, Any]] = []
        valid_text_parts: List[str] = []
        for seg in segments_iter:
            cleaned = seg.text.strip()
            if not cleaned:
                continue
            avg_lp = round(float(seg.avg_logprob), 3)
            no_sp = round(float(seg.no_speech_prob), 3)
            comp_ratio = round(float(getattr(seg, "compression_ratio", 1.0)), 3)
            is_hallucinated, hall_reason = _is_likely_hallucination(cleaned, avg_lp, no_sp, comp_ratio)
            is_uncertain = is_hallucinated or (avg_lp < -0.95) or (no_sp > 0.6)
            word_items = []
            for w in getattr(seg, "words", None) or []:
                w_txt = str(getattr(w, "word", "")).strip()
                if not w_txt:
                    continue
                word_items.append(
                    {
                        "word": w_txt,
                        "start_sec": round(float(w.start) + float(time_offset_sec), 2),
                        "end_sec": round(float(w.end) + float(time_offset_sec), 2),
                        "probability": round(float(getattr(w, "probability", 0.0)), 3),
                    }
                )
            segments.append(
                {
                    "id": seg.id,
                    "start_sec": round(float(seg.start) + float(time_offset_sec), 2),
                    "end_sec": round(float(seg.end) + float(time_offset_sec), 2),
                    "text": cleaned,  # Preserved verbatim from ASR
                    "avg_logprob": avg_lp,
                    "no_speech_prob": no_sp,
                    "compression_ratio": comp_ratio,
                    "is_low_confidence": is_uncertain,
                    "is_hallucinated": is_hallucinated,
                    "hallucination_reason": hall_reason,
                    "words": word_items,
                }
            )
            if not is_hallucinated:
                valid_text_parts.append(cleaned)

        det_lang = getattr(info, "language", lang_arg or "unknown")
        lang_prob = round(float(getattr(info, "language_probability", 0.0)), 3)

        reconstructed_sentences, paragraphs = reconstruct_sentences_and_paragraphs(segments)
        nlp_target = reconstructed_sentences if reconstructed_sentences else [s for s in segments if not s.get("is_hallucinated")]
        commentary_nlp = analyze_commentary_nlp(nlp_target)
        highlights = _find_commentary_highlights(segments)
        hall_count = sum(1 for s in segments if s.get("is_hallucinated"))
        summary = _build_commentary_summary(segments, highlights, str(det_lang), hallucination_count=hall_count)
        readable_text = " ".join(p["text"] for p in paragraphs) if paragraphs else " ".join(valid_text_parts)

        return {
            "status": "ok",
            "model_size": model_size,
            "model_name": f"Systran/faster-whisper-{model_size}",
            "wav_audit": wav_audit,
            "vad_enabled": True,
            "vad_engine": "silero_vad (faster-whisper)",
            "language": det_lang,
            "language_probability": lang_prob,
            "segment_count": len(segments),
            "valid_segment_count": len(segments) - hall_count,
            "low_confidence_count": sum(1 for s in segments if s["is_low_confidence"]),
            "hallucination_flagged_count": hall_count,
            "word_timestamps_enabled": True,
            "segments": segments,
            "reconstructed_sentences": reconstructed_sentences,
            "paragraphs": paragraphs,
            "full_text": readable_text,
            "raw_concatenated_text": " ".join(valid_text_parts),
            "commentary_highlights": highlights,
            "commentary_nlp": commentary_nlp,
            "commentary_summary": summary,
            "error": None,
        }
    except Exception as exc:
        logger.exception("Whisper transcription failed for %s", path)
        return {
            "status": "error",
            "model_size": model_size,
            "wav_audit": wav_audit,
            "segments": [],
            "reconstructed_sentences": [],
            "paragraphs": [],
            "full_text": "",
            "commentary_highlights": [],
            "commentary_nlp": analyze_commentary_nlp([]),
            "commentary_summary": f"Transcription error: {exc}",
            "error": str(exc),
        }
