"""Automated tests for audio extraction, signal analysis, and transcription handling."""
from __future__ import annotations

import wave
from pathlib import Path

import cv2
import numpy as np

from src.audio.audio_analyzer import analyze_audio
from src.audio.audio_extractor import extract_audio
from src.audio.transcription import transcribe_audio


def _write_synthetic_wav(path: Path, duration_sec: float = 2.0, sr: int = 16000) -> Path:
    t = np.linspace(0, duration_sec, int(duration_sec * sr), endpoint=False)
    signal = 0.25 * np.sin(2 * np.pi * 440.0 * t)
    # Add a loud burst at t=1.0s
    burst_start = int(1.0 * sr)
    signal[burst_start : burst_start + 1600] = 0.9
    pcm = (np.clip(signal, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def test_extract_audio_from_silent_video_graceful(tmp_path: Path) -> None:
    silent_mp4 = tmp_path / "silent.mp4"
    writer = cv2.VideoWriter(str(silent_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for _ in range(10):
        writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    writer.release()

    res = extract_audio(silent_mp4, tmp_path / "out.wav")
    assert res["has_audio"] is False
    assert res["status"] == "no_audio_stream"


def test_audio_analysis_and_transcription_on_wav(tmp_path: Path) -> None:
    wav_path = _write_synthetic_wav(tmp_path / "tone.wav")
    waveform_png = tmp_path / "waveform.png"
    ana = analyze_audio(wav_path, waveform_output_path=waveform_png)
    assert ana["status"] == "ok"
    assert ana["duration_sec"] >= 1.9
    assert waveform_png.exists()

    # Transcription should succeed cleanly (0 segments on pure tone) or report unavailable gracefully
    tr = transcribe_audio(wav_path, model_size="base", device="cpu")
    assert tr["status"] in {"ok", "unavailable"}
    assert isinstance(tr["segments"], list)


def test_audio_surge_coalescing_and_keyword_precision(tmp_path: Path) -> None:
    from src.audio.transcription import _find_commentary_highlights

    sr = 16000
    t = np.linspace(0, 8.0, int(8.0 * sr), endpoint=False)
    sig = 0.05 * np.sin(2 * np.pi * 220.0 * t)
    # Sustained loud energy between 1.5s and 4.5s (should coalesce into 1 episode, not 6)
    sig[int(1.5 * sr) : int(4.5 * sr)] = 0.85
    pcm = (np.clip(sig, -1.0, 1.0) * 32767).astype(np.int16)
    wav_path = tmp_path / "surge.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    ana = analyze_audio(wav_path, time_offset_sec=100.0)
    surges = [e for e in ana["sound_event_candidates"] if e["event_type"] == "crowd_or_applause_surge"]
    assert len(surges) == 1
    assert surges[0]["timestamp_sec"] >= 101.0

    segs = [
        {"start_sec": 10.0, "end_sec": 12.0, "text": "They walked out of the hotel over the bridge."},
        {"start_sec": 15.0, "end_sec": 18.0, "text": "What a massive six and clean bowled for a wicket!"},
    ]
    hl = _find_commentary_highlights(segs)
    assert len(hl) == 1
    assert set(hl[0]["keywords"]) == {"bowled", "six", "wicket"}
    assert "Commentary claim: Six" in hl[0]["claim_labels"]

    from src.audio.transcription import export_transcript_srt, export_transcript_txt, _build_commentary_summary

    txt_out = export_transcript_txt(segs)
    srt_out = export_transcript_srt(segs)
    summary_out = _build_commentary_summary(segs, hl, "en")
    assert "10.00s ->" in txt_out
    assert "00:00:10,000 --> 00:00:12,000" in srt_out
    assert "Transcribed 2 spoken segments" in summary_out


def test_sentence_reconstruction_hallucination_guard_nlp_and_wer() -> None:
    from src.audio.audio_analyzer import export_sound_events_csv
    from src.audio.commentary_nlp import analyze_commentary_nlp
    from src.audio.transcription import (
        _is_likely_hallucination,
        compute_wer,
        export_insights_csv,
        export_transcript_csv,
        reconstruct_sentences_and_paragraphs,
    )

    is_hall, reason = _is_likely_hallucination("Thank you for watching and please subscribe!", -0.4, 0.2, 1.1)
    assert is_hall is True and reason is not None

    raw_segs = [
        {"id": 0, "start_sec": 10.0, "end_sec": 11.4, "text": "Babar plays a glorious cover drive", "avg_logprob": -0.35, "no_speech_prob": 0.05, "is_low_confidence": False, "is_hallucinated": False},
        {"id": 1, "start_sec": 11.8, "end_sec": 13.0, "text": "and Pakistan reach 120/2 in 14.2 overs.", "avg_logprob": -0.30, "no_speech_prob": 0.04, "is_low_confidence": False, "is_hallucinated": False},
        {"id": 2, "start_sec": 14.0, "end_sec": 15.0, "text": "Thank you for watching!", "avg_logprob": -0.90, "no_speech_prob": 0.65, "is_low_confidence": True, "is_hallucinated": True},
        {"id": 3, "start_sec": 15.5, "end_sec": 17.5, "text": "Looking at the replay that bouncer might take a wicket next over.", "avg_logprob": -0.40, "no_speech_prob": 0.05, "is_low_confidence": False, "is_hallucinated": False},
    ]
    sentences, paragraphs = reconstruct_sentences_and_paragraphs(raw_segs, max_pause_gap_sec=1.6)
    assert len(sentences) == 2
    assert sentences[0]["start_sec"] == 10.0 and sentences[0]["end_sec"] == 13.0
    assert "Babar plays a glorious cover drive and Pakistan reach 120/2 in 14.2 overs." in sentences[0]["text"]
    assert len(paragraphs) >= 1

    nlp = analyze_commentary_nlp(sentences)
    assert nlp["interpreted_sentence_count"] == 2
    first_ai = nlp["sentence_interpretations"][0]["ai_interpretation"]
    assert "Babar" in first_ai["players_mentioned"]
    assert "Pakistan" in first_ai["teams_mentioned"]
    assert "120/2" in first_ai["scores_mentioned"]
    assert "14.2 overs" in first_ai["overs_mentioned"]
    assert nlp["sentence_interpretations"][1]["ai_interpretation"]["temporal_context"] == "replay"
    assert nlp["sentence_interpretations"][1]["ai_interpretation"]["statement_type"] == "prediction"

    wer = compute_wer("Babar plays a cover drive", "Babar plays the cover drive")
    assert wer["status"] == "evaluated" and wer["edit_distance"] == 1 and wer["wer"] == 0.2

    assert "Verbatim Words" not in export_transcript_csv(raw_segs).splitlines()[0] or "text" in export_transcript_csv(raw_segs).splitlines()[0]
    assert "original_sentence" in export_insights_csv(nlp["structured_insights"])
    assert "event_type" in export_sound_events_csv([{"timestamp_sec": 12.0, "end_sec": 14.0, "duration_sec": 2.0, "event_type": "crowd_cheering", "confidence": 0.85, "source": "AST"}])
