"""Audio signal analysis, waveform rendering, and experimental sound-event heuristics."""
from __future__ import annotations

import wave
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.utils.logging_config import get_logger

logger = get_logger("audio.analyzer")


def _load_wav_fallback(audio_path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(audio_path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    dtype = np.int16 if sampwidth == 2 else np.int8
    samples = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)
    max_val = float(2 ** (8 * sampwidth - 1))
    if max_val > 0:
        samples /= max_val
    return samples, sr


def _load_audio(audio_path: Path) -> tuple[np.ndarray, int, str]:
    try:
        import librosa

        y, sr = librosa.load(str(audio_path), sr=16000, mono=True)
        return y.astype(np.float32), int(sr), "librosa"
    except Exception:
        y, sr = _load_wav_fallback(audio_path)
        return y, sr, "wave_numpy"


def _plot_waveform(
    times: np.ndarray,
    rms_values: np.ndarray,
    y_downsampled: np.ndarray,
    y_times: np.ndarray,
    sound_events: List[Dict[str, Any]],
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 4.6), sharex=True, dpi=120)
    fig.patch.set_facecolor("#0B1120")

    for ax in (ax1, ax2):
        ax.set_facecolor("#111827")
        ax.tick_params(colors="#94A3B8", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#1E293B")

    ax1.plot(y_times, y_downsampled, color="#38BDF8", linewidth=0.6, alpha=0.85)
    ax1.set_ylabel("Amplitude", color="#CBD5E1", fontsize=9)
    ax1.set_title("Match Audio Waveform & Energy Envelope", color="#F8FAFC", fontsize=10, pad=8)

    ax2.fill_between(times, rms_values, color="#22C55E", alpha=0.35)
    ax2.plot(times, rms_values, color="#4ADE80", linewidth=1.2, label="RMS Energy")
    for ev in sound_events[:25]:
        color = "#F59E0B" if ev["event_type"] == "crowd_or_applause_surge" else "#F43F5E"
        ax2.axvline(ev["timestamp_sec"], color=color, linestyle="--", linewidth=0.9, alpha=0.75)
    ax2.set_ylabel("RMS Energy", color="#CBD5E1", fontsize=9)
    ax2.set_xlabel("Time (seconds)", color="#CBD5E1", fontsize=9)

    plt.tight_layout()
    fig.savefig(str(output_path), facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path


_AST_CACHE: Dict[str, tuple[Any, Any]] = {}
_AST_MODEL_NAME = "MIT/ast-finetuned-audioset-10-10-0.4593"


def _map_audioset_label(raw_label: str) -> str:
    low = raw_label.lower()
    if any(k in low for k in ("cheer", "roar")):
        return "crowd_cheering"
    if "applause" in low or "clap" in low:
        return "applause"
    if "whistle" in low:
        return "whistle"
    if any(k in low for k in ("crowd", "stadium", "hubbub", "chatter")):
        return "stadium_ambience"
    if any(k in low for k in ("music", "singing", "song", "drum")):
        return "music"
    if any(k in low for k in ("whack", "thwack", "wood", "knock", "hit", "bat", "crack", "bang", "impact")):
        return "bat_ball_impact_candidate"
    if any(k in low for k in ("speech", "narration", "monologue", "talk", "voice")):
        return "speech"
    return "other_acoustic_event"


def export_sound_events_csv(sound_events: List[Dict[str, Any]]) -> str:
    """Serialize separated sound-event candidates cleanly as UTF-8 CSV."""
    import csv
    import io

    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["timestamp_sec", "end_sec", "duration_sec", "event_type", "confidence", "raw_audioset_label", "source", "note"])
    for ev in sound_events:
        w.writerow([
            ev.get("timestamp_sec"),
            ev.get("end_sec"),
            ev.get("duration_sec"),
            ev.get("event_type"),
            ev.get("confidence"),
            ev.get("raw_audioset_label", ""),
            ev.get("source"),
            ev.get("note", ""),
        ])
    return buf.getvalue()


def _classify_windows_ast(
    y: np.ndarray,
    sr: int,
    times: np.ndarray,
    rms: np.ndarray,
    time_offset_sec: float,
    max_windows: int = 18,
) -> tuple[List[Dict[str, Any]], str]:
    """Run locally cached AudioSet AST classifier over representative high-energy and uniform windows."""
    if sr != 16000 or len(y) < 16000:
        return [], "skipped_short_or_sample_rate"
    try:
        import os
        import torch
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

        if _AST_MODEL_NAME in _AST_CACHE:
            fe, model = _AST_CACHE[_AST_MODEL_NAME]
        else:
            prev_offline = os.environ.get("HF_HUB_OFFLINE")
            try:
                os.environ["HF_HUB_OFFLINE"] = "1"
                fe = AutoFeatureExtractor.from_pretrained(_AST_MODEL_NAME, local_files_only=True)
                model = AutoModelForAudioClassification.from_pretrained(_AST_MODEL_NAME, local_files_only=True)
            finally:
                if prev_offline is None:
                    os.environ.pop("HF_HUB_OFFLINE", None)
                else:
                    os.environ["HF_HUB_OFFLINE"] = prev_offline
            model.eval()
            _AST_CACHE[_AST_MODEL_NAME] = (fe, model)
    except Exception as exc:
        logger.info("AST AudioSet classifier unavailable (%s); using RMS/transient heuristics only.", exc)
        return [], f"unavailable: {exc}"

    total_sec = len(y) / float(sr)
    win_sec = 2.5
    win_samples = int(win_sec * sr)
    top_idx = np.argsort(rms)[::-1][: max_windows // 2]
    top_starts = [max(0.0, float(times[i] - time_offset_sec) - 1.0) for i in top_idx]
    uni_starts = list(np.linspace(0.0, max(0.0, total_sec - win_sec), max(1, max_windows // 2)))
    starts = sorted(set(round(s, 1) for s in (top_starts + uni_starts)))[:max_windows]

    ast_events: List[Dict[str, Any]] = []
    for st in starts:
        s_idx = int(st * sr)
        seg = y[s_idx : s_idx + win_samples]
        if len(seg) < int(0.8 * sr):
            continue
        inp = fe(seg, sampling_rate=sr, return_tensors="pt")
        with torch.no_grad():
            logits = model(**inp).logits
            probs = torch.softmax(logits, dim=-1)[0]
            top_vals, top_ids = torch.topk(probs, 3)

        chosen_lbl = model.config.id2label[int(top_ids[0])]
        chosen_conf = float(top_vals[0])
        for v, idx_t in zip(top_vals, top_ids):
            lbl = model.config.id2label[int(idx_t)]
            mapped = _map_audioset_label(lbl)
            if mapped != "other_acoustic_event" and float(v) >= 0.15:
                chosen_lbl = lbl
                chosen_conf = float(v)
                break

        mapped_type = _map_audioset_label(chosen_lbl)
        t_start = round(st + float(time_offset_sec), 2)
        t_end = round(t_start + (len(seg) / float(sr)), 2)
        ast_events.append(
            {
                "timestamp_sec": t_start,
                "end_sec": t_end,
                "duration_sec": round(t_end - t_start, 2),
                "event_type": mapped_type,
                "raw_audioset_label": chosen_lbl,
                "confidence": round(chosen_conf, 3),
                "is_experimental": True,
                "source": _AST_MODEL_NAME,
                "note": f"AudioSet AST acoustic classification ('{chosen_lbl}'); acoustic signal alone does not confirm a cricket event.",
            }
        )
    return ast_events, "ok"


def analyze_audio(
    audio_path: str | Path,
    waveform_output_path: Optional[str | Path] = None,
    hop_sec: float = 0.5,
    time_offset_sec: float = 0.0,
    enable_ast: bool = True,
) -> Dict[str, Any]:
    """Analyze extracted WAV audio properties, energy profile, and separated sound-event detection."""
    path = Path(audio_path)
    if not path.exists():
        return {"status": "missing", "error": f"Audio file not found: {path}"}

    y, sr, loader = _load_audio(path)
    duration_sec = float(len(y) / sr) if sr > 0 else 0.0
    if len(y) == 0 or duration_sec <= 0:
        return {"status": "empty", "duration_sec": 0.0, "sample_rate": sr}

    window_samples = max(1, int(round(hop_sec * sr)))
    n_windows = max(1, len(y) // window_samples)
    trimmed = y[: n_windows * window_samples].reshape(n_windows, window_samples)
    rms = np.sqrt(np.mean(trimmed ** 2, axis=1) + 1e-12)
    times = np.arange(n_windows, dtype=np.float32) * hop_sec + (hop_sec * 0.5) + float(time_offset_sec)

    mean_rms = float(np.mean(rms))
    std_rms = float(np.std(rms))
    peak_rms = float(np.max(rms))

    # Experimental heuristic sound-event detection (never claimed as ground truth)
    raw_surges: List[Dict[str, Any]] = []
    surge_thresh = mean_rms + 1.25 * std_rms
    for idx, val in enumerate(rms):
        if val >= surge_thresh and val > 0.015:
            raw_surges.append(
                {
                    "timestamp_sec": round(float(times[idx]), 2),
                    "confidence": round(min(0.95, float(val / (peak_rms + 1e-6))), 2),
                }
            )

    # Coalesce consecutive surge windows within 4.0s into grouped episodes
    sound_events: List[Dict[str, Any]] = []
    for item in raw_surges:
        if sound_events and (item["timestamp_sec"] - sound_events[-1].get("end_sec", sound_events[-1]["timestamp_sec"])) <= 4.0:
            prev = sound_events[-1]
            prev["end_sec"] = item["timestamp_sec"]
            prev["duration_sec"] = round(max(hop_sec, prev["end_sec"] - prev["timestamp_sec"]), 2)
            prev["confidence"] = max(prev["confidence"], item["confidence"])
            prev["window_count"] += 1
            prev["note"] = (
                f"Experimental sustained high-energy audio episode ({prev['timestamp_sec']:.1f}s–{prev['end_sec']:.1f}s); "
                "may reflect crowd cheering, applause, or raised commentary."
            )
        else:
            sound_events.append(
                {
                    "timestamp_sec": item["timestamp_sec"],
                    "end_sec": round(item["timestamp_sec"] + hop_sec, 2),
                    "duration_sec": round(hop_sec, 2),
                    "event_type": "crowd_or_applause_surge",
                    "confidence": item["confidence"],
                    "window_count": 1,
                    "is_experimental": True,
                    "source": "audio_energy_heuristic",
                    "note": "Experimental high-energy audio window (crowd cheering/applause candidate; does not confirm a cricket event).",
                }
            )

    # Check sharp short transients (50ms windows) as possible bat-ball or sharp impact candidates
    transient_win = max(1, int(round(0.05 * sr)))
    n_trans = len(y) // transient_win
    if n_trans > 4:
        trans_rms = np.sqrt(np.mean(y[: n_trans * transient_win].reshape(n_trans, transient_win) ** 2, axis=1) + 1e-12)
        local_med = np.median(trans_rms) + 1e-6
        spike_thresh = max(local_med * 4.0, float(np.percentile(trans_rms, 98.5)))
        last_t = -10.0
        for i, val in enumerate(trans_rms):
            t = i * 0.05 + float(time_offset_sec)
            if val >= spike_thresh and val > 0.05 and (t - last_t) >= 2.0:
                sound_events.append(
                    {
                        "timestamp_sec": round(t, 2),
                        "end_sec": round(t + 0.05, 2),
                        "duration_sec": 0.05,
                        "event_type": "bat_ball_impact_candidate",
                        "confidence": round(min(0.85, float(val / (np.max(trans_rms) + 1e-6))), 2),
                        "is_experimental": True,
                        "source": "audio_transient_heuristic",
                        "note": "Experimental sharp acoustic impulse (cannot reliably confirm bat-ball contact from audio alone).",
                    }
                )
                last_t = t

    ast_status = "skipped"
    if enable_ast:
        ast_events, ast_status = _classify_windows_ast(y, sr, times, rms, time_offset_sec=time_offset_sec)
        sound_events.extend(ast_events)

    sound_events.sort(key=lambda e: e["timestamp_sec"])

    waveform_path_str: Optional[str] = None
    if waveform_output_path is not None:
        stride = max(1, len(y) // 4000)
        y_ds = y[::stride]
        y_t = np.linspace(float(time_offset_sec), float(time_offset_sec) + duration_sec, len(y_ds))
        saved = _plot_waveform(times, rms, y_ds, y_t, sound_events, Path(waveform_output_path))
        waveform_path_str = str(saved)

    return {
        "status": "ok",
        "loader": loader,
        "ast_classifier_status": ast_status,
        "ast_model_name": _AST_MODEL_NAME if ast_status == "ok" else None,
        "duration_sec": round(duration_sec, 3),
        "sample_rate": sr,
        "mean_rms": round(mean_rms, 5),
        "peak_rms": round(peak_rms, 5),
        "dynamic_range_db": round(float(20 * np.log10((peak_rms + 1e-6) / (mean_rms + 1e-6))), 2),
        "timeline_timestamps": [round(float(t), 2) for t in times],
        "timeline_rms": [round(float(r), 5) for r in rms],
        "sound_event_candidates": sound_events,
        "waveform_image_path": waveform_path_str,
    }
