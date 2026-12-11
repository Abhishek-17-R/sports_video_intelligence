"""Timestamped multimodal cricket candidate event fusion adapter."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.multimodal.multimodal_fusion import build_unified_multimodal_timeline


def build_candidate_event_timeline(
    action_result: Optional[Dict[str, Any]] = None,
    audio_analysis: Optional[Dict[str, Any]] = None,
    transcription: Optional[Dict[str, Any]] = None,
    detection_payload: Optional[Dict[str, Any]] = None,
    tracking_payload: Optional[Dict[str, Any]] = None,
    frames_manifest: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build unified timestamped candidate event timeline via the central multimodal fusion layer."""
    return build_unified_multimodal_timeline(
        action_result=action_result,
        audio_analysis=audio_analysis,
        transcription=transcription,
        detection_payload=detection_payload,
        tracking_payload=tracking_payload,
        frames_manifest=frames_manifest,
    )
