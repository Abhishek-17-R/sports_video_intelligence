"""Spatial player occupancy heatmaps in image and schematic cricket-field views."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter


def generate_field_heatmap(
    tracking_payload: Optional[Dict[str, Any]],
    frames_manifest: List[Dict[str, Any]],
    output_dir: Path,
    grid_w: int = 128,
    grid_h: int = 72,
) -> Dict[str, Any]:
    """Generate a normalized 2D spatial heatmap image and zone breakdown from tracked foot positions."""
    output_dir.mkdir(parents=True, exist_ok=True)
    trajectories = (tracking_payload or {}).get("trajectories", {})

    density = np.zeros((grid_h, grid_w), dtype=np.float32)
    zone_counts = {"left_wing": 0, "central_pitch_corridor": 0, "right_wing": 0}
    total_points = 0

    for pts in trajectories.values():
        for pt in pts:
            nx, ny = pt.get("norm_xy", [0.5, 0.5])
            # Bias slightly toward lower bbox center (foot region) when bbox is available
            gx = int(np.clip(round(nx * (grid_w - 1)), 0, grid_w - 1))
            gy = int(np.clip(round(ny * (grid_h - 1)), 0, grid_h - 1))
            density[gy, gx] += 1.0
            total_points += 1
            if nx < 0.33:
                zone_counts["left_wing"] += 1
            elif nx > 0.67:
                zone_counts["right_wing"] += 1
            else:
                zone_counts["central_pitch_corridor"] += 1

    smooth = gaussian_filter(density, sigma=3.5)
    if np.max(smooth) > 0:
        smooth_norm = smooth / float(np.max(smooth))
    else:
        smooth_norm = smooth

    # Pick a representative background frame (middle frame)
    bg_rgb = None
    if frames_manifest:
        mid_frame = cv2.imread(str(frames_manifest[len(frames_manifest) // 2]["path"]))
        if mid_frame is not None:
            bg_rgb = cv2.cvtColor(mid_frame, cv2.COLOR_BGR2RGB)

    overlay_path = output_dir / "spatial_heatmap.png"
    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=130)
    fig.patch.set_facecolor("#0B1120")
    ax.set_facecolor("#0F172A")

    if bg_rgb is not None:
        h, w = bg_rgb.shape[:2]
        ax.imshow(bg_rgb, extent=[0, 1, 1, 0], alpha=0.55)
        ax.set_aspect(h / max(1, w))
    ax.imshow(smooth_norm, extent=[0, 1, 1, 0], cmap="inferno", alpha=0.62 if bg_rgb is not None else 0.92, interpolation="bilinear")
    ax.set_title("Spatial Player Presence Heatmap (Image Coordinates)", color="#F8FAFC", fontsize=11, pad=10)
    ax.set_xlabel("Normalized Frame X", color="#94A3B8", fontsize=9)
    ax.set_ylabel("Normalized Frame Y", color="#94A3B8", fontsize=9)
    ax.tick_params(colors="#94A3B8", labelsize=8)
    plt.tight_layout()
    fig.savefig(str(overlay_path), facecolor=fig.get_facecolor())
    plt.close(fig)

    return {
        "total_points": total_points,
        "zone_counts": zone_counts,
        "heatmap_image_path": str(overlay_path),
        "density_grid": smooth_norm.round(4).tolist(),
    }
