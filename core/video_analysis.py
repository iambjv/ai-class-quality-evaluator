"""Privacy-safe video frame analysis using OpenCV (no facial emotion recognition or child identification)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import cv2
import numpy as np

from core.audio_analysis import format_timestamp
from utils.media_processor import SampledFrame


@dataclass
class FrameObservation:
    """Measured visual properties of a single sampled frame."""

    timestamp_seconds: float
    mean_brightness: float
    contrast_std: float
    edge_density: float
    is_dark_or_off: bool
    likely_screen_share_or_slide: bool
    visual_change_from_prev: float


@dataclass
class VideoAnalysisResult:
    """Aggregated video presentation observations across sampled frames."""

    video_available: bool
    frames_analyzed: int = 0
    mean_brightness: float = 0.0
    dark_frame_ratio: float = 0.0
    screen_share_or_slide_ratio: float = 0.0
    visual_change_score: float = 0.0
    lighting_quality: str = "Unavailable"
    presentation_dynamics: str = "Unavailable"
    frame_observations: List[FrameObservation] = field(default_factory=list)
    evidence_timestamps: List[Dict[str, object]] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)


def analyze_video_frames(sampled_frames: List[SampledFrame]) -> VideoAnalysisResult:
    """
    Analyze representative video frames for:
    - Lighting & camera visibility (detecting dark/off-camera segments)
    - Educational slides / screen sharing / visual materials (via edge density & UI structure)
    - Presentation progression across the session (via frame-to-frame histogram change)

    Does NOT perform facial emotion recognition, child identification, or attention inference.
    """
    if not sampled_frames:
        return VideoAnalysisResult(
            video_available=False,
            limitations=["No video stream or sampled frames available; visual presentation marked unavailable."],
        )

    observations: List[FrameObservation] = []
    evidence: List[Dict[str, object]] = []
    prev_hist = None

    for sf in sampled_frames:
        img = cv2.imread(str(sf.path))
        if img is None:
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mean_brightness = float(np.mean(gray))
        contrast_std = float(np.std(gray))

        # Edge density (Canny) helps distinguish text-rich slides/screen shares from plain webcam backgrounds
        edges = cv2.Canny(gray, 80, 180)
        edge_density = float(np.mean(edges > 0))

        # Very low brightness & low contrast indicates camera off / blank / occluded frame
        is_dark = mean_brightness < 28.0 and contrast_std < 18.0

        # Slides/screen-sharing typically exhibit sharper local edges and structured high-contrast regions
        likely_slide = (not is_dark) and (edge_density > 0.045 and contrast_std > 32.0)

        # Frame-to-frame histogram difference measures visual progression
        hist = cv2.calcHist([gray], [0], None, [32], [0, 256])
        cv2.normalize(hist, hist)
        if prev_hist is not None:
            diff = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
        else:
            diff = 0.0
        prev_hist = hist

        obs = FrameObservation(
            timestamp_seconds=sf.timestamp_seconds,
            mean_brightness=round(mean_brightness, 1),
            contrast_std=round(contrast_std, 1),
            edge_density=round(edge_density, 4),
            is_dark_or_off=is_dark,
            likely_screen_share_or_slide=likely_slide,
            visual_change_from_prev=round(diff, 3),
        )
        observations.append(obs)

    if not observations:
        return VideoAnalysisResult(
            video_available=False,
            limitations=["Sampled video frames could not be decoded."],
        )

    n = len(observations)
    avg_brightness = round(sum(o.mean_brightness for o in observations) / n, 1)
    dark_ratio = round(sum(1 for o in observations if o.is_dark_or_off) / n, 3)
    slide_ratio = round(sum(1 for o in observations if o.likely_screen_share_or_slide) / n, 3)
    avg_change = round(sum(o.visual_change_from_prev for o in observations[1:]) / max(1, n - 1), 3)

    if dark_ratio >= 0.3:
        lighting_quality = "Poor (frequent dark/off-camera frames)"
    elif avg_brightness < 55.0:
        lighting_quality = "Dim (low ambient lighting)"
    else:
        lighting_quality = "Adequate to Good"

    if avg_change >= 0.18:
        dynamics = "Dynamic (clear visual transitions across the lesson)"
    elif avg_change >= 0.06:
        dynamics = "Moderate (some visual updates during the session)"
    else:
        dynamics = "Static (minimal visual change across sampled frames)"

    # Add up to 4 concrete timestamped visual observations
    dark_frames = [o for o in observations if o.is_dark_or_off]
    if dark_frames:
        first_dark = dark_frames[0]
        evidence.append(
            {
                "type": "dark_frame",
                "timestamp": first_dark.timestamp_seconds,
                "time_str": format_timestamp(first_dark.timestamp_seconds),
                "observation": f"Dark or camera-off frame detected ({len(dark_frames)}/{n} sampled frames).",
            }
        )

    slide_frames = [o for o in observations if o.likely_screen_share_or_slide]
    if slide_frames:
        first_slide = slide_frames[0]
        evidence.append(
            {
                "type": "visual_material",
                "timestamp": first_slide.timestamp_seconds,
                "time_str": format_timestamp(first_slide.timestamp_seconds),
                "observation": f"Structured visual material / screen-share detected ({len(slide_frames)}/{n} sampled frames).",
            }
        )

    return VideoAnalysisResult(
        video_available=True,
        frames_analyzed=n,
        mean_brightness=avg_brightness,
        dark_frame_ratio=dark_ratio,
        screen_share_or_slide_ratio=slide_ratio,
        visual_change_score=avg_change,
        lighting_quality=lighting_quality,
        presentation_dynamics=dynamics,
        frame_observations=observations,
        evidence_timestamps=evidence,
        limitations=[
            "Visual analysis uses sampled frames (edge density, brightness, histogram transitions) without facial recognition or OCR of student data."
        ],
    )
