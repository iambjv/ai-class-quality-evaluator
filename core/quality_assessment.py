"""End-to-end quality assessment orchestrator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

from core.ai_provider import AssessmentNarrative, get_ai_provider
from core.audio_analysis import AudioAnalysisResult, TranscriptSegment, analyze_audio
from core.scoring_engine import ScoringResult, compute_weighted_score
from core.video_analysis import VideoAnalysisResult, analyze_video_frames
from utils.media_processor import MediaMetadata, process_media


@dataclass
class FullAssessmentReport:
    """Complete evaluation output combining metadata, audio, video, scoring, and narrative."""

    metadata: MediaMetadata
    audio: AudioAnalysisResult
    video: VideoAnalysisResult
    scoring: ScoringResult
    narrative: AssessmentNarrative


def evaluate_recording(
    input_path: Path,
    work_dir: Path,
    sample_interval_seconds: int = 30,
    max_frames: int = 24,
    max_duration_minutes: int = 120,
    run_transcription: bool = True,
    preloaded_segments: Optional[List[TranscriptSegment]] = None,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> FullAssessmentReport:
    """Run the full privacy-safe multimodal evaluation pipeline on a recording."""
    processed = process_media(
        input_path=input_path,
        output_dir=work_dir,
        sample_interval_seconds=sample_interval_seconds,
        max_frames=max_frames,
        max_duration_minutes=max_duration_minutes,
        progress_callback=progress_callback,
    )

    if progress_callback:
        progress_callback("Analyzing speech and acoustics locally...", 0.60)
    audio_res = analyze_audio(
        wav_path=processed.audio_wav_path,
        duration_seconds=processed.metadata.duration_seconds,
        run_transcription=run_transcription,
        preloaded_segments=preloaded_segments,
    )

    if progress_callback:
        progress_callback("Analyzing sampled video frames...", 0.80)
    video_res = analyze_video_frames(processed.sampled_frames)

    if progress_callback:
        progress_callback("Generating evidence-based assessment and scores...", 0.92)
    provider = get_ai_provider()
    narrative = provider.evaluate(audio_res, video_res)
    scoring = compute_weighted_score(narrative.dimensions)

    if progress_callback:
        progress_callback("Evaluation complete.", 1.0)

    return FullAssessmentReport(
        metadata=processed.metadata,
        audio=audio_res,
        video=video_res,
        scoring=scoring,
        narrative=narrative,
    )
