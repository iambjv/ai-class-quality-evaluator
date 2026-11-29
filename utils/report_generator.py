"""Generate downloadable JSON and PDF assessment reports without leaking raw media."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any, Dict

from fpdf import FPDF, XPos, YPos

from core.quality_assessment import FullAssessmentReport


def build_json_report_dict(report: FullAssessmentReport, include_transcript_excerpt: bool = False) -> Dict[str, Any]:
    """Build a structured, privacy-safe dictionary suitable for JSON export."""
    payload: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "privacy_notice": "Temporary media deleted after processing. No raw video/audio stored.",
        "provider": {
            "name": report.narrative.provider_name,
            "used_external_api": report.narrative.used_external_api,
        },
        "recording_metadata": {
            "filename": report.metadata.filename,
            "container_format": report.metadata.container_format,
            "duration_seconds": report.metadata.duration_seconds,
            "file_size_mb": report.metadata.file_size_mb,
            "has_video": report.metadata.has_video,
            "has_audio": report.metadata.has_audio,
            "resolution": report.metadata.resolution_str,
            "fps": report.metadata.fps,
            "video_codec": report.metadata.video_codec,
            "audio_codec": report.metadata.audio_codec,
            "audio_sample_rate": report.metadata.audio_sample_rate,
        },
        "overall_assessment": {
            "final_score": report.scoring.final_score,
            "category": report.scoring.category,
            "available_weight_percent": report.scoring.available_weight_percent,
            "missing_dimensions": report.scoring.missing_dimensions,
            "summary": report.narrative.overall_assessment,
            "threshold_note": report.scoring.threshold_note,
        },
        "dimensions": [asdict(d) for d in report.scoring.dimensions],
        "audio_metrics": {
            "audio_available": report.audio.audio_available,
            "has_speech": report.audio.has_speech,
            "language": report.audio.language,
            "speaking_duration_seconds": report.audio.speaking_duration_seconds,
            "silence_duration_seconds": report.audio.silence_duration_seconds,
            "speaking_ratio": report.audio.speaking_ratio,
            "short_pauses_count": report.audio.short_pauses_count,
            "long_dead_air_count": report.audio.long_dead_air_count,
            "word_count": report.audio.word_count,
            "speech_pace_wpm": report.audio.speech_pace_wpm,
            "question_count": report.audio.question_count,
            "questions_per_minute": report.audio.questions_per_minute,
            "rms_energy_mean": report.audio.rms_energy_mean,
            "rms_energy_std": report.audio.rms_energy_std,
            "snr_proxy_db": report.audio.snr_proxy_db,
            "greeting_detected": report.audio.greeting_detected,
            "homework_or_conclusion_detected": report.audio.homework_or_conclusion_detected,
            "evidence_timestamps": report.audio.evidence_timestamps,
        },
        "video_metrics": {
            "video_available": report.video.video_available,
            "frames_analyzed": report.video.frames_analyzed,
            "mean_brightness": report.video.mean_brightness,
            "dark_frame_ratio": report.video.dark_frame_ratio,
            "screen_share_or_slide_ratio": report.video.screen_share_or_slide_ratio,
            "visual_change_score": report.video.visual_change_score,
            "lighting_quality": report.video.lighting_quality,
            "presentation_dynamics": report.video.presentation_dynamics,
            "evidence_timestamps": report.video.evidence_timestamps,
        },
        "strengths": report.narrative.strengths,
        "areas_for_improvement": report.narrative.areas_for_improvement,
        "limitations": report.narrative.limitations,
    }
    if include_transcript_excerpt and report.audio.transcript_segments:
        payload["transcript_excerpt"] = [
            {"start": s.start, "end": s.end, "text": s.text}
            for s in report.audio.transcript_segments[:15]
        ]
    return payload


def generate_json_bytes(report: FullAssessmentReport) -> bytes:
    """Serialize assessment report to UTF-8 JSON bytes."""
    data = build_json_report_dict(report, include_transcript_excerpt=False)
    return json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8")


def _ascii_safe(text: str) -> str:
    return text.encode("latin-1", "replace").decode("latin-1")


def generate_pdf_bytes(report: FullAssessmentReport) -> bytes:
    """Generate a clean, human-readable PDF assessment report."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "AI Class Quality Evaluator - Assessment Report", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_font("Helvetica", "", 10)
    pdf.cell(
        0,
        6,
        _ascii_safe(
            f"Recording: {report.metadata.filename} | Duration: {report.metadata.duration_seconds:.1f}s | Resolution: {report.metadata.resolution_str}"
        ),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.cell(
        0,
        6,
        _ascii_safe(f"Assessment Engine: {report.narrative.provider_name}"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(
        0,
        8,
        _ascii_safe(f"Overall Classification: {report.scoring.category} ({report.scoring.final_score:.2f} / 10)"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 5, _ascii_safe(report.narrative.overall_assessment), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Dimension Breakdown", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    for dim in report.scoring.dimensions:
        score_str = f"{dim.score:.1f}/10" if dim.available and dim.score is not None else "Unavailable"
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(
            0,
            6,
            _ascii_safe(f"- {dim.name} (Weight {dim.weight_percent:.0f}%): {score_str} [{dim.confidence}]"),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        pdf.set_font("Helvetica", "", 9)
        for ev in dim.evidence[:3]:
            pdf.multi_cell(0, 4.5, _ascii_safe(f"   * {ev}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        if dim.recommendations:
            pdf.multi_cell(0, 4.5, _ascii_safe(f"   Recommendation: {dim.recommendations[0]}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Strengths", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 10)
    for s in report.narrative.strengths:
        pdf.multi_cell(0, 5, _ascii_safe(f"- {s}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Areas for Improvement", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 10)
    for imp in report.narrative.areas_for_improvement:
        pdf.multi_cell(0, 5, _ascii_safe(f"- {imp}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    if report.narrative.limitations:
        pdf.ln(2)
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 7, "Limitations & Confidence Notes", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 9)
        for lim in report.narrative.limitations:
            pdf.multi_cell(0, 4.5, _ascii_safe(f"- {lim}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    return bytes(pdf.output())
