"""Tests for scoring engine, classification boundaries, missing dimensions, and report generation."""

import json

import pytest

from core.ai_provider import AssessmentNarrative
from core.audio_analysis import AudioAnalysisResult
from core.quality_assessment import FullAssessmentReport
from core.scoring_engine import (
    DIMENSION_WEIGHTS,
    DimensionAssessment,
    classify_score,
    compute_weighted_score,
)
from core.video_analysis import VideoAnalysisResult
from utils.media_processor import MediaMetadata
from utils.report_generator import generate_json_bytes, generate_pdf_bytes


@pytest.mark.parametrize(
    "score,expected",
    [
        (0.0, "Poor"),
        (3.9, "Poor"),
        (3.99, "Poor"),
        (4.0, "Average"),
        (5.9, "Average"),
        (6.0, "Good"),
        (7.9, "Good"),
        (8.0, "Excellent"),
        (10.0, "Excellent"),
    ],
)
def test_classification_boundaries(score: float, expected: str) -> None:
    assert classify_score(score) == expected


def test_weighted_scoring_all_dimensions() -> None:
    dims = [
        DimensionAssessment(name=name, weight_percent=w, score=8.0, available=True, confidence="High")
        for name, w in DIMENSION_WEIGHTS.items()
    ]
    res = compute_weighted_score(dims)
    assert res.final_score == 8.0
    assert res.category == "Excellent"
    assert res.available_weight_percent == 100.0
    assert res.missing_dimensions == []


def test_missing_visual_dimension_not_penalized() -> None:
    dims = []
    for name, w in DIMENSION_WEIGHTS.items():
        if name == "Visual presentation":
            dims.append(
                DimensionAssessment(
                    name=name, weight_percent=w, score=None, available=False, confidence="Unavailable"
                )
            )
        else:
            dims.append(
                DimensionAssessment(
                    name=name, weight_percent=w, score=8.0, available=True, confidence="High"
                )
            )
    res = compute_weighted_score(dims)
    assert res.final_score == 8.0
    assert res.category == "Excellent"
    assert res.available_weight_percent == 90.0
    assert res.missing_dimensions == ["Visual presentation"]


def test_json_and_pdf_report_generation() -> None:
    dims = [
        DimensionAssessment(
            name=name,
            weight_percent=w,
            score=7.0,
            available=True,
            confidence="Medium",
            evidence=["Observed clear pacing."],
            recommendations=["Keep it up."],
        )
        for name, w in DIMENSION_WEIGHTS.items()
    ]
    scoring = compute_weighted_score(dims)
    report = FullAssessmentReport(
        metadata=MediaMetadata(
            filename="test_class.mp4",
            container_format="mp4",
            duration_seconds=120.0,
            file_size_mb=10.5,
            has_video=True,
            has_audio=True,
            width=1280,
            height=720,
            fps=30.0,
        ),
        audio=AudioAnalysisResult(audio_available=True, has_speech=True, duration_seconds=120.0),
        video=VideoAnalysisResult(video_available=True, frames_analyzed=5),
        scoring=scoring,
        narrative=AssessmentNarrative(
            provider_name="LocalRubricProvider",
            used_external_api=False,
            dimensions=dims,
            overall_assessment="Good overall class.",
            strengths=["Clear explanation."],
            areas_for_improvement=["Add more questions."],
        ),
    )

    json_bytes = generate_json_bytes(report)
    parsed = json.loads(json_bytes.decode("utf-8"))
    assert parsed["overall_assessment"]["category"] == "Good"
    assert parsed["overall_assessment"]["final_score"] == 7.0

    pdf_bytes = generate_pdf_bytes(report)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 500
