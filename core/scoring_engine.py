"""Weighted scoring engine and quality classification for the 6 teaching dimensions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

DIMENSION_WEIGHTS: Dict[str, float] = {
    "Teaching clarity": 25.0,
    "Student engagement": 20.0,
    "Lesson structure": 15.0,
    "Communication": 15.0,
    "Content quality": 15.0,
    "Visual presentation": 10.0,
}

# Provisional thresholds (0-10 scale)
CLASSIFICATION_THRESHOLDS = [
    (8.0, "Excellent"),
    (6.0, "Good"),
    (4.0, "Average"),
    (0.0, "Poor"),
]

CATEGORY_COLORS = {
    "Poor": "#DC2626",       # Red
    "Average": "#EA580C",    # Orange
    "Good": "#2563EB",       # Blue
    "Excellent": "#16A34A",  # Green
}


@dataclass
class DimensionAssessment:
    """Assessment for a single teaching quality dimension."""

    name: str
    weight_percent: float
    score: Optional[float]  # None if unavailable
    available: bool
    confidence: str  # High, Medium, Low, Unavailable
    evidence: List[str] = field(default_factory=list)
    timestamps: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)


@dataclass
class ScoringResult:
    """Final weighted score, classification, and normalized dimension breakdown."""

    final_score: float
    category: str
    color_hex: str
    dimensions: List[DimensionAssessment]
    available_weight_percent: float
    missing_dimensions: List[str] = field(default_factory=list)
    threshold_note: str = (
        "Thresholds (0-3.9 Poor, 4-5.9 Average, 6-7.9 Good, 8-10 Excellent) are provisional "
        "rubric cutoffs and are not claimed to be statistically validated on a large population."
    )


def classify_score(score: float) -> str:
    """Classify a 0-10 score into Poor, Average, Good, or Excellent."""
    clamped = max(0.0, min(10.0, float(score)))
    if clamped < 4.0:
        return "Poor"
    if clamped < 6.0:
        return "Average"
    if clamped < 8.0:
        return "Good"
    return "Excellent"


def compute_weighted_score(dimensions: List[DimensionAssessment]) -> ScoringResult:
    """
    Compute weighted score on a 0-10 scale:
      Final score = Sum(dimension_score * weight_percent) / available_weight_percent

    When all 6 dimensions are available (weights sum to 100), this equals
    Sum(dimension_score * (weight_percent / 10)) / 10.
    Missing/unavailable dimensions (e.g., Visual presentation in audio-only recordings)
    are excluded from the denominator so the recording is not penalized.
    """
    available_dims = [d for d in dimensions if d.available and d.score is not None]
    missing_dims = [d.name for d in dimensions if not d.available or d.score is None]

    if not available_dims:
        return ScoringResult(
            final_score=0.0,
            category="Poor",
            color_hex=CATEGORY_COLORS["Poor"],
            dimensions=dimensions,
            available_weight_percent=0.0,
            missing_dimensions=missing_dims,
        )

    total_weight = sum(d.weight_percent for d in available_dims)
    weighted_sum = sum(
        max(0.0, min(10.0, float(d.score))) * d.weight_percent for d in available_dims
    )
    final_score = round(weighted_sum / total_weight, 2) if total_weight > 0 else 0.0
    category = classify_score(final_score)

    return ScoringResult(
        final_score=final_score,
        category=category,
        color_hex=CATEGORY_COLORS[category],
        dimensions=dimensions,
        available_weight_percent=total_weight,
        missing_dimensions=missing_dims,
    )
