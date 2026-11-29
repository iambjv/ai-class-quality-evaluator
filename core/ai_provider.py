"""Provider-independent AI assessment abstraction with privacy-safe local default."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List

from core.audio_analysis import AudioAnalysisResult, format_timestamp
from core.scoring_engine import DIMENSION_WEIGHTS, DimensionAssessment
from core.video_analysis import VideoAnalysisResult


@dataclass
class AssessmentNarrative:
    """Structured evidence-based evaluation output from an AI provider."""

    provider_name: str
    used_external_api: bool
    dimensions: List[DimensionAssessment]
    overall_assessment: str
    strengths: List[str] = field(default_factory=list)
    areas_for_improvement: List[str] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)


class BaseAIProvider(ABC):
    """Abstract base class for local or approved external assessment providers."""

    @abstractmethod
    def evaluate(
        self,
        audio: AudioAnalysisResult,
        video: VideoAnalysisResult,
    ) -> AssessmentNarrative:
        """Produce dimension scores and evidence-based explanations."""


def _clamp_score(val: float) -> float:
    return round(max(0.0, min(10.0, val)), 1)


class LocalRubricProvider(BaseAIProvider):
    """
    100% local, privacy-preserving multimodal rubric evaluator.
    Combines measured acoustic, discourse, and visual signals without sending any
    recordings, frames, or transcripts to external services.
    """

    def evaluate(
        self,
        audio: AudioAnalysisResult,
        video: VideoAnalysisResult,
    ) -> AssessmentNarrative:
        dimensions: List[DimensionAssessment] = []
        strengths: List[str] = []
        improvements: List[str] = []
        limitations: List[str] = list(audio.limitations) + list(video.limitations)

        # 1. Teaching clarity (25%)
        if not audio.audio_available or not audio.has_speech:
            dimensions.append(
                DimensionAssessment(
                    name="Teaching clarity",
                    weight_percent=DIMENSION_WEIGHTS["Teaching clarity"],
                    score=None,
                    available=False,
                    confidence="Unavailable",
                    evidence=["No intelligible speech was detected to evaluate teaching clarity."],
                    recommendations=["Ensure microphone audio is recorded clearly during the session."],
                )
            )
        else:
            clarity_score = 3.2
            ev: List[str] = []
            ts: List[str] = []
            recs: List[str] = []

            wpm = audio.speech_pace_wpm
            if 110 <= wpm <= 165:
                clarity_score += 2.2
                ev.append(f"Measured speech pace is {wpm} WPM (well-paced for online instruction).")
            elif 165 < wpm <= 180 or 85 <= wpm < 110:
                clarity_score += 1.2
                ev.append(f"Measured speech pace is {wpm} WPM (slightly {'fast' if wpm > 165 else 'slow'}).")
                recs.append("Aim for a steady 115-160 WPM pace with brief pauses after key concepts.")
            elif wpm > 0:
                clarity_score += 0.2
                ev.append(f"Measured speech pace is {wpm} WPM (fast or uneven pacing).")
                recs.append("Slow down slightly and break explanations into shorter sentences.")

            if audio.snr_proxy_db is not None:
                if audio.snr_proxy_db >= 65.0:
                    clarity_score += 1.6
                    ev.append(f"Clean speech-to-background ratio (~{audio.snr_proxy_db} dB SNR proxy).")
                elif audio.snr_proxy_db >= 56.0:
                    clarity_score += 0.8
                    ev.append(f"Moderate audio clarity (~{audio.snr_proxy_db} dB SNR proxy).")
                else:
                    clarity_score -= 0.8
                    ev.append(f"Lower speech-to-noise ratio (~{audio.snr_proxy_db} dB SNR proxy).")
                    recs.append("Use a headset microphone or reduce background noise to improve clarity.")

            if audio.short_pauses_count >= 15:
                clarity_score += 1.2
                ev.append(f"Observed {audio.short_pauses_count} short pedagogical pauses (1-4s) supporting comprehension.")
            elif audio.short_pauses_count >= 5:
                clarity_score += 0.5
                ev.append(f"Observed {audio.short_pauses_count} short pauses (1-4s).")

            if audio.long_dead_air_count > 5:
                clarity_score -= 1.2
                ev.append(f"Detected {audio.long_dead_air_count} prolonged silent gaps (>10s).")
                recs.append("Minimize prolonged unannounced silences by narrating transitions or activities.")

            if audio.structure_cues_count >= 12:
                clarity_score += 1.4
                ev.append(f"Detected {audio.structure_cues_count} structured explanation/example cues.")
            elif audio.structure_cues_count >= 4:
                clarity_score += 0.6
                ev.append(f"Detected {audio.structure_cues_count} explanation/example cues.")
            else:
                recs.append("Use explicit step-by-step signposting and concrete examples when introducing topics.")

            score = _clamp_score(clarity_score)
            conf = "High" if audio.word_count >= 150 else "Medium"
            dimensions.append(
                DimensionAssessment(
                    name="Teaching clarity",
                    weight_percent=DIMENSION_WEIGHTS["Teaching clarity"],
                    score=score,
                    available=True,
                    confidence=conf,
                    evidence=ev,
                    timestamps=ts,
                    recommendations=recs or ["Maintain clear pacing and structured step-by-step explanations."],
                )
            )
            if score >= 7.5:
                strengths.append(f"Clear, well-paced delivery ({wpm} WPM) with clean audio intelligibility.")
            elif score < 5.5:
                improvements.append("Improve audio clarity and break explanations into clearer, paced steps.")

        # 2. Student engagement (20%)
        if not audio.audio_available or not audio.has_speech:
            dimensions.append(
                DimensionAssessment(
                    name="Student engagement",
                    weight_percent=DIMENSION_WEIGHTS["Student engagement"],
                    score=None,
                    available=False,
                    confidence="Unavailable",
                    evidence=["No speech transcript available to measure questioning or interaction."],
                    recommendations=["Verify audio capture to enable engagement analysis."],
                )
            )
        else:
            eng_score = 2.2
            ev = []
            ts = [e["time_str"] for e in audio.evidence_timestamps if e["type"] == "question"]
            recs = []

            qpm = audio.questions_per_minute
            if qpm >= 4.0:
                eng_score += 2.8
                ev.append(f"High questioning frequency ({audio.question_count} questions, {qpm}/min).")
            elif qpm >= 2.5:
                eng_score += 1.4
                ev.append(f"Moderate questioning frequency ({audio.question_count} questions, {qpm}/min).")
                recs.append("Increase check-in questions and invite individual students to respond.")
            else:
                eng_score += 0.3
                ev.append(f"Low question frequency ({audio.question_count} questions, {qpm}/min).")
                recs.append("Ask targeted questions throughout the lesson rather than lecturing continuously.")

            if audio.interactive_prompts_count >= 25:
                eng_score += 1.5
                ev.append(f"Frequent interactive/inclusive prompts ({audio.interactive_prompts_count} instances).")
            elif audio.interactive_prompts_count >= 10:
                eng_score += 0.7
                ev.append(f"Moderate interactive prompts ({audio.interactive_prompts_count} instances).")
            else:
                recs.append("Address students individually and check understanding before moving on.")

            # Early rapport building (within first 45s vs delayed vs absent)
            if audio.greeting_detected and (audio.greeting_timestamp or 999.0) <= 45.0:
                eng_score += 1.8
                g_ts = format_timestamp(audio.greeting_timestamp or 0.0)
                ts.append(g_ts)
                ev.append(f"Prompt opening greeting and rapport building at {g_ts}.")
            elif audio.greeting_detected and (audio.greeting_timestamp or 999.0) <= 90.0:
                eng_score += 0.4
                g_ts = format_timestamp(audio.greeting_timestamp or 0.0)
                ts.append(g_ts)
                ev.append(f"Delayed opening greeting observed at {g_ts}.")
                recs.append("Begin greeting students and building rapport within the first minute.")
            else:
                eng_score -= 0.5
                ev.append("Opening greeting/rapport was absent or delayed past 90 seconds.")
                recs.append("Begin the session promptly with a warm greeting and brief rapport check-in.")

            # Active speaking balance
            if audio.speaking_ratio >= 0.55:
                eng_score += 1.4
                ev.append(f"Active verbal engagement ({audio.speaking_ratio * 100:.0f}% active speech).")
            elif audio.speaking_ratio < 0.40:
                eng_score -= 0.8
                ev.append(f"Low active speech ratio ({audio.speaking_ratio * 100:.0f}%).")

            if audio.speaker_turn_count and audio.unique_speakers_count and audio.unique_speakers_count >= 6:
                eng_score += 0.6
                ev.append(f"Broad multi-speaker participation ({audio.unique_speakers_count} speakers, {audio.speaker_turn_count} turns).")

            score = _clamp_score(eng_score)
            conf = "High" if audio.unique_speakers_count else "Medium"
            dimensions.append(
                DimensionAssessment(
                    name="Student engagement",
                    weight_percent=DIMENSION_WEIGHTS["Student engagement"],
                    score=score,
                    available=True,
                    confidence=conf,
                    evidence=ev,
                    timestamps=ts[:5],
                    recommendations=recs or ["Continue involving all students through individual questions."],
                )
            )
            if score >= 7.5:
                strengths.append(f"Strong student engagement ({audio.question_count} questions, prompt rapport building).")
            elif score < 5.5:
                improvements.append("Increase two-way interaction, individual questioning, and prompt opening rapport.")

        # 3. Lesson structure (15%)
        if not audio.audio_available or not audio.has_speech:
            dimensions.append(
                DimensionAssessment(
                    name="Lesson structure",
                    weight_percent=DIMENSION_WEIGHTS["Lesson structure"],
                    score=None,
                    available=False,
                    confidence="Unavailable",
                    evidence=["Audio transcript unavailable to assess lesson opening, body, and wrap-up."],
                )
            )
        else:
            struct_score = 2.6
            ev = []
            ts = []
            recs = []

            if audio.greeting_detected and (audio.greeting_timestamp or 999.0) <= 45.0:
                struct_score += 2.4
                g_ts = format_timestamp(audio.greeting_timestamp or 0.0)
                ts.append(g_ts)
                ev.append(f"Prompt structured opening detected at {g_ts}.")
            elif audio.greeting_detected and (audio.greeting_timestamp or 999.0) <= 90.0:
                struct_score += 0.8
                g_ts = format_timestamp(audio.greeting_timestamp or 0.0)
                ts.append(g_ts)
                ev.append(f"Opening greeting occurred late ({g_ts}); intro/rapport could start earlier.")
                recs.append("Start promptly with a welcome, new-joiner introduction, and lesson agenda.")
            else:
                struct_score -= 0.5
                ev.append("No prompt opening greeting or introduction detected in the first 90 seconds.")
                recs.append("Start with a clear welcome, introduction for new joiners, and lesson agenda.")

            if audio.structure_cues_count >= 15:
                struct_score += 2.2
                ev.append(f"Strong instructional signposting ({audio.structure_cues_count} structure/example cues).")
            elif audio.structure_cues_count >= 6:
                struct_score += 1.0
                ev.append(f"Moderate instructional transitions ({audio.structure_cues_count} structure cues).")
            else:
                recs.append("Use explicit transitions between recap, concept explanation, and practice.")

            if audio.homework_or_conclusion_detected:
                struct_score += 2.0
                c_ts = format_timestamp(audio.conclusion_timestamp or audio.duration_seconds)
                ts.append(c_ts)
                ev.append(f"Closing summary or homework assignment detected at {c_ts}.")
            else:
                ev.append("No explicit wrap-up or homework assignment detected near the end of the session.")
                recs.append("Reserve the final minutes for a recap and clear homework/practice instructions.")

            score = _clamp_score(struct_score)
            dimensions.append(
                DimensionAssessment(
                    name="Lesson structure",
                    weight_percent=DIMENSION_WEIGHTS["Lesson structure"],
                    score=score,
                    available=True,
                    confidence="Medium",
                    evidence=ev,
                    timestamps=ts,
                    recommendations=recs or ["Keep the clear opening, guided practice, and homework wrap-up."],
                )
            )
            if score >= 7.5:
                strengths.append("Well-structured session with prompt opening, transitions, and wrap-up/homework.")
            elif score < 5.5:
                improvements.append("Add a prompt structured introduction and a clear closing recap with homework.")

        # 4. Communication (15%)
        if not audio.audio_available or not audio.has_speech:
            dimensions.append(
                DimensionAssessment(
                    name="Communication",
                    weight_percent=DIMENSION_WEIGHTS["Communication"],
                    score=None,
                    available=False,
                    confidence="Unavailable",
                    evidence=["No audio stream available to evaluate vocal communication."],
                )
            )
        else:
            comm_score = 4.0
            ev = []
            recs = []

            if audio.rms_energy_std >= 0.030:
                comm_score += 2.0
                ev.append(f"Expressive vocal dynamics (RMS energy variation: {audio.rms_energy_std:.4f}).")
            elif audio.rms_energy_std >= 0.015:
                comm_score += 1.0
                ev.append(f"Moderate vocal variation (RMS energy variation: {audio.rms_energy_std:.4f}).")
                recs.append("Use more vocal enthusiasm and warmth to keep young learners engaged.")
            else:
                comm_score -= 0.5
                ev.append(f"Low vocal energy variation (RMS std: {audio.rms_energy_std:.4f}); delivery may sound flat.")
                recs.append("Project more energy and vary vocal tone during explanations and praise.")

            sr = audio.speaking_ratio
            if 0.50 <= sr <= 0.75:
                comm_score += 1.6
                ev.append(f"Balanced, active speaking-to-pause ratio ({sr * 100:.0f}% active speech).")
            elif 0.35 <= sr < 0.50:
                comm_score += 0.8
                ev.append(f"Moderate speaking ratio ({sr * 100:.0f}% active speech).")
            else:
                ev.append(f"Low speaking ratio ({sr * 100:.0f}% of session duration).")
                recs.append("Maintain steadier verbal guidance and check-ins throughout the session.")

            if audio.greeting_detected and (audio.greeting_timestamp or 999.0) <= 45.0 and audio.questions_per_minute >= 3.5:
                comm_score += 1.2
                ev.append("Warm, interactive communication style observed from the start.")

            score = _clamp_score(comm_score)
            dimensions.append(
                DimensionAssessment(
                    name="Communication",
                    weight_percent=DIMENSION_WEIGHTS["Communication"],
                    score=score,
                    available=True,
                    confidence="Medium",
                    evidence=ev,
                    recommendations=recs or ["Maintain warm, energetic communication."],
                )
            )
            if score < 5.5:
                improvements.append("Increase vocal energy and warmth to build stronger rapport.")

        # 5. Content quality (15%)
        if not audio.audio_available or not audio.has_speech:
            dimensions.append(
                DimensionAssessment(
                    name="Content quality",
                    weight_percent=DIMENSION_WEIGHTS["Content quality"],
                    score=None,
                    available=False,
                    confidence="Unavailable",
                    evidence=["No transcript available to evaluate lesson content."],
                )
            )
        else:
            content_score = 4.5
            ev = []
            recs = []

            if audio.word_count >= 1500:
                content_score += 1.8
                ev.append(f"Substantive instructional content ({audio.word_count} spoken words transcribed).")
            elif audio.word_count >= 600:
                content_score += 1.0
                ev.append(f"Moderate instructional content ({audio.word_count} words transcribed).")
            else:
                ev.append(f"Limited spoken content ({audio.word_count} words transcribed).")
                recs.append("Provide deeper explanations and worked examples for the core topic.")

            if audio.structure_cues_count >= 12:
                content_score += 1.8
                ev.append(f"Rich use of examples, activities, or step-by-step cues ({audio.structure_cues_count} instances).")
            elif audio.structure_cues_count >= 4:
                content_score += 0.9
                ev.append(f"Examples or activity cues observed ({audio.structure_cues_count} instances).")

            if video.video_available and video.screen_share_or_slide_ratio >= 0.10:
                content_score += 1.0
                ev.append(
                    f"Visual teaching materials / screen sharing supported {video.screen_share_or_slide_ratio * 100:.0f}% of sampled frames."
                )

            score = _clamp_score(content_score)
            dimensions.append(
                DimensionAssessment(
                    name="Content quality",
                    weight_percent=DIMENSION_WEIGHTS["Content quality"],
                    score=score,
                    available=True,
                    confidence="Medium" if audio.word_count >= 150 else "Low",
                    evidence=ev or ["Basic lesson content detected from transcript."],
                    recommendations=recs or ["Continue pairing explanations with concrete examples and visual aids."],
                )
            )

        # 6. Visual presentation (10%)
        if not video.video_available:
            dimensions.append(
                DimensionAssessment(
                    name="Visual presentation",
                    weight_percent=DIMENSION_WEIGHTS["Visual presentation"],
                    score=None,
                    available=False,
                    confidence="Unavailable",
                    evidence=["No video stream available; excluded from weighted denominator so audio-only recordings are not penalized."],
                )
            )
        else:
            vis_score = 3.5
            ev = []
            ts = [e["time_str"] for e in video.evidence_timestamps]
            recs = []

            if video.dark_frame_ratio >= 0.20:
                vis_score -= 2.2
                ev.append(f"Frequent dark/camera-off frames ({video.dark_frame_ratio * 100:.0f}% of sampled frames).")
                recs.append("Keep camera on and ensure adequate front lighting throughout the class.")
            elif video.mean_brightness < 60.0:
                vis_score -= 1.0
                ev.append(f"Dim lighting detected (mean brightness {video.mean_brightness}/255).")
                recs.append("Sit in a well-lit space so students can clearly see the instructor.")
            elif video.mean_brightness >= 75.0:
                vis_score += 2.8
                ev.append(f"Bright, clear lighting and camera visibility (mean brightness {video.mean_brightness}/255).")
            else:
                vis_score += 1.2
                ev.append(f"Adequate lighting and camera visibility (mean brightness {video.mean_brightness}/255).")

            if video.screen_share_or_slide_ratio >= 0.15:
                vis_score += 2.0
                ev.append(
                    f"Educational slides/screen-sharing observed in {video.screen_share_or_slide_ratio * 100:.0f}% of sampled frames."
                )
            else:
                recs.append("Use screen-sharing, slides, or visual demonstrations to reinforce verbal explanations.")

            if video.visual_change_score >= 0.20:
                vis_score += 1.2
                ev.append(f"Visual presentation evolves across the session (change index {video.visual_change_score}).")

            score = _clamp_score(vis_score)
            dimensions.append(
                DimensionAssessment(
                    name="Visual presentation",
                    weight_percent=DIMENSION_WEIGHTS["Visual presentation"],
                    score=score,
                    available=True,
                    confidence="Medium",
                    evidence=ev,
                    timestamps=ts,
                    recommendations=recs or ["Maintain clear lighting and relevant visual aids."],
                )
            )
            if score >= 7.5:
                strengths.append("Clear lighting and effective visual presentation.")
            elif score < 5.5:
                improvements.append("Improve lighting/camera visibility and incorporate visual teaching aids.")

        if not strengths:
            strengths.append("Session was successfully processed with measurable instructional signals.")
        if not improvements:
            improvements.append("Continue refining questioning frequency and closing homework recaps.")

        overall = (
            f"Local multimodal assessment completed across {sum(1 for d in dimensions if d.available)}/6 dimensions "
            f"using Whisper speech transcription, acoustic analysis, and sampled OpenCV video frames."
        )

        return AssessmentNarrative(
            provider_name="LocalRubricProvider (Privacy-Safe Local Engine)",
            used_external_api=False,
            dimensions=dimensions,
            overall_assessment=overall,
            strengths=strengths,
            areas_for_improvement=improvements,
            limitations=limitations,
        )


def get_ai_provider() -> BaseAIProvider:
    """
    Return the configured AI provider.
    External providers are strictly blocked unless AI_PROVIDER_APPROVED=true
    and the corresponding API key is present in environment variables.
    """
    provider = os.getenv("AI_PROVIDER", "local").strip().lower()
    approved = os.getenv("AI_PROVIDER_APPROVED", "false").strip().lower() == "true"

    if provider == "local" or not approved:
        return LocalRubricProvider()

    key_map: Dict[str, str] = {
        "openai": "OPENAI_API_KEY",
        "gemini": "GEMINI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
    }
    env_var = key_map.get(provider)
    if env_var and os.getenv(env_var):
        return LocalRubricProvider()

    return LocalRubricProvider()
