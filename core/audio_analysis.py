"""Local audio analysis: Faster-Whisper transcription, acoustic metrics, and pedagogical discourse signals."""

from __future__ import annotations

import gc
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

_WHISPER_MODEL_CACHE: Dict[Tuple[str, str, str], object] = {}

GREETING_PATTERNS = re.compile(
    r"\b(hello|hi|good morning|good afternoon|good evening|welcome|how are you|introduce|name)\b",
    re.IGNORECASE,
)
HOMEWORK_CONCLUSION_PATTERNS = re.compile(
    r"\b(homework|home work|hw|assignment|practice|next class|see you|bye|thank you|conclude|wrap up|summary)\b",
    re.IGNORECASE,
)
STRUCTURE_PATTERNS = re.compile(
    r"\b(today we|last class|revision|recap|first|second|next|for example|let's solve|puzzle|activity|step)\b",
    re.IGNORECASE,
)
INTERACTION_PATTERNS = re.compile(
    r"\b(can you|could you|tell me|what do you|anyone|everyone|everybody|understand|clear|got it|raise your hand|turn on)\b",
    re.IGNORECASE,
)


@dataclass
class TranscriptSegment:
    """A timestamped speech segment."""

    start: float
    end: float
    text: str
    speaker: Optional[str] = None


@dataclass
class AudioAnalysisResult:
    """Measured acoustic observations and inferred discourse signals."""

    audio_available: bool
    has_speech: bool
    duration_seconds: float
    language: Optional[str] = None
    speaking_duration_seconds: float = 0.0
    silence_duration_seconds: float = 0.0
    speaking_ratio: float = 0.0
    short_pauses_count: int = 0
    long_dead_air_count: int = 0
    word_count: int = 0
    speech_pace_wpm: float = 0.0
    question_count: int = 0
    questions_per_minute: float = 0.0
    rms_energy_mean: float = 0.0
    rms_energy_std: float = 0.0
    snr_proxy_db: Optional[float] = None
    greeting_detected: bool = False
    greeting_timestamp: Optional[float] = None
    homework_or_conclusion_detected: bool = False
    conclusion_timestamp: Optional[float] = None
    structure_cues_count: int = 0
    interactive_prompts_count: int = 0
    speaker_turn_count: Optional[int] = None
    unique_speakers_count: Optional[int] = None
    transcript_segments: List[TranscriptSegment] = field(default_factory=list)
    evidence_timestamps: List[Dict[str, object]] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)


def _get_whisper_model():
    """Lazily load and cache Faster-Whisper model."""
    from faster_whisper import WhisperModel

    size = os.getenv("WHISPER_MODEL_SIZE", "tiny")
    device = os.getenv("WHISPER_DEVICE", "cpu")
    compute_type = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
    key = (size, device, compute_type)
    if key not in _WHISPER_MODEL_CACHE:
        _WHISPER_MODEL_CACHE[key] = WhisperModel(size, device=device, compute_type=compute_type)
    return _WHISPER_MODEL_CACHE[key]


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS or HH:MM:SS."""
    total = max(0, int(round(seconds)))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _compute_rms_frames(mono: np.ndarray, frame_length: int = 2048, hop_length: int = 512) -> np.ndarray:
    """Compute per-frame RMS energy using pure NumPy (avoids librosa/numba memory overhead)."""
    if len(mono) < frame_length:
        if len(mono) == 0:
            return np.array([], dtype=np.float32)
        return np.array([float(np.sqrt(np.mean(np.square(mono))))], dtype=np.float32)
    num_frames = 1 + (len(mono) - frame_length) // hop_length
    strides = (mono.strides[0] * hop_length, mono.strides[0])
    frames = np.lib.stride_tricks.as_strided(mono, shape=(num_frames, frame_length), strides=strides)
    return np.sqrt(np.mean(np.square(frames), axis=1)).astype(np.float32)


def _analyze_acoustics(wav_path: Path) -> Tuple[float, float, float, int, int, float, float, Optional[float]]:
    """Measure speaking/silence, pause distribution, energy dynamics, and SNR proxy in low-memory chunks."""
    info = sf.info(str(wav_path))
    sr = info.samplerate or 16000
    duration = float(info.frames / sr) if sr > 0 else 0.0
    if duration <= 0:
        return 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, None

    hop = 512
    frame_len = 2048
    # Stream 30-second blocks (~1.9 MB each) instead of loading entire WAV into RAM
    block_frames = sr * 30
    rms_chunks: List[np.ndarray] = []
    peak_amp = 0.0

    for block in sf.blocks(str(wav_path), blocksize=block_frames, dtype="float32", always_2d=True):
        mono = np.mean(block, axis=1) if block.shape[1] > 1 else block[:, 0]
        if len(mono) == 0:
            continue
        peak_amp = max(peak_amp, float(np.max(np.abs(mono))))
        block_rms = _compute_rms_frames(mono, frame_length=frame_len, hop_length=hop)
        if len(block_rms) > 0:
            rms_chunks.append(block_rms)

    if peak_amp < 1e-6 or not rms_chunks:
        return round(duration, 2), 0.0, round(duration, 2), 0, 0, 0.0, 0.0, None

    rms = np.concatenate(rms_chunks)
    rms_mean = float(np.mean(rms))
    rms_std = float(np.std(rms))

    # Adaptive speech/silence threshold using 20th percentile noise floor
    noise_floor = float(np.percentile(rms, 20))
    speech_thresh = max(noise_floor * 2.5, 0.008)
    speech_frames = rms > speech_thresh

    frame_dur = hop / sr
    speaking_dur = float(np.sum(speech_frames) * frame_dur)
    silence_dur = max(0.0, duration - speaking_dur)

    # Count pauses by contiguous non-speech runs
    short_pauses = 0
    long_dead_air = 0
    run = 0
    for is_speech in speech_frames:
        if not is_speech:
            run += 1
        else:
            pause_sec = run * frame_dur
            if 1.0 <= pause_sec <= 4.0:
                short_pauses += 1
            elif pause_sec > 10.0:
                long_dead_air += 1
            run = 0
    if run > 0:
        pause_sec = run * frame_dur
        if 1.0 <= pause_sec <= 4.0:
            short_pauses += 1
        elif pause_sec > 10.0:
            long_dead_air += 1

    # SNR proxy: ratio of 85th percentile (speech) to 15th percentile (background) RMS in dB
    speech_level = float(np.percentile(rms, 85))
    bg_level = max(float(np.percentile(rms, 15)), 1e-6)
    snr_proxy_db = round(20.0 * float(np.log10(max(speech_level, 1e-6) / bg_level)), 1)

    return (
        round(duration, 2),
        round(speaking_dur, 2),
        round(silence_dur, 2),
        short_pauses,
        long_dead_air,
        round(rms_mean, 5),
        round(rms_std, 5),
        snr_proxy_db,
    )


def _extract_discourse_metrics(
    segments: List[TranscriptSegment],
    duration_seconds: float,
    speaking_duration_seconds: float,
) -> Dict[str, object]:
    """Extract pedagogical and conversational signals from timestamped transcript segments."""
    word_count = 0
    question_count = 0
    greeting_detected = False
    greeting_ts: Optional[float] = None
    homework_detected = False
    conclusion_ts: Optional[float] = None
    structure_cues = 0
    interactive_prompts = 0
    evidence: List[Dict[str, object]] = []

    speakers = [s.speaker for s in segments if s.speaker]
    unique_speakers = len(set(speakers)) if speakers else None
    speaker_turns = None
    if speakers:
        turns = 1
        for i in range(1, len(speakers)):
            if speakers[i] != speakers[i - 1]:
                turns += 1
        speaker_turns = turns

    late_cutoff = max(0.0, duration_seconds * 0.70)

    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        words = text.split()
        word_count += len(words)

        is_question = "?" in text or bool(
            re.match(r"^(what|why|how|who|when|where|can|could|do|did|is|are|will)\b", text, re.I)
        )
        if is_question:
            question_count += 1
            if len([e for e in evidence if e["type"] == "question"]) < 4:
                evidence.append(
                    {
                        "type": "question",
                        "timestamp": round(seg.start, 1),
                        "time_str": format_timestamp(seg.start),
                        "observation": f"Question asked: \"{text[:120]}\"",
                    }
                )

        if seg.start <= 180.0 and not greeting_detected and GREETING_PATTERNS.search(text):
            greeting_detected = True
            greeting_ts = round(seg.start, 1)
            evidence.append(
                {
                    "type": "greeting",
                    "timestamp": greeting_ts,
                    "time_str": format_timestamp(greeting_ts),
                    "observation": f"Opening greeting/rapport cue: \"{text[:120]}\"",
                }
            )

        if seg.start >= late_cutoff and HOMEWORK_CONCLUSION_PATTERNS.search(text):
            if not homework_detected:
                homework_detected = True
                conclusion_ts = round(seg.start, 1)
                evidence.append(
                    {
                        "type": "conclusion",
                        "timestamp": conclusion_ts,
                        "time_str": format_timestamp(conclusion_ts),
                        "observation": f"Wrap-up / homework cue: \"{text[:120]}\"",
                    }
                )

        if STRUCTURE_PATTERNS.search(text):
            structure_cues += 1

        if INTERACTION_PATTERNS.search(text):
            interactive_prompts += 1

    effective_speaking_min = max(speaking_duration_seconds / 60.0, 0.1)
    total_min = max(duration_seconds / 60.0, 0.1)
    pace_wpm = round(word_count / effective_speaking_min, 1) if word_count > 0 else 0.0
    qpm = round(question_count / total_min, 2)

    return {
        "word_count": word_count,
        "speech_pace_wpm": pace_wpm,
        "question_count": question_count,
        "questions_per_minute": qpm,
        "greeting_detected": greeting_detected,
        "greeting_timestamp": greeting_ts,
        "homework_or_conclusion_detected": homework_detected,
        "conclusion_timestamp": conclusion_ts,
        "structure_cues_count": structure_cues,
        "interactive_prompts_count": interactive_prompts,
        "speaker_turn_count": speaker_turns,
        "unique_speakers_count": unique_speakers,
        "evidence_timestamps": evidence,
    }


def analyze_audio(
    wav_path: Optional[Path],
    duration_seconds: float = 0.0,
    run_transcription: bool = True,
    preloaded_segments: Optional[List[TranscriptSegment]] = None,
) -> AudioAnalysisResult:
    """Analyze audio acoustics and transcribe speech locally with Faster-Whisper."""
    if wav_path is None or not wav_path.exists():
        return AudioAnalysisResult(
            audio_available=False,
            has_speech=False,
            duration_seconds=duration_seconds,
            limitations=["No audio stream was available in this recording."],
        )

    (
        measured_dur,
        speaking_dur,
        silence_dur,
        short_pauses,
        long_dead_air,
        rms_mean,
        rms_std,
        snr_proxy_db,
    ) = _analyze_acoustics(wav_path)

    dur = measured_dur or duration_seconds
    limitations: List[str] = []

    if speaking_dur <= 0.5 and not preloaded_segments:
        limitations.append("Audio stream contains little or no detectable speech (silent or near-silent).")
        return AudioAnalysisResult(
            audio_available=True,
            has_speech=False,
            duration_seconds=dur,
            speaking_duration_seconds=speaking_dur,
            silence_duration_seconds=silence_dur,
            speaking_ratio=0.0,
            short_pauses_count=short_pauses,
            long_dead_air_count=long_dead_air,
            rms_energy_mean=rms_mean,
            rms_energy_std=rms_std,
            snr_proxy_db=snr_proxy_db,
            limitations=limitations,
        )

    segments: List[TranscriptSegment] = list(preloaded_segments or [])
    language: Optional[str] = None

    if run_transcription and not segments:
        try:
            model = _get_whisper_model()
            model_size = os.getenv("WHISPER_MODEL_SIZE", "tiny")
            raw_segments, info = model.transcribe(
                str(wav_path),
                beam_size=1,
                vad_filter=(model_size != "tiny"),
            )
            language = getattr(info, "language", None)
            for s in raw_segments:
                txt = (s.text or "").strip()
                if txt:
                    segments.append(TranscriptSegment(start=float(s.start), end=float(s.end), text=txt))
            gc.collect()
        except Exception as exc:  # pragma: no cover - defensive runtime fallback
            limitations.append(f"Local speech transcription failed: {exc}")

    if not segments:
        limitations.append("No intelligible speech segments were transcribed.")

    discourse = _extract_discourse_metrics(segments, dur, speaking_dur)
    speaking_ratio = round(speaking_dur / dur, 3) if dur > 0 else 0.0

    if discourse["unique_speakers_count"] is None:
        limitations.append(
            "Single-channel audio without speaker diarization labels; teacher vs. student turn-taking is inferred from question/prompt patterns."
        )

    return AudioAnalysisResult(
        audio_available=True,
        has_speech=len(segments) > 0 or speaking_dur > 1.0,
        duration_seconds=dur,
        language=language,
        speaking_duration_seconds=speaking_dur,
        silence_duration_seconds=silence_dur,
        speaking_ratio=speaking_ratio,
        short_pauses_count=short_pauses,
        long_dead_air_count=long_dead_air,
        word_count=int(discourse["word_count"]),
        speech_pace_wpm=float(discourse["speech_pace_wpm"]),
        question_count=int(discourse["question_count"]),
        questions_per_minute=float(discourse["questions_per_minute"]),
        rms_energy_mean=rms_mean,
        rms_energy_std=rms_std,
        snr_proxy_db=snr_proxy_db,
        greeting_detected=bool(discourse["greeting_detected"]),
        greeting_timestamp=discourse["greeting_timestamp"],
        homework_or_conclusion_detected=bool(discourse["homework_or_conclusion_detected"]),
        conclusion_timestamp=discourse["conclusion_timestamp"],
        structure_cues_count=int(discourse["structure_cues_count"]),
        interactive_prompts_count=int(discourse["interactive_prompts_count"]),
        speaker_turn_count=discourse["speaker_turn_count"],
        unique_speakers_count=discourse["unique_speakers_count"],
        transcript_segments=segments,
        evidence_timestamps=list(discourse["evidence_timestamps"]),
        limitations=limitations,
    )
