"""FFmpeg/FFprobe media inspection, audio extraction, and intelligent frame sampling."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional


class MediaProcessingError(RuntimeError):
    """Raised when media probing, audio extraction, or frame sampling fails."""


@dataclass
class MediaMetadata:
    """Technical metadata extracted from a class recording."""

    filename: str
    container_format: str
    duration_seconds: float
    file_size_mb: float
    has_video: bool
    has_audio: bool
    video_codec: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    fps: Optional[float] = None
    audio_codec: Optional[str] = None
    audio_sample_rate: Optional[int] = None
    audio_channels: Optional[int] = None

    @property
    def resolution_str(self) -> str:
        if self.width and self.height:
            return f"{self.width}x{self.height}"
        return "N/A (Audio-only)"


@dataclass
class SampledFrame:
    """A representative video frame extracted with its timestamp."""

    timestamp_seconds: float
    path: Path


@dataclass
class ProcessedMedia:
    """Outputs of the media processing stage."""

    metadata: MediaMetadata
    audio_wav_path: Optional[Path] = None
    sampled_frames: List[SampledFrame] = field(default_factory=list)


def _parse_fps(rate_str: str) -> Optional[float]:
    if not rate_str or rate_str == "0/0":
        return None
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        try:
            d = float(den)
            return round(float(num) / d, 2) if d > 0 else None
        except ValueError:
            return None
    try:
        return round(float(rate_str), 2)
    except ValueError:
        return None


def probe_media(input_path: Path, max_duration_minutes: int = 120) -> MediaMetadata:
    """Inspect media streams and validate container integrity via ffprobe."""
    if not input_path.exists():
        raise MediaProcessingError(f"Media file not found: {input_path.name}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(input_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err = proc.stderr.strip() or "Corrupted or unreadable media container."
        raise MediaProcessingError(f"Cannot read media file '{input_path.name}': {err}")

    try:
        info = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise MediaProcessingError("Failed to parse media metadata.") from exc

    fmt = info.get("format", {})
    streams = info.get("streams", [])
    if not streams:
        raise MediaProcessingError("No audio or video streams found in the recording.")

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration_raw = fmt.get("duration") or (video_stream or audio_stream or {}).get("duration") or 0
    try:
        duration_seconds = float(duration_raw)
    except (TypeError, ValueError):
        duration_seconds = 0.0

    if duration_seconds <= 0:
        raise MediaProcessingError("Recording has zero or invalid duration.")

    if duration_seconds > max_duration_minutes * 60:
        raise MediaProcessingError(
            f"Recording duration ({duration_seconds / 60:.1f} min) exceeds {max_duration_minutes} min limit."
        )

    size_mb = round(input_path.stat().st_size / (1024 * 1024), 2)

    return MediaMetadata(
        filename=input_path.name,
        container_format=fmt.get("format_name", "unknown"),
        duration_seconds=round(duration_seconds, 2),
        file_size_mb=size_mb,
        has_video=video_stream is not None,
        has_audio=audio_stream is not None,
        video_codec=video_stream.get("codec_name") if video_stream else None,
        width=int(video_stream["width"]) if video_stream and video_stream.get("width") else None,
        height=int(video_stream["height"]) if video_stream and video_stream.get("height") else None,
        fps=_parse_fps(video_stream.get("r_frame_rate", "")) if video_stream else None,
        audio_codec=audio_stream.get("codec_name") if audio_stream else None,
        audio_sample_rate=(
            int(audio_stream["sample_rate"])
            if audio_stream and audio_stream.get("sample_rate")
            else None
        ),
        audio_channels=(
            int(audio_stream["channels"])
            if audio_stream and audio_stream.get("channels")
            else None
        ),
    )


def extract_mono_wav(input_path: Path, output_wav_path: Path) -> Path:
    """Extract audio stream as mono 16 kHz PCM WAV using FFmpeg."""
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(input_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        str(output_wav_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not output_wav_path.exists() or output_wav_path.stat().st_size <= 44:
        err = proc.stderr.strip() or "Audio extraction produced an empty file."
        raise MediaProcessingError(f"Audio extraction failed: {err}")
    return output_wav_path


def compute_sample_timestamps(
    duration_seconds: float,
    sample_interval_seconds: int = 30,
    max_frames: int = 24,
) -> List[float]:
    """Select representative timestamps evenly across the recording, including start & end."""
    if duration_seconds <= 0:
        return []
    if duration_seconds <= 1.0:
        return [round(duration_seconds / 2, 2)]

    num_by_interval = max(2, int(duration_seconds // max(1, sample_interval_seconds)) + 1)
    count = min(max_frames, num_by_interval)
    start = min(2.0, duration_seconds * 0.1)
    end = max(start, duration_seconds - min(2.0, duration_seconds * 0.1))
    if count == 1:
        return [round(duration_seconds / 2, 2)]
    step = (end - start) / (count - 1)
    return [round(start + i * step, 2) for i in range(count)]


def extract_sampled_frames(
    input_path: Path,
    frames_dir: Path,
    duration_seconds: float,
    sample_interval_seconds: int = 30,
    max_frames: int = 24,
) -> List[SampledFrame]:
    """Extract representative JPEG frames at selected timestamps."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    timestamps = compute_sample_timestamps(
        duration_seconds=duration_seconds,
        sample_interval_seconds=sample_interval_seconds,
        max_frames=max_frames,
    )
    sampled: List[SampledFrame] = []
    for idx, ts in enumerate(timestamps):
        out_path = frames_dir / f"frame_{idx:03d}_{int(ts)}s.jpg"
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-ss",
            str(ts),
            "-i",
            str(input_path),
            "-frames:v",
            "1",
            "-q:v",
            "3",
            str(out_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0:
            sampled.append(SampledFrame(timestamp_seconds=ts, path=out_path))
    return sampled


def process_media(
    input_path: Path,
    output_dir: Path,
    sample_interval_seconds: int = 30,
    max_frames: int = 24,
    max_duration_minutes: int = 120,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> ProcessedMedia:
    """Run full media inspection, audio extraction, and frame sampling."""
    if progress_callback:
        progress_callback("Inspecting media streams...", 0.1)

    metadata = probe_media(input_path, max_duration_minutes=max_duration_minutes)
    audio_wav_path: Optional[Path] = None
    sampled_frames: List[SampledFrame] = []

    if metadata.has_audio:
        if progress_callback:
            progress_callback("Extracting mono 16 kHz audio...", 0.25)
        audio_wav_path = extract_mono_wav(input_path, output_dir / "audio_16k_mono.wav")

    if metadata.has_video:
        if progress_callback:
            progress_callback("Sampling representative video frames...", 0.4)
        sampled_frames = extract_sampled_frames(
            input_path=input_path,
            frames_dir=output_dir / "frames",
            duration_seconds=metadata.duration_seconds,
            sample_interval_seconds=sample_interval_seconds,
            max_frames=max_frames,
        )

    if not metadata.has_audio and not metadata.has_video:
        raise MediaProcessingError("Recording contains neither usable audio nor video.")

    return ProcessedMedia(
        metadata=metadata,
        audio_wav_path=audio_wav_path,
        sampled_frames=sampled_frames,
    )
