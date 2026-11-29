"""Tests for FFmpeg media probing, audio extraction, frame sampling, and edge cases."""

import subprocess
from pathlib import Path

import pytest

from core.audio_analysis import analyze_audio
from core.video_analysis import analyze_video_frames
from utils.media_processor import MediaProcessingError, process_media


def _make_synthetic_mp4(path: Path, with_audio: bool = True, silent_audio: bool = False) -> None:
    """Create a tiny 3-second synthetic MP4 using FFmpeg."""
    if with_audio:
        a_src = "anullsrc=r=16000:cl=mono" if silent_audio else "sine=frequency=440:duration=3"
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc=duration=3:size=320x240:rate=10",
            "-f", "lavfi", "-i", a_src,
            "-t", "3", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            str(path),
        ]
    else:
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc=duration=3:size=320x240:rate=10",
            "-t", "3", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(path),
        ]
    subprocess.run(cmd, check=True)


def test_audio_and_frame_extraction(tmp_path: Path) -> None:
    video_path = tmp_path / "sample.mp4"
    _make_synthetic_mp4(video_path, with_audio=True, silent_audio=False)

    out_dir = tmp_path / "work"
    out_dir.mkdir()
    processed = process_media(video_path, out_dir, sample_interval_seconds=1, max_frames=3)

    assert processed.metadata.has_video is True
    assert processed.metadata.has_audio is True
    assert processed.metadata.resolution_str == "320x240"
    assert processed.audio_wav_path is not None and processed.audio_wav_path.exists()
    assert len(processed.sampled_frames) == 3

    video_res = analyze_video_frames(processed.sampled_frames)
    assert video_res.video_available is True
    assert video_res.frames_analyzed == 3


def test_missing_audio_stream(tmp_path: Path) -> None:
    video_path = tmp_path / "video_only.mp4"
    _make_synthetic_mp4(video_path, with_audio=False)

    out_dir = tmp_path / "work"
    out_dir.mkdir()
    processed = process_media(video_path, out_dir, sample_interval_seconds=1, max_frames=2)

    assert processed.metadata.has_video is True
    assert processed.metadata.has_audio is False
    assert processed.audio_wav_path is None

    audio_res = analyze_audio(processed.audio_wav_path, duration_seconds=processed.metadata.duration_seconds)
    assert audio_res.audio_available is False


def test_empty_silent_audio(tmp_path: Path) -> None:
    video_path = tmp_path / "silent.mp4"
    _make_synthetic_mp4(video_path, with_audio=True, silent_audio=True)

    out_dir = tmp_path / "work"
    out_dir.mkdir()
    processed = process_media(video_path, out_dir, sample_interval_seconds=1, max_frames=2)
    audio_res = analyze_audio(
        processed.audio_wav_path,
        duration_seconds=processed.metadata.duration_seconds,
        run_transcription=False,
    )
    assert audio_res.audio_available is True
    assert audio_res.has_speech is False


def test_corrupted_video_raises(tmp_path: Path) -> None:
    bad_file = tmp_path / "corrupt.mp4"
    bad_file.write_bytes(b"not a valid mp4 container at all")
    with pytest.raises(MediaProcessingError):
        process_media(bad_file, tmp_path / "work")
