"""Tests for file validation, privacy cleanup, and URL safety."""

import pytest

from utils.file_handler import (
    FileValidationError,
    create_session_workspace,
    download_from_safe_url,
    save_uploaded_bytes,
    validate_filename_and_size,
)


@pytest.mark.parametrize("ext", [".mp4", ".mov", ".mkv", ".avi", ".webm", ".wav", ".mp3"])
def test_supported_file_formats(ext: str) -> None:
    assert validate_filename_and_size(f"class{ext}", 1024) == ext


def test_invalid_file_format_raises() -> None:
    with pytest.raises(FileValidationError, match="Unsupported file format"):
        validate_filename_and_size("notes.txt", 1024)


def test_empty_upload_raises() -> None:
    with pytest.raises(FileValidationError, match="empty"):
        validate_filename_and_size("class.mp4", 0)


def test_oversized_upload_raises() -> None:
    with pytest.raises(FileValidationError, match="exceeds"):
        validate_filename_and_size("class.mp4", 10 * 1024 * 1024, max_size_mb=5)


def test_privacy_cleanup_deletes_workspace(tmp_path) -> None:
    ws = create_session_workspace(base_dir=tmp_path)
    saved = save_uploaded_bytes(b"dummy-video-bytes", "lesson.mp4", ws)
    assert saved.exists()
    root = ws.root_dir
    ws.cleanup()
    assert not root.exists()


def test_url_input_blocked_by_default(tmp_path) -> None:
    with create_session_workspace(base_dir=tmp_path) as ws:
        with pytest.raises(FileValidationError, match="disabled"):
            download_from_safe_url("https://example.com/class.mp4", ws, allow_url_input=False)
