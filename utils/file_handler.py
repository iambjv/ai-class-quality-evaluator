"""Privacy-safe file handling, validation, and temporary media cleanup."""

from __future__ import annotations

import ipaddress
import os
import shutil
import socket
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import httpx

SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg"}
SUPPORTED_EXTENSIONS = SUPPORTED_VIDEO_EXTENSIONS | SUPPORTED_AUDIO_EXTENSIONS


class FileValidationError(ValueError):
    """Raised when an uploaded or referenced media file fails validation."""


@dataclass
class SessionWorkspace:
    """Isolated temporary directory for a single evaluation session."""

    session_id: str
    root_dir: Path
    input_path: Optional[Path] = None
    audio_path: Optional[Path] = None
    frames_dir: Optional[Path] = None

    def cleanup(self) -> None:
        """Delete all temporary media files created during this session."""
        if self.root_dir.exists():
            shutil.rmtree(self.root_dir, ignore_errors=True)

    def __enter__(self) -> "SessionWorkspace":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.cleanup()


def create_session_workspace(base_dir: Optional[Path] = None) -> SessionWorkspace:
    """Create a private temporary workspace for processing one recording."""
    session_id = uuid.uuid4().hex[:12]
    parent = Path(base_dir) if base_dir else Path(tempfile.gettempdir()) / "class_evaluator"
    parent.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix=f"session_{session_id}_", dir=str(parent)))
    frames_dir = root / "frames"
    frames_dir.mkdir(exist_ok=True)
    return SessionWorkspace(session_id=session_id, root_dir=root, frames_dir=frames_dir)


def validate_filename_and_size(filename: str, size_bytes: int, max_size_mb: int = 100) -> str:
    """Validate file extension and size before saving."""
    if not filename:
        raise FileValidationError("No filename provided.")
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise FileValidationError(
            f"Unsupported file format '{ext}'. Supported formats: {supported}."
        )
    if size_bytes <= 0:
        raise FileValidationError("The uploaded file is empty (0 bytes).")
    max_bytes = max_size_mb * 1024 * 1024
    if size_bytes > max_bytes:
        raise FileValidationError(
            f"File size ({size_bytes / (1024 * 1024):.1f} MB) exceeds the {max_size_mb} MB limit."
        )
    return ext


def save_uploaded_bytes(
    data: bytes,
    filename: str,
    workspace: SessionWorkspace,
    max_size_mb: int = 100,
) -> Path:
    """Validate and save uploaded bytes into the isolated session workspace."""
    ext = validate_filename_and_size(filename, len(data), max_size_mb=max_size_mb)
    safe_name = f"recording{ext}"
    dest = workspace.root_dir / safe_name
    dest.write_bytes(data)
    workspace.input_path = dest
    return dest


def save_uploaded_stream(
    file_obj,
    filename: str,
    size_bytes: int,
    workspace: SessionWorkspace,
    max_size_mb: int = 100,
    chunk_size: int = 4 * 1024 * 1024,
) -> Path:
    """Stream an uploaded file-like object to disk in chunks to minimize RAM usage."""
    ext = validate_filename_and_size(filename, size_bytes, max_size_mb=max_size_mb)
    dest = workspace.root_dir / f"recording{ext}"
    if hasattr(file_obj, "seek"):
        file_obj.seek(0)
    with dest.open("wb") as out:
        while True:
            chunk = file_obj.read(chunk_size)
            if not chunk:
                break
            out.write(chunk)
    workspace.input_path = dest
    return dest


def _is_private_or_loopback_host(hostname: str) -> bool:
    """Block SSRF attempts against localhost, loopback, or private network ranges."""
    try:
        infos = socket.getaddrinfo(hostname, None)
    except socket.gaierror:
        return True
    for info in infos:
        ip_str = info[4][0]
        try:
            ip_obj = ipaddress.ip_address(ip_str)
            if (
                ip_obj.is_private
                or ip_obj.is_loopback
                or ip_obj.is_link_local
                or ip_obj.is_multicast
                or ip_obj.is_reserved
            ):
                return True
        except ValueError:
            return True
    return False


def download_from_safe_url(
    url: str,
    workspace: SessionWorkspace,
    max_size_mb: int = 500,
    allow_url_input: Optional[bool] = None,
) -> Path:
    """Download a recording from an HTTPS URL only when explicitly permitted."""
    if allow_url_input is None:
        allow_url_input = os.getenv("ALLOW_URL_INPUT", "false").lower() == "true"
    if not allow_url_input:
        raise FileValidationError(
            "URL input is disabled by privacy policy. Upload a local file or set ALLOW_URL_INPUT=true when permitted."
        )

    parsed = urlparse(url.strip())
    if parsed.scheme != "https" or not parsed.hostname:
        raise FileValidationError("Only valid HTTPS URLs are permitted.")
    if _is_private_or_loopback_host(parsed.hostname):
        raise FileValidationError("Access to private or local network URLs is blocked.")

    ext = Path(parsed.path).suffix.lower() or ".mp4"
    if ext not in SUPPORTED_EXTENSIONS:
        raise FileValidationError(f"Unsupported URL file extension '{ext}'.")

    dest = workspace.root_dir / f"recording{ext}"
    max_bytes = max_size_mb * 1024 * 1024
    total_bytes = 0

    with httpx.stream("GET", url, follow_redirects=False, timeout=30.0) as resp:
        if resp.status_code >= 400:
            raise FileValidationError(f"Failed to download URL (HTTP {resp.status_code}).")
        content_len = resp.headers.get("content-length")
        if content_len and int(content_len) > max_bytes:
            raise FileValidationError(f"Remote file exceeds {max_size_mb} MB limit.")
        with dest.open("wb") as f:
            for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise FileValidationError(f"Remote file exceeds {max_size_mb} MB limit.")
                f.write(chunk)

    if total_bytes == 0:
        raise FileValidationError("Downloaded file is empty.")

    workspace.input_path = dest
    return dest
