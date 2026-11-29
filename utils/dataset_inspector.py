"""Inspects the local dataset and runs a validation benchmark across labelled recordings."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional

from core.audio_analysis import TranscriptSegment
from core.quality_assessment import evaluate_recording
from utils.file_handler import create_session_workspace
from utils.media_processor import probe_media

FOLDER_TO_EXPECTED_CATEGORY = {
    "poor": "Poor",
    "weak": "Poor",
    "quality issue": "Poor",
    "average": "Average",
    "good": "Good",
    "excellent": "Excellent",
}


def parse_vtt_file(vtt_path: Path) -> List[TranscriptSegment]:
    """Parse a WebVTT file into TranscriptSegments (for dataset inspection only)."""
    text = vtt_path.read_text(encoding="utf-8", errors="replace")
    blocks = re.split(r"\r?\n\r?\n+", text)
    segments: List[TranscriptSegment] = []

    def _to_sec(ts: str) -> float:
        h, m, s = ts.split(":")
        return int(h) * 3600 + int(m) * 60 + float(s)

    time_re = re.compile(r"(\d{2}:\d{2}:\d{2}\.\d{3})\s+-->\s+(\d{2}:\d{2}:\d{2}\.\d{3})")
    for blk in blocks:
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        for idx, ln in enumerate(lines):
            m = time_re.search(ln)
            if m:
                start = _to_sec(m.group(1))
                end = _to_sec(m.group(2))
                body = " ".join(lines[idx + 1 :])
                speaker: Optional[str] = None
                if ":" in body:
                    cand, rest = body.split(":", 1)
                    if len(cand.strip()) < 40:
                        speaker = cand.strip()
                        body = rest.strip()
                if body:
                    segments.append(TranscriptSegment(start=start, end=end, text=body, speaker=speaker))
                break
    return segments


def inspect_and_validate_dataset(
    raw_dir: Path = Path("data/raw"),
    output_json: Path = Path("data/metadata/validation_report.json"),
    use_vtt_for_batch: bool = True,
) -> Dict[str, object]:
    """Inspect all recordings in data/raw and evaluate labelled categories."""
    records = []
    if not raw_dir.exists():
        return {"error": f"{raw_dir} does not exist", "records": []}

    for folder in sorted(raw_dir.iterdir()):
        if not folder.is_dir():
            continue
        folder_key = folder.name.strip().lower()
        expected = FOLDER_TO_EXPECTED_CATEGORY.get(folder_key)
        vtts = list(folder.glob("*.vtt"))

        for mp4 in sorted(folder.glob("*.mp4")):
            meta = probe_media(mp4, max_duration_minutes=180)
            # Match VTT by shared prefix (first token like B491 or Demo)
            prefix = mp4.stem.split()[0].lower()
            matched_vtt = next((v for v in vtts if prefix in v.name.lower()), None)
            preloaded = parse_vtt_file(matched_vtt) if (use_vtt_for_batch and matched_vtt) else None

            entry: Dict[str, object] = {
                "folder": folder.name.strip(),
                "expected_category": expected or "Unlabelled (Demo)",
                "filename": mp4.name,
                "duration_seconds": meta.duration_seconds,
                "resolution": meta.resolution_str,
                "fps": meta.fps,
                "video_codec": meta.video_codec,
                "audio_codec": meta.audio_codec,
                "audio_sample_rate": meta.audio_sample_rate,
                "file_size_mb": meta.file_size_mb,
                "has_vtt": matched_vtt is not None,
            }

            if expected is not None:
                with create_session_workspace() as ws:
                    report = evaluate_recording(
                        input_path=mp4,
                        work_dir=ws.root_dir,
                        sample_interval_seconds=120,
                        max_frames=12,
                        max_duration_minutes=180,
                        run_transcription=not use_vtt_for_batch,
                        preloaded_segments=preloaded,
                    )
                    entry["predicted_category"] = report.scoring.category
                    entry["weighted_score"] = report.scoring.final_score
                    entry["correct"] = report.scoring.category == expected
                    entry["dimension_scores"] = {
                        d.name: d.score for d in report.scoring.dimensions
                    }
                    entry["audio_metrics"] = {
                        "speaking_ratio": report.audio.speaking_ratio,
                        "speech_pace_wpm": report.audio.speech_pace_wpm,
                        "questions_per_minute": report.audio.questions_per_minute,
                        "greeting_detected": report.audio.greeting_detected,
                        "homework_or_conclusion_detected": report.audio.homework_or_conclusion_detected,
                        "snr_proxy_db": report.audio.snr_proxy_db,
                    }
                    entry["video_metrics"] = {
                        "mean_brightness": report.video.mean_brightness,
                        "dark_frame_ratio": report.video.dark_frame_ratio,
                        "screen_share_or_slide_ratio": report.video.screen_share_or_slide_ratio,
                        "visual_change_score": report.video.visual_change_score,
                    }

            records.append(entry)

    labelled = [r for r in records if r.get("expected_category") != "Unlabelled (Demo)"]
    correct = sum(1 for r in labelled if r.get("correct"))
    summary = {
        "total_recordings": len(records),
        "labelled_recordings": len(labelled),
        "accuracy_exact": round(correct / len(labelled), 3) if labelled else 0.0,
        "limitation_note": (
            f"Only {len(labelled)} labelled recordings are present across categories; "
            "this sample size is too small for statistically significant validation."
        ),
        "records": records,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = inspect_and_validate_dataset()
    print(json.dumps({k: v for k, v in res.items() if k != "records"}, indent=2))
    for r in res.get("records", []):
        print(
            f"{r['folder']:14s} | {r['filename'][:30]:30s} | exp={str(r['expected_category']):10s} | "
            f"pred={str(r.get('predicted_category', 'N/A')):10s} | score={r.get('weighted_score', 'N/A')}"
        )
