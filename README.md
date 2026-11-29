# AI Class Quality Evaluator

**Humaniti AI Build Challenge (8x8)** — A privacy-first, multimodal AI application that evaluates online class recordings into **Poor**, **Average**, **Good**, or **Excellent** with evidence-based, timestamped explanations.

---

## 1. Project Overview

Evaluating online classes for children requires looking beyond raw transcripts. How the teacher greets students, paces explanations, asks individual questions, maintains lighting/camera visibility, and uses visual materials all shape the learning experience.

**AI Class Quality Evaluator** processes uploaded class recordings locally using FFmpeg, Faster-Whisper, Librosa, and OpenCV, scoring six weighted pedagogical dimensions and generating downloadable JSON and PDF reports.

---

## 2. Architecture

```
Upload (Streamlit UI)
  │
  ▼
[utils/file_handler.py]        ── Format/size validation, isolated temp workspace, guaranteed cleanup
  │
  ▼
[utils/media_processor.py]     ── FFprobe metadata, 16 kHz mono WAV extraction, intelligent frame sampling
  │
  ├──► [core/audio_analysis.py]  ── Faster-Whisper transcription, speaking/silence, WPM, SNR proxy, discourse cues
  └──► [core/video_analysis.py]  ── OpenCV brightness/lighting, screen-share/slide cues, visual dynamics (no face ID)
  │
  ▼
[core/ai_provider.py]          ── Provider-independent abstraction (LocalRubricProvider default; external gated)
  │
  ▼
[core/scoring_engine.py]       ── 6-dimension weighted score (0-10) + missing-modality normalization
  │
  ▼
[utils/report_generator.py]    ── JSON & PDF report export + Plotly dashboard
```

---

## 3. Technology Stack

- **Frontend:** Streamlit, Plotly, Pandas
- **Backend:** Python 3.11
- **Media Processing:** FFmpeg, FFprobe, OpenCV (`opencv-python-headless`)
- **Audio & Speech:** Faster-Whisper (local), Librosa, SoundFile
- **Reports:** JSON, FPDF2 (PDF)
- **Containerization & Testing:** Docker, Docker Compose, Pytest

---

## 4. Installation & Running Locally (Docker — Recommended)

1. **Clone the repository** and copy environment configuration:
   ```bash
   cp .env.example .env
   ```
2. **Build and start the container:**
   ```bash
   docker compose up --build
   ```
3. Open **http://localhost:8501** in your browser.

### Running Tests in Docker
```bash
docker run --rm -v "$(pwd)":/app -w /app ai-class-quality-evaluator python -m pytest -v
```

### Running Dataset Inspection & Validation
```bash
docker run --rm -v "$(pwd)":/app -w /app ai-class-quality-evaluator python -m utils.dataset_inspector
```

---

## 5. Environment Configuration

See `.env.example` for all supported variables:
- `AI_PROVIDER=local` (default)
- `AI_PROVIDER_APPROVED=false` (must be explicitly `true` with an approved key in `OPENAI_API_KEY` / `GEMINI_API_KEY` / `ANTHROPIC_API_KEY` before external calls are allowed)
- `APP_ACCESS_PASSWORD=` (set a strong password to restrict dashboard access when deployed)
- `WHISPER_MODEL_SIZE=base` (`tiny`, `base`, `small`, `medium`)
- `ALLOW_URL_INPUT=false` (disabled by default for privacy)

---

## 6. Deployment

1. **Confirm Approval:** Because recordings may contain identifiable children, verify with the organiser that the target cloud hosting environment (e.g., private VPC / AWS ECS / GCP Cloud Run with IAM/password protection) is approved before deploying.
2. **Container Deployment:** Use the included `Dockerfile` (non-root `appuser`, built-in `HEALTHCHECK` on `/_stcore/health`, port `8501`).
3. **Access Control & Secrets:** Set `APP_ACCESS_PASSWORD` and any approved API keys via deployment secrets (never commit `.env`).
4. **Storage:** Uploaded files are processed in ephemeral per-session temp directories and deleted immediately on completion or error.

---

## 7. Privacy & Data-Handling Approach

- **100% Local Processing by Default:** Media extraction, Faster-Whisper transcription, acoustic analysis, and OpenCV frame analysis run locally inside the container.
- **No Unapproved External AI Calls:** External AI providers are blocked unless `AI_PROVIDER_APPROVED=true` is explicitly configured.
- **No Facial Emotion Recognition or Child Identification:** Video analysis measures only brightness, dark/off-camera ratio, edge density (slides/screen-share), and frame-to-frame visual transitions.
- **Ephemeral Media:** Uploaded recordings, extracted WAVs, and sampled frames are deleted immediately after each session (`SessionWorkspace.__exit__`).
- **Git Hygiene:** `.gitignore` blocks all `.mp4`, `.mov`, `.mkv`, `.avi`, `.webm`, `.wav`, `.vtt`, and `data/raw/` files.

---

## 8. Known Limitations

- **Small Labelled Dataset:** Only 10 labelled sample recordings (plus 2 demo recordings) are available; this is too small for statistically significant threshold calibration.
- **Single-Channel Diarization:** Standard MP4 recordings without separate speaker tracks do not provide explicit speaker IDs during live Whisper transcription; turn-taking is inferred from questioning and prompt patterns unless speaker-labelled transcripts are available.
- **CPU Inference Speed:** Local Faster-Whisper (`base`, `int8`) on CPU takes longer on 60+ minute recordings compared to GPU instances.
