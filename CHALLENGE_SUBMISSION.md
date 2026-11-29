# Humaniti AI Build Challenge — Submission Summary (Max 300 Words)

## Chosen Approach & Why Multimodal Analysis
We built **AI Class Quality Evaluator**, a privacy-first, containerized Streamlit application that evaluates online class recordings across six weighted pedagogical dimensions: Teaching Clarity (25%), Student Engagement (20%), Lesson Structure (15%), Communication (15%), Content Quality (15%), and Visual Presentation (10%).

Multimodal analysis was selected because transcripts alone miss critical classroom signals observed in the 8x8 sample recordings and trainer feedback: vocal energy, pacing, silence distribution, lighting quality, camera-off intervals, and screen-sharing/visual aids. Our pipeline combines FFmpeg (16 kHz mono WAV extraction and configurable frame sampling), Faster-Whisper (local speech-to-text), Librosa (acoustics and SNR proxy), and OpenCV (brightness, dark-frame detection, edge-based slide/screen-share cues, and visual transitions—without facial emotion recognition or child identification). An abstract `AIProvider` interface defaults to a 100% local rubric engine and blocks external APIs unless `AI_PROVIDER_APPROVED=true`.

## What Worked
- End-to-end Dockerized pipeline (`python:3.11-slim` + FFmpeg) with 28/28 automated unit/integration tests passing (covering format validation, corrupted video, missing/silent audio, scoring normalization for audio-only inputs, JSON/PDF export, and automatic temp-media cleanup).
- Local acoustic, discourse, and frame-level analysis cleanly distinguished **Excellent** sessions (`B472`: 8.31, `B491`: 8.00) from weaker sessions (`B482`: 6.36) with timestamped evidence.

## What Failed & Main Limitations
- On the 10-recording validation set, exact 4-class accuracy was 20% (2/10): local heuristics over-scored `Average` (6.71–6.95) and `Weak/Quality Issue` (6.36–7.35) sessions because they still contained frequent questions and structure cues, while lacking qualitative nuances (rapport warmth, 8x8 background compliance, face visibility) noted in trainer feedback.
- Ten labelled recordings are too few for statistically significant threshold calibration, and single-channel MP4s lack speaker diarization during live transcription.
