"""Streamlit dashboard for the AI Class Quality Evaluator."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

# Ensure project root is on sys.path when invoked via `streamlit run app/main.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.audio_analysis import format_timestamp
from core.quality_assessment import FullAssessmentReport, evaluate_recording
from core.scoring_engine import CATEGORY_COLORS
from utils.file_handler import (
    FileValidationError,
    create_session_workspace,
    download_from_safe_url,
    save_uploaded_stream,
)
from utils.media_processor import MediaProcessingError
from utils.report_generator import generate_json_bytes, generate_pdf_bytes

load_dotenv()

# Ensure Streamlit Cloud Secrets are mirrored into os.environ
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, (str, int, float, bool)) and _k not in os.environ:
            os.environ[_k] = str(_v)
except Exception:
    pass

st.set_page_config(
    page_title="AI Class Quality Evaluator",
    page_icon="🎓",
    layout="wide",
)


def _check_access_gate() -> bool:
    """Optional password gate when APP_ACCESS_PASSWORD is set in environment."""
    required_pw = os.getenv("APP_ACCESS_PASSWORD", "").strip()
    if not required_pw:
        return True

    if st.session_state.get("authenticated"):
        return True

    st.title("🎓 AI Class Quality Evaluator")
    st.info("Access to this evaluator is restricted. Enter the access password to continue.")
    pw = st.text_input("Access Password", type="password")
    if st.button("Sign In"):
        if pw == required_pw:
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("Invalid access password.")
    return False


def _render_badge(category: str, score: float) -> None:
    color = CATEGORY_COLORS.get(category, "#2563EB")
    st.markdown(
        f"""
        <div style="
            background-color: {color}15;
            border-left: 6px solid {color};
            padding: 16px 20px;
            border-radius: 8px;
            margin-bottom: 12px;
        ">
            <div style="font-size: 0.9rem; color: #475569; font-weight: 600;">OVERALL QUALITY CLASSIFICATION</div>
            <div style="font-size: 2rem; font-weight: 800; color: {color}; margin-top: 4px;">
                {category} &nbsp;·&nbsp; {score:.2f} / 10
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_report(report: FullAssessmentReport) -> None:
    # 3. Overall Quality Assessment & 4. Quality Score
    st.header("3. Overall Quality Assessment & 4. Quality Score")
    _render_badge(report.scoring.category, report.scoring.final_score)

    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Weighted Score", f"{report.scoring.final_score:.2f} / 10")
    col_b.metric("Duration", format_timestamp(report.metadata.duration_seconds))
    col_c.metric("Resolution", report.metadata.resolution_str)
    col_d.metric("Dimensions Measured", f"{sum(1 for d in report.scoring.dimensions if d.available)} / 6")

    st.write(report.narrative.overall_assessment)
    st.caption(report.scoring.threshold_note)

    # 5. Dimension-wise Scores
    st.header("5. Dimension-wise Scores")
    dim_rows = []
    for d in report.scoring.dimensions:
        dim_rows.append(
            {
                "Dimension": d.name,
                "Weight (%)": d.weight_percent,
                "Score (/10)": d.score if d.available and d.score is not None else 0.0,
                "Status": "Measured" if d.available else "Unavailable",
                "Confidence": d.confidence,
            }
        )
    df_dims = pd.DataFrame(dim_rows)

    fig = px.bar(
        df_dims,
        x="Score (/10)",
        y="Dimension",
        orientation="h",
        color="Score (/10)",
        color_continuous_scale=["#DC2626", "#EA580C", "#2563EB", "#16A34A"],
        range_color=[0, 10],
        text="Score (/10)",
        title="Teaching Quality Dimension Scores (0-10)",
    )
    fig.update_layout(xaxis_range=[0, 10], height=340, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(df_dims, use_container_width=True, hide_index=True)

    # 6. Audio Analysis & 7. Video Analysis
    col_audio, col_video = st.columns(2)

    with col_audio:
        st.header("6. Audio Analysis")
        a = report.audio
        if not a.audio_available:
            st.warning("No audio stream was available in this recording.")
        else:
            m1, m2, m3 = st.columns(3)
            m1.metric("Speaking Time", f"{a.speaking_duration_seconds:.1f}s ({a.speaking_ratio * 100:.0f}%)")
            m2.metric("Speech Pace", f"{a.speech_pace_wpm:.0f} WPM")
            m3.metric("Questions", f"{a.question_count} ({a.questions_per_minute:.2f}/min)")
            st.write(
                f"- **Silence & Pauses:** {a.silence_duration_seconds:.1f}s total silence | "
                f"{a.short_pauses_count} short pauses (1-4s) | {a.long_dead_air_count} long gaps (>10s)\n"
                f"- **Clarity (SNR proxy):** {a.snr_proxy_db if a.snr_proxy_db is not None else 'N/A'} dB\n"
                f"- **Opening Greeting Detected:** {'Yes (' + format_timestamp(a.greeting_timestamp or 0) + ')' if a.greeting_detected else 'Not detected'}\n"
                f"- **Wrap-up / Homework Detected:** {'Yes (' + format_timestamp(a.conclusion_timestamp or 0) + ')' if a.homework_or_conclusion_detected else 'Not detected'}"
            )

    with col_video:
        st.header("7. Video Analysis")
        v = report.video
        if not v.video_available:
            st.info("No video stream available (Audio-only mode; Visual presentation excluded without penalty).")
        else:
            v1, v2, v3 = st.columns(3)
            v1.metric("Frames Sampled", v.frames_analyzed)
            v2.metric("Mean Brightness", f"{v.mean_brightness:.0f}/255")
            v3.metric("Slides / Screen Share", f"{v.screen_share_or_slide_ratio * 100:.0f}%")
            st.write(
                f"- **Lighting & Visibility:** {v.lighting_quality}\n"
                f"- **Presentation Dynamics:** {v.presentation_dynamics}\n"
                f"- **Dark / Off-Camera Ratio:** {v.dark_frame_ratio * 100:.1f}%"
            )

    # 8. Evidence and Observations
    st.header("8. Evidence and Observations")
    for d in report.scoring.dimensions:
        score_label = f"{d.score:.1f}/10" if d.available and d.score is not None else "Unavailable"
        with st.expander(f"{d.name} — {score_label} (Confidence: {d.confidence})", expanded=True):
            for ev in d.evidence:
                st.write(f"- {ev}")
            if d.timestamps:
                st.caption("Observed timestamps: " + ", ".join(d.timestamps))

    # 9. Strengths & 10. Improvement Recommendations
    col_str, col_imp = st.columns(2)
    with col_str:
        st.header("9. Strengths")
        for s in report.narrative.strengths:
            st.success(s)

    with col_imp:
        st.header("10. Improvement Recommendations")
        for imp in report.narrative.areas_for_improvement:
            st.warning(imp)
        for d in report.scoring.dimensions:
            for rec in d.recommendations:
                st.write(f"- **{d.name}:** {rec}")

    if report.narrative.limitations:
        st.subheader("Confidence & Limitations")
        for lim in report.narrative.limitations:
            st.caption(f"• {lim}")

    # 11. Downloadable Assessment Report
    st.header("11. Downloadable Assessment Report")
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            label="Download JSON Report",
            data=generate_json_bytes(report),
            file_name=f"{Path(report.metadata.filename).stem}_assessment.json",
            mime="application/json",
        )
    with dl2:
        st.download_button(
            label="Download PDF Report",
            data=generate_pdf_bytes(report),
            file_name=f"{Path(report.metadata.filename).stem}_assessment.pdf",
            mime="application/pdf",
        )


def main() -> None:
    if not _check_access_gate():
        return

    st.title("🎓 AI Class Quality Evaluator")
    st.caption(
        "Humaniti AI Build Challenge (8x8) · Privacy-First Local Multimodal Assessment "
        "(Whisper + Librosa + OpenCV)"
    )

    with st.sidebar:
        st.subheader("Processing Settings")
        sample_interval = st.slider("Frame sample interval (sec)", 10, 120, 30, step=5)
        max_frames = st.slider("Max sampled frames", 4, 48, 20, step=2)
        max_size_mb = int(os.getenv("MAX_UPLOAD_SIZE_MB", "500"))
        max_dur_min = int(os.getenv("MAX_VIDEO_DURATION_MINUTES", "120"))
        st.divider()
        st.markdown(
            "**Privacy Safeguards**\n"
            "- Local media & Whisper processing\n"
            "- No external AI calls unless explicitly approved\n"
            "- Temporary media deleted immediately after analysis\n"
            "- No facial emotion or child identification"
        )

    # 1. Home / Upload Recording
    st.header("1. Home / Upload Recording")
    uploaded = st.file_uploader(
        "Drag and drop a class recording (MP4, MOV, MKV, AVI, WebM, WAV, MP3)",
        type=["mp4", "mov", "mkv", "avi", "webm", "wav", "mp3"],
    )

    current_upload_key = f"{uploaded.name}:{uploaded.size}" if uploaded is not None else None
    if current_upload_key != st.session_state.get("last_upload_key"):
        st.session_state["last_upload_key"] = current_upload_key
        st.session_state.pop("last_report", None)

    allow_url = os.getenv("ALLOW_URL_INPUT", "false").lower() == "true"
    url_input = ""
    if allow_url:
        url_input = st.text_input("Or provide a permitted HTTPS recording URL")

    btn_col1, btn_col2 = st.columns([2, 1])
    evaluate_clicked = btn_col1.button(
        "Evaluate Class Recording",
        type="primary",
        disabled=(uploaded is None and not url_input.strip()),
    )
    if "last_report" in st.session_state and btn_col2.button("Clear Results"):
        st.session_state.pop("last_report", None)
        st.rerun()

    if evaluate_clicked:
        st.session_state.pop("last_report", None)
        # 2. Processing Status
        st.header("2. Processing Status")
        progress_bar = st.progress(0.0)
        status_text = st.empty()

        def on_progress(msg: str, frac: float) -> None:
            status_text.info(msg)
            progress_bar.progress(min(1.0, max(0.0, frac)))

        with create_session_workspace() as workspace:
            try:
                if uploaded is not None:
                    on_progress("Validating and staging uploaded file securely...", 0.05)
                    input_path = save_uploaded_stream(
                        uploaded,
                        uploaded.name,
                        uploaded.size,
                        workspace,
                        max_size_mb=max_size_mb,
                    )
                else:
                    on_progress("Downloading permitted HTTPS recording...", 0.05)
                    input_path = download_from_safe_url(
                        url_input,
                        workspace,
                        max_size_mb=max_size_mb,
                        allow_url_input=allow_url,
                    )

                report = evaluate_recording(
                    input_path=input_path,
                    work_dir=workspace.root_dir,
                    sample_interval_seconds=sample_interval,
                    max_frames=max_frames,
                    max_duration_minutes=max_dur_min,
                    run_transcription=True,
                    progress_callback=on_progress,
                )
                st.session_state["last_report"] = report
                st.success("Analysis complete! Temporary media files have been securely deleted.")
            except (FileValidationError, MediaProcessingError) as exc:
                st.error(f"Validation / Media Error: {exc}")
            except Exception as exc:
                st.error(f"Unexpected processing error: {exc}")

    if "last_report" in st.session_state:
        _render_report(st.session_state["last_report"])


if __name__ == "__main__":
    main()
