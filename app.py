import gradio as gr
import os
import tempfile
import torch
from pydub import AudioSegment
import whisper
from pyannote.audio import Pipeline
from pyannote.core import Segment
from lmdeploy import pipeline as lm_pipeline
from lmdeploy import GenerationConfig, TurbomindEngineConfig

# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------
QWEN_MODELS = {
    "Qwen 7B (Recommended)": "Qwen/Qwen2.5-7B-Instruct-1M",
    "Qwen 3B (Faster)":      "Qwen/Qwen2.5-3B-Instruct",
    "Qwen 1.5B (Fastest)":   "Qwen/Qwen2.5-1.5B-Instruct",
}

# Module-level singletons — loaded once, reused across calls
_whisper_model = None
_diarization_pipeline = None


# ---------------------------------------------------------------------------
# Custom exception for user-facing errors
# ---------------------------------------------------------------------------
class AppError(Exception):
    pass


# ---------------------------------------------------------------------------
# Model loaders
# ---------------------------------------------------------------------------
def load_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        _whisper_model = whisper.load_model("base", device=device)
    return _whisper_model


def load_diarization_pipeline(hf_token: str):
    """Load pyannote diarization pipeline.  Raises AppError on failure."""
    global _diarization_pipeline

    if not hf_token or not hf_token.strip():
        raise AppError(
            "A Hugging Face token is required for speaker diarization. "
            "Create one at https://huggingface.co/settings/tokens and make sure "
            "you have accepted the pyannote/speaker-diarization model terms."
        )

    if _diarization_pipeline is None:
        try:
            _diarization_pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=hf_token.strip(),
            )
            if device == "cuda":
                _diarization_pipeline = _diarization_pipeline.to(
                    torch.device("cuda")
                )
        except Exception as exc:
            raise AppError(f"Could not load diarization model: {exc}") from exc

    return _diarization_pipeline


# ---------------------------------------------------------------------------
# Audio conversion
# ---------------------------------------------------------------------------
def convert_audio(input_file: str) -> str:
    """Convert any audio file to a mono 16 kHz WAV — raises AppError on failure."""
    wav_path = os.path.join(tempfile.gettempdir(), "meeting_converted.wav")
    try:
        audio = AudioSegment.from_file(input_file)
        # Normalise to mono 16 kHz — required by both Whisper and pyannote
        audio = audio.set_channels(1).set_frame_rate(16000)
        audio.export(wav_path, format="wav")
        return wav_path
    except Exception as exc:
        raise AppError(f"Audio conversion failed: {exc}") from exc


# ---------------------------------------------------------------------------
# Speaker label helper  ← BUG FIX
# ---------------------------------------------------------------------------
def dominant_speaker(diarization_result, start: float, end: float) -> str:
    """Return the most frequent speaker label in [start, end].

    pyannote's .labels() returns a frozenset — not a list — so the original
    code's `speakers.count(x)` always raised AttributeError.  We convert to
    a list and use a track-duration approach for accuracy.
    """
    cropped = diarization_result.crop(Segment(start, end))

    # Build a duration-per-speaker map
    duration: dict[str, float] = {}
    for segment, _, label in cropped.itertracks(yield_label=True):
        duration[label] = duration.get(label, 0.0) + segment.duration

    if not duration:
        return "UNKNOWN"

    return max(duration, key=duration.__getitem__)


# ---------------------------------------------------------------------------
# Core processing
# ---------------------------------------------------------------------------
def process_audio(audio_file: str, hf_token: str):
    """
    Returns (combined_text, output_path, speaker_count, status_log).
    Raises AppError on any recoverable failure.
    """
    if not audio_file:
        raise AppError(
            "No audio file provided. Please upload or record audio first.")

    log = []

    # 1. Convert
    log.append("⏳ Converting audio to WAV …")
    wav_path = convert_audio(audio_file)
    log.append("✅ Audio converted.")

    # 2. Load models
    log.append("⏳ Loading Whisper model …")
    w_model = load_whisper_model()
    log.append("✅ Whisper loaded.")

    log.append("⏳ Loading diarization pipeline …")
    diar_pipeline = load_diarization_pipeline(hf_token)
    log.append("✅ Diarization pipeline loaded.")

    # 3. Diarize
    log.append("⏳ Running speaker diarization …")
    try:
        diarization_result = diar_pipeline(wav_path)
    except Exception as exc:
        raise AppError(f"Diarization failed: {exc}") from exc
    log.append("✅ Diarization complete.")

    # 4. Transcribe
    log.append("⏳ Transcribing audio with Whisper …")
    try:
        transcription_result = w_model.transcribe(wav_path, verbose=False)
    except Exception as exc:
        raise AppError(f"Transcription failed: {exc}") from exc
    log.append("✅ Transcription complete.")

    # 5. Merge diarization + transcription  ← uses fixed dominant_speaker()
    combined_output = []
    seen_speakers: set[str] = set()

    for seg in transcription_result.get("segments", []):
        start = seg["start"]
        end = seg["end"]
        text = seg["text"].strip()

        if not text:
            continue

        speaker = dominant_speaker(diarization_result, start, end)
        seen_speakers.add(speaker)
        combined_output.append(
            f"[{start:6.1f}s – {end:6.1f}s]  {speaker}: {text}"
        )

    if not combined_output:
        raise AppError(
            "No speech detected in the audio. "
            "Check that the file contains audible speech and try again."
        )

    combined_text = "\n".join(combined_output)
    speaker_count = len(seen_speakers)
    log.append(f"✅ Merged transcript — {speaker_count} speaker(s) detected.")

    # 6. Save transcript
    output_path = os.path.join(tempfile.gettempdir(), "transcript.txt")
    try:
        with open(output_path, "w", encoding="utf-8") as fh:
            fh.write(combined_text)
    except OSError as exc:
        raise AppError(f"Could not save transcript file: {exc}") from exc

    return combined_text, output_path, speaker_count, "\n".join(log)


def summarize_meeting(transcript_text: str, model_choice: str) -> str:
    """Generate a structured meeting summary. Raises AppError on failure."""
    if not transcript_text or not transcript_text.strip():
        raise AppError("Transcript is empty — nothing to summarise.")

    if model_choice not in QWEN_MODELS:
        raise AppError(
            f"Unknown model '{model_choice}'. "
            f"Choose from: {', '.join(QWEN_MODELS)}"
        )

    model_name = QWEN_MODELS[model_choice]

    try:
        engine_config = TurbomindEngineConfig(
            cache_max_entry_count=0.5,
            session_len=131072,
        )
        lm_pipe = lm_pipeline(model_name, backend_config=engine_config)

        gen_config = GenerationConfig(
            max_new_tokens=2048,
            temperature=0.7,
            top_p=0.9,
        )

        chat_prompt = [
            {
                "role": "system",
                "content": (
                    "You are an expert meeting analyst. "
                    "Produce clear, structured summaries from meeting transcripts."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Here is the meeting transcript:\n\n{transcript_text}\n\n"
                    "Please provide:\n"
                    "1. A concise summary of key points discussed\n"
                    "2. Number of unique speakers and their roles (if inferable)\n"
                    "3. Decisions made\n"
                    "4. Action items with owners (if mentioned)\n"
                    "5. Overall tone and purpose of the meeting\n\n"
                    "Be structured and concise."
                ),
            },
        ]

        response = lm_pipe(chat_prompt, gen_config=gen_config)
        return response.text if hasattr(response, "text") else str(response)

    except AppError:
        raise
    except Exception as exc:
        raise AppError(f"Summarisation failed: {exc}") from exc


# ---------------------------------------------------------------------------
# Gradio handler — wraps everything, returns UI-friendly values
# ---------------------------------------------------------------------------
def run_pipeline(audio_file, hf_token, model_choice):
    """
    Returns:
        status_text, transcript_text, speaker_badge, summary_text, download_file
    """
    try:
        transcript, output_path, speaker_count, log = process_audio(
            audio_file, hf_token
        )
        speaker_badge = f"🗣️ {speaker_count} speaker(s) detected"
        status = log + "\n\n⏳ Generating summary …"

        summary = summarize_meeting(transcript, model_choice)
        status += "\n✅ Summary complete."

        return status, transcript, speaker_badge, summary, output_path

    except AppError as exc:
        error_msg = f"❌ {exc}"
        return error_msg, "", "", "", None

    except Exception as exc:
        error_msg = f"❌ Unexpected error: {exc}"
        return error_msg, "", "", "", None


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------
CSS = """
.status-box textarea { font-family: monospace; font-size: 13px; }
.speaker-badge { 
    background: #e8f4f8; 
    border-radius: 8px; 
    padding: 6px 14px; 
    font-weight: 600; 
    color: #1a6b8a;
    text-align: center;
}
.section-header { font-size: 15px; font-weight: 600; margin-bottom: 4px; }
"""

with gr.Blocks(
    title="Meeting Intelligence",
    theme=gr.themes.Soft(),
    css=CSS,
) as app:

    # ── Header ──────────────────────────────────────────────────────────────
    gr.Markdown("# 🎙️ Meeting Intelligence")
    gr.Markdown(
        "Upload a meeting recording to get a speaker-attributed transcript "
        "and an AI-generated summary."
    )

    # ── Main layout ─────────────────────────────────────────────────────────
    with gr.Row(equal_height=False):

        # Left column — inputs
        with gr.Column(scale=1, min_width=300):
            gr.Markdown("### 📂 Input")

            audio_input = gr.Audio(
                label="Meeting audio",
                type="filepath",
                sources=["upload", "microphone"],
            )

            hf_token_input = gr.Textbox(
                label="Hugging Face token",
                placeholder="hf_…",
                type="password",
                info="Required for speaker diarization. Get yours at hf.co/settings/tokens",
            )

            model_dropdown = gr.Dropdown(
                choices=list(QWEN_MODELS.keys()),
                value="Qwen 7B (Recommended)",
                label="Summarization model",
                info="Larger models give better summaries but need more GPU memory.",
            )

            process_btn = gr.Button(
                "▶  Process & Summarise",
                variant="primary",
                size="lg",
            )

            # Status / progress log
            gr.Markdown("### 📋 Status")
            status_output = gr.Textbox(
                label="",
                placeholder="Progress will appear here …",
                lines=8,
                max_lines=12,
                interactive=False,
                elem_classes=["status-box"],
            )

            # Instructions
            with gr.Accordion("ℹ️ How to use", open=False):
                gr.Markdown("""
**Step 1 — Token**  
Create a free Hugging Face account, generate a token, and accept the 
[pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) 
model terms.

**Step 2 — Upload**  
Upload your meeting recording (MP3, WAV, OGG, M4A, etc.) or record directly 
via the microphone.

**Step 3 — Model**  
- *7B* — best quality, needs ~16 GB VRAM  
- *3B* — good balance  
- *1.5B* — fastest, smallest footprint  

**Step 4 — Process**  
Click **Process & Summarise** and watch the status log.
                """)

        # Right column — outputs
        with gr.Column(scale=2, min_width=400):
            gr.Markdown("### 📄 Results")

            speaker_badge = gr.Markdown("")

            with gr.Tabs():
                with gr.TabItem("📝 Transcript"):
                    transcript_output = gr.TextArea(
                        label="Speaker-attributed transcript",
                        placeholder="Transcript will appear here …",
                        lines=18,
                        max_lines=35,
                        show_copy_button=True,
                    )
                    download_btn = gr.File(
                        label="Download transcript (.txt)",
                        visible=True,
                    )

                with gr.TabItem("🧠 Summary"):
                    summary_output = gr.TextArea(
                        label="AI meeting summary",
                        placeholder="Summary will appear here …",
                        lines=18,
                        max_lines=35,
                        show_copy_button=True,
                    )

    # ── Wire up ─────────────────────────────────────────────────────────────
    process_btn.click(
        fn=run_pipeline,
        inputs=[audio_input, hf_token_input, model_dropdown],
        outputs=[
            status_output,
            transcript_output,
            speaker_badge,
            summary_output,
            download_btn,
        ],
    )

# ---------------------------------------------------------------------------
if __name__ == "__main__":
    app.launch(share=True)
