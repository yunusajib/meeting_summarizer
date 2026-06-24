# 🎙️ Meeting Audio Summarizer

> End-to-end speech AI pipeline: speaker diarization → transcription → LLM summarization

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Whisper](https://img.shields.io/badge/Whisper-OpenAI-green)
![Pyannote](https://img.shields.io/badge/Pyannote-3.1-orange)
![Qwen](https://img.shields.io/badge/Qwen-2.5-purple)
![Gradio](https://img.shields.io/badge/Gradio-5.29-red)

Upload a meeting recording and get back a fully attributed transcript — with each speaker labelled and timestamped — plus a structured AI-generated summary of key points, decisions, and action items.

---

## How It Works

```
Audio file (MP3/WAV/OGG/M4A)
        │
        ▼
┌─────────────────┐
│  pydub + ffmpeg │  Convert & normalise to mono 16kHz WAV
└────────┬────────┘
         │
         ▼
┌─────────────────┐       ┌──────────────────────────┐
│ Whisper (base)  │       │ pyannote.audio 3.1        │
│ Transcription   │       │ Speaker Diarization       │
└────────┬────────┘       └────────────┬─────────────┘
         │                             │
         └──────────┬──────────────────┘
                    │  Merge by timestamp
                    ▼
        Speaker-attributed transcript
        [0.0s – 4.2s]  SPEAKER_00: Good morning everyone...
        [4.3s – 9.1s]  SPEAKER_01: Thanks for joining today...
                    │
                    ▼
        ┌──────────────────────┐
        │  Qwen 2.5 via        │
        │  lmdeploy/Turbomind  │
        └──────────┬───────────┘
                   │
                   ▼
        Structured meeting summary
        (key points · decisions · action items)
```

---

## Features

- **Speaker diarization** — identifies and labels each speaker automatically
- **Timestamped transcript** — every line shows who said what and when
- **AI summary** — structured output covering key points, decisions, action items, and meeting tone
- **Model choice** — three Qwen model sizes to balance quality vs. speed
- **Download** — export the transcript as a `.txt` file
- **CPU + GPU support** — runs on CPU (slower) or CUDA GPU (recommended)

---

## Prerequisites

### 1. System dependency — ffmpeg

```bash
# Ubuntu / Debian / WSL
sudo apt-get update && sudo apt-get install -y ffmpeg

# macOS
brew install ffmpeg

# Windows — download from https://ffmpeg.org and add to PATH
```

### 2. Hugging Face setup (required for diarization)

The speaker diarization model requires a free Hugging Face account and token.

**a) Create an account**
- Visit [huggingface.co](https://huggingface.co) and sign up

**b) Generate an access token**
- Go to **Settings → Access Tokens → New token**
- Name it (e.g. `meeting-summarizer`), set role to **read**, copy the token

**c) Accept model licences** — you must be logged in for both:
- [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) → click **Agree**
- [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0) → click **Agree**

> ⚠️ The app will not run diarization without completing these steps.

---

## Installation

```bash
# 1. Clone the repo
git clone https://github.com/yunusajib/meeting_summarizer.git
cd meeting_summarizer

# 2. Create and activate a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux / macOS / WSL
venv\Scripts\activate           # Windows

# 3. Install dependencies
python setup.py                 # installs ffmpeg + all Python packages
# or manually:
pip install -r requirements.txt
```

**GPU users (CUDA)** — install PyTorch with CUDA support before the above:
```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
```

---

## Running the App

```bash
python app.py
```

Open [http://127.0.0.1:7860](http://127.0.0.1:7860) in your browser.  
A public shareable `gradio.live` URL is also printed in the terminal.

---

## Usage

### Step 1 — Upload
- Upload a meeting recording (MP3, WAV, OGG, M4A supported)
- Or record directly via the microphone input

### Step 2 — Configure
- Paste your Hugging Face token into the token field
- Choose a summarization model:

| Model | Quality | Speed | GPU Memory |
|-------|---------|-------|------------|
| Qwen 7B (Recommended) | ⭐⭐⭐ | Slow | ~16 GB |
| Qwen 3B (Faster) | ⭐⭐ | Medium | ~8 GB |
| Qwen 1.5B (Fastest) | ⭐ | Fast | ~4 GB |

### Step 3 — Process
Click **Process & Summarise** and monitor the status log on the left.  
Processing time depends on audio length and hardware (see performance notes below).

### Step 4 — Review results

**Transcript tab**
```
[  0.0s –   4.2s]  SPEAKER_00: Good morning everyone.
[  4.3s –   9.1s]  SPEAKER_01: Thanks for joining the weekly sync.
```

**Summary tab**
- Key points discussed
- Number of speakers
- Decisions made
- Action items and owners
- Meeting tone and purpose

---

## Performance

| Hardware | Diarization | Transcription | Summary (1.5B) |
|----------|-------------|---------------|----------------|
| CPU only | ~3–5 min | ~2–4 min | ~5–10 min |
| GPU (T4) | ~30 sec | ~20 sec | ~1 min |
| GPU (A100) | ~10 sec | ~8 sec | ~20 sec |

> Times are approximate for a 30-minute meeting recording.  
> On CPU, expect 10–20 minutes total. Use the 1.5B model for the fastest results.

---

## Project Structure

```
meeting_summarizer/
├── app.py              # Main application (diarization + transcription + summary)
├── app_ch.py           # Reading companion (Whisper + word-level scoring)
├── app_demo.py         # Multilingual classroom helper (translate + TTS)
├── requirements.txt    # Python dependencies for app.py
├── setup.py            # Automated setup script
└── README.md
```

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Token not working | Check you accepted **both** model licences while logged in |
| `pyannote/speaker-diarization` not found | Make sure you accepted `speaker-diarization-3.1` (not the old version) |
| Out of memory | Switch to the 1.5B model; reduce audio length |
| No speech detected | Check audio volume; convert to WAV/MP3 and retry |
| ffmpeg not found | Run `sudo apt-get install ffmpeg` or install from ffmpeg.org |
| Processing very slow | Expected on CPU — use 1.5B model and keep recordings under 30 min |
| Gradio version conflict | Run `pip install gradio==5.29.0` to pin the correct version |

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Transcription | [OpenAI Whisper](https://github.com/openai/whisper) |
| Speaker diarization | [pyannote.audio 3.1](https://github.com/pyannote/pyannote-audio) |
| Audio processing | [pydub](https://github.com/jiaaro/pydub) + ffmpeg |
| LLM summarization | [Qwen 2.5](https://huggingface.co/Qwen) via [lmdeploy](https://github.com/InternLM/lmdeploy) |
| UI | [Gradio 5](https://www.gradio.app/) |
| Inference backend | PyTorch (CPU / CUDA) |

---

## License

MIT