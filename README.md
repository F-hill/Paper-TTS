<p align="center">
  <h1 align="center">Paper TTS</h1>
  <p align="center">
    <em>Turn academic papers into spoken audio — effortlessly.</em>
  </p>
  <p align="center">
    <strong>PDF</strong> &nbsp;&rarr;&nbsp; <strong>Structured Text</strong> &nbsp;&rarr;&nbsp; <strong>Clean Prose</strong> &nbsp;&rarr;&nbsp; <strong>Natural Speech</strong>
  </p>
</p>

<br>

## How It Works

Paper TTS chains three specialized tools into a single, seamless pipeline:

| Stage | Tool | What it does |
|:------|:-----|:-------------|
| **Parse** | [MinerU](https://github.com/opendatalab/MinerU) | Extracts structured markdown from PDFs — handles multi-column layouts, tables, equations, and figures |
| **Sanitize** | [yapit](https://yapit.md) | AI-powered NLP cleanup that strips academic artifacts (citations, LaTeX, figure refs) and reshapes text for natural listening |
| **Speak** | [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) | Lightweight, high-quality TTS model generating natural 24 kHz speech with multiple voice options |

A built-in regex sanitizer serves as an automatic fallback if yapit is unavailable.

<br>

## Voices

Choose from **8 built-in voices** spanning American and British English:

| Voice | Accent | Gender |
|:------|:-------|:-------|
| Heart | American | Female |
| Bella | American | Female |
| Nicole | American | Female |
| Sky | American | Female |
| Adam | American | Male |
| Michael | American | Male |
| Emma | British | Female |
| George | British | Male |

<br>

## Quick Start

### Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) (for yapit installation)
- ~4 GB disk space for MinerU models

### Setup

```bash
git clone https://github.com/F-hill/Paper-TTS.git
cd Paper-TTS
chmod +x setup.sh && ./setup.sh
```

The setup script handles everything: Python dependencies, MinerU model downloads, yapit CLI, and system libraries.

### Run

```bash
python app.py
```

Open **http://localhost:7860** in your browser, upload a PDF, pick a voice, and hit **Convert to Speech**.

<br>

## Pipeline Details

```
                    ┌─────────────────────────────────────────────┐
                    │               Paper TTS Pipeline            │
                    └─────────────────────────────────────────────┘

  ╔══════════╗      ╔══════════════╗      ╔═══════════════════╗
  ║  PDF     ║ ───▶ ║   MinerU     ║ ───▶ ║  yapit / fallback ║
  ║  Upload  ║      ║  PDF → MD    ║      ║  MD → clean text  ║
  ╚══════════╝      ╚══════════════╝      ╚═══════════════════╝
                                                    │
                                                    ▼
                                          ╔═══════════════════╗
                                          ║    Kokoro-82M     ║
                                          ║  text → speech    ║
                                          ╚═══════════════════╝
                                                    │
                                                    ▼
                                               🔊 .wav
```

1. **MinerU** parses the PDF with layout-aware document analysis, producing clean markdown even from complex two-column academic formats
2. **yapit** (or the built-in fallback) strips citations, figure references, LaTeX equations, URLs, and markdown formatting — leaving only prose meant to be heard
3. **Kokoro-82M** synthesizes the cleaned text into natural-sounding speech at 24 kHz, with adjustable speed from 0.5x to 2.0x

<br>

## Environment Variables

| Variable | Purpose |
|:---------|:--------|
| `YAPIT_EMAIL` | yapit.md account email (optional — falls back to local sanitizer) |
| `YAPIT_PASSWORD` | yapit.md account password |

<br>

## Tech Stack

- **[MinerU](https://github.com/opendatalab/MinerU)** — high-accuracy PDF document extraction
- **[yapit](https://yapit.md)** — AI-driven text preparation for speech
- **[Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)** — efficient neural text-to-speech
- **[Gradio](https://gradio.app)** — web UI framework
- **[espeak-ng](https://github.com/espeak-ng/espeak-ng)** — phoneme backend for Kokoro

<br>

## License

MIT
