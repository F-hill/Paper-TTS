#!/usr/bin/env python3
"""Paper TTS - Convert academic PDF papers to speech.

Pipeline: MinerU (PDF parse) -> yapit (NLP sanitize) -> Kokoro-82M (TTS)
"""

import logging
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import gradio as gr
import numpy as np
import soundfile as sf
import torch

# MPS fallback for ops not yet implemented on Metal
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("paper_tts")

SAMPLE_RATE = 24_000

def _get_device() -> str:
    """Pick the best available accelerator: MPS (Apple Silicon) > CUDA > CPU."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"

DEVICE = _get_device()
log.info("Using device: %s", DEVICE)

VOICES = {
    "Heart (Female, American)": "af_heart",
    "Bella (Female, American)": "af_bella",
    "Nicole (Female, American)": "af_nicole",
    "Sky (Female, American)": "af_sky",
    "Adam (Male, American)": "am_adam",
    "Michael (Male, American)": "am_michael",
    "Emma (Female, British)": "bf_emma",
    "George (Male, British)": "bm_george",
}

# ---------------------------------------------------------------------------
# Step 1: PDF Parsing with MinerU
# ---------------------------------------------------------------------------

def parse_pdf(pdf_path: str, work_dir: str) -> str:
    """Parse a PDF into markdown using MinerU CLI."""
    out_dir = os.path.join(work_dir, "mineru")
    os.makedirs(out_dir, exist_ok=True)

    log.info("Running MinerU on %s", pdf_path)
    proc = subprocess.run(
        ["mineru", "-p", pdf_path, "-o", out_dir, "-b", "pipeline"],
        capture_output=True,
        text=True,
        timeout=900,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"MinerU failed (exit {proc.returncode}):\n{proc.stderr[:2000]}")

    md_files = sorted(Path(out_dir).rglob("*.md"))
    if not md_files:
        raise RuntimeError("MinerU produced no markdown output.")

    markdown = "\n\n".join(f.read_text(encoding="utf-8") for f in md_files)
    log.info("MinerU extracted %d chars from %d file(s)", len(markdown), len(md_files))
    return markdown


# ---------------------------------------------------------------------------
# Step 2: Text Sanitization — yapit (preferred) with local fallback
# ---------------------------------------------------------------------------

def _yapit_available() -> bool:
    return shutil.which("yapit") is not None


def sanitize_with_yapit(markdown: str) -> str:
    """Send markdown through yapit CLI for TTS-oriented cleaning."""
    log.info("Running yapit --ai")
    proc = subprocess.run(
        ["yapit", "-", "--ai"],
        input=markdown,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"yapit failed (exit {proc.returncode}):\n{proc.stderr[:2000]}")
    return proc.stdout.strip()


def sanitize_locally(markdown: str) -> str:
    """Fallback: strip markdown/LaTeX artifacts to produce clean TTS text."""
    t = markdown

    # --- Remove elements that should not be spoken ---
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", t)               # images
    t = re.sub(r"```[\s\S]*?```", "", t)                      # code blocks
    t = re.sub(r"<[^>]+>", "", t)                              # HTML tags
    t = re.sub(r"\$\$[\s\S]*?\$\$", " (equation) ", t)        # display math
    t = re.sub(r"\$([^$]+)\$", r"\1", t)                      # inline math (keep text)
    t = re.sub(r"https?://\S+", "", t)                         # URLs
    t = re.sub(r"^[\-*_]{3,}\s*$", "", t, flags=re.MULTILINE) # horizontal rules

    # --- Simplify markdown formatting ---
    t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", t)            # links -> text
    t = re.sub(r"`([^`]*)`", r"\1", t)                        # inline code
    t = re.sub(r"^#{1,6}\s+", "", t, flags=re.MULTILINE)      # headings
    t = re.sub(r"\*{1,3}([^*]*)\*{1,3}", r"\1", t)            # bold/italic
    t = re.sub(r"_{1,3}([^_]*)_{1,3}", r"\1", t)

    # --- Remove academic noise ---
    t = re.sub(r"\[[\d,\s\-\u2013]+\]", "", t)                # citations [1], [2-5]
    t = re.sub(r"(?i)(fig(ure|\.)?|tab(le|\.)?)\s*\d+", "", t)  # figure/table refs
    t = re.sub(r"^\s*[\-*+]\s+", "", t, flags=re.MULTILINE)   # bullet markers
    t = re.sub(r"^\s*\d+\.\s+", "", t, flags=re.MULTILINE)    # numbered lists

    # --- Clean whitespace ---
    t = re.sub(r"\n{3,}", "\n\n", t)
    t = re.sub(r" {2,}", " ", t)

    return t.strip()


def sanitize_text(markdown: str) -> tuple[str, str]:
    """Sanitize markdown for TTS. Returns (text, method_used)."""
    if _yapit_available():
        try:
            result = sanitize_with_yapit(markdown)
            if result:
                return result, "yapit --ai"
        except Exception as exc:
            log.warning("yapit failed, falling back to local sanitizer: %s", exc)

    return sanitize_locally(markdown), "local (yapit unavailable)"


# ---------------------------------------------------------------------------
# Step 3: Text-to-Speech with Kokoro-82M
# ---------------------------------------------------------------------------

_pipelines: dict = {}


def _get_pipeline(lang_code: str):
    """Lazy-load and cache a KPipeline per language on the best device."""
    if lang_code not in _pipelines:
        from kokoro import KPipeline
        log.info("Loading Kokoro pipeline for lang_code=%s on %s", lang_code, DEVICE)
        _pipelines[lang_code] = KPipeline(lang_code=lang_code, device=DEVICE)
    return _pipelines[lang_code]


def synthesize_speech(
    text: str,
    voice: str = "af_heart",
    speed: float = 1.0,
    output_path: str | None = None,
) -> str:
    """Convert text to a WAV file using Kokoro-82M. Returns the file path."""
    lang_code = voice[0]
    pipeline = _get_pipeline(lang_code)

    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for _gs, _ps, audio in pipeline(text, voice=voice, speed=speed, split_pattern=r"\n+"):
            if audio is not None:
                chunks.append(audio)

    if not chunks:
        raise RuntimeError("Kokoro produced no audio.")

    full_audio = np.concatenate(chunks)
    if output_path is None:
        fd, output_path = tempfile.mkstemp(suffix=".wav", prefix="paper_tts_")
        os.close(fd)
    sf.write(output_path, full_audio, SAMPLE_RATE)

    # Free GPU memory after synthesis
    if DEVICE == "mps":
        torch.mps.empty_cache()

    duration = len(full_audio) / SAMPLE_RATE
    log.info("Generated %.1fs of audio -> %s", duration, output_path)
    return output_path


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def run_pipeline(pdf_file, voice_name: str, speed: float, progress=gr.Progress()):
    """PDF -> markdown -> sanitized text -> speech audio."""
    if pdf_file is None:
        raise gr.Error("Please upload a PDF file.")

    voice = VOICES[voice_name]
    work_dir = tempfile.mkdtemp(prefix="paper_tts_")

    try:
        # --- Parse ---
        progress(0.05, desc="Parsing PDF with MinerU...")
        markdown = parse_pdf(pdf_file.name, work_dir)
        if not markdown.strip():
            raise gr.Error("MinerU could not extract text from this PDF.")

        # --- Sanitize ---
        progress(0.30, desc="Sanitizing text for TTS...")
        sanitized, method = sanitize_text(markdown)
        if not sanitized.strip():
            raise gr.Error("Sanitization produced empty text.")

        # --- TTS ---
        progress(0.50, desc="Generating speech with Kokoro-82M...")
        audio_path = synthesize_speech(sanitized, voice=voice, speed=speed)

        progress(1.0, desc="Done!")
        status = (
            f"Parsed {len(markdown):,} chars  |  "
            f"Sanitized via {method} -> {len(sanitized):,} chars  |  "
            f"Audio ready"
        )
        return audio_path, markdown, sanitized, status

    except gr.Error:
        raise
    except Exception as exc:
        log.exception("Pipeline failed")
        raise gr.Error(str(exc))
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Paper TTS") as app:
        gr.Markdown(
            "# Paper TTS\n"
            "Convert academic papers to speech: "
            "**MinerU** (parse) &rarr; **yapit** (sanitize) &rarr; **Kokoro-82M** (speak)"
        )

        with gr.Row():
            # ---- Left column: controls ----
            with gr.Column(scale=1):
                pdf_input = gr.File(label="Upload PDF", file_types=[".pdf"])
                voice_dd = gr.Dropdown(
                    choices=list(VOICES.keys()),
                    value="Heart (Female, American)",
                    label="Voice",
                )
                speed_sl = gr.Slider(
                    minimum=0.5, maximum=2.0, value=1.0, step=0.1, label="Speed"
                )
                run_btn = gr.Button("Convert to Speech", variant="primary", size="lg")
                status_tb = gr.Textbox(label="Status", interactive=False)

            # ---- Right column: outputs ----
            with gr.Column(scale=2):
                audio_out = gr.Audio(label="Generated Speech", type="filepath")
                with gr.Accordion("Parsed Markdown (MinerU output)", open=False):
                    md_out = gr.Textbox(lines=15, label="Markdown")
                with gr.Accordion("Sanitized Text (TTS input)", open=False):
                    san_out = gr.Textbox(lines=15, label="Sanitized")

        run_btn.click(
            fn=run_pipeline,
            inputs=[pdf_input, voice_dd, speed_sl],
            outputs=[audio_out, md_out, san_out, status_tb],
        )

    return app


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ui = build_ui()
    ui.launch(theme=gr.themes.Soft())
