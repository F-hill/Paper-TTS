#!/usr/bin/env bash
set -euo pipefail

echo "=== Paper TTS Setup ==="

# 1. Python dependencies
echo "[1/4] Installing Python dependencies..."
pip install -r requirements.txt

# 2. MinerU model download (several GB, only needed once)
echo "[2/4] Downloading MinerU models (this may take a while on first run)..."
mineru-models-download

# 3. yapit CLI (requires Python >=3.14; uv handles this automatically)
echo "[3/4] Installing yapit CLI tool..."
if command -v uv &>/dev/null; then
    uv tool install yapit
else
    echo "  WARNING: 'uv' not found. Install it (https://docs.astral.sh/uv/) then run: uv tool install yapit"
    echo "  The app will still work using the built-in text sanitizer as a fallback."
fi

# 4. System dependency check
echo "[4/4] Checking system dependencies..."
if ! command -v espeak-ng &>/dev/null; then
    echo "  Installing espeak-ng (required by Kokoro)..."
    if command -v brew &>/dev/null; then
        brew install espeak-ng
    elif command -v apt-get &>/dev/null; then
        sudo apt-get install -y espeak-ng
    else
        echo "  WARNING: Please install espeak-ng manually."
    fi
else
    echo "  espeak-ng: OK"
fi

echo ""
echo "=== Setup complete! ==="
echo "Run the app with: python app.py"
