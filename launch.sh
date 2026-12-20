#!/usr/bin/env bash
# One-command launcher for Policy Compiler (macOS & Linux).
# First run creates .venv and installs lightweight offline runtime deps (~1 min).
# Subsequent runs start immediately. Just run `./launch.sh` (auto-attaches to :8095 + .env if running,
# or starts an embedded local sandbox; pass `--embedded` to force a fresh sandbox).
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -x ".venv/bin/python" ]; then
    PYTHON=""
    for cand in python3.12 python3.11 python3; do
        if command -v "$cand" >/dev/null 2>&1; then
            PYTHON="$cand"
            break
        fi
    done
    if [ -z "$PYTHON" ]; then
        echo "Error: Python 3.11 or 3.12 is required (not found in PATH)." >&2
        exit 1
    fi
    echo "[setup] Creating virtual environment with $PYTHON..."
    "$PYTHON" -m venv .venv
fi

PY=".venv/bin/python"

if ! "$PY" -c "import numpy, pydantic, onnxruntime, tokenizers, presidio_analyzer, spacy, tzdata; spacy.load('en_core_web_sm')" >/dev/null 2>&1; then
    echo "[setup] Installing runtime dependencies (first run only)..."
    "$PY" -m pip install --upgrade pip
    "$PY" -m pip install -r requirements.txt
    "$PY" -m spacy download en_core_web_sm
fi

if [ ! -f "checkpoints/core/core.int8.onnx" ] && [ ! -f "checkpoints/best/model.int8.onnx" ]; then
    if [ "${SKIP_MODEL_DOWNLOAD:-0}" != "1" ] && [ "${OFFLINE:-0}" != "1" ]; then
        if ! "$PY" scripts/download_models.py; then
            echo "[warn] Automatic model download failed — continuing with rule-based fallback." >&2
        fi
    fi
fi

if [ ! -f "checkpoints/core/core.int8.onnx" ] && [ ! -f "checkpoints/best/model.int8.onnx" ]; then
    echo "[info] No ONNX model found in checkpoints/core/ or checkpoints/best/ — running with rule-based fallback."
    echo "[info] To enable the neural parser, run 'make download-models' (or ensure 'gh auth login' / GITHUB_TOKEN is configured if the release repository requires authentication)."
elif [ -f "checkpoints/core/core.int8.onnx" ] && [ -d "checkpoints/packs" ] && [ -z "${PARSER_ENABLED_LANGS+x}" ]; then
    ACTIVE_LANGS=$("$PY" -c "import json; print(','.join(json.load(open('checkpoints/lang_config.json')).get('enabled', ['en','he'])))" 2>/dev/null || echo "en,he")
    echo "[info] ONNX core active (${ACTIVE_LANGS}); override with PARSER_ENABLED_LANGS=..."
fi

exec "$PY" chat_ui.py "$@"
