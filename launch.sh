#!/usr/bin/env bash
# One-command launcher for Policy Compiler (macOS & Linux).
# First run creates .venv and installs lightweight offline runtime deps (~1 min).
# Subsequent runs start immediately. Just run `./launch.sh` (auto-attaches to :8095 + .env if running,
# or starts an embedded local sandbox; pass `--embedded` to force a fresh sandbox).
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -x ".venv/bin/python" ]; then
    PYTHON=""
    FOUND_UNSUPPORTED=""
    for cand in python3.12 python3.13 python3; do
        if command -v "$cand" >/dev/null 2>&1; then
            if "$cand" -c "import sys; raise SystemExit(0 if (3, 12) <= sys.version_info[:2] < (3, 15) else 1)" >/dev/null 2>&1; then
                PYTHON="$cand"
                break
            fi
            VER=$("$cand" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>/dev/null || echo "unknown")
            FOUND_UNSUPPORTED="${FOUND_UNSUPPORTED:+$FOUND_UNSUPPORTED, }$cand ($VER)"
        fi
    done
    if [ -z "$PYTHON" ]; then
        if [ -n "$FOUND_UNSUPPORTED" ]; then
            echo "Error: Python 3.12 or 3.13 is required (found unsupported: $FOUND_UNSUPPORTED)." >&2
        else
            echo "Error: Python 3.12 or 3.13 is required (not found in PATH)." >&2
        fi
        echo "Hint: requirements.txt pins numpy==2.5.5, which requires Python >= 3.12 and < 3.15." >&2
        exit 1
    fi
    echo "[setup] Creating virtual environment with $PYTHON..."
    "$PYTHON" -m venv .venv
fi

PY=".venv/bin/python"

if ! "$PY" -c "import sys; raise SystemExit(0 if (3, 12) <= sys.version_info[:2] < (3, 15) else 1)" >/dev/null 2>&1; then
    VENV_VER=$("$PY" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>/dev/null || echo "unknown")
    echo "Error: Existing .venv uses Python $VENV_VER, but Python 3.12 or 3.13 is required." >&2
    echo "Hint: Remove .venv and re-run ./launch.sh (requirements.txt pins numpy==2.5.5)." >&2
    exit 1
fi

if ! "$PY" -c "import numpy, pydantic, onnxruntime, tokenizers, spacy, tzdata; spacy.load('en_core_web_sm')" >/dev/null 2>&1; then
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
    ACTIVE_LANGS=$("$PY" -c "import json, pathlib; print(','.join(json.loads(pathlib.Path('checkpoints/lang_config.json').read_text(encoding='utf-8')).get('enabled', ['en','he'])))" 2>/dev/null || echo "en,he")
    echo "[info] ONNX core active (${ACTIVE_LANGS}); override with PARSER_ENABLED_LANGS=..."
fi

exec "$PY" chat_ui.py "$@"
