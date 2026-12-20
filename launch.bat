@echo off
REM One-command launcher for Policy Compiler (Windows).
REM First run creates .venv and installs lightweight offline runtime deps (~1 min).
REM Subsequent runs start immediately. Just run .\launch.bat (auto-attaches to :8095 + .env if running).
setlocal enabledelayedexpansion
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    where py >nul 2>&1
    if !errorlevel! equ 0 (
        py -3.12 -V >nul 2>&1
        if !errorlevel! equ 0 (
            echo [setup] Creating virtual environment with Python 3.12...
            py -3.12 -m venv .venv
        ) else (
            py -3.11 -V >nul 2>&1
            if !errorlevel! equ 0 (
                echo [setup] Creating virtual environment with Python 3.11...
                py -3.11 -m venv .venv
            ) else (
                echo [setup] Creating virtual environment with default py...
                py -m venv .venv
            )
        )
    ) else (
        where python >nul 2>&1
        if !errorlevel! neq 0 (
            echo Error: Python 3.11 or 3.12 is required. Install from https://www.python.org/downloads/
            pause
            exit /b 1
        )
        echo [setup] Creating virtual environment with python...
        python -m venv .venv
    )
    if !errorlevel! neq 0 (
        echo Error: Failed to create virtual environment.
        pause
        exit /b 1
    )
)

set "PY=.venv\Scripts\python.exe"

"%PY%" -c "import numpy, pydantic, onnxruntime, tokenizers, presidio_analyzer, spacy, tzdata; spacy.load('en_core_web_sm')" >nul 2>&1
if errorlevel 1 (
    echo [setup] Installing runtime dependencies ^(first run only^)...
    "%PY%" -m pip install --upgrade pip
    if errorlevel 1 ( pause & exit /b 1 )
    "%PY%" -m pip install -r requirements.txt
    if errorlevel 1 ( pause & exit /b 1 )
    "%PY%" -m spacy download en_core_web_sm
    if errorlevel 1 ( pause & exit /b 1 )
)

if not exist "checkpoints\core\core.int8.onnx" if not exist "checkpoints\best\model.int8.onnx" (
    if not "%SKIP_MODEL_DOWNLOAD%"=="1" if not "%OFFLINE%"=="1" (
        "%PY%" scripts\download_models.py
        if errorlevel 1 echo [warn] Automatic model download failed - continuing with rule-based fallback.
    )
)

if not exist "checkpoints\core\core.int8.onnx" if not exist "checkpoints\best\model.int8.onnx" (
    echo [info] No ONNX model found in checkpoints\core\ or checkpoints\best\ - running with rule-based fallback.
    echo [info] To enable the neural parser, run 'gh auth login' or set GITHUB_TOKEN for the private repo and re-run launch.bat.
)
if exist "checkpoints\core\core.int8.onnx" if exist "checkpoints\packs" if not defined PARSER_ENABLED_LANGS (
    echo [info] ONNX core active ^(en,he^); set PARSER_ENABLED_LANGS=en,he,ru,ar,de,fr,es to enable all 5 LoRA packs.
)

"%PY%" chat_ui.py %*
if errorlevel 1 pause
