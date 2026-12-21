@echo off
REM One-command launcher for Policy Compiler (Windows).
REM First run creates .venv and installs lightweight offline runtime deps (~1 min).
REM Subsequent runs start immediately. Just run .\launch.bat (auto-attaches to :8095 + .env if running).
setlocal enabledelayedexpansion
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    set "PYTHON_CMD="
    set "FOUND_UNSUPPORTED="
    call :try_python "py -3.12"
    if not defined PYTHON_CMD call :try_python "py -3.13"
    if not defined PYTHON_CMD call :try_python "py"
    if not defined PYTHON_CMD call :try_python "python"
    if not defined PYTHON_CMD (
        if defined FOUND_UNSUPPORTED (
            echo Error: Python 3.12 or 3.13 is required ^(found unsupported: !FOUND_UNSUPPORTED!^).
        ) else (
            echo Error: Python 3.12 or 3.13 is required. Install from https://www.python.org/downloads/
        )
        echo Hint: requirements.txt pins numpy==2.5.5, which requires Python ^>= 3.12 and ^< 3.15.
        pause
        exit /b 1
    )
    echo [setup] Creating virtual environment with !PYTHON_CMD!...
    !PYTHON_CMD! -m venv .venv
    if !errorlevel! neq 0 (
        echo Error: Failed to create virtual environment.
        pause
        exit /b 1
    )
)

set "PY=.venv\Scripts\python.exe"

"%PY%" -c "import sys; raise SystemExit(0 if (3, 12) <= sys.version_info[:2] < (3, 15) else 1)" >nul 2>&1
if errorlevel 1 (
    set "VENV_VER=unknown"
    for /f "usebackq delims=" %%V in (`"%PY%" -c "import sys; print(str(sys.version_info.major) + '.' + str(sys.version_info.minor))" 2^>nul`) do set "VENV_VER=%%V"
    echo Error: Existing .venv uses Python !VENV_VER!, but Python 3.12 or 3.13 is required.
    echo Hint: Remove .venv and re-run launch.bat ^(requirements.txt pins numpy==2.5.5^).
    pause
    exit /b 1
)

"%PY%" -c "import numpy, pydantic, onnxruntime, tokenizers, spacy, tzdata; spacy.load('en_core_web_sm')" >nul 2>&1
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
    echo [info] To enable the neural parser, run 'make download-models' ^(or configure 'gh auth login' / GITHUB_TOKEN if the release repository requires authentication^).
)
if exist "checkpoints\core\core.int8.onnx" if exist "checkpoints\packs" if not defined PARSER_ENABLED_LANGS (
    set "ACTIVE_LANGS=en,he"
    for /f "usebackq delims=" %%L in (`"%PY%" -c "import json, pathlib; print(','.join(json.loads(pathlib.Path('checkpoints/lang_config.json').read_text(encoding='utf-8')).get('enabled', ['en','he'])))" 2^>nul`) do set "ACTIVE_LANGS=%%L"
    echo [info] ONNX core active ^(!ACTIVE_LANGS!^); override with PARSER_ENABLED_LANGS=...
)

"%PY%" chat_ui.py %*
set "EXIT_CODE=!errorlevel!"
if not "!EXIT_CODE!"=="0" pause
exit /b !EXIT_CODE!

:try_python
set "CAND=%~1"
%CAND% -c "import sys; raise SystemExit(0 if (3, 12) <= sys.version_info[:2] < (3, 15) else 1)" >nul 2>&1
if !errorlevel! equ 0 (
    set "PYTHON_CMD=%CAND%"
    exit /b 0
)
for /f "delims=" %%V in ('%CAND% -c "import sys; print(str(sys.version_info.major) + '.' + str(sys.version_info.minor))" 2^>nul') do (
    if defined FOUND_UNSUPPORTED (
        set "FOUND_UNSUPPORTED=!FOUND_UNSUPPORTED!, %CAND% ^(%%V^)"
    ) else (
        set "FOUND_UNSUPPORTED=%CAND% ^(%%V^)"
    )
)
exit /b 0
