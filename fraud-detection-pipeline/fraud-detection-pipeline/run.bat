@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    set "PY_EXE="
    set "PY_ARGS="
    python --version >nul 2>nul
    if not errorlevel 1 (
        set "PY_EXE=python"
    ) else (
        py -3 --version >nul 2>nul
        if not errorlevel 1 (
            set "PY_EXE=py"
            set "PY_ARGS=-3"
        ) else (
            for /d %%D in ("%LocalAppData%\Programs\Python\Python3*") do (
                if exist "%%D\python.exe" set "PY_EXE=%%D\python.exe"
            )
        )
    )

    if "!PY_EXE!"=="" (
        echo [Error] Python 3.10+ was not found on PATH or in %%LocalAppData%%\Programs\Python.
        exit /b 1
    )

    echo [Setup] Creating virtual environment in .venv ...
    "!PY_EXE!" !PY_ARGS! -m venv .venv
    if errorlevel 1 (
        echo [Error] Could not create virtual environment.
        exit /b 1
    )
)

".venv\Scripts\python.exe" -c "import pandas, numpy, sklearn, imblearn, matplotlib, pytest" >nul 2>nul
if errorlevel 1 (
    echo [Setup] Installing dependencies from requirements.txt ...
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [Error] Dependency installation failed.
        exit /b 1
    )
)

if /i "%~1"=="test" (
    ".venv\Scripts\python.exe" -m pytest -v
) else (
    ".venv\Scripts\python.exe" run_pipeline.py %*
)
