"""Convenience top-level CLI launcher for the fraud detection ML pipeline.

Automatically uses the project's local ``.venv`` interpreter if present, and
installs missing dependencies from ``requirements.txt`` when run in a fresh
environment without ``imblearn`` or other required packages.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
REQUIREMENTS_FILE = PROJECT_ROOT / "requirements.txt"

REQUIRED_MODULES: Tuple[Tuple[str, str], ...] = (
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("sklearn", "scikit-learn"),
    ("imblearn", "imbalanced-learn"),
    ("matplotlib", "matplotlib"),
)


def _find_missing_modules() -> List[Tuple[str, str]]:
    return [
        (mod_name, pkg_name)
        for mod_name, pkg_name in REQUIRED_MODULES
        if importlib.util.find_spec(mod_name) is None
    ]


def _local_venv_python() -> Path | None:
    candidates = (
        PROJECT_ROOT / ".venv" / "Scripts" / "python.exe",
        PROJECT_ROOT / ".venv" / "bin" / "python",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _reexec_with_python(python_exe: Path) -> int:
    env = os.environ.copy()
    env["FRAUD_PIPELINE_BOOTSTRAPPED"] = "1"
    result = subprocess.run([str(python_exe), str(Path(__file__).resolve()), *sys.argv[1:]], env=env)
    return int(result.returncode)


def _ensure_dependencies() -> int | None:
    """Ensure required ML packages are importable; return an exit code if handled externally/failed."""
    missing = _find_missing_modules()
    if not missing:
        return None

    already_bootstrapped = os.environ.get("FRAUD_PIPELINE_BOOTSTRAPPED") == "1"
    venv_python = _local_venv_python()

    # If a local .venv exists and we are not already running inside it, switch to .venv
    if venv_python is not None and Path(sys.executable).resolve() != venv_python.resolve() and not already_bootstrapped:
        print(f"[Setup] Switching to project virtual environment: {venv_python}")
        return _reexec_with_python(venv_python)

    missing_desc = ", ".join(f"{mod} ({pkg})" for mod, pkg in missing)
    print(f"[Setup] Missing required package(s): {missing_desc}")

    if already_bootstrapped or not REQUIREMENTS_FILE.is_file():
        print(
            "[Setup Error] Please install dependencies manually with:\n"
            f"  \"{sys.executable}\" -m pip install -r \"{REQUIREMENTS_FILE}\"",
            file=sys.stderr,
        )
        return 1

    # Attempt to install dependencies into current environment; if blocked (e.g. PEP 668), create .venv
    print(f"[Setup] Installing dependencies from {REQUIREMENTS_FILE.name}...")
    install_proc = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", str(REQUIREMENTS_FILE)],
        check=False,
    )
    if install_proc.returncode == 0 and not _find_missing_modules():
        return None

    print("[Setup] Creating local virtual environment '.venv' and installing dependencies...")
    venv_dir = PROJECT_ROOT / ".venv"
    venv_create = subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=False)
    venv_python = _local_venv_python()
    if venv_create.returncode != 0 or venv_python is None:
        print(
            "[Setup Error] Could not create '.venv' or install packages automatically.\n"
            "Run manually:\n"
            "  python -m venv .venv\n"
            "  .venv\\Scripts\\python.exe -m pip install -r requirements.txt  (Windows)\n"
            "  .venv/bin/python -m pip install -r requirements.txt           (macOS/Linux)",
            file=sys.stderr,
        )
        return 1

    venv_install = subprocess.run(
        [str(venv_python), "-m", "pip", "install", "-r", str(REQUIREMENTS_FILE)],
        check=False,
    )
    if venv_install.returncode != 0:
        print(
            "[Setup Error] Failed to install requirements inside '.venv'. "
            "Check internet access and run: pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1

    return _reexec_with_python(venv_python)


def main_launcher() -> int:
    bootstrap_rc = _ensure_dependencies()
    if bootstrap_rc is not None:
        return bootstrap_rc

    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))

    from fraud_pipeline.pipeline import main

    return main()


if __name__ == "__main__":
    raise SystemExit(main_launcher())
