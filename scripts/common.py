"""Shared by the scripts: always run inside the project's virtual environment."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv"
VENV_PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def reenter_venv(script: str) -> None:
    """Re-run `script` with the virtual environment's Python if we are not already in it."""
    if Path(sys.prefix).resolve() == VENV.resolve():
        sys.path.insert(0, str(ROOT / "backend"))
        return
    if not VENV_PYTHON.exists():
        sys.exit("No .venv yet. Run `python scripts/install.py` first.")
    command = [str(VENV_PYTHON), script, *sys.argv[1:]]
    if os.name != "nt":
        os.execv(command[0], command)  # one process, so stopping it stops everything
    sys.exit(subprocess.call(command))
