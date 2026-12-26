"""
tests/conftest.py
=================
Pytest configuration and early runtime initialization.
Initializes C-runtime extensions in the primary thread to prevent Windows DLL
initialization collisions under Python 3.14.
"""

from __future__ import annotations

import os
from pathlib import Path

# Ensure Matplotlib uses Agg backend in headless test environments
project_root = Path(__file__).resolve().parent.parent
os.environ.setdefault("MPLCONFIGDIR", str(project_root / "results" / "logs" / ".mplconfig"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

# Pre-import key C-extensions in main thread
try:
    import qiskit_aer  # noqa: F401
except ImportError:
    pass
