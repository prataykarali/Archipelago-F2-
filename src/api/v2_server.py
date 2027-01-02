"""One-line local ASGI entrypoint for Archipelago F2 v9.1 (/v2 workbench).

Usage from repository root:
    PYTHONPATH=. uvicorn src.api.v2_server:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from src.api.syllabus_v2 import create_default_app_v2

_TMP_ARTS = Path(tempfile.gettempdir()) / "archipelago_f2_v2_runtime_artifacts"
app = create_default_app_v2(artifacts_dir=_TMP_ARTS)
