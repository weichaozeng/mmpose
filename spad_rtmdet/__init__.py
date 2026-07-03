from __future__ import annotations

import sys
from pathlib import Path


def ensure_local_ultralytics() -> Path:
    """Ensure the workspace-local ultralytics package is importable."""
    repo_root = Path(__file__).resolve().parents[2]
    ultra_root = repo_root / "ultralytics"
    ultra_str = str(ultra_root)
    if ultra_str not in sys.path:
        sys.path.insert(0, ultra_str)
    return ultra_root


__all__ = ["ensure_local_ultralytics"]
