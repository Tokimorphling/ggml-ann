from __future__ import annotations

import importlib
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PYTHON_DIR = _REPO_ROOT / "python"
_BUILD_PYTHON_DIR = _REPO_ROOT / "build" / "python"


def ensure_import_paths() -> None:
    candidates = [
        _BUILD_PYTHON_DIR,
        _PYTHON_DIR,
        _REPO_ROOT,
    ]
    for path in reversed(candidates):
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)


def import_ggml_ann():
    ensure_import_paths()
    try:
        return importlib.import_module("ggml_ann")
    except ImportError as exc:
        raise SystemExit(
            f"Failed to import ggml_ann from {_BUILD_PYTHON_DIR}: {exc}"
        ) from exc
