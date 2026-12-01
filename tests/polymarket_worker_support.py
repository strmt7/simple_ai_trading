"""Build isolated synthetic workers without depending on the production command."""

from __future__ import annotations

from pathlib import Path
import sys


def isolated_worker_script(script: str, *arguments: str) -> list[str]:
    source = Path(__file__).resolve().parents[1] / "src"
    return [sys.executable, "-I", "-B", "-c", script, str(source), *arguments]
