"""Read and update compute settings without loading model commands."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import sys

from .compute import (
    SUPPORTED_COMPUTE_BACKENDS,
    BackendInfo,
    default_compute_backend,
    describe_backend,
    resolve_backend,
)
from .config import load_runtime, save_runtime
from .types import RuntimeConfig


def command_compute(
    args: argparse.Namespace,
    *,
    load_runtime_fn: Callable[[], RuntimeConfig] | None = None,
    save_runtime_fn: Callable[[RuntimeConfig], object] = save_runtime,
    resolve_backend_fn: Callable[[str], BackendInfo] = resolve_backend,
) -> int:
    selected_backend = getattr(args, "backend", None)
    try:
        runtime = (
            load_runtime(strict=selected_backend is not None)
            if load_runtime_fn is None
            else load_runtime_fn()
        )
    except (OSError, ValueError):
        print("Local configuration is unavailable.", file=sys.stderr)
        return 2
    requested = str(
        selected_backend or runtime.compute_backend or default_compute_backend()
    ).lower()
    if requested not in SUPPORTED_COMPUTE_BACKENDS:
        print(f"Unknown compute backend {requested!r}.", file=sys.stderr)
        return 2
    info = resolve_backend_fn(requested)
    if selected_backend is not None:
        if not info.request_satisfied:
            print(
                f"Compute backend was not saved because the request was not satisfied: {describe_backend(info)}",
                file=sys.stderr,
            )
            return 2
        disable_ai = requested == "cpu" and runtime.ai_enabled
        runtime.compute_backend = requested
        if disable_ai:
            runtime.ai_enabled = False
        try:
            save_runtime_fn(runtime)
        except OSError:
            print("Compute backend could not be saved.", file=sys.stderr)
            return 2
        if disable_ai:
            print(
                "AI features disabled because the selected compute backend is CPU-only.",
                file=sys.stderr,
            )
    print(describe_backend(info))
    if info.kind == "cpu":
        print(
            "warning: CPU-only mode is allowed, but training/backtesting will be slower and AI features cannot run.",
            file=sys.stderr,
        )
    return 0
