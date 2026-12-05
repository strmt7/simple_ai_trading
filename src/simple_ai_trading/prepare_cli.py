"""Validate the complete preparation plan before loading any stage handler."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from os import fspath
from pathlib import Path
import sys

from .cli_parser import _TRAINING_PRESETS
from .config import load_runtime, load_strategy
from .market_data import parse_market_amount
from .storage import paths_refer_to_same_file
from .types import RuntimeConfig, StrategyConfig, parse_configuration_integer


@dataclass(frozen=True)
class PrepareStep:
    """One ordered preparation stage and its independent argument namespace."""

    label: str
    handler: str
    arguments: argparse.Namespace


def parse_training_preset(raw: str) -> str:
    """Resolve a supported training preset name without starting training.

    Args:
        raw: Case-insensitive preset name; blank selects custom.

    Returns:
        The canonical configured preset.
    """
    preset = raw.strip().lower() or "custom"
    if preset not in _TRAINING_PRESETS:
        choices = "/".join(sorted(_TRAINING_PRESETS))
        raise ValueError(f"Preset must be one of: {choices}.")
    return preset


def _selected(args: argparse.Namespace, name: str, default: object) -> object:
    value = getattr(args, name, None)
    return default if value is None else value


def _count(
    args: argparse.Namespace, name: str, default: int, minimum: int, label: str
) -> int:
    count = parse_configuration_integer(_selected(args, name, default))
    if count < minimum:
        raise ValueError(f"{label} must be >= {minimum}.")
    return count


def _flag(args: argparse.Namespace, name: str, default: bool) -> bool:
    value = _selected(args, name, default)
    if type(value) is not bool:
        raise ValueError(f"{name} must be boolean.")
    return value


def _output_paths(args: argparse.Namespace) -> tuple[str, str]:
    historical = fspath(_selected(args, "historical", "data/historical_market.json"))
    model = fspath(_selected(args, "model", "data/model.json"))
    if not isinstance(historical, str) or not isinstance(model, str):
        raise ValueError("Historical and model output paths must be text paths.")
    if not historical.strip() or not model.strip():
        raise ValueError("Historical and model output paths must be nonempty.")
    historical_path, model_path = Path(historical), Path(model)
    if historical_path.is_dir() or model_path.is_dir():
        raise ValueError("Historical and model outputs must be files.")
    if paths_refer_to_same_file(historical_path, model_path):
        raise ValueError("Historical and model outputs must identify distinct files.")
    return historical, model


def prepare_steps(
    args: argparse.Namespace, runtime: RuntimeConfig
) -> tuple[PrepareStep, ...]:
    """Build the complete preparation plan without acquiring data or training.

    Args:
        args: Preset, explicit data and model paths, and training/evaluation settings.
        runtime: Selected runtime market, symbol and interval.

    Returns:
        The six ordered steps with independent argument namespaces.

    Raises:
        ValueError: A path, market, preset or numeric setting is unusable.
    """
    if runtime.market_type not in {"spot", "futures"}:
        raise ValueError("Prepare market must be spot or futures.")
    historical, model = _output_paths(args)
    preset = parse_training_preset(str(_selected(args, "preset", "balanced")))
    defaults = {
        "epochs": 250,
        "walk_forward": False,
        "walk_forward_train": 300,
        "walk_forward_test": 60,
        "walk_forward_step": 30,
        "calibrate_threshold": False,
        **_TRAINING_PRESETS[preset],
    }
    max_batch_size = 1500 if runtime.market_type == "futures" else 1000
    limit = _count(args, "limit", 500, 1, "Fetch limit")
    batch_size = min(
        max_batch_size, _count(args, "batch_size", 1000, 1, "Fetch batch size")
    )
    epochs = _count(args, "epochs", int(defaults["epochs"]), 1, "Training epochs")
    seed = _count(args, "seed", 7, 0, "Training seed")
    learning_rate = parse_market_amount(_selected(args, "learning_rate", 0.05))
    l2_penalty = parse_market_amount(_selected(args, "l2_penalty", 1e-4))
    start_cash = parse_market_amount(_selected(args, "start_cash", 1000.0))
    if learning_rate <= 0.0:
        raise ValueError("Learning rate must be > 0.")
    if l2_penalty < 0.0:
        raise ValueError("L2 penalty must be >= 0.")
    if start_cash < 1.0:
        raise ValueError("Backtest starting cash must be >= 1.")
    train_window = _count(
        args,
        "walk_forward_train",
        int(defaults["walk_forward_train"]),
        2,
        "Walk-forward train window",
    )
    test_window = _count(
        args,
        "walk_forward_test",
        int(defaults["walk_forward_test"]),
        1,
        "Walk-forward test window",
    )
    step_window = _count(
        args,
        "walk_forward_step",
        int(defaults["walk_forward_step"]),
        1,
        "Walk-forward step",
    )
    walk_forward = _flag(args, "walk_forward", bool(defaults["walk_forward"]))
    calibrate = _flag(
        args, "calibrate_threshold", bool(defaults["calibrate_threshold"])
    )
    online = _flag(args, "online_doctor", False)
    return (
        PrepareStep(
            "Download market data",
            "command_fetch",
            argparse.Namespace(
                symbol=runtime.symbol,
                interval=runtime.interval,
                limit=limit,
                batch_size=batch_size,
                output=historical,
            ),
        ),
        PrepareStep(
            "Train AI model",
            "command_train",
            argparse.Namespace(
                input=historical,
                output=model,
                preset="custom",
                requested_preset=preset,
                epochs=epochs,
                learning_rate=learning_rate,
                l2_penalty=l2_penalty,
                seed=seed,
                walk_forward=walk_forward,
                walk_forward_train=train_window,
                walk_forward_test=test_window,
                walk_forward_step=step_window,
                calibrate_threshold=calibrate,
            ),
        ),
        PrepareStep(
            "Evaluate model",
            "command_evaluate",
            argparse.Namespace(
                input=historical,
                model=model,
                threshold=None,
                calibrate_threshold=calibrate,
            ),
        ),
        PrepareStep(
            "Backtest strategy",
            "command_backtest",
            argparse.Namespace(
                input=historical,
                model=model,
                start_cash=start_cash,
            ),
        ),
        PrepareStep(
            "Data/model audit",
            "command_audit",
            argparse.Namespace(
                input=historical,
                model=model,
            ),
        ),
        PrepareStep(
            "Readiness check",
            "command_doctor",
            argparse.Namespace(
                input=historical,
                model=model,
                online=online,
            ),
        ),
    )


def _resolve_stage(handler: str) -> Callable[[argparse.Namespace], int]:
    module = {
        "command_fetch": "data_workflows",
        "command_audit": "audit_cli",
        "command_doctor": "readiness_cli",
    }.get(handler, "cli")
    return getattr(import_module(f".{module}", __package__), handler)


def command_prepare(
    args: argparse.Namespace,
    *,
    runtime_loader: Callable[[], RuntimeConfig] | None = None,
    strategy_loader: Callable[[], StrategyConfig] | None = None,
    handler_resolver: Callable[
        [str], Callable[[argparse.Namespace], int]
    ] = _resolve_stage,
) -> int:
    """Run each preparation stage only after the complete plan has qualified.

    Args:
        args: Preparation settings and optional overrides.
        runtime_loader: Optional selected runtime adapter.
        strategy_loader: Optional strategy compatibility adapter, checked before fetch.
        handler_resolver: Adapter resolving a stage when it is reached.

    Returns:
        Zero after all stages; a nonzero stage result or two on invalid
        preparation input or an unavailable stage.
    """
    try:
        runtime = (
            load_runtime(strict=True) if runtime_loader is None else runtime_loader()
        )
        if strategy_loader is None:
            load_strategy(strict=True)
        else:
            strategy_loader()
        steps = prepare_steps(args, runtime)
    except (OSError, TypeError, ValueError, OverflowError) as exc:
        print(f"Prepare settings invalid: {exc}", file=sys.stderr)
        return 2
    for step in steps:
        print(f"== {step.label} ==")
        try:
            result = handler_resolver(step.handler)(step.arguments)
            if (
                isinstance(result, bool)
                or not isinstance(result, int)
                or not 0 <= result <= 255
            ):
                raise ValueError("preparation stage returned an invalid exit status")
        except (
            OSError,
            TypeError,
            ValueError,
            RuntimeError,
            ImportError,
            AttributeError,
            KeyError,
        ) as exc:
            print(f"Prepare stopped at {step.label}: {exc}", file=sys.stderr)
            return 2
        if result != 0:
            print(f"Prepare stopped at {step.label}.", file=sys.stderr)
            return result
    return 0
