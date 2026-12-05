"""CLI-facing risk policy workflows."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable
import sys

from .compute import resolve_backend
from .config import (
    OperatorConfigurationError,
    load_operator_configuration,
    load_runtime,
    load_strategy,
)
from .risk_controls import build_risk_policy_report, render_risk_policy_report
from .types import RuntimeConfig, StrategyConfig


def command_risk(
    args: argparse.Namespace,
    *,
    load_runtime_fn: Callable[[], RuntimeConfig] = load_runtime,
    load_strategy_fn: Callable[[], StrategyConfig] = load_strategy,
) -> int:
    """Evaluate and report the selected local risk configuration.

    Args:
        args: Parsed paper or live mode, model, leverage and output options.
        load_runtime_fn: Supplies the selected saved runtime settings.
        load_strategy_fn: Supplies the selected strategy settings.

    Returns:
        Zero for an allowed risk policy, or two for blocked policy or input.
    """
    if getattr(args, "paper", False) and getattr(args, "live", False):
        print("Choose either --paper or --live, not both.")
        return 2
    try:
        runtime, strategy = load_operator_configuration(
            load_runtime_fn, load_strategy_fn
        )
    except OperatorConfigurationError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if getattr(args, "live", False):
        effective_dry_run = False
    elif getattr(args, "paper", False):
        effective_dry_run = True
    else:
        effective_dry_run = bool(runtime.dry_run)
    leverage = getattr(args, "leverage", None)
    if leverage is not None:
        if runtime.market_type != "futures":
            leverage = 1.0
        else:
            try:
                requested = float(leverage)
            except (TypeError, ValueError, OverflowError):
                requested = math.nan
            if (
                isinstance(leverage, bool)
                or not math.isfinite(requested)
                or requested < 1.0
            ):
                print(
                    "risk: futures leverage must be finite and at least one",
                    file=sys.stderr,
                )
                return 2
            leverage = requested
    model_path = getattr(args, "model", None)
    strict_model_evidence = not effective_dry_run and model_path is not None
    report = build_risk_policy_report(
        runtime,
        strategy,
        effective_dry_run=effective_dry_run,
        leverage=leverage,
        model_path=model_path,
        require_model_candidate_search=strict_model_evidence,
        require_accelerator_evidence=(
            strict_model_evidence
            and resolve_backend(runtime.compute_backend).kind != "cpu"
        ),
        require_live_data_evidence=strict_model_evidence,
        require_microstructure_evidence=strict_model_evidence
        and runtime.market_type == "futures",
        expected_symbol=runtime.symbol,
        expected_market_type=runtime.market_type,
        expected_interval=runtime.interval,
    )
    if getattr(args, "json", False):
        print(json.dumps(report.asdict(), indent=2, sort_keys=True))
    else:
        print(render_risk_policy_report(report))
    return 0 if report.allowed else 2
