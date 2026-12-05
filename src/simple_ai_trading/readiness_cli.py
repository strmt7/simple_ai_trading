"""Local doctor command and reusable readiness reporting boundary."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from .audit_cli import load_readiness_candles
from .config import load_runtime, load_strategy
from .market_data import Candle
from .model_evidence import evidence_number
from .types import RuntimeConfig, StrategyConfig

if TYPE_CHECKING:
    from .features import ModelRow
    from .model import FeatureDriftReport, TrainedModel

Checks = list[tuple[bool, str, str]]


class ConnectionObservation(Protocol):
    """Connection diagnostic returned by the explicitly selected online adapter."""

    text: str
    credentials: str


def _append_model_metrics(checks: Checks, model: TrainedModel) -> None:
    """Append typed quality and probability diagnostics to the report.

    Args:
        checks: Mutable report findings in display order.
        model: Verified model carrying optional reported metrics.
    """
    raw_quality = getattr(model, "quality_score", None)
    if raw_quality is not None:
        score = evidence_number(raw_quality)
        warnings = list(getattr(model, "quality_warnings", []) or [])
        warning_text = "; ".join(str(item) for item in warnings[:2]) or "none"
        checks.append(
            (
                score is not None and 0.45 <= score <= 1.0,
                "model quality",
                f"score={score:.2f} warnings={warning_text}"
                if score is not None
                else "invalid quality score",
            )
        )
    raw_brier = getattr(model, "probability_brier_after", None)
    raw_ece = getattr(model, "probability_ece_after", None)
    if raw_brier is not None or raw_ece is not None:
        brier = evidence_number(raw_brier)
        ece = evidence_number(raw_ece)
        temperature = evidence_number(getattr(model, "probability_temperature", 1.0))
        if (
            brier is None
            or temperature is None
            or temperature <= 0.0
            or (raw_ece is not None and ece is None)
        ):
            checks.append(
                (
                    False,
                    "probability calibration",
                    "invalid or incomplete calibration metrics",
                )
            )
        else:
            detail = f"temperature={temperature:.2f} brier={brier:.3f}"
            if ece is not None:
                detail += f" ece={ece:.3f}"
            checks.append(
                (
                    0.0 <= brier <= 0.35 and (ece is None or 0.0 <= ece <= 0.20),
                    "probability calibration",
                    detail,
                )
            )


def _append_feature_drift(
    checks: Checks,
    candles: Sequence[Candle],
    strategy: StrategyConfig,
    model: TrainedModel,
    rows_builder: Callable[..., list[ModelRow]],
    drift_builder: Callable[..., FeatureDriftReport],
) -> None:
    """Require a model-compatible row population and finite drift diagnostics.

    Args:
        checks: Mutable report findings in display order.
        candles: Loaded local OHLCV population.
        strategy: Effective strategy after artifact overlays.
        model: Verified artifact carrying fitted feature statistics.
        rows_builder: Model-specific labeled row builder.
        drift_builder: Fitted-statistic drift diagnostic adapter.
    """
    try:
        rows = rows_builder(candles, strategy, model)
        if not rows:
            checks.append(
                (False, "feature drift", "no model-compatible feature rows available")
            )
            return
        drift = drift_builder(rows[-min(50, len(rows)) :], model)
        max_z = evidence_number(drift.max_abs_z)
        outliers = evidence_number(drift.outlier_fraction)
        if max_z is None or max_z < 0 or outliers is None or not 0.0 <= outliers <= 1.0:
            checks.append((False, "feature drift", "invalid drift metrics"))
            return
        warnings = "; ".join(drift.warnings[:2]) or "none"
        checks.append(
            (
                drift.status in {"ok", "warn"},
                "feature drift",
                f"status={drift.status} max_z={max_z:.2f} outliers={outliers:.1%} warnings={warnings}",
            )
        )
    except (OSError, TypeError, ValueError, ArithmeticError, RuntimeError) as exc:
        checks.append((False, "feature drift", f"unavailable: {exc}"))


def build_readiness_report(
    *,
    input_path: str,
    model_path: str,
    online: bool = False,
    runtime_loader: Callable[[], RuntimeConfig] | None = None,
    strategy_loader: Callable[[], StrategyConfig] | None = None,
    candle_loader: Callable[..., list[Candle] | None] = load_readiness_candles,
    model_loader: Callable[..., tuple[TrainedModel, str]] | None = None,
    rows_builder: Callable[..., list[ModelRow]] | None = None,
    drift_builder: Callable[..., FeatureDriftReport] | None = None,
    connection_loader: Callable[[RuntimeConfig], ConnectionObservation] | None = None,
) -> tuple[bool, list[str]]:
    """Build local data, model and configuration readiness findings.

    Args:
        input_path: Local candle JSON path.
        model_path: Local saved artifact path.
        online: Explicitly request the existing exchange connection diagnostic.
        runtime_loader: Optional saved runtime adapter.
        strategy_loader: Optional saved strategy adapter.
        candle_loader: Local candle reader.
        model_loader: Optional standard or advanced artifact reader.
        rows_builder: Optional model-compatible row builder.
        drift_builder: Optional feature drift diagnostic adapter.
        connection_loader: Optional online connection observation adapter.

    Returns:
        Whether every required check passed and the ordered human-readable lines.
    """
    try:
        runtime = (
            load_runtime(strict=True) if runtime_loader is None else runtime_loader()
        )
        strategy = (
            load_strategy(strict=True) if strategy_loader is None else strategy_loader()
        )
    except (OSError, TypeError, ValueError):
        return False, ["[fix] local configuration: unavailable"]
    checks: Checks = []

    demo = bool(getattr(runtime, "demo", False))
    environment = "demo" if demo else ("testnet" if runtime.testnet else "mainnet")
    safe_execution = bool(runtime.testnet or demo)
    mode = "paper" if runtime.dry_run else f"authenticated {environment}"
    credentials_present = bool(runtime.api_key and runtime.api_secret)
    checks.extend(
        [
            (
                safe_execution,
                "safety target",
                f"{environment} enabled"
                if safe_execution
                else "testnet/demo is disabled",
            ),
            (
                runtime.market_type in {"spot", "futures"},
                "market type",
                runtime.market_type,
            ),
            (
                runtime.dry_run or credentials_present,
                "execution credentials",
                f"{mode}; credentials {'present' if credentials_present else 'not configured'}",
            ),
            (
                0.01 <= strategy.signal_threshold <= 0.99,
                "signal threshold",
                f"{strategy.signal_threshold:.3f}",
            ),
            (
                0.0 < strategy.risk_per_trade <= 1.0
                and 0.0 < strategy.max_position_pct <= 1.0,
                "risk sizing",
                f"risk={strategy.risk_per_trade} max_position={strategy.max_position_pct}",
            ),
            (
                bool(strategy.enabled_features),
                "feature set",
                ",".join(strategy.enabled_features),
            ),
        ]
    )

    data_file = Path(input_path)
    candles = None
    if data_file.exists():
        candles = candle_loader(str(data_file), label="Readiness data load failed")
        candle_count = len(candles) if candles is not None else 0
        checks.append(
            (
                candle_count > max(strategy.feature_windows),
                "training data",
                f"{candle_count} candles at {data_file}",
            )
        )
    else:
        checks.append((False, "training data", f"missing {data_file}"))

    model_file = Path(model_path)
    if model_file.exists():
        if model_loader is None:
            from .model_compatibility import load_readiness_model

            model_loader = load_readiness_model
        try:
            model, model_kind = model_loader(model_file, strategy)
        except (OSError, ValueError, TypeError, ArithmeticError) as exc:
            checks.append(
                (
                    False,
                    "model artifact",
                    f"{model_file} is not usable with current strategy ({exc})",
                )
            )
        else:
            from .strategy_overrides import apply_model_strategy_overrides

            checks.append(
                (
                    True,
                    "model artifact",
                    f"{model_file} dim={model.feature_dim} kind={model_kind}",
                )
            )
            try:
                effective_strategy = apply_model_strategy_overrides(strategy, model)
                if effective_strategy.asdict() != strategy.asdict():
                    checks.append(
                        (
                            True,
                            "model strategy overlay",
                            f"threshold={effective_strategy.signal_threshold:.3f} risk={effective_strategy.risk_per_trade:.4f} stop={effective_strategy.stop_loss_pct:.4f} take={effective_strategy.take_profit_pct:.4f}",
                        )
                    )
                _append_model_metrics(checks, model)
                if candles is not None:
                    if rows_builder is None:
                        from .model_compatibility import readiness_model_rows

                        rows_builder = readiness_model_rows
                    if drift_builder is None:
                        from .model import feature_drift_report

                        drift_builder = feature_drift_report
                    _append_feature_drift(
                        checks,
                        candles,
                        effective_strategy,
                        model,
                        rows_builder,
                        drift_builder,
                    )
            except (
                OSError,
                ValueError,
                TypeError,
                ArithmeticError,
                RuntimeError,
            ) as exc:
                checks.append((False, "model diagnostics", f"unavailable: {exc}"))
    else:
        checks.append((False, "model artifact", f"missing {model_file}"))

    if online:
        if connection_loader is None:
            from .cli import _connection_status

            connection_loader = _connection_status
        try:
            observed = connection_loader(runtime)
        except (OSError, ValueError, RuntimeError) as exc:
            checks.append((False, "exchange connectivity", f"unavailable: {exc}"))
        else:
            checks.append(
                (
                    observed.credentials == "valid",
                    "exchange connectivity",
                    observed.text,
                )
            )
    return all(ok for ok, _, _ in checks), [
        f"[{'ok' if ok else 'fix'}] {label}: {detail}" for ok, label, detail in checks
    ]


def command_doctor(args: argparse.Namespace) -> int:
    """Run the local installed readiness diagnostic.

    Args:
        args: Parsed local input, model artifact and explicit online option.

    Returns:
        Zero only when all required readiness checks pass.
    """
    ok, lines = build_readiness_report(
        input_path=args.input, model_path=args.model, online=bool(args.online)
    )
    print("Readiness report")
    for line in lines:
        print(line)
    return 0 if ok else 2
