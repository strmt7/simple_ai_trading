"""Run and save a backtest for a selected candle window and saved model.

The panel evaluates an existing model or a neutral baseline. It writes one
report per invocation to the selected local directory.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence
from uuid import uuid4

from .advanced_model import (
    advanced_config_from_signature,
    default_config_for,
    make_advanced_rows,
)
from .api import Candle
from .backtest import BacktestResult, parse_backtest_starting_cash, run_backtest
from .backtest_catalog import (
    DEFAULT_BACKTEST_REPORT_DIR as _REPORT_DIR,
    PanelListing as PanelListing,
    list_reports as list_reports,
)
from .data_coverage import (
    DataCoverageReport,
    describe_candle_coverage,
    parse_evidence_timestamp_ms,
)
from .execution_profiles import ExecutionProfileEvidence, load_top_of_book_execution_profile
from .features import feature_signature, make_rows
from .intervals import (
    describe_supported_intervals as describe_supported_intervals,
    estimate_candle_count,
    validate_interval,
)
from .market_data import clean_candles, load_candle_json
from .model import ModelLoadError, TrainedModel, load_model
from .objective import ObjectiveSpec, get_objective
from .storage import write_bytes_atomic
from .strategy_overrides import apply_model_strategy_overrides
from .types import StrategyConfig

_FILENAME_SANITIZE = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass
class BacktestRequest:
    """Select a series, candle-close window, model and report metadata."""

    interval: str
    market_type: str = "spot"
    symbol: str = ""
    start_ms: int | None = None
    end_ms: int | None = None
    model_path: str | None = None
    data_path: str = "data/historical_market.json"
    execution_db: str | None = None
    compute_backend: str | None = None
    starting_cash: float = 1000.0
    objective: str | None = None
    tag: str = ""
    notes: str = ""

    def validated_interval(self) -> str:
        """Return the interval supported by the request's Binance product.

        Returns:
            The canonical candle interval.

        Raises:
            ValueError: The selected product cannot use the interval.
        """
        return validate_interval(self.interval, self.market_type)


@dataclass
class BacktestReport:
    """The artifact written for every backtest run."""

    request: BacktestRequest
    result: BacktestResult
    rows_used: int
    candles_used: int
    started_at_ms: int
    finished_at_ms: int
    model_loaded: bool
    model_path_resolved: str | None
    objective_score: float | None
    objective_accepts: bool | None
    execution_profile: ExecutionProfileEvidence
    data_coverage: DataCoverageReport
    tag: str
    filename: str

    def asdict(self) -> dict[str, object]:
        """Serialize the request, result and evidence for the report catalog.

        Returns:
            Report fields, including the UTC window, objective and coverage.
        """
        request_dict = asdict(self.request)
        result_dict = asdict(self.result)
        return {
            "request": request_dict,
            "result": result_dict,
            "rows_used": self.rows_used,
            "candles_used": self.candles_used,
            "started_at_ms": self.started_at_ms,
            "finished_at_ms": self.finished_at_ms,
            "duration_ms": self.finished_at_ms - self.started_at_ms,
            "model_loaded": self.model_loaded,
            "model_path_resolved": self.model_path_resolved,
            "objective": {
                "name": self.request.objective,
                "score": self.objective_score,
                "accepted": self.objective_accepts,
            },
            "execution_profile": self.execution_profile.asdict(),
            "data_coverage": self.data_coverage.asdict(),
            "tag": self.tag,
            "filename": self.filename,
        }


def parse_date_ms(value: str | None, *, end_of_day: bool = False) -> int | None:
    """Parse an optional inclusive candle-close boundary.

    Args:
        value: An ISO date, ISO datetime, or integer epoch milliseconds as text.
            Naive times are UTC. Blank input leaves the boundary open.
        end_of_day: Use the last millisecond of a date without a time.

    Returns:
        The UTC epoch millisecond boundary, or None for an open boundary.

    Raises:
        ValueError: The supplied boundary is malformed or out of range.
    """
    try:
        return parse_evidence_timestamp_ms(value, end_of_day=end_of_day)
    except ValueError as exc:
        raise ValueError(
            f"Cannot parse date {value!r}. Use YYYY-MM-DD, an ISO datetime "
            "or epoch milliseconds."
        ) from exc


def filter_candles(
    candles: Sequence[Candle],
    *,
    start_ms: int | None,
    end_ms: int | None,
) -> list[Candle]:
    """Select candles whose close falls inside the inclusive bounds.

    Args:
        candles: Candles in their original input order.
        start_ms: Earliest epoch millisecond close, or None for the epoch.
        end_ms: Latest epoch millisecond close, or None for the storage limit.

    Returns:
        Matching candles in input order.
    """

    low = 0 if start_ms is None else int(start_ms)
    high = 2 ** 63 - 1 if end_ms is None else int(end_ms)
    return [candle for candle in candles if low <= candle.close_time <= high]


def _sanitize(tag: str) -> str:
    trimmed = _FILENAME_SANITIZE.sub("-", tag.strip())
    return trimmed.strip("-")[:40]


def build_report_filename(request: BacktestRequest, *, ts_ms: int) -> str:
    """Build the base filename for a backtest's series and finish time.

    Args:
        request: Series and tag used to label the report.
        ts_ms: Finish time in UTC epoch milliseconds.

    Returns:
        A JSON filename with the tag, product, interval and UTC second.
        An absent tag uses the objective or the label untagged.

    Raises:
        ValueError: The requested interval is unsupported.
    """

    base_tag = _sanitize(request.tag) or _sanitize(request.objective or "untagged")
    stamp = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y%m%d%H%M%S")
    interval = _sanitize(request.validated_interval())
    market = _sanitize(request.market_type)
    return f"backtest_{base_tag or 'untagged'}_{market}_{interval}_{stamp}.json"


def load_candles_from_json(path: str) -> list[Candle]:
    """Load retained candle records for the backtest panel.

    Args:
        path: Path to the local JSON candle list.

    Returns:
        Parsed candles in file order, with absent legacy fields defaulted.

    Raises:
        OSError: The file could not be read.
        ValueError: The file does not contain a JSON candle list.
    """
    return load_candle_json(path)


def _zero_model(feature_dim: int) -> TrainedModel:
    """Return a neutral model that predicts 0.5 for every row.

    Useful as a baseline when the operator wants to see the strategy's
    trade-execution plumbing without any model influence.
    """

    return TrainedModel(
        weights=[0.0] * feature_dim,
        bias=0.0,
        feature_dim=feature_dim,
        epochs=0,
        feature_means=[0.0] * feature_dim,
        feature_stds=[1.0] * feature_dim,
    )


def _load_panel_model(
    path: str | None,
    loader: Callable[[Path], TrainedModel],
) -> tuple[TrainedModel | None, str | None]:
    """Read the selected model before building its feature rows.

    Args:
        path: Requested artifact, or None for a neutral baseline.
        loader: Reader for the selected artifact.

    Returns:
        The loaded model and requested path. An unavailable model returns
        None for the model and retains the path for the operator warning.
    """
    if not path:
        return None, None
    resolved = Path(path)
    try:
        return loader(resolved), resolved.as_posix()
    except (OSError, ModelLoadError, json.JSONDecodeError):
        return None, resolved.as_posix()


def run_panel(
    request: BacktestRequest,
    strategy: StrategyConfig,
    *,
    candles_loader: Callable[[str], Sequence[Candle]] = load_candles_from_json,
    model_loader: Callable[[Path], TrainedModel] = load_model,
    report_dir: Path = _REPORT_DIR,
    clock: Callable[[], float] = time.time,
) -> BacktestReport:
    """Evaluate the requested backtest and publish its own report.

    Args:
        request: Market, inclusive window, model and report options.
        strategy: Base simulation settings before any saved-model overrides.
        candles_loader: Reader for the selected local data path.
        model_loader: Reader for a selected model path.
        report_dir: Directory receiving completed JSON reports.
        clock: UTC epoch seconds for candle admission and report timing.

    Returns:
        The completed report with its published filename. An unavailable
        optional model uses the neutral baseline and leaves model_loaded false.

    Raises:
        ValueError: The request, input data, model feature contract or report
            amounts are invalid.
        OSError: A required file cannot be read or the report cannot be saved.
    """
    interval = request.validated_interval()
    starting_cash = parse_backtest_starting_cash(request.starting_cash)
    if (
        request.start_ms is not None
        and request.end_ms is not None
        and request.start_ms > request.end_ms
    ):
        raise ValueError("backtest start must be earlier than or equal to end")
    objective: ObjectiveSpec | None = None
    if request.objective:
        objective = get_objective(request.objective)

    started_ms = int(clock() * 1000)
    candles = clean_candles(candles_loader(request.data_path), now_ms=started_ms)
    filtered = candles
    if request.start_ms is not None or request.end_ms is not None:
        filtered = filter_candles(
            candles, start_ms=request.start_ms, end_ms=request.end_ms
        )
    model, resolved = _load_panel_model(request.model_path, model_loader)
    loaded = model is not None
    signature = model.feature_signature if model is not None else None
    if objective is not None:
        if signature is None:
            feature_cfg = default_config_for(objective.name, strategy.enabled_features)
        else:
            feature_cfg = advanced_config_from_signature(
                signature, strategy.enabled_features
            )
            if feature_cfg is None:
                raise ValueError(
                    "unrecognized advanced model feature signature for this panel"
                )
            if feature_cfg.trade_tape_windows:
                raise ValueError(
                    "saved model requires aggregate trade inputs unavailable in the candle panel"
                )
        rows = make_advanced_rows(
            filtered, feature_cfg, compute_backend=request.compute_backend
        )
    else:
        if signature is not None and signature != feature_signature(
            strategy.feature_windows[0],
            strategy.feature_windows[1],
            strategy.label_threshold,
            feature_version=strategy.feature_version,
            enabled_features=strategy.enabled_features,
        ):
            raise ValueError(
                "standard model feature signature must match the selected strategy"
            )
        rows = make_rows(
            filtered,
            strategy.feature_windows[0],
            strategy.feature_windows[1],
            lookahead=1,
            label_threshold=strategy.label_threshold,
            enabled_features=strategy.enabled_features,
            compute_backend=request.compute_backend,
        )
    effective_strategy = strategy
    if model is None:
        model = _zero_model(len(rows[0].features) if rows else 1)
    else:
        effective_strategy = apply_model_strategy_overrides(strategy, model)
    if rows and int(getattr(model, "feature_dim", 0)) != len(rows[0].features):
        raise ValueError(
            "model feature dimension "
            f"{getattr(model, 'feature_dim', 'unknown')} does not match panel rows "
            f"({len(rows[0].features)}). Use a model whose feature signature matches "
            "this panel request; objective runs need train-suite model_<objective>.json, "
            "while standard runs need train model artifacts with the same strategy features."
        )
    execution_profile = load_top_of_book_execution_profile(
        request.execution_db,
        symbol=request.symbol,
        market_type=request.market_type,
        strategy=effective_strategy,
        now_ms=started_ms,
    )
    result = run_backtest(
        rows,
        model,
        effective_strategy,
        starting_cash=starting_cash,
        market_type=request.market_type,
        symbol_profile=execution_profile.profile,
    )
    finished_ms = int(clock() * 1000)

    score = None
    accepts = None
    if objective is not None:
        score = objective.score(result)
        accepts = objective.accepts(result)
    data_coverage = describe_candle_coverage(
        symbol=request.symbol,
        market_type=request.market_type,
        interval=interval,
        available_candles=candles,
        used_candles=filtered,
        rows_used=len(rows),
        requested_start_ms=request.start_ms,
        requested_end_ms=request.end_ms,
        source_scope="json_file_loaded_candles",
    )

    base_filename = build_report_filename(request, ts_ms=finished_ms)
    filename = f"{Path(base_filename).stem}_{uuid4().hex}.json"
    report = BacktestReport(
        request=request,
        result=result,
        rows_used=len(rows),
        candles_used=len(filtered),
        started_at_ms=started_ms,
        finished_at_ms=finished_ms,
        model_loaded=loaded,
        model_path_resolved=resolved,
        objective_score=score,
        objective_accepts=accepts,
        execution_profile=execution_profile,
        data_coverage=data_coverage,
        tag=request.tag,
        filename=filename,
    )
    payload = json.dumps(
        report.asdict(), indent=2, sort_keys=True, default=str, allow_nan=False
    )
    write_bytes_atomic(report_dir / filename, payload.encode("utf-8"))
    return report


def estimated_candle_count(request: BacktestRequest) -> int:
    """Estimate the candle count for a backtest request.

    Args:
        request: Backtest interval, product and optional UTC millisecond bounds.

    Returns:
        The number of complete periods in the requested span, or zero for an
        open bound. Monthly estimates use a nominal 30-day cadence.

    Raises:
        ValueError: The bounded request uses an unsupported interval.
    """

    if request.start_ms is None or request.end_ms is None:
        return 0
    return estimate_candle_count(
        request.validated_interval(), request.start_ms, request.end_ms
    )
