"""Carry closed candle batches and the policy inputs derived from them."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields
from math import isfinite
from operator import attrgetter
from typing import TYPE_CHECKING

from .api import Candle
from .features import ModelRow
from .market_data import clean_candles
from .types import StrategyConfig

if TYPE_CHECKING:
    from .model import TrainedModel


MAX_CANDLES = 1500
FEATURE_REQUEST_BYTES = 1024 * 1024
FEATURE_REPLY_BYTES = 512 * 1024
_CANDLE_WIDTH = len(fields(Candle))
_MODEL_ROW_WIDTH = len(fields(ModelRow))
_candle_values = attrgetter(*(field.name for field in fields(Candle)))
_model_row_values = attrgetter(*(field.name for field in fields(ModelRow)))


@dataclass(frozen=True)
class MarketObservation:
    timestamp: int
    close: float
    volume: float


@dataclass(frozen=True)
class PreparedRows:
    market: tuple[MarketObservation | ModelRow, ...]
    latest: ModelRow | None


def feature_request(
    candles: Sequence[Candle], strategy: StrategyConfig, closed_before_ms: int
) -> dict[str, object]:
    if len(candles) > MAX_CANDLES:
        raise ValueError("CPU feature candle batch exceeds the venue limit")
    return {
        "candles": [_candle_values(candle) for candle in candles],
        "settings": (
            strategy.feature_windows,
            strategy.enabled_features,
            strategy.label_threshold,
        ),
        "closed_before_ms": closed_before_ms,
    }


def feature_reply(model: TrainedModel, request: dict) -> dict[str, object]:
    candles, settings, cutoff = (
        request.get("candles"),
        request.get("settings"),
        request.get("closed_before_ms"),
    )
    if not (
        isinstance(candles, list)
        and len(candles) <= MAX_CANDLES
        and all(isinstance(row, list) and len(row) == _CANDLE_WIDTH for row in candles)
        and isinstance(settings, list)
        and len(settings) == 3
        and type(cutoff) is int
        and cutoff >= 0
    ):
        raise ValueError("CPU feature request is invalid")
    from .cli import _live_rows_for_model

    windows, selected_features, label_threshold = settings
    strategy = StrategyConfig(
        feature_windows=windows,
        enabled_features=selected_features,
        label_threshold=label_threshold,
    )
    closed = clean_candles((Candle(*row) for row in candles), now_ms=cutoff)
    rows = _live_rows_for_model(closed, strategy, model, compute_backend="cpu")
    return {
        "latest": _model_row_values(rows[-1]) if rows else None,
        "earlier": [(row.timestamp, row.close, row.volume) for row in rows[:-1]],
    }


def decode_prepared_rows(
    result: dict, *, maximum_rows: int, closed_before_ms: int, feature_dim: int
) -> PreparedRows:
    if set(result) != {"latest", "earlier"}:
        raise ValueError("CPU feature worker returned invalid rows")
    latest, earlier = result.get("latest"), result.get("earlier")
    if latest is None and earlier == []:
        return PreparedRows((), None)
    if not (
        isinstance(latest, list)
        and len(latest) == _MODEL_ROW_WIDTH
        and isinstance(latest[2], list)
        and len(latest[2]) == feature_dim
        and all(type(value) in {int, float} and isfinite(value) for value in latest[2])
        and isinstance(earlier, list)
        and len(earlier) < maximum_rows
    ):
        raise ValueError("CPU feature worker returned invalid rows")
    complete = ModelRow(*latest[:2], tuple(latest[2]), *latest[3:])
    market: list[MarketObservation | ModelRow] = []
    previous_timestamp = -1
    for row in (*earlier, (complete.timestamp, complete.close, complete.volume)):
        if not (
            isinstance(row, (list, tuple))
            and len(row) == 3
            and type(row[0]) is int
            and previous_timestamp < row[0] <= closed_before_ms
            and type(row[1]) in {int, float}
            and isfinite(row[1])
            and row[1] > 0
            and type(row[2]) in {int, float}
            and isfinite(row[2])
            and row[2] >= 0
        ):
            raise ValueError(
                "CPU feature worker returned an invalid market observation"
            )
        previous_timestamp = row[0]
        market.append(MarketObservation(*row))
    market[-1] = complete
    return PreparedRows(tuple(market), complete)
