"""Market-data normalization shared by training, backtests, and live signals."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from numbers import Integral
from pathlib import Path

_MIN_MARKET_INTEGER = -(1 << 63)
_MAX_MARKET_INTEGER = (1 << 63) - 1


@dataclass(frozen=True)
class Candle:
    """An OHLCV interval with UTC millisecond bounds and native volume units."""

    open_time: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    close_time: int
    quote_volume: float = 0.0
    trade_count: int = 0
    taker_buy_base_volume: float = 0.0
    taker_buy_quote_volume: float = 0.0


def parse_market_integer(value: object, *, field: str = "market integer") -> int:
    """Read an exact integer compatible with SQLite storage.

    Args:
        value: Market-data field containing an integer or its numeric text.
        field: Field name used in validation errors.

    Returns:
        The signed 64-bit integer encoded by the field.

    Raises:
        ValueError: The field is malformed, fractional, or outside the storage range.
    """
    if isinstance(value, bool):
        raise ValueError(f"{field} must be numeric")
    token = value if type(value) is int else str(value).strip()
    try:
        numeric: int | Decimal = int(token)
    except ValueError:
        try:
            numeric = Decimal(token)
        except InvalidOperation as exc:
            raise ValueError(f"{field} must be numeric") from exc
        if not numeric.is_finite() or numeric != numeric.to_integral_value():
            raise ValueError(f"{field} must be a finite integer")
    if not _MIN_MARKET_INTEGER <= numeric <= _MAX_MARKET_INTEGER:
        raise ValueError(f"{field} exceeds the signed 64-bit storage range")
    return int(numeric)


def parse_market_amount(value: object) -> float:
    """Read a finite amount from a market-data record.

    Args:
        value: Recorded numeric value or numeric text.

    Returns:
        The amount as a finite float.

    Raises:
        ValueError: The field contains no finite numeric amount.
    """
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
        raise ValueError("market amounts must be numeric")
    try:
        amount = float(value)
    except OverflowError as exc:
        raise ValueError("market amounts must be finite") from exc
    if not math.isfinite(amount):
        raise ValueError("market amounts must be finite")
    return amount


def parse_aggregate_trade_amounts(
    price: object, quantity: object
) -> tuple[float, float]:
    """Read positive trade amounts with a representable quote notional.

    Args:
        price: Execution price in quote units per base unit.
        quantity: Executed size in base units.

    Returns:
        The finite execution price and quantity.

    Raises:
        ValueError: An amount or the resulting notional is invalid.
    """
    parsed_price = parse_market_amount(price)
    parsed_quantity = parse_market_amount(quantity)
    if (
        min(parsed_price, parsed_quantity) <= 0.0
        or not 0.0 < parsed_price * parsed_quantity < math.inf
    ):
        raise ValueError("aggregate trade amounts require a positive finite notional")
    return parsed_price, parsed_quantity


def parse_aggregate_trade_flag(value: object) -> bool:
    """Read an aggregate-trade boolean flag.

    Args:
        value: Boolean or its documented numeric or text spelling.

    Returns:
        The decoded flag. An empty marker decodes as false.

    Raises:
        ValueError: The flag has an unrecognized spelling.
    """
    if isinstance(value, bool):
        return value
    token = str(value).strip().lower()
    if token in {"true", "1", "yes"}:
        return True
    if token in {"false", "0", "no", ""}:
        return False
    raise ValueError("aggregate trade flag must be boolean")


def _decode_candle_object(
    pairs: list[tuple[str, object]],
) -> dict[str, object] | None:
    """Decode an ordered JSON object with unique field names.

    Args:
        pairs: Decoded field names and values in source order.

    Returns:
        The decoded object, or None when a field name appears twice.
    """
    fields = dict(pairs)
    return fields if len(fields) == len(pairs) else None


def load_candle_json(
    path: str | Path,
    *,
    require_volume: bool = False,
    reject_invalid_rows: bool = False,
) -> list[Candle]:
    """Load retained OHLCV records from a UTF-8 JSON candle list.

    Args:
        path: Local candle file in UTF-8 with an optional leading byte order mark.
        require_volume: Require the primary volume field on every row.
        reject_invalid_rows: Reject the entire input when a record is malformed
            instead of silently dropping it.

    Returns:
        Valid candles in file order. When strict row checking is disabled,
        rows with repeated field names or invalid candle fields are skipped.

    Raises:
        OSError: The file could not be read.
        ValueError: The file is malformed, its top-level value is not a list,
            or strict row checking finds at least one unusable candle.
    """
    document = Path(path).read_text(encoding="utf-8-sig")
    try:
        payload = json.loads(document, object_pairs_hook=_decode_candle_object)
    except RecursionError as exc:
        raise ValueError(
            f"Candle JSON nesting exceeds decoder limit in {path}"
        ) from exc
    if not isinstance(payload, list):
        raise ValueError(f"Expected candle list in JSON file: {path}")
    candles = parse_candle_rows(payload, require_volume=require_volume)
    if reject_invalid_rows and len(candles) != len(payload):
        invalid_count = len(payload) - len(candles)
        raise ValueError(
            f"Invalid candle rows in {path}: {invalid_count} of {len(payload)} records"
        )
    return candles


def parse_candle_rows(
    rows: Iterable[object], *, require_volume: bool = False
) -> list[Candle]:
    """Decode retained candle records while preserving their native fields.

    Args:
        rows: Records decoded from a local candle file.
        require_volume: Require the primary volume field on every row.

    Returns:
        Valid candles in file order. Malformed values and inconsistent
        candles are skipped. Omitted optional fields default to zero.
    """
    candles: list[Candle] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        try:
            volume = row["volume"] if require_volume else row.get("volume", 0.0)
            candle = Candle(
                open_time=parse_market_integer(
                    row["open_time"], field="candle open time"
                ),
                open=parse_market_amount(row["open"]),
                high=parse_market_amount(row["high"]),
                low=parse_market_amount(row["low"]),
                close=parse_market_amount(row["close"]),
                volume=parse_market_amount(volume),
                close_time=parse_market_integer(
                    row["close_time"], field="candle close time"
                ),
                quote_volume=parse_market_amount(row.get("quote_volume", 0.0)),
                trade_count=parse_market_integer(
                    row.get("trade_count", 0), field="candle trade count"
                ),
                taker_buy_base_volume=parse_market_amount(
                    row.get("taker_buy_base_volume", 0.0)
                ),
                taker_buy_quote_volume=parse_market_amount(
                    row.get("taker_buy_quote_volume", 0.0)
                ),
            )
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if _candle_values_are_consistent(candle):
            candles.append(candle)
    return candles


def _candle_values_are_consistent(candle: Candle) -> bool:
    """Check candle clocks, trade count, price bounds and volume signs.

    Args:
        candle: Candle whose numeric fields have passed type and range checks.

    Returns:
        True when clocks are ordered, prices fit the range and clocks,
        trade count and volumes are nonnegative.
    """
    volumes = (
        candle.volume,
        candle.quote_volume,
        candle.taker_buy_base_volume,
        candle.taker_buy_quote_volume,
    )
    return (
        0 <= candle.open_time <= candle.close_time
        and candle.trade_count >= 0
        and 0.0 < candle.low <= candle.open <= candle.high
        and candle.low <= candle.close <= candle.high
        and min(volumes) >= 0.0
    )


def candle_fields_are_valid(candle: Candle) -> bool:
    """Check the clock, prices, volumes and trade count of a candle.

    Args:
        candle: Candle proposed for market-data normalization.

    Returns:
        True when every stored field is valid for a retained candle.
    """
    open_time, close_time, trade_count = (
        candle.open_time,
        candle.close_time,
        candle.trade_count,
    )
    if not (
        type(open_time) is int and type(close_time) is int and type(trade_count) is int
    ):
        if any(
            isinstance(value, bool) or not isinstance(value, Integral)
            for value in (open_time, close_time, trade_count)
        ):
            return False
    if (
        open_time > _MAX_MARKET_INTEGER
        or close_time > _MAX_MARKET_INTEGER
        or trade_count > _MAX_MARKET_INTEGER
    ):
        return False
    prices = (candle.open, candle.high, candle.low, candle.close)
    volumes = (
        candle.volume,
        candle.quote_volume,
        candle.taker_buy_base_volume,
        candle.taker_buy_quote_volume,
    )
    try:
        values = prices + volumes
        if bool in map(type, values) or not all(map(math.isfinite, values)):
            return False
        return _candle_values_are_consistent(candle)
    except (TypeError, ValueError, OverflowError):
        return False


def deduplicate_candles(candles: Iterable[Candle]) -> list[Candle]:
    """Keep the last normalized candle for each open time.

    Args:
        candles: Candles with validated fields in their ingestion order.

    Returns:
        One candle per open time in ascending order.
    """
    candle_by_open = {int(candle.open_time): candle for candle in candles}
    return [candle_by_open[opened] for opened in sorted(candle_by_open)]


def clean_candles(
    candles: Iterable[Candle],
    *,
    now_ms: int | None = None,
    drop_unclosed: bool = True,
) -> list[Candle]:
    """Return sorted, deduplicated candles with valid market-data fields.

    Duplicate open times can appear when pages overlap or a live fetch includes
    a mutable in-progress kline. Keeping the last valid row for each open time
    mirrors exchange pagination while still making downstream feature rows
    deterministic.

    Args:
        candles: OHLCV records with UTC millisecond open and close times.
        now_ms: UTC milliseconds used to decide whether an interval is
            closed. None uses the current wall clock.
        drop_unclosed: Whether to discard intervals closing after now_ms.

    Returns:
        Valid candles in ascending open time. Duplicate intervals keep the
        last valid row and the input iterable is left unchanged.
    """

    if now_ms is None:
        now_ms = int(time.time() * 1000)

    return deduplicate_candles(
        candle
        for candle in candles
        if isinstance(candle, Candle)
        and candle_fields_are_valid(candle)
        and not (drop_unclosed and candle.close_time > now_ms)
    )


def candle_open_time(candle: object) -> int | None:
    """Read the exact open clock used for backward candle pagination.

    Args:
        candle: A candidate record from a candle page.

    Returns:
        The UTC millisecond open within the storage range, or None when
        the record cannot provide a valid cursor. Other fields may be invalid.
    """
    if not isinstance(candle, Candle):
        return None
    opened = candle.open_time
    if isinstance(opened, bool) or not isinstance(opened, Integral):
        return None
    return int(opened) if 0 <= opened <= _MAX_MARKET_INTEGER else None


def collect_closed_candles(
    fetch_page: Callable[[int, int | None], list[Candle]],
    *,
    batch_size: int,
    limit: int | None = None,
) -> list[Candle]:
    """Collect valid closed candles by paging backward through their opens.

    A valid open clock can advance a page even when the candle is still
    forming or other fields make it unsuitable for retention.

    Args:
        fetch_page: Returns a page for a row budget and an inclusive upper
            bound on candle opens. None requests the latest page.
        batch_size: Positive maximum page size supported by the client.
        limit: Maximum number of retained candles. None requests full history.

    Returns:
        Candles in ascending open time, with the last valid row for each open.
    """
    candles_by_open_time: dict[int, Candle] = {}
    cutoff_ms = int(time.time() * 1000)
    end_time = None
    while limit is None or len(candles_by_open_time) < limit:
        request_limit = batch_size
        if limit is not None:
            request_limit = min(batch_size, limit - len(candles_by_open_time))
        chunk = fetch_page(request_limit, end_time)
        if not chunk:
            break
        for candle in clean_candles(chunk, now_ms=cutoff_ms):
            candles_by_open_time[candle.open_time] = candle
        if len(chunk) < request_limit:
            break
        earliest_open = min(
            (
                opened
                for candle in chunk
                if (opened := candle_open_time(candle)) is not None
            ),
            default=0,
        )
        next_end_time = earliest_open - 1
        if next_end_time < 0 or (end_time is not None and next_end_time >= end_time):
            break
        end_time = next_end_time

    open_times = sorted(candles_by_open_time)
    if limit is not None:
        open_times = open_times[-limit:]
    return [candles_by_open_time[open_time] for open_time in open_times]
