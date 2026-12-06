"""Checksummed BTC-only Binance flow inventory for Polymarket research."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
import hashlib
from pathlib import Path

from .binance_archive import ArchiveListingItem, archive_file_url
from .json_contract import (
    _is_native_sha256,
    canonical_json_sha256 as _canonical_sha256,
    decode_strict_json,
)
from .spot_perpetual_corpus import (
    FrozenFlowArchive,
    FrozenFlowContract,
    FrozenFlowDay,
)


POLYMARKET_BTC_HISTORY_SCHEMA_VERSION = (
    "polymarket-btc-flow-history-inventory-v1"
)
POLYMARKET_BTC_HISTORY_RESEARCH_ROUND = 15
POLYMARKET_BTC_HISTORY_SYMBOLS = ("BTCUSDT",)
POLYMARKET_BTC_HISTORY_MARKET_TYPES = ("spot", "futures")
_MAX_INVENTORY_BYTES = 16 * 1024 * 1024
_MAX_HISTORY_DAYS = 16_384
_HISTORY_PURPOSE = "full_available_history_exogenous_flow_corpus"
_SELECTION_POLICY = (
    "Every complete UTC day in the frozen interval; no price, return, "
    "outcome, model score, or Polymarket target is consulted."
)
_BINANCE_BOUNDARY = (
    "Official public BTCUSDT spot and USD-M aggTrades archives are "
    "read-only exogenous features. No Binance credentials, account, "
    "orders, balances, positions, capital, PnL, risk state, or "
    "execution authority are present."
)


def _parse_day(value: object, *, name: str) -> date:
    if type(value) is not str:
        raise ValueError(f"{name} must be a native YYYY-MM-DD day")
    text = value
    try:
        parsed = date.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"{name} must be a valid YYYY-MM-DD day") from exc
    if parsed.isoformat() != text:
        raise ValueError(f"{name} must be a canonical YYYY-MM-DD day")
    return parsed


def _days(first: date, last: date) -> tuple[str, ...]:
    if last < first:
        raise ValueError("BTC history end day precedes start day")
    count = (last - first).days + 1
    if count > _MAX_HISTORY_DAYS:
        raise ValueError("BTC history interval exceeds the frozen day budget")
    return tuple((first + timedelta(days=index)).isoformat() for index in range(count))


def _utc_text(value: object, *, name: str) -> str:
    if type(value) is not str:
        raise ValueError(f"{name} must be native timestamp text")
    text = value.strip()
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{name} is not an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{name} lacks a timezone")
    return parsed.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _etag(value: object, *, name: str) -> str:
    if type(value) is not str:
        raise ValueError(f"{name} must be native text")
    text = value.strip().strip('"').lower()
    if (
        not text
        or len(text) > 256
        or any(ord(character) < 0x20 for character in text)
    ):
        raise ValueError(f"{name} is invalid")
    return text


def _normalized_archive(
    item: ArchiveListingItem,
    *,
    market_type: str,
) -> dict[str, object]:
    if type(item) is not ArchiveListingItem:
        raise ValueError("BTC history archive listing must be a native record")
    period = _parse_day(item.period, name="archive period").isoformat()
    expected_url = archive_file_url(
        symbol="BTCUSDT",
        interval="1s",
        period=period,
        market_type=market_type,
        cadence="daily",
        data_type="aggTrades",
    )
    if type(item.url) is not str or item.url != expected_url:
        raise ValueError("BTC history archive URL is not the official object")
    expected_bytes = item.size_bytes
    checksum_bytes = item.checksum_size_bytes
    if (
        type(expected_bytes) is not int
        or not 0 < expected_bytes < 2**63
        or type(checksum_bytes) is not int
        or not 0 < checksum_bytes <= 4096
    ):
        raise ValueError("BTC history archive size metadata is missing")
    return {
        "market_type": market_type,
        "symbol": "BTCUSDT",
        "period": period,
        "url": expected_url,
        "expected_bytes": expected_bytes,
        "last_modified": _utc_text(
            item.last_modified,
            name="archive last-modified",
        ),
        "etag": _etag(item.etag, name="archive ETag"),
        "checksum_expected_bytes": checksum_bytes,
        "checksum_last_modified": _utc_text(
            item.checksum_last_modified,
            name="checksum last-modified",
        ),
        "checksum_etag": _etag(item.checksum_etag, name="checksum ETag"),
    }


def _day_selection_sha256(period: str) -> str:
    """Bind the complete UTC-day selection to its fixed two-stream policy."""
    return _canonical_sha256(
        {
            "policy": "all_complete_utc_days",
            "period": period,
            "streams": [
                f"{market_type}:BTCUSDT"
                for market_type in POLYMARKET_BTC_HISTORY_MARKET_TYPES
            ],
        }
    )


def _history_storage_policy() -> dict[str, object]:
    return {
        "raw_archive_retained": False,
        "maximum_concurrent_archive_days": 1,
        "persisted_resolution": "one_second",
        "symbols": list(POLYMARKET_BTC_HISTORY_SYMBOLS),
        "market_types": list(POLYMARKET_BTC_HISTORY_MARKET_TYPES),
    }


def build_polymarket_btc_history_inventory(
    listings: Mapping[str, Sequence[ArchiveListingItem]],
    *,
    first_day: str,
    last_day: str,
    observed_at_utc: str,
) -> dict[str, object]:
    """Freeze every complete official BTC spot/perpetual day in one interval.

    Args:
        listings: Registered spot and futures native listing records.
        first_day: Inclusive canonical UTC range start.
        last_day: Inclusive canonical UTC range end.
        observed_at_utc: Native timezone-bearing listing observation timestamp.

    Returns:
        Complete target-blind inventory with ordered source contracts,
        exact counts and lowercase canonical artifact SHA-256.

    Raises:
        ValueError: Range, provider metadata, source coverage or population differs.
    """

    if not isinstance(listings, Mapping) or set(listings) != set(
        POLYMARKET_BTC_HISTORY_MARKET_TYPES
    ):
        raise ValueError("BTC history listings must contain spot and futures")
    first = _parse_day(first_day, name="first_day")
    last = _parse_day(last_day, name="last_day")
    periods = _days(first, last)
    created_at = _utc_text(observed_at_utc, name="observed_at_utc")
    by_market: dict[str, dict[str, dict[str, object]]] = {}
    for market_type in POLYMARKET_BTC_HISTORY_MARKET_TYPES:
        items = listings[market_type]
        if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
            raise ValueError("BTC history market listing must be a native sequence")
        selected = {}
        for item in items:
            archive = _normalized_archive(item, market_type=market_type)
            period = archive["period"]
            if not periods[0] <= period <= periods[-1]:
                continue
            if period in selected:
                raise ValueError(
                    f"BTC history {market_type} listing has duplicate days"
                )
            selected[period] = archive
        missing = tuple(period for period in periods if period not in selected)
        if missing:
            raise ValueError(
                f"BTC history {market_type} listing misses {len(missing)} days; "
                f"first={missing[0]}"
            )
        by_market[market_type] = selected

    days = []
    for period in periods:
        archives = [
            by_market[market_type][period]
            for market_type in POLYMARKET_BTC_HISTORY_MARKET_TYPES
        ]
        compressed_bytes = sum(int(item["expected_bytes"]) for item in archives)
        days.append(
            {
                "month": period[:7],
                "period": period,
                "selection_digest": _day_selection_sha256(period),
                "compressed_bytes": compressed_bytes,
                "archives": archives,
            }
        )
    artifact: dict[str, object] = {
        "schema_version": POLYMARKET_BTC_HISTORY_SCHEMA_VERSION,
        "created_at_utc": created_at,
        "research_round": POLYMARKET_BTC_HISTORY_RESEARCH_ROUND,
        "venue": "polymarket",
        "asset": "BTC",
        "market_variant": "fiveminute",
        "purpose": _HISTORY_PURPOSE,
        "selection_policy": _SELECTION_POLICY,
        "binance_boundary": _BINANCE_BOUNDARY,
        "storage_policy": _history_storage_policy(),
        "range": {
            "first_day": periods[0],
            "last_day": periods[-1],
            "day_count": len(periods),
        },
        "source_count": len(periods) * len(POLYMARKET_BTC_HISTORY_MARKET_TYPES),
        "selected_compressed_bytes": sum(
            int(day["compressed_bytes"]) for day in days
        ),
        "days": days,
        "training_authority": False,
        "trading_authority": False,
        "profitability_claim": False,
    }
    return {**artifact, "artifact_sha256": _canonical_sha256(artifact)}


def load_polymarket_btc_history_contract(
    path: str | Path,
) -> FrozenFlowContract:
    """Admit one exact bounded local BTC-only history inventory.

    Args:
        path: Retained native inventory JSON path, not a symlink.

    Returns:
        Frozen BTC-only corpus contract bound to both canonical payload and
        the exact decoded source file bytes.

    Raises:
        ValueError: File, strict JSON, schema, source identities or counts differ.
    """
    inventory_path = Path(path)
    if inventory_path.is_symlink():
        raise ValueError("BTC history inventory cannot be a symlink")
    try:
        with inventory_path.open("rb") as handle:
            raw = handle.read(_MAX_INVENTORY_BYTES + 1)
    except OSError as exc:
        raise ValueError("BTC history inventory is not readable") from exc
    if not raw or len(raw) > _MAX_INVENTORY_BYTES:
        raise ValueError("BTC history inventory size is invalid")
    try:
        value = decode_strict_json(raw.decode("utf-8", errors="strict"))
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise ValueError("BTC history inventory is not strict JSON") from exc
    if not isinstance(value, Mapping):
        raise ValueError("BTC history inventory is not an object")
    payload = dict(value)
    claimed = payload.pop("artifact_sha256", None)
    if not _is_native_sha256(claimed) or _canonical_sha256(payload) != claimed:
        raise ValueError("BTC history inventory integrity failed")
    storage = payload.get("storage_policy")
    interval = payload.get("range")
    raw_days = payload.get("days")
    if (
        set(payload)
        != {
            "schema_version",
            "created_at_utc",
            "research_round",
            "venue",
            "asset",
            "market_variant",
            "purpose",
            "selection_policy",
            "binance_boundary",
            "storage_policy",
            "range",
            "source_count",
            "selected_compressed_bytes",
            "days",
            "training_authority",
            "trading_authority",
            "profitability_claim",
        }
        or payload.get("schema_version") != POLYMARKET_BTC_HISTORY_SCHEMA_VERSION
        or type(payload.get("research_round")) is not int
        or payload["research_round"] != POLYMARKET_BTC_HISTORY_RESEARCH_ROUND
        or payload.get("venue") != "polymarket"
        or payload.get("asset") != "BTC"
        or payload.get("market_variant") != "fiveminute"
        or payload.get("purpose") != _HISTORY_PURPOSE
        or payload.get("selection_policy") != _SELECTION_POLICY
        or payload.get("binance_boundary") != _BINANCE_BOUNDARY
        or type(payload.get("created_at_utc")) is not str
        or _utc_text(payload["created_at_utc"], name="created_at_utc")
        != payload["created_at_utc"]
        or payload.get("training_authority") is not False
        or payload.get("trading_authority") is not False
        or payload.get("profitability_claim") is not False
        or not isinstance(storage, Mapping)
        or storage != _history_storage_policy()
        or storage.get("raw_archive_retained") is not False
        or type(storage.get("maximum_concurrent_archive_days")) is not int
        or not isinstance(interval, Mapping)
        or set(interval) != {"first_day", "last_day", "day_count"}
        or not isinstance(raw_days, list)
        or not 1 <= len(raw_days) <= _MAX_HISTORY_DAYS
        or type(interval.get("day_count")) is not int
        or interval["day_count"] != len(raw_days)
    ):
        raise ValueError("BTC history inventory contract differs")
    expected_periods = _days(
        _parse_day(interval.get("first_day"), name="range first day"),
        _parse_day(interval.get("last_day"), name="range last day"),
    )
    if interval["day_count"] != len(expected_periods):
        raise ValueError("BTC history range day count differs")
    days: list[FrozenFlowDay] = []
    for index, raw_day in enumerate(raw_days):
        if not isinstance(raw_day, Mapping) or set(raw_day) != {
            "month",
            "period",
            "selection_digest",
            "compressed_bytes",
            "archives",
        }:
            raise ValueError("BTC history day is not an object")
        period = raw_day.get("period")
        raw_archives = raw_day.get("archives")
        if (
            index >= len(expected_periods)
            or type(period) is not str
            or period != expected_periods[index]
            or raw_day.get("month") != period[:7]
            or not isinstance(raw_archives, list)
        ):
            raise ValueError("BTC history day chronology differs")
        archives = tuple(
            FrozenFlowArchive.from_mapping(archive)
            for archive in raw_archives
            if isinstance(archive, Mapping)
        )
        if (
            len(archives) != len(raw_archives)
            or tuple(archive.market_type for archive in archives)
            != POLYMARKET_BTC_HISTORY_MARKET_TYPES
        ):
            raise ValueError("BTC history archive entry is invalid")
        compressed = sum(archive.expected_bytes for archive in archives)
        if (
            type(raw_day.get("compressed_bytes")) is not int
            or raw_day["compressed_bytes"] != compressed
        ):
            raise ValueError("BTC history day compressed bytes differ")
        selection_digest = raw_day.get("selection_digest")
        if not _is_native_sha256(
            selection_digest
        ) or selection_digest != _day_selection_sha256(period):
            raise ValueError("BTC history day selection digest differs")
        days.append(
            FrozenFlowDay(
                month=period[:7],
                period=period,
                selection_digest=selection_digest,
                compressed_bytes=compressed,
                archives=archives,
            )
        )
    if len(days) != len(expected_periods):
        raise ValueError("BTC history day coverage differs")
    selected_bytes = sum(day.compressed_bytes for day in days)
    if (
        type(payload.get("source_count")) is not int
        or payload["source_count"]
        != len(days) * len(POLYMARKET_BTC_HISTORY_MARKET_TYPES)
        or type(payload.get("selected_compressed_bytes")) is not int
        or payload["selected_compressed_bytes"] != selected_bytes
    ):
        raise ValueError("BTC history inventory totals differ")
    return FrozenFlowContract(
        design_sha256=claimed,
        inventory_sha256=claimed,
        inventory_file_sha256=hashlib.sha256(raw).hexdigest(),
        selected_compressed_bytes=selected_bytes,
        days=tuple(days),
        symbols=POLYMARKET_BTC_HISTORY_SYMBOLS,
    )


__all__ = [
    "POLYMARKET_BTC_HISTORY_MARKET_TYPES",
    "POLYMARKET_BTC_HISTORY_RESEARCH_ROUND",
    "POLYMARKET_BTC_HISTORY_SCHEMA_VERSION",
    "POLYMARKET_BTC_HISTORY_SYMBOLS",
    "build_polymarket_btc_history_inventory",
    "load_polymarket_btc_history_contract",
]
