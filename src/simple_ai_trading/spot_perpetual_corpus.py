"""Frozen, checksummed spot/perpetual one-second research corpus."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from email.utils import parsedate_to_datetime
import hashlib
from pathlib import Path
import re
import time
from typing import Callable

import numpy as np
import requests

from .binance_archive import archive_file_url
from .json_contract import (
    _is_native_sha256,
    canonical_json_sha256 as _canonical_sha256,
    decode_strict_json,
)
from .microstructure_warehouse import (
    MicrostructureWarehouse,
    _download_verified_archive,
    _exclusive_operation_lock,
    create_archive_http_session,
)
from .spot_perpetual_flow import (
    FLOW_MARKET_TYPES,
    FLOW_SYMBOLS,
    SECONDS_PER_DAY,
    FlowDay,
    FlowSourceAudit,
    aggregate_trade_zip,
)


ROUND72_INVENTORY_SCHEMA = "round-072-spot-perpetual-inventory-v1"
ROUND72_DESIGN_SCHEMA = "round-072-spot-perpetual-price-discovery-design-v1"
ROUND72_FROZEN_DESIGN_SHA256 = (
    "505818f74cdd9484f66b1a504de821d4d366ec35c7d7bf978ffa15d613104812"
)
ROUND72_FROZEN_INVENTORY_SHA256 = (
    "e8c505132716c68ad753cbdd93b23094b778d9067c8a6c9381fad0e20cdd662c"
)
SPOT_PERPETUAL_CORPUS_SCHEMA = "spot-perpetual-flow-corpus-v1"
SPOT_PERPETUAL_RESEARCH_ROUND = 72
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_CHECKSUM_LINE_RE = re.compile(r"^([0-9a-fA-F]{64})\s+\*?([^\r\n]+)$")
_ProgressCallback = Callable[[str, int, int | None], None]


def validate_frozen_round72_certificate(
    certificate: Mapping[str, object],
    *,
    inventory_sha256: str,
) -> tuple[dict[str, object], str]:
    """Admit the exact frozen corpus certificate without coercive metadata.

    Args:
        certificate: Native persisted source population certificate.
        inventory_sha256: Expected frozen lowercase inventory identity.

    Returns:
        Verified independent certificate mapping and canonical SHA-256 digest.

    Raises:
        ValueError: Certificate identity, counts, dates or native fields differ.
    """
    if (
        not isinstance(certificate, Mapping)
        or not _is_native_sha256(inventory_sha256)
        or inventory_sha256 != ROUND72_FROZEN_INVENTORY_SHA256
    ):
        raise ValueError("Round 72 corpus certificate or inventory identity is invalid")
    value = dict(certificate)
    counts = {
        "research_round": 72,
        "day_count": 69,
        "source_count": 414,
        "symbol_count": 3,
        "flow_rows": 17_884_800,
        "compressed_bytes": 5_964_131_852,
    }
    if (
        value.get("schema_version") != "spot-perpetual-corpus-certificate-v1"
        or value.get("status") != "complete"
        or not _is_native_sha256(value.get("inventory_sha256"))
        or value.get("inventory_sha256") != inventory_sha256
        or any(
            type(value.get(name)) is not int or value[name] != expected
            for name, expected in counts.items()
        )
        or type(value.get("uncompressed_bytes")) is not int
        or not counts["compressed_bytes"] < value["uncompressed_bytes"] < 2**63
        or value.get("first_period") != "2020-10-19"
        or value.get("last_period") != "2026-06-22"
        or any(
            not _is_native_sha256(value.get(name))
            for name in ("manifest_fingerprint", "source_fingerprint")
        )
    ):
        raise ValueError("Round 72 corpus certificate is invalid")
    try:
        digest = _canonical_sha256(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("Round 72 corpus certificate is invalid") from exc
    return value, digest


def _read_object_bytes(path: Path, label: str) -> tuple[dict[str, object], bytes]:
    """Read and strictly decode one bounded immutable local contract snapshot.

    Args:
        path: Frozen local JSON contract path.
        label: Caller-specific validation diagnostic label.

    Returns:
        Parsed native JSON object and the exact same bytes for file identity.

    Raises:
        ValueError: File is unreadable, oversized, malformed or not a JSON object.
    """
    try:
        with path.open("rb") as handle:
            raw = handle.read(1_048_577)
        if len(raw) > 1_048_576:
            raise ValueError("contract document exceeds the frozen byte budget")
        value = decode_strict_json(raw.decode("utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError(f"{label} is not readable canonical JSON") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value, raw


def _read_object(path: Path, label: str) -> dict[str, object]:
    """Load a strict bounded local JSON object.

    Args:
        path: Frozen local JSON contract path.
        label: Caller-specific validation diagnostic label.

    Returns:
        Parsed native JSON object.

    Raises:
        ValueError: File is unreadable, malformed or oversized.
    """
    return _read_object_bytes(path, label)[0]


def _canonical_utc(value: object, label: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{label} is not an ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{label} is not an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{label} does not include a timezone")
    return parsed.astimezone(UTC).isoformat()


def _normalize_etag(value: object, label: str) -> str:
    if type(value) is not str:
        raise ValueError(f"{label} is invalid")
    text = value.strip().strip('"').lower()
    if not text or len(text) > 256 or any(ord(character) < 0x20 for character in text):
        raise ValueError(f"{label} is invalid")
    return text


def _require_sha256(value: object, label: str) -> str:
    if not _is_native_sha256(value):
        raise ValueError(f"{label} is not a lowercase SHA-256 digest")
    return value


def _month_sequence(first: str, last: str) -> tuple[str, ...]:
    try:
        start = date.fromisoformat(f"{first}-01")
        end = date.fromisoformat(f"{last}-01")
    except ValueError as exc:
        raise ValueError("Round 72 month bounds must use YYYY-MM") from exc
    if start > end:
        raise ValueError("Round 72 start month follows its end month")
    output: list[str] = []
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        output.append(f"{year:04d}-{month:02d}")
        month += 1
        if month == 13:
            year += 1
            month = 1
    return tuple(output)


@dataclass(frozen=True)
class FrozenFlowArchive:
    market_type: str
    symbol: str
    period: str
    url: str
    expected_bytes: int
    last_modified: str
    etag: str
    checksum_expected_bytes: int
    checksum_last_modified: str
    checksum_etag: str

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "FrozenFlowArchive":
        """Admit one exact native frozen archive and checksum object contract.

        Args:
            value: Complete registered archive metadata mapping.

        Returns:
            Immutable normalized official archive identity and object sizes.

        Raises:
            ValueError: Native fields, UTC metadata, sizes or official URL differ.
        """
        expected_fields = {
            "market_type",
            "symbol",
            "period",
            "url",
            "expected_bytes",
            "last_modified",
            "etag",
            "checksum_expected_bytes",
            "checksum_last_modified",
            "checksum_etag",
        }
        if not isinstance(value, Mapping) or set(value) != expected_fields:
            raise ValueError("Round 72 archive item fields differ from schema v1")
        if any(
            type(value[name]) is not str
            for name in (
                "market_type",
                "symbol",
                "period",
                "url",
                "last_modified",
                "etag",
                "checksum_last_modified",
                "checksum_etag",
            )
        ):
            raise ValueError("Round 72 archive native text fields are invalid")
        market_type = value["market_type"]
        symbol = value["symbol"]
        period = value["period"]
        if market_type not in FLOW_MARKET_TYPES or symbol not in FLOW_SYMBOLS:
            raise ValueError("Round 72 archive has an unsupported stream")
        try:
            parsed_period = date.fromisoformat(period)
        except ValueError as exc:
            raise ValueError("Round 72 archive period is invalid") from exc
        if parsed_period.isoformat() != period:
            raise ValueError("Round 72 archive period is not canonical")
        expected_url = archive_file_url(
            symbol=symbol,
            interval="1s",
            period=period,
            market_type=market_type,
            cadence="daily",
            data_type="aggTrades",
        )
        if value["url"] != expected_url:
            raise ValueError("Round 72 archive URL is not the exact official object")
        expected_bytes = value["expected_bytes"]
        checksum_expected_bytes = value["checksum_expected_bytes"]
        if (
            type(expected_bytes) is not int
            or not 0 < expected_bytes < 2**63
            or type(checksum_expected_bytes) is not int
            or not 0 < checksum_expected_bytes <= 4_096
        ):
            raise ValueError("Round 72 archive native object sizes are invalid")
        return cls(
            market_type=market_type,
            symbol=symbol,
            period=period,
            url=expected_url,
            expected_bytes=expected_bytes,
            last_modified=_canonical_utc(value["last_modified"], "archive last-modified"),
            etag=_normalize_etag(value["etag"], "archive ETag"),
            checksum_expected_bytes=checksum_expected_bytes,
            checksum_last_modified=_canonical_utc(
                value["checksum_last_modified"], "checksum last-modified"
            ),
            checksum_etag=_normalize_etag(value["checksum_etag"], "checksum ETag"),
        )

    @property
    def source_key(self) -> str:
        """Identify the registered archive stream.

        Returns:
            Market type and symbol joined by a colon.
        """
        return f"{self.market_type}:{self.symbol}"

    @property
    def contract_sha256(self) -> str:
        """Fingerprint the complete retained archive contract.

        Returns:
            Lowercase canonical metadata SHA-256.
        """
        return _canonical_sha256(asdict(self))


@dataclass(frozen=True)
class FrozenFlowDay:
    month: str
    period: str
    selection_digest: str
    compressed_bytes: int
    archives: tuple[FrozenFlowArchive, ...]

    def contract_sha256(self, inventory_sha256: str) -> str:
        """Bind the ordered selected source day to its inventory.

        Args:
            inventory_sha256: Exact retained source inventory identity.

        Returns:
            Lowercase canonical selected-day SHA-256.
        """
        return _canonical_sha256(
            {
                "contract": SPOT_PERPETUAL_CORPUS_SCHEMA,
                "inventory_sha256": inventory_sha256,
                "month": self.month,
                "period": self.period,
                "sources": [asdict(value) for value in self.archives],
            }
        )


def _validated_symbols(symbols: Sequence[str]) -> tuple[str, ...]:
    """Admit native unique sorted registered symbol identifiers."""
    if not isinstance(symbols, Sequence) or isinstance(symbols, (str, bytes)):
        raise ValueError("frozen flow contract symbols are invalid")
    values = tuple(symbols)
    if (
        not values
        or any(
            type(symbol) is not str or symbol not in FLOW_SYMBOLS for symbol in values
        )
        or tuple(sorted(set(values))) != values
    ):
        raise ValueError("frozen flow contract symbols are invalid")
    return values


def _validate_frozen_day(day: FrozenFlowDay, symbols: tuple[str, ...]) -> None:
    """Admit one complete generic registered source-day contract."""
    if (
        type(day) is not FrozenFlowDay
        or type(day.period) is not str
        or type(day.month) is not str
        or not _is_native_sha256(day.selection_digest)
        or type(day.compressed_bytes) is not int
        or not 0 < day.compressed_bytes < 2**63
        or type(day.archives) is not tuple
        or any(type(archive) is not FrozenFlowArchive for archive in day.archives)
    ):
        raise ValueError("frozen flow day identity is invalid")
    try:
        canonical_period = date.fromisoformat(day.period).isoformat()
    except ValueError as exc:
        raise ValueError("frozen flow day period is invalid") from exc
    if canonical_period != day.period or day.month != day.period[:7]:
        raise ValueError("frozen flow day period is invalid")
    expected_streams = {
        (market_type, symbol) for market_type in FLOW_MARKET_TYPES for symbol in symbols
    }
    for archive in day.archives:
        if (
            archive != FrozenFlowArchive.from_mapping(asdict(archive))
            or archive.period != day.period
        ):
            raise ValueError("frozen flow archive differs from selected day")
    if (
        len(day.archives) != len(expected_streams)
        or {(archive.market_type, archive.symbol) for archive in day.archives}
        != expected_streams
        or sum(archive.expected_bytes for archive in day.archives)
        != day.compressed_bytes
    ):
        raise ValueError("frozen flow day streams or byte totals differ")


@dataclass(frozen=True)
class FrozenFlowContract:
    design_sha256: str
    inventory_sha256: str
    inventory_file_sha256: str
    selected_compressed_bytes: int
    days: tuple[FrozenFlowDay, ...]
    symbols: tuple[str, ...] = FLOW_SYMBOLS

    def __post_init__(self) -> None:
        symbols = _validated_symbols(self.symbols)
        if (
            any(
                not _is_native_sha256(value)
                for value in (
                    self.design_sha256,
                    self.inventory_sha256,
                    self.inventory_file_sha256,
                )
            )
            or type(self.days) is not tuple
            or not self.days
            or type(self.selected_compressed_bytes) is not int
            or not 0 < self.selected_compressed_bytes < 2**63
        ):
            raise ValueError("frozen flow contract identity or totals are invalid")
        previous = ""
        for day in self.days:
            _validate_frozen_day(day, symbols)
            if day.period <= previous:
                raise ValueError(
                    "frozen flow contract days are not strictly chronological"
                )
            previous = day.period
        if (
            sum(day.compressed_bytes for day in self.days)
            != self.selected_compressed_bytes
        ):
            raise ValueError("frozen flow contract compressed byte totals differ")
        object.__setattr__(self, "symbols", symbols)

    @property
    def expected_files(self) -> int:
        """Count the registered selected archive objects.

        Returns:
            Total archive count across all selected UTC source days.
        """
        return sum(len(day.archives) for day in self.days)

    @property
    def expected_rows(self) -> int:
        """Count the complete retained one-second symbol grid.

        Returns:
            Expected derived observation rows across selected UTC days and symbols.
        """
        return len(self.days) * len(self.symbols) * SECONDS_PER_DAY


@dataclass(frozen=True)
class VerifiedFlowSource:
    archive: FrozenFlowArchive
    expected_sha256: str
    source_sha256: str
    compressed_bytes: int
    flow: FlowDay


@dataclass(frozen=True)
class FlowDayIngestResult:
    day_id: str
    period: str
    status: str
    source_count: int
    flow_rows: int
    compressed_bytes: int
    uncompressed_bytes: int
    combined_flow_sha256: str


def load_frozen_round72_contract(
    design_path: str | Path,
    inventory_path: str | Path,
) -> FrozenFlowContract:
    """Load and cryptographically bind the original frozen source selection.

    Args:
        design_path: Original static design JSON contract.
        inventory_path: Exact original static source inventory JSON.

    Returns:
        Immutable ordered selected days and registered stream/count identities.

    Raises:
        ValueError: JSON, native fields, calendar, source or original hash differs.
    """

    design_file = Path(design_path)
    inventory_file = Path(inventory_path)
    design = _read_object(design_file, "Round 72 design")
    inventory, inventory_bytes = _read_object_bytes(
        inventory_file, "Round 72 inventory"
    )

    canonical_design = dict(design)
    design_sha256 = _require_sha256(
        canonical_design.pop("design_sha256", ""), "Round 72 design hash"
    )
    canonical_inventory = dict(inventory)
    inventory_sha256 = _require_sha256(
        canonical_inventory.pop("inventory_sha256", ""), "Round 72 inventory hash"
    )
    inventory_file_sha256 = hashlib.sha256(inventory_bytes).hexdigest()
    if design_sha256 != _canonical_sha256(canonical_design):
        raise ValueError("Round 72 design canonical hash differs")
    if inventory_sha256 != _canonical_sha256(canonical_inventory):
        raise ValueError("Round 72 inventory canonical hash differs")
    source = design.get("source_contract")
    governance = design.get("governance")
    if (
        type(design.get("round")) is not int
        or design.get("round") != SPOT_PERPETUAL_RESEARCH_ROUND
        or design.get("schema_version") != ROUND72_DESIGN_SCHEMA
        or type(inventory.get("round")) is not int
        or inventory.get("round") != SPOT_PERPETUAL_RESEARCH_ROUND
        or inventory.get("schema_version") != ROUND72_INVENTORY_SCHEMA
        or inventory.get("status") != "complete"
        or not isinstance(source, Mapping)
        or not isinstance(governance, Mapping)
        or source.get("inventory_canonical_sha256") != inventory_sha256
        or source.get("inventory_file_sha256") != inventory_file_sha256
        or source.get("data_type") != "aggTrades"
        or source.get("market_types") != list(FLOW_MARKET_TYPES)
        or source.get("symbols") != list(FLOW_SYMBOLS)
        or source.get("raw_aggregate_trades_retained") is not False
        or source.get("derived_one_second_rows_retained") is not True
        or governance.get("profitability_claim_permitted") is not False
        or governance.get("trading_authority_permitted") is not False
    ):
        raise ValueError("Round 72 design and inventory contract is inconsistent")
    if (
        inventory.get("price_or_return_data_used_for_selection") is not False
        or inventory.get("profitability_claim") is not False
        or inventory.get("trading_authority") is not False
        or inventory.get("market_types") != list(FLOW_MARKET_TYPES)
        or inventory.get("symbols") != list(FLOW_SYMBOLS)
        or inventory.get("data_type") != "aggTrades"
    ):
        raise ValueError("Round 72 inventory governance fields are invalid")

    if (
        inventory.get("start_month") != "2020-10"
        or inventory.get("end_month") != "2026-06"
    ):
        raise ValueError("Round 72 frozen calendar bounds differ")
    months = _month_sequence(inventory["start_month"], inventory["end_month"])
    selected = inventory.get("selected_months")
    if not isinstance(selected, list) or len(selected) != len(months):
        raise ValueError("Round 72 selected-month cardinality differs")
    seed = inventory.get("selection_seed")
    if type(seed) is not str or not seed or not seed.isascii():
        raise ValueError("Round 72 native selection seed is invalid")
    expected_streams = {
        (market_type, symbol)
        for market_type in FLOW_MARKET_TYPES
        for symbol in FLOW_SYMBOLS
    }
    days: list[FrozenFlowDay] = []
    seen_urls: set[str] = set()
    for expected_month, raw_day in zip(months, selected, strict=True):
        if not isinstance(raw_day, Mapping):
            raise ValueError("Round 72 selected-month entry is not an object")
        if set(raw_day) != {
            "month",
            "selected_day",
            "selection_digest",
            "compressed_bytes",
            "files",
        }:
            raise ValueError("Round 72 selected-month fields differ from schema v1")
        month = raw_day["month"]
        period = raw_day["selected_day"]
        selection_digest = raw_day["selection_digest"]
        raw_archives = raw_day["files"]
        compressed_bytes = raw_day["compressed_bytes"]
        if (
            type(month) is not str
            or type(period) is not str
            or not _is_native_sha256(selection_digest)
            or type(compressed_bytes) is not int
            or not 0 < compressed_bytes < 2**63
        ):
            raise ValueError("Round 72 selected-day native metadata differs")
        if month != expected_month or not period.startswith(f"{month}-"):
            raise ValueError("Round 72 selected day is outside its ordered month")
        expected_digest = hashlib.sha256(
            f"{seed}\x00{month}\x00{period}".encode("ascii")
        ).hexdigest()
        if selection_digest != expected_digest or not isinstance(raw_archives, list):
            raise ValueError("Round 72 hash-based day selection differs")
        if any(not isinstance(value, Mapping) for value in raw_archives):
            raise ValueError("Round 72 archive item is not an object")
        archives = tuple(
            sorted(
                (FrozenFlowArchive.from_mapping(value) for value in raw_archives),
                key=lambda value: (FLOW_MARKET_TYPES.index(value.market_type), value.symbol),
            )
        )
        if (
            len(archives) != len(expected_streams)
            or {(value.market_type, value.symbol) for value in archives} != expected_streams
            or {value.period for value in archives} != {period}
            or any(value.url in seen_urls for value in archives)
        ):
            raise ValueError("Round 72 selected day does not contain six unique streams")
        seen_urls.update(value.url for value in archives)
        if compressed_bytes != sum(value.expected_bytes for value in archives):
            raise ValueError("Round 72 selected-day compressed-byte total differs")
        days.append(
            FrozenFlowDay(
                month=month,
                period=period,
                selection_digest=selection_digest,
                compressed_bytes=compressed_bytes,
                archives=archives,
            )
        )

    selected_bytes = sum(value.compressed_bytes for value in days)
    selected_files = sum(len(value.archives) for value in days)
    totals = {
        "complete_months": len(days),
        "selected_files": selected_files,
        "selected_compressed_bytes": selected_bytes,
    }
    if (
        any(
            type(record.get(name)) is not int or record[name] != expected
            for record in (inventory, source)
            for name, expected in totals.items()
        )
        or type(inventory.get("excluded_month_count")) is not int
        or inventory["excluded_month_count"] != 0
        or inventory.get("excluded_months") != []
        or len(days) != 69
        or selected_files != 414
        or selected_bytes != 5_964_131_852
    ):
        raise ValueError("Round 72 frozen source totals differ")
    if (
        design_sha256 != ROUND72_FROZEN_DESIGN_SHA256
        or inventory_sha256 != ROUND72_FROZEN_INVENTORY_SHA256
    ):
        raise ValueError(
            "Round 72 source identities differ from the original frozen selection"
        )
    return FrozenFlowContract(
        design_sha256=design_sha256,
        inventory_sha256=inventory_sha256,
        inventory_file_sha256=inventory_file_sha256,
        selected_compressed_bytes=selected_bytes,
        days=tuple(days),
    )


def _http_last_modified(value: str) -> str:
    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("archive response Last-Modified header is invalid") from exc
    if parsed.tzinfo is None:
        raise ValueError("archive response Last-Modified header lacks a timezone")
    return parsed.astimezone(UTC).isoformat()


def _fetch_verified_checksum(
    session: requests.Session,
    archive: FrozenFlowArchive,
    *,
    timeout_seconds: float,
) -> str:
    response = session.get(
        f"{archive.url}.CHECKSUM",
        timeout=max(1.0, float(timeout_seconds)),
    )
    response.raise_for_status()
    content = bytes(response.content)
    if len(content) != archive.checksum_expected_bytes or len(content) > 4_096:
        raise ValueError("checksum object size differs from frozen inventory")
    if _normalize_etag(response.headers.get("ETag"), "checksum response ETag") != archive.checksum_etag:
        raise ValueError("checksum object ETag differs from frozen inventory")
    if _http_last_modified(response.headers.get("Last-Modified", "")) != archive.checksum_last_modified:
        raise ValueError("checksum object Last-Modified differs from frozen inventory")
    try:
        line = content.decode("ascii").strip()
    except UnicodeDecodeError as exc:
        raise ValueError("checksum object is not ASCII") from exc
    match = _CHECKSUM_LINE_RE.fullmatch(line)
    if match is None or match.group(2) != Path(archive.url).name:
        raise ValueError("checksum object does not bind the requested archive filename")
    return match.group(1).lower()


_SOURCE_MANIFEST_COLUMNS = """
    day_id, source_contract_sha256, market_type, symbol, period, url,
    expected_bytes, compressed_bytes, uncompressed_bytes, last_modified, etag,
    checksum_expected_bytes, checksum_last_modified, checksum_etag,
    expected_sha256, source_sha256, flow_sha256, raw_archive_retained,
    source_rows, aggregate_trade_count, constituent_trade_count,
    first_aggregate_trade_id, last_aggregate_trade_id, aggregate_trade_id_gaps,
    constituent_trade_id_gaps, first_trade_time_ms, last_trade_time_ms,
    best_match_false_count, header_present, member_name
"""


def _validate_source_manifest(
    day: FrozenFlowDay,
    rows: Sequence[tuple],
    *,
    expected_combined_sha256: str,
    expected_totals: tuple[int, int, int, int],
) -> None:
    """Validate complete retained source identities and their day aggregates."""
    expected = {archive.source_key: archive for archive in day.archives}
    if len(rows) != len(expected) or {f"{row[2]}:{row[3]}" for row in rows} != set(
        expected
    ):
        raise ValueError(f"{day.period} source-manifest cardinality differs")
    combined = []
    totals = [0, 0, 0, 0]
    for row in rows:
        key = f"{row[2]}:{row[3]}"
        archive = expected[key]
        if (
            row[1] != archive.contract_sha256
            or row[4] != archive.period
            or row[5] != archive.url
            or row[6] != archive.expected_bytes
            or row[7] != archive.expected_bytes
            or row[9] != archive.last_modified
            or row[10] != archive.etag
            or row[11] != archive.checksum_expected_bytes
            or row[12] != archive.checksum_last_modified
            or row[13] != archive.checksum_etag
            or not _is_native_sha256(row[14])
            or row[14] != row[15]
            or not _is_native_sha256(row[16])
            or row[17] is not False
            or any(
                type(row[index]) is not int or not 0 < row[index] < 2**63
                for index in (8, 18, 19, 20)
            )
            or row[18] != row[19]
            or row[20] < row[19]
        ):
            raise ValueError(f"{day.period} source-manifest identity differs")
        combined.append(
            {
                "expected_sha256": row[14],
                "flow_sha256": row[16],
                "source_contract_sha256": row[1],
                "source_key": key,
                "source_sha256": row[15],
            }
        )
        for index, value in enumerate((row[8], row[18], row[19], row[20])):
            totals[index] += value
    if (
        _canonical_sha256(sorted(combined, key=lambda value: value["source_key"]))
        != expected_combined_sha256
    ):
        raise ValueError(f"{day.period} combined source-manifest fingerprint differs")
    if tuple(totals) != expected_totals:
        raise ValueError(f"{day.period} source-manifest totals differ")


def _invalid_flow_sql(prefix: str) -> str:
    """Build a fixed schema predicate for one registered physical stream."""
    fields = (
        "base_volume",
        "quote_volume",
        "aggressive_buy_quote",
        "aggressive_sell_quote",
        "maximum_aggregate_quote",
        "squared_aggregate_quote_sum",
    )
    numeric = " OR ".join(
        f"{prefix}_{name} IS NULL OR NOT isfinite({prefix}_{name}) OR {prefix}_{name} < 0"
        for name in fields
    )
    zero = " OR ".join(f"{prefix}_{name} != 0" for name in fields)
    prices = " OR ".join(
        f"{prefix}_{name} IS NULL OR NOT isfinite({prefix}_{name}) OR {prefix}_{name} <= 0"
        for name in ("open", "high", "low", "close")
    )
    return f"""(
        {numeric}
        OR {prefix}_aggregate_count IS NULL
        OR {prefix}_constituent_trade_count IS NULL
        OR {prefix}_last_trade_age_seconds IS NULL
        OR {prefix}_constituent_trade_count < {prefix}_aggregate_count
        OR abs({prefix}_aggressive_buy_quote + {prefix}_aggressive_sell_quote
               - {prefix}_quote_volume) > greatest(1e-8, {prefix}_quote_volume * 1e-10)
        OR ({prefix}_aggregate_count > 0 AND (
            {prices}
            OR {prefix}_high < greatest({prefix}_open, {prefix}_close)
            OR {prefix}_low > least({prefix}_open, {prefix}_close)
            OR {prefix}_last_trade_age_seconds != 0))
        OR ({prefix}_aggregate_count = 0 AND (
            {zero} OR {prefix}_constituent_trade_count != 0
            OR {prefix}_last_trade_age_seconds = 0
            OR {prefix}_open IS DISTINCT FROM {prefix}_close
            OR {prefix}_high IS DISTINCT FROM {prefix}_close
            OR {prefix}_low IS DISTINCT FROM {prefix}_close
            OR ({prefix}_close IS NULL AND {prefix}_last_trade_age_seconds != 4294967295)
            OR ({prefix}_close IS NOT NULL AND (
                NOT isfinite({prefix}_close) OR {prefix}_close <= 0
                OR {prefix}_last_trade_age_seconds = 4294967295))))
    )"""


_PHYSICAL_SUMMARY_SQL = f"""
    count(*)::UBIGINT, count(DISTINCT second_ms)::UBIGINT,
    min(second_ms), max(second_ms),
    count(*) FILTER (WHERE second_ms % 1000 != 0)::UBIGINT,
    count(*) FILTER (
        WHERE {_invalid_flow_sql("spot")} OR {_invalid_flow_sql("perpetual")}
    )::UBIGINT,
    sum(spot_aggregate_count), sum(spot_constituent_trade_count),
    sum(perpetual_aggregate_count), sum(perpetual_constituent_trade_count)
"""


def _physical_partition_valid(
    row: tuple,
    *,
    start_ms: int,
    source_counts: tuple[int, int, int, int],
) -> bool:
    """Compare one physical grid and both stream counts to retained source audit."""
    return row == (
        SECONDS_PER_DAY,
        SECONDS_PER_DAY,
        start_ms,
        start_ms + (SECONDS_PER_DAY - 1) * 1_000,
        0,
        0,
        *source_counts,
    )


def _source_counts_by_symbol(
    rows: Sequence[tuple],
) -> dict[str, tuple[int, int, int, int]]:
    """Project the already admitted source counts in physical column order."""
    counts = {(row[2], row[3]): (row[19], row[20]) for row in rows}
    return {
        symbol: (*counts["spot", symbol], *counts["futures", symbol])
        for symbol in sorted({row[3] for row in rows})
    }


_FLOW_FACT_FIELDS = (
    "open",
    "high",
    "low",
    "close",
    "base_volume",
    "quote_volume",
    "aggressive_buy_quote",
    "aggressive_sell_quote",
    "aggregate_count",
    "constituent_trade_count",
    "maximum_aggregate_quote",
    "squared_aggregate_quote_sum",
    "last_trade_age_seconds",
)


def _verify_retained_flow(
    day: FrozenFlowDay, row: tuple, arrays: Mapping[str, np.ndarray]
) -> None:
    """Verify one native stream against its complete retained source audit."""
    audit = FlowSourceAudit(
        source_rows=row[18],
        aggregate_trade_count=row[19],
        constituent_trade_count=row[20],
        first_aggregate_trade_id=row[21],
        last_aggregate_trade_id=row[22],
        aggregate_trade_id_gaps=row[23],
        constituent_trade_id_gaps=row[24],
        first_trade_time_ms=row[25],
        last_trade_time_ms=row[26],
        best_match_false_count=row[27],
        header_present=row[28],
        member_name=row[29],
        member_uncompressed_bytes=row[8],
    )
    flow = FlowDay(
        symbol=row[3],
        market_type=row[2],
        period=day.period,
        audit=audit,
        flow_sha256=row[16],
        **arrays,
    )
    try:
        flow.validate()
    except ValueError as exc:
        raise ValueError(
            f"{day.period} {row[2]}:{row[3]} retained fact fingerprint or population differs"
        ) from exc


def _verify_retained_flow_fingerprints(
    conn,
    day: FrozenFlowDay,
    day_id: str,
    source_rows: Sequence[tuple],
) -> None:
    """Reconstruct the exact original stream fingerprints one symbol at a time."""
    by_key = {(row[2], row[3]): row for row in source_rows}
    columns = (
        "second_ms",
        *(
            f"{prefix}_{field}"
            for prefix in ("spot", "perpetual")
            for field in _FLOW_FACT_FIELDS
        ),
    )
    for symbol in sorted({row[3] for row in source_rows}):
        result = conn.execute(
            f"SELECT {','.join(columns)} FROM spot_perpetual_flow_1s "
            "WHERE day_id = ? AND symbol = ? ORDER BY second_ms",
            [day_id, symbol],
        ).fetchnumpy()
        if set(result) != set(columns) or any(
            not isinstance(value, np.ndarray) or value.shape != (SECONDS_PER_DAY,)
            for value in result.values()
        ):
            raise ValueError(
                f"{day.period} {symbol} retained fact fingerprint population differs"
            )
        for market_type, prefix in (("spot", "spot"), ("futures", "perpetual")):
            row = by_key[market_type, symbol]
            arrays = {}
            for field in ("second_ms", *_FLOW_FACT_FIELDS):
                value = result[field if field == "second_ms" else f"{prefix}_{field}"]
                if np.ma.is_masked(value):
                    if field not in ("open", "high", "low", "close"):
                        raise ValueError(
                            f"{day.period} {symbol} retained fact fingerprint contains missing values"
                        )
                    value = value.filled(np.nan)
                arrays[field] = np.asarray(value)
            _verify_retained_flow(day, row, arrays)



class SpotPerpetualCorpusStore:
    """Atomic one-writer storage for verified spot/perpetual flow days."""

    def __init__(
        self,
        path: str | Path = "data/microstructure.duckdb",
        *,
        cache_root: str | Path = "data/archive-cache",
        memory_limit: str = "8GB",
        threads: int = 8,
        read_only: bool = False,
        symbols: Sequence[str] = FLOW_SYMBOLS,
        research_round: int = SPOT_PERPETUAL_RESEARCH_ROUND,
    ) -> None:
        normalized_symbols = _validated_symbols(symbols)
        if type(research_round) is not int or not 1 <= research_round <= 1_000_000:
            raise ValueError("spot/perpetual corpus research round is invalid")
        if type(threads) is not int or not 1 <= threads <= 32:
            raise ValueError(
                "spot/perpetual corpus threads must be a native integer in 1..32"
            )
        if type(read_only) is not bool:
            raise ValueError("spot/perpetual corpus read_only must be a native boolean")
        if type(memory_limit) is not str or not re.fullmatch(
            r"[1-9][0-9]*(?:MB|GB)", memory_limit.strip(), re.IGNORECASE
        ):
            raise ValueError("spot/perpetual corpus memory limit is invalid")
        self._warehouse = MicrostructureWarehouse(
            path,
            cache_root=cache_root,
            memory_limit=memory_limit.strip().upper(),
            threads=threads,
            read_only=read_only,
        )
        self.read_only = read_only
        self.symbols = normalized_symbols
        self.research_round = research_round
        self._schema_ready = False

    @property
    def path(self) -> Path:
        """Identify the configured warehouse file.

        Returns:
            Local warehouse path.
        """
        return self._warehouse.path

    @property
    def cache_root(self) -> Path:
        """Identify the configured archive cache scope.

        Returns:
            Local cache root path.
        """
        return self._warehouse.cache_root

    def connect(self):
        """Open or reuse the owned corpus warehouse connection.

        Returns:
            Owned DuckDB connection with verified or initialized corpus schema.

        Raises:
            ValueError: A read-only warehouse lacks the registered schema.
        """
        conn = self._warehouse.connect()
        if not self._schema_ready:
            if self.read_only:
                required = {
                    "spot_perpetual_flow_day_manifest",
                    "spot_perpetual_flow_source_manifest",
                    "spot_perpetual_flow_1s",
                }
                observed = {
                    str(row[0])
                    for row in conn.execute("SHOW TABLES").fetchall()
                }
                if not required.issubset(observed):
                    raise ValueError("read-only spot/perpetual corpus schema is missing")
            else:
                self._init_schema()
            self._schema_ready = True
        return conn

    def close(self) -> None:
        """Close the owned connection and reset its local schema admission."""
        self._warehouse.close()
        self._schema_ready = False

    def __enter__(self) -> "SpotPerpetualCorpusStore":
        self.connect()
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    def _init_schema(self) -> None:
        conn = self._warehouse.connect()
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS spot_perpetual_flow_day_manifest (
                day_id VARCHAR PRIMARY KEY,
                schema_version VARCHAR NOT NULL,
                research_round UINTEGER NOT NULL,
                period VARCHAR NOT NULL,
                selected_month VARCHAR NOT NULL,
                inventory_sha256 VARCHAR NOT NULL,
                source_contract_sha256 VARCHAR NOT NULL,
                combined_flow_sha256 VARCHAR NOT NULL,
                source_count UINTEGER NOT NULL,
                symbol_count UINTEGER NOT NULL,
                seconds_per_symbol UINTEGER NOT NULL,
                flow_rows UBIGINT NOT NULL,
                expected_compressed_bytes UBIGINT NOT NULL,
                compressed_bytes UBIGINT NOT NULL,
                uncompressed_bytes UBIGINT NOT NULL,
                source_rows UBIGINT NOT NULL,
                aggregate_trade_count UBIGINT NOT NULL,
                constituent_trade_count UBIGINT NOT NULL,
                first_second_ms BIGINT NOT NULL,
                last_second_ms BIGINT NOT NULL,
                status VARCHAR NOT NULL,
                is_current BOOLEAN NOT NULL,
                ingested_at_ms BIGINT NOT NULL,
                error VARCHAR NOT NULL
            );

            CREATE TABLE IF NOT EXISTS spot_perpetual_flow_source_manifest (
                day_id VARCHAR NOT NULL,
                source_contract_sha256 VARCHAR NOT NULL,
                market_type VARCHAR NOT NULL,
                symbol VARCHAR NOT NULL,
                period VARCHAR NOT NULL,
                url VARCHAR NOT NULL,
                expected_bytes UBIGINT NOT NULL,
                compressed_bytes UBIGINT NOT NULL,
                uncompressed_bytes UBIGINT NOT NULL,
                last_modified VARCHAR NOT NULL,
                etag VARCHAR NOT NULL,
                checksum_expected_bytes UBIGINT NOT NULL,
                checksum_last_modified VARCHAR NOT NULL,
                checksum_etag VARCHAR NOT NULL,
                expected_sha256 VARCHAR NOT NULL,
                source_sha256 VARCHAR NOT NULL,
                flow_sha256 VARCHAR NOT NULL,
                source_rows UBIGINT NOT NULL,
                aggregate_trade_count UBIGINT NOT NULL,
                constituent_trade_count UBIGINT NOT NULL,
                first_aggregate_trade_id UBIGINT NOT NULL,
                last_aggregate_trade_id UBIGINT NOT NULL,
                aggregate_trade_id_gaps UBIGINT NOT NULL,
                constituent_trade_id_gaps UBIGINT NOT NULL,
                first_trade_time_ms BIGINT NOT NULL,
                last_trade_time_ms BIGINT NOT NULL,
                best_match_false_count UBIGINT NOT NULL,
                header_present BOOLEAN NOT NULL,
                member_name VARCHAR NOT NULL,
                raw_archive_retained BOOLEAN NOT NULL,
                PRIMARY KEY (day_id, market_type, symbol)
            );

            CREATE TABLE IF NOT EXISTS spot_perpetual_flow_1s (
                day_id VARCHAR NOT NULL,
                symbol VARCHAR NOT NULL,
                second_ms BIGINT NOT NULL,
                spot_open DOUBLE,
                spot_high DOUBLE,
                spot_low DOUBLE,
                spot_close DOUBLE,
                spot_base_volume DOUBLE NOT NULL,
                spot_quote_volume DOUBLE NOT NULL,
                spot_aggressive_buy_quote DOUBLE NOT NULL,
                spot_aggressive_sell_quote DOUBLE NOT NULL,
                spot_aggregate_count UINTEGER NOT NULL,
                spot_constituent_trade_count UINTEGER NOT NULL,
                spot_maximum_aggregate_quote DOUBLE NOT NULL,
                spot_squared_aggregate_quote_sum DOUBLE NOT NULL,
                spot_last_trade_age_seconds UINTEGER NOT NULL,
                perpetual_open DOUBLE,
                perpetual_high DOUBLE,
                perpetual_low DOUBLE,
                perpetual_close DOUBLE,
                perpetual_base_volume DOUBLE NOT NULL,
                perpetual_quote_volume DOUBLE NOT NULL,
                perpetual_aggressive_buy_quote DOUBLE NOT NULL,
                perpetual_aggressive_sell_quote DOUBLE NOT NULL,
                perpetual_aggregate_count UINTEGER NOT NULL,
                perpetual_constituent_trade_count UINTEGER NOT NULL,
                perpetual_maximum_aggregate_quote DOUBLE NOT NULL,
                perpetual_squared_aggregate_quote_sum DOUBLE NOT NULL,
                perpetual_last_trade_age_seconds UINTEGER NOT NULL
            );

            CREATE OR REPLACE VIEW current_spot_perpetual_flow_1s AS
                SELECT
                    f.*,
                    f.second_ms + 1000 AS available_time_ms,
                    f.spot_quote_volume / nullif(f.spot_base_volume, 0) AS spot_vwap,
                    f.perpetual_quote_volume
                        / nullif(f.perpetual_base_volume, 0) AS perpetual_vwap,
                    (f.spot_aggressive_buy_quote - f.spot_aggressive_sell_quote)
                        / nullif(f.spot_quote_volume, 0) AS spot_taker_imbalance,
                    (f.perpetual_aggressive_buy_quote
                        - f.perpetual_aggressive_sell_quote)
                        / nullif(f.perpetual_quote_volume, 0) AS perpetual_taker_imbalance
                FROM spot_perpetual_flow_1s f
                JOIN spot_perpetual_flow_day_manifest m USING (day_id)
                WHERE m.status = 'complete' AND m.is_current;
            """
        )

    @staticmethod
    def _combined_flow_sha256(sources: Sequence[VerifiedFlowSource]) -> str:
        return _canonical_sha256(
            [
                {
                    "expected_sha256": value.expected_sha256,
                    "flow_sha256": value.flow.flow_sha256,
                    "source_contract_sha256": value.archive.contract_sha256,
                    "source_key": value.archive.source_key,
                    "source_sha256": value.source_sha256,
                }
                for value in sorted(sources, key=lambda item: item.archive.source_key)
            ]
        )

    def _validate_sources(
        self,
        day: FrozenFlowDay,
        sources: Sequence[VerifiedFlowSource],
    ) -> tuple[VerifiedFlowSource, ...]:
        if not isinstance(sources, Sequence) or any(
            type(source) is not VerifiedFlowSource
            or type(source.archive) is not FrozenFlowArchive
            or type(source.flow) is not FlowDay
            for source in sources
        ):
            raise ValueError("verified flow sources must be native registered records")
        ordered = tuple(sorted(sources, key=lambda value: value.archive.source_key))
        expected = {value.source_key: value for value in day.archives}
        expected_streams = {
            (market_type, symbol)
            for market_type in FLOW_MARKET_TYPES
            for symbol in self.symbols
        }
        day_streams = {
            (archive.market_type, archive.symbol) for archive in day.archives
        }
        if (
            len(day.archives) != len(expected_streams)
            or day_streams != expected_streams
            or len(ordered) != len(expected)
            or {value.archive.source_key for value in ordered} != set(expected)
        ):
            raise ValueError(
                "verified flow sources differ from the frozen contract streams"
            )
        for source in ordered:
            archive = expected[source.archive.source_key]
            if source.archive != archive:
                raise ValueError("verified flow source metadata differs from frozen inventory")
            expected_sha256 = _require_sha256(
                source.expected_sha256, "source sidecar SHA-256"
            )
            source_sha256 = _require_sha256(source.source_sha256, "source SHA-256")
            if expected_sha256 != source_sha256:
                raise ValueError("verified flow source differs from sidecar SHA-256")
            if (
                type(source.compressed_bytes) is not int
                or source.compressed_bytes != archive.expected_bytes
            ):
                raise ValueError(
                    "verified flow source size differs from frozen inventory"
                )
            flow = source.flow
            flow.validate(require_full_day=True)
            if (
                flow.symbol != archive.symbol
                or flow.market_type != archive.market_type
                or flow.period != archive.period
                or flow.rows != SECONDS_PER_DAY
                or flow.second_ms[0]
                != int(
                    datetime.fromisoformat(day.period).replace(tzinfo=UTC).timestamp()
                    * 1_000
                )
                or type(flow.audit.member_uncompressed_bytes) is not int
                or not 0 < flow.audit.member_uncompressed_bytes < 2**63
            ):
                raise ValueError("verified flow aggregation identity differs")
        return ordered

    @staticmethod
    def _batch(spot: FlowDay, perpetual: FlowDay) -> dict[str, np.ndarray]:
        if not np.array_equal(spot.second_ms, perpetual.second_ms):
            raise ValueError("spot and perpetual seconds are not identical")
        output: dict[str, np.ndarray] = {"second_ms": spot.second_ms}
        for prefix, flow in (("spot", spot), ("perpetual", perpetual)):
            for field in _FLOW_FACT_FIELDS:
                output[f"{prefix}_{field}"] = getattr(flow, field)
        return output

    def _commit_unlocked(
        self,
        day: FrozenFlowDay,
        *,
        inventory_sha256: str,
        sources: Sequence[VerifiedFlowSource],
    ) -> FlowDayIngestResult:
        inventory_sha256 = _require_sha256(inventory_sha256, "inventory SHA-256")
        ordered = self._validate_sources(day, sources)
        day_id = day.contract_sha256(inventory_sha256)
        combined_flow_sha256 = self._combined_flow_sha256(ordered)
        by_stream = {
            (value.archive.market_type, value.archive.symbol): value.flow
            for value in ordered
        }
        compressed_bytes = sum(value.compressed_bytes for value in ordered)
        uncompressed_bytes = sum(
            value.flow.audit.member_uncompressed_bytes for value in ordered
        )
        source_rows = sum(value.flow.audit.source_rows for value in ordered)
        aggregate_count = sum(
            value.flow.audit.aggregate_trade_count for value in ordered
        )
        constituent_count = sum(
            value.flow.audit.constituent_trade_count for value in ordered
        )
        flow_rows = len(self.symbols) * SECONDS_PER_DAY
        first_second_ms = min(value.flow.second_ms[0] for value in ordered)
        last_second_ms = max(value.flow.second_ms[-1] for value in ordered)
        now_ms = int(time.time() * 1_000)
        conn = self.connect()
        conn.execute("BEGIN TRANSACTION")
        registered = False
        try:
            stale_day_ids = [
                str(row[0])
                for row in conn.execute(
                    "SELECT day_id FROM spot_perpetual_flow_day_manifest "
                    "WHERE period = ? AND day_id != ?",
                    [day.period, day_id],
                ).fetchall()
            ]
            for stale_day_id in stale_day_ids:
                conn.execute(
                    "DELETE FROM spot_perpetual_flow_1s WHERE day_id = ?",
                    [stale_day_id],
                )
                conn.execute(
                    "DELETE FROM spot_perpetual_flow_source_manifest WHERE day_id = ?",
                    [stale_day_id],
                )
                conn.execute(
                    "DELETE FROM spot_perpetual_flow_day_manifest WHERE day_id = ?",
                    [stale_day_id],
                )
            conn.execute("DELETE FROM spot_perpetual_flow_1s WHERE day_id = ?", [day_id])
            conn.execute(
                "DELETE FROM spot_perpetual_flow_source_manifest WHERE day_id = ?",
                [day_id],
            )
            conn.execute(
                "DELETE FROM spot_perpetual_flow_day_manifest WHERE day_id = ?",
                [day_id],
            )
            insert_columns = (
                "second_ms,spot_open,spot_high,spot_low,spot_close,spot_base_volume,"
                "spot_quote_volume,spot_aggressive_buy_quote,spot_aggressive_sell_quote,"
                "spot_aggregate_count,spot_constituent_trade_count,"
                "spot_maximum_aggregate_quote,spot_squared_aggregate_quote_sum,"
                "spot_last_trade_age_seconds,perpetual_open,perpetual_high,perpetual_low,"
                "perpetual_close,perpetual_base_volume,perpetual_quote_volume,"
                "perpetual_aggressive_buy_quote,perpetual_aggressive_sell_quote,"
                "perpetual_aggregate_count,perpetual_constituent_trade_count,"
                "perpetual_maximum_aggregate_quote,perpetual_squared_aggregate_quote_sum,"
                "perpetual_last_trade_age_seconds"
            )
            for symbol in self.symbols:
                batch = self._batch(
                    by_stream[("spot", symbol)], by_stream[("futures", symbol)]
                )
                conn.register("_spot_perpetual_flow_batch", batch)
                registered = True
                conn.execute(
                    "INSERT INTO spot_perpetual_flow_1s "
                    f"SELECT ?, ?, {insert_columns} FROM _spot_perpetual_flow_batch",
                    [day_id, symbol],
                )
                conn.unregister("_spot_perpetual_flow_batch")
                registered = False
            source_rows_to_insert = []
            for value in ordered:
                archive = value.archive
                audit = value.flow.audit
                source_rows_to_insert.append(
                    (
                        day_id,
                        archive.contract_sha256,
                        archive.market_type,
                        archive.symbol,
                        archive.period,
                        archive.url,
                        archive.expected_bytes,
                        value.compressed_bytes,
                        audit.member_uncompressed_bytes,
                        archive.last_modified,
                        archive.etag,
                        archive.checksum_expected_bytes,
                        archive.checksum_last_modified,
                        archive.checksum_etag,
                        value.expected_sha256,
                        value.source_sha256,
                        value.flow.flow_sha256,
                        audit.source_rows,
                        audit.aggregate_trade_count,
                        audit.constituent_trade_count,
                        audit.first_aggregate_trade_id,
                        audit.last_aggregate_trade_id,
                        audit.aggregate_trade_id_gaps,
                        audit.constituent_trade_id_gaps,
                        audit.first_trade_time_ms,
                        audit.last_trade_time_ms,
                        audit.best_match_false_count,
                        audit.header_present,
                        audit.member_name,
                        False,
                    )
                )
            conn.executemany(
                """
                INSERT INTO spot_perpetual_flow_source_manifest VALUES (
                    ?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?
                )
                """,
                source_rows_to_insert,
            )
            conn.execute(
                """
                INSERT INTO spot_perpetual_flow_day_manifest VALUES (
                    ?,?,?, ?,?,?,?, ?,?,?,?, ?,?,?,?, ?,?,?,?, ?,?,?,?,?
                )
                """,
                [
                    day_id,
                    SPOT_PERPETUAL_CORPUS_SCHEMA,
                    self.research_round,
                    day.period,
                    day.month,
                    inventory_sha256,
                    day_id,
                    combined_flow_sha256,
                    len(ordered),
                    len(self.symbols),
                    SECONDS_PER_DAY,
                    flow_rows,
                    day.compressed_bytes,
                    compressed_bytes,
                    uncompressed_bytes,
                    source_rows,
                    aggregate_count,
                    constituent_count,
                    int(first_second_ms),
                    int(last_second_ms),
                    "complete",
                    True,
                    now_ms,
                    "",
                ],
            )
            conn.execute("COMMIT")
        except Exception:
            if registered:
                conn.unregister("_spot_perpetual_flow_batch")
            conn.execute("ROLLBACK")
            raise
        return FlowDayIngestResult(
            day_id=day_id,
            period=day.period,
            status="complete",
            source_count=len(ordered),
            flow_rows=flow_rows,
            compressed_bytes=compressed_bytes,
            uncompressed_bytes=uncompressed_bytes,
            combined_flow_sha256=combined_flow_sha256,
        )

    def commit_verified_day(
        self,
        day: FrozenFlowDay,
        *,
        inventory_sha256: str,
        sources: Sequence[VerifiedFlowSource],
    ) -> FlowDayIngestResult:
        """Commit the complete verified stream population as one UTC day.

        Args:
            day: Registered selected day and ordered archive contract.
            inventory_sha256: Bound lowercase inventory identity.
            sources: Complete verified archive and one-second flow records.

        Returns:
            Native committed or retained day identity and population counts.

        Raises:
            ValueError: Source contract, verified population or retained evidence differs.
        """

        if self.read_only:
            raise ValueError("read-only spot/perpetual corpus cannot commit a day")
        _require_sha256(inventory_sha256, "inventory SHA-256")
        _validate_frozen_day(day, self.symbols)
        lock_path = self.path.with_suffix(self.path.suffix + ".writer.lock")
        with _exclusive_operation_lock(lock_path):
            return self._commit_unlocked(
                day,
                inventory_sha256=inventory_sha256,
                sources=sources,
            )

    def _cache_path(self, archive: FrozenFlowArchive) -> Path:
        market = "spot" if archive.market_type == "spot" else "usdm"
        return (
            self.cache_root
            / "binance"
            / market
            / "aggTrades"
            / archive.symbol
            / Path(archive.url).name
        )

    def ingest_day(
        self,
        day: FrozenFlowDay,
        *,
        inventory_sha256: str,
        timeout_seconds: float = 120.0,
        maximum_uncompressed_bytes: int = 8 * 1024**3,
        session: requests.Session | None = None,
        progress: _ProgressCallback | None = None,
    ) -> FlowDayIngestResult:
        """Download, verify, stream and commit one admitted selected day.

        Args:
            day: Registered selected day and complete stream archive contracts.
            inventory_sha256: Bound lowercase inventory identity.
            timeout_seconds: Per-request timeout in seconds.
            maximum_uncompressed_bytes: Bound on each source member in bytes.
            session: Optional caller-owned HTTP session; omission creates an owned session.
            progress: Optional callback receiving phase and native completed/total units.

        Returns:
            Native committed or exactly reused day evidence and counts.

        Raises:
            ValueError: Source, resource or retained corpus contract differs.
            requests.RequestException: A source request fails.
        """

        if self.read_only:
            raise ValueError("read-only spot/perpetual corpus cannot ingest a day")
        if (
            type(timeout_seconds) not in (int, float)
            or not 1.0 <= timeout_seconds <= 900.0
        ):
            raise ValueError("Round 72 archive timeout is outside 1..900 seconds")
        if (
            type(maximum_uncompressed_bytes) is not int
            or not 64 * 1024**2 <= maximum_uncompressed_bytes < 2**63
        ):
            raise ValueError("Round 72 uncompressed archive bound is invalid")
        if progress is not None and not callable(progress):
            raise ValueError("Round 72 progress callback must be callable")
        if session is not None and not callable(getattr(session, "get", None)):
            raise ValueError("Round 72 archive session must support requests")
        inventory_sha256 = _require_sha256(inventory_sha256, "inventory SHA-256")
        _validate_frozen_day(day, self.symbols)
        own_session = session is None
        active_session = create_archive_http_session() if own_session else session
        cache_paths: set[Path] = set()
        lock_path = self.path.with_suffix(self.path.suffix + ".writer.lock")
        try:
            with _exclusive_operation_lock(lock_path):
                reusable = self._certify_day_or_none(day, inventory_sha256=inventory_sha256)
                if reusable is not None:
                    return FlowDayIngestResult(
                        day_id=str(reusable["day_id"]),
                        period=day.period,
                        status="skipped",
                        source_count=int(reusable["source_count"]),
                        flow_rows=int(reusable["flow_rows"]),
                        compressed_bytes=int(reusable["compressed_bytes"]),
                        uncompressed_bytes=int(reusable["uncompressed_bytes"]),
                        combined_flow_sha256=str(reusable["combined_flow_sha256"]),
                    )
                verified: list[VerifiedFlowSource] = []
                for archive in day.archives:
                    if progress is not None:
                        progress(f"checksum:{archive.source_key}", 0, archive.checksum_expected_bytes)
                    expected_sha256 = _fetch_verified_checksum(
                        active_session,
                        archive,
                        timeout_seconds=timeout_seconds,
                    )
                    if progress is not None:
                        progress(
                            f"checksum:{archive.source_key}",
                            archive.checksum_expected_bytes,
                            archive.checksum_expected_bytes,
                        )
                    path = self._cache_path(archive)
                    cache_paths.add(path)

                    def source_progress(
                        phase: str,
                        current: int,
                        total: int | None,
                        *,
                        source_key: str = archive.source_key,
                    ) -> None:
                        if progress is not None:
                            progress(f"{phase}:{source_key}", current, total)

                    compressed_bytes, source_sha256 = _download_verified_archive(
                        active_session,
                        archive.url,
                        path,
                        expected_sha256=expected_sha256,
                        timeout_seconds=timeout_seconds,
                        expected_bytes=archive.expected_bytes,
                        max_download_bytes=max(
                            archive.expected_bytes + 8 * 1024**2,
                            int(archive.expected_bytes * 1.1),
                        ),
                        progress=source_progress,
                    )
                    if compressed_bytes != archive.expected_bytes:
                        raise ValueError("archive object size differs from frozen inventory")
                    flow = aggregate_trade_zip(
                        path,
                        symbol=archive.symbol,
                        market_type=archive.market_type,
                        period=archive.period,
                        maximum_uncompressed_bytes=min(
                            maximum_uncompressed_bytes,
                            max(64 * 1024**2, archive.expected_bytes * 100),
                        ),
                    )
                    verified.append(
                        VerifiedFlowSource(
                            archive=archive,
                            expected_sha256=expected_sha256,
                            source_sha256=source_sha256,
                            compressed_bytes=compressed_bytes,
                            flow=flow,
                        )
                    )
                    if progress is not None:
                        progress(
                            f"aggregated:{archive.source_key}",
                            flow.audit.source_rows,
                            flow.audit.source_rows,
                        )
                return self._commit_unlocked(
                    day,
                    inventory_sha256=inventory_sha256,
                    sources=verified,
                )
        finally:
            for path in cache_paths:
                for candidate in (
                    path,
                    path.with_suffix(path.suffix + ".part"),
                    *path.parent.glob(f"{path.name}.checksum-mismatch-*"),
                ):
                    try:
                        candidate.unlink()
                    except OSError:
                        pass
            if own_session:
                active_session.close()

    def _certify_day_or_none(
        self,
        day: FrozenFlowDay,
        *,
        inventory_sha256: str,
    ) -> dict[str, object] | None:
        try:
            return self.certify_day(day, inventory_sha256=inventory_sha256)
        except ValueError:
            return None

    def _retained_day_metadata(
        self, day: FrozenFlowDay, *, inventory_sha256: str
    ) -> tuple[str, tuple, list[tuple], int]:
        """Admit one complete day and source manifest before physical replay."""
        _validate_frozen_day(day, self.symbols)
        inventory_sha256 = _require_sha256(inventory_sha256, "inventory SHA-256")
        day_id = day.contract_sha256(inventory_sha256)
        conn = self.connect()
        manifest = conn.execute(
            """
            SELECT schema_version, research_round, period, selected_month,
                   inventory_sha256, source_contract_sha256, combined_flow_sha256,
                   source_count, symbol_count, seconds_per_symbol, flow_rows,
                   expected_compressed_bytes, compressed_bytes, uncompressed_bytes,
                   first_second_ms, last_second_ms, status, is_current,
                   source_rows, aggregate_trade_count, constituent_trade_count
            FROM spot_perpetual_flow_day_manifest WHERE day_id = ?
            """,
            [day_id],
        ).fetchone()
        day_start_ms = int(
            datetime.fromisoformat(day.period).replace(tzinfo=UTC).timestamp() * 1_000
        )
        expected_rows = len(self.symbols) * SECONDS_PER_DAY
        if manifest is None or (
            str(manifest[0]) != SPOT_PERPETUAL_CORPUS_SCHEMA
            or int(manifest[1]) != self.research_round
            or str(manifest[2]) != day.period
            or str(manifest[3]) != day.month
            or str(manifest[4]) != inventory_sha256
            or str(manifest[5]) != day_id
            or not _SHA256_RE.fullmatch(str(manifest[6]))
            or int(manifest[7]) != len(day.archives)
            or int(manifest[8]) != len(self.symbols)
            or int(manifest[9]) != SECONDS_PER_DAY
            or int(manifest[10]) != expected_rows
            or int(manifest[11]) != day.compressed_bytes
            or int(manifest[12]) != day.compressed_bytes
            or int(manifest[14]) != day_start_ms
            or int(manifest[15]) != day_start_ms + (SECONDS_PER_DAY - 1) * 1_000
            or str(manifest[16]) != "complete"
            or bool(manifest[17]) is not True
        ):
            raise ValueError(f"{day.period} spot/perpetual day manifest is not reusable")
        source_rows = conn.execute(
            f"""
            SELECT {_SOURCE_MANIFEST_COLUMNS}
            FROM spot_perpetual_flow_source_manifest
            WHERE day_id = ? ORDER BY market_type, symbol
            """,
            [day_id],
        ).fetchall()
        _validate_source_manifest(
            day,
            source_rows,
            expected_combined_sha256=manifest[6],
            expected_totals=(manifest[13], manifest[18], manifest[19], manifest[20]),
        )
        return day_id, manifest, source_rows, day_start_ms

    def verify_loaded_day_fingerprints(
        self,
        day: FrozenFlowDay,
        *,
        inventory_sha256: str,
        seconds_by_symbol: Mapping[str, np.ndarray],
        flow_by_stream: Mapping[tuple[str, str], Mapping[str, np.ndarray]],
    ) -> None:
        """Verify already loaded physical arrays without another fact-table read.

        Args:
            day: Exact selected source-day archive contract.
            inventory_sha256: Bound lowercase inventory identity.
            seconds_by_symbol: Native full-day UTC second vector for each symbol.
            flow_by_stream: Native flow fields for every registered stream.

        Raises:
            ValueError: Source evidence, native population, or physical fingerprint differs.
        """
        _, _, source_rows, _ = self._retained_day_metadata(
            day, inventory_sha256=inventory_sha256
        )
        expected = {(row[2], row[3]) for row in source_rows}
        if (
            not isinstance(seconds_by_symbol, Mapping)
            or set(seconds_by_symbol) != set(self.symbols)
            or not isinstance(flow_by_stream, Mapping)
            or set(flow_by_stream) != expected
        ):
            raise ValueError("loaded flow fingerprint stream population differs")
        for row in source_rows:
            fields = flow_by_stream[row[2], row[3]]
            if not isinstance(fields, Mapping) or set(fields) != set(_FLOW_FACT_FIELDS):
                raise ValueError("loaded flow fingerprint fields differ")
            _verify_retained_flow(
                day, row, {"second_ms": seconds_by_symbol[row[3]], **fields}
            )

    def certify_day(
        self,
        day: FrozenFlowDay,
        *,
        inventory_sha256: str,
    ) -> dict[str, object]:
        """Verify one retained day against native metadata and exact physical fingerprints.

        Args:
            day: Registered expected selected day and ordered archive contract.
            inventory_sha256: Bound lowercase inventory identity.

        Returns:
            Retained source-bound day evidence and exact population counts.

        Raises:
            ValueError: Source identities, stored clocks, rows or metadata differ.
        """

        day_id, manifest, source_rows, day_start_ms = self._retained_day_metadata(
            day, inventory_sha256=inventory_sha256
        )
        conn = self.connect()
        by_symbol = conn.execute(
            f"""
            SELECT symbol, {_PHYSICAL_SUMMARY_SQL}
            FROM spot_perpetual_flow_1s WHERE day_id = ?
            GROUP BY symbol ORDER BY symbol
            """,
            [day_id],
        ).fetchall()
        source_counts = _source_counts_by_symbol(source_rows)
        if (
            len(by_symbol) != len(self.symbols)
            or {row[0] for row in by_symbol} != set(self.symbols)
            or any(
                not _physical_partition_valid(
                    row[1:], start_ms=day_start_ms, source_counts=source_counts[row[0]]
                )
                for row in by_symbol
            )
        ):
            raise ValueError(f"{day.period} physical spot/perpetual rows are invalid")
        _verify_retained_flow_fingerprints(conn, day, day_id, source_rows)
        return {
            "day_id": day_id,
            "period": day.period,
            "source_count": int(manifest[7]),
            "flow_rows": int(manifest[10]),
            "compressed_bytes": int(manifest[12]),
            "uncompressed_bytes": int(manifest[13]),
            "combined_flow_sha256": str(manifest[6]),
        }

    def certify_corpus(
        self,
        contract: FrozenFlowContract,
        *,
        verify_fingerprints: bool = False,
    ) -> dict[str, object]:
        """Certify the complete expected corpus with one fact-table scan.

        Args:
            contract: Complete expected selected source and symbol population.
            verify_fingerprints: Reconstruct all persisted stream digests with
                bounded per-symbol reads after the single grouped fact summary.

        Returns:
            Native corpus certificate with source and manifest fingerprints,
            counts, byte totals, and actual selected UTC period bounds.

        Raises:
            ValueError: Registered source, metadata, clock or fact population differs.
        """

        if type(verify_fingerprints) is not bool:
            raise ValueError("verify_fingerprints must be a native boolean")
        if contract.symbols != self.symbols:
            raise ValueError("corpus contract symbols differ from the store")
        inventory_sha256 = _require_sha256(
            contract.inventory_sha256, "inventory SHA-256"
        )
        expected_days = {
            day.contract_sha256(inventory_sha256): day for day in contract.days
        }
        conn = self.connect()
        manifests = conn.execute(
            """
            SELECT day_id, period, selected_month, source_contract_sha256,
                   combined_flow_sha256, source_count, symbol_count,
                   seconds_per_symbol, flow_rows, expected_compressed_bytes,
                   compressed_bytes, uncompressed_bytes, status, is_current,
                   schema_version, research_round, first_second_ms, last_second_ms,
                   source_rows, aggregate_trade_count, constituent_trade_count
            FROM spot_perpetual_flow_day_manifest
            WHERE inventory_sha256 = ? ORDER BY period
            """,
            [inventory_sha256],
        ).fetchall()
        if len(manifests) != len(expected_days) or {
            str(row[0]) for row in manifests
        } != set(expected_days):
            raise ValueError("Round 72 corpus day-manifest set differs")
        manifest_by_id = {str(row[0]): row for row in manifests}
        for day_id, day in expected_days.items():
            row = manifest_by_id[day_id]
            start_ms = int(
                datetime.fromisoformat(day.period).replace(tzinfo=UTC).timestamp()
                * 1_000
            )
            if (
                str(row[1]) != day.period
                or str(row[2]) != day.month
                or str(row[3]) != day_id
                or not _SHA256_RE.fullmatch(str(row[4]))
                or int(row[5]) != len(day.archives)
                or int(row[6]) != len(self.symbols)
                or int(row[7]) != SECONDS_PER_DAY
                or int(row[8]) != len(self.symbols) * SECONDS_PER_DAY
                or int(row[9]) != day.compressed_bytes
                or int(row[10]) != day.compressed_bytes
                or int(row[11]) <= 0
                or str(row[12]) != "complete"
                or bool(row[13]) is not True
                or str(row[14]) != SPOT_PERPETUAL_CORPUS_SCHEMA
                or int(row[15]) != self.research_round
                or row[16] != start_ms
                or row[17] != start_ms + (SECONDS_PER_DAY - 1) * 1_000
            ):
                raise ValueError(f"{day.period} corpus manifest differs")

        sources = conn.execute(
            f"""
            SELECT {_SOURCE_MANIFEST_COLUMNS}
            FROM spot_perpetual_flow_source_manifest
            WHERE day_id IN (
                SELECT day_id FROM spot_perpetual_flow_day_manifest
                WHERE inventory_sha256 = ?
            )
            ORDER BY day_id, market_type, symbol
            """,
            [inventory_sha256],
        ).fetchall()
        sources_by_day: dict[str, list[tuple]] = {
            day_id: [] for day_id in expected_days
        }
        for row in sources:
            sources_by_day[row[0]].append(row)
        for day_id, day in expected_days.items():
            row = manifest_by_id[day_id]
            _validate_source_manifest(
                day,
                sources_by_day[day_id],
                expected_combined_sha256=row[4],
                expected_totals=(row[11], row[18], row[19], row[20]),
            )

        facts = conn.execute(
            f"""
            SELECT day_id, symbol, {_PHYSICAL_SUMMARY_SQL}
            FROM spot_perpetual_flow_1s
            WHERE day_id IN (
                SELECT day_id FROM spot_perpetual_flow_day_manifest
                WHERE inventory_sha256 = ?
            )
            GROUP BY day_id, symbol
            ORDER BY day_id, symbol
            """,
            [inventory_sha256],
        ).fetchall()
        expected_fact_keys = {
            (day_id, symbol)
            for day_id in expected_days
            for symbol in self.symbols
        }
        if len(facts) != len(expected_fact_keys) or {
            (str(row[0]), str(row[1])) for row in facts
        } != expected_fact_keys:
            raise ValueError("Round 72 corpus fact partition set differs")
        source_counts = {
            day_id: _source_counts_by_symbol(rows)
            for day_id, rows in sources_by_day.items()
        }
        for row in facts:
            day = expected_days[row[0]]
            start_ms = int(
                datetime.fromisoformat(day.period).replace(tzinfo=UTC).timestamp()
                * 1_000
            )
            if not _physical_partition_valid(
                row[2:], start_ms=start_ms, source_counts=source_counts[row[0]][row[1]]
            ):
                raise ValueError(f"{day.period} {row[1]} fact partition is invalid")

        if verify_fingerprints:
            for day_id, day in expected_days.items():
                _verify_retained_flow_fingerprints(
                    conn, day, day_id, sources_by_day[day_id]
                )

        manifest_fingerprint = _canonical_sha256(
            [
                {
                    "combined_flow_sha256": str(row[4]),
                    "day_id": str(row[0]),
                    "period": str(row[1]),
                }
                for row in manifests
            ]
        )
        source_fingerprint = _canonical_sha256(
            [
                {
                    "day_id": str(row[0]),
                    "flow_sha256": str(row[16]),
                    "market_type": str(row[2]),
                    "source_sha256": str(row[15]),
                    "symbol": str(row[3]),
                }
                for row in sources
            ]
        )
        return {
            "schema_version": "spot-perpetual-corpus-certificate-v1",
            "research_round": self.research_round,
            "inventory_sha256": inventory_sha256,
            "status": "complete",
            "day_count": len(manifests),
            "source_count": len(sources),
            "symbol_count": len(self.symbols),
            "flow_rows": sum(int(row[2]) for row in facts),
            "compressed_bytes": sum(row[7] for row in sources),
            "uncompressed_bytes": sum(int(row[11]) for row in manifests),
            "first_period": contract.days[0].period,
            "last_period": contract.days[-1].period,
            "manifest_fingerprint": manifest_fingerprint,
            "source_fingerprint": source_fingerprint,
        }


__all__ = [
    "ROUND72_DESIGN_SCHEMA",
    "ROUND72_INVENTORY_SCHEMA",
    "SPOT_PERPETUAL_CORPUS_SCHEMA",
    "FlowDayIngestResult",
    "FrozenFlowArchive",
    "FrozenFlowContract",
    "FrozenFlowDay",
    "SpotPerpetualCorpusStore",
    "VerifiedFlowSource",
    "load_frozen_round72_contract",
]
