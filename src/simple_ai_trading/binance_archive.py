"""Binance public data archive ingestion into the market-data store."""

from __future__ import annotations

import calendar
import csv
from datetime import date, datetime, timezone
import hashlib
import io
import re
import tempfile
import time
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import urlopen
from uuid import uuid4

from defusedxml import ElementTree

from .market_data import (
    Candle,
    candle_fields_are_valid,
    clean_candles,
    deduplicate_candles,
    parse_aggregate_trade_amounts,
    parse_aggregate_trade_flag,
    parse_market_integer,
)
from .market_store import AggTrade, MarketDataStore


BINANCE_ARCHIVE_BASE_URL = "https://data.binance.vision/data"
_ZIP_LINK_PATTERN = re.compile(r'href=["\'](?P<href>[^"\']+\.zip)["\']', re.IGNORECASE)
_CHECKSUM_PATTERN = re.compile(r"\b(?P<sha256>[a-fA-F0-9]{64})\b")
_ARCHIVE_PERIOD_PATTERN = re.compile(r"-(?P<period>\d{4}-\d{2}(?:-\d{2})?)$")
ArchiveProgress = Callable[[str, Mapping[str, object]], None]


def _emit_progress(
    progress: ArchiveProgress | None,
    phase: str,
    payload: Mapping[str, object],
) -> None:
    """Notify the optional progress observer without interrupting archive work.

    Args:
        progress: Optional observer accepting a phase and structured fields.
        phase: Current archive processing phase.
        payload: Counters and context for this notification.
    """
    if progress is None:
        return
    try:
        progress(phase, payload)
    except Exception:
        return


@dataclass(frozen=True)
class ArchiveIngestResult:
    """One archive attempt's provenance, processing status and retained row counts."""

    url: str
    symbol: str
    market_type: str
    interval: str
    data_type: str
    period: str
    status: str
    rows_inserted: int
    rows_read: int
    bytes_downloaded: int
    sha256: str
    checksum_sha256: str = ""
    checksum_status: str = "unverified"
    error: str = ""

    def asdict(self) -> dict[str, object]:
        """Serialize the archive attempt for operator reporting.

        Returns:
            URL and series identity, status, read and changed row counts, archive
            and checksum digests, verification status and error diagnostic.
        """
        return asdict(self)


@dataclass(frozen=True)
class ArchiveListingItem:
    """Observed ZIP and checksum-sidecar metadata from the public archive listing."""

    url: str
    key: str
    period: str
    size_bytes: int = 0
    last_modified: str = ""
    etag: str = ""
    checksum_size_bytes: int = 0
    checksum_last_modified: str = ""
    checksum_etag: str = ""

    def asdict(self) -> dict[str, object]:
        """Serialize retained listing metadata.

        Returns:
            Dated object identity, sizes in bytes, modification times and ETags.
        """
        return asdict(self)


@dataclass(frozen=True)
class _ListingEntry:
    """One raw archive listing item before correlation with its checksum sidecar."""

    key: str
    size_bytes: int = 0
    last_modified: str = ""
    etag: str = ""


_ARCHIVE_LISTING_ITEM_CACHE: dict[str, ArchiveListingItem] = {}


def _archive_market_segment(market_type: str) -> str:
    """Map the supported market to its public archive directory segment.

    Args:
        market_type: Spot or USD-M futures; an empty value defaults to spot.

    Returns:
        Native market directory segment.

    Raises:
        ValueError: The market is unsupported.
    """
    market = str(market_type or "spot").lower()
    if market == "spot":
        return "spot"
    if market == "futures":
        return "futures/um"
    raise ValueError("market_type must be 'spot' or 'futures'")


def _normalize_archive_data_type(data_type: str = "klines") -> str:
    """Resolve the native archive product name.

    Args:
        data_type: Requested public archive data type, defaulting to klines.

    Returns:
        The supported spelling used in the archive path.

    Raises:
        ValueError: The archive product is unsupported.
    """
    value = str(data_type or "klines").strip()
    supported = {"klines", "aggTrades", "trades", "bookTicker", "bookDepth"}
    if value in supported:
        return value
    choices = ", ".join(repr(item) for item in sorted(supported))
    raise ValueError(f"data_type must be one of: {choices}")


def _archive_interval_name(interval: str) -> str:
    """Map the exchange candle interval to its public archive spelling.

    Args:
        interval: Exchange candle interval.

    Returns:
        The interval segment used in archive directories and filenames.
    """
    return "1mo" if interval == "1M" else interval


def archive_directory_url(
    *,
    symbol: str,
    interval: str,
    market_type: str = "spot",
    cadence: str = "monthly",
    data_type: str = "klines",
    base_url: str = BINANCE_ARCHIVE_BASE_URL,
) -> str:
    """Build the public directory for one archive product and series.

    Args:
        symbol: Exchange market symbol.
        interval: Exchange candle interval for klines.
        market_type: Spot or USD-M Futures.
        cadence: Daily or monthly archive publication cadence.
        data_type: Archive product name.
        base_url: Public archive base URL.

    Returns:
        The slash-terminated directory URL.
    """
    cadence = str(cadence or "monthly").lower()
    if cadence not in {"daily", "monthly"}:
        raise ValueError("cadence must be 'daily' or 'monthly'")
    segment = _archive_market_segment(market_type)
    kind = _normalize_archive_data_type(data_type)
    if kind != "klines":
        return f"{base_url.rstrip('/')}/{segment}/{cadence}/{kind}/{symbol.upper()}/"
    return f"{base_url.rstrip('/')}/{segment}/{cadence}/klines/{symbol.upper()}/{_archive_interval_name(interval)}/"


def archive_listing_url(
    *,
    symbol: str,
    interval: str,
    market_type: str = "spot",
    cadence: str = "monthly",
    data_type: str = "klines",
    base_url: str = BINANCE_ARCHIVE_BASE_URL,
    marker: str | None = None,
) -> str:
    """Build the public bucket listing request for one series.

    Args:
        symbol: Exchange market symbol.
        interval: Exchange candle interval for klines.
        market_type: Spot or USD-M Futures.
        cadence: Daily or monthly archive publication cadence.
        data_type: Archive product name.
        base_url: Archive base URL accepted for compatibility with the URL builders.
        marker: Optional object key that precedes the requested page.

    Returns:
        The public listing URL with its series prefix and optional marker.
    """
    cadence = str(cadence or "monthly").lower()
    if cadence not in {"daily", "monthly"}:
        raise ValueError("cadence must be 'daily' or 'monthly'")
    segment = _archive_market_segment(market_type)
    kind = _normalize_archive_data_type(data_type)
    if kind != "klines":
        prefix = f"data/{segment}/{cadence}/{kind}/{symbol.upper()}/"
    else:
        prefix = f"data/{segment}/{cadence}/klines/{symbol.upper()}/{_archive_interval_name(interval)}/"
    params = {"delimiter": "/", "prefix": prefix}
    if marker:
        params["marker"] = marker
    return "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?" + urlencode(params)


def archive_file_url(
    *,
    symbol: str,
    interval: str,
    period: str,
    market_type: str = "spot",
    cadence: str = "monthly",
    data_type: str = "klines",
    base_url: str = BINANCE_ARCHIVE_BASE_URL,
) -> str:
    """Build the archive ZIP URL for one series and period.

    Args:
        symbol: Exchange market symbol.
        interval: Exchange candle interval for klines.
        period: Archive date or month.
        market_type: Spot or USD-M Futures.
        cadence: Daily or monthly archive publication cadence.
        data_type: Archive product name.
        base_url: Public archive base URL.

    Returns:
        The ZIP URL using the archive's published interval spelling.
    """
    directory = archive_directory_url(
        symbol=symbol,
        interval=interval,
        market_type=market_type,
        cadence=cadence,
        data_type=data_type,
        base_url=base_url,
    )
    kind = _normalize_archive_data_type(data_type)
    if kind != "klines":
        return f"{directory}{symbol.upper()}-{kind}-{period}.zip"
    return (
        f"{directory}{symbol.upper()}-{_archive_interval_name(interval)}-{period}.zip"
    )


def list_archive_urls(
    *,
    symbol: str,
    interval: str,
    market_type: str = "spot",
    cadence: str = "monthly",
    data_type: str = "klines",
    base_url: str = BINANCE_ARCHIVE_BASE_URL,
    timeout: int = 20,
    html_loader: Callable[[str], str] | None = None,
) -> list[str]:
    """List the dated ZIP URLs for one archive product and series.

    Args:
        symbol: Exchange market symbol.
        interval: Exchange candle interval for klines.
        market_type: Spot or USD-M Futures.
        cadence: Daily or monthly archive publication cadence.
        data_type: Archive product name.
        base_url: Base URL used for returned objects.
        timeout: Request timeout in seconds for each listing page.
        html_loader: Optional callable that reads a listing URL.

    Returns:
        Unique ZIP URLs in lexical order.
    """
    return [
        item.url
        for item in list_archive_items(
            symbol=symbol,
            interval=interval,
            market_type=market_type,
            cadence=cadence,
            data_type=data_type,
            base_url=base_url,
            timeout=timeout,
            html_loader=html_loader,
        )
    ]


def _archive_url_from_key(origin: str, key: str) -> str:
    """Resolve a retained archive listing key against its origin.

    Args:
        origin: Public archive origin URL.
        key: Listing object key or already absolute URL.

    Returns:
        Absolute URL for the listed object.
    """
    if key.startswith("http://") or key.startswith("https://"):
        return key
    return f"{origin}/{key.lstrip('/')}"


def _remember_archive_listing_items(items: Sequence[ArchiveListingItem]) -> None:
    """Remember the latest observed listing metadata for each URL.

    Args:
        items: Listed ZIP records paired with available checksum metadata.
    """
    for item in items:
        _ARCHIVE_LISTING_ITEM_CACHE[item.url] = item


def archive_listing_items_by_url(urls: Sequence[str]) -> dict[str, ArchiveListingItem]:
    """Read cached metadata from recent official archive listings.

    Args:
        urls: ZIP URLs to look up in the listing cache.

    Returns:
        A mapping for the requested URLs present in the cache.
    """

    return {url: _ARCHIVE_LISTING_ITEM_CACHE[url] for url in urls if url in _ARCHIVE_LISTING_ITEM_CACHE}


def list_archive_items(
    *,
    symbol: str,
    interval: str,
    market_type: str = "spot",
    cadence: str = "monthly",
    data_type: str = "klines",
    base_url: str = BINANCE_ARCHIVE_BASE_URL,
    timeout: int = 20,
    html_loader: Callable[[str], str] | None = None,
) -> list[ArchiveListingItem]:
    """List dated archive ZIPs and available sidecar metadata for a series.

    Args:
        symbol: Exchange market symbol.
        interval: Exchange candle interval for klines.
        market_type: Spot or USD-M Futures.
        cadence: Daily or monthly archive publication cadence.
        data_type: Archive product name.
        base_url: Base URL used for returned objects.
        timeout: Request timeout in seconds for each listing page.
        html_loader: Optional callable that reads a listing URL.

    Returns:
        Unique ZIP metadata sorted by URL.
    """
    origin = base_url.rstrip("/").removesuffix("/data")
    entries_by_key: dict[str, _ListingEntry] = {}
    marker: str | None = None
    while True:
        listing = archive_listing_url(
            symbol=symbol,
            interval=interval,
            market_type=market_type,
            cadence=cadence,
            data_type=data_type,
            base_url=base_url,
            marker=marker,
        )
        if html_loader is None:
            with urlopen(listing, timeout=timeout) as response:  # nosec B310 - official public archive URL
                listing_text = response.read().decode("utf-8", errors="ignore")
        else:
            listing_text = html_loader(listing)
        entries, next_marker, truncated = _parse_listing_entries(listing_text)
        keys = [entry.key for entry in entries]
        entries_by_key.update((entry.key, entry) for entry in entries)
        if not truncated:
            break
        marker = next_marker or (keys[-1] if keys else None)
        if marker is None:
            break
    kind = _normalize_archive_data_type(data_type)
    expected_prefix = (
        f"{symbol.upper()}-{kind}-"
        if kind != "klines"
        else f"{symbol.upper()}-{_archive_interval_name(interval)}-"
    )
    period_pattern = (
        re.compile(r"^\d{4}-\d{2}-\d{2}$")
        if cadence == "daily"
        else re.compile(r"^\d{4}-\d{2}$")
    )
    items: list[ArchiveListingItem] = []
    for key, entry in entries_by_key.items():
        if not key.endswith(".zip") or key.endswith(".zip.CHECKSUM"):
            continue
        url = _archive_url_from_key(origin, key)
        filename = Path(urlparse(url).path).stem
        if not filename.startswith(expected_prefix):
            continue
        period = filename.removeprefix(expected_prefix)
        if period_pattern.fullmatch(period) is None or _period_date_bounds(period) is None:
            continue
        checksum = entries_by_key.get(f"{key}.CHECKSUM")
        items.append(
            ArchiveListingItem(
                url=url,
                key=key,
                period=period,
                size_bytes=max(0, int(entry.size_bytes)),
                last_modified=entry.last_modified,
                etag=entry.etag,
                checksum_size_bytes=(
                    max(0, int(checksum.size_bytes)) if checksum is not None else 0
                ),
                checksum_last_modified=(
                    checksum.last_modified if checksum is not None else ""
                ),
                checksum_etag=(checksum.etag if checksum is not None else ""),
            )
        )
    unique = {item.url: item for item in items}
    selected = [unique[url] for url in sorted(unique)]
    _remember_archive_listing_items(selected)
    return selected


def archive_url_period(url: str) -> str:
    """Extract the date or month written in an archive filename.

    Args:
        url: Archive ZIP URL.

    Returns:
        The filename's period text, or an empty string when absent.
    """

    filename = Path(urlparse(str(url)).path).stem
    match = _ARCHIVE_PERIOD_PATTERN.search(filename)
    return match.group("period") if match else ""


def archive_url_matches_scope(
    url: str,
    *,
    symbol: str,
    interval: str,
    market_type: str,
    period: str,
    data_type: str | None = None,
) -> bool:
    """Match canonical archive URLs to the requested product and UTC period.

    Args:
        url: Archive ZIP URL.
        symbol: Exchange market symbol.
        interval: Destination candle interval.
        market_type: Exchange market type.
        period: Retained archive period. A dated filename can supply it.
        data_type: Expected archive product. When omitted, accept a candle
            product compatible with the supplied interval.

    Returns:
        Whether the canonical path agrees with the series. Custom origins
        qualify for independent receipt checks.
    """
    location = urlparse(url)
    canonical = urlparse(BINANCE_ARCHIVE_BASE_URL)
    if location.hostname != canonical.hostname or not location.path.startswith(
        canonical.path + "/"
    ):
        return True
    period = period or archive_url_period(url)
    if _period_date_bounds(period) is None or market_type.lower() not in {
        "spot",
        "futures",
    }:
        return False
    products = ("klines", "aggTrades") if interval == "1s" else ("klines",)
    cadence = "daily" if len(period) == 10 else "monthly"
    return any(
        location.path
        == urlparse(
            archive_file_url(
                symbol=symbol,
                interval=interval,
                market_type=market_type,
                data_type=product,
                period=period,
                cadence=cadence,
            )
        ).path
        for product in (products if data_type is None else (data_type,))
    )


def _period_date_bounds(period: str) -> tuple[date, date] | None:
    """Read the first and last calendar dates named by a native period.

    Args:
        period: Native YYYY-MM or YYYY-MM-DD period.

    Returns:
        Inclusive dates, or None for an unrecognized or invalid period.
    """
    value = str(period or "").strip()
    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            year, month, day = (int(part) for part in value.split("-"))
            parsed = date(year, month, day)
            return parsed, parsed
        if re.fullmatch(r"\d{4}-\d{2}", value):
            year, month = (int(part) for part in value.split("-"))
            last_day = calendar.monthrange(year, month)[1]
            return date(year, month, 1), date(year, month, last_day)
    except (ValueError, calendar.IllegalMonthError):
        return None
    return None


def _period_ms_bounds(period: str) -> tuple[int, int] | None:
    """Resolve a dated archive to its first and last whole-second opens.

    Args:
        period: Native day or month label.

    Returns:
        Inclusive UTC whole-second opens in epoch milliseconds, or None
        for an invalid period.
    """
    bounds = _period_date_bounds(period)
    if bounds is None:
        return None
    start_date, end_date = bounds
    start_dt = datetime(start_date.year, start_date.month, start_date.day, tzinfo=timezone.utc)
    end_dt = datetime(end_date.year, end_date.month, end_date.day, tzinfo=timezone.utc)
    start_ms = int(start_dt.timestamp() * 1000)
    end_ms = int(end_dt.timestamp() * 1000) + 86_400_000 - 1000
    return start_ms, end_ms


def archive_period_bounds_ms(period: str) -> tuple[int, int] | None:
    """Return the inclusive UTC millisecond window of an archive period.

    Args:
        period: Archive day or month written as YYYY-MM-DD or YYYY-MM.

    Returns:
        The first and last milliseconds, or None for an invalid period.
    """
    bounds = _period_ms_bounds(period)
    if bounds is None:
        return None
    return bounds[0], bounds[1] + 999


def _validate_archive_row_timestamp(
    timestamp_ms: int, period_bounds: tuple[int, int] | None
) -> None:
    """Check that an archived observation belongs to the expected UTC period.

    Args:
        timestamp_ms: Candle open or aggregate trade time in epoch milliseconds.
        period_bounds: First and last whole-second opens in the archive period.

    Raises:
        ValueError: The observation is outside the supplied period.
    """
    if (
        period_bounds is not None
        and not period_bounds[0] <= timestamp_ms < period_bounds[1] + 1000
    ):
        raise ValueError(
            f"row timestamp is outside the archive UTC period: {timestamp_ms}"
        )


def archive_period_in_range(
    period: str,
    *,
    start_period: str | None = None,
    end_period: str | None = None,
) -> bool:
    """Check whether an archive date or month overlaps an inclusive window.

    Args:
        period: Archive date or month to inspect.
        start_period: Optional first day or month of the window.
        end_period: Optional last day or month of the window.

    Returns:
        Whether the archive has a valid period that overlaps the window.

    Raises:
        ValueError: A queried boundary is malformed.
    """

    bounds = _period_date_bounds(period)
    if bounds is None:
        return False
    period_start, period_end = bounds
    if start_period:
        start_bounds = _period_date_bounds(start_period)
        if start_bounds is None:
            raise ValueError("start_period must be YYYY-MM or YYYY-MM-DD")
        if period_end < start_bounds[0]:
            return False
    if end_period:
        end_bounds = _period_date_bounds(end_period)
        if end_bounds is None:
            raise ValueError("end_period must be YYYY-MM or YYYY-MM-DD")
        if period_start > end_bounds[1]:
            return False
    return True


def validate_archive_period_window(
    *,
    start_period: str | None = None,
    end_period: str | None = None,
) -> None:
    """Validate the boundaries of an inclusive archive window.

    Args:
        start_period: Optional first day or month of the window.
        end_period: Optional last day or month of the window.

    Raises:
        ValueError: A boundary is malformed or the requested window is reversed.
    """

    start_bounds = None
    end_bounds = None
    if start_period:
        start_bounds = _period_date_bounds(start_period)
        if start_bounds is None:
            raise ValueError("start_period must be YYYY-MM or YYYY-MM-DD")
    if end_period:
        end_bounds = _period_date_bounds(end_period)
        if end_bounds is None:
            raise ValueError("end_period must be YYYY-MM or YYYY-MM-DD")
    if start_bounds is not None and end_bounds is not None and start_bounds[0] > end_bounds[1]:
        raise ValueError("start_period must be earlier than or equal to end_period")


def filter_archive_urls_by_period(
    urls: Sequence[str],
    *,
    start_period: str | None = None,
    end_period: str | None = None,
) -> list[str]:
    """Select archive URLs whose filename periods overlap the window.

    Args:
        urls: ZIP URLs in the original selection order.
        start_period: Optional first day or month of the window.
        end_period: Optional last day or month of the window.

    Returns:
        Matching URLs in input order, or all URLs for an unbounded selection.

    Raises:
        ValueError: A queried boundary is malformed.
    """

    if not start_period and not end_period:
        return list(urls)
    selected: list[str] = []
    for url in urls:
        period = archive_url_period(url)
        if period and archive_period_in_range(period, start_period=start_period, end_period=end_period):
            selected.append(url)
    return selected


def _xml_text(element: object, tag: str) -> str:
    """Read one local-name child value from a listing XML element.

    Args:
        element: Parsed XML element, or None when absent.
        tag: Child local name.

    Returns:
        Text, or an empty string when the child has no text.
    """
    if element is None:
        return ""
    found = element.find(f"{{*}}{tag}")  # type: ignore[attr-defined]
    return str(found.text or "") if found is not None else ""


def _parse_int(value: object, default: int = 0) -> int:
    """Decode a nonnegative listing counter.

    Args:
        value: Listing value representing a whole integer.
        default: Fallback when absent, malformed or negative.

    Returns:
        Parsed nonnegative count or the supplied fallback.
    """
    try:
        parsed = int(str(value).strip())
    except (TypeError, ValueError, OverflowError):
        return default
    return parsed if parsed >= 0 else default


def _parse_listing_entries(listing_text: str) -> tuple[list[_ListingEntry], str | None, bool]:
    """Read listing objects, continuation marker and truncation state.

    Args:
        listing_text: Public listing response as XML or archive HTML.

    Returns:
        Object entries, optional next marker and whether another page exists.
        An HTML listing returns link-only entries without pagination metadata.
    """
    try:
        root = ElementTree.fromstring(listing_text)
    except ElementTree.ParseError:
        links = [match.group("href") for match in _ZIP_LINK_PATTERN.finditer(listing_text)]
        return [_ListingEntry(key=link) for link in links], None, False
    entries: list[_ListingEntry] = []
    for contents in root.findall(".//{*}Contents"):
        key = _xml_text(contents, "Key")
        if key:
            entries.append(
                _ListingEntry(
                    key=key,
                    size_bytes=_parse_int(_xml_text(contents, "Size")),
                    last_modified=_xml_text(contents, "LastModified"),
                    etag=_xml_text(contents, "ETag").strip().strip('"').lower(),
                )
            )
    next_marker = _xml_text(root, "NextMarker") or None
    truncated = _xml_text(root, "IsTruncated").strip().lower() == "true"
    return entries, next_marker, truncated


def _parse_listing_keys(listing_text: str) -> tuple[list[str], str | None, bool]:
    """Read only archive object keys from a listing page.

    Args:
        listing_text: Public listing response.

    Returns:
        Object keys, continuation marker and truncation state.
    """
    entries, next_marker, truncated = _parse_listing_entries(listing_text)
    keys = [entry.key for entry in entries]
    return keys, next_marker, truncated


def normalize_archive_timestamp_ms(value: str | int | float) -> int:
    """Normalize a Binance archive timestamp to epoch milliseconds.

    Args:
        value: Integral timestamp in milliseconds or microseconds.

    Returns:
        The epoch timestamp in whole milliseconds.

    Raises:
        ValueError: The value has invalid precision, format, or range.
    """
    parsed = parse_market_integer(value, field="archive timestamp")
    # Binance public archive spot timestamps are documented as microseconds from
    # 2025-01-01 onward. Store all candles in millisecond time to match REST.
    magnitude = abs(parsed)
    if magnitude >= 100_000_000_000_000_000:
        raise ValueError("archive timestamp unit is finer than microseconds")
    if magnitude >= 10_000_000_000_000:
        parsed = parsed // 1000
    return parsed


def _parse_archive_row(row: Sequence[str]) -> Candle | None:
    """Read one Binance kline CSV row.

    Args:
        row: Kline fields in the archive column order.

    Returns:
        The parsed candle before field validation, or None when fields
        cannot be decoded.
    """
    if len(row) < 7:
        return None
    try:
        trade_count = parse_market_integer(row[8]) if len(row) > 8 and row[8] else 0
        if trade_count < 0:
            return None
        return Candle(
            open_time=normalize_archive_timestamp_ms(row[0]),
            open=float(row[1]),
            high=float(row[2]),
            low=float(row[3]),
            close=float(row[4]),
            volume=float(row[5]),
            close_time=normalize_archive_timestamp_ms(row[6]),
            quote_volume=float(row[7]) if len(row) > 7 and row[7] != "" else 0.0,
            trade_count=trade_count,
            taker_buy_base_volume=float(row[9]) if len(row) > 9 and row[9] != "" else 0.0,
            taker_buy_quote_volume=float(row[10]) if len(row) > 10 and row[10] != "" else 0.0,
        )
    except (TypeError, ValueError, OverflowError):
        return None


def _is_kline_header(row: Sequence[str]) -> bool:
    """Recognize the native first seven candle column names.

    Args:
        row: CSV fields in source order.

    Returns:
        True when the normalized prefix is the documented kline header.
    """
    columns = tuple(
        field.strip().lower().replace("_", "").replace(" ", "") for field in row[:7]
    )
    return columns == (
        "opentime",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "closetime",
    )


def _iter_zip_candles(
    path: Path, *, period_bounds: tuple[int, int] | None = None
) -> Iterable[Candle]:
    """Stream kline CSV records scoped to the expected archive period.

    Args:
        path: Local kline ZIP.
        period_bounds: Optional first and last whole-second opens in the period.

    Yields:
        Valid candles whose open times belong to the supplied period.

    Raises:
        ValueError: A data row is malformed or falls outside the stated period.
    """
    with zipfile.ZipFile(path) as archive:
        names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        for name in sorted(names):
            with archive.open(name) as raw:
                text = io.TextIOWrapper(raw, encoding="utf-8-sig", newline="")
                reader = csv.reader(text)
                seen_record = False
                for row in reader:
                    if not row or (len(row) == 1 and not row[0].strip()):
                        continue
                    is_header = not seen_record and _is_kline_header(row)
                    seen_record = True
                    if is_header:
                        continue
                    candle = _parse_archive_row(row)
                    if candle is None or not candle_fields_are_valid(candle):
                        raise ValueError(
                            f"{name}:{reader.line_num}: malformed kline row"
                        )
                    _validate_archive_row_timestamp(candle.open_time, period_bounds)
                    yield candle


@dataclass
class _AggTradeSecond:
    """Mutable prices, counts and volumes for one UTC aggregate trade second."""

    open_time: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    quote_volume: float
    trade_count: int
    taker_buy_base_volume: float
    taker_buy_quote_volume: float


def _parse_agg_trade_row(
    row: Sequence[str],
    *,
    symbol: str = "",
    market_type: str = "",
) -> AggTrade | None:
    """Read one Binance aggregate trade CSV row.

    Args:
        row: Aggregate trade fields in the archive column order.
        symbol: Exchange market symbol to attach to the record.
        market_type: Market type to attach to the record.

    Returns:
        The parsed aggregate trade, or None for a header or malformed record.
    """
    if len(row) < 6:
        return None
    try:
        agg_trade_id = parse_market_integer(row[0])
        price, quantity = parse_aggregate_trade_amounts(row[1], row[2])
        first_id = parse_market_integer(row[3]) if row[3] else 0
        last_id = parse_market_integer(row[4]) if row[4] else first_id
        timestamp = normalize_archive_timestamp_ms(row[5])
        buyer_is_maker = parse_aggregate_trade_flag(row[6]) if len(row) > 6 else False
        best_match = (
            parse_aggregate_trade_flag(row[7])
            if len(row) > 7 and str(row[7]).strip()
            else True
        )
    except (TypeError, ValueError, OverflowError):
        return None
    if agg_trade_id < 0 or timestamp <= 0 or not 0 <= first_id <= last_id:
        return None
    return AggTrade(
        symbol=symbol.upper(),
        market_type=market_type,
        agg_trade_id=agg_trade_id,
        price=price,
        quantity=quantity,
        first_trade_id=first_id,
        last_trade_id=last_id,
        trade_time_ms=timestamp,
        is_buyer_maker=buyer_is_maker,
        best_match=best_match,
    )


def _agg_second_to_candle(second: _AggTradeSecond) -> Candle:
    """Project a completed aggregate-trade second into a retained candle.

    Args:
        second: Accumulated native prices, volumes and constituent trade count.

    Returns:
        An exact one-second candle with finite values.

    Raises:
        ValueError: An aggregate exceeds the supported candle numeric range.
    """
    candle = Candle(
        open_time=second.open_time,
        open=second.open,
        high=second.high,
        low=second.low,
        close=second.close,
        volume=second.volume,
        close_time=second.open_time + 999,
        quote_volume=second.quote_volume,
        trade_count=second.trade_count,
        taker_buy_base_volume=second.taker_buy_base_volume,
        taker_buy_quote_volume=second.taker_buy_quote_volume,
    )

    if not candle_fields_are_valid(candle):
        raise ValueError(f"aggregate candle at {second.open_time} has invalid totals")
    return candle


def _no_trade_candle(open_time: int, price: float) -> Candle:
    """Represent an empty second using the last observed price.

    Args:
        open_time: Aligned UTC second open in epoch milliseconds.
        price: Previously observed close in quote units per base unit.

    Returns:
        A flat OHLC candle with zero base and quote turnover and trade count.
    """
    return Candle(
        open_time=open_time,
        open=price,
        high=price,
        low=price,
        close=price,
        volume=0.0,
        close_time=open_time + 999,
        quote_volume=0.0,
        trade_count=0,
        taker_buy_base_volume=0.0,
        taker_buy_quote_volume=0.0,
    )


def _is_agg_trade_header(row: Sequence[str]) -> bool:
    """Recognize supported native aggregate-trade CSV headers.

    Args:
        row: CSV fields in source order.

    Returns:
        True for the documented short or descriptive column prefix.
    """
    columns = tuple(
        field.strip().lower().replace("_", "").replace(" ", "") for field in row[:6]
    )
    return columns == ("a", "p", "q", "f", "l", "t") or (
        len(columns) == 6
        and columns[0] in {"aggtradeid", "aggregatetradeid"}
        and columns[1:5] == ("price", "quantity", "firsttradeid", "lasttradeid")
        and columns[5] in {"timestamp", "transacttime", "time"}
    )


def _iter_zip_agg_trades(
    path: Path,
    *,
    symbol: str = "",
    market_type: str = "",
    period_bounds: tuple[int, int] | None = None,
) -> Iterable[AggTrade]:
    """Stream normalized Binance aggregate trades within the archive scope.

    Args:
        path: Local aggregate trade ZIP.
        symbol: Exchange market symbol to attach to each trade.
        market_type: Market type to attach to each trade.
        period_bounds: Optional first and last whole-second opens in the period.

    Yields:
        Parsed trades belonging to the expected UTC period, if supplied.

    Raises:
        ValueError: A data row is malformed or falls outside the stated period.
    """

    with zipfile.ZipFile(path) as archive:
        names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        for name in sorted(names):
            with archive.open(name) as raw:
                text = io.TextIOWrapper(raw, encoding="utf-8-sig", newline="")
                reader = csv.reader(text)
                seen_record = False
                for row in reader:
                    if not row or (len(row) == 1 and not row[0].strip()):
                        continue
                    trade = _parse_agg_trade_row(row, symbol=symbol, market_type=market_type)
                    if trade is None:
                        if not seen_record and _is_agg_trade_header(row):
                            seen_record = True
                            continue
                        raise ValueError(
                            f"{name}:{reader.line_num}: malformed aggregate trade row"
                        )
                    seen_record = True
                    _validate_archive_row_timestamp(trade.trade_time_ms, period_bounds)
                    yield trade


def _iter_agg_trade_candles(trades: Iterable[AggTrade]) -> Iterable[Candle]:
    """Aggregate ordered trades into deterministic one-second OHLCV candles.

    Args:
        trades: Parsed native aggregate trades in chronological source order.

    Yields:
        Observed trade seconds and flat zero-volume seconds between observations.

    Raises:
        ValueError: A completed trade second has unrepresentable candle values.
    """

    current: _AggTradeSecond | None = None
    for trade in trades:
        timestamp = int(trade.trade_time_ms)
        price = float(trade.price)
        quantity = float(trade.quantity)
        trade_count = max(1, int(trade.last_trade_id) - int(trade.first_trade_id) + 1)
        buyer_is_maker = bool(trade.is_buyer_maker)
        open_time = (timestamp // 1000) * 1000
        quote_volume = price * quantity
        taker_buy_base = 0.0 if buyer_is_maker else quantity
        taker_buy_quote = 0.0 if buyer_is_maker else quote_volume
        if current is not None and open_time != current.open_time:
            previous_close = current.close
            previous_open_time = current.open_time
            yield _agg_second_to_candle(current)
            gap_time = previous_open_time + 1000
            while gap_time < open_time:
                yield _no_trade_candle(gap_time, previous_close)
                gap_time += 1000
            current = None
        if current is None:
            current = _AggTradeSecond(
                open_time=open_time,
                open=price,
                high=price,
                low=price,
                close=price,
                volume=quantity,
                quote_volume=quote_volume,
                trade_count=trade_count,
                taker_buy_base_volume=taker_buy_base,
                taker_buy_quote_volume=taker_buy_quote,
            )
        else:
            current.high = max(current.high, price)
            current.low = min(current.low, price)
            current.close = price
            current.volume += quantity
            current.quote_volume += quote_volume
            current.trade_count += trade_count
            current.taker_buy_base_volume += taker_buy_base
            current.taker_buy_quote_volume += taker_buy_quote
    if current is not None:
        yield _agg_second_to_candle(current)


def _iter_zip_agg_trade_candles(
    path: Path,
    *,
    symbol: str = "",
    market_type: str = "",
) -> Iterable[Candle]:
    """Project the aggregate trades in one ZIP to one-second candles.

    Args:
        path: Local aggregate-trade archive.
        symbol: Exchange symbol attached to parsed trades.
        market_type: Market associated with the native trade records.

    Returns:
        Iterator of normalized one-second candles.
    """

    return _iter_agg_trade_candles(_iter_zip_agg_trades(path, symbol=symbol, market_type=market_type))


def _iter_period_bounded_agg_trade_candles(
    candles: Iterable[Candle],
    *,
    start_ms: int,
    end_ms: int,
    prior_close: float | None = None,
) -> Iterable[Candle]:
    """Fill known no-trade seconds within a dated archive period.

    Args:
        candles: Chronological derived one-second candles.
        start_ms: Inclusive earliest aligned open in UTC milliseconds.
        end_ms: Inclusive latest aligned open in UTC milliseconds.
        prior_close: Immediately preceding retained close, when available.

    Yields:
        Observed and supported flat seconds in the requested window.
        Unknown leading prices are not invented.
    """

    expected_open_time = int(start_ms)
    previous_close = prior_close
    seen_trade_candle = False
    for candle in candles:
        open_time = int(candle.open_time)
        if open_time < start_ms or open_time > end_ms:
            continue
        if open_time > expected_open_time and previous_close is not None:
            gap_time = expected_open_time
            while gap_time < open_time:
                yield _no_trade_candle(gap_time, previous_close)
                gap_time += 1000
        yield candle
        previous_close = float(candle.close)
        expected_open_time = open_time + 1000
        seen_trade_candle = True
    if seen_trade_candle and previous_close is not None:
        gap_time = expected_open_time
        while gap_time <= end_ms:
            yield _no_trade_candle(gap_time, previous_close)
            gap_time += 1000


def _download_to_temp(
    url: str,
    *,
    timeout: int,
    chunk_size: int = 1024 * 1024,
    progress: ArchiveProgress | None = None,
) -> tuple[Path, int, str]:
    """Copy one archive stream to an owned temporary file and hash its bytes.

    Args:
        url: Public ZIP archive URL.
        timeout: Request timeout in seconds.
        chunk_size: Read buffer size in bytes.
        progress: Optional observer of downloaded bytes and elapsed time.

    Returns:
        Temporary ZIP path, downloaded byte count and SHA-256 digest. The
        caller owns the completed path; the downloader cleans up on error.
    """
    digest = hashlib.sha256()
    handle = tempfile.NamedTemporaryFile(prefix="simple-ai-trading-binance-", suffix=".zip", delete=False)
    path = Path(handle.name)
    bytes_downloaded = 0
    started = time.monotonic()
    last_progress_at = started
    last_progress_bytes = 0
    try:
        with handle:
            with urlopen(url, timeout=timeout) as response:  # nosec B310 - official public archive URL
                headers = getattr(response, "headers", None)
                try:
                    total_bytes = int(headers.get("Content-Length", 0)) if headers is not None else 0
                except (TypeError, ValueError):
                    total_bytes = 0
                _emit_progress(
                    progress,
                    "download_started",
                    {
                        "bytes_downloaded": 0,
                        "content_length_bytes": max(0, total_bytes),
                        "elapsed_seconds": 0.0,
                    },
                )
                while True:
                    chunk = response.read(chunk_size)
                    if not chunk:
                        break
                    handle.write(chunk)
                    digest.update(chunk)
                    bytes_downloaded += len(chunk)
                    observed = time.monotonic()
                    if progress is not None and (
                        observed - last_progress_at >= 5.0
                        or bytes_downloaded - last_progress_bytes >= 64 * 1024 * 1024
                    ):
                        elapsed = max(observed - started, 1e-9)
                        _emit_progress(
                            progress,
                            "downloading",
                            {
                                "bytes_downloaded": bytes_downloaded,
                                "content_length_bytes": max(0, total_bytes),
                                "elapsed_seconds": elapsed,
                                "bytes_per_second": bytes_downloaded / elapsed,
                            },
                        )
                        last_progress_at = observed
                        last_progress_bytes = bytes_downloaded
    except Exception:
        try:
            path.unlink()
        except OSError:
            pass
        raise
    if progress is not None:
        elapsed = max(time.monotonic() - started, 0.0)
        _emit_progress(
            progress,
            "download_complete",
            {
                "bytes_downloaded": bytes_downloaded,
                "content_length_bytes": max(0, total_bytes),
                "elapsed_seconds": elapsed,
                "bytes_per_second": (
                    bytes_downloaded / elapsed if elapsed > 0.0 else 0.0
                ),
            },
        )
    return path, bytes_downloaded, digest.hexdigest()


def _checksum_url(url: str) -> str:
    """Derive the native checksum-sidecar URL.

    Args:
        url: Archive ZIP URL.

    Returns:
        URL with the published CHECKSUM suffix.
    """
    return f"{url}.CHECKSUM"


def _parse_checksum_text(text: str) -> str | None:
    """Read the SHA-256 token from the public checksum sidecar.

    Args:
        text: Decoded checksum response text.

    Returns:
        Lowercase digest, or None when no digest is present.
    """
    match = _CHECKSUM_PATTERN.search(text)
    return match.group("sha256").lower() if match else None


def _fetch_archive_checksum(url: str, *, timeout: int) -> str | None:
    """Read the published checksum if the sidecar is available.

    Args:
        url: Archive ZIP URL whose sidecar is requested.
        timeout: Request timeout in seconds.

    Returns:
        Lowercase SHA-256, or None when the sidecar cannot be read or parsed.
    """
    try:
        with urlopen(_checksum_url(url), timeout=timeout) as response:  # nosec B310 - official public archive URL
            return _parse_checksum_text(response.read(4096).decode("utf-8", errors="ignore"))
    except HTTPError as exc:
        if exc.code == 404:
            return None
        return None
    except (OSError, URLError, ValueError):
        return None


def ingest_archive_url(
    store: MarketDataStore,
    *,
    url: str,
    symbol: str,
    interval: str,
    market_type: str = "spot",
    data_type: str = "klines",
    period: str = "",
    timeout: int = 120,
    chunk_size: int = 10_000,
    force: bool = False,
    verify_checksum: bool = True,
    require_checksum: bool = False,
    fill_period_edges: bool = True,
    store_raw_agg_trades: bool = True,
    progress: ArchiveProgress | None = None,
) -> ArchiveIngestResult:
    """Ingest one Binance archive under its recorded series and checksum policy.

    Args:
        store: Destination market-data store.
        url: Archive ZIP URL.
        symbol: Exchange market symbol.
        interval: Destination candle interval.
        market_type: Destination market type.
        data_type: Archive product, klines or aggTrades.
        period: Optional archive period. A dated filename supplies its period.
        timeout: Request timeout in seconds.
        chunk_size: Number of rows to buffer per write.
        force: Download the archive again even if a completed receipt qualifies.
        verify_checksum: Read and compare the ZIP's SHA-256 sidecar.
        require_checksum: Require a verified current read or matching retained receipt.
        fill_period_edges: Carry a qualified price through empty seconds at period edges.
        store_raw_agg_trades: Persist raw aggregate trades alongside their candles.
        progress: Optional callback receiving ingestion progress.

    Returns:
        The ingestion or retained-skip receipt with counts and checksum status.

    Raises:
        ValueError: The archive product, filename period or checksum options conflict.
    """
    if require_checksum and not verify_checksum:
        raise ValueError("required archive checksums need checksum verification")
    filename_period = archive_url_period(url)
    period = str(period or "").strip()
    if filename_period:
        if period and period != filename_period:
            raise ValueError("archive period differs from its filename")
        period = filename_period
    symbol = symbol.upper()
    kind = _normalize_archive_data_type(data_type)
    if kind not in {"klines", "aggTrades"}:
        raise ValueError(
            f"{kind} is a tick-warehouse product and cannot be ingested as candles"
        )
    if kind == "aggTrades" and str(interval) != "1s":
        raise ValueError("aggTrades archive ingestion currently emits 1s candles; interval must be '1s'")
    records = store.archive_files(url=url)
    prior = records[0] if records else None
    url_matches = archive_url_matches_scope(
        url,
        symbol=symbol,
        interval=interval,
        market_type=market_type,
        data_type=kind,
        period=period,
    )
    retained_scope_matches = prior is None or (
        (prior.symbol, prior.market_type, prior.interval)
        == (symbol, market_type, interval)
        and (not prior.period or not period or prior.period == period)
    )
    retained_verified = (
        prior is not None
        and prior.period == period
        and prior.has_verified_checksum
        and (prior.rows_validated is not None or prior.has_candle_evidence)
    )
    if (
        url_matches
        and retained_scope_matches
        and not force
        and prior is not None
        and prior.status == "complete"
        and (not require_checksum or retained_verified)
    ):
        if progress is not None:
            _emit_progress(
                progress,
                "archive_skipped",
                {"symbol": symbol, "period": period, "url": url},
            )
        return ArchiveIngestResult(
            url=url,
            symbol=symbol,
            market_type=market_type,
            interval=interval,
            data_type=kind,
            period=period,
            status="skipped",
            rows_inserted=0,
            rows_read=0,
            bytes_downloaded=0,
            sha256=prior.sha256 if require_checksum else "",
            checksum_sha256=prior.checksum_sha256 if require_checksum else "",
            checksum_status="verified" if require_checksum else "skipped",
        )

    attempt_id = uuid4().hex
    if (
        not url_matches
        or not retained_scope_matches
        or not store.begin_archive_file(
            url=url,
            symbol=symbol,
            market_type=market_type,
            interval=interval,
            period=period,
            attempt_id=attempt_id,
        )
    ):
        error = (
            "archive URL belongs to a different series or period"
            if not url_matches and retained_scope_matches
            else "retained archive receipt belongs to a different series or period"
        )
        _emit_progress(
            progress,
            "archive_error",
            {"symbol": symbol, "period": period, "url": url, "error": error},
        )
        return ArchiveIngestResult(
            url=url,
            symbol=symbol,
            market_type=market_type,
            interval=interval,
            data_type=kind,
            period=period,
            status="error",
            rows_inserted=0,
            rows_read=0,
            bytes_downloaded=0,
            sha256="",
            error=error,
        )
    zip_path: Path | None = None
    rows_inserted = 0
    rows_validated = 0
    rows_read = 0
    bytes_downloaded = 0
    sha256 = ""
    checksum_sha256 = ""
    checksum_status = "unverified"
    ingest_started = time.monotonic()
    last_ingest_progress_at = ingest_started
    last_ingest_progress_rows = 0

    def archive_progress(phase: str, payload: Mapping[str, object]) -> None:
        """Attach this archive attempt's series identity to a progress report.

        Args:
            phase: Current archive processing phase.
            payload: Observed counters and timing fields.
        """
        _emit_progress(
            progress,
            phase,
            {
                "symbol": symbol,
                "period": period,
                "url": url,
                **payload,
            },
        )

    try:
        if progress is None:
            zip_path, bytes_downloaded, sha256 = _download_to_temp(
                url,
                timeout=timeout,
            )
        else:
            zip_path, bytes_downloaded, sha256 = _download_to_temp(
                url,
                timeout=timeout,
                progress=archive_progress,
            )
        if verify_checksum:
            checksum_sha256 = _fetch_archive_checksum(url, timeout=max(1, min(timeout, 30))) or ""
            if checksum_sha256:
                if checksum_sha256.lower() != sha256.lower():
                    checksum_status = "mismatch"
                    raise ValueError(
                        f"archive checksum mismatch expected={checksum_sha256.lower()} actual={sha256.lower()}"
                    )
                checksum_status = "verified"
            elif require_checksum:
                checksum_status = "missing"
                raise ValueError(f"archive checksum sidecar missing for {url}")
            else:
                checksum_status = "unavailable"
        period_bounds = _period_ms_bounds(period)
        native_origin_id = None
        if kind == "klines" and checksum_status == "verified":
            native_origin_id = store.register_native_archive_origin(
                url, attempt_id, sha256, checksum_sha256
            )
        batch_limit = max(1, int(chunk_size))
        batch: list[Candle] = []
        ingested_at_ms = int(time.time() * 1000)
        source = (
            "binance_public_archive_aggTrades"
            if kind == "aggTrades"
            else "binance_public_archive"
        )

        def store_candle_batch() -> None:
            """Publish the buffered candle batch under the current attempt lease.

            Batch counts advance only after the writer admits the rows. The function
            clears the buffer after successful storage.
            """
            nonlocal rows_inserted, rows_validated
            # The native ZIP iterator validates each row before it enters the batch.
            cleaned = (
                deduplicate_candles(batch)
                if kind == "klines"
                else clean_candles(batch, drop_unclosed=False)
            )
            with store.archive_write_transaction(url, attempt_id) as owned:
                if not owned:
                    raise RuntimeError(
                        "archive attempt was replaced before storing candles"
                    )
                rows_inserted += store.upsert_candles(
                    symbol,
                    market_type,
                    interval,
                    cleaned,
                    source=source,
                    ingested_at_ms=ingested_at_ms,
                    archive_origin_id=native_origin_id,
                )
            rows_validated += len(cleaned)
            batch.clear()

        if kind == "aggTrades":

            def _store_trades_while_streaming(
                trades: Iterable[AggTrade],
            ) -> Iterable[AggTrade]:
                """Retain raw trade batches while the candle projection consumes them.

                Args:
                    trades: Parsed native aggregate trade stream.

                Yields:
                    Each original trade in input order.

                Raises:
                    RuntimeError: The archive attempt no longer owns its write lease.
                """
                raw_batch: list[AggTrade] = []

                def store_raw_batch() -> bool:
                    """Write buffered aggregate trades under the current archive attempt.

                    Returns:
                        True after a successful write, or false when the attempt was replaced.
                    """
                    with store.archive_write_transaction(url, attempt_id) as owned:
                        if not owned:
                            raw_batch.clear()
                            return False
                        store.upsert_agg_trades(
                            symbol,
                            market_type,
                            raw_batch,
                            source=source,
                            ingested_at_ms=ingested_at_ms,
                        )
                    raw_batch.clear()
                    return True

                try:
                    for trade in trades:
                        raw_batch.append(trade)
                        if len(raw_batch) >= batch_limit and not store_raw_batch():
                            raise RuntimeError(
                                "archive attempt was replaced before storing raw trades"
                            )
                        yield trade
                finally:
                    if raw_batch:
                        store_raw_batch()

            archive_trades = _iter_zip_agg_trades(
                zip_path,
                symbol=symbol,
                market_type=market_type,
                period_bounds=period_bounds,
            )
            trade_iterable = (
                _store_trades_while_streaming(archive_trades)
                if store_raw_agg_trades
                else archive_trades
            )
            candle_iterable = _iter_agg_trade_candles(trade_iterable)
            if fill_period_edges and period_bounds is not None:
                period_start_ms, period_end_ms = period_bounds
                prior_candles = store.fetch_candles(
                    symbol,
                    market_type,
                    interval,
                    end_ms=period_start_ms - 1000,
                    limit=1,
                )
                prior_close = (
                    prior_candles[-1].close
                    if prior_candles and int(prior_candles[-1].open_time) == period_start_ms - 1000
                    else None
                )
                candle_iterable = _iter_period_bounded_agg_trade_candles(
                    candle_iterable,
                    start_ms=period_start_ms,
                    end_ms=period_end_ms,
                    prior_close=prior_close,
                )
        else:
            candle_iterable = _iter_zip_candles(zip_path, period_bounds=period_bounds)
        archive_progress(
            "ingest_started",
            {"bytes_downloaded": bytes_downloaded, "rows_read": 0, "rows_inserted": 0},
        )
        for candle in candle_iterable:
            rows_read += 1
            batch.append(candle)
            if len(batch) >= batch_limit:
                store_candle_batch()
                observed = time.monotonic()
                if (
                    observed - last_ingest_progress_at >= 5.0
                    or rows_read - last_ingest_progress_rows >= 1_000_000
                ):
                    archive_progress(
                        "ingesting",
                        {
                            "bytes_downloaded": bytes_downloaded,
                            "rows_read": rows_read,
                            "rows_inserted": rows_inserted,
                            "elapsed_seconds": observed - ingest_started,
                        },
                    )
                    last_ingest_progress_at = observed
                    last_ingest_progress_rows = rows_read
        if batch:
            store_candle_batch()
        if not store.complete_archive_file(
            url=url,
            status="complete",
            rows_inserted=rows_inserted,
            rows_validated=rows_validated,
            bytes_downloaded=bytes_downloaded,
            sha256=sha256,
            checksum_sha256=checksum_sha256,
            checksum_status=checksum_status,
            attempt_id=attempt_id,
            native_origin_id=native_origin_id,
        ):
            raise RuntimeError("archive attempt was replaced before completion")
        archive_progress(
            "archive_complete",
            {
                "bytes_downloaded": bytes_downloaded,
                "rows_read": rows_read,
                "rows_inserted": rows_inserted,
                "elapsed_seconds": time.monotonic() - ingest_started,
                "checksum_status": checksum_status,
            },
        )
        return ArchiveIngestResult(
            url=url,
            symbol=symbol,
            market_type=market_type,
            interval=interval,
            data_type=kind,
            period=period,
            status="complete",
            rows_inserted=rows_inserted,
            rows_read=rows_read,
            bytes_downloaded=bytes_downloaded,
            sha256=sha256,
            checksum_sha256=checksum_sha256,
            checksum_status=checksum_status,
        )
    except (OSError, ValueError, zipfile.BadZipFile, RuntimeError) as exc:
        store.complete_archive_file(
            url=url,
            status="error",
            rows_inserted=rows_inserted,
            rows_validated=rows_validated,
            bytes_downloaded=bytes_downloaded,
            sha256=sha256,
            checksum_sha256=checksum_sha256,
            checksum_status=checksum_status,
            error=str(exc)[:500],
            attempt_id=attempt_id,
        )
        archive_progress(
            "archive_error",
            {
                "bytes_downloaded": bytes_downloaded,
                "rows_read": rows_read,
                "rows_inserted": rows_inserted,
                "elapsed_seconds": time.monotonic() - ingest_started,
                "checksum_status": checksum_status,
                "error": str(exc)[:500],
            },
        )
        return ArchiveIngestResult(
            url=url,
            symbol=symbol,
            market_type=market_type,
            interval=interval,
            data_type=kind,
            period=period,
            status="error",
            rows_inserted=rows_inserted,
            rows_read=rows_read,
            bytes_downloaded=bytes_downloaded,
            sha256=sha256,
            checksum_sha256=checksum_sha256,
            checksum_status=checksum_status,
            error=str(exc)[:500],
        )
    finally:
        if zip_path is not None:
            try:
                zip_path.unlink()
            except OSError:
                pass


def ingest_archive_urls(
    *,
    db_path: str | Path,
    symbol: str,
    interval: str,
    urls: Sequence[str],
    market_type: str = "spot",
    data_type: str = "klines",
    timeout: int = 120,
    force: bool = False,
    verify_checksum: bool = True,
    require_checksum: bool = False,
    store_raw_agg_trades: bool = True,
    progress: ArchiveProgress | None = None,
) -> list[ArchiveIngestResult]:
    """Ingest a sequence of archive ZIPs for one market series.

    Args:
        db_path: Destination SQLite market-data path.
        symbol: Exchange market symbol.
        interval: Destination candle interval.
        urls: Archive ZIP URLs in import order.
        market_type: Spot or USD-M Futures.
        data_type: Archive product, klines or aggTrades.
        timeout: Request timeout in seconds.
        force: Recheck ZIPs that have completed receipts.
        verify_checksum: Compare downloaded ZIP bytes with their sidecar SHA-256.
        require_checksum: Require verified ZIP evidence.
        store_raw_agg_trades: Persist raw aggregate trades alongside their candles.
        progress: Optional callback receiving archive and batch progress.

    Returns:
        One ingest result per processed URL in input order.

    Raises:
        ValueError: An archive violates the product, period or checksum options.
    """
    results: list[ArchiveIngestResult] = []
    kind = _normalize_archive_data_type(data_type)
    with MarketDataStore(db_path) as store:
        for file_index, url in enumerate(urls, start=1):
            stem = Path(url).stem
            prefix = (
                f"{symbol.upper()}-aggTrades-"
                if kind == "aggTrades"
                else f"{symbol.upper()}-{_archive_interval_name(interval)}-"
            )
            period = archive_url_period(url) or (
                stem[len(prefix) :]
                if stem.startswith(prefix)
                else stem.rsplit("-", 1)[-1]
            )
            kwargs = {
                "url": url,
                "symbol": symbol,
                "interval": interval,
                "market_type": market_type,
                "data_type": kind,
                "period": period,
                "timeout": timeout,
                "force": force,
                "verify_checksum": verify_checksum,
                "require_checksum": require_checksum,
                "store_raw_agg_trades": store_raw_agg_trades,
            }
            if progress is None:
                result = ingest_archive_url(store, **kwargs)
            else:
                def file_progress(
                    phase: str,
                    payload: Mapping[str, object],
                    *,
                    current_index: int = file_index,
                ) -> None:
                    """Add the current file position to the archive progress report.

                    Args:
                        phase: Current per-file processing phase.
                        payload: Per-file counters, timings and status.
                        current_index: One-based index selected for this archive attempt.
                    """
                    _emit_progress(
                        progress,
                        phase,
                        {
                            "file_index": current_index,
                            "file_count": len(urls),
                            **payload,
                        },
                    )

                result = ingest_archive_url(store, progress=file_progress, **kwargs)
            results.append(result)
    return results


__all__ = [
    "ArchiveIngestResult",
    "ArchiveListingItem",
    "BINANCE_ARCHIVE_BASE_URL",
    "archive_listing_items_by_url",
    "archive_directory_url",
    "archive_file_url",
    "archive_listing_url",
    "archive_period_bounds_ms",
    "archive_url_matches_scope",
    "archive_period_in_range",
    "archive_url_period",
    "_checksum_url",
    "filter_archive_urls_by_period",
    "ingest_archive_url",
    "ingest_archive_urls",
    "list_archive_items",
    "list_archive_urls",
    "normalize_archive_timestamp_ms",
    "validate_archive_period_window",
]
