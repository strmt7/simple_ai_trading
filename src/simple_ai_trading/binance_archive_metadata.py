"""Pure archive series and UTC-period metadata shared by readers and ingesters."""

from __future__ import annotations

import calendar
from datetime import date, datetime, timezone
from pathlib import Path
import re
from typing import Sequence
from urllib.parse import urlparse


BINANCE_ARCHIVE_BASE_URL = "https://data.binance.vision/data"
_ARCHIVE_PERIOD_PATTERN = re.compile(r"-(?P<period>\d{4}-\d{2}(?:-\d{2})?)$")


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
    start_dt = datetime(
        start_date.year, start_date.month, start_date.day, tzinfo=timezone.utc
    )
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
    if (
        start_bounds is not None
        and end_bounds is not None
        and start_bounds[0] > end_bounds[1]
    ):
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
        if period and archive_period_in_range(
            period, start_period=start_period, end_period=end_period
        ):
            selected.append(url)
    return selected
