"""Checksummed Binance tick archives in a bounded embedded DuckDB warehouse."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import time
from typing import Callable, Iterator, Mapping, Sequence
from urllib.parse import urlparse
import zipfile

import duckdb
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .assets import is_supported_major_symbol, normalize_symbol
from .binance_archive import ArchiveListingItem, archive_file_url
from .json_contract import _is_native_sha256, decode_strict_json
from .microstructure_validation import nonnegative_native_integer
from .storage import _atomic_file_descriptor


TICK_WAREHOUSE_SCHEMA_VERSION = "binance-usdm-tick-v6"
BOOK_TICKER_FEATURE_BUILD_VERSION = "book-ticker-event-time-v1"
SUPPORTED_TICK_ARCHIVES = frozenset({"bookTicker", "trades", "bookDepth"})
_CHECKSUM_PATTERN = re.compile(r"^([0-9a-fA-F]{64})\s+\*?([^\r\n]+)$")
_MEMORY_LIMIT_PATTERN = re.compile(r"^[1-9][0-9]*(?:MB|GB)$", re.IGNORECASE)
_BOOK_TICKER_HEADER = (
    "update_id",
    "best_bid_price",
    "best_bid_qty",
    "best_ask_price",
    "best_ask_qty",
    "transaction_time",
    "event_time",
)
_TRADES_HEADER = ("id", "price", "qty", "quote_qty", "time", "is_buyer_maker")
_BOOK_DEPTH_HEADER = ("timestamp", "percentage", "depth", "notional")
_DAY_MS = 86_400_000
_UNIX_EPOCH_ORDINAL = date(1970, 1, 1).toordinal()
_MAX_CERTIFICATE_CALENDAR_DAYS = 36_600


ProgressCallback = Callable[[str, int, int | None], None]


def create_archive_http_session() -> requests.Session:
    """Create one retry-enabled session for a bounded archive-ingestion run.

    Returns:
        Caller-owned HTTP session with the configured retry and connection
        pool policy; creation itself makes no archive request.
    """

    retry = Retry(
        total=5,
        connect=5,
        read=5,
        status=5,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET", "HEAD"}),
        respect_retry_after_header=True,
        raise_on_status=False,
    )
    session = requests.Session()
    adapter = HTTPAdapter(max_retries=retry, pool_connections=2, pool_maxsize=2)
    session.mount("https://", adapter)
    return session


@dataclass(frozen=True)
class TickArchiveIngestResult:
    archive_id: str
    status: str
    symbol: str
    data_type: str
    period: str
    url: str
    archive_path: str
    source_sha256: str
    expected_sha256: str
    compressed_bytes: int
    uncompressed_bytes: int
    rows_read: int
    derived_rows: int
    first_exchange_time_ms: int | None
    last_exchange_time_ms: int | None
    invalid_rows: int
    duplicate_ids: int
    update_id_regressions: int
    event_time_regressions: int
    out_of_order_rows: int
    crossed_books: int
    error: str = ""

    def asdict(self) -> dict[str, object]:
        """Serialize one retained tick archive ingestion receipt.

        Returns:
            Fresh mapping of archive identity, status, byte counts, source
            digests, native clocks, row diagnostics and error detail.
        """
        return asdict(self)


def _corpus_types(values: Sequence[str], field: str) -> tuple[str, ...]:
    """Normalize native product names, preserving first occurrence order."""
    if (
        not isinstance(values, Sequence)
        or isinstance(values, (str, bytes, bytearray))
        or len(values) > _MAX_CERTIFICATE_CALENDAR_DAYS
        or any(type(value) is not str for value in values)
    ):
        raise ValueError(f"{field} must be an ordered sequence of product names")
    return tuple(dict.fromkeys(value.strip() for value in values))


def _epoch_utc_day(value: object, field: str) -> date:
    milliseconds = nonnegative_native_integer(value, field)
    ordinal = _UNIX_EPOCH_ORDINAL + milliseconds // _DAY_MS
    if ordinal > date.max.toordinal():
        raise ValueError(f"{field} exceeds the supported UTC calendar")
    return date.fromordinal(ordinal)


def _calendar_periods(first: date, last: date) -> Iterator[str]:
    start, end = first.toordinal(), last.toordinal()
    if end < start or end - start + 1 > _MAX_CERTIFICATE_CALENDAR_DAYS:
        raise ValueError(
            "corpus certificate calendar interval is reversed or exceeds its day bound"
        )
    for ordinal in range(start, end + 1):
        yield date.fromordinal(ordinal).isoformat()


def _terminal_digest(value: object, field: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(char not in "0123456789abcdefABCDEF" for char in value)
    ):
        raise ValueError(f"terminal holdout {field} is not a SHA-256 digest")
    return value.lower()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _archive_id(url: str, source_sha256: str) -> str:
    value = f"{url}\n{source_sha256.lower()}".encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def _calendar_day_from_period(period: str) -> date:
    if not isinstance(period, str):
        raise ValueError("tick archives require a daily YYYY-MM-DD period")
    try:
        parsed = date.fromisoformat(period)
    except ValueError as exc:
        raise ValueError("tick archives require a daily YYYY-MM-DD period") from exc
    if parsed.isoformat() != period:
        raise ValueError("tick archives require a daily YYYY-MM-DD period")
    return parsed


def _period_bounds_ms(period: str) -> tuple[int, int]:
    parsed = _calendar_day_from_period(period)
    start = (parsed.toordinal() - _UNIX_EPOCH_ORDINAL) * _DAY_MS
    return start, start + _DAY_MS - 1


def _canonical_sha256(value: object) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
        allow_nan=False,
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _listing_last_modified_ms(value: str) -> int | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return int(parsed.astimezone(timezone.utc).timestamp() * 1_000)


def _normalize_s3_etag(value: object) -> str:
    """Treat S3 entity tags as opaque version identifiers, not MD5 digests."""

    text = str(value or "").strip().strip('"').lower()
    if len(text) > 256 or any(ord(character) < 0x20 for character in text):
        raise ValueError("official archive inventory ETag is invalid")
    return text


def _inventory_snapshot_id(
    *,
    symbol: str,
    data_type: str,
    full_history: bool,
    scope_start_period: str,
    scope_end_period: str,
    listing_sha256: str,
) -> str:
    return _canonical_sha256(
        {
            "contract": "official-binance-daily-inventory-v2",
            "data_type": data_type,
            "full_history": bool(full_history),
            "listing_sha256": listing_sha256,
            "market_type": "futures",
            "scope_end_period": scope_end_period,
            "scope_start_period": scope_start_period,
            "symbol": symbol,
            "warehouse_schema_version": TICK_WAREHOUSE_SCHEMA_VERSION,
        }
    )


def _normalize_tick_request(symbol: str, data_type: str, period: str) -> tuple[str, str, str]:
    normalized_symbol = normalize_symbol(symbol)
    if not is_supported_major_symbol(normalized_symbol):
        raise ValueError(f"unsupported tick archive symbol: {normalized_symbol}")
    normalized_type = str(data_type or "").strip()
    if normalized_type not in SUPPORTED_TICK_ARCHIVES:
        raise ValueError(f"unsupported tick archive data_type: {normalized_type}")
    _period_bounds_ms(period)
    return normalized_symbol, normalized_type, period


def official_tick_archive_url(*, symbol: str, data_type: str, period: str) -> str:
    """Construct the canonical official USD-M daily tick archive identity.

    Args:
        symbol: Selected supported native futures symbol.
        data_type: Supported book ticker, raw trades or sampled-depth product.
        period: UTC calendar day in YYYY-MM-DD format.

    Returns:
        Canonical HTTPS archive URL for the selected product and day.

    Raises:
        ValueError: The symbol, data product or period is invalid.
    """
    symbol, data_type, period = _normalize_tick_request(symbol, data_type, period)
    return archive_file_url(
        symbol=symbol,
        interval="tick",
        period=period,
        market_type="futures",
        cadence="daily",
        data_type=data_type,
    )


def _validate_official_url(url: str, *, symbol: str, data_type: str, period: str) -> None:
    expected = official_tick_archive_url(symbol=symbol, data_type=data_type, period=period)
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != "data.binance.vision" or url != expected:
        raise ValueError(f"unexpected Binance archive URL: expected {expected}")


def _validate_response_version(
    response: requests.Response,
    *,
    expected_etag: str,
    expected_last_modified: str,
    label: str,
) -> None:
    """Compare optional frozen object-version metadata with native HTTP headers."""
    if not expected_etag and not expected_last_modified:
        return
    if (
        type(expected_etag) is not str
        or not _normalize_s3_etag(expected_etag)
        or type(expected_last_modified) is not str
        or not expected_last_modified
    ):
        raise ValueError(f"{label} frozen object-version metadata is incomplete")
    etag = response.headers.get("ETag")
    if type(etag) is not str or _normalize_s3_etag(etag) != _normalize_s3_etag(
        expected_etag
    ):
        raise ValueError(f"{label} ETag differs from frozen inventory")
    try:
        observed = parsedate_to_datetime(response.headers.get("Last-Modified", ""))
        expected = datetime.fromisoformat(expected_last_modified.replace("Z", "+00:00"))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} Last-Modified header is invalid") from exc
    if observed.tzinfo is None or expected.tzinfo is None or observed != expected:
        raise ValueError(f"{label} Last-Modified differs from frozen inventory")


def _parse_checksum(content: bytes, *, expected_filename: str) -> str:
    try:
        text = content.decode("ascii").strip()
    except UnicodeDecodeError as exc:
        raise ValueError("checksum object is not ASCII") from exc
    match = _CHECKSUM_PATTERN.fullmatch(text)
    if match is None or match.group(2) != expected_filename:
        raise ValueError("checksum object does not bind the requested archive filename")
    return match.group(1).lower()


def _fetch_checksum(
    session: requests.Session,
    url: str,
    *,
    timeout_seconds: float,
    expected_bytes: int = 0,
    expected_etag: str = "",
    expected_last_modified: str = "",
) -> str:
    """Fetch a strictly bounded checksum sidecar and bind its source identity."""
    _validate_archive_transfer_controls(
        timeout_seconds=timeout_seconds,
        expected_bytes=expected_bytes,
        max_download_bytes=4096,
        progress=None,
    )
    if (
        type(expected_etag) is not str
        or type(expected_last_modified) is not str
        or bool(expected_etag) != bool(expected_last_modified)
        or not callable(getattr(session, "get", None))
    ):
        raise ValueError("checksum request metadata or session differs")
    limit = expected_bytes or 4096
    content = bytearray()
    with session.get(
        f"{url}.CHECKSUM", stream=True, timeout=timeout_seconds
    ) as response:
        response.raise_for_status()
        declared = _response_content_length(response, maximum=limit)
        if expected_bytes and declared is not None and declared != expected_bytes:
            raise ValueError("checksum object size differs from frozen inventory")
        _validate_response_version(
            response,
            expected_etag=expected_etag,
            expected_last_modified=expected_last_modified,
            label="checksum object",
        )
        for chunk in response.iter_content(chunk_size=4096):
            if type(chunk) is not bytes or len(content) + len(chunk) > limit:
                raise ValueError("checksum object size or native body differs")
            content.extend(chunk)
    if (
        not content
        or (expected_bytes and len(content) != expected_bytes)
        or (declared is not None and len(content) != declared)
    ):
        raise ValueError("checksum object size differs from frozen inventory")
    return _parse_checksum(
        bytes(content), expected_filename=Path(urlparse(url).path).name
    )


def _normalize_listing_population(
    items: Sequence[object],
    *,
    symbol: str,
    data_type: str,
    require_complete: bool,
) -> tuple[dict[str, object], ...]:
    """Admit all native listing metadata before any retained warehouse work."""
    if (
        not isinstance(items, Sequence)
        or isinstance(items, (str, bytes, bytearray))
        or len(items) > _MAX_CERTIFICATE_CALENDAR_DAYS
    ):
        raise ValueError("official archive listing population is invalid")
    output = []
    seen_periods: set[str] = set()
    for item in items:
        if isinstance(item, Mapping):
            value = item
        elif type(item) is ArchiveListingItem:
            value = item.asdict()
        else:
            raise ValueError("official archive listing item must be a native record")
        period = value.get("period")
        url = value.get("url")
        size = value.get("size_bytes", 0)
        last_modified = value.get("last_modified", "")
        etag = value.get("etag", "")
        checksum_size = value.get("checksum_size_bytes", 0)
        checksum_last_modified = value.get("checksum_last_modified", "")
        checksum_etag = value.get("checksum_etag", "")
        if (
            any(
                type(text) is not str
                for text in (
                    period,
                    url,
                    last_modified,
                    etag,
                    checksum_last_modified,
                    checksum_etag,
                )
            )
            or type(size) is not int
            or not 0 <= size < 2**63
            or type(checksum_size) is not int
            or not 0 <= checksum_size <= 4096
        ):
            raise ValueError("official archive listing native fields differ")
        _period_bounds_ms(period)
        _validate_official_url(url, symbol=symbol, data_type=data_type, period=period)
        normalized_etag = _normalize_s3_etag(etag)
        normalized_checksum_etag = _normalize_s3_etag(checksum_etag)
        if (last_modified and _listing_last_modified_ms(last_modified) is None) or (
            checksum_last_modified
            and _listing_last_modified_ms(checksum_last_modified) is None
        ):
            raise ValueError("official archive listing timestamp metadata is invalid")
        if require_complete and (
            not size
            or not checksum_size
            or not last_modified
            or not checksum_last_modified
            or not normalized_etag
            or not normalized_checksum_etag
        ):
            raise ValueError(
                "official archive inventory lacks ZIP or CHECKSUM object metadata"
            )
        if period in seen_periods:
            raise ValueError(
                "official archive inventory contains duplicate periods or URLs"
            )
        seen_periods.add(period)
        output.append(
            {
                "period": period,
                "url": url,
                "expected_bytes": size,
                "last_modified": last_modified,
                "etag": normalized_etag,
                "checksum_expected_bytes": checksum_size,
                "checksum_last_modified": checksum_last_modified,
                "checksum_etag": normalized_checksum_etag,
            }
        )
    return tuple(output)


def _safe_archive_path(cache_root: Path, *, symbol: str, data_type: str, period: str) -> Path:
    filename = f"{symbol}-{data_type}-{period}.zip"
    return cache_root / "binance" / "usdm" / data_type / symbol / filename


def _validate_archive_transfer_controls(
    *,
    timeout_seconds: object,
    expected_bytes: object,
    max_download_bytes: object,
    progress: object,
) -> None:
    """Admit native bounded archive transfer controls before local or source work."""
    if type(timeout_seconds) not in (int, float) or not 1 <= timeout_seconds <= 900:
        raise ValueError("archive timeout must be native and within 1..900 seconds")
    if (
        type(max_download_bytes) is not int
        or not 0 < max_download_bytes < 2**63
        or type(expected_bytes) is not int
        or not 0 <= expected_bytes <= max_download_bytes
    ):
        raise ValueError("archive native compressed byte bounds differ")
    if progress is not None and not callable(progress):
        raise ValueError("archive progress callback must be callable")


def _response_content_length(
    response: requests.Response, *, maximum: int
) -> int | None:
    """Admit a bounded native declared HTTP body length when provided."""
    raw = response.headers.get("Content-Length")
    if raw is None:
        return None
    if type(raw) is not str:
        raise ValueError("archive response Content-Length is not native text")
    text = raw.strip()
    if not text or len(text) > 19 or not text.isascii() or not text.isdecimal():
        raise ValueError("archive response Content-Length is invalid")
    length = int(text)
    if not 0 < length <= maximum:
        raise ValueError("archive response Content-Length exceeds admitted bounds")
    return length


def _download_verified_archive(
    session: requests.Session,
    url: str,
    destination: Path,
    *,
    expected_sha256: str,
    timeout_seconds: float,
    expected_bytes: int = 0,
    expected_etag: str = "",
    expected_last_modified: str = "",
    max_download_bytes: int = 8 * 1024**3,
    progress: ProgressCallback | None = None,
) -> tuple[int, str]:
    _validate_archive_transfer_controls(
        timeout_seconds=timeout_seconds,
        expected_bytes=expected_bytes,
        max_download_bytes=max_download_bytes,
        progress=progress,
    )
    if not _is_native_sha256(expected_sha256):
        raise ValueError("archive expected SHA-256 must be native lowercase text")
    if (
        type(expected_etag) is not str
        or type(expected_last_modified) is not str
        or bool(expected_etag) != bool(expected_last_modified)
        or (
            expected_etag
            and (
                not _normalize_s3_etag(expected_etag)
                or _listing_last_modified_ms(expected_last_modified) is None
            )
        )
    ):
        raise ValueError("archive frozen object-version metadata differs")
    if destination.is_symlink():
        raise ValueError("archive destination cannot be a symlink")
    byte_limit = expected_bytes or max_download_bytes
    if destination.exists():
        size = destination.stat().st_size
        if (
            not destination.is_file()
            or not 0 < size <= byte_limit
            or (expected_bytes and size != expected_bytes)
        ):
            raise ValueError("cached archive size differs from admitted bounds")
        existing_hash = _sha256_file(destination)
        if existing_hash != expected_sha256:
            raise ValueError(
                "cached archive checksum differs; retained evidence was preserved"
            )
        if progress is not None:
            progress("archive-cache-hit", size, size)
        return size, existing_hash
    if not callable(getattr(session, "get", None)):
        raise ValueError("archive request session must support requests")
    digest = hashlib.sha256()
    downloaded = 0
    with _atomic_file_descriptor(
        destination, None, replace_existing=False
    ) as descriptor:
        with session.get(
            url, stream=True, timeout=max(1.0, timeout_seconds)
        ) as response:
            response.raise_for_status()
            _validate_response_version(
                response,
                expected_etag=expected_etag,
                expected_last_modified=expected_last_modified,
                label="archive object",
            )
            response_length = _response_content_length(response, maximum=byte_limit)
            if (
                expected_bytes
                and response_length is not None
                and response_length != expected_bytes
            ):
                raise ValueError(
                    "archive response Content-Length differs from frozen inventory"
                )
            with os.fdopen(descriptor, "wb", closefd=False) as handle:
                for chunk in response.iter_content(chunk_size=8 * 1024 * 1024):
                    if type(chunk) is not bytes:
                        raise ValueError("archive response chunk must be native bytes")
                    if not chunk:
                        continue
                    downloaded += len(chunk)
                    if downloaded > byte_limit:
                        raise ValueError(
                            f"archive exceeded bounded download size: {downloaded}>{byte_limit}"
                        )
                    handle.write(chunk)
                    digest.update(chunk)
                    if progress is not None:
                        progress("archive-download", downloaded, response_length or expected_bytes or None)
                handle.flush()
                os.fsync(handle.fileno())
        if (
            downloaded <= 0
            or (expected_bytes and downloaded != expected_bytes)
            or (response_length is not None and downloaded != response_length)
        ):
            raise ValueError("archive downloaded size differs from frozen inventory")
        actual_sha256 = digest.hexdigest()
        if actual_sha256 != expected_sha256:
            raise ValueError(
                f"archive checksum mismatch expected={expected_sha256} actual={actual_sha256}"
            )
    return downloaded, actual_sha256


def _expected_header(data_type: str) -> tuple[str, ...]:
    if data_type == "bookTicker":
        return _BOOK_TICKER_HEADER
    if data_type == "trades":
        return _TRADES_HEADER
    if data_type == "bookDepth":
        return _BOOK_DEPTH_HEADER
    raise ValueError(f"unsupported tick archive data_type: {data_type}")


def _inspect_zip(path: Path, *, data_type: str, max_uncompressed_bytes: int) -> tuple[zipfile.ZipInfo, bool]:
    expected_header = _expected_header(data_type)
    with zipfile.ZipFile(path) as archive:
        members = [item for item in archive.infolist() if not item.is_dir()]
        if len(members) != 1:
            raise ValueError(f"archive must contain exactly one data file, found {len(members)}")
        member = members[0]
        member_path = Path(member.filename)
        if member_path.name != member.filename or member_path.suffix.lower() != ".csv":
            raise ValueError(f"unsafe or unexpected ZIP member: {member.filename}")
        if member.flag_bits & 0x1:
            raise ValueError("encrypted ZIP members are not supported")
        if member.file_size <= 0 or member.file_size > max(1, int(max_uncompressed_bytes)):
            raise ValueError(
                f"archive uncompressed size outside bounds: {member.file_size}"
            )
        if member.compress_size <= 0 or member.file_size / member.compress_size > 200.0:
            raise ValueError("archive compression ratio exceeds safety bound")
        with archive.open(member) as raw:
            first_line = raw.readline(16 * 1024)
        try:
            columns = tuple(
                item.strip().lower() for item in first_line.decode("utf-8-sig").strip().split(",")
            )
        except UnicodeDecodeError as exc:
            raise ValueError("archive CSV header is not UTF-8") from exc
        has_header = columns == expected_header
        if not has_header:
            if data_type != "trades" or len(columns) != len(expected_header):
                raise ValueError(
                    f"unexpected {data_type} CSV header: {','.join(columns[:10])}"
                )
            try:
                int(columns[0])
                float(columns[1])
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(
                    f"unexpected {data_type} CSV header: {','.join(columns[:10])}"
                ) from exc
        return member, has_header


def _extract_member(path: Path, member: zipfile.ZipInfo, destination: Path) -> None:
    temporary = destination.with_suffix(destination.suffix + ".part")
    try:
        temporary.unlink()
    except FileNotFoundError:
        pass
    try:
        with zipfile.ZipFile(path) as archive, archive.open(member) as source, temporary.open("xb") as target:
            shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
            target.flush()
            os.fsync(target.fileno())
        temporary.replace(destination)
    except Exception:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise


def _lock_file_identity(stat_result: os.stat_result) -> tuple[int, int]:
    return stat_result.st_dev, stat_result.st_ino


def _unlink_owned_lock(path: Path, identity: tuple[int, int]) -> None:
    """Remove only a lock name still referring to this operation's file."""
    try:
        current = _lock_file_identity(path.stat(follow_symlinks=False))
    except FileNotFoundError:
        return
    if current == identity:
        path.unlink()


def _read_writer_lock(path: Path) -> tuple[dict[str, object], tuple[int, int]]:
    """Read a bounded native lock receipt without interpreting ambiguous fields."""
    if path.is_symlink() or not path.is_file():
        raise ValueError("writer lock is not a regular local file")
    with path.open("rb") as handle:
        before = os.fstat(handle.fileno())
        raw = handle.read(501)
        after = os.fstat(handle.fileno())
    identity = _lock_file_identity(before)
    current = path.stat(follow_symlinks=False)
    if len(raw) > 500 or any(
        _lock_file_identity(item) != identity
        or item.st_size != len(raw)
        or item.st_mtime_ns != before.st_mtime_ns
        for item in (before, after, current)
    ):
        raise ValueError("writer lock evidence is oversized or changed")
    value = decode_strict_json(raw.decode("utf-8"))
    if (
        not isinstance(value, dict)
        or set(value) != {"pid", "host", "started_at_ms"}
        or type(value["pid"]) is not int
        or not 0 < value["pid"] < 2**31
        or type(value["host"]) is not str
        or not value["host"]
        or type(value["started_at_ms"]) is not int
        or not 0 <= value["started_at_ms"] < 2**63
    ):
        raise ValueError("writer lock native receipt differs")
    return value, identity


def _recover_stale_writer_lock(
    lock_path: Path,
    *,
    identity: tuple[int, int],
    expected: dict[str, object],
) -> int:
    """Serialize stale recovery while preserving competing lock identities."""
    recovery = lock_path.with_name(f"{lock_path.name}.recovery")
    guard = os.open(recovery, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    guard_identity = _lock_file_identity(os.fstat(guard))
    descriptor: int | None = None
    body_error: BaseException | None = None
    try:
        current, current_identity = _read_writer_lock(lock_path)
        if current != expected or current_identity != identity:
            raise RuntimeError("writer lock changed before stale recovery")
        stale = lock_path.with_name(
            f"{lock_path.name}.stale-{time.time_ns()}-{os.getpid()}"
        )
        lock_path.rename(stale)
        descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except BaseException as error:
        body_error = error
        raise
    finally:
        try:
            os.close(guard)
            _unlink_owned_lock(recovery, guard_identity)
        except OSError as cleanup_error:
            if descriptor is not None:
                try:
                    owned = _lock_file_identity(os.fstat(descriptor))
                    os.close(descriptor)
                    _unlink_owned_lock(lock_path, owned)
                except OSError as secondary:
                    cleanup_error.add_note(
                        f"New writer lock cleanup failed: {secondary}"
                    )
            if body_error is None:
                raise
            body_error.add_note(f"Stale recovery guard cleanup failed: {cleanup_error}")
    assert descriptor is not None
    return descriptor


@contextmanager
def _exclusive_operation_lock(lock_path: Path) -> Iterator[None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "started_at_ms": int(time.time() * 1000),
        },
        sort_keys=True,
    ).encode("utf-8")
    try:
        descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        try:
            existing, identity = _read_writer_lock(lock_path)
        except (OSError, UnicodeError, ValueError, RecursionError) as invalid:
            raise RuntimeError(
                "tick warehouse writer lock has unverified local evidence"
            ) from invalid
        age_ms = int(time.time() * 1000) - existing["started_at_ms"]
        if (
            existing["host"] == socket.gethostname()
            and age_ms >= 30_000
            and not _pid_is_running(existing["pid"])
        ):
            try:
                descriptor = _recover_stale_writer_lock(
                    lock_path, identity=identity, expected=existing
                )
            except (OSError, RuntimeError, ValueError) as recovery_exc:
                raise RuntimeError(
                    "could not recover verified stale tick warehouse writer lock"
                ) from recovery_exc
        else:
            raise RuntimeError("tick warehouse writer is already active") from exc
    identity = _lock_file_identity(os.fstat(descriptor))
    body_error: BaseException | None = None
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        yield
    except BaseException as error:
        body_error = error
        raise
    finally:
        try:
            _unlink_owned_lock(lock_path, identity)
        except OSError as cleanup_error:
            if body_error is None:
                raise
            body_error.add_note(f"Owned warehouse lock cleanup failed: {cleanup_error}")


def _pid_is_running(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        process_query_limited_information = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(  # type: ignore[attr-defined]
            process_query_limited_information,
            False,
            int(pid),
        )
        if not handle:
            return False
        ctypes.windll.kernel32.CloseHandle(handle)  # type: ignore[attr-defined]
        return True
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class MicrostructureWarehouse:
    """One-writer, compressed tick warehouse for public Binance futures archives."""

    def __init__(
        self,
        path: str | Path = "data/microstructure.duckdb",
        *,
        cache_root: str | Path = "data/archive-cache",
        memory_limit: str = "8GB",
        threads: int = 8,
        read_only: bool = False,
    ) -> None:
        if type(memory_limit) is not str or not _MEMORY_LIMIT_PATTERN.fullmatch(
            memory_limit.strip()
        ):
            raise ValueError(
                "memory_limit must be a native positive integer followed by MB or GB"
            )
        if type(threads) is not int or not 1 <= threads <= 32:
            raise ValueError("warehouse threads must be a native integer in 1..32")
        if type(read_only) is not bool:
            raise ValueError("warehouse read_only must be a native boolean")
        self.path = Path(path)
        self.cache_root = Path(cache_root)
        self.memory_limit = memory_limit.strip().upper()
        self.threads = threads
        self.read_only = read_only
        self._conn: duckdb.DuckDBPyConnection | None = None
        self._reconciled = False

    def connect(self) -> duckdb.DuckDBPyConnection:
        """Open or reuse the warehouse's owned DuckDB connection.

        Returns:
            Configured UTC connection using the selected storage and read-only
            policy. A writable first open initializes the required schema.

        Raises:
            FileNotFoundError: The requested read-only database does not exist.
            duckdb.Error: Database opening or connection configuration fails.
        """
        if self._conn is None:
            if self.read_only:
                if not self.path.is_file():
                    raise FileNotFoundError(f"read-only warehouse does not exist: {self.path}")
            else:
                self.path.parent.mkdir(parents=True, exist_ok=True)
            conn = duckdb.connect(str(self.path), read_only=self.read_only)
            self._conn = conn
            try:
                conn.execute(f"SET memory_limit='{self.memory_limit}'")
                conn.execute(f"SET threads={self.threads}")
                conn.execute("SET TimeZone='UTC'")
                conn.execute("SET preserve_insertion_order=false")
                if not self.read_only:
                    self._init_schema()
            except BaseException as error:
                self._conn = None
                self._reconciled = False
                try:
                    conn.close()
                except BaseException as cleanup_error:
                    error.add_note(
                        f"Warehouse connection close failed: {cleanup_error}"
                    )
                raise
        return self._conn

    def close(self) -> None:
        """Close the owned warehouse connection if it is open.

        A subsequent call to connect opens a new connection under the
        same configured storage and read-only policy.
        """
        conn, self._conn = self._conn, None
        self._reconciled = False
        if conn is not None:
            conn.close()

    def __enter__(self) -> "MicrostructureWarehouse":
        self.connect()
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    def _init_schema(self) -> None:
        conn = self._conn
        if conn is None:
            raise RuntimeError("warehouse connection is not available")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS archive_manifest (
                archive_id VARCHAR PRIMARY KEY,
                schema_version VARCHAR NOT NULL,
                provider VARCHAR NOT NULL,
                market_type VARCHAR NOT NULL,
                symbol VARCHAR NOT NULL,
                data_type VARCHAR NOT NULL,
                period VARCHAR NOT NULL,
                url VARCHAR NOT NULL,
                archive_path VARCHAR NOT NULL,
                status VARCHAR NOT NULL,
                is_current BOOLEAN NOT NULL,
                expected_bytes UBIGINT NOT NULL,
                compressed_bytes UBIGINT NOT NULL,
                uncompressed_bytes UBIGINT NOT NULL,
                source_sha256 VARCHAR NOT NULL,
                expected_sha256 VARCHAR NOT NULL,
                checksum_status VARCHAR NOT NULL,
                rows_read UBIGINT NOT NULL,
                derived_rows UBIGINT NOT NULL,
                first_exchange_time_ms BIGINT,
                last_exchange_time_ms BIGINT,
                invalid_rows UBIGINT NOT NULL,
                duplicate_ids UBIGINT NOT NULL,
                update_id_regressions UBIGINT NOT NULL,
                event_time_regressions UBIGINT NOT NULL,
                out_of_order_rows UBIGINT NOT NULL,
                crossed_books UBIGINT NOT NULL,
                ingested_at_ms BIGINT NOT NULL,
                error VARCHAR NOT NULL,
                official_etag VARCHAR NOT NULL DEFAULT '',
                checksum_object_size_bytes UBIGINT NOT NULL DEFAULT 0,
                checksum_last_modified VARCHAR NOT NULL DEFAULT '',
                checksum_etag VARCHAR NOT NULL DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS archive_inventory_snapshot (
                snapshot_id VARCHAR PRIMARY KEY,
                schema_version VARCHAR NOT NULL,
                provider VARCHAR NOT NULL,
                market_type VARCHAR NOT NULL,
                symbol VARCHAR NOT NULL,
                data_type VARCHAR NOT NULL,
                full_history BOOLEAN NOT NULL,
                scope_start_period VARCHAR NOT NULL,
                scope_end_period VARCHAR NOT NULL,
                item_count UINTEGER NOT NULL,
                first_period VARCHAR NOT NULL,
                last_period VARCHAR NOT NULL,
                listing_sha256 VARCHAR NOT NULL,
                observed_at_ms BIGINT NOT NULL,
                is_current BOOLEAN NOT NULL
            );

            CREATE TABLE IF NOT EXISTS archive_inventory_item (
                snapshot_id VARCHAR NOT NULL,
                symbol VARCHAR NOT NULL,
                data_type VARCHAR NOT NULL,
                period VARCHAR NOT NULL,
                url VARCHAR NOT NULL,
                expected_bytes UBIGINT NOT NULL,
                last_modified VARCHAR NOT NULL,
                etag VARCHAR NOT NULL DEFAULT '',
                checksum_expected_bytes UBIGINT NOT NULL DEFAULT 0,
                checksum_last_modified VARCHAR NOT NULL DEFAULT '',
                checksum_etag VARCHAR NOT NULL DEFAULT '',
                PRIMARY KEY (snapshot_id, period)
            );

            CREATE TABLE IF NOT EXISTS book_ticker_raw (
                archive_id VARCHAR NOT NULL,
                symbol VARCHAR NOT NULL,
                update_id UBIGINT NOT NULL,
                bid_price DOUBLE NOT NULL,
                bid_qty DOUBLE NOT NULL,
                ask_price DOUBLE NOT NULL,
                ask_qty DOUBLE NOT NULL,
                transaction_time_ms BIGINT NOT NULL,
                event_time_ms BIGINT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS trade_raw (
                archive_id VARCHAR NOT NULL,
                symbol VARCHAR NOT NULL,
                trade_id UBIGINT NOT NULL,
                price DOUBLE NOT NULL,
                qty DOUBLE NOT NULL,
                quote_qty DOUBLE NOT NULL,
                trade_time_ms BIGINT NOT NULL,
                buyer_is_maker BOOLEAN NOT NULL
            );

            CREATE TABLE IF NOT EXISTS book_depth_aggregate_raw (
                archive_id VARCHAR NOT NULL,
                symbol VARCHAR NOT NULL,
                timestamp_ms BIGINT NOT NULL,
                percentage DECIMAL(4,2) NOT NULL,
                depth DOUBLE NOT NULL,
                notional DOUBLE NOT NULL
            );

            CREATE TABLE IF NOT EXISTS book_ticker_feature_1s (
                build_id VARCHAR NOT NULL,
                symbol VARCHAR NOT NULL,
                second_ms BIGINT NOT NULL,
                open_mid DOUBLE NOT NULL,
                high_mid DOUBLE NOT NULL,
                low_mid DOUBLE NOT NULL,
                close_mid DOUBLE NOT NULL,
                close_bid DOUBLE NOT NULL,
                close_ask DOUBLE NOT NULL,
                close_bid_qty DOUBLE NOT NULL,
                close_ask_qty DOUBLE NOT NULL,
                event_weighted_spread_bps DOUBLE NOT NULL,
                max_spread_bps DOUBLE NOT NULL,
                event_weighted_l1_imbalance DOUBLE NOT NULL,
                close_l1_imbalance DOUBLE NOT NULL,
                event_weighted_microprice_offset_bps DOUBLE NOT NULL,
                quote_updates UINTEGER NOT NULL,
                event_delay_p50_ms DOUBLE NOT NULL,
                event_delay_p99_ms DOUBLE NOT NULL,
                event_delay_max_ms BIGINT NOT NULL,
                first_event_time_ms BIGINT NOT NULL,
                last_event_time_ms BIGINT NOT NULL,
                last_transaction_time_ms BIGINT NOT NULL,
                source_archive_count UINTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS book_ticker_feature_build_audit (
                build_id VARCHAR PRIMARY KEY,
                schema_version VARCHAR NOT NULL,
                feature_build_version VARCHAR NOT NULL,
                availability_clock VARCHAR NOT NULL,
                symbol VARCHAR NOT NULL,
                status VARCHAR NOT NULL,
                is_current BOOLEAN NOT NULL,
                manifest_fingerprint VARCHAR NOT NULL,
                source_archive_count UINTEGER NOT NULL,
                source_manifest_rows UBIGINT NOT NULL,
                source_raw_rows UBIGINT NOT NULL,
                first_transaction_time_ms BIGINT,
                last_transaction_time_ms BIGINT,
                first_event_time_ms BIGINT,
                last_event_time_ms BIGINT,
                feature_rows UBIGINT NOT NULL,
                first_feature_second_ms BIGINT,
                last_feature_second_ms BIGINT,
                duplicate_seconds UBIGINT NOT NULL,
                invalid_feature_rows UBIGINT NOT NULL,
                quote_update_sum UBIGINT NOT NULL,
                built_at_ms BIGINT NOT NULL,
                error VARCHAR NOT NULL
            );

            CREATE TABLE IF NOT EXISTS terminal_holdout_audit (
                reservation_id VARCHAR PRIMARY KEY,
                symbol VARCHAR NOT NULL,
                first_utc_day BIGINT NOT NULL,
                last_utc_day BIGINT NOT NULL,
                candidate_sha256 VARCHAR NOT NULL,
                source_manifest_fingerprint VARCHAR NOT NULL,
                source_feature_build_id VARCHAR NOT NULL,
                feature_version VARCHAR NOT NULL,
                model_schema_version VARCHAR NOT NULL,
                prequential_report_sha256 VARCHAR NOT NULL,
                status VARCHAR NOT NULL,
                reserved_at_ms BIGINT NOT NULL,
                completed_at_ms BIGINT,
                result_status VARCHAR NOT NULL,
                error VARCHAR NOT NULL
            );

            CREATE TABLE IF NOT EXISTS book_ticker_path_1s (
                archive_id VARCHAR NOT NULL,
                symbol VARCHAR NOT NULL,
                second_ms BIGINT NOT NULL,
                min_bid DOUBLE NOT NULL,
                max_bid DOUBLE NOT NULL,
                close_bid DOUBLE NOT NULL,
                min_ask DOUBLE NOT NULL,
                max_ask DOUBLE NOT NULL,
                close_ask DOUBLE NOT NULL
            );

            CREATE TABLE IF NOT EXISTS book_ticker_100ms (
                archive_id VARCHAR NOT NULL,
                symbol VARCHAR NOT NULL,
                bucket_ms BIGINT NOT NULL,
                min_bid DOUBLE NOT NULL,
                max_bid DOUBLE NOT NULL,
                close_bid DOUBLE NOT NULL,
                close_bid_qty DOUBLE NOT NULL,
                min_ask DOUBLE NOT NULL,
                max_ask DOUBLE NOT NULL,
                close_ask DOUBLE NOT NULL,
                close_ask_qty DOUBLE NOT NULL,
                last_transaction_time_ms BIGINT NOT NULL,
                last_event_time_ms BIGINT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS trade_1s (
                archive_id VARCHAR NOT NULL,
                symbol VARCHAR NOT NULL,
                second_ms BIGINT NOT NULL,
                open DOUBLE NOT NULL,
                high DOUBLE NOT NULL,
                low DOUBLE NOT NULL,
                close DOUBLE NOT NULL,
                base_volume DOUBLE NOT NULL,
                quote_volume DOUBLE NOT NULL,
                aggressive_buy_volume DOUBLE NOT NULL,
                aggressive_sell_volume DOUBLE NOT NULL,
                trade_imbalance DOUBLE NOT NULL,
                trade_count UINTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS orphan_reconciliation_audit (
                reconciled_at_ms BIGINT NOT NULL,
                table_name VARCHAR NOT NULL,
                archive_id VARCHAR NOT NULL,
                row_count UBIGINT NOT NULL,
                reason VARCHAR NOT NULL
            );

            CREATE OR REPLACE VIEW current_book_ticker_raw AS
                SELECT q.* FROM book_ticker_raw q
                JOIN archive_manifest m USING (archive_id)
                WHERE m.status = 'complete' AND m.is_current;
            CREATE OR REPLACE VIEW current_trade_raw AS
                SELECT t.* FROM trade_raw t
                JOIN archive_manifest m USING (archive_id)
                WHERE m.status = 'complete' AND m.is_current;
            CREATE OR REPLACE VIEW current_book_depth_aggregate_raw AS
                SELECT d.* FROM book_depth_aggregate_raw d
                JOIN archive_manifest m USING (archive_id)
                WHERE m.status = 'complete' AND m.is_current;
            CREATE OR REPLACE VIEW current_book_depth_snapshots AS
                WITH pivoted AS (
                    SELECT
                        symbol,
                        timestamp_ms,
                        max(depth) FILTER (WHERE percentage = -0.20) AS bid_depth_0_2,
                        max(depth) FILTER (WHERE percentage = 0.20) AS ask_depth_0_2,
                        max(notional) FILTER (WHERE percentage = -0.20) AS bid_notional_0_2,
                        max(notional) FILTER (WHERE percentage = 0.20) AS ask_notional_0_2,
                        max(depth) FILTER (WHERE percentage = -1.00) AS bid_depth_1,
                        max(depth) FILTER (WHERE percentage = 1.00) AS ask_depth_1,
                        max(notional) FILTER (WHERE percentage = -1.00) AS bid_notional_1,
                        max(notional) FILTER (WHERE percentage = 1.00) AS ask_notional_1,
                        max(depth) FILTER (WHERE percentage = -5.00) AS bid_depth_5,
                        max(depth) FILTER (WHERE percentage = 5.00) AS ask_depth_5,
                        max(notional) FILTER (WHERE percentage = -5.00) AS bid_notional_5,
                        max(notional) FILTER (WHERE percentage = 5.00) AS ask_notional_5,
                        count(*) AS band_count
                    FROM current_book_depth_aggregate_raw
                    GROUP BY symbol, timestamp_ms
                )
                SELECT
                    *,
                    (bid_depth_0_2 - ask_depth_0_2)
                        / nullif(bid_depth_0_2 + ask_depth_0_2, 0) AS depth_imbalance_0_2,
                    (bid_depth_1 - ask_depth_1)
                        / nullif(bid_depth_1 + ask_depth_1, 0) AS depth_imbalance_1,
                    (bid_depth_5 - ask_depth_5)
                        / nullif(bid_depth_5 + ask_depth_5, 0) AS depth_imbalance_5
                FROM pivoted
                WHERE band_count IN (10, 12);
            CREATE OR REPLACE VIEW current_book_ticker_1s AS
                SELECT
                    q.symbol, q.second_ms, q.open_mid, q.high_mid, q.low_mid,
                    q.close_mid, q.close_bid, q.close_ask, q.close_bid_qty,
                    q.close_ask_qty, q.event_weighted_spread_bps,
                    q.max_spread_bps, q.event_weighted_l1_imbalance,
                    q.close_l1_imbalance, q.event_weighted_microprice_offset_bps,
                    q.quote_updates, q.event_delay_p50_ms, q.event_delay_p99_ms,
                    q.event_delay_max_ms, q.first_event_time_ms,
                    q.last_event_time_ms, q.last_transaction_time_ms,
                    q.source_archive_count
                FROM book_ticker_feature_1s q
                JOIN book_ticker_feature_build_audit a USING (build_id, symbol)
                WHERE a.status = 'complete' AND a.is_current;
            CREATE OR REPLACE VIEW current_book_ticker_path_1s AS
                SELECT q.* FROM book_ticker_path_1s q
                JOIN archive_manifest m USING (archive_id)
                WHERE m.status = 'complete' AND m.is_current;
            CREATE OR REPLACE VIEW current_book_ticker_100ms AS
                SELECT q.*, q.bucket_ms + 100 AS available_time_ms
                FROM book_ticker_100ms q
                JOIN archive_manifest m USING (archive_id)
                WHERE m.status = 'complete' AND m.is_current;
            CREATE OR REPLACE VIEW current_trade_1s AS
                SELECT t.* FROM trade_1s t
                JOIN archive_manifest m USING (archive_id)
                WHERE m.status = 'complete' AND m.is_current;
            CREATE OR REPLACE VIEW current_trade_depth_1s AS
                SELECT
                    t.*,
                    d.timestamp_ms AS depth_time_ms,
                    t.second_ms - d.timestamp_ms AS depth_age_ms,
                    d.bid_depth_0_2, d.ask_depth_0_2,
                    d.bid_notional_0_2, d.ask_notional_0_2,
                    d.bid_depth_1, d.ask_depth_1,
                    d.bid_notional_1, d.ask_notional_1,
                    d.bid_depth_5, d.ask_depth_5,
                    d.bid_notional_5, d.ask_notional_5,
                    d.depth_imbalance_0_2,
                    d.depth_imbalance_1,
                    d.depth_imbalance_5
                FROM current_trade_1s t
                ASOF LEFT JOIN current_book_depth_snapshots d
                  ON t.symbol = d.symbol AND t.second_ms >= d.timestamp_ms;
            CREATE OR REPLACE VIEW microstructure_1s AS
                SELECT
                    q.symbol,
                    q.second_ms,
                    q.open_mid,
                    q.high_mid,
                    q.low_mid,
                    q.close_mid,
                    q.close_bid,
                    q.close_ask,
                    q.close_bid_qty,
                    q.close_ask_qty,
                    q.event_weighted_spread_bps,
                    q.max_spread_bps,
                    q.event_weighted_l1_imbalance,
                    q.close_l1_imbalance,
                    q.event_weighted_microprice_offset_bps,
                    q.quote_updates,
                    q.event_delay_p50_ms,
                    q.event_delay_p99_ms,
                    q.event_delay_max_ms,
                    t.open AS trade_open,
                    t.high AS trade_high,
                    t.low AS trade_low,
                    t.close AS trade_close,
                    t.base_volume,
                    t.quote_volume,
                    t.aggressive_buy_volume,
                    t.aggressive_sell_volume,
                    t.trade_imbalance,
                    t.trade_count
                FROM current_book_ticker_1s q
                LEFT JOIN current_trade_1s t USING (symbol, second_ms);
            """
        )
        manifest_columns = {
            str(row[1]) for row in conn.execute("PRAGMA table_info('archive_manifest')").fetchall()
        }
        if "update_id_regressions" not in manifest_columns:
            conn.execute(
                "ALTER TABLE archive_manifest ADD COLUMN update_id_regressions UBIGINT DEFAULT 0"
            )
        if "event_time_regressions" not in manifest_columns:
            conn.execute(
                "ALTER TABLE archive_manifest ADD COLUMN event_time_regressions UBIGINT DEFAULT 0"
            )
        manifest_metadata_columns = {
            "official_etag": "VARCHAR DEFAULT ''",
            "checksum_object_size_bytes": "UBIGINT DEFAULT 0",
            "checksum_last_modified": "VARCHAR DEFAULT ''",
            "checksum_etag": "VARCHAR DEFAULT ''",
        }
        for name, definition in manifest_metadata_columns.items():
            if name not in manifest_columns:
                conn.execute(
                    f"ALTER TABLE archive_manifest ADD COLUMN {name} {definition}"
                )
        inventory_columns = {
            str(row[1])
            for row in conn.execute(
                "PRAGMA table_info('archive_inventory_item')"
            ).fetchall()
        }
        inventory_metadata_columns = {
            "etag": "VARCHAR DEFAULT ''",
            "checksum_expected_bytes": "UBIGINT DEFAULT 0",
            "checksum_last_modified": "VARCHAR DEFAULT ''",
            "checksum_etag": "VARCHAR DEFAULT ''",
        }
        for name, definition in inventory_metadata_columns.items():
            if name not in inventory_columns:
                conn.execute(
                    f"ALTER TABLE archive_inventory_item ADD COLUMN {name} {definition}"
                )
        book_depth_columns = {
            str(row[1]): str(row[2]).upper()
            for row in conn.execute(
                "PRAGMA table_info('book_depth_aggregate_raw')"
            ).fetchall()
        }
        if book_depth_columns.get("percentage") != "DECIMAL(4,2)":
            conn.execute(
                "ALTER TABLE book_depth_aggregate_raw "
                "ALTER COLUMN percentage TYPE DECIMAL(4,2)"
            )
        terminal_columns = {
            str(row[1])
            for row in conn.execute(
                "PRAGMA table_info('terminal_holdout_audit')"
            ).fetchall()
        }
        if "prequential_report_sha256" not in terminal_columns:
            conn.execute(
                "ALTER TABLE terminal_holdout_audit "
                "ADD COLUMN prequential_report_sha256 VARCHAR DEFAULT ''"
            )

    def reconcile_orphan_rows(self) -> dict[str, int]:
        """Audit and remove rows that cannot be traced to an archive manifest.

        Returns:
            Counts of removed rows by affected raw or derived table.

        The audit receipts and row removals are committed together; this
        explicitly changes the writable warehouse, not original archive bytes.
        """

        conn = self.connect()
        tables = (
            "book_ticker_raw",
            "trade_raw",
            "book_depth_aggregate_raw",
            "book_ticker_path_1s",
            "book_ticker_100ms",
            "trade_1s",
        )
        removed: dict[str, int] = {}
        now_ms = int(time.time() * 1000)
        conn.execute("BEGIN TRANSACTION")
        try:
            for table in tables:
                rows = conn.execute(
                    f"""
                    SELECT r.archive_id, count(*)::UBIGINT
                    FROM {table} r
                    LEFT JOIN archive_manifest m USING (archive_id)
                    WHERE m.archive_id IS NULL
                    GROUP BY r.archive_id
                    """
                ).fetchall()
                count = sum(int(row[1]) for row in rows)
                removed[table] = count
                if rows:
                    conn.executemany(
                        "INSERT INTO orphan_reconciliation_audit VALUES (?, ?, ?, ?, ?)",
                        [
                            (
                                now_ms,
                                table,
                                str(archive_id),
                                int(row_count),
                                "manifest_missing_after_interrupted_ingestion",
                            )
                            for archive_id, row_count in rows
                        ],
                    )
                    conn.execute(
                        f"""
                        DELETE FROM {table}
                        WHERE archive_id NOT IN (SELECT archive_id FROM archive_manifest)
                        """
                    )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        self._reconciled = True
        return removed

    def _completed_manifest(self, archive_id: str) -> Mapping[str, object] | None:
        row = self.connect().execute(
            "SELECT * FROM archive_manifest WHERE archive_id = ? AND status = 'complete'",
            [archive_id],
        ).fetchone()
        if row is None:
            return None
        columns = [item[0] for item in self.connect().description]
        return dict(zip(columns, row, strict=True))

    def _unchanged_listing_manifest(
        self,
        *,
        symbol: str,
        data_type: str,
        period: str,
        url: str,
        expected_bytes: int,
        expected_last_modified: str,
        expected_etag: str,
        checksum_expected_bytes: int,
        checksum_last_modified: str,
        checksum_etag: str,
    ) -> Mapping[str, object] | None:
        """Reuse only evidence ingested after the currently listed S3 object version."""

        item = {
            "period": period,
            "url": url,
            "expected_bytes": expected_bytes,
            "last_modified": expected_last_modified,
            "etag": _normalize_s3_etag(expected_etag),
            "checksum_expected_bytes": checksum_expected_bytes,
            "checksum_last_modified": checksum_last_modified,
            "checksum_etag": _normalize_s3_etag(checksum_etag),
        }
        return self._unchanged_listing_manifests(
            symbol=symbol, data_type=data_type, items=(item,)
        ).get(period)

    def _unchanged_listing_manifests(
        self,
        *,
        symbol: str,
        data_type: str,
        items: Sequence[Mapping[str, object]],
    ) -> dict[str, Mapping[str, object]]:
        """Select exactly one current manifest per fully versioned listing item."""
        eligible = {}
        for item in items:
            modified_ms = _listing_last_modified_ms(item["last_modified"])
            checksum_modified_ms = _listing_last_modified_ms(
                item["checksum_last_modified"]
            )
            if (
                modified_ms is None
                or checksum_modified_ms is None
                or item["expected_bytes"] <= 0
                or item["checksum_expected_bytes"] <= 0
                or not item["etag"]
                or not item["checksum_etag"]
            ):
                continue
            eligible[item["period"]] = (item, max(modified_ms, checksum_modified_ms))
        if not eligible:
            return {}
        conn = self.connect()
        rows = conn.execute(
            """
            SELECT *, count(*) OVER (PARTITION BY period) AS current_count
            FROM archive_manifest
            WHERE symbol = ? AND data_type = ?
              AND status = 'complete' AND is_current
              AND period IN (SELECT unnest(?::VARCHAR[]))
            """,
            [symbol, data_type, list(eligible)],
        ).fetchall()
        columns = [column[0] for column in conn.description]
        result = {}
        for row in rows:
            manifest = dict(zip(columns, row, strict=True))
            if manifest.pop("current_count") != 1:
                continue
            period = manifest["period"]
            item, modified_ms = eligible[period]
            source_hash = manifest["source_sha256"]
            if (
                manifest["provider"] != "binance"
                or manifest["market_type"] != "futures"
                or manifest["url"] != item["url"]
                or manifest["schema_version"] != TICK_WAREHOUSE_SCHEMA_VERSION
                or manifest["expected_bytes"] != item["expected_bytes"]
                or manifest["compressed_bytes"] != item["expected_bytes"]
                or manifest["checksum_status"] != "verified"
                or re.fullmatch(r"[0-9a-f]{64}", source_hash) is None
                or source_hash != manifest["expected_sha256"]
                or manifest["official_etag"] != item["etag"]
                or manifest["checksum_object_size_bytes"]
                != item["checksum_expected_bytes"]
                or manifest["checksum_last_modified"] != item["checksum_last_modified"]
                or manifest["checksum_etag"] != item["checksum_etag"]
                or manifest["ingested_at_ms"] < modified_ms
            ):
                continue
            result[period] = manifest
        return {period: result[period] for period in eligible if period in result}

    def _physical_archive_stats(
        self,
        *,
        symbol: str,
        data_type: str,
        archive_id: str | None = None,
        archive_ids: Sequence[str] | None = None,
    ) -> dict[str, dict[str, int]]:
        """Read grouped physical evidence for the exact admitted archive scope."""
        if type(symbol) is not str or not is_supported_major_symbol(symbol):
            raise ValueError("physical archive symbol is invalid")
        if type(data_type) is not str or data_type not in SUPPORTED_TICK_ARCHIVES:
            raise ValueError("physical archive product is invalid")
        if archive_id is not None and archive_ids is not None:
            raise ValueError("archive_id and archive_ids are mutually exclusive")
        if archive_id is not None and (
            type(archive_id) is not str
            or not archive_id
            or archive_id.strip() != archive_id
        ):
            raise ValueError("archive_id must be a non-empty native identifier")
        selected_archive_ids: tuple[str, ...] | None = None
        if archive_ids is not None:
            if (
                not isinstance(archive_ids, Sequence)
                or isinstance(archive_ids, (str, bytes, bytearray))
                or any(
                    type(value) is not str or not value or value.strip() != value
                    for value in archive_ids
                )
            ):
                raise ValueError(
                    "archive_ids must contain non-empty native identifiers"
                )
            selected_archive_ids = tuple(archive_ids)
            if len(set(selected_archive_ids)) != len(selected_archive_ids):
                raise ValueError("archive_ids must not contain duplicate identifiers")
            if not selected_archive_ids:
                return {}
        table_contract = {
            "bookTicker": (
                "book_ticker_raw",
                "transaction_time_ms",
                "book_ticker_path_1s",
                "second_ms",
                "book_ticker_100ms",
                "bucket_ms",
            ),
            "trades": (
                "trade_raw",
                "trade_time_ms",
                "trade_1s",
                "second_ms",
                None,
                None,
            ),
            "bookDepth": (
                "book_depth_aggregate_raw",
                "timestamp_ms",
                None,
                None,
                None,
                None,
            ),
        }
        raw_table, raw_clock, derived_table, derived_clock, auxiliary_table, auxiliary_clock = (
            table_contract[data_type]
        )
        raw_quality = {
            "bookTicker": (
                "NOT isfinite(r.bid_price) OR NOT isfinite(r.ask_price) "
                "OR NOT isfinite(r.bid_qty) OR NOT isfinite(r.ask_qty) "
                "OR r.bid_price <= 0 OR r.ask_price <= 0 "
                "OR r.bid_qty <= 0 OR r.ask_qty <= 0 "
                "OR r.event_time_ms < r.transaction_time_ms",
                "r.bid_price >= r.ask_price",
            ),
            "trades": (
                "NOT isfinite(r.price) OR NOT isfinite(r.qty) "
                "OR NOT isfinite(r.quote_qty) OR r.price <= 0 "
                "OR r.qty <= 0 OR r.quote_qty < 0",
                "false",
            ),
            "bookDepth": (
                "r.percentage NOT IN (-5,-4,-3,-2,-1,-0.20,0.20,1,2,3,4,5) "
                "OR NOT isfinite(r.depth) OR NOT isfinite(r.notional) "
                "OR r.depth < 0 OR r.notional < 0",
                "false",
            ),
        }
        invalid_expression, crossed_expression = raw_quality[data_type]
        conn = self.connect()
        archive_parameters: list[object] = []
        if archive_id is not None:
            archive_clause = " AND r.archive_id = ?"
            archive_parameters.append(archive_id)
        elif selected_archive_ids is not None:
            archive_clause = " AND r.archive_id IN (SELECT unnest(?::VARCHAR[]))"
            archive_parameters.append(list(selected_archive_ids))
        else:
            archive_clause = ""
        parameters: list[object] = [symbol, data_type]
        parameters.extend(archive_parameters)
        raw_rows = conn.execute(
            f"""
            SELECT r.archive_id, count(*)::UBIGINT,
                   min(r.{raw_clock})::BIGINT, max(r.{raw_clock})::BIGINT,
                   count(*) FILTER (
                       WHERE ({invalid_expression}) OR r.symbol <> m.symbol
                   )::UBIGINT,
                   0::UBIGINT,
                   count(*) FILTER (WHERE {crossed_expression})::UBIGINT
            FROM {raw_table} r
            JOIN archive_manifest m USING (archive_id)
            WHERE m.symbol = ? AND m.data_type = ?
              AND m.status = 'complete' AND m.is_current
              {archive_clause}
            GROUP BY r.archive_id
            """,
            parameters,
        ).fetchall()
        output = {
            str(row[0]): {
                "raw_rows": int(row[1]),
                "raw_first_ms": int(row[2]),
                "raw_last_ms": int(row[3]),
                "derived_rows": 0,
                "derived_first_ms": 0,
                "derived_last_ms": 0,
                "auxiliary_rows": 0,
                "auxiliary_first_ms": 0,
                "auxiliary_last_ms": 0,
                "physical_invalid_rows": int(row[4]),
                "physical_duplicate_ids": int(row[5]),
                "physical_crossed_books": int(row[6]),
                "derived_invalid_groups": 0,
            }
            for row in raw_rows
        }
        if data_type == "bookDepth":
            derived_rows = conn.execute(
                f"""
                WITH grouped AS (
                    SELECT r.archive_id, r.timestamp_ms, count(*) AS band_count,
                           count(*) FILTER (WHERE abs(r.percentage) = 0.20) AS fine_band_count
                    FROM book_depth_aggregate_raw r
                    JOIN archive_manifest m USING (archive_id)
                    WHERE m.symbol = ? AND m.data_type = 'bookDepth'
                      AND m.status = 'complete' AND m.is_current
                      {archive_clause}
                    GROUP BY r.archive_id, r.timestamp_ms
                )
                SELECT archive_id, count(*)::UBIGINT,
                       min(timestamp_ms)::BIGINT, max(timestamp_ms)::BIGINT,
                       count(*) FILTER (
                           WHERE band_count NOT IN (10, 12)
                              OR (band_count = 10 AND fine_band_count <> 0)
                              OR (band_count = 12 AND fine_band_count <> 2)
                       )::UBIGINT
                FROM grouped GROUP BY archive_id
                """,
                [symbol, *archive_parameters],
            ).fetchall()
        else:
            derived_rows = conn.execute(
                f"""
                SELECT r.archive_id, count(*)::UBIGINT,
                       min(r.{derived_clock})::BIGINT, max(r.{derived_clock})::BIGINT
                FROM {derived_table} r
                JOIN archive_manifest m USING (archive_id)
                WHERE m.symbol = ? AND m.data_type = ?
                  AND m.status = 'complete' AND m.is_current
                  {archive_clause}
                GROUP BY r.archive_id
                """,
                parameters,
            ).fetchall()
        for row in derived_rows:
            archive_id, row_count, first_ms, last_ms = row[:4]
            stats = output.setdefault(str(archive_id), {})
            stats.update(
                {
                    "derived_rows": int(row_count),
                    "derived_first_ms": int(first_ms),
                    "derived_last_ms": int(last_ms),
                }
            )
            if len(row) > 4:
                stats["derived_invalid_groups"] = int(row[4])
        if auxiliary_table is not None:
            auxiliary_rows = conn.execute(
                f"""
                SELECT r.archive_id, count(*)::UBIGINT,
                       min(r.{auxiliary_clock})::BIGINT, max(r.{auxiliary_clock})::BIGINT
                FROM {auxiliary_table} r
                JOIN archive_manifest m USING (archive_id)
                WHERE m.symbol = ? AND m.data_type = ?
                  AND m.status = 'complete' AND m.is_current
                  {archive_clause}
                GROUP BY r.archive_id
                """,
                parameters,
            ).fetchall()
            for archive_id, row_count, first_ms, last_ms in auxiliary_rows:
                stats = output.setdefault(str(archive_id), {})
                stats.update(
                    {
                        "auxiliary_rows": int(row_count),
                        "auxiliary_first_ms": int(first_ms),
                        "auxiliary_last_ms": int(last_ms),
                    }
                )
        return output

    @staticmethod
    def _manifest_matches_physical_rows(
        data_type: str,
        manifest: Mapping[str, object],
        physical: Mapping[str, int],
    ) -> bool:
        """Require native complete counters, clocks and physical row evidence."""
        if data_type not in SUPPORTED_TICK_ARCHIVES:
            return False
        manifest_fields = (
            "first_exchange_time_ms",
            "last_exchange_time_ms",
            "rows_read",
            "derived_rows",
            "invalid_rows",
            "duplicate_ids",
            "crossed_books",
            "out_of_order_rows",
        )
        physical_fields = (
            "raw_rows",
            "derived_rows",
            "raw_first_ms",
            "raw_last_ms",
            "physical_invalid_rows",
            "physical_duplicate_ids",
            "physical_crossed_books",
            "derived_invalid_groups",
            "derived_first_ms",
            "derived_last_ms",
        )
        if data_type == "bookTicker":
            physical_fields += (
                "auxiliary_rows",
                "auxiliary_first_ms",
                "auxiliary_last_ms",
            )
        if any(
            type(manifest.get(name)) is not int or manifest[name] < 0
            for name in manifest_fields
        ):
            return False
        if any(
            type(physical.get(name)) is not int or physical[name] < 0
            for name in physical_fields
        ):
            return False
        first_value = manifest["first_exchange_time_ms"]
        last_value = manifest["last_exchange_time_ms"]
        if (
            first_value > last_value
            or manifest["rows_read"] <= 0
            or manifest["derived_rows"] <= 0
        ):
            return False
        if any(
            manifest[name] != 0
            for name in ("invalid_rows", "duplicate_ids", "crossed_books")
        ) or (data_type != "bookTicker" and manifest["out_of_order_rows"] != 0):
            return False
        if (
            physical["raw_rows"] != manifest["rows_read"]
            or physical["derived_rows"] != manifest["derived_rows"]
            or physical["raw_first_ms"] != first_value
            or physical["raw_last_ms"] != last_value
            or physical["physical_invalid_rows"] != 0
            or physical["physical_duplicate_ids"] != 0
            or physical["physical_crossed_books"] != 0
            or physical["derived_invalid_groups"] != 0
        ):
            return False
        quantum = 1 if data_type == "bookDepth" else 1_000
        if (
            physical["derived_first_ms"] != (first_value // quantum) * quantum
            or physical["derived_last_ms"] != (last_value // quantum) * quantum
        ):
            return False
        return data_type != "bookTicker" or (
            physical["auxiliary_rows"] > 0
            and physical["auxiliary_first_ms"] == (first_value // 100) * 100
            and physical["auxiliary_last_ms"] == (last_value // 100) * 100
        )

    def reusable_official_archives(
        self,
        *,
        symbol: str,
        data_type: str,
        items: Sequence[object],
    ) -> dict[str, TickArchiveIngestResult]:
        """Return physically intact archives whose official S3 object is unchanged.

        Args:
            symbol: Selected supported futures symbol.
            data_type: Selected official tick archive product.
            items: Observed listing items and archive/checksum version metadata.

        Returns:
            Mapping from reusable UTC period to verified existing ingestion receipt.
            Unqualified or changed listing objects are not returned.
        """

        if type(symbol) is not str or type(data_type) is not str:
            raise ValueError(
                "official archive listing stream identifiers must be native text"
            )
        normalized_symbol, normalized_type, _ = _normalize_tick_request(
            symbol,
            data_type,
            "2000-01-01",
        )
        output: dict[str, TickArchiveIngestResult] = {}
        candidates: list[tuple[str, Mapping[str, object]]] = []
        normalized_items = _normalize_listing_population(
            items,
            symbol=normalized_symbol,
            data_type=normalized_type,
            require_complete=False,
        )
        manifests = self._unchanged_listing_manifests(
            symbol=normalized_symbol, data_type=normalized_type, items=normalized_items
        )
        for normalized_period, manifest in manifests.items():
            if any(
                int(manifest.get(name) or 0) != 0
                for name in (
                    "invalid_rows",
                    "duplicate_ids",
                    "crossed_books",
                )
            ) or (
                normalized_type != "bookTicker"
                and int(manifest.get("out_of_order_rows") or 0) != 0
            ):
                continue
            candidates.append((normalized_period, manifest))
        if not candidates:
            return output

        physical = self._physical_archive_stats(
            symbol=normalized_symbol,
            data_type=normalized_type,
            archive_ids=tuple(manifest["archive_id"] for _, manifest in candidates),
        )

        for normalized_period, manifest in candidates:
            stats = physical.get(str(manifest.get("archive_id") or ""), {})
            if not self._manifest_matches_physical_rows(normalized_type, manifest, stats):
                continue
            output[normalized_period] = self._result_from_manifest(
                manifest,
                status="skipped_verified_unchanged",
            )
        return output

    def record_official_archive_inventory(
        self,
        *,
        symbol: str,
        data_type: str,
        items: Sequence[object],
        full_history: bool,
        scope_start_period: str | None = None,
        scope_end_period: str | None = None,
    ) -> dict[str, object]:
        """Persist an immutable snapshot of the official daily archive listing.

        Args:
            symbol: Selected supported futures symbol.
            data_type: Selected official tick archive product.
            items: Observed daily objects and their archive/checksum metadata.
            full_history: Whether the listing represents the complete history.
            scope_start_period: Optional first requested UTC calendar day.
            scope_end_period: Optional last requested UTC calendar day.

        Returns:
            Snapshot identity, listing digest, selected scope and item counts.

        Raises:
            ValueError: The listing, requested scope or existing immutable
                snapshot differs from its evidence contract.
        """

        if self.read_only:
            raise ValueError("read-only warehouse cannot record an official inventory")
        if type(symbol) is not str or type(data_type) is not str:
            raise ValueError(
                "official archive listing stream identifiers must be native text"
            )
        if type(full_history) is not bool or any(
            value is not None and type(value) is not str
            for value in (scope_start_period, scope_end_period)
        ):
            raise ValueError("official archive scope controls must be native")
        normalized_symbol, normalized_type, _ = _normalize_tick_request(
            symbol,
            data_type,
            "2000-01-01",
        )
        normalized_items = sorted(
            _normalize_listing_population(
                items,
                symbol=normalized_symbol,
                data_type=normalized_type,
                require_complete=True,
            ),
            key=lambda value: (value["period"], value["url"]),
        )
        if not normalized_items:
            raise ValueError(
                f"official archive inventory is empty for {normalized_symbol} {normalized_type}"
            )
        periods = [item["period"] for item in normalized_items]
        first_period = periods[0]
        last_period = periods[-1]
        scope_start = first_period if scope_start_period is None else scope_start_period
        scope_end = last_period if scope_end_period is None else scope_end_period
        _period_bounds_ms(scope_start)
        _period_bounds_ms(scope_end)
        if scope_start > scope_end:
            raise ValueError("official archive inventory scope is reversed")
        if any(period < scope_start or period > scope_end for period in periods):
            raise ValueError("official archive inventory item is outside its declared scope")
        if full_history and (scope_start != first_period or scope_end != last_period):
            raise ValueError("full-history inventory scope must equal its listed boundaries")
        listing_sha256 = _canonical_sha256(normalized_items)
        snapshot_id = _inventory_snapshot_id(
            symbol=normalized_symbol,
            data_type=normalized_type,
            full_history=full_history,
            scope_start_period=scope_start,
            scope_end_period=scope_end,
            listing_sha256=listing_sha256,
        )
        observed_at_ms = int(time.time() * 1000)
        lock_path = self.path.with_suffix(self.path.suffix + ".writer.lock")
        with _exclusive_operation_lock(lock_path):
            conn = self.connect()
            conn.execute("BEGIN TRANSACTION")
            try:
                conn.execute(
                    "UPDATE archive_inventory_snapshot SET is_current = false "
                    "WHERE symbol = ? AND data_type = ? AND is_current",
                    [normalized_symbol, normalized_type],
                )
                existing = conn.execute(
                    """
                    SELECT schema_version, provider, market_type, symbol, data_type,
                           full_history, scope_start_period, scope_end_period,
                           item_count, first_period, last_period, listing_sha256,
                           observed_at_ms
                    FROM archive_inventory_snapshot WHERE snapshot_id = ?
                    """,
                    [snapshot_id],
                ).fetchone()
                if existing is None:
                    conn.execute(
                        """
                        INSERT INTO archive_inventory_snapshot VALUES (
                            ?, ?, 'binance', 'futures', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, true
                        )
                        """,
                        [
                            snapshot_id,
                            TICK_WAREHOUSE_SCHEMA_VERSION,
                            normalized_symbol,
                            normalized_type,
                            full_history,
                            scope_start,
                            scope_end,
                            len(normalized_items),
                            first_period,
                            last_period,
                            listing_sha256,
                            observed_at_ms,
                        ],
                    )
                    conn.executemany(
                        """
                        INSERT INTO archive_inventory_item (
                            snapshot_id, symbol, data_type, period, url,
                            expected_bytes, last_modified, etag,
                            checksum_expected_bytes, checksum_last_modified,
                            checksum_etag
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        [
                            (
                                snapshot_id,
                                normalized_symbol,
                                normalized_type,
                                item["period"],
                                item["url"],
                                item["expected_bytes"],
                                item["last_modified"],
                                item["etag"],
                                item["checksum_expected_bytes"],
                                item["checksum_last_modified"],
                                item["checksum_etag"],
                            )
                            for item in normalized_items
                        ],
                    )
                else:
                    expected_snapshot = (
                        TICK_WAREHOUSE_SCHEMA_VERSION,
                        "binance",
                        "futures",
                        normalized_symbol,
                        normalized_type,
                        full_history,
                        scope_start,
                        scope_end,
                        len(normalized_items),
                        first_period,
                        last_period,
                        listing_sha256,
                    )
                    if tuple(existing[:-1]) != expected_snapshot:
                        raise ValueError("immutable official inventory snapshot metadata changed")
                    persisted_items = conn.execute(
                        """
                        SELECT period, url, expected_bytes, last_modified, etag,
                               checksum_expected_bytes, checksum_last_modified,
                               checksum_etag
                        FROM archive_inventory_item
                        WHERE snapshot_id = ? ORDER BY period, url
                        """,
                        [snapshot_id],
                    ).fetchall()
                    expected_items = [
                        (
                            item["period"],
                            item["url"],
                            item["expected_bytes"],
                            item["last_modified"],
                            item["etag"],
                            item["checksum_expected_bytes"],
                            item["checksum_last_modified"],
                            item["checksum_etag"],
                        )
                        for item in normalized_items
                    ]
                    if persisted_items != expected_items:
                        raise ValueError("immutable official inventory snapshot items changed")
                    observed_at_ms = int(existing[-1])
                    conn.execute(
                        "UPDATE archive_inventory_snapshot SET is_current = true "
                        "WHERE snapshot_id = ?",
                        [snapshot_id],
                    )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return {
            "snapshot_id": snapshot_id,
            "symbol": normalized_symbol,
            "data_type": normalized_type,
            "full_history": full_history,
            "item_count": len(normalized_items),
            "first_period": first_period,
            "last_period": last_period,
            "listing_sha256": listing_sha256,
            "observed_at_ms": observed_at_ms,
        }

    def corpus_certificate(
        self,
        symbol: str,
        *,
        required_data_types: Sequence[str] = ("bookTicker", "trades", "bookDepth"),
        required_start_ms: int | None = None,
        required_end_ms: int | None = None,
        require_full_history_inventory: bool = True,
        allow_official_gap_data_types: Sequence[str] = (),
    ) -> dict[str, object]:
        """Prove official-listing, checksum, partition, and time-range completeness.

        Args:
            symbol: Selected supported futures symbol.
            required_data_types: Ordered native official archive product names;
                duplicate names are collapsed in first-occurrence order.
            required_start_ms: Optional inclusive first requested UTC millisecond.
            required_end_ms: Optional inclusive final requested UTC millisecond.
                Supply both bounds or neither. The inclusive requested
                calendar is limited to 36,600 days.
            require_full_history_inventory: Whether the official listing must
                cover complete history rather than only the requested scope.
            allow_official_gap_data_types: Required products for which an
                independently recorded official absence may be admitted.

        Returns:
            Certificate status, selected coverage, physical evidence, reasons
            and canonical certificate digest; failure returns its reasons.

        Raises:
            ValueError: Product selection or requested interval is invalid.
        """

        if type(symbol) is not str:
            raise ValueError("corpus certificate symbol must be native text")
        normalized = normalize_symbol(symbol, default="")
        if not is_supported_major_symbol(normalized):
            raise ValueError("unsupported corpus certificate symbol")
        if type(require_full_history_inventory) is not bool:
            raise ValueError("require_full_history_inventory must be boolean")
        types = _corpus_types(required_data_types, "required_data_types")
        if not types or any(value not in SUPPORTED_TICK_ARCHIVES for value in types):
            raise ValueError("corpus certificate data types are invalid")
        allowed_official_gap_types = _corpus_types(
            allow_official_gap_data_types, "allow_official_gap_data_types"
        )
        if any(value not in types for value in allowed_official_gap_types):
            raise ValueError(
                "allowed official-gap data types must be required certificate types"
            )
        if (required_start_ms is None) != (required_end_ms is None):
            raise ValueError("corpus certificate requires both start and end timestamps")
        required_periods: set[str] | None = None
        required_first_period: str | None = None
        required_last_period: str | None = None
        if required_start_ms is not None and required_end_ms is not None:
            first_day = _epoch_utc_day(required_start_ms, "required_start_ms")
            last_day = _epoch_utc_day(required_end_ms, "required_end_ms")
            if required_start_ms > required_end_ms:
                raise ValueError("corpus certificate interval is reversed")
            required_periods = set(_calendar_periods(first_day, last_day))
            required_first_period = first_day.isoformat()
            required_last_period = last_day.isoformat()

        conn = self.connect()
        reasons: list[str] = []
        by_type: dict[str, dict[str, object]] = {}
        canonical_types: dict[str, object] = {}
        expected_sets: list[set[str]] = []
        expected_by_type: dict[str, set[str]] = {}
        for data_type in types:
            snapshots = conn.execute(
                """
                SELECT snapshot_id, schema_version, full_history,
                       scope_start_period, scope_end_period, item_count,
                       first_period, last_period, listing_sha256, observed_at_ms, provider, market_type
                FROM archive_inventory_snapshot
                WHERE symbol = ? AND data_type = ? AND is_current
                ORDER BY observed_at_ms DESC, snapshot_id
                """,
                [normalized, data_type],
            ).fetchall()
            if len(snapshots) != 1:
                reasons.append(f"{data_type}:current_inventory_count={len(snapshots)}")
                by_type[data_type] = {
                    "status": "fail",
                    "reason": "missing_or_ambiguous_official_inventory",
                }
                expected_sets.append(set())
                expected_by_type[data_type] = set()
                continue
            (
                snapshot_id,
                schema_version,
                full_history,
                scope_start,
                scope_end,
                item_count,
                first_period,
                last_period,
                listing_sha256,
                observed_at_ms,
                provider,
                market_type,
            ) = snapshots[0]
            inventory_rows = conn.execute(
                """
                SELECT period, url, expected_bytes, last_modified, etag,
                       checksum_expected_bytes, checksum_last_modified,
                       checksum_etag, symbol, data_type
                FROM archive_inventory_item
                WHERE snapshot_id = ?
                ORDER BY period, url
                """,
                [snapshot_id],
            ).fetchall()
            # Validate retained source identities before interpreting the days or
            # scanning fact tables. Malformed persisted evidence is a failed
            # certificate, not a calendar/parsing exception.
            try:
                if (
                    provider != "binance"
                    or market_type != "futures"
                    or observed_at_ms < 0
                ):
                    raise ValueError("retained snapshot source identity differs")
                if not inventory_rows or any(
                    row[8:] != (normalized, data_type) for row in inventory_rows
                ):
                    raise ValueError("retained item source identity differs")
                admitted = _normalize_listing_population(
                    [
                        dict(
                            zip(
                                (
                                    "period",
                                    "url",
                                    "size_bytes",
                                    "last_modified",
                                    "etag",
                                    "checksum_size_bytes",
                                    "checksum_last_modified",
                                    "checksum_etag",
                                ),
                                row[:8],
                                strict=True,
                            )
                        )
                        for row in inventory_rows
                    ],
                    symbol=normalized,
                    data_type=data_type,
                    require_complete=True,
                )
                if any(
                    item["etag"] != row[4] or item["checksum_etag"] != row[7]
                    for item, row in zip(admitted, inventory_rows, strict=True)
                ):
                    raise ValueError("retained object versions are not canonical")
                scope_first = _calendar_day_from_period(scope_start)
                scope_last = _calendar_day_from_period(scope_end)
                if (scope_last - scope_first).days not in range(
                    _MAX_CERTIFICATE_CALENDAR_DAYS
                ):
                    raise ValueError("retained snapshot calendar bounds differ")
                if any(
                    not scope_start <= item["period"] <= scope_end for item in admitted
                ):
                    raise ValueError("retained item lies outside snapshot scope")
            except ValueError:
                reasons.append(f"{data_type}:inventory_source_identity_invalid")
                by_type[data_type] = {
                    "status": "fail",
                    "reason": "inventory_source_identity_invalid",
                    "snapshot_id": snapshot_id,
                }
                expected_sets.append(set())
                expected_by_type[data_type] = set()
                continue
            inventory = {item["period"]: item for item in admitted}
            expected = set(inventory)
            expected_sets.append(expected)
            expected_by_type[data_type] = expected
            type_reasons: list[str] = []
            official_calendar_gaps: list[str] = []
            if expected:
                official_calendar_gaps = [
                    period
                    for period in _calendar_periods(
                        _calendar_day_from_period(min(expected)),
                        _calendar_day_from_period(max(expected)),
                    )
                    if period not in expected
                ]
            if str(schema_version) != TICK_WAREHOUSE_SCHEMA_VERSION:
                type_reasons.append("inventory_schema_mismatch")
            if require_full_history_inventory and not bool(full_history):
                type_reasons.append("inventory_is_not_full_history")
            if len(inventory_rows) != int(item_count or 0) or len(inventory) != len(inventory_rows):
                type_reasons.append("inventory_row_count_mismatch")
            if _canonical_sha256([inventory[key] for key in sorted(inventory)]) != str(
                listing_sha256
            ):
                type_reasons.append("inventory_fingerprint_mismatch")
            if expected and (
                str(first_period) != min(expected)
                or str(last_period) != max(expected)
                or (
                    full_history
                    and (scope_start != min(expected) or scope_end != max(expected))
                )
            ):
                type_reasons.append("inventory_boundary_mismatch")
            expected_snapshot_id = _inventory_snapshot_id(
                symbol=normalized,
                data_type=data_type,
                full_history=bool(full_history),
                scope_start_period=str(scope_start),
                scope_end_period=str(scope_end),
                listing_sha256=str(listing_sha256),
            )
            if str(snapshot_id) != expected_snapshot_id:
                type_reasons.append("inventory_identity_mismatch")
            scope = expected if required_periods is None else required_periods
            absent_from_listing = sorted(scope - expected)
            if absent_from_listing and data_type not in allowed_official_gap_types:
                type_reasons.append(
                    f"official_listing_missing_periods={','.join(absent_from_listing[:3])}"
                )
            manifests = conn.execute(
                """
                SELECT archive_id, period, url, expected_bytes, compressed_bytes,
                       source_sha256, expected_sha256, checksum_status,
                       rows_read, derived_rows, first_exchange_time_ms,
                       last_exchange_time_ms, invalid_rows, duplicate_ids,
                       out_of_order_rows, crossed_books, schema_version,
                       ingested_at_ms, official_etag,
                       checksum_object_size_bytes, checksum_last_modified,
                       checksum_etag, provider, market_type
                FROM archive_manifest
                WHERE symbol = ? AND data_type = ?
                  AND status = 'complete' AND is_current
                ORDER BY period, archive_id
                """,
                [normalized, data_type],
            ).fetchall()
            manifests_by_period: dict[str, list[tuple[object, ...]]] = {}
            for row in manifests:
                manifests_by_period.setdefault(str(row[1]), []).append(row)
            scoped_archive_ids = tuple(
                str(row[0]) for row in manifests if str(row[1]) in scope
            )
            physical_by_archive = self._physical_archive_stats(
                symbol=normalized,
                data_type=data_type,
                archive_ids=scoped_archive_ids,
            )
            verified: list[dict[str, object]] = []
            missing: list[str] = []
            invalid: list[str] = []
            invalid_details: dict[str, list[str]] = {}
            for period in sorted(scope & expected):
                matches = manifests_by_period.get(period, [])
                if len(matches) != 1:
                    (missing if not matches else invalid).append(period)
                    if matches:
                        invalid_details[period] = ["ambiguous_current_manifest"]
                    continue
                row = matches[0]
                (
                    archive_id,
                    _period,
                    url,
                    manifest_expected_bytes,
                    compressed_bytes,
                    source_sha256,
                    expected_sha256,
                    checksum_status,
                    rows_read,
                    derived_rows,
                    first_ms,
                    last_ms,
                    invalid_rows,
                    duplicate_ids,
                    out_of_order_rows,
                    crossed_books,
                    manifest_schema,
                    ingested_at_ms,
                    official_etag,
                    checksum_object_size_bytes,
                    manifest_checksum_last_modified,
                    manifest_checksum_etag,
                    manifest_provider,
                    manifest_market_type,
                ) = row
                expected_item = inventory[period]
                period_start_ms, period_end_ms = _period_bounds_ms(period)
                expected_size = int(expected_item["expected_bytes"])
                expected_etag = str(expected_item["etag"])
                expected_checksum_size = int(
                    expected_item["checksum_expected_bytes"]
                )
                expected_checksum_last_modified = str(
                    expected_item["checksum_last_modified"]
                )
                expected_checksum_etag = str(expected_item["checksum_etag"])
                source_hash = source_sha256
                expected_hash = expected_sha256
                physical = physical_by_archive.get(str(archive_id), {})
                failures: list[str] = []
                if manifest_provider != "binance" or manifest_market_type != "futures":
                    failures.append("manifest_source_identity_mismatch")
                if str(manifest_schema) != TICK_WAREHOUSE_SCHEMA_VERSION:
                    failures.append("manifest_schema_mismatch")
                if str(url) != str(expected_item["url"]):
                    failures.append("official_url_mismatch")
                if (
                    str(checksum_status) != "verified"
                    or re.fullmatch(r"[0-9a-f]{64}", source_hash) is None
                ):
                    failures.append("checksum_not_verified")
                elif source_hash != expected_hash:
                    failures.append("checksum_hash_mismatch")
                if int(rows_read or 0) <= 0 or int(derived_rows or 0) <= 0:
                    failures.append("manifest_row_count_empty")
                if first_ms is None or last_ms is None:
                    failures.append("manifest_time_bounds_missing")
                elif not period_start_ms <= int(first_ms) <= int(last_ms) <= period_end_ms:
                    failures.append("manifest_time_bounds_invalid")
                if int(invalid_rows or 0) != 0 or int(duplicate_ids or 0) != 0:
                    failures.append("manifest_row_quality_failed")
                if data_type != "bookTicker" and int(out_of_order_rows or 0) != 0:
                    failures.append("manifest_source_order_failed")
                if int(crossed_books or 0) != 0:
                    failures.append("manifest_crossed_book_failed")
                if expected_size > 0 and (
                    int(manifest_expected_bytes or 0) != expected_size
                    or int(compressed_bytes or 0) != expected_size
                ):
                    failures.append("official_byte_size_mismatch")
                archive_modified_ms = _listing_last_modified_ms(
                    str(expected_item["last_modified"])
                )
                checksum_modified_ms = _listing_last_modified_ms(
                    expected_checksum_last_modified
                )
                if (
                    archive_modified_ms is None
                    or checksum_modified_ms is None
                    or int(ingested_at_ms or 0)
                    < max(archive_modified_ms or 0, checksum_modified_ms or 0)
                ):
                    failures.append("manifest_predates_official_object_version")
                if official_etag != expected_etag:
                    failures.append("official_etag_mismatch")
                if int(checksum_object_size_bytes or 0) != expected_checksum_size:
                    failures.append("checksum_object_size_mismatch")
                if str(manifest_checksum_last_modified or "") != expected_checksum_last_modified:
                    failures.append("checksum_object_last_modified_mismatch")
                if manifest_checksum_etag != expected_checksum_etag:
                    failures.append("checksum_object_etag_mismatch")
                if int(physical.get("raw_rows", 0)) != int(rows_read or 0):
                    failures.append("physical_raw_row_count_mismatch")
                if int(physical.get("derived_rows", 0)) != int(derived_rows or 0):
                    failures.append("physical_derived_row_count_mismatch")
                if any(
                    int(physical.get(name, 0)) != 0
                    for name in (
                        "physical_invalid_rows",
                        "physical_duplicate_ids",
                        "physical_crossed_books",
                        "derived_invalid_groups",
                    )
                ):
                    failures.append("physical_row_quality_failed")
                if first_ms is not None and last_ms is not None:
                    first_value = int(first_ms)
                    last_value = int(last_ms)
                    if (
                        int(physical.get("raw_first_ms", 0)) != first_value
                        or int(physical.get("raw_last_ms", 0)) != last_value
                    ):
                        failures.append("physical_raw_time_bounds_mismatch")
                    quantum = 1 if data_type == "bookDepth" else 1_000
                    if (
                        int(physical.get("derived_first_ms", 0))
                        != (first_value // quantum) * quantum
                        or int(physical.get("derived_last_ms", 0))
                        != (last_value // quantum) * quantum
                    ):
                        failures.append("physical_derived_time_bounds_mismatch")
                    if data_type == "bookTicker" and (
                        int(physical.get("auxiliary_rows", 0)) <= 0
                        or int(physical.get("auxiliary_first_ms", 0))
                        != (first_value // 100) * 100
                        or int(physical.get("auxiliary_last_ms", 0))
                        != (last_value // 100) * 100
                    ):
                        failures.append("physical_100ms_execution_path_mismatch")
                if failures:
                    invalid.append(period)
                    invalid_details[period] = failures
                    continue
                verified.append(
                    {
                        "archive_id": str(archive_id),
                        "period": period,
                        "source_sha256": source_hash,
                        "rows_read": int(rows_read),
                        "derived_rows": int(derived_rows),
                        "first_exchange_time_ms": int(first_ms),
                        "last_exchange_time_ms": int(last_ms),
                        "physical_stats": physical,
                    }
                )
            if missing:
                type_reasons.append(f"missing_manifests={','.join(missing[:3])}")
            if invalid:
                type_reasons.append(f"invalid_manifests={','.join(invalid[:3])}")
            reasons.extend(f"{data_type}:{reason}" for reason in type_reasons)
            by_type[data_type] = {
                "status": "pass" if not type_reasons else "fail",
                "snapshot_id": str(snapshot_id),
                "listing_sha256": str(listing_sha256),
                "full_history": bool(full_history),
                "scope_start_period": str(scope_start),
                "scope_end_period": str(scope_end),
                "official_archive_count": len(expected),
                "verified_scope_archive_count": len(verified),
                "first_period": str(first_period),
                "last_period": str(last_period),
                "observed_at_ms": int(observed_at_ms),
                "missing_periods": missing,
                "invalid_periods": invalid,
                "invalid_details": invalid_details,
                "official_calendar_gaps": official_calendar_gaps,
                "requested_official_gap_periods": absent_from_listing,
                "reasons": type_reasons,
            }
            canonical_types[data_type] = {
                "inventory": [inventory[key] for key in sorted(inventory)],
                "invalid_details": invalid_details,
                "missing_periods": missing,
                "official_calendar_gaps": official_calendar_gaps,
                "requested_official_gap_periods": absent_from_listing,
                "snapshot_id": str(snapshot_id),
                "verified": verified,
            }

        common_periods = (
            set.intersection(*expected_sets)
            if expected_sets and all(expected_sets)
            else set()
        )
        common_first = (
            max(min(values) for values in expected_sets)
            if expected_sets and all(expected_sets)
            else None
        )
        common_last = (
            min(max(values) for values in expected_sets)
            if expected_sets and all(expected_sets)
            else None
        )
        common_calendar_gaps: list[str] = []
        common_gap_missing_data_types: dict[str, list[str]] = {}
        if (
            common_first is not None
            and common_last is not None
            and common_first <= common_last
        ):
            for period in _calendar_periods(
                _calendar_day_from_period(common_first),
                _calendar_day_from_period(common_last),
            ):
                if period not in common_periods:
                    common_calendar_gaps.append(period)
                    common_gap_missing_data_types[period] = [
                        data_type
                        for data_type in types
                        if period not in expected_by_type.get(data_type, set())
                    ]
        unallowed_common_calendar_gaps = [
            period
            for period in common_calendar_gaps
            if any(
                data_type not in allowed_official_gap_types
                for data_type in common_gap_missing_data_types[period]
            )
        ]
        if not common_periods:
            reasons.append("common_inventory_periods=0")
        elif required_periods is None and unallowed_common_calendar_gaps:
            reasons.append(
                "unallowed_common_calendar_gaps="
                + ",".join(unallowed_common_calendar_gaps[:3])
            )
        canonical_payload = {
            "contract": "official-binance-corpus-certificate-v3",
            "required_data_types": list(types),
            "allowed_official_gap_data_types": list(allowed_official_gap_types),
            "required_first_period": required_first_period,
            "required_last_period": required_last_period,
            "symbol": normalized,
            "types": canonical_types,
        }
        certificate_sha256 = _canonical_sha256(canonical_payload)
        return {
            "contract": "official-binance-corpus-certificate-v3",
            "status": "pass" if not reasons else "fail",
            "verified": not reasons,
            "schema_version": TICK_WAREHOUSE_SCHEMA_VERSION,
            "provider": "binance",
            "market_type": "futures",
            "symbol": normalized,
            "truth_basis": (
                "two_object_s3_inventory_plus_sha256_bound_daily_manifests_"
                "and_physical_partitions"
            ),
            "required_data_types": list(types),
            "allowed_official_gap_data_types": list(allowed_official_gap_types),
            "required_first_period": required_first_period,
            "required_last_period": required_last_period,
            "require_full_history_inventory": bool(require_full_history_inventory),
            "common_first_period": common_first,
            "common_last_period": common_last,
            "common_period_count": len(common_periods),
            "common_calendar_gaps": common_calendar_gaps,
            "common_gap_missing_data_types": common_gap_missing_data_types,
            "unallowed_common_calendar_gaps": unallowed_common_calendar_gaps,
            "data_types": by_type,
            "reasons": reasons,
            "certificate_sha256": certificate_sha256,
        }

    def require_corpus_certificate(self, symbol: str, **kwargs: object) -> dict[str, object]:
        """Require a passing physical corpus certificate.

        Args:
            symbol: Selected supported futures symbol.
            **kwargs: Certificate scope and inventory options accepted by
                corpus_certificate.

        Returns:
            Passing certificate with retained coverage and digest evidence.

        Raises:
            ValueError: The requested corpus does not pass certification.
        """
        evidence = self.corpus_certificate(symbol, **kwargs)
        if evidence["status"] != "pass":
            detail = "; ".join(str(value) for value in evidence["reasons"][:8])
            raise ValueError(f"{normalize_symbol(symbol)} corpus certification failed: {detail}")
        return evidence

    def ingest_public_archive(
        self,
        *,
        symbol: str,
        data_type: str,
        period: str,
        url: str | None = None,
        expected_bytes: int = 0,
        official_last_modified: str = "",
        official_etag: str = "",
        checksum_object_size_bytes: int = 0,
        checksum_last_modified: str = "",
        checksum_etag: str = "",
        timeout_seconds: float = 180.0,
        max_download_bytes: int = 8 * 1024**3,
        max_uncompressed_bytes: int = 64 * 1024**3,
        retain_archive: bool = True,
        progress: ProgressCallback | None = None,
        session: requests.Session | None = None,
    ) -> TickArchiveIngestResult:
        """Verify and ingest one selected official daily tick archive.

        Args:
            symbol: Selected supported native futures symbol.
            data_type: Supported official tick archive product.
            period: UTC calendar day in YYYY-MM-DD format.
            url: Optional exact official archive URL; otherwise derive it.
            expected_bytes: Expected compressed archive size, or zero when absent.
            official_last_modified: Observed archive object modification clock.
            official_etag: Observed archive object version identity.
            checksum_object_size_bytes: Observed checksum object length in bytes.
            checksum_last_modified: Observed checksum object modification clock.
            checksum_etag: Observed checksum object version identity.
            timeout_seconds: Request timeout in seconds.
            max_download_bytes: Maximum compressed download size in bytes.
            max_uncompressed_bytes: Maximum accepted extracted CSV size in bytes.
            retain_archive: Whether to keep the verified local compressed archive.
            progress: Optional callback of stage, observed count and total count.
            session: Optional caller-owned HTTP session; otherwise own one.

        Returns:
            Verified ingestion or reusable archive receipt, with physical row
            counts and source digests.

        Raises:
            ValueError: Official scope, object metadata, checksum, archive
                format or retained evidence fails qualification.
        """
        if self.read_only:
            raise ValueError("read-only tick warehouse cannot ingest archives")
        _validate_archive_transfer_controls(
            timeout_seconds=timeout_seconds,
            expected_bytes=expected_bytes,
            max_download_bytes=max_download_bytes,
            progress=progress,
        )
        if (
            type(max_uncompressed_bytes) is not int
            or not 0 < max_uncompressed_bytes < 2**63
        ):
            raise ValueError("archive native uncompressed byte bound differs")
        if type(retain_archive) is not bool:
            raise ValueError("retain_archive must be a native boolean")
        if any(type(value) is not str for value in (symbol, data_type, period)):
            raise ValueError("archive stream identifiers must be native text")
        if url is not None and (type(url) is not str or not url):
            raise ValueError("archive URL must be native nonempty text")
        if (
            any(
                type(value) is not str
                for value in (
                    official_last_modified,
                    official_etag,
                    checksum_last_modified,
                    checksum_etag,
                )
            )
            or type(checksum_object_size_bytes) is not int
            or not 0 <= checksum_object_size_bytes <= 4096
        ):
            raise ValueError("official archive native version metadata differs")
        symbol, data_type, period = _normalize_tick_request(symbol, data_type, period)
        source_url = url or official_tick_archive_url(
            symbol=symbol,
            data_type=data_type,
            period=period,
        )
        _validate_official_url(source_url, symbol=symbol, data_type=data_type, period=period)
        normalized_official_etag = _normalize_s3_etag(official_etag)
        normalized_checksum_etag = _normalize_s3_etag(checksum_etag)
        version_metadata = (
            _listing_last_modified_ms(official_last_modified),
            normalized_official_etag,
            checksum_object_size_bytes,
            _listing_last_modified_ms(checksum_last_modified),
            normalized_checksum_etag,
        )
        has_version_metadata = any(
            (
                official_last_modified,
                official_etag,
                checksum_object_size_bytes,
                checksum_last_modified,
                checksum_etag,
            )
        )
        complete_version_metadata = (
            version_metadata[0] is not None
            and bool(version_metadata[1])
            and version_metadata[2] > 0
            and version_metadata[3] is not None
            and bool(version_metadata[4])
            and expected_bytes > 0
        )
        if has_version_metadata and not complete_version_metadata:
            raise ValueError("official archive object-version metadata is incomplete")
        own_session = session is None
        active_session = create_archive_http_session() if own_session else session
        csv_path: Path | None = None
        archive_path = _safe_archive_path(
            self.cache_root,
            symbol=symbol,
            data_type=data_type,
            period=period,
        )
        lock_path = self.path.with_suffix(self.path.suffix + ".writer.lock")
        try:
            with _exclusive_operation_lock(lock_path):
                if not self._reconciled:
                    reconciled = self.reconcile_orphan_rows()
                    if progress is not None and any(reconciled.values()):
                        progress("warehouse-reconcile", sum(reconciled.values()), sum(reconciled.values()))
                expected_sha256 = _fetch_checksum(
                    active_session,
                    source_url,
                    timeout_seconds=min(30.0, timeout_seconds),
                    expected_bytes=checksum_object_size_bytes,
                    expected_etag=normalized_checksum_etag,
                    expected_last_modified=checksum_last_modified,
                )
                archive_id = _archive_id(source_url, expected_sha256)
                completed = self._completed_manifest(archive_id)
                if completed is not None:
                    reusable = None
                    if complete_version_metadata:
                        reusable = self._unchanged_listing_manifest(
                            symbol=symbol,
                            data_type=data_type,
                            period=period,
                            url=source_url,
                            expected_bytes=expected_bytes,
                            expected_last_modified=official_last_modified,
                            expected_etag=normalized_official_etag,
                            checksum_expected_bytes=checksum_object_size_bytes,
                            checksum_last_modified=checksum_last_modified,
                            checksum_etag=normalized_checksum_etag,
                        )
                    if reusable is not None:
                        physical = self._physical_archive_stats(
                            symbol=symbol,
                            data_type=data_type,
                            archive_id=archive_id,
                        )
                        if (
                            str(reusable.get("archive_id") or "") == archive_id
                            and self._manifest_matches_physical_rows(
                                data_type,
                                reusable,
                                physical.get(archive_id, {}),
                            )
                        ):
                            return self._result_from_manifest(completed, status="skipped")
                compressed_bytes, source_sha256 = _download_verified_archive(
                    active_session,
                    source_url,
                    archive_path,
                    expected_sha256=expected_sha256,
                    timeout_seconds=timeout_seconds,
                    expected_bytes=expected_bytes,
                    expected_etag=normalized_official_etag,
                    expected_last_modified=official_last_modified,
                    max_download_bytes=max_download_bytes,
                    progress=progress,
                )
                member, has_header = _inspect_zip(
                    archive_path,
                    data_type=data_type,
                    max_uncompressed_bytes=max_uncompressed_bytes,
                )
                csv_path = archive_path.with_suffix(".csv.ingest")
                if csv_path.exists():
                    csv_path.unlink()
                if progress is not None:
                    progress("archive-extract", 0, member.file_size)
                _extract_member(archive_path, member, csv_path)
                if csv_path.stat().st_size != member.file_size:
                    raise ValueError("extracted CSV size does not match ZIP metadata")
                if progress is not None:
                    progress("archive-extract", member.file_size, member.file_size)
                result = self._ingest_csv(
                    archive_id=archive_id,
                    symbol=symbol,
                    data_type=data_type,
                    period=period,
                    url=source_url,
                    archive_path=archive_path,
                    csv_path=csv_path,
                    has_header=has_header,
                    source_sha256=source_sha256,
                    expected_sha256=expected_sha256,
                    expected_bytes=expected_bytes,
                    official_etag=normalized_official_etag,
                    checksum_object_size_bytes=checksum_object_size_bytes,
                    checksum_last_modified=checksum_last_modified,
                    checksum_etag=normalized_checksum_etag,
                    compressed_bytes=compressed_bytes,
                    uncompressed_bytes=member.file_size,
                    progress=progress,
                )
                if not retain_archive:
                    archive_path.unlink()
                return result
        finally:
            if csv_path is not None:
                try:
                    csv_path.unlink()
                except OSError:
                    pass
            if own_session:
                active_session.close()

    def _ingest_csv(
        self,
        *,
        archive_id: str,
        symbol: str,
        data_type: str,
        period: str,
        url: str,
        archive_path: Path,
        csv_path: Path,
        has_header: bool,
        source_sha256: str,
        expected_sha256: str,
        expected_bytes: int,
        official_etag: str,
        checksum_object_size_bytes: int,
        checksum_last_modified: str,
        checksum_etag: str,
        compressed_bytes: int,
        uncompressed_bytes: int,
        progress: ProgressCallback | None,
    ) -> TickArchiveIngestResult:
        if progress:
            progress("warehouse-import", 0, None)
        now_ms = int(time.time() * 1000)
        conn = self.connect()
        conn.execute("BEGIN TRANSACTION")
        try:
            if data_type == "bookTicker":
                metrics = self._ingest_book_ticker_csv(
                    csv_path,
                    has_header=has_header,
                    symbol=symbol,
                    archive_id=archive_id,
                    period=period,
                )
            elif data_type == "trades":
                metrics = self._ingest_trades_csv(
                    csv_path,
                    has_header=has_header,
                    symbol=symbol,
                    archive_id=archive_id,
                    period=period,
                )
            else:
                metrics = self._ingest_book_depth_csv(
                    csv_path,
                    symbol=symbol,
                    archive_id=archive_id,
                    period=period,
                )
            conn.execute("DELETE FROM archive_manifest WHERE archive_id = ?", [archive_id])
            conn.execute(
                "UPDATE archive_manifest SET is_current = false WHERE url = ? AND is_current",
                [url],
            )
            conn.execute(
                """
                INSERT INTO archive_manifest (
                    archive_id, schema_version, provider, market_type, symbol, data_type,
                    period, url, archive_path, status, is_current, expected_bytes,
                    compressed_bytes, uncompressed_bytes, source_sha256, expected_sha256,
                    checksum_status, rows_read, derived_rows, first_exchange_time_ms,
                    last_exchange_time_ms, invalid_rows, duplicate_ids, update_id_regressions,
                    event_time_regressions, out_of_order_rows, crossed_books, ingested_at_ms, error
                    , official_etag, checksum_object_size_bytes,
                    checksum_last_modified, checksum_etag
                ) VALUES (
                    ?, ?, 'binance', 'futures', ?, ?, ?, ?, ?, 'complete', true,
                    ?, ?, ?, ?, ?, 'verified', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '',
                    ?, ?, ?, ?
                )
                """,
                [
                    archive_id,
                    TICK_WAREHOUSE_SCHEMA_VERSION,
                    symbol,
                    data_type,
                    period,
                    url,
                    str(archive_path),
                    expected_bytes,
                    compressed_bytes,
                    uncompressed_bytes,
                    source_sha256,
                    expected_sha256,
                    metrics["rows_read"],
                    metrics["derived_rows"],
                    metrics["first_exchange_time_ms"],
                    metrics["last_exchange_time_ms"],
                    metrics["invalid_rows"],
                    metrics["duplicate_ids"],
                    metrics["update_id_regressions"],
                    metrics["event_time_regressions"],
                    metrics["out_of_order_rows"],
                    metrics["crossed_books"],
                    now_ms,
                    official_etag,
                    checksum_object_size_bytes,
                    checksum_last_modified,
                    checksum_etag,
                ],
            )
            if data_type == "bookTicker":
                conn.execute(
                    """
                    UPDATE book_ticker_feature_build_audit
                    SET is_current = false
                    WHERE symbol = ? AND is_current
                    """,
                    [symbol],
                )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        finally:
            stage = {
                "bookTicker": "stage_book_ticker",
                "trades": "stage_trades",
                "bookDepth": "stage_book_depth",
            }[data_type]
            conn.execute(f"DROP TABLE IF EXISTS {stage}")
            conn.execute("SET preserve_insertion_order=false")
        if progress:
            progress("warehouse-import", int(metrics["rows_read"]), int(metrics["rows_read"]))
        return TickArchiveIngestResult(
            archive_id=archive_id,
            status="complete",
            symbol=symbol,
            data_type=data_type,
            period=period,
            url=url,
            archive_path=str(archive_path),
            source_sha256=source_sha256,
            expected_sha256=expected_sha256,
            compressed_bytes=compressed_bytes,
            uncompressed_bytes=uncompressed_bytes,
            rows_read=int(metrics["rows_read"]),
            derived_rows=int(metrics["derived_rows"]),
            first_exchange_time_ms=int(metrics["first_exchange_time_ms"]),
            last_exchange_time_ms=int(metrics["last_exchange_time_ms"]),
            invalid_rows=int(metrics["invalid_rows"]),
            duplicate_ids=int(metrics["duplicate_ids"]),
            update_id_regressions=int(metrics["update_id_regressions"]),
            event_time_regressions=int(metrics["event_time_regressions"]),
            out_of_order_rows=int(metrics["out_of_order_rows"]),
            crossed_books=int(metrics["crossed_books"]),
        )

    def _ingest_book_ticker_csv(
        self,
        csv_path: Path,
        *,
        has_header: bool,
        symbol: str,
        archive_id: str,
        period: str,
    ) -> dict[str, int]:
        if not has_header:
            raise ValueError("bookTicker archive must contain its documented header")
        start_ms, end_ms = _period_bounds_ms(period)
        conn = self.connect()
        conn.execute("SET preserve_insertion_order=true")
        conn.execute("DROP TABLE IF EXISTS stage_book_ticker")
        conn.execute(
            """
            CREATE TEMP TABLE stage_book_ticker AS
            SELECT
                row_number() OVER ()::UBIGINT AS source_row,
                update_id::UBIGINT AS update_id,
                best_bid_price::DOUBLE AS bid_price,
                best_bid_qty::DOUBLE AS bid_qty,
                best_ask_price::DOUBLE AS ask_price,
                best_ask_qty::DOUBLE AS ask_qty,
                transaction_time::BIGINT AS transaction_time_ms,
                event_time::BIGINT AS event_time_ms
            FROM read_csv(
                ?, header=true, strict_mode=true,
                columns={
                    'update_id':'UBIGINT', 'best_bid_price':'DOUBLE',
                    'best_bid_qty':'DOUBLE', 'best_ask_price':'DOUBLE',
                    'best_ask_qty':'DOUBLE', 'transaction_time':'BIGINT',
                    'event_time':'BIGINT'
                }
            )
            """,
            [str(csv_path)],
        )
        conn.execute("SET preserve_insertion_order=false")
        row = conn.execute(
            """
            WITH sequenced AS (
                SELECT *,
                    lag(update_id) OVER (ORDER BY source_row) AS previous_id,
                    lag(transaction_time_ms) OVER (ORDER BY source_row) AS previous_time,
                    lag(event_time_ms) OVER (ORDER BY source_row) AS previous_event_time
                FROM stage_book_ticker
            )
            SELECT
                count(*)::UBIGINT,
                min(transaction_time_ms), max(transaction_time_ms),
                count(*) FILTER (
                    WHERE NOT isfinite(bid_price) OR NOT isfinite(ask_price)
                       OR NOT isfinite(bid_qty) OR NOT isfinite(ask_qty)
                       OR bid_price <= 0 OR ask_price <= 0 OR bid_qty <= 0 OR ask_qty <= 0
                       OR event_time_ms < transaction_time_ms
                       OR transaction_time_ms NOT BETWEEN ? AND ?
                )::UBIGINT,
                count(*) - count(DISTINCT update_id),
                count(*) FILTER (
                    WHERE previous_time IS NOT NULL
                      AND update_id < previous_id
                )::UBIGINT,
                count(*) FILTER (
                    WHERE previous_time IS NOT NULL
                      AND transaction_time_ms = previous_time
                      AND event_time_ms < previous_event_time
                )::UBIGINT,
                count(*) FILTER (
                    WHERE previous_time IS NOT NULL
                      AND transaction_time_ms < previous_time
                )::UBIGINT,
                count(*) FILTER (WHERE bid_price >= ask_price)::UBIGINT
            FROM sequenced
            """,
            [start_ms, end_ms],
        ).fetchone()
        if row is None:
            raise ValueError("bookTicker validation returned no result")
        rows_read, first_ms, last_ms, invalid, duplicates, id_regressions, event_regressions, out_of_order, crossed = (
            int(value or 0) for value in row
        )
        # Binance may physically interleave independently produced chunks in an
        # otherwise valid daily archive. Preserve source-order regressions as an
        # audit diagnostic, then canonicalize every persisted row by exchange
        # timestamps. Integrity still requires valid, unique, uncrossed quotes.
        if rows_read <= 0 or invalid or duplicates or crossed:
            raise ValueError(
                "bookTicker validation failed: "
                f"rows={rows_read} invalid={invalid} duplicates={duplicates} "
                f"id_regressions={id_regressions} event_regressions={event_regressions} "
                f"out_of_order={out_of_order} crossed={crossed}"
            )
        conn.execute("DELETE FROM book_ticker_raw WHERE archive_id = ?", [archive_id])
        conn.execute("DELETE FROM book_ticker_path_1s WHERE archive_id = ?", [archive_id])
        conn.execute("DELETE FROM book_ticker_100ms WHERE archive_id = ?", [archive_id])
        conn.execute(
                """
                INSERT INTO book_ticker_raw
                SELECT ?, ?, update_id, bid_price, bid_qty, ask_price, ask_qty,
                       transaction_time_ms, event_time_ms
                FROM stage_book_ticker ORDER BY transaction_time_ms, event_time_ms, update_id
                """,
                [archive_id, symbol],
            )
        conn.execute(
            """
            INSERT INTO book_ticker_path_1s
            SELECT
                ?, ?, (transaction_time_ms // 1000) * 1000 AS second_ms,
                min(bid_price), max(bid_price),
                last(bid_price ORDER BY transaction_time_ms, event_time_ms, update_id),
                min(ask_price), max(ask_price),
                last(ask_price ORDER BY transaction_time_ms, event_time_ms, update_id)
            FROM stage_book_ticker GROUP BY second_ms ORDER BY second_ms
            """,
            [archive_id, symbol],
        )
        conn.execute(
            """
            INSERT INTO book_ticker_100ms
            SELECT
                ?, ?, (transaction_time_ms // 100) * 100 AS bucket_ms,
                min(bid_price), max(bid_price),
                last(bid_price ORDER BY transaction_time_ms, event_time_ms, update_id),
                last(bid_qty ORDER BY transaction_time_ms, event_time_ms, update_id),
                min(ask_price), max(ask_price),
                last(ask_price ORDER BY transaction_time_ms, event_time_ms, update_id),
                last(ask_qty ORDER BY transaction_time_ms, event_time_ms, update_id),
                max(transaction_time_ms),
                last(event_time_ms ORDER BY transaction_time_ms, event_time_ms, update_id)
            FROM stage_book_ticker GROUP BY bucket_ms ORDER BY bucket_ms
            """,
            [archive_id, symbol],
        )
        derived_rows = int(
            conn.execute(
                "SELECT count(*) FROM book_ticker_path_1s WHERE archive_id = ?",
                [archive_id],
            ).fetchone()[0]
        )
        return {
            "rows_read": rows_read,
            "derived_rows": derived_rows,
            "first_exchange_time_ms": first_ms,
            "last_exchange_time_ms": last_ms,
            "invalid_rows": invalid,
            "duplicate_ids": duplicates,
            "update_id_regressions": id_regressions,
            "event_time_regressions": event_regressions,
            "out_of_order_rows": out_of_order,
            "crossed_books": crossed,
        }

    def backfill_book_ticker_paths(
        self,
        *,
        progress: ProgressCallback | None = None,
    ) -> dict[str, dict[str, int]]:
        """Materialize missing execution states under the warehouse writer lock.

        Args:
            progress: Optional stage, observed count and total count callback.

        Returns:
            Mapping from affected archive identity to newly materialized
            one-second path and 100-millisecond quote row counts.

        This writes missing derived rows, retaining existing archive identities.
        """

        lock_path = self.path.with_suffix(self.path.suffix + ".writer.lock")
        with _exclusive_operation_lock(lock_path):
            if not self._reconciled:
                reconciled = self.reconcile_orphan_rows()
                if progress and any(reconciled.values()):
                    removed = sum(reconciled.values())
                    progress("warehouse-reconcile", removed, removed)
            return self._backfill_book_ticker_paths_unlocked(progress=progress)

    def _backfill_book_ticker_paths_unlocked(
        self,
        *,
        progress: ProgressCallback | None,
    ) -> dict[str, dict[str, int]]:
        """Materialize missing rows; caller must hold the writer lock."""

        conn = self.connect()
        archive_ids = [
            str(row[0])
            for row in conn.execute(
                """
                SELECT m.archive_id
                FROM archive_manifest m
                LEFT JOIN (
                    SELECT archive_id, count(*) AS path_rows
                    FROM book_ticker_path_1s GROUP BY archive_id
                ) p USING (archive_id)
                WHERE m.data_type = 'bookTicker' AND m.status = 'complete'
                  AND coalesce(p.path_rows, 0) = 0
                ORDER BY m.period, m.archive_id
                """
            ).fetchall()
        ]
        output: dict[str, dict[str, int]] = {}
        if progress:
            progress("path-backfill", 0, len(archive_ids))
        for index, archive_id in enumerate(archive_ids, start=1):
            conn.execute("BEGIN TRANSACTION")
            try:
                conn.execute(
                    """
                    INSERT INTO book_ticker_path_1s
                    SELECT
                        archive_id, symbol, (transaction_time_ms // 1000) * 1000 AS second_ms,
                        min(bid_price), max(bid_price),
                        last(bid_price ORDER BY transaction_time_ms, event_time_ms, update_id),
                        min(ask_price), max(ask_price),
                        last(ask_price ORDER BY transaction_time_ms, event_time_ms, update_id)
                    FROM book_ticker_raw
                    WHERE archive_id = ?
                    GROUP BY archive_id, symbol, second_ms ORDER BY second_ms
                    """,
                    [archive_id],
                )
                count = int(
                    conn.execute(
                        "SELECT count(*) FROM book_ticker_path_1s WHERE archive_id = ?",
                        [archive_id],
                    ).fetchone()[0]
                )
                conn.execute("COMMIT")
                output[archive_id] = {"path_1s_rows": count, "quote_100ms_rows": 0}
                if progress:
                    progress("path-backfill", index, len(archive_ids))
            except Exception:
                conn.execute("ROLLBACK")
                raise
        quote_archive_ids = [
            str(row[0])
            for row in conn.execute(
                """
                SELECT m.archive_id
                FROM archive_manifest m
                LEFT JOIN (
                    SELECT archive_id, count(*) AS quote_rows
                    FROM book_ticker_100ms GROUP BY archive_id
                ) q USING (archive_id)
                WHERE m.data_type = 'bookTicker' AND m.status = 'complete'
                  AND coalesce(q.quote_rows, 0) = 0
                ORDER BY m.period, m.archive_id
                """
            ).fetchall()
        ]
        if progress:
            progress("quote-100ms-backfill", 0, len(quote_archive_ids))
        for index, archive_id in enumerate(quote_archive_ids, start=1):
            conn.execute("BEGIN TRANSACTION")
            try:
                conn.execute(
                    """
                    INSERT INTO book_ticker_100ms
                    SELECT
                        archive_id, symbol, (transaction_time_ms // 100) * 100 AS bucket_ms,
                        min(bid_price), max(bid_price),
                        last(bid_price ORDER BY transaction_time_ms, event_time_ms, update_id),
                        last(bid_qty ORDER BY transaction_time_ms, event_time_ms, update_id),
                        min(ask_price), max(ask_price),
                        last(ask_price ORDER BY transaction_time_ms, event_time_ms, update_id),
                        last(ask_qty ORDER BY transaction_time_ms, event_time_ms, update_id),
                        max(transaction_time_ms),
                        last(event_time_ms ORDER BY transaction_time_ms, event_time_ms, update_id)
                    FROM book_ticker_raw
                    WHERE archive_id = ?
                    GROUP BY archive_id, symbol, bucket_ms ORDER BY bucket_ms
                    """,
                    [archive_id],
                )
                count = int(
                    conn.execute(
                        "SELECT count(*) FROM book_ticker_100ms WHERE archive_id = ?",
                        [archive_id],
                    ).fetchone()[0]
                )
                conn.execute("COMMIT")
                output.setdefault(archive_id, {"path_1s_rows": 0, "quote_100ms_rows": 0})[
                    "quote_100ms_rows"
                ] = count
                if progress:
                    progress("quote-100ms-backfill", index, len(quote_archive_ids))
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return output

    def _book_ticker_source_snapshot(self, symbol: str) -> dict[str, object]:
        symbol = normalize_symbol(symbol)
        rows = self.connect().execute(
            """
            SELECT archive_id, period, source_sha256, expected_sha256,
                   checksum_status, rows_read, first_exchange_time_ms,
                   last_exchange_time_ms, invalid_rows, duplicate_ids,
                   crossed_books
            FROM archive_manifest
            WHERE symbol = ? AND data_type = 'bookTicker'
              AND status = 'complete' AND is_current
            ORDER BY period, archive_id
            """,
            [symbol],
        ).fetchall()
        if not rows:
            raise ValueError(f"no current complete bookTicker archives exist for {symbol}")
        periods = [str(row[1]) for row in rows]
        if len(periods) != len(set(periods)):
            raise ValueError(f"multiple current bookTicker archives exist for a {symbol} UTC day")
        failures = []
        manifest_rows = 0
        fingerprint_rows: list[dict[str, object]] = []
        for row in rows:
            (
                archive_id,
                period,
                source_sha256,
                expected_sha256,
                checksum_status,
                rows_read,
                first_ms,
                last_ms,
                invalid_rows,
                duplicate_ids,
                crossed_books,
            ) = row
            source_hash = str(source_sha256).lower()
            expected_hash = str(expected_sha256).lower()
            row_count = int(rows_read or 0)
            if (
                str(checksum_status) != "verified"
                or len(source_hash) != 64
                or source_hash != expected_hash
                or row_count <= 0
                or int(invalid_rows or 0) != 0
                or int(duplicate_ids or 0) != 0
                or int(crossed_books or 0) != 0
            ):
                failures.append(str(archive_id))
            manifest_rows += row_count
            fingerprint_rows.append(
                {
                    "archive_id": str(archive_id),
                    "period": str(period),
                    "source_sha256": source_hash,
                    "rows_read": row_count,
                    "first_exchange_time_ms": int(first_ms) if first_ms is not None else None,
                    "last_exchange_time_ms": int(last_ms) if last_ms is not None else None,
                }
            )
        if failures:
            raise ValueError(
                "bookTicker source manifests failed checksum or integrity gates: "
                + ", ".join(failures[:5])
            )
        canonical = json.dumps(
            fingerprint_rows,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
        return {
            "symbol": symbol,
            "archive_count": len(rows),
            "manifest_rows": manifest_rows,
            "manifest_fingerprint": hashlib.sha256(canonical).hexdigest(),
            "first_transaction_time_ms": min(int(row[6]) for row in rows if row[6] is not None),
            "last_transaction_time_ms": max(int(row[7]) for row in rows if row[7] is not None),
        }

    def rebuild_causal_feature_bars(
        self,
        symbol: str,
        *,
        progress: ProgressCallback | None = None,
    ) -> dict[str, object]:
        """Atomically rebuild availability-time feature bars across archive boundaries.

        Args:
            symbol: Selected supported native futures symbol.
            progress: Optional stage, observed count and total count callback.

        Returns:
            Current completed build evidence bound to its retained source
            manifests and availability-time feature population.

        Raises:
            ValueError: Source or derived evidence cannot qualify the build.
        """

        normalized = normalize_symbol(symbol)
        if not is_supported_major_symbol(normalized):
            raise ValueError(f"unsupported feature-bar symbol: {normalized}")
        lock_path = self.path.with_suffix(self.path.suffix + ".writer.lock")
        with _exclusive_operation_lock(lock_path):
            if not self._reconciled:
                reconciled = self.reconcile_orphan_rows()
                if progress and any(reconciled.values()):
                    removed = sum(reconciled.values())
                    progress("warehouse-reconcile", removed, removed)
            return self._rebuild_causal_feature_bars_unlocked(normalized, progress=progress)

    def _rebuild_causal_feature_bars_unlocked(
        self,
        symbol: str,
        *,
        progress: ProgressCallback | None,
    ) -> dict[str, object]:
        conn = self.connect()
        snapshot = self._book_ticker_source_snapshot(symbol)
        raw = conn.execute(
            """
            SELECT count(*)::UBIGINT, count(DISTINCT archive_id)::UINTEGER,
                   min(transaction_time_ms), max(transaction_time_ms),
                   min(event_time_ms), max(event_time_ms)
            FROM current_book_ticker_raw
            WHERE symbol = ?
            """,
            [symbol],
        ).fetchone()
        if raw is None:
            raise ValueError(f"bookTicker raw-row audit returned no result for {symbol}")
        source_rows, source_archives, first_tx, last_tx, first_event, last_event = raw
        source_rows = int(source_rows or 0)
        source_archives = int(source_archives or 0)
        if source_rows <= 0 or first_event is None or last_event is None:
            raise ValueError(f"bookTicker raw-row audit is empty for {symbol}")
        if source_rows != int(snapshot["manifest_rows"]):
            raise ValueError(
                f"bookTicker raw rows do not match manifests for {symbol}: "
                f"raw={source_rows} manifest={snapshot['manifest_rows']}"
            )
        if source_archives != int(snapshot["archive_count"]):
            raise ValueError(
                f"bookTicker raw archive coverage does not match manifests for {symbol}: "
                f"raw={source_archives} manifest={snapshot['archive_count']}"
            )
        built_at_ms = int(time.time() * 1000)
        build_seed = (
            f"{BOOK_TICKER_FEATURE_BUILD_VERSION}\n{symbol}\n"
            f"{snapshot['manifest_fingerprint']}\n{built_at_ms}\n{time.time_ns()}"
        ).encode("ascii")
        build_id = hashlib.sha256(build_seed).hexdigest()
        first_event_day = (int(first_event) // _DAY_MS) * _DAY_MS
        last_event_day = (int(last_event) // _DAY_MS) * _DAY_MS
        event_day_count = ((last_event_day - first_event_day) // _DAY_MS) + 1
        conn.execute("BEGIN TRANSACTION")
        try:
            conn.execute(
                """
                DELETE FROM book_ticker_feature_1s
                WHERE build_id IN (
                    SELECT build_id FROM book_ticker_feature_build_audit
                    WHERE symbol = ? AND status = 'building'
                )
                """,
                [symbol],
            )
            conn.execute(
                """
                UPDATE book_ticker_feature_build_audit
                SET status = 'failed', is_current = false,
                    error = 'interrupted before finalization'
                WHERE symbol = ? AND status = 'building'
                """,
                [symbol],
            )
            conn.execute(
                """
                INSERT INTO book_ticker_feature_build_audit VALUES (
                    ?, ?, ?, 'event_time_ms', ?, 'building', false, ?, ?, ?, ?,
                    ?, ?, ?, ?, 0, NULL, NULL, 0, 0, 0, ?, ''
                )
                """,
                [
                    build_id,
                    TICK_WAREHOUSE_SCHEMA_VERSION,
                    BOOK_TICKER_FEATURE_BUILD_VERSION,
                    symbol,
                    snapshot["manifest_fingerprint"],
                    source_archives,
                    snapshot["manifest_rows"],
                    source_rows,
                    int(first_tx),
                    int(last_tx),
                    int(first_event),
                    int(last_event),
                    built_at_ms,
                ],
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        if progress:
            progress("causal-feature-plan", 0, event_day_count)
            progress("causal-feature-aggregate", 0, source_rows)
        processed_rows = 0
        try:
            for day_index in range(event_day_count):
                chunk_start = first_event_day + day_index * _DAY_MS
                chunk_end = chunk_start + _DAY_MS
                conn.execute(
                    """
                    INSERT INTO book_ticker_feature_1s
                    WITH enriched AS (
                        SELECT *,
                            (event_time_ms // 1000) * 1000 AS second_ms,
                        (bid_price + ask_price) / 2.0 AS mid,
                        (ask_price - bid_price) * 10000.0
                            / ((ask_price + bid_price) / 2.0) AS spread_bps,
                        (bid_qty - ask_qty) / (bid_qty + ask_qty) AS imbalance,
                        (((ask_price * bid_qty + bid_price * ask_qty) / (bid_qty + ask_qty))
                            / ((ask_price + bid_price) / 2.0) - 1.0)
                            * 10000.0 AS microprice_offset_bps
                        FROM current_book_ticker_raw
                        WHERE symbol = ?
                          AND event_time_ms >= ? AND event_time_ms < ?
                    )
                    SELECT
                    ?::VARCHAR AS build_id,
                    symbol,
                    second_ms,
                    first(mid ORDER BY event_time_ms, transaction_time_ms, update_id, archive_id)
                        AS open_mid,
                    max(mid) AS high_mid,
                    min(mid) AS low_mid,
                    last(mid ORDER BY event_time_ms, transaction_time_ms, update_id, archive_id)
                        AS close_mid,
                    last(bid_price ORDER BY event_time_ms, transaction_time_ms, update_id, archive_id)
                        AS close_bid,
                    last(ask_price ORDER BY event_time_ms, transaction_time_ms, update_id, archive_id)
                        AS close_ask,
                    last(bid_qty ORDER BY event_time_ms, transaction_time_ms, update_id, archive_id)
                        AS close_bid_qty,
                    last(ask_qty ORDER BY event_time_ms, transaction_time_ms, update_id, archive_id)
                        AS close_ask_qty,
                    avg(spread_bps) AS event_weighted_spread_bps,
                    max(spread_bps) AS max_spread_bps,
                    avg(imbalance) AS event_weighted_l1_imbalance,
                    last(imbalance ORDER BY event_time_ms, transaction_time_ms, update_id, archive_id)
                        AS close_l1_imbalance,
                    avg(microprice_offset_bps) AS event_weighted_microprice_offset_bps,
                    count(*)::UINTEGER AS quote_updates,
                    quantile_cont((event_time_ms - transaction_time_ms)::DOUBLE, 0.5)
                        AS event_delay_p50_ms,
                    quantile_cont((event_time_ms - transaction_time_ms)::DOUBLE, 0.99)
                        AS event_delay_p99_ms,
                    max(event_time_ms - transaction_time_ms) AS event_delay_max_ms,
                    min(event_time_ms) AS first_event_time_ms,
                    max(event_time_ms) AS last_event_time_ms,
                    last(transaction_time_ms ORDER BY event_time_ms, transaction_time_ms,
                         update_id, archive_id) AS last_transaction_time_ms,
                    count(DISTINCT archive_id)::UINTEGER AS source_archive_count
                    FROM enriched
                    GROUP BY symbol, second_ms
                    ORDER BY symbol, second_ms
                    """,
                    [symbol, chunk_start, chunk_end, build_id],
                )
                chunk_rows = int(
                    conn.execute(
                        """
                        SELECT coalesce(sum(quote_updates), 0)::UBIGINT
                        FROM book_ticker_feature_1s
                        WHERE build_id = ? AND second_ms >= ? AND second_ms < ?
                        """,
                        [build_id, chunk_start, chunk_end],
                    ).fetchone()[0]
                )
                processed_rows += chunk_rows
                if progress:
                    progress("causal-feature-plan", day_index + 1, event_day_count)
                    progress("causal-feature-aggregate", processed_rows, source_rows)
            audit = conn.execute(
                """
                SELECT count(*)::UBIGINT,
                       sum(quote_updates)::UBIGINT,
                       min(second_ms), max(second_ms),
                       count(*) - count(DISTINCT second_ms) AS duplicate_seconds,
                       count(*) FILTER (
                           WHERE NOT isfinite(open_mid) OR NOT isfinite(high_mid)
                              OR NOT isfinite(low_mid) OR NOT isfinite(close_mid)
                              OR NOT isfinite(close_bid) OR NOT isfinite(close_ask)
                              OR NOT isfinite(close_bid_qty) OR NOT isfinite(close_ask_qty)
                              OR close_bid <= 0 OR close_ask <= 0 OR close_bid >= close_ask
                              OR close_bid_qty <= 0 OR close_ask_qty <= 0
                              OR low_mid > high_mid OR open_mid < low_mid OR open_mid > high_mid
                              OR close_mid < low_mid OR close_mid > high_mid
                              OR quote_updates <= 0 OR source_archive_count <= 0
                              OR first_event_time_ms < second_ms
                              OR last_event_time_ms >= second_ms + 1000
                              OR first_event_time_ms > last_event_time_ms
                              OR last_transaction_time_ms > last_event_time_ms
                              OR event_delay_p50_ms < 0 OR event_delay_p99_ms < 0
                              OR event_delay_max_ms < 0
                       )::UBIGINT
                FROM book_ticker_feature_1s
                WHERE build_id = ?
                """,
                [build_id],
            ).fetchone()
            if audit is None:
                raise ValueError("causal feature-bar validation returned no result")
            feature_rows, quote_update_sum, first_second, last_second, duplicates, invalid = (
                int(value or 0) for value in audit
            )
            if feature_rows <= 0 or quote_update_sum != source_rows or duplicates or invalid:
                raise ValueError(
                    "causal feature-bar validation failed: "
                    f"rows={feature_rows} quote_updates={quote_update_sum}/{source_rows} "
                    f"duplicates={duplicates} invalid={invalid}"
                )
            if first_second != (int(first_event) // 1000) * 1000:
                raise ValueError("causal feature bars do not start at the first available event second")
            if last_second != (int(last_event) // 1000) * 1000:
                raise ValueError("causal feature bars do not end at the last available event second")
            final_snapshot = self._book_ticker_source_snapshot(symbol)
            if final_snapshot["manifest_fingerprint"] != snapshot["manifest_fingerprint"]:
                raise RuntimeError("bookTicker source manifests changed during feature-bar rebuild")

            conn.execute("BEGIN TRANSACTION")
            try:
                conn.execute(
                    "UPDATE book_ticker_feature_build_audit SET is_current = false "
                    "WHERE symbol = ? AND is_current",
                    [symbol],
                )
                conn.execute("DROP TABLE IF EXISTS book_ticker_1s")
                conn.execute(
                    "DELETE FROM book_ticker_feature_1s "
                    "WHERE symbol = ? AND build_id <> ?",
                    [symbol, build_id],
                )
                conn.execute(
                    """
                    UPDATE book_ticker_feature_build_audit
                    SET status = 'complete', is_current = true,
                        feature_rows = ?, first_feature_second_ms = ?,
                        last_feature_second_ms = ?, duplicate_seconds = ?,
                        invalid_feature_rows = ?, quote_update_sum = ?, error = ''
                    WHERE build_id = ? AND symbol = ? AND status = 'building'
                    """,
                    [
                        feature_rows,
                        first_second,
                        last_second,
                        duplicates,
                        invalid,
                        quote_update_sum,
                        build_id,
                        symbol,
                    ],
                )
                updated = conn.execute(
                    "SELECT count(*) FROM book_ticker_feature_build_audit "
                    "WHERE build_id = ? AND status = 'complete' AND is_current",
                    [build_id],
                ).fetchone()[0]
                if int(updated) != 1:
                    raise RuntimeError("causal feature build audit finalization failed")
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        except Exception as exc:
            conn.execute("BEGIN TRANSACTION")
            try:
                conn.execute(
                    "DELETE FROM book_ticker_feature_1s WHERE build_id = ?",
                    [build_id],
                )
                conn.execute(
                    """
                    UPDATE book_ticker_feature_build_audit
                    SET status = 'failed', is_current = false, error = ?
                    WHERE build_id = ? AND status = 'building'
                    """,
                    [f"{type(exc).__name__}: {exc}"[:1000], build_id],
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
            raise
        if progress:
            progress("causal-feature-finalize", feature_rows, feature_rows)
        return self.require_causal_feature_bars(symbol)

    def require_causal_feature_bars(self, symbol: str) -> dict[str, object]:
        """Return verified provenance or reject absent, stale, or partial feature bars.

        Args:
            symbol: Selected native futures symbol.

        Returns:
            Verified current causal build receipt and manifest identity.

        Raises:
            ValueError: The build is unavailable, stale or physically incomplete.
        """

        normalized = normalize_symbol(symbol)
        snapshot = self._book_ticker_source_snapshot(normalized)
        conn = self.connect()
        rows = conn.execute(
            """
            SELECT * FROM book_ticker_feature_build_audit
            WHERE symbol = ? AND status = 'complete' AND is_current
            ORDER BY built_at_ms DESC, build_id DESC
            """,
            [normalized],
        ).fetchall()
        if len(rows) != 1:
            raise ValueError(
                f"{normalized} requires exactly one current causal feature build; found {len(rows)}"
            )
        columns = [item[0] for item in conn.description]
        evidence = dict(zip(columns, rows[0], strict=True))
        if evidence["schema_version"] != TICK_WAREHOUSE_SCHEMA_VERSION:
            raise ValueError("causal feature build uses an unsupported warehouse schema")
        if evidence["feature_build_version"] != BOOK_TICKER_FEATURE_BUILD_VERSION:
            raise ValueError("causal feature build uses an unsupported aggregation contract")
        if evidence["availability_clock"] != "event_time_ms":
            raise ValueError("causal feature build does not use the availability clock")
        if evidence["manifest_fingerprint"] != snapshot["manifest_fingerprint"]:
            raise ValueError("causal feature build is stale relative to current source manifests")
        if int(evidence["source_manifest_rows"]) != int(snapshot["manifest_rows"]):
            raise ValueError("causal feature build source-row provenance is inconsistent")
        materialized = conn.execute(
            """
            SELECT count(*)::UBIGINT, sum(quote_updates)::UBIGINT,
                   min(second_ms), max(second_ms),
                   count(*) - count(DISTINCT second_ms) AS duplicate_seconds
            FROM book_ticker_feature_1s
            WHERE symbol = ? AND build_id = ?
            """,
            [normalized, evidence["build_id"]],
        ).fetchone()
        if materialized is None:
            raise ValueError("causal feature build materialization audit returned no result")
        feature_rows, quote_updates, first_second, last_second, duplicates = (
            int(value or 0) for value in materialized
        )
        if (
            feature_rows != int(evidence["feature_rows"])
            or quote_updates != int(evidence["source_raw_rows"])
            or first_second != int(evidence["first_feature_second_ms"])
            or last_second != int(evidence["last_feature_second_ms"])
            or duplicates != 0
            or int(evidence["duplicate_seconds"]) != 0
            or int(evidence["invalid_feature_rows"]) != 0
        ):
            raise ValueError("causal feature build is partial or failed its recorded integrity audit")
        output = {key: value for key, value in evidence.items() if key != "error"}
        output["verified"] = True
        output["manifest_current"] = True
        return output

    def causal_feature_evidence(self, symbol: str) -> dict[str, object]:
        """Inspect the selected causal feature build without substituting older evidence.

        Args:
            symbol: Selected native futures symbol.

        Returns:
            Verified current build receipt or explicit missing-or-stale status
            with its qualification reason.
        """
        normalized = normalize_symbol(symbol)
        try:
            return self.require_causal_feature_bars(normalized)
        except ValueError as exc:
            return {
                "symbol": normalized,
                "status": "missing_or_stale",
                "verified": False,
                "error": str(exc),
            }

    def reserve_terminal_holdout(
        self,
        *,
        symbol: str,
        first_utc_day: int,
        last_utc_day: int,
        candidate_sha256: str,
        source_manifest_fingerprint: str,
        source_feature_build_id: str,
        feature_version: str,
        model_schema_version: str,
        prequential_report_sha256: str,
    ) -> dict[str, object]:
        """Irreversibly reserve a non-overlapping terminal market period once.

        Args:
            symbol: Selected supported native futures symbol.
            first_utc_day: Inclusive first UTC epoch-day index.
            last_utc_day: Inclusive last UTC epoch-day index.
            candidate_sha256: Selected candidate payload digest.
            source_manifest_fingerprint: Selected source manifest digest.
            source_feature_build_id: Selected causal feature build digest.
            feature_version: Selected feature contract identifier.
            model_schema_version: Selected model schema identifier.
            prequential_report_sha256: Qualified preceding evaluation report digest.

        Returns:
            Durable reservation identity, selected day bounds and reservation clock.

        Raises:
            ValueError: The selection is invalid or overlaps a previously
                reserved or consumed population.
        """

        normalized = normalize_symbol(symbol, default="")
        if not is_supported_major_symbol(normalized):
            raise ValueError("unsupported terminal holdout symbol")
        first_day = nonnegative_native_integer(first_utc_day, "first_utc_day")
        last_day = nonnegative_native_integer(last_utc_day, "last_utc_day")
        if first_day > last_day or last_day > ((1 << 63) - 1) // _DAY_MS:
            raise ValueError("terminal holdout UTC-day range is invalid")
        digests = {
            field: _terminal_digest(value, field)
            for field, value in (
                ("candidate_sha256", candidate_sha256),
                ("source_manifest_fingerprint", source_manifest_fingerprint),
                ("source_feature_build_id", source_feature_build_id),
                ("prequential_report_sha256", prequential_report_sha256),
            )
        }
        if not isinstance(feature_version, str) or not isinstance(
            model_schema_version, str
        ):
            raise ValueError("terminal holdout model contracts must be text")
        feature_contract = feature_version.strip()
        model_contract = model_schema_version.strip()
        if not feature_contract or not model_contract:
            raise ValueError("terminal holdout model contracts cannot be empty")
        now_ms = int(time.time() * 1000)
        reservation_seed = (
            f"{normalized}\n{first_day}\n{last_day}\n{digests['candidate_sha256']}\n"
            f"{digests['source_manifest_fingerprint']}\n{now_ms}\n{time.time_ns()}"
        ).encode("ascii")
        reservation_id = hashlib.sha256(reservation_seed).hexdigest()
        lock_path = self.path.with_suffix(self.path.suffix + ".writer.lock")
        with _exclusive_operation_lock(lock_path):
            conn = self.connect()
            conn.execute("BEGIN TRANSACTION")
            try:
                overlaps = conn.execute(
                    """
                    SELECT reservation_id, first_utc_day, last_utc_day, status
                    FROM terminal_holdout_audit
                    WHERE symbol = ?
                      AND first_utc_day <= ? AND last_utc_day >= ?
                    ORDER BY reserved_at_ms, reservation_id
                    """,
                    [normalized, last_day, first_day],
                ).fetchall()
                if overlaps:
                    prior = overlaps[0]
                    raise ValueError(
                        "terminal holdout overlaps a previously consumed or reserved period: "
                        f"reservation={prior[0]} days={prior[1]}..{prior[2]} status={prior[3]}"
                    )
                conn.execute(
                    """
                    INSERT INTO terminal_holdout_audit (
                        reservation_id, symbol, first_utc_day, last_utc_day,
                        candidate_sha256, source_manifest_fingerprint,
                        source_feature_build_id, feature_version,
                        model_schema_version, prequential_report_sha256,
                        status, reserved_at_ms, completed_at_ms,
                        result_status, error
                    ) VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'reserved', ?, NULL, '', ''
                    )
                    """,
                    [
                        reservation_id,
                        normalized,
                        first_day,
                        last_day,
                        digests["candidate_sha256"],
                        digests["source_manifest_fingerprint"],
                        digests["source_feature_build_id"],
                        feature_contract,
                        model_contract,
                        digests["prequential_report_sha256"],
                        now_ms,
                    ],
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return {
            "reservation_id": reservation_id,
            "symbol": normalized,
            "first_utc_day": first_day,
            "last_utc_day": last_day,
            "candidate_sha256": digests["candidate_sha256"],
            "prequential_report_sha256": digests["prequential_report_sha256"],
            "status": "reserved",
            "reserved_at_ms": now_ms,
        }

    def finalize_terminal_holdout(
        self,
        reservation_id: str,
        *,
        result_status: str,
        error: str = "",
    ) -> dict[str, object]:
        """Finalize one previously reserved terminal period without releasing it.

        Args:
            reservation_id: Exact existing terminal reservation digest.
            result_status: Accepted, validated, rejected or evaluation_error.
            error: Optional bounded diagnostic detail for the retained result.

        Returns:
            Final reservation status, result and completion clock.

        Raises:
            ValueError: The reservation or result is invalid, missing or
                already finalized.
        """
        reservation = _terminal_digest(reservation_id, "reservation_id")
        if not isinstance(result_status, str):
            raise ValueError("terminal holdout result_status must be text")
        result = result_status.strip().lower()
        if result not in {"accepted", "validated", "rejected", "evaluation_error"}:
            raise ValueError("terminal holdout result_status is invalid")
        if not isinstance(error, str):
            raise ValueError("terminal holdout error detail must be text")
        detail = error.strip()[:2_000]
        status = "failed" if result == "evaluation_error" else "complete"
        completed_at_ms = int(time.time() * 1000)
        lock_path = self.path.with_suffix(self.path.suffix + ".writer.lock")
        with _exclusive_operation_lock(lock_path):
            conn = self.connect()
            current = conn.execute(
                "SELECT status FROM terminal_holdout_audit WHERE reservation_id = ?",
                [reservation],
            ).fetchone()
            if current is None:
                raise ValueError("terminal holdout reservation does not exist")
            if str(current[0]) != "reserved":
                raise ValueError("terminal holdout reservation has already been finalized")
            conn.execute(
                """
                UPDATE terminal_holdout_audit
                SET status = ?, completed_at_ms = ?, result_status = ?, error = ?
                WHERE reservation_id = ? AND status = 'reserved'
                """,
                [status, completed_at_ms, result, detail, reservation],
            )
        return {
            "reservation_id": reservation,
            "status": status,
            "result_status": result,
            "completed_at_ms": completed_at_ms,
            "error": detail,
        }

    def _ingest_trades_csv(
        self,
        csv_path: Path,
        *,
        has_header: bool,
        symbol: str,
        archive_id: str,
        period: str,
    ) -> dict[str, int]:
        start_ms, end_ms = _period_bounds_ms(period)
        conn = self.connect()
        conn.execute("SET preserve_insertion_order=true")
        conn.execute("DROP TABLE IF EXISTS stage_trades")
        conn.execute(
            """
            CREATE TEMP TABLE stage_trades AS
            SELECT
                row_number() OVER ()::UBIGINT AS source_row,
                id::UBIGINT AS trade_id,
                price::DOUBLE AS price,
                qty::DOUBLE AS qty,
                quote_qty::DOUBLE AS quote_qty,
                time::BIGINT AS trade_time_ms,
                CASE lower(trim(is_buyer_maker::VARCHAR))
                    WHEN 'true' THEN true WHEN '1' THEN true
                    WHEN 'false' THEN false WHEN '0' THEN false
                    ELSE NULL
                END AS buyer_is_maker
            FROM read_csv(
                ?, header=?, strict_mode=true,
                columns={
                    'id':'UBIGINT', 'price':'DOUBLE', 'qty':'DOUBLE',
                    'quote_qty':'DOUBLE', 'time':'BIGINT', 'is_buyer_maker':'VARCHAR'
                }
            )
            """,
            [str(csv_path), has_header],
        )
        conn.execute("SET preserve_insertion_order=false")
        row = conn.execute(
            """
            WITH sequenced AS (
                SELECT *, lag(trade_id) OVER (ORDER BY source_row) AS previous_id,
                          lag(trade_time_ms) OVER (ORDER BY source_row) AS previous_time
                FROM stage_trades
            )
            SELECT count(*)::UBIGINT, min(trade_time_ms), max(trade_time_ms),
                count(*) FILTER (
                    WHERE NOT isfinite(price) OR NOT isfinite(qty) OR NOT isfinite(quote_qty)
                       OR price <= 0 OR qty <= 0 OR quote_qty <= 0 OR buyer_is_maker IS NULL
                       OR trade_time_ms NOT BETWEEN ? AND ?
                )::UBIGINT,
                count(*) - count(DISTINCT trade_id),
                count(*) FILTER (
                    WHERE previous_time IS NOT NULL
                      AND (trade_time_ms < previous_time OR trade_id <= previous_id)
                )::UBIGINT
            FROM sequenced
            """,
            [start_ms, end_ms],
        ).fetchone()
        if row is None:
            raise ValueError("trades validation returned no result")
        rows_read, first_ms, last_ms, invalid, duplicates, out_of_order = (int(value or 0) for value in row)
        if rows_read <= 0 or invalid or duplicates or out_of_order:
            raise ValueError(
                "trades validation failed: "
                f"rows={rows_read} invalid={invalid} duplicates={duplicates} out_of_order={out_of_order}"
            )
        conn.execute("DELETE FROM trade_raw WHERE archive_id = ?", [archive_id])
        conn.execute("DELETE FROM trade_1s WHERE archive_id = ?", [archive_id])
        conn.execute(
                """
                INSERT INTO trade_raw
                SELECT ?, ?, trade_id, price, qty, quote_qty, trade_time_ms, buyer_is_maker
                FROM stage_trades ORDER BY trade_time_ms, trade_id
                """,
                [archive_id, symbol],
            )
        conn.execute(
                """
                INSERT INTO trade_1s
                SELECT
                    ?, ?, (trade_time_ms // 1000) * 1000 AS second_ms,
                    first(price ORDER BY trade_time_ms, trade_id), max(price), min(price),
                    last(price ORDER BY trade_time_ms, trade_id),
                    sum(qty), sum(quote_qty),
                    sum(CASE WHEN NOT buyer_is_maker THEN qty ELSE 0 END),
                    sum(CASE WHEN buyer_is_maker THEN qty ELSE 0 END),
                    (sum(CASE WHEN NOT buyer_is_maker THEN qty ELSE 0 END)
                        - sum(CASE WHEN buyer_is_maker THEN qty ELSE 0 END)) / sum(qty),
                    count(*)::UINTEGER
                FROM stage_trades GROUP BY second_ms ORDER BY second_ms
                """,
                [archive_id, symbol],
            )
        derived_rows = int(
            conn.execute(
                "SELECT count(*) FROM trade_1s WHERE archive_id = ?",
                [archive_id],
            ).fetchone()[0]
        )
        return {
            "rows_read": rows_read,
            "derived_rows": derived_rows,
            "first_exchange_time_ms": first_ms,
            "last_exchange_time_ms": last_ms,
            "invalid_rows": invalid,
            "duplicate_ids": duplicates,
            "update_id_regressions": 0,
            "event_time_regressions": 0,
            "out_of_order_rows": out_of_order,
            "crossed_books": 0,
        }

    def _ingest_book_depth_csv(
        self,
        csv_path: Path,
        *,
        symbol: str,
        archive_id: str,
        period: str,
    ) -> dict[str, int]:
        start_ms, end_ms = _period_bounds_ms(period)
        conn = self.connect()
        conn.execute("DROP TABLE IF EXISTS stage_book_depth")
        conn.execute(
            """
            CREATE TEMP TABLE stage_book_depth AS
            SELECT
                epoch_ms(strptime(timestamp, '%Y-%m-%d %H:%M:%S'))::BIGINT AS timestamp_ms,
                percentage::DECIMAL(4,2) AS percentage,
                depth::DOUBLE AS depth,
                notional::DOUBLE AS notional
            FROM read_csv(
                ?, header=true, strict_mode=true,
                columns={
                    'timestamp':'VARCHAR','percentage':'DECIMAL(4,2)',
                    'depth':'DOUBLE','notional':'DOUBLE'
                }
            )
            """,
            [str(csv_path)],
        )
        row = conn.execute(
            """
            SELECT count(*)::UBIGINT, min(timestamp_ms), max(timestamp_ms),
                count(*) FILTER (
                    WHERE percentage NOT IN (-5,-4,-3,-2,-1,-0.20,0.20,1,2,3,4,5)
                       OR NOT isfinite(depth) OR NOT isfinite(notional)
                       OR depth < 0 OR notional < 0 OR timestamp_ms NOT BETWEEN ? AND ?
                )::UBIGINT,
                count(*) - count(DISTINCT (timestamp_ms, percentage))
            FROM stage_book_depth
            """,
            [start_ms, end_ms],
        ).fetchone()
        if row is None:
            raise ValueError("bookDepth validation returned no result")
        rows_read, first_ms, last_ms, invalid, duplicates = (int(value or 0) for value in row)
        group_row = conn.execute(
            """
            WITH grouped AS (
                SELECT timestamp_ms, count(*) AS band_count,
                       count(*) FILTER (WHERE abs(percentage) = 0.20) AS fine_band_count
                FROM stage_book_depth
                GROUP BY timestamp_ms
            )
            SELECT count(*) FILTER (
                       WHERE band_count NOT IN (10, 12)
                          OR (band_count = 10 AND fine_band_count <> 0)
                          OR (band_count = 12 AND fine_band_count <> 2)
                   ),
                   count(*)
            FROM grouped
            """
        ).fetchone()
        if group_row is None:
            raise ValueError("bookDepth group validation returned no result")
        expected_groups, derived_rows = (int(value or 0) for value in group_row)
        if rows_read <= 0 or invalid or duplicates or expected_groups:
            raise ValueError(
                "bookDepth validation failed: "
                f"rows={rows_read} invalid={invalid} duplicates={duplicates} incomplete_groups={expected_groups}"
            )
        conn.execute("DELETE FROM book_depth_aggregate_raw WHERE archive_id = ?", [archive_id])
        conn.execute(
                """
                INSERT INTO book_depth_aggregate_raw
                SELECT ?, ?, timestamp_ms, percentage, depth, notional
                FROM stage_book_depth ORDER BY timestamp_ms, percentage
                """,
                [archive_id, symbol],
            )
        return {
            "rows_read": rows_read,
            "derived_rows": derived_rows,
            "first_exchange_time_ms": first_ms,
            "last_exchange_time_ms": last_ms,
            "invalid_rows": invalid,
            "duplicate_ids": duplicates,
            "update_id_regressions": 0,
            "event_time_regressions": 0,
            "out_of_order_rows": 0,
            "crossed_books": 0,
        }

    def _result_from_manifest(
        self,
        payload: Mapping[str, object],
        *,
        status: str | None = None,
    ) -> TickArchiveIngestResult:
        def integer(name: str) -> int:
            value = payload.get(name, 0)
            return int(value or 0)

        def optional_integer(name: str) -> int | None:
            value = payload.get(name)
            return None if value is None else int(value)

        return TickArchiveIngestResult(
            archive_id=str(payload.get("archive_id", "")),
            status=status or str(payload.get("status", "")),
            symbol=str(payload.get("symbol", "")),
            data_type=str(payload.get("data_type", "")),
            period=str(payload.get("period", "")),
            url=str(payload.get("url", "")),
            archive_path=str(payload.get("archive_path", "")),
            source_sha256=str(payload.get("source_sha256", "")),
            expected_sha256=str(payload.get("expected_sha256", "")),
            compressed_bytes=integer("compressed_bytes"),
            uncompressed_bytes=integer("uncompressed_bytes"),
            rows_read=integer("rows_read"),
            derived_rows=integer("derived_rows"),
            first_exchange_time_ms=optional_integer("first_exchange_time_ms"),
            last_exchange_time_ms=optional_integer("last_exchange_time_ms"),
            invalid_rows=integer("invalid_rows"),
            duplicate_ids=integer("duplicate_ids"),
            update_id_regressions=integer("update_id_regressions"),
            event_time_regressions=integer("event_time_regressions"),
            out_of_order_rows=integer("out_of_order_rows"),
            crossed_books=integer("crossed_books"),
            error=str(payload.get("error", "")),
        )

    def evidence(self, symbol: str) -> dict[str, object]:
        """Summarize current retained archive and causal feature evidence.

        Args:
            symbol: Selected native futures symbol.

        Returns:
            Warehouse and engine identity, selected product row and archive
            counts, exchange-clock span, checksum status and causal build evidence.

        This summary is not a substitute for physical corpus certification.
        """
        symbol = normalize_symbol(symbol)
        rows = self.connect().execute(
            """
            SELECT data_type, count(*) AS archive_count, count(DISTINCT period) AS unique_days,
                   sum(rows_read) AS raw_rows, sum(derived_rows) AS derived_rows,
                   min(first_exchange_time_ms) AS first_ms,
                   max(last_exchange_time_ms) AS last_ms,
                   sum(invalid_rows) AS invalid_rows,
                   sum(duplicate_ids) AS duplicate_ids,
                   sum(update_id_regressions) AS update_id_regressions,
                   sum(event_time_regressions) AS event_time_regressions,
                   sum(out_of_order_rows) AS out_of_order_rows,
                   sum(crossed_books) AS crossed_books,
                   bool_and(checksum_status = 'verified' AND source_sha256 = expected_sha256) AS hashes_verified
            FROM archive_manifest
            WHERE symbol = ? AND status = 'complete' AND is_current
            GROUP BY data_type ORDER BY data_type
            """,
            [symbol],
        ).fetchall()
        columns = [item[0] for item in self.connect().description]
        by_type = [dict(zip(columns, row, strict=True)) for row in rows]
        first_values = [int(item["first_ms"]) for item in by_type if item.get("first_ms") is not None]
        last_values = [int(item["last_ms"]) for item in by_type if item.get("last_ms") is not None]
        first_ms = min(first_values) if first_values else None
        last_ms = max(last_values) if last_values else None
        span_days = (
            max(0.0, (last_ms - first_ms) / 86_400_000.0)
            if first_ms is not None and last_ms is not None
            else 0.0
        )
        return {
            "schema_version": TICK_WAREHOUSE_SCHEMA_VERSION,
            "engine": "duckdb",
            "engine_version": duckdb.__version__,
            "database_path": str(self.path),
            "symbol": symbol,
            "first_exchange_time_ms": first_ms,
            "last_exchange_time_ms": last_ms,
            "span_days": span_days,
            "data_types": by_type,
            "hashes_verified": bool(by_type) and all(bool(item["hashes_verified"]) for item in by_type),
            "causal_feature_bars": self.causal_feature_evidence(symbol),
        }


__all__ = [
    "BOOK_TICKER_FEATURE_BUILD_VERSION",
    "MicrostructureWarehouse",
    "SUPPORTED_TICK_ARCHIVES",
    "TICK_WAREHOUSE_SCHEMA_VERSION",
    "TickArchiveIngestResult",
    "create_archive_http_session",
    "official_tick_archive_url",
]
