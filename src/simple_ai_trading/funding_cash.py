"""Exact linear funding cash for supplied events, not complete account P&L."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
import hashlib
import re
from typing import Sequence

from .json_contract import decode_strict_json


USDM_SYMBOLS = frozenset(("BTCUSDT", "ETHUSDT", "SOLUSDT"))
MAX_HISTORY_ROWS = 1_000
MAX_HISTORY_BYTES = 5_000_000


def _valid_sha256(value: str) -> bool:
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _decimal_fraction(value: object) -> Fraction:
    if (
        type(value) is not str
        or len(value) > 128
        or re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", value) is None
    ):
        raise ValueError("funding numeric field is not a finite decimal string")
    return Fraction(value)


@dataclass(frozen=True)
class LinearFundingSettlement:
    symbol: str
    payment_asset: str
    funding_time_ms: int
    rate: Fraction
    settlement_mark: Fraction
    source_body_sha256: str
    rate_type: str | None = None

    def __post_init__(self) -> None:
        if (
            type(self.symbol) is not str
            or self.symbol not in USDM_SYMBOLS
            or type(self.payment_asset) is not str
            or self.payment_asset != "USDT"
            or type(self.funding_time_ms) is not int
            or not 0 <= self.funding_time_ms < 2**63
            or type(self.rate) is not Fraction
            or type(self.settlement_mark) is not Fraction
            or self.settlement_mark <= 0
            or not _valid_sha256(self.source_body_sha256)
            or (
                self.rate_type is not None
                and (type(self.rate_type) is not str or self.rate_type != "Regular")
            )
        ):
            raise ValueError("linear funding settlement contract is invalid")


def parse_binance_usdm_funding_history(
    raw_body: bytes, *, expected_sha256: str, expected_symbol: str
) -> tuple[LinearFundingSettlement, ...]:
    """Parse hash-matched public funding rows without fetching or proving coverage.

    Only BTC/ETH/SOL USDT linear contracts are supported. Empty/truncated pages do
    not prove absence of payments; callers must reconcile the full expected event
    population and capture origin before admitting a cash-qualified label. A source
    digest proves byte identity, not exchange origin or authenticity.

    Args:
        raw_body: Exact bounded UTF-8 response bytes retained by the caller.
        expected_sha256: Expected digest of those exact raw bytes.
        expected_symbol: Supported linear USDT product identity.

    Returns:
        Ordered immutable settlement rows with exact rational rates and marks.

    Raises:
        ValueError: Raw body identity, schema, units, source clocks or numeric
            strings are invalid.
    """
    if (
        type(raw_body) is not bytes
        or len(raw_body) > MAX_HISTORY_BYTES
        or not _valid_sha256(expected_sha256)
        or hashlib.sha256(raw_body).hexdigest() != expected_sha256
        or type(expected_symbol) is not str
        or expected_symbol not in USDM_SYMBOLS
    ):
        raise ValueError("funding response source binding is invalid")
    try:
        payload = decode_strict_json(raw_body.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise ValueError("funding response JSON is invalid") from exc
    if not isinstance(payload, list) or len(payload) > MAX_HISTORY_ROWS:
        raise ValueError("funding response must be a bounded row array")
    settlements: list[LinearFundingSettlement] = []
    required = {"symbol", "fundingTime", "fundingRate", "markPrice"}
    for row in payload:
        if (
            not isinstance(row, dict)
            or not required <= row.keys()
            or not row.keys() <= required | {"rateType"}
            or row["symbol"] != expected_symbol
        ):
            raise ValueError("funding row schema or symbol is invalid")
        settlement = LinearFundingSettlement(
            symbol=expected_symbol,
            payment_asset="USDT",
            funding_time_ms=row["fundingTime"],
            rate=_decimal_fraction(row["fundingRate"]),
            settlement_mark=_decimal_fraction(row["markPrice"]),
            source_body_sha256=expected_sha256,
            rate_type=row.get("rateType"),
        )
        if (
            settlements
            and settlement.funding_time_ms <= settlements[-1].funding_time_ms
        ):
            raise ValueError("funding events are duplicated or not strictly increasing")
        settlements.append(settlement)
    return tuple(settlements)


class FundingEntitlement(Enum):
    HELD = "held"
    NOT_HELD = "not_held"
    UNKNOWN = "unknown"


def reconcile_funding_event_population(
    settlements: Sequence[LinearFundingSettlement],
    expected_events: Sequence[tuple[int, Fraction]],
    *,
    expected_symbol: str,
) -> tuple[LinearFundingSettlement, ...]:
    """Require exact ordered time/rate coverage of an independently certified list.

    Missing, extra, repeated or conflicting events cannot qualify mark coverage.
    This checks alignment only; the caller must validate the expected population
    source certificate, UTC boundaries and completeness independently.

    Args:
        settlements: Ordered retained marked funding event records.
        expected_events: Independently certified ordered pairs of Unix millisecond
            clock and exact rational rate.
        expected_symbol: Supported linear product identity required on every
            settlement.

    Returns:
        The exact ordered settlement tuple when the populations match.

    Raises:
        ValueError: Population size, ordering, event identity, symbol or rate
            differs.
    """
    if (
        type(expected_symbol) is not str
        or expected_symbol not in USDM_SYMBOLS
        or not isinstance(settlements, Sequence)
        or not isinstance(expected_events, Sequence)
    ):
        raise ValueError("funding mark population does not match expected events")
    settlements, expected_events = tuple(settlements), tuple(expected_events)
    if len(settlements) != len(expected_events):
        raise ValueError("funding mark population does not match expected events")
    previous_time: int | None = None
    for settlement, expected in zip(settlements, expected_events, strict=True):
        if (
            not isinstance(expected, tuple)
            or len(expected) != 2
            or type(expected[0]) is not int
            or not 0 <= expected[0] < 2**63
            or type(expected[1]) is not Fraction
            or type(settlement) is not LinearFundingSettlement
            or settlement.symbol != expected_symbol
            or (settlement.funding_time_ms, settlement.rate) != expected
            or (previous_time is not None and expected[0] <= previous_time)
        ):
            raise ValueError(
                "funding mark population has unqualified or conflicting events"
            )
        previous_time = expected[0]
    return tuple(settlements)


@dataclass(frozen=True)
class FundingCashBounds:
    payment_asset: str
    cash_lower: Fraction
    cash_upper: Fraction
    entry_relative_lower_bps: Fraction
    entry_relative_upper_bps: Fraction
    uncertain_entitlement_events: int
    supplied_events: int
    source_body_sha256: tuple[str, ...]

    @property
    def cash_amount_exact(self) -> bool:
        """Identify when the supplied-event cash enclosure is a single amount.

        Returns:
            True when the exact lower and upper cash bounds are equal.
        """
        return self.cash_lower == self.cash_upper


def funding_cash_bounds_for_events(
    settlements: Sequence[LinearFundingSettlement],
    entitlements: Sequence[FundingEntitlement],
    *,
    expected_symbol: str,
    signed_base_quantity: Fraction,
    entry_price: Fraction,
) -> FundingCashBounds:
    """Bound supplied-event funding cash without guessing settlement entitlement.

    Positive quantity is long; positive cash is received. Unknown entitlement
    encloses both zero and the payment, independently for each event. This is a
    conservative enclosure, not proof that its extreme is jointly attainable. It
    excludes fees, financing, FX, rounding and unprovided events. A timestamp
    comparison, supplied HELD flag or digest alone is not admission evidence.

    Args:
        settlements: Ordered supplied marked funding event records.
        entitlements: Aligned held, not-held or unknown classification for each
            event.
        expected_symbol: Supported linear product identity.
        signed_base_quantity: Exact nonzero rational signed base quantity.
        entry_price: Exact positive rational entry price for notional normalization.

    Returns:
        Exact cash bounds in USDT, entry-relative basis-point bounds, uncertainty
        counts and source digests.

    Raises:
        ValueError: Position, event order, product or entitlement evidence is
            invalid.
    """
    if (
        type(expected_symbol) is not str
        or expected_symbol not in USDM_SYMBOLS
        or not isinstance(settlements, Sequence)
        or not isinstance(entitlements, Sequence)
        or type(signed_base_quantity) is not Fraction
        or signed_base_quantity == 0
        or type(entry_price) is not Fraction
        or entry_price <= 0
    ):
        raise ValueError("funding cash position contract is invalid")
    settlements, entitlements = tuple(settlements), tuple(entitlements)
    if len(settlements) != len(entitlements):
        raise ValueError("funding cash position contract is invalid")
    lower = upper = Fraction(0)
    uncertain = 0
    previous_time: int | None = None
    sources: set[str] = set()
    for settlement, entitlement in zip(settlements, entitlements, strict=True):
        if (
            type(settlement) is not LinearFundingSettlement
            or settlement.symbol != expected_symbol
            or not isinstance(entitlement, FundingEntitlement)
            or (
                previous_time is not None
                and settlement.funding_time_ms <= previous_time
            )
        ):
            raise ValueError("funding event population or entitlement is invalid")
        previous_time = settlement.funding_time_ms
        sources.add(settlement.source_body_sha256)
        payment = -signed_base_quantity * settlement.settlement_mark * settlement.rate
        if entitlement is FundingEntitlement.HELD:
            lower += payment
            upper += payment
        elif entitlement is FundingEntitlement.UNKNOWN:
            lower += min(Fraction(0), payment)
            upper += max(Fraction(0), payment)
            uncertain += 1
    entry_notional = abs(signed_base_quantity) * entry_price
    return FundingCashBounds(
        payment_asset="USDT",
        cash_lower=lower,
        cash_upper=upper,
        entry_relative_lower_bps=lower / entry_notional * 10_000,
        entry_relative_upper_bps=upper / entry_notional * 10_000,
        uncertain_entitlement_events=uncertain,
        supplied_events=len(settlements),
        source_body_sha256=tuple(sorted(sources)),
    )
