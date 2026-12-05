"""Exchange/account reconciliation against the local autonomous position ledger."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

from .assets import SUPPORTED_MAJOR_QUOTE_ASSETS
from .autonomous_control import default_paper_journal_path
from .binance_account_validation import account_quantity_rejection
from .binance_execution_storage import BinanceExecutionStorage
from .binance_runtime_control import BinanceRuntimeControl
from .positions import OpenPosition, PositionsStore, bot_ownership_rejection_reason
from .storage import paths_refer_to_same_file, sqlite_companion_paths
from .types import RuntimeConfig


@dataclass(frozen=True)
class ExchangeExposure:
    """A position or balance projected from one exchange account snapshot.

    Quantity is denominated in the base asset. Entry price and notional are
    denominated in the configured quote asset when valuation is available.
    """

    symbol: str
    market_type: str
    side: str
    qty: float
    entry_price: float
    notional: float
    source: str

    def asdict(self) -> dict[str, object]:
        """Serialize the report fields.

        Returns:
            A fresh mapping of exposure identity, quantities, valuation and source.
        """
        return asdict(self)


@dataclass(frozen=True)
class ReconciliationMismatch:
    """A difference or unusable observation in a scoped reconciliation.

    Local and exchange quantities use the same base asset unit.
    Difference is the exchange quantity minus the local quantity.
    """

    symbol: str
    side: str
    local_qty: float
    exchange_qty: float
    difference: float
    reason: str

    def asdict(self) -> dict[str, object]:
        """Serialize the report fields.

        Returns:
            A fresh mapping of the affected instrument, quantities and reason.
        """
        return asdict(self)


@dataclass(frozen=True)
class ReconciliationReport:
    """Outcome of one account comparison against the selected local profile.

    The report qualifies only when it has no mismatches. The exposure and
    integrity counters describe the input snapshot used for this comparison.
    """

    ok: bool
    market_type: str
    symbols_checked: list[str]
    local_open_count: int
    local_live_open_count: int
    local_paper_open_count: int
    exchange_exposure_count: int
    mismatches: list[ReconciliationMismatch] = field(default_factory=list)
    exchange_exposures: list[ExchangeExposure] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    external_exchange_exposure_count: int = 0
    stale_local_position_count: int = 0
    unverified_local_position_count: int = 0
    invalid_account_payload_count: int = 0
    ledger_integrity_error_count: int = 0

    def asdict(self) -> dict[str, object]:
        """Serialize the report fields.

        Returns:
            A summary with independent nested exposure, mismatch and warning records.
        """
        return {
            "ok": self.ok,
            "market_type": self.market_type,
            "symbols_checked": list(self.symbols_checked),
            "local_open_count": self.local_open_count,
            "local_live_open_count": self.local_live_open_count,
            "local_paper_open_count": self.local_paper_open_count,
            "exchange_exposure_count": self.exchange_exposure_count,
            "mismatches": [item.asdict() for item in self.mismatches],
            "exchange_exposures": [item.asdict() for item in self.exchange_exposures],
            "warnings": list(self.warnings),
            "external_exchange_exposure_count": self.external_exchange_exposure_count,
            "stale_local_position_count": self.stale_local_position_count,
            "unverified_local_position_count": self.unverified_local_position_count,
            "invalid_account_payload_count": self.invalid_account_payload_count,
            "ledger_integrity_error_count": self.ledger_integrity_error_count,
        }


def reconciliation_report_path(
    store: PositionsStore, requested_path: str | Path | None
) -> Path:
    """Resolve a report destination distinct from the selected profile's state.

    Args:
        store: Selected local position and execution profile.
        requested_path: Explicit destination, or None for the profile's default report.

    Returns:
        The report destination. Resolution creates and writes no files.

    Raises:
        ValueError: The report destination overlaps a reserved profile file.
        OSError: A filesystem identity cannot be checked.
    """
    output = (
        Path(requested_path)
        if requested_path is not None
        else store.root / "reconciliation.json"
    )
    control = BinanceRuntimeControl.for_positions_root(store.root)
    execution = BinanceExecutionStorage(store.opening_intents, control)
    protected = (
        store.open_path,
        store.ledger_path,
        store.learning_feedback_path,
        store.root / "state.json",
        default_paper_journal_path(store.root),
        execution.journal.path,
        execution.enrollment_path,
        control.ledger_path,
        control.enrollment_path,
        control.lock_path,
        control.close_lock_path,
        *sqlite_companion_paths(execution.journal.path),
        *sqlite_companion_paths(control.ledger_path),
    )
    for path in protected:
        if path is not None and paths_refer_to_same_file(output, path):
            raise ValueError(f"report path overlaps profile storage ({path.name})")
    return output


def _finite(value: object, default: float = 0.0) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return parsed if math.isfinite(parsed) else default


def _symbol_set(runtime: RuntimeConfig, local_positions: Sequence[OpenPosition]) -> set[str]:
    symbols = {str(runtime.symbol).upper()}
    symbols.update(str(symbol).upper() for symbol in runtime.symbols)
    symbols.update(str(position.symbol).upper() for position in local_positions)
    return {symbol for symbol in symbols if symbol}


def _base_asset(symbol: str, quote_asset: str) -> str:
    return symbol[: -len(quote_asset)] if quote_asset and symbol.endswith(quote_asset) else symbol


def _exposures_from_futures_account(
    account: Mapping[str, object],
    symbols: set[str],
) -> list[ExchangeExposure]:
    positions = account.get("positions")
    exposures: list[ExchangeExposure] = []
    if not isinstance(positions, list):
        return exposures
    for item in positions:
        if not isinstance(item, Mapping):
            continue
        symbol = str(item.get("symbol") or "").upper()
        if symbol not in symbols:
            continue
        amount = _finite(item.get("positionAmt"))
        if abs(amount) <= 1e-10:
            continue
        side = "LONG" if amount > 0 else "SHORT"
        qty = abs(amount)
        entry_price = max(0.0, _finite(item.get("entryPrice")))
        notional = abs(_finite(item.get("notional"), qty * entry_price))
        if not math.isfinite(notional):
            raise ValueError("futures_notional_outside_numeric_range")
        exposures.append(ExchangeExposure(
            symbol=symbol,
            market_type="futures",
            side=side,
            qty=qty,
            entry_price=entry_price,
            notional=notional,
            source="futures_position",
        ))
    return exposures


def _exposures_from_spot_account(
    account: Mapping[str, object],
    symbols: set[str],
    quote_asset: str,
) -> list[ExchangeExposure]:
    balances = account.get("balances")
    exposures: list[ExchangeExposure] = []
    if not isinstance(balances, list):
        return exposures
    asset_to_symbol = {
        _base_asset(symbol, quote_asset): symbol
        for symbol in symbols
        if symbol.endswith(quote_asset)
    }
    for item in balances:
        if not isinstance(item, Mapping):
            continue
        asset = str(item.get("asset") or "").upper()
        if asset == quote_asset or asset not in asset_to_symbol:
            continue
        qty = max(0.0, _finite(item.get("free")) + _finite(item.get("locked")))
        if qty <= 1e-10:
            continue
        exposures.append(ExchangeExposure(
            symbol=asset_to_symbol[asset],
            market_type="spot",
            side="LONG",
            qty=qty,
            entry_price=0.0,
            notional=0.0,
            source="spot_balance",
        ))
    return exposures


def _spot_quote_scope_rejection(runtime: RuntimeConfig) -> str | None:
    if (
        runtime.market_type == "spot"
        and runtime.quote_asset not in SUPPORTED_MAJOR_QUOTE_ASSETS
    ):
        return "spot_reconciliation_quote_unsupported"
    return None


def _project_exchange_exposures(
    account: Mapping[str, object], runtime: RuntimeConfig, symbols: set[str]
) -> list[ExchangeExposure]:
    if runtime.market_type == "futures":
        return _exposures_from_futures_account(account, symbols)
    return _exposures_from_spot_account(account, symbols, runtime.quote_asset)


def exchange_exposures_from_account(
    account: Mapping[str, object],
    runtime: RuntimeConfig,
    local_positions: Sequence[OpenPosition],
) -> list[ExchangeExposure]:
    """Project a supplied Binance account snapshot onto the selected position scope.

    Args:
        account: Account balances for Spot or position quantities for futures.
        runtime: Market, primary symbol, universe and configured quote asset.
        local_positions: Retained positions whose symbols also need comparison.

    Returns:
        The nonzero selected exchange exposures in asset quantities.

    Raises:
        ValueError: The account or the Spot quote scope cannot establish exposure.
    """
    rejection = account_quantity_rejection(
        account, runtime.market_type
    ) or _spot_quote_scope_rejection(runtime)
    if rejection is not None:
        raise ValueError(rejection)
    return _project_exchange_exposures(
        account, runtime, _symbol_set(runtime, local_positions)
    )


def _aggregate_local(positions: Sequence[OpenPosition]) -> dict[tuple[str, str], float]:
    totals: dict[tuple[str, str], float] = {}
    for position in positions:
        key = (str(position.symbol).upper(), str(position.side).upper())
        total = totals.get(key, 0.0) + max(0.0, float(position.qty))
        if not math.isfinite(total):
            raise OverflowError(f"quantity_outside_numeric_range:{key[0]}:{key[1]}")
        totals[key] = total
    return totals


def _aggregate_exchange(exposures: Sequence[ExchangeExposure]) -> dict[tuple[str, str], float]:
    totals: dict[tuple[str, str], float] = {}
    for exposure in exposures:
        key = (str(exposure.symbol).upper(), str(exposure.side).upper())
        totals[key] = totals.get(key, 0.0) + max(0.0, float(exposure.qty))
    return totals


def normalize_reconciliation_tolerance(value: object) -> float:
    """Validate and normalize the requested base-asset comparison threshold.

    Args:
        value: Numeric quantity tolerance supplied by an operator or caller.

    Returns:
        The finite nonnegative tolerance in base-asset units.

    Raises:
        ValueError: The value is nonnumeric, not representable or outside the bounds.
    """
    message = "quantity tolerance must be finite and nonnegative"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(message)
    try:
        tolerance = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(message) from None
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError(message)
    return tolerance


def reconcile_account_positions(
    account: object,
    runtime: RuntimeConfig,
    store: PositionsStore,
    *,
    quantity_tolerance: float = 1e-8,
) -> ReconciliationReport:
    """Compare owned local positions with a supplied account snapshot.

    Args:
        account: Account snapshot for the selected market supplied by the caller.
        runtime: Market, quote and universe used to project the snapshot.
        store: Original position store to inspect.
        quantity_tolerance: Nonnegative difference threshold in asset units.

    Returns:
        A reconciliation report with exposure, ownership and inventory diagnostics.
        Unsupported Spot quote scopes are reported as mismatches.

    Raises:
        ValueError: The quantity tolerance is outside its contract.
    """
    tolerance = normalize_reconciliation_tolerance(quantity_tolerance)
    open_positions, ledger_integrity_errors = store.load_validated_open()
    live_positions = [position for position in open_positions if not position.dry_run]
    paper_positions = [position for position in open_positions if position.dry_run]
    foreign_market_positions = []
    unverified_live_positions = []
    verified_live_positions = []
    for position in live_positions:
        if position.market_type.lower() != runtime.market_type:
            foreign_market_positions.append(position)
        elif (reason := bot_ownership_rejection_reason(position)) is not None:
            unverified_live_positions.append((position, reason))
        else:
            verified_live_positions.append(position)
    account_rejection = account_quantity_rejection(account, runtime.market_type)
    scope_rejection = _spot_quote_scope_rejection(runtime)
    symbols = _symbol_set(runtime, open_positions)
    comparable = account_rejection is None and scope_rejection is None
    exposures: list[ExchangeExposure] = []
    if comparable and isinstance(account, Mapping):
        try:
            exposures = _project_exchange_exposures(account, runtime, symbols)
        except ValueError as exc:
            account_rejection = str(exc)
            comparable = False
    try:
        local = _aggregate_local(verified_live_positions)
    except OverflowError as exc:
        ledger_integrity_errors = [*ledger_integrity_errors, str(exc)]
        local = {}
    exchange = _aggregate_exchange(exposures)
    # A comparison requires usable inventory on both sides.
    keys = (
        []
        if not comparable or ledger_integrity_errors
        else sorted(set(local) | set(exchange))
    )
    mismatches: list[ReconciliationMismatch] = []
    for error in ledger_integrity_errors:
        mismatches.append(
            ReconciliationMismatch(
                symbol=str(runtime.symbol).upper(),
                side="UNKNOWN",
                local_qty=0.0,
                exchange_qty=0.0,
                difference=0.0,
                reason=f"local_ledger_integrity_failed:{error}",
            )
        )
    if account_rejection is not None:
        mismatches.append(ReconciliationMismatch(
            symbol=str(runtime.symbol).upper(),
            side="UNKNOWN",
            local_qty=0.0,
            exchange_qty=0.0,
            difference=0.0,
            reason=f"account_payload_invalid:{account_rejection}",
        ))
    if scope_rejection is not None:
        mismatches.append(
            ReconciliationMismatch(
                symbol=str(runtime.symbol).upper(),
                side="UNKNOWN",
                local_qty=0.0,
                exchange_qty=0.0,
                difference=0.0,
                reason=scope_rejection,
            )
        )
    for symbol, side in keys:
        local_qty = local.get((symbol, side), 0.0)
        exchange_qty = exchange.get((symbol, side), 0.0)
        difference = exchange_qty - local_qty
        if abs(difference) <= tolerance:
            continue
        if local_qty <= 0.0:
            reason = "exchange_exposure_without_local_position"
        elif exchange_qty <= 0.0:
            reason = "local_position_without_exchange_exposure"
        else:
            reason = "quantity_mismatch"
        mismatches.append(ReconciliationMismatch(
            symbol=symbol,
            side=side,
            local_qty=local_qty,
            exchange_qty=exchange_qty,
            difference=difference,
            reason=reason,
        ))
    for position in foreign_market_positions:
        mismatches.append(
            ReconciliationMismatch(
                symbol=position.symbol.upper(),
                side=position.side.upper(),
                local_qty=float(position.qty),
                exchange_qty=0.0,
                difference=0.0,
                reason="local_position_market_mismatch",
            )
        )
    for position, rejection in unverified_live_positions:
        symbol = str(position.symbol).upper()
        side = str(position.side).upper()
        local_qty = max(0.0, float(position.qty))
        exchange_qty = exchange.get((symbol, side), 0.0)
        mismatches.append(ReconciliationMismatch(
            symbol=symbol,
            side=side,
            local_qty=local_qty,
            exchange_qty=exchange_qty,
            difference=exchange_qty - local_qty,
            reason=f"local_position_without_bot_ownership:{rejection}",
        ))
    warnings: list[str] = []
    if paper_positions:
        warnings.append(f"paper_positions_ignored={len(paper_positions)}")
    warnings.extend(
        f"local_ledger_integrity_failed:{error}"
        for error in ledger_integrity_errors
    )
    if account_rejection is not None:
        warnings.append(account_rejection)
    if scope_rejection is not None:
        warnings.append(scope_rejection)
    external_exposure_count = sum(
        1
        for mismatch in mismatches
        if mismatch.reason == "exchange_exposure_without_local_position"
    )
    stale_local_count = sum(
        1
        for mismatch in mismatches
        if mismatch.reason == "local_position_without_exchange_exposure"
    ) + len(unverified_live_positions)
    return ReconciliationReport(
        ok=not mismatches,
        market_type=runtime.market_type,
        symbols_checked=sorted(symbols),
        local_open_count=len(open_positions),
        local_live_open_count=len(live_positions),
        local_paper_open_count=len(paper_positions),
        exchange_exposure_count=len(exposures),
        mismatches=mismatches,
        exchange_exposures=list(exposures),
        warnings=warnings,
        external_exchange_exposure_count=external_exposure_count,
        stale_local_position_count=stale_local_count,
        unverified_local_position_count=len(unverified_live_positions),
        invalid_account_payload_count=1 if account_rejection is not None else 0,
        ledger_integrity_error_count=len(ledger_integrity_errors),
    )
