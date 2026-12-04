"""Load symbol-specific execution assumptions from persisted market evidence."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .execution_simulation import SymbolExecutionProfile
from .market_data import parse_market_amount
from .market_store import MarketDataStore, TopOfBookSnapshot
from .types import StrategyConfig


_STALE_TOP_OF_BOOK_MS = 24 * 60 * 60 * 1000


@dataclass(frozen=True)
class ExecutionProfileEvidence:
    """Audit payload for a profile loaded from market data."""

    profile: SymbolExecutionProfile | None
    source: str
    db_path: str | None = None
    snapshot_ts_ms: int | None = None
    snapshot_age_ms: int | None = None
    spread_bps: float | None = None
    depth_notional: float | None = None
    warning: str | None = None

    def asdict(self) -> dict[str, object]:
        """Serialize the selected assumptions and their observation evidence.

        Returns:
            The profile fields and any diagnostic warning.
        """
        return asdict(self)


def execution_profile_from_top_of_book(
    snapshot: TopOfBookSnapshot,
    strategy: StrategyConfig,
) -> SymbolExecutionProfile:
    """Derive fill assumptions from a normalized retained book.

    Args:
        snapshot: Best bid and ask, with their spread in basis points and
            their combined depth in quote currency.
        strategy: Settings for liquidity scoring, simulated latency and haircuts.

    Returns:
        The symbol profile applied by backtest fill simulation.

    Raises:
        ValueError: Spread is negative or nonfinite, or depth is nonpositive
            or nonfinite.
    """

    spread_bps = parse_market_amount(snapshot.spread_bps)
    depth_notional = parse_market_amount(snapshot.depth_notional)
    if spread_bps < 0.0 or depth_notional <= 0.0:
        raise ValueError(
            "execution profile requires nonnegative spread and positive depth"
        )
    max_spread_bps = max(0.1, float(strategy.max_spread_bps))
    target_depth = _target_top_of_book_depth(strategy)
    spread_score = 1.0 - min(1.0, spread_bps / max_spread_bps)
    depth_score = min(1.0, depth_notional / target_depth) if target_depth > 0.0 else 0.0
    liquidity_score = _clamp(0.35 * spread_score + 0.65 * depth_score, 0.0, 1.0)
    return SymbolExecutionProfile(
        symbol=snapshot.symbol.upper(),
        spread_bps=spread_bps,
        quote_volume=depth_notional,
        trade_count=0,
        liquidity_score=liquidity_score,
        latency_ms=max(0, int(strategy.latency_buffer_ms)),
        liquidity_haircut=_clamp(float(strategy.testnet_liquidity_haircut), 0.0, 1.0),
    )


def load_top_of_book_execution_profile(
    db_path: str | Path | None,
    *,
    symbol: str,
    market_type: str,
    strategy: StrategyConfig,
    now_ms: int | None = None,
) -> ExecutionProfileEvidence:
    """Read the latest execution profile available at an observation time.

    Args:
        db_path: Existing SQLite market data, or None to disable the override.
        symbol: Exchange market symbol.
        market_type: Market product associated with the book.
        strategy: Settings for fill stress and liquidity scoring.
        now_ms: Observation cutoff in UTC epoch milliseconds, or the current time.

    Returns:
        The selected profile and its age, or an explanation when unavailable.
    """

    if not db_path:
        return ExecutionProfileEvidence(profile=None, source="disabled")
    path = Path(db_path)
    if not path.exists():
        return ExecutionProfileEvidence(
            profile=None,
            source="top_of_book",
            db_path=str(path),
            warning=f"execution DB not found: {path}",
        )
    current_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    try:
        with MarketDataStore(path, read_only=True) as store:
            snapshot = store.latest_top_of_book(
                symbol, market_type, available_by_ms=current_ms
            )
        profile = (
            execution_profile_from_top_of_book(snapshot, strategy)
            if snapshot is not None
            else None
        )
    except (OSError, sqlite3.Error, TypeError, ValueError) as exc:
        return ExecutionProfileEvidence(
            profile=None,
            source="top_of_book",
            db_path=str(path),
            warning=f"execution DB unreadable: {exc}",
        )
    if snapshot is None:
        return ExecutionProfileEvidence(
            profile=None,
            source="top_of_book",
            db_path=str(path),
            warning=(
                f"no top-of-book snapshot for {symbol.upper()} {market_type} "
                f"available by {current_ms}"
            ),
        )
    age_ms = current_ms - snapshot.ts_ms
    warning = None
    if age_ms > _STALE_TOP_OF_BOOK_MS:
        warning = f"top-of-book snapshot is stale: age_ms={age_ms}"
    return ExecutionProfileEvidence(
        profile=profile,
        source=f"top_of_book:{snapshot.provider}",
        db_path=str(path),
        snapshot_ts_ms=int(snapshot.ts_ms),
        snapshot_age_ms=age_ms,
        spread_bps=float(snapshot.spread_bps),
        depth_notional=float(snapshot.depth_notional),
        warning=warning,
    )


def _target_top_of_book_depth(strategy: StrategyConfig) -> float:
    # 24h quote volume and L1 depth are different quantities. Using 0.1% of the
    # configured 24h floor, capped, gives liquid pairs credit without pretending
    # a single top level must contain the whole daily-volume threshold.
    return max(10_000.0, min(250_000.0, float(strategy.min_quote_volume_usdc) * 0.001))


def _clamp(value: float, low: float, high: float) -> float:
    return low if value < low else (high if value > high else value)


__all__ = [
    "ExecutionProfileEvidence",
    "execution_profile_from_top_of_book",
    "load_top_of_book_execution_profile",
]
