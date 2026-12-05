"""Standalone read-only market universe operator command."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
import math
import sys
from typing import TYPE_CHECKING

from .config import load_runtime, load_strategy
from .types import RuntimeConfig, StrategyConfig
from .universe_contract import normalize_universe_quote, normalize_universe_symbols

if TYPE_CHECKING:
    from .api import BinanceClient
    from .market_universe import UniverseSelection


def command_universe(
    args: argparse.Namespace,
    *,
    runtime_loader: Callable[[], RuntimeConfig] | None = None,
    strategy_loader: Callable[[], StrategyConfig] | None = None,
    client_factory: Callable[[RuntimeConfig], BinanceClient] | None = None,
    selection_loader: Callable[..., UniverseSelection] | None = None,
) -> int:
    """Inspect the selected market's requested liquidity universe.

    Args:
        args: Parsed requested symbols and output format.
        runtime_loader: Optional selected saved-runtime adapter.
        strategy_loader: Optional selected saved-strategy adapter.
        client_factory: Optional owned public market client factory.
        selection_loader: Optional universe observation adapter.

    Returns:
        Zero when the reported universe meets its eligibility threshold, or
        two for invalid scope, unavailable observations or a blocked universe.
    """
    try:
        runtime = (
            load_runtime(strict=True) if runtime_loader is None else runtime_loader()
        )
        strategy = (
            load_strategy(strict=True) if strategy_loader is None else strategy_loader()
        )
        if runtime.market_type not in {"spot", "futures"}:
            raise ValueError("market universe requires spot or futures")
        raw_symbols = getattr(args, "symbols", None)
        requested = normalize_universe_symbols(
            raw_symbols if raw_symbols else runtime.symbols
        )
        quote = normalize_universe_quote(runtime.quote_asset)
    except (OSError, TypeError, ValueError) as exc:
        print(f"universe selection failed: {exc}", file=sys.stderr)
        return 2

    from .api import build_runtime_client, owned_market_client
    from .market_universe import select_tradeable_universe

    try:
        factory = client_factory or build_runtime_client
        select = selection_loader or select_tradeable_universe
        with owned_market_client(factory(runtime)) as client:
            selection = select(client, requested, strategy, quote_asset=quote)
        if getattr(args, "json", False):
            print(json.dumps(selection.asdict(), indent=2, allow_nan=False))
        else:
            print(
                f"universe quote={selection.quote_asset} allowed={selection.allowed} "
                f"eligible={len(selection.eligible)}/{len(selection.requested)} min_required={selection.min_required}"
            )
            for status, items in (
                ("ok", selection.eligible),
                ("reject", selection.rejected),
            ):
                for item in items:
                    spread = (
                        f"{item.spread_bps:.2f}bps"
                        if math.isfinite(item.spread_bps)
                        else "n/a"
                    )
                    volume = (
                        "n/a"
                        if "invalid_quote_volume" in item.reasons
                        else f"{item.quote_volume:.0f}"
                    )
                    count = (
                        "n/a"
                        if "invalid_trade_count" in item.reasons
                        else str(item.trade_count)
                    )
                    reasons = (
                        f" reasons={','.join(item.reasons)}" if item.reasons else ""
                    )
                    print(
                        f"{status} {item.symbol}: volume={volume} trades={count} "
                        f"spread={spread} score={item.liquidity_score:.2f}{reasons}"
                    )
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"universe selection failed: {exc}", file=sys.stderr)
        return 2
    return 0 if selection.allowed else 2
