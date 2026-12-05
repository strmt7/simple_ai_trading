"""Command registration and argument defaults for the established CLI."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

from .assets import (
    DEFAULT_AGGRESSIVE_LEVERAGE,
    DEFAULT_CONSERVATIVE_LEVERAGE,
    DEFAULT_REGULAR_LEVERAGE,
)
from .compute import SUPPORTED_COMPUTE_BACKENDS
from .runtime_defaults import (
    IMPACT_CAPTURE_DEFAULT_DATABASE_SIZE_CAP_BYTES,
    IMPACT_CAPTURE_DEFAULT_PAYLOAD_CAP_BYTES,
    MAX_SIGNAL_BENCHMARK_TRIALS,
    MICROSTRUCTURE_STREAM_WARMUP_SECONDS,
    ROUND73_MODEL_SLICE_DEFAULT_MEMORY_BUDGET_BYTES,
)


_SEGMENTED_GAPS_HELP = (
    "admit only continuity segments that reset CLOB, direct Binance, and RTDS "
    "state after a hash-audited reconnect"
)

_TRAINING_PRESETS: dict[str, dict[str, object]] = {
    "custom": {},
    "quick": {
        "epochs": 80,
        "walk_forward": False,
        "calibrate_threshold": False,
    },
    "balanced": {
        "epochs": 180,
        "walk_forward": True,
        "walk_forward_train": 300,
        "walk_forward_test": 60,
        "walk_forward_step": 30,
        "calibrate_threshold": True,
    },
    "thorough": {
        "epochs": 350,
        "walk_forward": True,
        "walk_forward_train": 360,
        "walk_forward_test": 90,
        "walk_forward_step": 30,
        "calibrate_threshold": True,
    },
}

_STRATEGY_PROFILES: dict[str, dict[str, object]] = {
    "custom": {},
    "conservative": {
        "risk_level": "conservative",
        "leverage": DEFAULT_CONSERVATIVE_LEVERAGE,
        "risk_per_trade": 0.003,
        "max_position_pct": 0.08,
        "max_asset_allocation_pct": 0.20,
        "max_portfolio_risk_pct": 0.015,
        "stop_loss_pct": 0.010,
        "take_profit_pct": 0.018,
        "cooldown_minutes": 20,
        "unpredictability_cooldown_minutes": 90,
        "max_open_positions": 3,
        "min_diversified_assets": 3,
        "max_trades_per_day": 6,
        "signal_threshold": 0.66,
        "min_model_confidence": 0.66,
        "max_prediction_entropy": 0.88,
        "max_drawdown_limit": 0.10,
        "max_daily_loss_pct": 0.006,
        "max_session_loss_pct": 0.012,
        "max_consecutive_losses": 2,
        "max_network_errors": 3,
        "recovery_cooldown_seconds": 60,
        "min_quote_volume_usdc": 50_000_000.0,
        "min_trade_count_24h": 50_000,
        "max_spread_bps": 5.0,
        "min_liquidity_score": 0.80,
        "max_regime_unpredictability": 0.60,
        "training_epochs": 180,
        "confidence_beta": 0.90,
        "external_signals_enabled": True,
        "external_signal_max_adjustment": 0.03,
        "external_signal_min_providers": 2,
    },
    "regular": {
        "risk_level": "regular",
        "leverage": DEFAULT_REGULAR_LEVERAGE,
        "risk_per_trade": 0.006,
        "max_position_pct": 0.15,
        "max_asset_allocation_pct": 0.25,
        "max_portfolio_risk_pct": 0.03,
        "stop_loss_pct": 0.02,
        "take_profit_pct": 0.03,
        "cooldown_minutes": 10,
        "unpredictability_cooldown_minutes": 45,
        "max_open_positions": 4,
        "min_diversified_assets": 3,
        "max_trades_per_day": 12,
        "signal_threshold": 0.58,
        "min_model_confidence": 0.58,
        "max_prediction_entropy": 0.94,
        "max_drawdown_limit": 0.18,
        "max_daily_loss_pct": 0.010,
        "max_session_loss_pct": 0.020,
        "max_consecutive_losses": 3,
        "max_network_errors": 3,
        "recovery_cooldown_seconds": 45,
        "min_quote_volume_usdc": 25_000_000.0,
        "min_trade_count_24h": 25_000,
        "max_spread_bps": 8.0,
        "min_liquidity_score": 0.70,
        "max_regime_unpredictability": 0.72,
        "training_epochs": 250,
        "confidence_beta": 0.85,
        "external_signals_enabled": True,
        "external_signal_max_adjustment": 0.04,
        "external_signal_min_providers": 2,
    },
    "aggressive": {
        "risk_level": "aggressive",
        "leverage": DEFAULT_AGGRESSIVE_LEVERAGE,
        "risk_per_trade": 0.010,
        "max_position_pct": 0.20,
        "max_asset_allocation_pct": 0.30,
        "max_portfolio_risk_pct": 0.05,
        "stop_loss_pct": 0.025,
        "take_profit_pct": 0.04,
        "cooldown_minutes": 5,
        "unpredictability_cooldown_minutes": 20,
        "max_open_positions": 5,
        "min_diversified_assets": 3,
        "max_trades_per_day": 24,
        "signal_threshold": 0.55,
        "min_model_confidence": 0.55,
        "max_prediction_entropy": 0.97,
        "max_drawdown_limit": 0.25,
        "max_daily_loss_pct": 0.015,
        "max_session_loss_pct": 0.030,
        "max_consecutive_losses": 4,
        "max_network_errors": 4,
        "recovery_cooldown_seconds": 30,
        "min_quote_volume_usdc": 15_000_000.0,
        "min_trade_count_24h": 15_000,
        "max_spread_bps": 12.0,
        "min_liquidity_score": 0.60,
        "max_regime_unpredictability": 0.85,
        "training_epochs": 300,
        "confidence_beta": 0.80,
        "external_signals_enabled": True,
        "external_signal_max_adjustment": 0.05,
        "external_signal_min_providers": 2,
    },
}

_STRATEGY_PROFILES["balanced"] = dict(_STRATEGY_PROFILES["regular"])

_STRATEGY_PROFILES["active"] = dict(_STRATEGY_PROFILES["aggressive"])

_COMPUTE_BACKEND_CHOICES = SUPPORTED_COMPUTE_BACKENDS


def build_legacy_parser(
    resolve_handler: Callable[[str], Callable[[argparse.Namespace], object]],
) -> argparse.ArgumentParser:
    from .polymarket_cli_arguments import register_polymarket_parsers

    parser = argparse.ArgumentParser(
        prog="simple-ai-trading",
        description="Autonomous BTC/ETH/SOL non-mainnet trading CLI for Binance (spot + futures).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    parser_config = subparsers.add_parser(
        "configure", help="configure Binance credentials and defaults"
    )
    parser_config.set_defaults(func=resolve_handler("command_configure"))

    parser_connect = subparsers.add_parser(
        "connect", help="validate credentials and connectivity"
    )
    parser_connect.set_defaults(func=resolve_handler("command_connect"))

    parser_roundtrip = subparsers.add_parser(
        "spot-roundtrip",
        help="execute or reconcile an explicitly allocated Spot testnet/Demo diagnostic",
    )
    parser_roundtrip.add_argument(
        "--action",
        choices=[
            "execute",
            "status",
            "recover",
            "continue",
            "complete",
            "inspect-storage",
            "provision-storage",
            "recover-storage",
        ],
        default="execute",
        help="new operation, local status, exact-order recovery, continuation or local completion",
    )
    parser_roundtrip.add_argument(
        "--quantity",
        help="exact base allocation for sell-buy; never increased automatically",
    )
    parser_roundtrip.add_argument(
        "--quote-budget",
        help="exact quote principal for buy-sell, excluding received-asset commissions",
    )
    parser_roundtrip.add_argument(
        "--mode",
        choices=["auto", "buy-sell", "sell-buy"],
        default="auto",
        help="auto resolves only the explicit allocation units; it never selects wallet inventory",
    )
    parser_roundtrip.add_argument(
        "--operation-id",
        help="exact 29-character stored operation ID; optional new-operation ID",
    )
    parser_roundtrip.add_argument(
        "--data-dir",
        type=Path,
        default="data/autonomous",
        help="shared owned execution directory",
    )
    parser_roundtrip.add_argument(
        "--runtime-control",
        type=Path,
        help="existing enrolled Binance control database",
    )
    parser_roundtrip.add_argument(
        "--runtime-enrollment", type=Path, help="independent control enrollment record"
    )
    parser_roundtrip.add_argument(
        "--execution-enrollment",
        type=Path,
        help="independent execution enrollment record",
    )
    parser_roundtrip.add_argument(
        "--expected-snapshot-sha256",
        help="exact local journal snapshot for explicit adoption",
    )
    parser_roundtrip.add_argument(
        "--expected-store-id", help="exact prepared execution store UUID for recovery"
    )
    parser_roundtrip.add_argument(
        "--expected-record-sha256",
        help="exact prepared execution enrollment digest for recovery",
    )
    parser_roundtrip.add_argument(
        "--yes",
        action="store_true",
        help="confirm the requested testnet/Demo execution or reconciliation action",
    )
    parser_roundtrip.set_defaults(func=resolve_handler("command_spot_roundtrip"))

    parser_doctor = subparsers.add_parser(
        "doctor",
        help="run local readiness checks before paper or non-mainnet trading",
    )
    parser_doctor.add_argument("--input", default="data/historical_market.json")
    parser_doctor.add_argument("--model", default="data/model.json")
    parser_doctor.add_argument(
        "--online", action="store_true", help="also check exchange connectivity"
    )
    parser_doctor.set_defaults(func=resolve_handler("command_doctor"))

    parser_audit = subparsers.add_parser(
        "audit", help="run local data/model/risk diagnostics without network calls"
    )
    parser_audit.add_argument("--input", default="data/historical_market.json")
    parser_audit.add_argument("--model", default="data/model.json")
    parser_audit.set_defaults(func=resolve_handler("command_audit"))

    parser_risk = subparsers.add_parser(
        "risk", help="show local risk policy before paper or live trading"
    )
    parser_risk.add_argument("--model", default="data/model.json")
    parser_risk.add_argument(
        "--paper", action="store_true", help="assess paper/dry-run execution"
    )
    parser_risk.add_argument(
        "--live",
        action="store_true",
        help="assess authenticated testnet/demo execution",
    )
    parser_risk.add_argument(
        "--leverage",
        type=float,
        default=None,
        help="optional futures leverage override",
    )
    parser_risk.add_argument("--json", action="store_true")
    parser_risk.set_defaults(func=resolve_handler("command_risk"))

    parser_reconcile = subparsers.add_parser(
        "reconcile",
        help="compare signed exchange exposure with the local autonomous position ledger",
    )
    parser_reconcile.add_argument("--json", action="store_true")
    parser_reconcile.add_argument("--data-dir", help="autonomous state directory")
    parser_reconcile.add_argument(
        "--output",
        help="report path (default: reconciliation.json in the state directory)",
    )
    parser_reconcile.add_argument("--quantity-tolerance", type=float, default=1e-8)
    parser_reconcile.set_defaults(func=resolve_handler("command_reconcile"))

    parser_recover_open = subparsers.add_parser(
        "recover-open",
        help="inspect owned openings, collect receipts, or apply terminal evidence",
    )
    parser_recover_open.add_argument(
        "--action", choices=["inspect", "collect", "apply"], default="inspect"
    )
    parser_recover_open.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="existing owned execution directory",
    )
    parser_recover_open.add_argument(
        "--client-order-id",
        help="exact opening ID for selected inspection or application",
    )
    parser_recover_open.add_argument(
        "--expected-scope-sha256",
        help="original scope digest for collection or application",
    )
    parser_recover_open.add_argument(
        "--expected-request-sha256",
        help="collect only: original request digest from inspection",
    )
    parser_recover_open.add_argument(
        "--expected-recovery-sha256",
        help="apply only: exact retained receipt digest from inspection",
    )
    parser_recover_open.add_argument(
        "--read-timeout-seconds",
        type=float,
        help="collect only: total read deadline, 1–60 seconds (default 20)",
    )
    parser_recover_open.add_argument(
        "--runtime-control",
        type=Path,
        help="existing enrolled control database for collection or application",
    )
    parser_recover_open.add_argument(
        "--runtime-enrollment",
        type=Path,
        help="independent control enrollment for collection or application",
    )
    parser_recover_open.add_argument(
        "--execution-enrollment",
        type=Path,
        help="independent execution enrollment for collection or application",
    )
    parser_recover_open.add_argument("--json", action="store_true")
    parser_recover_open.set_defaults(func=resolve_handler("command_recover_open"))

    parser_recover_close = subparsers.add_parser(
        "recover-close",
        help="inspect owned closes, collect status/fills, or apply Spot and zero-fill USD-M evidence",
    )
    parser_recover_close.add_argument(
        "--action", choices=["inspect", "collect", "apply"], default="inspect"
    )
    parser_recover_close.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="existing owned execution directory",
    )
    closing_selection = parser_recover_close.add_mutually_exclusive_group(required=True)
    closing_selection.add_argument(
        "--client-order-id", help="exact retained bot closing client ID"
    )
    closing_selection.add_argument(
        "--list-pending", action="store_true", help="list unresolved local closing IDs"
    )
    parser_recover_close.add_argument(
        "--after-client-order-id",
        help="list only: page cursor from the previous result",
    )
    parser_recover_close.add_argument(
        "--income-evidence",
        type=Path,
        help="inspect only: local JSON file with scoped USD-M close income rows",
    )
    parser_recover_close.add_argument(
        "--expected-scope-sha256",
        help="collect/apply: original execution scope digest from inspection",
    )
    parser_recover_close.add_argument(
        "--expected-recovery-sha256",
        help="apply only: retained closing evidence digest from inspection",
    )
    parser_recover_close.add_argument(
        "--expected-request-sha256",
        help="collect only: original unresolved request digest from inspection",
    )
    parser_recover_close.add_argument(
        "--read-timeout-seconds",
        type=float,
        help="collect only: shared authenticated read deadline, 1–60 seconds (default 20)",
    )
    parser_recover_close.add_argument(
        "--runtime-control",
        type=Path,
        help="collect/apply: existing enrolled Binance control database",
    )
    parser_recover_close.add_argument(
        "--runtime-enrollment",
        type=Path,
        help="collect/apply: independent control enrollment",
    )
    parser_recover_close.add_argument(
        "--execution-enrollment",
        type=Path,
        help="collect/apply: independent execution enrollment",
    )
    parser_recover_close.add_argument("--json", action="store_true")
    parser_recover_close.set_defaults(func=resolve_handler("command_recover_close"))

    parser_universe = subparsers.add_parser(
        "universe", help="measure BTC/ETH/SOL high-liquidity eligibility"
    )
    parser_universe.add_argument(
        "--symbols",
        default=None,
        help="comma-separated symbols; default uses runtime.symbols",
    )
    parser_universe.add_argument("--json", action="store_true")
    parser_universe.set_defaults(func=resolve_handler("command_universe"))

    parser_report = subparsers.add_parser(
        "report", help="show dashboard, artifacts, and optional readiness checks"
    )
    parser_report.add_argument(
        "--account", action="store_true", help="include authenticated account state"
    )
    parser_report.add_argument(
        "--doctor", action="store_true", help="include readiness checks"
    )
    parser_report.add_argument(
        "--no-doctor", action="store_false", dest="doctor", help="omit readiness checks"
    )
    parser_report.add_argument(
        "--online",
        action="store_true",
        help="include exchange connectivity in readiness checks",
    )
    parser_report.add_argument("--input", default="data/historical_market.json")
    parser_report.add_argument("--model", default="data/model.json")
    parser_report.set_defaults(doctor=True)
    parser_report.set_defaults(func=resolve_handler("command_report"))

    parser_coordinator = subparsers.add_parser(
        "coordinator",
        help="show independent risk, ML, AI, learning, reconciliation, and execution loop state",
    )
    parser_coordinator.add_argument("--model", default="data/model.json")
    parser_coordinator.add_argument("--positions-root", default="data/autonomous")
    parser_coordinator.add_argument("--json", action="store_true")
    parser_coordinator.set_defaults(func=resolve_handler("command_coordinator"))

    parser_menu = subparsers.add_parser(
        "menu", help="launch the full-screen operator console"
    )
    parser_menu.set_defaults(func=resolve_handler("command_menu"))

    parser_fetch = subparsers.add_parser("fetch", help="download symbol klines")
    parser_fetch.add_argument("--symbol", default=None)
    parser_fetch.add_argument("--interval", default=None)
    parser_fetch.add_argument("--limit", type=int, default=500)
    parser_fetch.add_argument(
        "--batch-size",
        type=int,
        default=1000,
        help="klines per request (spot max 1000, futures max 1500)",
    )
    parser_fetch.add_argument("--output", default="data/historical_market.json")
    parser_fetch.set_defaults(func=resolve_handler("command_fetch"))

    parser_data_sync = subparsers.add_parser(
        "data-sync",
        help="rate-limited Binance downloader for candles and auxiliary metrics into SQLite",
    )
    parser_data_sync.add_argument("--db", default="data/market_data.sqlite")
    parser_data_sync.add_argument("--symbol", default=None)
    parser_data_sync.add_argument("--interval", default=None)
    parser_data_sync.add_argument("--market", choices=["spot", "futures"], default=None)
    parser_data_sync.add_argument("--rows", type=int, default=500)
    parser_data_sync.add_argument(
        "--full-history",
        action="store_true",
        help="page historical klines backward until the exchange has no older closed candles",
    )
    parser_data_sync.add_argument("--batch-size", type=int, default=1000)
    parser_data_sync.add_argument(
        "--include-futures-metrics", action="store_true", default=True
    )
    parser_data_sync.add_argument(
        "--no-include-futures-metrics",
        action="store_false",
        dest="include_futures_metrics",
    )
    parser_data_sync.add_argument(
        "--loop", action="store_true", help="keep syncing in the foreground"
    )
    parser_data_sync.add_argument(
        "--iterations",
        type=int,
        default=1,
        help="foreground loop iterations; 0 means unlimited",
    )
    parser_data_sync.add_argument(
        "--sleep", type=int, default=300, help="seconds between loop iterations"
    )
    parser_data_sync.add_argument(
        "--background", action="store_true", help="start a detached downloader process"
    )
    parser_data_sync.add_argument("--pid-file", default="data/market_data_sync.pid")
    parser_data_sync.add_argument("--log-file", default="data/market_data_sync.log")
    parser_data_sync.add_argument("--json", action="store_true")
    parser_data_sync.set_defaults(func=resolve_handler("command_data_sync"))

    parser_data_health = subparsers.add_parser(
        "data-health",
        help="audit SQLite market-data coverage, gaps, archive files, and checksum evidence",
    )
    parser_data_health.add_argument("--db", default="data/market_data.sqlite")
    parser_data_health.add_argument("--symbol", default=None)
    parser_data_health.add_argument(
        "--symbols",
        default=None,
        help="comma-separated symbols; defaults to stored series",
    )
    parser_data_health.add_argument("--interval", default=None)
    parser_data_health.add_argument(
        "--market", choices=["spot", "futures"], default=None
    )
    parser_data_health.add_argument("--min-rows", type=int, default=0)
    parser_data_health.add_argument("--min-coverage-ratio", type=float, default=0.995)
    parser_data_health.add_argument("--max-gap-count", type=int, default=0)
    parser_data_health.add_argument("--require-verified-checksum", action="store_true")
    parser_data_health.add_argument(
        "--start-ms",
        type=int,
        help="inclusive earliest candle open in UTC epoch milliseconds",
    )
    parser_data_health.add_argument(
        "--end-ms",
        type=int,
        help="inclusive latest candle open in UTC epoch milliseconds",
    )
    parser_data_health.add_argument("--json", action="store_true")
    parser_data_health.set_defaults(func=resolve_handler("command_data_health"))

    parser_api_budget = subparsers.add_parser(
        "api-budget",
        help="show cached or refreshed Binance API used-weight and order-count budget",
    )
    parser_api_budget.add_argument("--db", default="data/market_data.sqlite")
    parser_api_budget.add_argument(
        "--market", choices=["spot", "futures"], default=None
    )
    budget_refresh_policy = parser_api_budget.add_mutually_exclusive_group()
    budget_refresh_policy.add_argument(
        "--refresh",
        action="store_true",
        help="query Binance exchangeInfo once and cache the latest headers",
    )
    budget_refresh_policy.add_argument(
        "--cached-only",
        action="store_true",
        help="do not refresh even when the cached sample is stale",
    )
    parser_api_budget.add_argument(
        "--max-age-seconds",
        type=int,
        default=90,
        help="automatic refresh threshold for cached status",
    )
    parser_api_budget.add_argument(
        "--compact", action="store_true", help="print one status-bar friendly line"
    )
    parser_api_budget.add_argument("--json", action="store_true")
    parser_api_budget.set_defaults(func=resolve_handler("command_api_budget"))

    register_polymarket_parsers(
        subparsers,
        {
            "polymarket-record": resolve_handler("command_polymarket_record"),
            "polymarket-resolve": resolve_handler("command_polymarket_resolve"),
            "polymarket-features": resolve_handler("command_polymarket_features"),
            "polymarket-action-value": resolve_handler(
                "command_polymarket_action_value"
            ),
            "polymarket-round13-evaluate": resolve_handler(
                "command_polymarket_round13_evaluate"
            ),
            "polymarket-round13-publish": resolve_handler(
                "command_polymarket_round13_publish"
            ),
            "polymarket-continuity": resolve_handler("command_polymarket_continuity"),
            "polymarket-ridge": resolve_handler("command_polymarket_ridge"),
            "polymarket-mlp": resolve_handler("command_polymarket_mlp"),
            "polymarket-model": resolve_handler("command_polymarket_model"),
            "polymarket-verify": resolve_handler("command_polymarket_verify"),
            "polymarket-publish": resolve_handler("command_polymarket_publish"),
            "polymarket-paper": resolve_handler("command_polymarket_paper"),
        },
        compute_backends=SUPPORTED_COMPUTE_BACKENDS,
        segmented_gaps_help=_SEGMENTED_GAPS_HELP,
    )

    parser_archive_sync = subparsers.add_parser(
        "archive-sync",
        help="plan or ingest official Binance public archive ZIPs into SQLite",
    )
    parser_archive_sync.add_argument("--db", default="data/market_data.sqlite")
    parser_archive_sync.add_argument("--symbol", default=None)
    parser_archive_sync.add_argument(
        "--symbols", default=None, help="comma-separated symbols; overrides --symbol"
    )
    parser_archive_sync.add_argument(
        "--top-symbols",
        type=int,
        default=0,
        help="auto-rank this many high-liquidity symbols",
    )
    parser_archive_sync.add_argument(
        "--quote-asset", default=None, help="quote asset used with --top-symbols"
    )
    parser_archive_sync.add_argument(
        "--max-scan",
        type=int,
        default=250,
        help="maximum universe candidates scanned with --top-symbols",
    )
    parser_archive_sync.add_argument(
        "--min-history-months",
        type=int,
        default=0,
        help="with --top-symbols and monthly cadence, require this many monthly archive files before selecting a symbol",
    )
    parser_archive_sync.add_argument("--interval", default=None)
    parser_archive_sync.add_argument(
        "--market", choices=["spot", "futures"], default="spot"
    )
    parser_archive_sync.add_argument(
        "--cadence", choices=["monthly", "daily"], default="monthly"
    )
    parser_archive_sync.add_argument(
        "--data-type",
        choices=["klines", "aggTrades"],
        default=None,
        help="official archive data type; futures 1s defaults to aggTrades and aggregates real trades to 1s candles",
    )
    parser_archive_sync.add_argument(
        "--max-files", type=int, default=None, help="optional safety cap for smoke runs"
    )
    parser_archive_sync.add_argument(
        "--start-period",
        default=None,
        help="inclusive archive period start, YYYY-MM or YYYY-MM-DD",
    )
    parser_archive_sync.add_argument(
        "--end-period",
        default=None,
        help="inclusive archive period end, YYYY-MM or YYYY-MM-DD",
    )
    parser_archive_sync.add_argument(
        "--plan-only",
        action="store_true",
        help="list the bounded archive plan without downloading files",
    )
    parser_archive_sync.add_argument(
        "--progress-path",
        default="data/archive-sync-progress.json",
        help="atomic JSON progress sidecar for long archive ingestion",
    )
    parser_archive_sync.add_argument(
        "--max-planned-gb",
        type=float,
        default=50.0,
        help="block non-plan archive downloads above this planned S3 ZIP size; use 0 to disable",
    )
    parser_archive_sync.add_argument("--timeout", type=int, default=120)
    parser_archive_sync.add_argument("--force", action="store_true")
    archive_storage = parser_archive_sync.add_mutually_exclusive_group()
    archive_storage.add_argument(
        "--aggregate-only",
        action="store_true",
        help="persist derived 1s candles without duplicating raw trades (default)",
    )
    archive_storage.add_argument(
        "--store-raw-agg-trades",
        action="store_true",
        help="also retain every raw aggregate trade for event-time research",
    )
    parser_archive_sync.add_argument(
        "--no-verify-checksum",
        action="store_true",
        help="skip Binance .CHECKSUM sidecar verification",
    )
    parser_archive_sync.add_argument(
        "--require-checksum",
        action="store_true",
        help="fail archive files without a readable .CHECKSUM sidecar",
    )
    parser_archive_sync.add_argument("--json", action="store_true")
    parser_archive_sync.set_defaults(func=resolve_handler("command_archive_sync"))

    parser_microstructure = subparsers.add_parser(
        "microstructure-capture",
        help="capture real Binance futures L2, trades, and BBO data for HftBacktest replay",
    )
    parser_microstructure.add_argument(
        "--symbols",
        default=None,
        help="comma-separated supported futures symbols; defaults to configured BTC/ETH/SOL symbols",
    )
    parser_microstructure.add_argument("--seconds", type=float, default=60.0)
    parser_microstructure.add_argument("--output-root", default="data/microstructure")
    parser_microstructure.add_argument("--db", default="data/market_data.sqlite")
    parser_microstructure.add_argument("--timeout", type=float, default=10.0)
    parser_microstructure.add_argument(
        "--no-convert",
        action="store_false",
        dest="convert",
        help="capture and validate raw feeds without producing HftBacktest NPZ files",
    )
    parser_microstructure.add_argument("--json", action="store_true")
    parser_microstructure.set_defaults(
        convert=True, func=resolve_handler("command_microstructure_capture")
    )

    parser_impact_capture = subparsers.add_parser(
        "impact-capture",
        help="capture audited BTC/ETH/SOL futures L2 evidence for impact-absorption research",
        description=(
            "Capture exact public Binance USD-M wire evidence into one bounded "
            "DuckDB database. This command never authenticates or places an order."
        ),
    )
    parser_impact_capture.add_argument(
        "--database", default="data/microstructure.duckdb"
    )
    parser_impact_capture.add_argument(
        "--mode", choices=["probe", "qualification"], default="probe"
    )
    parser_impact_capture.add_argument(
        "--schema-version",
        choices=["v8", "v9", "v10"],
        default="v10",
        help="capture storage schema; v10 is the unbiased exact-frame research path",
    )
    parser_impact_capture.add_argument(
        "--duration-seconds",
        type=float,
        default=None,
        help="streaming duration; defaults to 180 for probe and 3600 for qualification",
    )
    parser_impact_capture.add_argument(
        "--compressed-payload-cap-bytes",
        type=int,
        default=IMPACT_CAPTURE_DEFAULT_PAYLOAD_CAP_BYTES,
    )
    parser_impact_capture.add_argument(
        "--database-size-cap-bytes",
        type=int,
        default=IMPACT_CAPTURE_DEFAULT_DATABASE_SIZE_CAP_BYTES,
        help="absolute DuckDB plus WAL cap; capture stops with a 512 MiB reserve",
    )
    parser_impact_capture.add_argument("--memory-limit", default="2GB")
    parser_impact_capture.add_argument("--database-threads", type=int, default=2)
    parser_impact_capture.add_argument("--maximum-reconnects", type=int, default=6)
    parser_impact_capture.add_argument(
        "--progress-interval-seconds", type=float, default=30.0
    )
    parser_impact_capture.add_argument("--json", action="store_true")
    parser_impact_capture.set_defaults(func=resolve_handler("command_impact_capture"))

    parser_impact_audit = subparsers.add_parser(
        "impact-audit",
        help="verify a terminal exact-wire capture without network calls",
    )
    parser_impact_audit.add_argument("--database", default="data/microstructure.duckdb")
    parser_impact_audit.add_argument(
        "--run-id", default=None, help="terminal run ID; default selects the latest"
    )
    parser_impact_audit.add_argument("--memory-limit", default="2GB")
    parser_impact_audit.add_argument("--database-threads", type=int, default=2)
    parser_impact_audit.add_argument("--json", action="store_true")
    parser_impact_audit.set_defaults(func=resolve_handler("command_impact_audit"))

    parser_impact_features = subparsers.add_parser(
        "impact-feature-source",
        help="reconstruct causal Round 73 depth-band primitives from exact wire evidence",
    )
    parser_impact_features.add_argument(
        "--database", default="data/microstructure.duckdb"
    )
    parser_impact_features.add_argument(
        "--run-id",
        required=True,
        help="v4-v9 run ID with a passed capture or qualification gate",
    )
    parser_impact_features.add_argument("--memory-limit", default="2GB")
    parser_impact_features.add_argument("--database-threads", type=int, default=2)
    parser_impact_features.add_argument("--json", action="store_true")
    parser_impact_features.set_defaults(
        func=resolve_handler("command_impact_feature_source")
    )

    parser_impact_corpus_index = subparsers.add_parser(
        "impact-corpus-index",
        help="replay and immutably catalog one qualified Round 73 capture",
    )
    parser_impact_corpus_index.add_argument(
        "--database", default="data/microstructure.duckdb"
    )
    parser_impact_corpus_index.add_argument("--run-id", required=True)
    parser_impact_corpus_index.add_argument("--memory-limit", default="2GB")
    parser_impact_corpus_index.add_argument("--database-threads", type=int, default=2)
    parser_impact_corpus_index.add_argument("--json", action="store_true")
    parser_impact_corpus_index.set_defaults(
        func=resolve_handler("command_impact_corpus_index")
    )

    parser_impact_grid_build = subparsers.add_parser(
        "impact-grid-build",
        help="build one hash-bound target-free Round 73 causal feature grid",
    )
    parser_impact_grid_build.add_argument(
        "--database", default="data/microstructure.duckdb"
    )
    parser_impact_grid_build.add_argument("--run-id", required=True)
    parser_impact_grid_build.add_argument("--memory-limit", default="2GB")
    parser_impact_grid_build.add_argument("--database-threads", type=int, default=2)
    parser_impact_grid_build.add_argument("--json", action="store_true")
    parser_impact_grid_build.set_defaults(
        func=resolve_handler("command_impact_grid_build")
    )

    parser_impact_cohort_build = subparsers.add_parser(
        "impact-cohort-build",
        help="freeze the first eligible seven-day Round 73 shock cohort",
    )
    parser_impact_cohort_build.add_argument(
        "--database", default="data/microstructure.duckdb"
    )
    parser_impact_cohort_build.add_argument("--memory-limit", default="2GB")
    parser_impact_cohort_build.add_argument("--database-threads", type=int, default=2)
    parser_impact_cohort_build.add_argument("--json", action="store_true")
    parser_impact_cohort_build.set_defaults(
        func=resolve_handler("command_impact_cohort_build")
    )

    parser_impact_target_build = subparsers.add_parser(
        "impact-target-build",
        help="build hash-bound post-latency Round 73 quote-path targets",
    )
    parser_impact_target_build.add_argument(
        "--database", default="data/microstructure.duckdb"
    )
    parser_impact_target_build.add_argument("--run-id", required=True)
    parser_impact_target_build.add_argument("--memory-limit", default="2GB")
    parser_impact_target_build.add_argument("--database-threads", type=int, default=2)
    parser_impact_target_build.add_argument("--json", action="store_true")
    parser_impact_target_build.set_defaults(
        func=resolve_handler("command_impact_target_build")
    )

    parser_impact_target_v2_build = subparsers.add_parser(
        "impact-target-v2-build",
        help="build bounded targets for one frozen shock-cohort source run",
    )
    parser_impact_target_v2_build.add_argument(
        "--database", default="data/microstructure.duckdb"
    )
    parser_impact_target_v2_build.add_argument("--study-id", required=True)
    parser_impact_target_v2_build.add_argument("--run-id", required=True)
    parser_impact_target_v2_build.add_argument("--memory-limit", default="2GB")
    parser_impact_target_v2_build.add_argument(
        "--database-threads", type=int, default=2
    )
    parser_impact_target_v2_build.add_argument("--json", action="store_true")
    parser_impact_target_v2_build.set_defaults(
        func=resolve_handler("command_impact_target_v2_build")
    )

    parser_impact_target_v2_seal = subparsers.add_parser(
        "impact-target-v2-seal",
        help="seal a complete audited Round 73 target study",
    )
    parser_impact_target_v2_seal.add_argument(
        "--database", default="data/microstructure.duckdb"
    )
    parser_impact_target_v2_seal.add_argument("--study-id", required=True)
    parser_impact_target_v2_seal.add_argument("--memory-limit", default="2GB")
    parser_impact_target_v2_seal.add_argument("--database-threads", type=int, default=2)
    parser_impact_target_v2_seal.add_argument("--json", action="store_true")
    parser_impact_target_v2_seal.set_defaults(
        func=resolve_handler("command_impact_target_v2_seal")
    )

    parser_impact_role_target_stage = subparsers.add_parser(
        "impact-role-target-stage",
        help="stage every Round 73 source for development or sealed-test use",
        description=(
            "Replay every cohort source for exactly one role scope. Development "
            "and test targets can never be materialized by the same invocation."
        ),
    )
    parser_impact_role_target_stage.add_argument(
        "--database", default="data/microstructure.duckdb"
    )
    parser_impact_role_target_stage.add_argument("--study-id", required=True)
    parser_impact_role_target_stage.add_argument(
        "--role-scope", choices=["development", "test"], required=True
    )
    parser_impact_role_target_stage.add_argument(
        "--pretest-manifest-sha256",
        default=None,
        help="required only for test staging after the one-time unlock",
    )
    parser_impact_role_target_stage.add_argument("--memory-limit", default="2GB")
    parser_impact_role_target_stage.add_argument(
        "--database-threads", type=int, default=2
    )
    parser_impact_role_target_stage.add_argument("--json", action="store_true")
    parser_impact_role_target_stage.set_defaults(
        func=resolve_handler("command_impact_role_target_stage")
    )

    parser_impact_model_fit = subparsers.add_parser(
        "impact-model-fit",
        help="fit and immutably publish the Round 73 development-only model",
        description=(
            "Deep-audit and seal development targets once, fit bounded "
            "symbol-scoped models, and publish immutable pretest bytes. Test "
            "targets are neither materialized nor read."
        ),
    )
    parser_impact_model_fit.add_argument(
        "--database", default="data/microstructure.duckdb"
    )
    parser_impact_model_fit.add_argument("--study-id", required=True)
    parser_impact_model_fit.add_argument("--repository-root", default=".")
    parser_impact_model_fit.add_argument(
        "--compute-backend", choices=SUPPORTED_COMPUTE_BACKENDS, default="auto"
    )
    parser_impact_model_fit.add_argument(
        "--memory-budget-bytes",
        type=int,
        default=ROUND73_MODEL_SLICE_DEFAULT_MEMORY_BUDGET_BYTES,
        help="hard in-memory feature-slice budget; one symbol is loaded at a time",
    )
    parser_impact_model_fit.add_argument("--memory-limit", default="2GB")
    parser_impact_model_fit.add_argument("--database-threads", type=int, default=2)
    parser_impact_model_fit.add_argument("--json", action="store_true")
    parser_impact_model_fit.set_defaults(
        func=resolve_handler("command_impact_model_fit")
    )

    parser_impact_test_unlock = subparsers.add_parser(
        "impact-test-unlock",
        help="append the one-time Round 73 sealed-test replay authorization",
        description=(
            "Revalidate the immutable pretest and repository identities, then "
            "permit test-only target replay exactly once."
        ),
    )
    parser_impact_test_unlock.add_argument(
        "--database", default="data/microstructure.duckdb"
    )
    parser_impact_test_unlock.add_argument("--study-id", required=True)
    parser_impact_test_unlock.add_argument("--pretest-manifest-sha256", required=True)
    parser_impact_test_unlock.add_argument("--repository-root", default=".")
    parser_impact_test_unlock.add_argument(
        "--confirm-test-unlock",
        action="store_true",
        required=True,
        help="acknowledge that the immutable pretest is final before test replay",
    )
    parser_impact_test_unlock.add_argument("--memory-limit", default="2GB")
    parser_impact_test_unlock.add_argument("--database-threads", type=int, default=2)
    parser_impact_test_unlock.add_argument("--json", action="store_true")
    parser_impact_test_unlock.set_defaults(
        func=resolve_handler("command_impact_test_unlock")
    )

    parser_impact_test_seal = subparsers.add_parser(
        "impact-test-seal",
        help="deep-audit and seal all staged Round 73 test targets",
        description=(
            "Verify complete test-only replay and persist a redacted immutable "
            "study seal without evaluating or reporting outcomes."
        ),
    )
    parser_impact_test_seal.add_argument(
        "--database", default="data/microstructure.duckdb"
    )
    parser_impact_test_seal.add_argument("--study-id", required=True)
    parser_impact_test_seal.add_argument("--pretest-manifest-sha256", required=True)
    parser_impact_test_seal.add_argument("--memory-limit", default="2GB")
    parser_impact_test_seal.add_argument("--database-threads", type=int, default=2)
    parser_impact_test_seal.add_argument("--json", action="store_true")
    parser_impact_test_seal.set_defaults(
        func=resolve_handler("command_impact_test_seal")
    )

    parser_impact_model_evaluate = subparsers.add_parser(
        "impact-model-evaluate",
        help="consume the sealed Round 73 test once and persist its sole result",
        description=(
            "Irreversibly claim the sealed test, score only frozen pretest bytes, "
            "run all preregistered predictive and economic gates, and persist one "
            "terminal result. An interruption also consumes the test."
        ),
    )
    parser_impact_model_evaluate.add_argument(
        "--database", default="data/microstructure.duckdb"
    )
    parser_impact_model_evaluate.add_argument("--study-id", required=True)
    parser_impact_model_evaluate.add_argument(
        "--pretest-manifest-sha256", required=True
    )
    parser_impact_model_evaluate.add_argument("--repository-root", default=".")
    parser_impact_model_evaluate.add_argument(
        "--memory-budget-bytes",
        type=int,
        default=ROUND73_MODEL_SLICE_DEFAULT_MEMORY_BUDGET_BYTES,
        help="hard in-memory test-slice budget; one symbol is loaded at a time",
    )
    parser_impact_model_evaluate.add_argument(
        "--confirm-one-use-evaluation",
        action="store_true",
        required=True,
        help="acknowledge that this permanently consumes the sealed test",
    )
    parser_impact_model_evaluate.add_argument("--memory-limit", default="2GB")
    parser_impact_model_evaluate.add_argument("--database-threads", type=int, default=2)
    parser_impact_model_evaluate.add_argument("--json", action="store_true")
    parser_impact_model_evaluate.set_defaults(
        func=resolve_handler("command_impact_model_evaluate")
    )

    parser_impact_corpus_audit = subparsers.add_parser(
        "impact-corpus-audit",
        help="reconcile one immutable Round 73 corpus manifest",
    )
    parser_impact_corpus_audit.add_argument(
        "--database", default="data/microstructure.duckdb"
    )
    parser_impact_corpus_audit.add_argument("--run-id", required=True)
    parser_impact_corpus_audit.add_argument("--memory-limit", default="2GB")
    parser_impact_corpus_audit.add_argument("--database-threads", type=int, default=2)
    parser_impact_corpus_audit.add_argument("--json", action="store_true")
    parser_impact_corpus_audit.set_defaults(
        func=resolve_handler("command_impact_corpus_audit")
    )

    parser_impact_grid_audit = subparsers.add_parser(
        "impact-grid-audit",
        help="reconcile one Round 73 causal grid and every persisted row hash",
    )
    parser_impact_grid_audit.add_argument(
        "--database", default="data/microstructure.duckdb"
    )
    parser_impact_grid_audit.add_argument("--run-id", required=True)
    parser_impact_grid_audit.add_argument("--memory-limit", default="2GB")
    parser_impact_grid_audit.add_argument("--database-threads", type=int, default=2)
    parser_impact_grid_audit.add_argument("--json", action="store_true")
    parser_impact_grid_audit.set_defaults(
        func=resolve_handler("command_impact_grid_audit")
    )

    parser_impact_cohort_audit = subparsers.add_parser(
        "impact-cohort-audit",
        help="recompute a frozen Round 73 shock cohort and every source audit",
    )
    parser_impact_cohort_audit.add_argument(
        "--database", default="data/microstructure.duckdb"
    )
    parser_impact_cohort_audit.add_argument("--study-id", required=True)
    parser_impact_cohort_audit.add_argument("--memory-limit", default="2GB")
    parser_impact_cohort_audit.add_argument("--database-threads", type=int, default=2)
    parser_impact_cohort_audit.add_argument("--json", action="store_true")
    parser_impact_cohort_audit.set_defaults(
        func=resolve_handler("command_impact_cohort_audit")
    )

    parser_impact_target_audit = subparsers.add_parser(
        "impact-target-audit",
        help="reconcile Round 73 target hashes and financial identities",
    )
    parser_impact_target_audit.add_argument(
        "--database", default="data/microstructure.duckdb"
    )
    parser_impact_target_audit.add_argument("--run-id", required=True)
    parser_impact_target_audit.add_argument("--memory-limit", default="2GB")
    parser_impact_target_audit.add_argument("--database-threads", type=int, default=2)
    parser_impact_target_audit.add_argument("--json", action="store_true")
    parser_impact_target_audit.set_defaults(
        func=resolve_handler("command_impact_target_audit")
    )

    parser_impact_target_v2_audit = subparsers.add_parser(
        "impact-target-v2-audit",
        help="independently replay and audit one selected-anchor target run",
    )
    parser_impact_target_v2_audit.add_argument(
        "--database", default="data/microstructure.duckdb"
    )
    parser_impact_target_v2_audit.add_argument("--study-id", required=True)
    parser_impact_target_v2_audit.add_argument("--run-id", required=True)
    parser_impact_target_v2_audit.add_argument("--memory-limit", default="2GB")
    parser_impact_target_v2_audit.add_argument(
        "--database-threads", type=int, default=2
    )
    parser_impact_target_v2_audit.add_argument("--json", action="store_true")
    parser_impact_target_v2_audit.set_defaults(
        func=resolve_handler("command_impact_target_v2_audit")
    )

    parser_impact_target_v2_study_audit = subparsers.add_parser(
        "impact-target-v2-study-audit",
        help="audit a sealed target study and replay every source run",
    )
    parser_impact_target_v2_study_audit.add_argument(
        "--database", default="data/microstructure.duckdb"
    )
    parser_impact_target_v2_study_audit.add_argument("--study-id", required=True)
    parser_impact_target_v2_study_audit.add_argument("--memory-limit", default="2GB")
    parser_impact_target_v2_study_audit.add_argument(
        "--database-threads", type=int, default=2
    )
    parser_impact_target_v2_study_audit.add_argument("--json", action="store_true")
    parser_impact_target_v2_study_audit.set_defaults(
        func=resolve_handler("command_impact_target_v2_study_audit")
    )

    parser_impact_corpus_day = subparsers.add_parser(
        "impact-corpus-day",
        help="measure qualified Round 73 coverage for one UTC crypto partition",
    )
    parser_impact_corpus_day.add_argument(
        "--database", default="data/microstructure.duckdb"
    )
    parser_impact_corpus_day.add_argument("--utc-day", required=True)
    parser_impact_corpus_day.add_argument("--memory-limit", default="2GB")
    parser_impact_corpus_day.add_argument("--database-threads", type=int, default=2)
    parser_impact_corpus_day.add_argument("--json", action="store_true")
    parser_impact_corpus_day.set_defaults(
        func=resolve_handler("command_impact_corpus_day")
    )

    parser_impact_corpus_collect = subparsers.add_parser(
        "impact-corpus-collect",
        help="recover and collect a bounded batch of qualified one-hour segments",
        description=(
            "Recover qualified unindexed v9 runs, collect a bounded public-feed "
            "batch, then replay and audit each manifest. No credentials or orders."
        ),
    )
    parser_impact_corpus_collect.add_argument(
        "--database", default="data/microstructure.duckdb"
    )
    parser_impact_corpus_collect.add_argument(
        "--segments",
        type=int,
        default=1,
        help="one-hour segments to capture (0 recovers only; maximum 168)",
    )
    parser_impact_corpus_collect.add_argument(
        "--compressed-payload-cap-bytes",
        type=int,
        default=IMPACT_CAPTURE_DEFAULT_PAYLOAD_CAP_BYTES,
    )
    parser_impact_corpus_collect.add_argument(
        "--database-size-cap-bytes",
        type=int,
        default=IMPACT_CAPTURE_DEFAULT_DATABASE_SIZE_CAP_BYTES,
    )
    parser_impact_corpus_collect.add_argument("--memory-limit", default="2GB")
    parser_impact_corpus_collect.add_argument("--database-threads", type=int, default=2)
    parser_impact_corpus_collect.add_argument(
        "--progress-interval-seconds", type=float, default=30.0
    )
    parser_impact_corpus_collect.add_argument("--json", action="store_true")
    parser_impact_corpus_collect.set_defaults(
        func=resolve_handler("command_impact_corpus_collect")
    )

    parser_impact_corpus_batch_audit = subparsers.add_parser(
        "impact-corpus-batch-audit",
        help="verify a terminal Round 73 rotation journal and optional raw manifests",
    )
    parser_impact_corpus_batch_audit.add_argument(
        "--database", default="data/microstructure.duckdb"
    )
    parser_impact_corpus_batch_audit.add_argument("--batch-id", required=True)
    parser_impact_corpus_batch_audit.add_argument(
        "--deep",
        action="store_true",
        help="repeat each underlying exact frame-chain manifest audit",
    )
    parser_impact_corpus_batch_audit.add_argument("--memory-limit", default="2GB")
    parser_impact_corpus_batch_audit.add_argument(
        "--database-threads", type=int, default=2
    )
    parser_impact_corpus_batch_audit.add_argument("--json", action="store_true")
    parser_impact_corpus_batch_audit.set_defaults(
        func=resolve_handler("command_impact_corpus_batch_audit")
    )

    parser_tick_archive = subparsers.add_parser(
        "tick-archive-sync",
        help="ingest checksummed Binance futures BBO/trade archives into DuckDB",
    )
    parser_tick_archive.add_argument(
        "--symbols",
        default=None,
        help="comma-separated BTC/ETH/SOL futures symbols; defaults to runtime symbols",
    )
    parser_tick_archive.add_argument(
        "--data-types",
        default="bookTicker,trades",
        help="comma-separated official products: bookTicker,trades,bookDepth",
    )
    parser_tick_archive.add_argument(
        "--start-date", default=None, help="inclusive UTC date, YYYY-MM-DD"
    )
    parser_tick_archive.add_argument(
        "--end-date", default=None, help="inclusive UTC date, YYYY-MM-DD"
    )
    parser_tick_archive.add_argument(
        "--full-history",
        action="store_true",
        help="discover and select every official file independently for each symbol/data type",
    )
    parser_tick_archive.add_argument(
        "--available-only",
        action="store_true",
        help="record but do not fail on unavailable symbol/data-type dates",
    )
    parser_tick_archive.add_argument(
        "--plan-only",
        action="store_true",
        help="report official file coverage and compressed bytes without downloading",
    )
    parser_tick_archive.add_argument(
        "--plan-output",
        default=None,
        help="optional atomic JSON path for the compact official coverage plan",
    )
    parser_tick_archive.add_argument(
        "--max-planned-gb",
        type=float,
        default=500.0,
        help="block downloads above this official compressed-byte plan; use 0 to disable",
    )
    parser_tick_archive.add_argument(
        "--warehouse", default="data/microstructure.duckdb"
    )
    parser_tick_archive.add_argument("--cache-root", default="data/archive-cache")
    parser_tick_archive.add_argument("--memory-limit", default="8GB")
    parser_tick_archive.add_argument("--threads", type=int, default=8)
    parser_tick_archive.add_argument("--timeout", type=float, default=240.0)
    parser_tick_archive.add_argument("--no-retain-archive", action="store_true")
    parser_tick_archive.add_argument("--json", action="store_true")
    parser_tick_archive.set_defaults(func=resolve_handler("command_tick_archive_sync"))

    parser_tick_corpus_audit = subparsers.add_parser(
        "tick-corpus-audit",
        help="certify official inventory, manifests, and physical DuckDB partitions",
    )
    parser_tick_corpus_audit.add_argument(
        "--symbols",
        default="BTCUSDT,ETHUSDT,SOLUSDT",
        help="comma-separated BTC/ETH/SOL futures symbols",
    )
    parser_tick_corpus_audit.add_argument(
        "--data-types",
        default="bookTicker,trades,bookDepth",
        help="comma-separated official products: bookTicker,trades,bookDepth",
    )
    parser_tick_corpus_audit.add_argument("--start-date", default=None)
    parser_tick_corpus_audit.add_argument("--end-date", default=None)
    parser_tick_corpus_audit.add_argument(
        "--strict-book-depth-calendar",
        action="store_false",
        dest="allow_provider_book_depth_gaps",
        help=(
            "reject dates absent from Binance's official bookDepth listing; by "
            "default those provider-proven absences are reported but permitted"
        ),
    )
    parser_tick_corpus_audit.add_argument(
        "--warehouse", default="data/microstructure.duckdb"
    )
    parser_tick_corpus_audit.add_argument("--cache-root", default="data/archive-cache")
    parser_tick_corpus_audit.add_argument("--memory-limit", default="8GB")
    parser_tick_corpus_audit.add_argument("--threads", type=int, default=8)
    parser_tick_corpus_audit.add_argument("--output", default=None)
    parser_tick_corpus_audit.add_argument("--json", action="store_true")
    parser_tick_corpus_audit.set_defaults(
        allow_provider_book_depth_gaps=True,
        func=resolve_handler("command_tick_corpus_audit"),
    )

    parser_micro_train = subparsers.add_parser(
        "microstructure-train",
        help="train a purged cost-aware L1/tape model from the tick warehouse",
    )
    parser_micro_train.add_argument("--symbol", default="BTCUSDT")
    parser_micro_train.add_argument("--warehouse", default="data/microstructure.duckdb")
    parser_micro_train.add_argument("--cache-root", default="data/archive-cache")
    parser_micro_train.add_argument(
        "--output", default="data/microstructure-model.json"
    )
    parser_micro_train.add_argument("--horizon-seconds", type=int, default=900)
    parser_micro_train.add_argument(
        "--decision-cadence-seconds",
        type=int,
        default=5,
        help="evaluate one decision candidate every N seconds while retaining 1s features",
    )
    parser_micro_train.add_argument("--total-latency-ms", type=int, default=750)
    parser_micro_train.add_argument("--taker-fee-bps", type=float, default=5.0)
    parser_micro_train.add_argument(
        "--additional-slippage-bps-per-side",
        type=float,
        default=1.0,
        help=(
            "adverse execution stress charged on both entry and exit notionals "
            "in addition to taker fees (default: 1 bps per side)"
        ),
    )
    parser_micro_train.add_argument("--max-quote-age-ms", type=int, default=1000)
    parser_micro_train.add_argument(
        "--reference-order-notional-quote",
        type=float,
        default=1_000.0,
        help="reference quote-currency order size used for L1 executability labels",
    )
    parser_micro_train.add_argument(
        "--max-l1-participation",
        type=float,
        default=None,
        help="maximum share of displayed top-of-book quantity; defaults by risk profile",
    )
    parser_micro_train.add_argument("--stop-loss-bps", type=float, default=None)
    parser_micro_train.add_argument("--take-profit-bps", type=float, default=None)
    parser_micro_train.add_argument(
        "--trigger-slippage-bps",
        "--stop-slippage-bps",
        dest="trigger_slippage_bps",
        type=float,
        default=1.0,
        help="adverse exit-price adjustment after a stop/take trigger (default: 1 bps)",
    )
    parser_micro_train.add_argument(
        "--risk-level",
        choices=["conservative", "regular", "aggressive"],
        default="conservative",
    )
    parser_micro_train.add_argument(
        "--compute-backend",
        choices=_COMPUTE_BACKEND_CHOICES,
        default="auto",
    )
    parser_micro_train.add_argument(
        "--minimum-promotion-days",
        type=int,
        default=240,
        help=(
            "minimum observed UTC days for exact-BBO promotion; default 240 "
            "within Binance's 320-day official BBO history"
        ),
    )
    parser_micro_train.add_argument(
        "--deployment-calibration-days",
        type=int,
        default=14,
        help="recent purged tail used only to calibrate the post-validation deployment refit",
    )
    parser_micro_train.add_argument(
        "--maximum-model-age-seconds",
        type=int,
        default=86_400,
        help="hard live-inference expiry measured from the latest labeled refit row",
    )
    terminal_mode = parser_micro_train.add_mutually_exclusive_group()
    terminal_mode.add_argument(
        "--evaluate-terminal",
        action="store_true",
        dest="evaluate_terminal",
        help="disabled compatibility flag; use hash-bound microstructure-promote",
    )
    terminal_mode.add_argument(
        "--candidate-only",
        action="store_false",
        dest="evaluate_terminal",
        help="emit a selection-stage candidate without consuming the terminal holdout (default)",
    )
    parser_micro_train.add_argument("--memory-limit", default="8GB")
    parser_micro_train.add_argument("--threads", type=int, default=8)
    parser_micro_train.add_argument("--json", action="store_true")
    parser_micro_train.set_defaults(
        evaluate_terminal=False, func=resolve_handler("command_microstructure_train")
    )

    parser_micro_prequential = subparsers.add_parser(
        "microstructure-prequential",
        help="run causal rolling-refit selection evidence before terminal evaluation",
    )
    parser_micro_prequential.add_argument(
        "--input", default="data/microstructure-model.json"
    )
    parser_micro_prequential.add_argument(
        "--warehouse", default="data/microstructure.duckdb"
    )
    parser_micro_prequential.add_argument("--cache-root", default="data/archive-cache")
    parser_micro_prequential.add_argument(
        "--output", default="data/microstructure-prequential.json"
    )
    parser_micro_prequential.add_argument(
        "--predictions", default="data/microstructure-prequential-predictions.csv"
    )
    parser_micro_prequential.add_argument(
        "--chart", default="data/microstructure-prequential.svg"
    )
    parser_micro_prequential.add_argument(
        "--compute-backend",
        choices=_COMPUTE_BACKEND_CHOICES,
        default="auto",
    )
    parser_micro_prequential.add_argument(
        "--training-window-days", type=int, default=180
    )
    parser_micro_prequential.add_argument(
        "--minimum-training-days", type=int, default=60
    )
    parser_micro_prequential.add_argument("--calibration-days", type=int, default=14)
    parser_micro_prequential.add_argument("--policy-days", type=int, default=14)
    parser_micro_prequential.add_argument(
        "--evaluation-block-days", type=int, default=7
    )
    parser_micro_prequential.add_argument(
        "--minimum-segment-rows", type=int, default=256
    )
    parser_micro_prequential.add_argument("--minimum-class-rows", type=int, default=128)
    parser_micro_prequential.add_argument("--bootstrap-samples", type=int, default=2000)
    parser_micro_prequential.add_argument(
        "--max-folds",
        type=int,
        default=0,
        help="diagnostic cap; any truncated run is ineligible to pass",
    )
    parser_micro_prequential.add_argument("--memory-limit", default="8GB")
    parser_micro_prequential.add_argument("--threads", type=int, default=8)
    parser_micro_prequential.add_argument("--json", action="store_true")
    parser_micro_prequential.set_defaults(
        func=resolve_handler("command_microstructure_prequential")
    )

    parser_micro_promote = subparsers.add_parser(
        "microstructure-promote",
        help="verify prequential evidence, consume terminal replay, and create a shadow candidate",
    )
    parser_micro_promote.add_argument(
        "--input", default="data/microstructure-model.json"
    )
    parser_micro_promote.add_argument(
        "--prequential-report", default="data/microstructure-prequential.json"
    )
    parser_micro_promote.add_argument(
        "--prequential-predictions",
        default="data/microstructure-prequential-predictions.csv",
    )
    parser_micro_promote.add_argument(
        "--prequential-chart", default="data/microstructure-prequential.svg"
    )
    parser_micro_promote.add_argument(
        "--warehouse", default="data/microstructure.duckdb"
    )
    parser_micro_promote.add_argument("--cache-root", default="data/archive-cache")
    parser_micro_promote.add_argument("--output", default=None)
    parser_micro_promote.add_argument(
        "--compute-backend",
        choices=_COMPUTE_BACKEND_CHOICES,
        default="auto",
    )
    parser_micro_promote.add_argument("--memory-limit", default="8GB")
    parser_micro_promote.add_argument("--threads", type=int, default=8)
    parser_micro_promote.add_argument("--json", action="store_true")
    parser_micro_promote.set_defaults(
        func=resolve_handler("command_microstructure_promote")
    )

    parser_micro_refit = subparsers.add_parser(
        "microstructure-refit",
        help="resume the source-bound deployment refit for a terminal-validated artifact",
    )
    parser_micro_refit.add_argument("--input", default="data/microstructure-model.json")
    parser_micro_refit.add_argument("--output", default=None)
    parser_micro_refit.add_argument("--warehouse", default="data/microstructure.duckdb")
    parser_micro_refit.add_argument("--cache-root", default="data/archive-cache")
    parser_micro_refit.add_argument(
        "--compute-backend",
        choices=_COMPUTE_BACKEND_CHOICES,
        default="auto",
    )
    parser_micro_refit.add_argument("--memory-limit", default="8GB")
    parser_micro_refit.add_argument("--threads", type=int, default=8)
    parser_micro_refit.add_argument("--json", action="store_true")
    parser_micro_refit.set_defaults(
        func=resolve_handler("command_microstructure_refit")
    )

    parser_micro_shadow = subparsers.add_parser(
        "microstructure-shadow",
        help="run the locked no-order public-feed shadow gate for a deployment refit",
    )
    parser_micro_shadow.add_argument(
        "--input", default="data/microstructure-model.json"
    )
    parser_micro_shadow.add_argument("--output", default=None)
    parser_micro_shadow.add_argument(
        "--seconds",
        type=float,
        default=(21_600.0 + MICROSTRUCTURE_STREAM_WARMUP_SECONDS + 60.0),
        help=(
            "public-feed capture duration; promotion requires feature warmup plus "
            "six complete evaluated hours"
        ),
    )
    parser_micro_shadow.add_argument(
        "--output-root",
        default="data/microstructure-shadow/captures",
    )
    parser_micro_shadow.add_argument(
        "--report",
        default="data/microstructure-shadow/report.json",
    )
    parser_micro_shadow.add_argument(
        "--trades",
        default="data/microstructure-shadow/trades.csv",
    )
    parser_micro_shadow.add_argument("--db", default="data/market_data.sqlite")
    parser_micro_shadow.add_argument("--timeout", type=float, default=10.0)
    parser_micro_shadow.add_argument("--json", action="store_true")
    parser_micro_shadow.set_defaults(
        func=resolve_handler("command_microstructure_shadow")
    )

    parser_tape_depth_train = subparsers.add_parser(
        "tape-depth-train",
        help="train a purged research-only gross forecaster from real trade/depth history",
    )
    parser_tape_depth_train.add_argument("--symbol", default="BTCUSDT")
    parser_tape_depth_train.add_argument(
        "--warehouse", default="data/microstructure.duckdb"
    )
    parser_tape_depth_train.add_argument("--cache-root", default="data/archive-cache")
    parser_tape_depth_train.add_argument(
        "--output", default="data/tape-depth-model.json"
    )
    parser_tape_depth_train.add_argument("--window-days", type=int, default=180)
    parser_tape_depth_train.add_argument(
        "--end-date",
        default=None,
        help="optional inclusive UTC evaluation date; defaults to latest covered target",
    )
    parser_tape_depth_train.add_argument("--horizon-seconds", type=int, default=60)
    parser_tape_depth_train.add_argument("--total-latency-ms", type=int, default=750)
    parser_tape_depth_train.add_argument(
        "--decision-cadence-seconds", type=int, default=5
    )
    parser_tape_depth_train.add_argument(
        "--maximum-depth-age-ms", type=int, default=60_000
    )
    parser_tape_depth_train.add_argument(
        "--risk-level",
        choices=["conservative", "regular", "aggressive"],
        default="conservative",
    )
    parser_tape_depth_train.add_argument(
        "--model-profile",
        choices=["regularized", "balanced", "expressive"],
        default="regularized",
    )
    parser_tape_depth_train.add_argument(
        "--feature-set",
        choices=["core", "tape_derived", "cross_asset", "full"],
        default="full",
    )
    parser_tape_depth_train.add_argument(
        "--compute-backend",
        choices=_COMPUTE_BACKEND_CHOICES,
        default="auto",
    )
    parser_tape_depth_train.add_argument(
        "--minimum-segment-rows", type=int, default=2_000
    )
    parser_tape_depth_train.add_argument("--maximum-rows", type=int, default=5_000_000)
    parser_tape_depth_train.add_argument("--memory-limit", default="8GB")
    parser_tape_depth_train.add_argument("--threads", type=int, default=8)
    parser_tape_depth_train.add_argument("--json", action="store_true")
    parser_tape_depth_train.set_defaults(
        func=resolve_handler("command_tape_depth_train")
    )

    parser_tape_depth_design = subparsers.add_parser(
        "tape-depth-design",
        help="write a precommitted multi-dimensional tape/depth experiment design",
    )
    parser_tape_depth_design.add_argument(
        "--risk-level",
        choices=["conservative", "regular", "aggressive"],
        default="conservative",
    )
    parser_tape_depth_design.add_argument("--sampled-count", type=int, default=24)
    parser_tape_depth_design.add_argument("--seed", type=int, default=20_260_710)
    parser_tape_depth_design.add_argument(
        "--output",
        default="data/tape-depth-experiment-design.json",
    )
    parser_tape_depth_design.add_argument("--json", action="store_true")
    parser_tape_depth_design.set_defaults(
        func=resolve_handler("command_tape_depth_design")
    )

    parser_tape_depth_study = subparsers.add_parser(
        "tape-depth-study",
        help="run and checkpoint every candidate in a precommitted screening design",
    )
    parser_tape_depth_study.add_argument("--symbols", default="BTCUSDT,ETHUSDT,SOLUSDT")
    parser_tape_depth_study.add_argument("--design", required=True)
    parser_tape_depth_study.add_argument(
        "--warehouse", default="data/microstructure.duckdb"
    )
    parser_tape_depth_study.add_argument("--cache-root", default="data/archive-cache")
    parser_tape_depth_study.add_argument(
        "--output-dir", default="data/tape-depth-study"
    )
    parser_tape_depth_study.add_argument(
        "--training-window-days", type=int, default=730
    )
    parser_tape_depth_study.add_argument("--tuning-window-days", type=int, default=30)
    parser_tape_depth_study.add_argument(
        "--calibration-window-days", type=int, default=30
    )
    parser_tape_depth_study.add_argument(
        "--evaluation-window-days", type=int, default=90
    )
    parser_tape_depth_study.add_argument("--total-latency-ms", type=int, default=750)
    parser_tape_depth_study.add_argument("--maximum-rows", type=int, default=5_000_000)
    parser_tape_depth_study.add_argument(
        "--maximum-cached-rows", type=int, default=15_000_000
    )
    parser_tape_depth_study.add_argument(
        "--no-dataset-cache",
        action="store_false",
        dest="dataset_cache",
    )
    parser_tape_depth_study.add_argument(
        "--max-folds", type=int, choices=[4, 6, 8, 10], default=4
    )
    parser_tape_depth_study.add_argument(
        "--compute-backend",
        choices=_COMPUTE_BACKEND_CHOICES,
        default="auto",
    )
    parser_tape_depth_study.add_argument(
        "--minimum-segment-rows", type=int, default=10_000
    )
    parser_tape_depth_study.add_argument("--memory-limit", default="8GB")
    parser_tape_depth_study.add_argument("--threads", type=int, default=8)
    parser_tape_depth_study.add_argument("--resume", action="store_true")
    parser_tape_depth_study.add_argument("--plan-only", action="store_true")
    parser_tape_depth_study.add_argument("--json", action="store_true")
    parser_tape_depth_study.set_defaults(
        dataset_cache=True,
        func=resolve_handler("command_tape_depth_study"),
    )

    parser_tape_depth_prequential = subparsers.add_parser(
        "tape-depth-prequential",
        help="run timestamp-defined rolling gross-forecast evidence across major symbols",
    )
    parser_tape_depth_prequential.add_argument(
        "--symbols", default="BTCUSDT,ETHUSDT,SOLUSDT"
    )
    parser_tape_depth_prequential.add_argument(
        "--warehouse", default="data/microstructure.duckdb"
    )
    parser_tape_depth_prequential.add_argument(
        "--cache-root", default="data/archive-cache"
    )
    parser_tape_depth_prequential.add_argument(
        "--output-dir", default="data/tape-depth-prequential"
    )
    parser_tape_depth_prequential.add_argument(
        "--training-window-days", type=int, default=730
    )
    parser_tape_depth_prequential.add_argument(
        "--tuning-window-days", type=int, default=30
    )
    parser_tape_depth_prequential.add_argument(
        "--calibration-window-days", type=int, default=30
    )
    parser_tape_depth_prequential.add_argument(
        "--evaluation-window-days", type=int, default=90
    )
    parser_tape_depth_prequential.add_argument(
        "--horizon-seconds",
        type=int,
        default=None,
        help="default 60; sealed confirmation derives the frozen winner",
    )
    parser_tape_depth_prequential.add_argument(
        "--total-latency-ms", type=int, default=750
    )
    parser_tape_depth_prequential.add_argument(
        "--decision-cadence-seconds",
        type=int,
        default=None,
        help="default 20; sealed confirmation derives the frozen winner",
    )
    parser_tape_depth_prequential.add_argument(
        "--maximum-depth-age-ms",
        type=int,
        default=None,
        help="default 60000; sealed confirmation derives the frozen winner",
    )
    parser_tape_depth_prequential.add_argument(
        "--maximum-rows", type=int, default=5_000_000
    )
    parser_tape_depth_prequential.add_argument(
        "--maximum-cached-rows", type=int, default=15_000_000
    )
    parser_tape_depth_prequential.add_argument(
        "--no-dataset-cache",
        action="store_false",
        dest="dataset_cache",
        help="disable the verified DuckDB derived-dataset cache",
    )
    parser_tape_depth_prequential.add_argument(
        "--study-stage",
        choices=["development", "screening", "confirmation"],
        default="development",
    )
    parser_tape_depth_prequential.add_argument(
        "--selection-lock",
        help="winner lock required for sealed confirmation",
    )
    parser_tape_depth_prequential.add_argument("--max-folds", type=int, default=0)
    parser_tape_depth_prequential.add_argument(
        "--risk-level",
        choices=["conservative", "regular", "aggressive"],
        default="conservative",
    )
    parser_tape_depth_prequential.add_argument(
        "--model-profile",
        choices=["regularized", "balanced", "expressive"],
        default=None,
        help="default regularized; confirmation derives the frozen winner",
    )
    parser_tape_depth_prequential.add_argument(
        "--feature-set",
        choices=["core", "tape_derived", "cross_asset", "full"],
        default=None,
        help="default full; confirmation derives the frozen winner",
    )
    parser_tape_depth_prequential.add_argument(
        "--compute-backend",
        choices=_COMPUTE_BACKEND_CHOICES,
        default="auto",
    )
    parser_tape_depth_prequential.add_argument(
        "--minimum-segment-rows", type=int, default=10_000
    )
    parser_tape_depth_prequential.add_argument("--memory-limit", default="8GB")
    parser_tape_depth_prequential.add_argument("--threads", type=int, default=8)
    parser_tape_depth_prequential.add_argument("--plan-only", action="store_true")
    parser_tape_depth_prequential.add_argument("--resume", action="store_true")
    parser_tape_depth_prequential.add_argument("--json", action="store_true")
    parser_tape_depth_prequential.set_defaults(
        dataset_cache=True,
        func=resolve_handler("command_tape_depth_prequential"),
    )

    parser_tape_depth_select = subparsers.add_parser(
        "tape-depth-select",
        help="freeze one winner from screening-only tape/depth reports",
    )
    parser_tape_depth_select.add_argument(
        "--report",
        action="append",
        required=True,
        help="screening report path; repeat for every declared trial",
    )
    parser_tape_depth_select.add_argument(
        "--design",
        required=True,
        help="precommitted multi-fidelity experiment design JSON",
    )
    parser_tape_depth_select.add_argument(
        "--output", default="data/tape-depth-selection.json"
    )
    parser_tape_depth_select.add_argument("--json", action="store_true")
    parser_tape_depth_select.set_defaults(
        func=resolve_handler("command_tape_depth_select")
    )

    parser_tape_depth_confirm = subparsers.add_parser(
        "tape-depth-confirm",
        help="confirm only the frozen tape/depth winner on untouched folds",
    )
    parser_tape_depth_confirm.add_argument("--selection", required=True)
    parser_tape_depth_confirm.add_argument("--report", required=True)
    parser_tape_depth_confirm.add_argument(
        "--output", default="data/tape-depth-confirmation.json"
    )
    parser_tape_depth_confirm.add_argument("--json", action="store_true")
    parser_tape_depth_confirm.set_defaults(
        func=resolve_handler("command_tape_depth_confirm")
    )

    parser_tape_depth_execution_confirm = subparsers.add_parser(
        "tape-depth-execution-confirm",
        help="run the frozen exact-BBO after-cost confirmation dates",
    )
    parser_tape_depth_execution_confirm.add_argument(
        "--design",
        default="docs/model-research/tape-depth/confirmation-design.json",
    )
    parser_tape_depth_execution_confirm.add_argument(
        "--availability",
        default="docs/microstructure/availability.json",
    )
    parser_tape_depth_execution_confirm.add_argument(
        "--warehouse", default="data/microstructure.duckdb"
    )
    parser_tape_depth_execution_confirm.add_argument(
        "--cache-root", default="data/archive-cache"
    )
    parser_tape_depth_execution_confirm.add_argument(
        "--output-dir", default="data/tape-depth-execution-confirmation"
    )
    parser_tape_depth_execution_confirm.add_argument("--memory-limit", default="8GB")
    parser_tape_depth_execution_confirm.add_argument("--threads", type=int, default=8)
    parser_tape_depth_execution_confirm.add_argument("--resume", action="store_true")
    parser_tape_depth_execution_confirm.add_argument("--json", action="store_true")
    parser_tape_depth_execution_confirm.set_defaults(
        func=resolve_handler("command_tape_depth_execution_confirm")
    )

    parser_train = subparsers.add_parser(
        "train", help="train model from cached candles"
    )
    parser_train.add_argument("--input", default="data/historical_market.json")
    parser_train.add_argument("--output", default="data/model.json")
    parser_train.add_argument(
        "--source", choices=["auto", "file", "db"], default="auto"
    )
    parser_train.add_argument("--db", default="data/market_data.sqlite")
    parser_train.add_argument("--interval", default=None)
    parser_train.add_argument("--market", choices=["spot", "futures"], default=None)
    parser_train.add_argument("--min-rows", type=int, default=120)
    parser_train.add_argument("--download-missing", action="store_true")
    parser_train.add_argument(
        "--preset", choices=sorted(_TRAINING_PRESETS), default="custom"
    )
    parser_train.add_argument("--epochs", type=int, default=250)
    parser_train.add_argument("--learning-rate", type=float, default=0.05)
    parser_train.add_argument("--l2-penalty", type=float, default=1e-4)
    parser_train.add_argument("--seed", type=int, default=7)
    parser_train.add_argument(
        "--compute-backend",
        choices=_COMPUTE_BACKEND_CHOICES,
        default=None,
        help="training backend override; default uses saved runtime compute_backend",
    )
    parser_train.add_argument(
        "--batch-size", type=int, default=8192, help="mini-batch size for GPU training"
    )
    parser_train.add_argument(
        "--walk-forward",
        action="store_true",
        help="run walk-forward validation before final training",
    )
    parser_train.add_argument("--walk-forward-train", type=int, default=300)
    parser_train.add_argument("--walk-forward-test", type=int, default=60)
    parser_train.add_argument("--walk-forward-step", type=int, default=30)
    parser_train.add_argument(
        "--calibrate-threshold",
        action="store_true",
        help="optimize a probability threshold on validation split",
    )
    parser_train.set_defaults(func=resolve_handler("command_train"))

    parser_prepare = subparsers.add_parser(
        "prepare", help="fetch, train, evaluate, backtest, then run readiness checks"
    )
    parser_prepare.add_argument("--historical", default="data/historical_market.json")
    parser_prepare.add_argument("--model", default="data/model.json")
    parser_prepare.add_argument("--limit", type=int, default=500)
    parser_prepare.add_argument(
        "--batch-size",
        type=int,
        default=1000,
        help="klines per fetch request (spot max 1000, futures max 1500)",
    )
    parser_prepare.add_argument(
        "--preset", choices=sorted(_TRAINING_PRESETS), default="balanced"
    )
    parser_prepare.add_argument(
        "--epochs", type=int, default=None, help="override preset training epochs"
    )
    parser_prepare.add_argument("--learning-rate", type=float, default=0.05)
    parser_prepare.add_argument("--l2-penalty", type=float, default=1e-4)
    parser_prepare.add_argument("--seed", type=int, default=7)
    parser_prepare.add_argument("--start-cash", type=float, default=1000.0)
    parser_prepare.add_argument(
        "--walk-forward",
        action="store_true",
        dest="walk_forward",
        help="force walk-forward validation",
    )
    parser_prepare.add_argument(
        "--no-walk-forward",
        action="store_false",
        dest="walk_forward",
        help="skip walk-forward validation",
    )
    parser_prepare.add_argument(
        "--walk-forward-train",
        type=int,
        default=None,
        help="override walk-forward training window",
    )
    parser_prepare.add_argument(
        "--walk-forward-test",
        type=int,
        default=None,
        help="override walk-forward test window",
    )
    parser_prepare.add_argument(
        "--walk-forward-step", type=int, default=None, help="override walk-forward step"
    )
    parser_prepare.add_argument(
        "--calibrate-threshold",
        action="store_true",
        dest="calibrate_threshold",
        help="force threshold calibration",
    )
    parser_prepare.add_argument(
        "--no-calibrate-threshold",
        action="store_false",
        dest="calibrate_threshold",
        help="skip threshold calibration",
    )
    parser_prepare.set_defaults(walk_forward=None, calibrate_threshold=None)
    parser_prepare.add_argument(
        "--online-doctor",
        action="store_true",
        help="include exchange connectivity in final readiness checks",
    )
    parser_prepare.set_defaults(func=resolve_handler("command_prepare"))

    parser_tune = subparsers.add_parser(
        "tune", help="perform a focused walk-forward tune over few risk parameters"
    )
    parser_tune.add_argument("--input", default="data/historical_market.json")
    parser_tune.add_argument("--save-best", action="store_true")
    parser_tune.add_argument("--min-risk", type=float, default=0.002)
    parser_tune.add_argument("--max-risk", type=float, default=0.02)
    parser_tune.add_argument("--steps", type=int, default=5)
    parser_tune.add_argument("--min-leverage", type=float, default=1.0)
    parser_tune.add_argument("--max-leverage", type=float, default=20.0)
    parser_tune.add_argument("--min-threshold", type=float, default=0.52)
    parser_tune.add_argument("--max-threshold", type=float, default=0.88)
    parser_tune.add_argument("--min-take", type=float, default=0.01)
    parser_tune.add_argument("--max-take", type=float, default=0.06)
    parser_tune.add_argument("--min-stop", type=float, default=0.008)
    parser_tune.add_argument("--max-stop", type=float, default=0.04)
    parser_tune.add_argument(
        "--compute-backend", choices=_COMPUTE_BACKEND_CHOICES, default=None
    )
    parser_tune.add_argument(
        "--batch-size",
        type=int,
        default=8192,
        help="mini-batch size for accelerated tuning",
    )
    parser_tune.add_argument(
        "--lookback-days",
        type=int,
        default=None,
        help="use only the most recent N days of candles for tuning",
    )
    parser_tune.add_argument(
        "--from-date",
        default=None,
        help="inclusive candle open lower bound as ISO date, datetime or epoch milliseconds",
    )
    parser_tune.add_argument(
        "--to-date",
        default=None,
        help="inclusive candle open upper bound; an ISO date includes the full UTC day",
    )
    parser_tune.set_defaults(func=resolve_handler("command_tune"))

    parser_backtest = subparsers.add_parser(
        "backtest", help="run backtest against cached data"
    )
    parser_backtest.add_argument("--input", default="data/historical_market.json")
    parser_backtest.add_argument("--model", default="data/model.json")
    parser_backtest.add_argument("--start-cash", type=float, default=1000.0)
    parser_backtest.add_argument(
        "--compute-backend",
        choices=_COMPUTE_BACKEND_CHOICES,
        default=None,
        help="model-scoring backend override; default uses saved runtime compute_backend",
    )
    parser_backtest.add_argument(
        "--score-batch-size",
        type=int,
        default=8192,
        help="batch size for GPU-assisted probability scoring",
    )
    parser_backtest.add_argument(
        "--execution-db",
        default=None,
        help="optional SQLite market-data DB; latest typed top-of-book row becomes symbol-specific fill stress",
    )
    parser_backtest.set_defaults(func=resolve_handler("command_backtest"))

    parser_backtest_chart = subparsers.add_parser(
        "backtest-chart", help="run backtest and save an SVG performance chart"
    )
    parser_backtest_chart.add_argument("--input", default="data/historical_market.json")
    parser_backtest_chart.add_argument("--model", default="data/model.json")
    parser_backtest_chart.add_argument(
        "--output", default="data/backtest_performance.svg"
    )
    parser_backtest_chart.add_argument("--start-cash", type=float, default=1000.0)
    parser_backtest_chart.add_argument(
        "--compute-backend", choices=_COMPUTE_BACKEND_CHOICES, default=None
    )
    parser_backtest_chart.add_argument("--score-batch-size", type=int, default=8192)
    parser_backtest_chart.add_argument(
        "--execution-db",
        default=None,
        help="optional SQLite market-data DB for symbol-specific top-of-book fill stress",
    )
    parser_backtest_chart.set_defaults(func=resolve_handler("command_backtest_chart"))

    parser_evaluate = subparsers.add_parser(
        "evaluate", help="evaluate saved model against cached candles"
    )
    parser_evaluate.add_argument("--input", default="data/historical_market.json")
    parser_evaluate.add_argument("--model", default="data/model.json")
    parser_evaluate.add_argument("--threshold", type=float, default=None)
    parser_evaluate.add_argument("--calibrate-threshold", action="store_true")
    parser_evaluate.set_defaults(func=resolve_handler("command_evaluate"))

    parser_signals = subparsers.add_parser(
        "signals",
        help="fetch and cache free external market signal checks used by live mode",
    )
    parser_signals.add_argument(
        "--model",
        default="data/model.json",
        help="model path used to derive default cache location",
    )
    parser_signals.add_argument(
        "--cache",
        default=None,
        help="signal cache path (default: model-adjacent data/signals)",
    )
    parser_signals.add_argument(
        "--ttl", type=int, default=300, help="cache TTL seconds"
    )
    parser_signals.add_argument(
        "--timeout", type=float, default=3.0, help="per-provider timeout seconds"
    )
    parser_signals.add_argument(
        "--max-adjustment",
        type=float,
        default=0.04,
        help="maximum model score adjustment",
    )
    parser_signals.add_argument(
        "--min-providers",
        type=int,
        default=2,
        help="minimum usable providers for positive boosts",
    )
    parser_signals.add_argument(
        "--compute-backend",
        choices=_COMPUTE_BACKEND_CHOICES,
        default=None,
        help="optional backend for news keyword scoring",
    )
    parser_signals.add_argument(
        "--short-reaction-refresh",
        type=int,
        default=30,
        help="seconds after which cached short-horizon reaction news must refresh",
    )
    parser_signals.add_argument(
        "--news-provider-limit",
        type=int,
        default=None,
        help="maximum RSS/news providers to poll",
    )
    parser_signals.add_argument(
        "--news-items-per-provider",
        type=int,
        default=None,
        help="feed items scored per news provider",
    )
    parser_signals.add_argument(
        "--provider-parallelism",
        type=int,
        default=None,
        help="maximum simultaneous news provider requests",
    )
    parser_signals.add_argument(
        "--provider-jitter",
        type=float,
        default=None,
        help="random per-provider delay ceiling in seconds",
    )
    parser_signals.add_argument(
        "--ollama-news",
        action="store_true",
        default=None,
        help="enable Ollama AI headline evaluation",
    )
    parser_signals.add_argument(
        "--no-ollama-news",
        action="store_false",
        dest="ollama_news",
        help="disable Ollama AI headline evaluation",
    )
    parser_signals.add_argument("--ollama-model", default=None)
    parser_signals.add_argument("--ollama-url", default=None)
    parser_signals.add_argument("--ollama-timeout", type=float, default=None)
    parser_signals.add_argument(
        "--telemetry-db", default=None, help="SQLite raw telemetry DB path"
    )
    parser_signals.add_argument(
        "--source-grade-max-age-hours",
        type=float,
        default=None,
        help="ignore source grades older than this; 0 disables the age cap",
    )
    parser_signals.add_argument(
        "--no-telemetry",
        action="store_true",
        help="do not journal raw provider/model payloads",
    )
    parser_signals.add_argument(
        "--loop",
        action="store_true",
        help="poll repeatedly with jitter instead of one collection",
    )
    parser_signals.add_argument(
        "--iterations",
        type=int,
        default=0,
        help="loop iterations; 0 means until interrupted",
    )
    parser_signals.add_argument(
        "--sleep", type=float, default=None, help="base loop interval seconds"
    )
    parser_signals.add_argument(
        "--jitter",
        type=float,
        default=None,
        help="random loop delay ceiling in seconds",
    )
    parser_signals.add_argument(
        "--refresh", action="store_true", help="ignore cache and fetch every provider"
    )
    parser_signals.add_argument(
        "--json", action="store_true", help="print machine-readable report"
    )
    parser_signals.set_defaults(func=resolve_handler("command_signals"))

    parser_signals_benchmark = subparsers.add_parser(
        "signals-benchmark",
        help="benchmark provider polling limits, parallelism, and optional Ollama latency",
    )
    parser_signals_benchmark.add_argument(
        "--provider-limit", action="append", type=int, default=None
    )
    parser_signals_benchmark.add_argument(
        "--parallelism", action="append", type=int, default=None
    )
    parser_signals_benchmark.add_argument(
        "--iterations",
        type=int,
        default=1,
        help=f"trials per combination; at most {MAX_SIGNAL_BENCHMARK_TRIALS} total trials",
    )
    parser_signals_benchmark.add_argument("--timeout", type=float, default=3.0)
    parser_signals_benchmark.add_argument("--provider-jitter", type=float, default=0.0)
    parser_signals_benchmark.add_argument(
        "--ollama-news", action="store_true", default=None
    )
    parser_signals_benchmark.add_argument(
        "--no-ollama-news", action="store_false", dest="ollama_news"
    )
    parser_signals_benchmark.add_argument("--ollama-model", default=None)
    parser_signals_benchmark.add_argument("--ollama-url", default=None)
    parser_signals_benchmark.add_argument("--ollama-timeout", type=float, default=None)
    parser_signals_benchmark.add_argument(
        "--cache", default="data/signals/benchmark_external_signals.json"
    )
    parser_signals_benchmark.add_argument("--no-telemetry", action="store_true")
    parser_signals_benchmark.add_argument("--json", action="store_true")
    parser_signals_benchmark.set_defaults(
        func=resolve_handler("command_signals_benchmark")
    )

    parser_source_grades = subparsers.add_parser(
        "source-grades",
        help="grade raw signal/news/model sources from telemetry with optional Ollama review",
    )
    parser_source_grades.add_argument(
        "--db", default=None, help="SQLite raw telemetry DB path"
    )
    parser_source_grades.add_argument("--window-hours", type=float, default=None)
    parser_source_grades.add_argument(
        "--ollama", action="store_true", default=None, help="enable Ollama grading"
    )
    parser_source_grades.add_argument(
        "--no-ollama",
        action="store_false",
        dest="ollama",
        help="disable Ollama grading",
    )
    parser_source_grades.add_argument("--ollama-model", default=None)
    parser_source_grades.add_argument("--ollama-url", default=None)
    parser_source_grades.add_argument("--ollama-timeout", type=float, default=None)
    parser_source_grades.add_argument("--json", action="store_true")
    parser_source_grades.set_defaults(func=resolve_handler("command_source_grades"))

    parser_live = subparsers.add_parser(
        "live", help="run a conservative live loop on testnet/demo or paper mode"
    )
    parser_live.add_argument("--model", default="data/model.json")
    parser_live.add_argument("--steps", type=int, default=20)
    parser_live.add_argument("--sleep", type=int, default=5)
    parser_live.add_argument(
        "--leverage",
        type=float,
        default=None,
        help="override leverage for this run (futures only)",
    )
    parser_live.add_argument(
        "--retrain-interval",
        type=int,
        default=0,
        help="retrain model every N steps (0 disables, for adaptive paper/live behavior)",
    )
    parser_live.add_argument(
        "--retrain-window",
        type=int,
        default=300,
        help="number of recent rows used for each live retrain",
    )
    parser_live.add_argument(
        "--retrain-min-rows",
        type=int,
        default=240,
        help="minimum rows required before a retrain is attempted",
    )
    parser_live.add_argument(
        "--compute-backend", choices=_COMPUTE_BACKEND_CHOICES, default=None
    )
    parser_live.add_argument(
        "--batch-size",
        type=int,
        default=8192,
        help="mini-batch size for live retraining",
    )
    parser_live.add_argument(
        "--paper",
        action="store_true",
        help="force paper mode for this run even when runtime.dry_run is false",
    )
    parser_live.add_argument(
        "--live",
        action="store_true",
        help="force authenticated testnet execution even when runtime.dry_run is true",
    )
    parser_live.add_argument(
        "--external-signals",
        action="store_true",
        default=None,
        help="enable cached free external signal adjustment for this run",
    )
    parser_live.add_argument(
        "--no-external-signals",
        action="store_false",
        dest="external_signals",
        help="disable cached free external signal adjustment for this run",
    )
    parser_live.add_argument("--data-dir", help="autonomous state directory")
    parser_live.set_defaults(func=resolve_handler("command_live"))

    parser_status = subparsers.add_parser(
        "status", help="show persisted runtime and strategy config"
    )
    parser_status.add_argument(
        "--compact",
        action="store_true",
        help="print one secret-free operator status line",
    )
    parser_status.add_argument(
        "--data-dir", help="autonomous state directory for compact status"
    )
    parser_status.set_defaults(func=resolve_handler("command_status"))

    parser_compute = subparsers.add_parser(
        "compute", help="show or set the model-training compute backend"
    )
    parser_compute.add_argument(
        "--backend", choices=_COMPUTE_BACKEND_CHOICES, default=None
    )
    parser_compute.set_defaults(func=resolve_handler("command_compute"))

    parser_ai = subparsers.add_parser(
        "ai", help="show or configure local GPU AI acceleration preflight"
    )
    parser_ai.add_argument(
        "--enable",
        action="store_true",
        default=None,
        help="enable AI decision features",
    )
    parser_ai.add_argument(
        "--disable",
        action="store_true",
        default=None,
        help="disable AI decision features",
    )
    parser_ai.add_argument(
        "--provider",
        default=None,
        help="AI provider: auto, local-gpu, ollama, openai-compatible, etc.",
    )
    parser_ai.add_argument(
        "--model", default=None, help="AI model identifier or 'auto'"
    )
    parser_ai.add_argument("--require-gpu", action="store_true", default=None)
    parser_ai.add_argument("--no-require-gpu", action="store_true", default=None)
    parser_ai.add_argument("--min-free-vram-gb", type=float, default=None)
    parser_ai.add_argument("--min-free-ram-gb", type=float, default=None)
    parser_ai.add_argument("--min-model-parameters-b", type=float, default=None)
    parser_ai.add_argument("--allow-paper-fallback", action="store_true", default=None)
    parser_ai.add_argument("--no-paper-fallback", action="store_true", default=None)
    parser_ai.add_argument("--json", action="store_true")
    parser_ai.set_defaults(func=resolve_handler("command_ai"))

    parser_ai_benchmark = subparsers.add_parser(
        "ai-benchmark",
        help="compare local AI models on structured finance-risk review cases",
    )
    parser_ai_benchmark.add_argument(
        "--models",
        default="",
        help="comma-separated Ollama model names; defaults to installed curated candidates",
    )
    parser_ai_benchmark.add_argument("--url", default="http://127.0.0.1:11434")
    parser_ai_benchmark.add_argument("--timeout", type=float, default=20.0)
    parser_ai_benchmark.add_argument("--minimum-score", type=float, default=0.78)
    parser_ai_benchmark.add_argument("--output", default="data/ai_model_benchmark.json")
    parser_ai_benchmark.add_argument(
        "--preregistration",
        default="",
        help="frozen one-shot candidate preregistration JSON",
    )
    parser_ai_benchmark.add_argument(
        "--confirmation-database",
        default="",
        help="terminal Polymarket evidence database required by a preregistration",
    )
    parser_ai_benchmark.add_argument(
        "--confirmation-run-id",
        default="",
        help="complete recorder run required by a preregistration",
    )
    parser_ai_benchmark.add_argument(
        "--confirmation-memory-limit",
        default="4GB",
    )
    parser_ai_benchmark.add_argument(
        "--confirmation-database-threads",
        type=int,
        default=1,
    )
    parser_ai_benchmark.add_argument("--json", action="store_true")
    parser_ai_benchmark.set_defaults(func=resolve_handler("command_ai_benchmark"))

    parser_ai_forecast = subparsers.add_parser(
        "ai-forecast-benchmark",
        help="benchmark a pinned financial foundation forecast on real post-cutoff BTC/ETH/SOL data",
    )
    parser_ai_forecast.add_argument("--database", default="data/market_data.sqlite")
    parser_ai_forecast.add_argument(
        "--model-size", choices=("small", "base"), default="base"
    )
    parser_ai_forecast.add_argument(
        "--backend", choices=_COMPUTE_BACKEND_CHOICES, default="auto"
    )
    parser_ai_forecast.add_argument("--source-cache", default=None)
    parser_ai_forecast.add_argument("--bootstrap-source", action="store_true")
    parser_ai_forecast.add_argument("--repair-source", action="store_true")
    parser_ai_forecast.add_argument("--allow-cpu", action="store_true")
    parser_ai_forecast.add_argument("--start", default="2024-07-01T00:00:00Z")
    parser_ai_forecast.add_argument("--end-exclusive", default="2026-01-01T00:00:00Z")
    parser_ai_forecast.add_argument("--samples-per-symbol", type=int, default=128)
    parser_ai_forecast.add_argument("--lookback-bars", type=int, default=480)
    parser_ai_forecast.add_argument("--prediction-bars", type=int, default=12)
    parser_ai_forecast.add_argument("--batch-size", type=int, default=3)
    parser_ai_forecast.add_argument("--inference-samples", type=int, default=10)
    parser_ai_forecast.add_argument("--temperature", type=float, default=0.6)
    parser_ai_forecast.add_argument("--top-k", type=int, default=0)
    parser_ai_forecast.add_argument("--top-p", type=float, default=0.9)
    parser_ai_forecast.add_argument(
        "--include-volume",
        action="store_true",
        help="include volume/amount despite the upstream crypto evaluation using OHLC only",
    )
    parser_ai_forecast.add_argument("--seed", type=int, default=17)
    parser_ai_forecast.add_argument("--bootstrap-samples", type=int, default=2000)
    parser_ai_forecast.add_argument("--worker-timeout", type=float, default=60.0)
    parser_ai_forecast.add_argument("--max-worker-restarts", type=int, default=5)
    parser_ai_forecast.add_argument("--worker-rotation-batches", type=int, default=20)
    parser_ai_forecast.add_argument(
        "--observations",
        default="data/foundation_ai/kronos_observations.csv",
    )
    parser_ai_forecast.add_argument(
        "--output",
        default="data/foundation_ai/kronos_benchmark.json",
    )
    parser_ai_forecast.add_argument(
        "--chart",
        default="data/foundation_ai/kronos_benchmark.svg",
    )
    parser_ai_forecast.add_argument("--json", action="store_true")
    parser_ai_forecast.set_defaults(
        func=resolve_handler("command_ai_forecast_benchmark")
    )

    parser_ai_review = subparsers.add_parser(
        "ai-review",
        help="run a structured local-AI risk review over a model-lab report",
    )
    parser_ai_review.add_argument(
        "--report", default="data/model_lab/model_lab_report.json"
    )
    parser_ai_review.add_argument("--output", default=None)
    parser_ai_review.add_argument("--model", default=None)
    parser_ai_review.add_argument("--url", default="http://127.0.0.1:11434")
    parser_ai_review.add_argument("--timeout", type=float, default=20.0)
    parser_ai_review.add_argument("--json", action="store_true")
    parser_ai_review.set_defaults(func=resolve_handler("command_ai_review"))

    parser_ai_uplift = subparsers.add_parser(
        "ai-uplift",
        help="measure causal live AI-review uplift against the ML baseline",
    )
    parser_ai_uplift.add_argument(
        "--positions-root",
        default="data/autonomous",
        help="positions store containing bot-owned closed trades",
    )
    parser_ai_uplift.add_argument(
        "--audit",
        default="data/autonomous/ai-entry-reviews.jsonl",
        help="hash-chained live AI shadow-review audit log",
    )
    parser_ai_uplift.add_argument(
        "--market-db",
        required=True,
        help="read-only market database with contiguous one-second trade paths",
    )
    parser_ai_uplift.add_argument(
        "--starting-capital",
        type=float,
        required=True,
        help="capital denominator used for matched daily returns",
    )
    parser_ai_uplift.add_argument("--model", default="qwen3:14b")
    parser_ai_uplift.add_argument(
        "--model-parameters-b",
        type=float,
        default=None,
        help="optional consistency assertion; model identity determines size",
    )
    parser_ai_uplift.add_argument(
        "--output",
        default="data/autonomous/ai-uplift-report.json",
    )
    parser_ai_uplift.add_argument("--json", action="store_true")
    parser_ai_uplift.set_defaults(func=resolve_handler("command_ai_uplift"))

    parser_strategy = subparsers.add_parser(
        "strategy", help="adjust strategy and risk parameters"
    )
    parser_strategy.add_argument(
        "--profile", choices=sorted(_STRATEGY_PROFILES), default="custom"
    )
    parser_strategy.add_argument(
        "--risk-level", choices=["conservative", "regular", "aggressive"], default=None
    )
    parser_strategy.add_argument(
        "--reinvest-profits", action="store_true", default=None
    )
    parser_strategy.add_argument(
        "--no-reinvest-profits", action="store_true", default=None
    )
    parser_strategy.add_argument("--leverage", type=float, default=None)
    parser_strategy.add_argument("--risk", type=float, default=None)
    parser_strategy.add_argument("--max-position", type=float, default=None)
    parser_strategy.add_argument("--stop", type=float, default=None)
    parser_strategy.add_argument("--take", type=float, default=None)
    parser_strategy.add_argument("--cooldown", type=int, default=None)
    parser_strategy.add_argument("--min-position-hold-bars", type=int, default=None)
    parser_strategy.add_argument(
        "--flat-signal-exit-grace-bars", type=int, default=None
    )
    parser_strategy.add_argument("--max-position-hold-bars", type=int, default=None)
    parser_strategy.add_argument("--max-open", type=int, default=None)
    parser_strategy.add_argument("--min-diversified-assets", type=int, default=None)
    parser_strategy.add_argument("--max-asset-allocation", type=float, default=None)
    parser_strategy.add_argument("--max-portfolio-risk", type=float, default=None)
    parser_strategy.add_argument("--min-quote-volume-usdc", type=float, default=None)
    parser_strategy.add_argument("--min-trade-count-24h", type=int, default=None)
    parser_strategy.add_argument("--max-spread-bps", type=float, default=None)
    parser_strategy.add_argument("--min-liquidity-score", type=float, default=None)
    parser_strategy.add_argument("--unpredictability-cooldown", type=int, default=None)
    parser_strategy.add_argument(
        "--max-regime-unpredictability", type=float, default=None
    )
    parser_strategy.add_argument("--max-prediction-entropy", type=float, default=None)
    parser_strategy.add_argument("--min-model-confidence", type=float, default=None)
    parser_strategy.add_argument("--max-trades-per-day", type=int, default=None)
    parser_strategy.add_argument("--signal-threshold", type=float, default=None)
    parser_strategy.add_argument("--max-drawdown", type=float, default=None)
    parser_strategy.add_argument("--max-daily-loss", type=float, default=None)
    parser_strategy.add_argument("--max-session-loss", type=float, default=None)
    parser_strategy.add_argument("--max-consecutive-losses", type=int, default=None)
    parser_strategy.add_argument("--max-network-errors", type=int, default=None)
    parser_strategy.add_argument("--recovery-cooldown-seconds", type=int, default=None)
    parser_strategy.add_argument("--taker-fee-bps", type=float, default=None)
    parser_strategy.add_argument("--slippage-bps", type=float, default=None)
    parser_strategy.add_argument("--label-threshold", type=float, default=None)
    parser_strategy.add_argument("--model-lookback", type=int, default=None)
    parser_strategy.add_argument("--training-epochs", type=int, default=None)
    parser_strategy.add_argument("--confidence-beta", type=float, default=None)
    parser_strategy.add_argument("--feature-window-short", type=int, default=None)
    parser_strategy.add_argument("--feature-window-long", type=int, default=None)
    parser_strategy.add_argument(
        "--set-features",
        default=None,
        help="comma-separated ordered feature list for retraining",
    )
    parser_strategy.add_argument(
        "--enable-feature",
        action="append",
        default=None,
        help="enable a feature by name",
    )
    parser_strategy.add_argument(
        "--disable-feature",
        action="append",
        default=None,
        help="disable a feature by name",
    )
    parser_strategy.add_argument(
        "--external-signals",
        action="store_true",
        default=None,
        help="enable live free external signals",
    )
    parser_strategy.add_argument(
        "--no-external-signals",
        action="store_false",
        dest="external_signals",
        help="disable live free external signals",
    )
    parser_strategy.add_argument(
        "--external-signal-max-adjustment", type=float, default=None
    )
    parser_strategy.add_argument(
        "--external-signal-min-providers", type=int, default=None
    )
    parser_strategy.add_argument("--external-signal-ttl", type=int, default=None)
    parser_strategy.add_argument("--external-signal-timeout", type=float, default=None)
    parser_strategy.add_argument(
        "--external-news-ai", action="store_true", default=None
    )
    parser_strategy.add_argument(
        "--no-external-news-ai", action="store_false", dest="external_news_ai"
    )
    parser_strategy.add_argument("--external-news-ai-model", default=None)
    parser_strategy.add_argument("--external-news-ai-url", default=None)
    parser_strategy.add_argument("--external-news-ai-timeout", type=float, default=None)
    parser_strategy.add_argument(
        "--external-news-provider-limit", type=int, default=None
    )
    parser_strategy.add_argument(
        "--external-provider-parallelism", type=int, default=None
    )
    parser_strategy.add_argument("--external-provider-jitter", type=float, default=None)
    parser_strategy.add_argument("--external-poll-jitter", type=float, default=None)
    parser_strategy.add_argument("--telemetry-db", default=None)
    parser_strategy.add_argument("--no-telemetry", action="store_true", default=None)
    parser_strategy.add_argument("--source-grading", action="store_true", default=None)
    parser_strategy.add_argument(
        "--no-source-grading", action="store_false", dest="source_grading"
    )
    parser_strategy.add_argument("--source-grading-interval", type=int, default=None)
    parser_strategy.add_argument(
        "--source-grading-window-hours", type=int, default=None
    )
    parser_strategy.add_argument(
        "--source-grade-max-age-hours", type=float, default=None
    )
    parser_strategy.set_defaults(func=resolve_handler("command_strategy"))

    parser_shell = subparsers.add_parser(
        "shell", help="launch the fallback-friendly slash-command shell"
    )
    parser_shell.add_argument(
        "--data-dir", help="select the original autonomous profile for shell controls"
    )
    parser_shell.set_defaults(func=resolve_handler("command_shell"))

    parser_objectives = subparsers.add_parser(
        "objectives", help="list registered training objectives"
    )
    parser_objectives.set_defaults(func=resolve_handler("command_objectives"))

    parser_model_blueprint = subparsers.add_parser(
        "model-blueprint",
        help="show the research-backed model and training roadmap",
    )
    parser_model_blueprint.add_argument(
        "--risk-level",
        choices=[
            "conservative",
            "regular",
            "aggressive",
            "default",
            "balanced",
            "risky",
        ],
        default=None,
        help="filter the roadmap to one risk level",
    )
    parser_model_blueprint.add_argument(
        "--implemented-only",
        action="store_true",
        help="hide research-only, blocked, and sandbox model families",
    )
    parser_model_blueprint.add_argument("--json", action="store_true")
    parser_model_blueprint.set_defaults(func=resolve_handler("command_model_blueprint"))

    parser_train_suite = subparsers.add_parser(
        "train-suite",
        help="train one advanced model per objective (Conservative/Regular/Aggressive)",
    )
    parser_train_suite.add_argument("--input", default="data/historical_market.json")
    parser_train_suite.add_argument("--output-dir", default="data")
    parser_train_suite.add_argument(
        "--symbol",
        default=None,
        help="explicit asset identity for durable terminal governance; omission is research-only",
    )
    parser_train_suite.add_argument("--starting-cash", type=float, default=1000.0)
    parser_train_suite.add_argument(
        "--objective",
        action="append",
        default=None,
        help="restrict suite to named objective(s); repeat to list multiple.",
    )
    parser_train_suite.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="parallel candidate workers; defaults to available CPU cores",
    )
    parser_train_suite.add_argument(
        "--compute-backend",
        choices=_COMPUTE_BACKEND_CHOICES,
        default=None,
        help="training backend override; GPU backends run candidates sequentially to protect VRAM",
    )
    parser_train_suite.add_argument(
        "--batch-size", type=int, default=8192, help="mini-batch size for GPU training"
    )
    parser_train_suite.add_argument(
        "--max-candidates",
        type=int,
        default=None,
        help="smoke/research cap per objective; default evaluates the full grid",
    )
    parser_train_suite.set_defaults(func=resolve_handler("command_train_suite"))

    parser_model_lab = subparsers.add_parser(
        "model-lab",
        help="rank liquid symbols and run profitability-gated model optimization across risk objectives",
    )
    parser_model_lab.add_argument("--output-dir", default="data/model_lab")
    parser_model_lab.add_argument("--starting-cash", type=float, default=1000.0)
    parser_model_lab.add_argument(
        "--objective",
        action="append",
        default=None,
        help="objective/risk level to run; repeatable",
    )
    parser_model_lab.add_argument("--max-symbols", type=int, default=6)
    parser_model_lab.add_argument("--max-scan", type=int, default=250)
    parser_model_lab.add_argument(
        "--limit",
        type=int,
        default=1000,
        help="closed candles per symbol, or the requested page size with --full-history",
    )
    parser_model_lab.add_argument(
        "--quote-asset",
        default=None,
        help="override runtime quote asset for this lab run",
    )
    parser_model_lab.add_argument(
        "--interval", default=None, help="override runtime interval for this lab run"
    )
    parser_model_lab.add_argument(
        "--full-history",
        action="store_true",
        help="page klines backward for each selected symbol until no older closed candles are returned",
    )
    parser_model_lab.add_argument(
        "--market-db",
        default=None,
        help="SQLite market-data database to train from instead of exchange API klines",
    )
    parser_model_lab.add_argument(
        "--require-db-data",
        action="store_true",
        help="force model-lab to train from SQLite market data; defaults to data/market_data.sqlite when --market-db is omitted",
    )
    parser_model_lab.add_argument(
        "--market",
        choices=["spot", "futures"],
        default=None,
        help="override runtime market type for this lab run",
    )
    parser_model_lab.add_argument(
        "--compute-backend", choices=_COMPUTE_BACKEND_CHOICES, default=None
    )
    parser_model_lab.add_argument("--batch-size", type=int, default=8192)
    parser_model_lab.add_argument("--score-batch-size", type=int, default=None)
    parser_model_lab.add_argument(
        "--max-candidates",
        type=int,
        default=None,
        help="smoke/research cap per objective; default evaluates the full grid",
    )
    parser_model_lab.add_argument(
        "--learning-feedback",
        default=None,
        help=(
            "optional learning_feedback.json artifact; default uses "
            "data/autonomous/learning_feedback.json when present"
        ),
    )
    parser_model_lab.set_defaults(func=resolve_handler("command_model_lab"))

    parser_backtest_panel = subparsers.add_parser(
        "backtest-panel",
        help="run a user-parameterized backtest and save a tagged report",
    )
    parser_backtest_panel.add_argument("--interval", required=True)
    parser_backtest_panel.add_argument(
        "--market", default=None, help="override runtime market type"
    )
    parser_backtest_panel.add_argument(
        "--from-date",
        default=None,
        help="inclusive candle close lower bound as ISO date, datetime or epoch milliseconds",
    )
    parser_backtest_panel.add_argument(
        "--to-date",
        default=None,
        help="inclusive candle close upper bound; an ISO date includes the full UTC day",
    )
    parser_backtest_panel.add_argument("--input", default="data/historical_market.json")
    parser_backtest_panel.add_argument("--model", default=None)
    parser_backtest_panel.add_argument("--objective", default=None)
    parser_backtest_panel.add_argument("--tag", default="")
    parser_backtest_panel.add_argument("--notes", default="")
    parser_backtest_panel.add_argument("--starting-cash", type=float, default=1000.0)
    parser_backtest_panel.add_argument(
        "--compute-backend",
        choices=_COMPUTE_BACKEND_CHOICES,
        default=None,
        help="feature/scoring backend override; default uses saved runtime compute_backend",
    )
    parser_backtest_panel.add_argument(
        "--execution-db",
        default=None,
        help="optional SQLite market-data DB for symbol-specific top-of-book fill stress",
    )
    parser_backtest_panel.set_defaults(func=resolve_handler("command_backtest_panel"))

    parser_autonomous = subparsers.add_parser(
        "autonomous",
        help="control the autonomous non-mainnet loop (start/pause/resume/stop/status)",
    )
    parser_autonomous.add_argument(
        "action",
        choices=["start", "pause", "resume", "stop", "status"],
        help="autonomous action to perform",
    )
    parser_autonomous.add_argument(
        "--data-dir",
        help="autonomous state directory (default: data/autonomous)",
    )
    parser_autonomous.add_argument("--objective", default="conservative")
    parser_autonomous.add_argument(
        "--model",
        default="data/model.json",
        help="model artifact used for autonomous decisions",
    )
    parser_autonomous.add_argument(
        "--ai-review",
        default="data/model_lab/ai_risk_review.json",
        help="hash-bound AI review artifact required when AI is active",
    )
    parser_autonomous.add_argument(
        "--ai-url",
        default="http://127.0.0.1:11434",
        help="local Ollama endpoint used to revalidate AI model provenance",
    )
    parser_autonomous.add_argument(
        "--ai-timeout",
        type=float,
        default=10.0,
        help="seconds allowed for AI capability and provenance checks",
    )
    parser_autonomous.add_argument(
        "--poll-seconds",
        type=float,
        default=30.0,
        help="seconds between autonomous iterations",
    )
    parser_autonomous.add_argument(
        "--iterations",
        type=int,
        default=None,
        help="stop after N iterations; default runs until stopped",
    )
    parser_autonomous.add_argument(
        "--heartbeat-every",
        type=int,
        default=1,
        help="write heartbeat every N iterations",
    )
    parser_autonomous.add_argument(
        "--starting-cash",
        type=float,
        default=1000.0,
        help="reference cash for local autonomous risk stats",
    )
    parser_autonomous.add_argument(
        "--paper",
        action="store_true",
        default=False,
        help="force autonomous paper mode",
    )
    parser_autonomous.add_argument(
        "--live",
        action="store_true",
        default=False,
        help="force authenticated non-mainnet autonomous mode",
    )
    parser_autonomous.set_defaults(func=resolve_handler("command_autonomous"))

    parser_positions = subparsers.add_parser(
        "positions",
        help="list autonomous open positions and P&L stats",
    )
    parser_positions.add_argument(
        "--stats", action="store_true", help="also print realized + unrealized stats"
    )
    parser_positions.add_argument(
        "--learning",
        action="store_true",
        help="also print bounded post-trade learning feedback",
    )
    parser_positions.add_argument(
        "--paper-recovery",
        choices=["spot", "futures"],
        help="inspect retained paper close evidence as JSON",
    )
    parser_positions.add_argument("--data-dir", help="autonomous state directory")
    parser_positions.set_defaults(func=resolve_handler("command_positions"))

    paper_recovery = subparsers.add_parser(
        "recover-paper-close",
        help="apply one reviewed retained Binance paper close to its local position pair",
    )
    paper_recovery.add_argument("--apply", action="store_true", required=True)
    paper_recovery.add_argument("--data-dir", required=True)
    paper_recovery.add_argument("--market", choices=["spot", "futures"], required=True)
    paper_recovery.add_argument("--close-intent-id", required=True)
    paper_recovery.add_argument("--expected-position-pair-sha256", required=True)
    paper_recovery.add_argument("--expected-event-sha256", required=True)
    paper_recovery.set_defaults(func=resolve_handler("command_recover_paper_close"))

    parser_close = subparsers.add_parser(
        "close",
        help="refuse unsafe ledger-only closure and direct users to autonomous stop",
    )
    parser_close.add_argument("position_id", help="position id or 'all'")
    parser_close.add_argument("--data-dir", help="autonomous state directory")
    parser_close.set_defaults(func=resolve_handler("command_close"))

    return parser
