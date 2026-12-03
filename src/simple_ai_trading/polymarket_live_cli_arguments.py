"""Installed argument contract for the independent Polymarket boundary."""

from __future__ import annotations

import argparse
from decimal import Decimal
from pathlib import Path

from .polymarket_live_activation import DEFAULT_POLYMARKET_LIVE_ACTIVATION


DEFAULT_POLYMARKET_LIVE_LEDGER = Path("data/polymarket/live-ownership.sqlite3")
_ACTIONS = (
    "status",
    "inspect-control",
    "enroll-control",
    "recover-control-enrollment",
    "preflight",
    "reconcile",
    "supervise",
    "prepare-autonomous",
    "autonomous",
    "pause",
    "resume",
    "cancel-owned",
    "stop",
    "recover-redemptions",
    "redeem",
)
POLYMARKET_LIVE_RISK_LIMITS = {
    "conservative": (Decimal("10"), Decimal("20"), Decimal("10"), 1),
    "regular": (Decimal("25"), Decimal("50"), Decimal("50"), 2),
    "aggressive": (Decimal("50"), Decimal("100"), Decimal("100"), 3),
}


def register_polymarket_live_command(
    subparsers: argparse._SubParsersAction,  # noqa: SLF001 - argparse has no public type
) -> None:
    """Register Polymarket arguments without constructing a venue client.

    Args:
        subparsers: The installed CLI's command registry.
    """
    parser = subparsers.add_parser(
        "polymarket-live",
        help="operate the independent BTC Polymarket live safety boundary",
        description=(
            "Inspect or supervise the independent BTC Polymarket CLOB V2 boundary. "
            "It never shares Binance orders, balances, positions, or risk state. "
            "Autonomous opening remains blocked unless an unexpired, hash-bound "
            "promotion and exact authenticated lifecycle qualification both pass."
        ),
    )
    parser.add_argument("--action", choices=_ACTIONS, default="status")
    parser.add_argument(
        "--ledger",
        default=DEFAULT_POLYMARKET_LIVE_LEDGER.as_posix(),
        help="durable hash-bound Polymarket ownership ledger",
    )
    parser.add_argument(
        "--risk-level",
        choices=tuple(POLYMARKET_LIVE_RISK_LIMITS),
        default="conservative",
        help="hard Polymarket execution ceiling profile; conservative is default",
    )
    parser.add_argument(
        "--runtime-enrollment",
        default=None,
        help="independent non-secret runtime storage enrollment file",
    )
    parser.add_argument(
        "--expected-control-record-sha256",
        default=None,
        help="exact inspected control record digest for explicit adoption or enrollment recovery",
    )
    parser.add_argument(
        "--expected-control-store-id",
        default=None,
        help="exact prepared store ID for interrupted enrollment recovery",
    )
    parser.add_argument(
        "--duration-seconds",
        type=float,
        default=0.0,
        help="supervision duration; zero runs until interrupted",
    )
    parser.add_argument(
        "--reconciliation-seconds",
        type=float,
        default=5.0,
        help="authenticated reconciliation interval",
    )
    parser.add_argument(
        "--stop-timeout-seconds",
        type=float,
        default=30.0,
        help="bounded time for exact owned-order cancellation and position close",
    )
    parser.add_argument(
        "--condition-id",
        default=None,
        help="optional exact condition ID for one redemption",
    )
    parser.add_argument(
        "--confirm-redemption",
        action="store_true",
        help="confirm one settlement transaction after a fresh read-only preflight",
    )
    parser.add_argument(
        "--automatic-redemption",
        action="store_true",
        help="allow supervision to redeem proven resolved inventory one condition at a time",
    )
    parser.add_argument(
        "--activation",
        default=None,
        help="portable hash-bound activation bundle used by autonomous mode",
    )
    parser.add_argument(
        "--activation-output",
        default=DEFAULT_POLYMARKET_LIVE_ACTIVATION.as_posix(),
        help="non-secret activation bundle written by prepare-autonomous",
    )
    parser.add_argument(
        "--replace-activation",
        action="store_true",
        help="explicitly replace an existing activation bundle after revalidation",
    )
    parser.add_argument(
        "--promotion",
        default=None,
        help="hash-bound live-promotion JSON required by autonomous mode",
    )
    parser.add_argument(
        "--evidence-root",
        default=None,
        help="root containing the exact promotion-bound evidence files",
    )
    parser.add_argument(
        "--lifecycle-qualification",
        default=None,
        help=(
            "canonical authenticated lifecycle qualification required by "
            "autonomous mode"
        ),
    )
    parser.add_argument(
        "--lifecycle-qualification-sha256",
        default=None,
        help="exact file SHA-256 of the authenticated lifecycle qualification",
    )
    parser.add_argument(
        "--round16-contract",
        default=(
            "docs/model-research/polymarket/"
            "round-016-btc-15m-horizon-comparison-v2.json"
        ),
        help="frozen contract required only by a fifteen-minute promotion",
    )
    parser.add_argument(
        "--pretest-envelope-sha256",
        default=None,
        help="fifteen-minute-only promoted pretest-envelope SHA-256 pin",
    )
    parser.add_argument(
        "--evaluation-envelope-sha256",
        default=None,
        help="fifteen-minute-only promoted evaluation-envelope SHA-256 pin",
    )
    parser.add_argument(
        "--requested-quantity",
        type=Decimal,
        default="5",
        help="maximum requested outcome-token quantity before deterministic risk gates",
    )
    parser.add_argument(
        "--risk-capital-quote",
        type=Decimal,
        default=None,
        help=(
            "explicit dedicated-wallet capital basis required by autonomous "
            "daily-loss and drawdown gates"
        ),
    )
    parser.add_argument("--json", action="store_true")
    parser.set_defaults(func=_dispatch_polymarket_live)


def _dispatch_polymarket_live(args: argparse.Namespace) -> int:
    from .polymarket_live_local_cli import (
        POLYMARKET_LOCAL_ACTIONS,
        command_polymarket_local,
    )

    if args.action in POLYMARKET_LOCAL_ACTIONS:
        return command_polymarket_local(args)

    from .polymarket_live_cli import command_polymarket_live

    return command_polymarket_live(args)
