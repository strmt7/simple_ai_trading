"""Command registration for the Round 21 research and shadow paths."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from decimal import Decimal

from .compute import SUPPORTED_COMPUTE_BACKENDS


def register_round21_parsers(
    resolve_handler: Callable[[str], Callable[[argparse.Namespace], object]],
    subparsers: argparse._SubParsersAction,  # noqa: SLF001 - argparse has no public type
) -> None:
    terminal = subparsers.add_parser(
        "polymarket-round21-terminal",
        help="seal the completed Round 21 transport evidence",
        description=(
            "After the independent Polymarket capture reaches its scheduled end, "
            "bind every completed, degraded, interrupted, and failed segment into "
            "one hash-valid terminal transport manifest. This command opens no "
            "capture database, outcome, model, credential, account, or order."
        ),
    )
    terminal.add_argument(
        "--campaign-plan",
        required=True,
        help="frozen Round 20/21 continuous-campaign plan JSON",
    )
    terminal.add_argument(
        "--state-root",
        required=True,
        help="terminal campaign state directory containing segment evidence",
    )
    terminal.add_argument(
        "--output",
        required=True,
        help="new or replaceable terminal transport manifest JSON path",
    )
    terminal.add_argument(
        "--repository",
        default=".",
        help="repository root containing the frozen Round 21 design",
    )
    terminal.add_argument(
        "--observed-at-ms",
        type=int,
        default=None,
        help="optional fixed terminal timestamp for reproducible controlled runs",
    )
    terminal.add_argument(
        "--json",
        action="store_true",
        help="emit the complete canonical terminal transport manifest",
    )
    terminal.set_defaults(func=resolve_handler("command_polymarket_round21_terminal"))

    sidecar_terminal = subparsers.add_parser(
        "polymarket-round21-sidecar-terminal",
        help="seal the independent public Binance predictor evidence",
        description=(
            "After the independent public Binance sidecar reaches its scheduled "
            "end, bind every segment result into a terminal manifest. This "
            "command opens no capture payload, outcome, model, credential, "
            "account, Polymarket execution state, or order."
        ),
    )
    sidecar_terminal.add_argument(
        "--campaign-plan",
        required=True,
        help="frozen Round 21 Binance-sidecar campaign plan JSON",
    )
    sidecar_terminal.add_argument(
        "--state-root",
        required=True,
        help="terminal sidecar state directory containing segment evidence",
    )
    sidecar_terminal.add_argument(
        "--output",
        required=True,
        help="new or replaceable sidecar terminal manifest JSON path",
    )
    sidecar_terminal.add_argument(
        "--observed-at-ms",
        type=int,
        default=None,
        help="optional fixed terminal timestamp for reproducible controlled runs",
    )
    sidecar_terminal.add_argument(
        "--json",
        action="store_true",
        help="emit the complete canonical sidecar terminal manifest",
    )
    sidecar_terminal.set_defaults(
        func=resolve_handler("command_polymarket_round21_sidecar_terminal")
    )

    parser = subparsers.add_parser(
        "polymarket-round21-corpus",
        help="publish the terminal target-blind Round 21 core corpus",
        description=(
            "After the independent Polymarket capture is terminal, reconcile its "
            "exact receipts and atomically publish physically separate development "
            "and sealed-test core feature stores. This command reads no outcomes, "
            "models, Binance data, credentials, accounts, or orders."
        ),
    )
    parser.add_argument(
        "--source-database",
        required=True,
        help="closed Polymarket Round 21 evidence DuckDB",
    )
    parser.add_argument(
        "--terminal-transport-manifest",
        required=True,
        help="hash-valid terminal Round 21 transport manifest JSON",
    )
    parser.add_argument(
        "--publication-directory",
        required=True,
        help="new directory for one atomic development/sealed-test publication",
    )
    parser.add_argument(
        "--repository",
        default=".",
        help="repository root containing the frozen Round 21 design",
    )
    parser.add_argument(
        "--observed-at-ms",
        type=int,
        default=None,
        help="optional fixed audit timestamp for reproducible controlled runs",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="emit the complete canonical publication manifest",
    )
    parser.set_defaults(func=resolve_handler("command_polymarket_round21_corpus"))

    basis_ablation = subparsers.add_parser(
        "polymarket-round21-ablate-basis",
        help="gate the Round 21 market-prior probability basis",
        description=(
            "Run the preregistered paired six-fit screen on audited Polymarket "
            "development rows before any full model fit. Both log-loss and Brier "
            "improvement intervals must clear zero. This opens no Binance account, "
            "credential, position, order, sealed target, or execution authority."
        ),
    )
    basis_ablation.add_argument(
        "--source-database",
        required=True,
        help="closed Polymarket evidence DuckDB containing official resolutions",
    )
    basis_ablation.add_argument(
        "--terminal-transport-manifest",
        required=True,
        help="exact terminal transport manifest used for corpus publication",
    )
    basis_ablation.add_argument(
        "--publication-directory",
        required=True,
        help="validated Round 21 core corpus publication",
    )
    basis_ablation.add_argument(
        "--repository",
        default=".",
        help="repository root containing the preregistered ablation design",
    )
    basis_ablation.add_argument(
        "--output",
        required=True,
        help="new immutable probability-basis ablation result JSON path",
    )
    basis_ablation.add_argument(
        "--json",
        action="store_true",
        help="emit the compact source-bound operator result",
    )
    basis_ablation.set_defaults(
        func=resolve_handler("command_polymarket_round21_ablate_basis")
    )

    fit_core = subparsers.add_parser(
        "polymarket-round21-fit-core",
        help="fit the frozen Round 21 core development baseline",
        description=(
            "Load one audited terminal publication, attach independently "
            "cross-checked official outcomes, and fit the frozen core baseline "
            "across train, calibration, and selection roles. This is not the "
            "optional Binance-layer comparison or a trading-authority decision."
        ),
    )
    fit_core.add_argument(
        "--source-database",
        required=True,
        help="closed Polymarket evidence DuckDB containing official resolutions",
    )
    fit_core.add_argument(
        "--terminal-transport-manifest",
        required=True,
        help="exact terminal transport manifest used for corpus publication",
    )
    fit_core.add_argument(
        "--publication-directory",
        required=True,
        help="validated Round 21 development/sealed-test corpus publication",
    )
    fit_core.add_argument(
        "--basis-ablation-result",
        required=True,
        help="accepted source-bound probability-basis ablation result",
    )
    fit_core.add_argument(
        "--output",
        required=True,
        help="atomic core-baseline model artifact JSON path",
    )
    fit_core.add_argument(
        "--compute-backend",
        choices=SUPPORTED_COMPUTE_BACKENDS,
        default="auto",
        help="host-neutral training backend; explicit accelerators fail if unavailable",
    )
    fit_core.add_argument(
        "--json",
        action="store_true",
        help="emit the compact source-bound operator result",
    )
    fit_core.set_defaults(func=resolve_handler("command_polymarket_round21_fit_core"))

    fit_matched = subparsers.add_parser(
        "polymarket-round21-fit-matched",
        help="fit the matched core and optional predictor candidates",
        description=(
            "Replay the independent public Binance sidecar once at exact "
            "Polymarket decision times, attach the same official outcomes and "
            "frozen roles, and fit the core plus optional predictor candidates. "
            "This is predictive development evidence, not profitability or "
            "trading authority."
        ),
    )
    fit_matched.add_argument(
        "--source-database",
        required=True,
        help="closed Polymarket evidence DuckDB containing official resolutions",
    )
    fit_matched.add_argument(
        "--terminal-transport-manifest",
        required=True,
        help="exact Polymarket terminal manifest used for corpus publication",
    )
    fit_matched.add_argument(
        "--publication-directory",
        required=True,
        help="validated Round 21 core corpus publication",
    )
    fit_matched.add_argument(
        "--sidecar-database",
        required=True,
        help="closed WAL-free public Binance sidecar DuckDB",
    )
    fit_matched.add_argument(
        "--sidecar-terminal-manifest",
        required=True,
        help="exact independent Binance sidecar terminal manifest",
    )
    fit_matched.add_argument(
        "--basis-ablation-result",
        required=True,
        help="accepted source-bound probability-basis ablation result",
    )
    fit_matched.add_argument(
        "--output",
        required=True,
        help="new matched development model artifact JSON path",
    )
    fit_matched.add_argument(
        "--compute-backend",
        choices=SUPPORTED_COMPUTE_BACKENDS,
        default="auto",
        help="host-neutral training backend; explicit accelerators fail if unavailable",
    )
    fit_matched.add_argument(
        "--json",
        action="store_true",
        help="emit the compact source-bound operator result",
    )
    fit_matched.set_defaults(
        func=resolve_handler("command_polymarket_round21_fit_matched")
    )

    economics = subparsers.add_parser(
        "polymarket-round21-evaluate-development",
        help="replay all 81 development economic ledgers once",
        description=(
            "Rebuild exact Polymarket books from the terminal receipt audit and "
            "stream the frozen development population through every captured "
            "fee, latency, depth, adverse-price, and risk-profile scenario. "
            "Binance remains an optional public predictor only. This command "
            "has no credential, account, order, paper, or live authority."
        ),
    )
    economics.add_argument("--source-database", required=True)
    economics.add_argument("--terminal-transport-manifest", required=True)
    economics.add_argument("--publication-directory", required=True)
    economics.add_argument("--model-artifact", required=True)
    economics.add_argument(
        "--selected-layer",
        choices=("core", "core_spot", "core_spot_usdm"),
        default="core",
    )
    economics.add_argument(
        "--sidecar-database",
        default=None,
        help="closed public Binance sidecar DuckDB required by matched artifacts",
    )
    economics.add_argument(
        "--sidecar-terminal-manifest",
        default=None,
        help="independent sidecar terminal manifest required by matched artifacts",
    )
    economics.add_argument("--initial-capital-quote", type=Decimal, default="10000")
    economics.add_argument("--minimum-edge-per-share", type=Decimal, default="0.02")
    economics.add_argument("--builder-taker-fee-bps", type=Decimal, default="0")
    economics.add_argument(
        "--output",
        required=True,
        help="new compact hash-bound development economic report JSON",
    )
    economics.add_argument("--json", action="store_true")
    economics.set_defaults(
        func=resolve_handler("command_polymarket_round21_evaluate_development")
    )

    ai_development = subparsers.add_parser(
        "polymarket-round21-ai-development",
        help="benchmark and ablate the finite Round 21 local-AI candidates",
        description=(
            "Build one immutable historical AI case per development condition, "
            "benchmark the three preregistered local models, replay all candidates "
            "through the same 81 after-cost ledgers in one second source pass, and "
            "nominate at most one sealed-test challenger. This independent "
            "Polymarket workflow uses no Binance account or execution state and "
            "grants no paper or live authority."
        ),
    )
    ai_development.add_argument("--source-database", required=True)
    ai_development.add_argument("--terminal-transport-manifest", required=True)
    ai_development.add_argument("--publication-directory", required=True)
    ai_development.add_argument("--model-artifact", required=True)
    ai_development.add_argument(
        "--selected-layer",
        choices=("core", "core_spot", "core_spot_usdm"),
        default="core",
    )
    ai_development.add_argument("--sidecar-database", default=None)
    ai_development.add_argument("--sidecar-terminal-manifest", default=None)
    ai_development.add_argument(
        "--risk-benchmark-evidence",
        required=True,
        help="immutable local-AI adversarial risk benchmark file",
    )
    ai_development.add_argument(
        "--qwen3-5-9b-digest",
        required=True,
        help="expected exact Ollama manifest digest for qwen3.5:9b",
    )
    ai_development.add_argument(
        "--fin-r1-8b-digest",
        required=True,
        help="expected exact Ollama manifest digest for fin-r1:8b",
    )
    ai_development.add_argument(
        "--fino1-8b-digest",
        required=True,
        help="expected exact Ollama manifest digest for fino1:8b",
    )
    ai_development.add_argument(
        "--ai-cache-database",
        required=True,
        help="separate resumable AI-response cache; never the source database",
    )
    ai_development.add_argument(
        "--ollama-url",
        default="http://127.0.0.1:11434",
        help="loopback Ollama endpoint",
    )
    ai_development.add_argument("--ai-timeout-seconds", type=float, default=30.0)
    ai_development.add_argument(
        "--ai-minimum-confidence",
        type=float,
        default=0.65,
    )
    ai_development.add_argument(
        "--ai-maximum-latency-seconds",
        type=float,
        default=15.0,
    )
    ai_development.add_argument(
        "--initial-capital-quote",
        type=Decimal,
        default="10000",
    )
    ai_development.add_argument(
        "--minimum-edge-per-share",
        type=Decimal,
        default="0.02",
    )
    ai_development.add_argument(
        "--builder-taker-fee-bps",
        type=Decimal,
        default="0",
    )
    ai_development.add_argument(
        "--output",
        required=True,
        help="new hash-bound development AI program report JSON",
    )
    ai_development.add_argument(
        "--acknowledge-one-use-test-access",
        action="store_true",
        help="consume the frozen sealed test exactly once after development completes",
    )
    ai_development.add_argument(
        "--repository",
        default=".",
        help="clean repository root bound into the optional pretest seal",
    )
    ai_development.add_argument("--one-use-store", default=None)
    ai_development.add_argument("--pretest-output", default=None)
    ai_development.add_argument("--claim-output", default=None)
    ai_development.add_argument("--sealed-output", default=None)
    ai_development.add_argument(
        "--json",
        action="store_true",
        help="emit a compact completion summary",
    )
    ai_development.set_defaults(
        func=resolve_handler("command_polymarket_round21_ai_development")
    )

    recovery = subparsers.add_parser(
        "polymarket-round21-recover-sealed",
        help="recover a completed Round 21 sealed bundle",
        description=(
            "Export the complete validated sealed result retained in a completed "
            "one-use ledger. This recovery path does not reopen test access, "
            "rerun a model, access an account, or grant trading authority."
        ),
    )
    recovery.add_argument(
        "--one-use-store",
        required=True,
        help="completed durable Round 21 one-use SQLite ledger",
    )
    recovery.add_argument(
        "--output",
        required=True,
        help="new sealed-result bundle JSON path",
    )
    recovery.add_argument("--json", action="store_true")
    recovery.set_defaults(
        func=resolve_handler("command_polymarket_round21_recover_sealed")
    )

    shadow = subparsers.add_parser(
        "polymarket-round21-shadow",
        help="run or audit the no-order BTC five-minute Round 21 shadow",
        description=(
            "Run target-free BTC five-minute scoring from exact accepted model and "
            "sealed-evaluation files, or audit a terminal shadow ledger. This "
            "workflow has no credentials, account, promotion, or order authority."
        ),
    )
    shadow.add_argument("--action", choices=("run", "audit"), default="audit")
    shadow.add_argument(
        "--shadow-database",
        required=True,
        help="dedicated append-only Round 21 shadow SQLite database",
    )
    shadow.add_argument(
        "--run-id",
        default=None,
        help=(
            "exact 32-hex run ID; optional for a new run and for audit only "
            "when the database contains exactly one verified run"
        ),
    )
    shadow.add_argument(
        "--model-artifact",
        default=None,
        help="accepted Round 21 development artifact required for run",
    )
    shadow.add_argument(
        "--model-file-sha256",
        default=None,
        help="expected exact model-file SHA-256 required for run",
    )
    shadow.add_argument(
        "--evaluation-report",
        default=None,
        help="accepted sealed Round 21 evaluation bundle required for run",
    )
    shadow.add_argument(
        "--evaluation-file-sha256",
        default=None,
        help="expected exact evaluation-file SHA-256 required for run",
    )
    shadow.add_argument(
        "--duration-seconds",
        type=float,
        default=3_600.0,
        help="fixed prospective run duration in [5, 2592000] seconds",
    )
    shadow.add_argument(
        "--discovery-seconds",
        type=float,
        default=1.0,
        help="public Gamma discovery interval in [0.25, 30] seconds",
    )
    shadow.add_argument(
        "--poll-seconds",
        type=float,
        default=0.05,
        help="in-memory score polling interval in [0.01, 0.25] seconds",
    )
    shadow.add_argument(
        "--queue-capacity",
        type=int,
        default=20_000,
        help="bounded public-feed queue capacity in [1000, 100000]",
    )
    shadow.add_argument("--json", action="store_true")
    shadow.set_defaults(func=resolve_handler("command_polymarket_round21_shadow"))
