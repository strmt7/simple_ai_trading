"""Register the Polymarket research and paper command arguments."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence


def register_polymarket_parsers(
    subparsers: argparse._SubParsersAction,
    handlers: Mapping[str, Callable[[argparse.Namespace], int]],
    *,
    compute_backends: Sequence[str],
    segmented_gaps_help: str,
) -> None:
    parser_polymarket_record = subparsers.add_parser(
        "polymarket-record",
        help="record prospective BTC/ETH/SOL 5-minute public evidence for paper trading",
        description=(
            "Record public Polymarket CLOB/RTDS and direct Binance streams into a "
            "single audit-ready DuckDB database. This command never authenticates or "
            "places an order."
        ),
    )
    parser_polymarket_record.add_argument(
        "--database", default="data/polymarket-paper.duckdb"
    )
    parser_polymarket_record.add_argument("--duration-seconds", type=int, default=300)
    parser_polymarket_record.add_argument(
        "--discovery-interval-seconds", type=int, default=60
    )
    parser_polymarket_record.add_argument("--queue-capacity", type=int, default=500_000)
    parser_polymarket_record.add_argument("--memory-limit", default="4GB")
    parser_polymarket_record.add_argument("--database-threads", type=int, default=2)
    parser_polymarket_record.add_argument(
        "--progress-interval-seconds",
        type=int,
        default=30,
        help="bounded capture and integrity-audit progress cadence",
    )
    parser_polymarket_record.add_argument(
        "--progress-path",
        default=None,
        help="optional atomic JSON sidecar for CLI/app progress",
    )
    parser_polymarket_record_contract = (
        parser_polymarket_record.add_mutually_exclusive_group()
    )
    parser_polymarket_record_contract.add_argument(
        "--round12-contract",
        default=None,
        metavar="PATH",
        help=(
            "require a clean committed Round 12 preregistration manifest before "
            "the first captured message"
        ),
    )
    parser_polymarket_record_contract.add_argument(
        "--round13-contract",
        default=None,
        metavar="PATH",
        help=(
            "require the clean committed sealed Round 13 capture manifest before "
            "the first public message"
        ),
    )
    parser_polymarket_record.add_argument("--json", action="store_true")
    parser_polymarket_record.set_defaults(func=handlers["polymarket-record"])

    parser_polymarket_resolve = subparsers.add_parser(
        "polymarket-resolve",
        help="finalize BTC/ETH/SOL 5-minute paper labels from official public sources",
        description=(
            "Persist an outcome only after the official CLOB and Gamma APIs are both "
            "terminal and agree exactly. This command never authenticates or places "
            "an order."
        ),
    )
    parser_polymarket_resolve.add_argument(
        "--database", default="data/polymarket-paper.duckdb"
    )
    parser_polymarket_resolve.add_argument("--run-id", default=None)
    parser_polymarket_resolve.add_argument("--wait-seconds", type=int, default=0)
    parser_polymarket_resolve.add_argument(
        "--poll-interval-seconds", type=int, default=15
    )
    parser_polymarket_resolve.add_argument("--memory-limit", default="1GB")
    parser_polymarket_resolve.add_argument("--database-threads", type=int, default=2)
    parser_polymarket_resolve.add_argument("--json", action="store_true")
    parser_polymarket_resolve.set_defaults(func=handlers["polymarket-resolve"])

    parser_polymarket_features = subparsers.add_parser(
        "polymarket-features",
        help="build leakage-safe BTC/ETH/SOL 5-minute model features",
        description=(
            "Build and materialize hash-bound decision-time features from one "
            "validated prospective Polymarket recorder run. Strict gap-free replay "
            "is the default. Official outcomes are attached only as future labels; "
            "unresolved rows remain shadow-only."
        ),
    )
    parser_polymarket_features.add_argument(
        "--database", default="data/polymarket-paper.duckdb"
    )
    parser_polymarket_features.add_argument("--run-id", default=None)
    parser_polymarket_features.add_argument("--cadence-ms", type=int, default=250)
    parser_polymarket_features.add_argument("--warmup-ms", type=int, default=5_000)
    parser_polymarket_features.add_argument(
        "--minimum-resolved-markets-per-asset", type=int, default=30
    )
    parser_polymarket_features.add_argument(
        "--allow-segmented-gaps",
        action="store_true",
        help=segmented_gaps_help,
    )
    parser_polymarket_features.add_argument("--memory-limit", default="1GB")
    parser_polymarket_features.add_argument("--database-threads", type=int, default=2)
    parser_polymarket_features.add_argument("--json", action="store_true")
    parser_polymarket_features.set_defaults(func=handlers["polymarket-features"])

    parser_polymarket_action_value = subparsers.add_parser(
        "polymarket-action-value",
        help="materialize bounded causal Polymarket execution evidence",
        description=(
            "Build hash-bound BTC/ETH/SOL action-value evidence in resumable "
            "synchronized market batches. A sealed Round 13 run additionally "
            "materializes label-free treatment, control, and stress decisions "
            "before official outcomes can be requested."
        ),
    )
    parser_polymarket_action_value.add_argument(
        "--database", default="data/polymarket-paper.duckdb"
    )
    parser_polymarket_action_value.add_argument("--run-id", required=True)
    parser_polymarket_action_value.add_argument(
        "--market-groups-per-batch", type=int, default=1
    )
    parser_polymarket_action_value.add_argument("--memory-limit", default="4GB")
    parser_polymarket_action_value.add_argument(
        "--database-threads", type=int, default=1
    )
    parser_polymarket_action_value.add_argument(
        "--allow-segmented-gaps",
        action="store_true",
        help=(
            "automatically audit local market windows and use only hash-bound "
            "eligible synchronized groups"
        ),
    )
    parser_polymarket_action_contract = (
        parser_polymarket_action_value.add_mutually_exclusive_group()
    )
    parser_polymarket_action_contract.add_argument(
        "--round12-contract",
        default=None,
        metavar="PATH",
        help=(
            "validate a frozen Round 12 contract and use action-local same-segment "
            "admission across the complete synchronized capture scope"
        ),
    )
    parser_polymarket_action_contract.add_argument(
        "--round13-contract",
        default=None,
        metavar="PATH",
        help=(
            "materialize the sealed Round 13 label-free treatment, raw-prior "
            "control, and execution stresses before outcome access"
        ),
    )
    parser_polymarket_action_value.add_argument("--json", action="store_true")
    parser_polymarket_action_value.set_defaults(
        func=handlers["polymarket-action-value"]
    )

    parser_polymarket_round13_evaluate = subparsers.add_parser(
        "polymarket-round13-evaluate",
        help="consume and score one sealed Round 13 confirmation exactly once",
        description=(
            "Revalidate the complete recorder and label-free action pipeline, commit "
            "the one-use claim, then fetch dual-source official resolutions and score "
            "all frozen execution stresses. This command never places an order."
        ),
    )
    parser_polymarket_round13_evaluate.add_argument(
        "--database", default="data/polymarket-paper.duckdb"
    )
    parser_polymarket_round13_evaluate.add_argument("--run-id", required=True)
    parser_polymarket_round13_evaluate.add_argument(
        "--pipeline-report-sha256", required=True
    )
    parser_polymarket_round13_evaluate.add_argument(
        "--contract", required=True, metavar="PATH"
    )
    parser_polymarket_round13_evaluate.add_argument(
        "--resolution-wait-seconds", type=int, default=900
    )
    parser_polymarket_round13_evaluate.add_argument(
        "--resolution-poll-interval-seconds", type=int, default=15
    )
    parser_polymarket_round13_evaluate.add_argument("--memory-limit", default="4GB")
    parser_polymarket_round13_evaluate.add_argument(
        "--database-threads", type=int, default=1
    )
    parser_polymarket_round13_evaluate.add_argument("--json", action="store_true")
    parser_polymarket_round13_evaluate.set_defaults(
        func=handlers["polymarket-round13-evaluate"]
    )

    parser_polymarket_round13_publish = subparsers.add_parser(
        "polymarket-round13-publish",
        help="publish exact Round 13 tables and deterministic financial charts",
        description=(
            "Atomically replace the latest Polymarket research view from one "
            "immutable stored evaluation report. Manual chart editing is prohibited."
        ),
    )
    parser_polymarket_round13_publish.add_argument(
        "--database", default="data/polymarket-paper.duckdb"
    )
    parser_polymarket_round13_publish.add_argument("--report-sha256", required=True)
    parser_polymarket_round13_publish.add_argument(
        "--research-root", default="docs/model-research/polymarket"
    )
    parser_polymarket_round13_publish.add_argument("--memory-limit", default="1GB")
    parser_polymarket_round13_publish.add_argument(
        "--database-threads", type=int, default=1
    )
    parser_polymarket_round13_publish.add_argument("--json", action="store_true")
    parser_polymarket_round13_publish.set_defaults(
        func=handlers["polymarket-round13-publish"]
    )

    parser_polymarket_continuity = subparsers.add_parser(
        "polymarket-continuity",
        help="audit label-free Round 9 synchronized market continuity",
        description=(
            "Evaluate recorder errors, stream gaps, connection segments, market "
            "snapshot timing, and fresh CLOB baselines without consulting outcomes, "
            "labels, utilities, or model scores."
        ),
    )
    parser_polymarket_continuity.add_argument(
        "--database", default="data/polymarket-paper.duckdb"
    )
    parser_polymarket_continuity.add_argument("--run-id", required=True)
    parser_polymarket_continuity.add_argument("--memory-limit", default="4GB")
    parser_polymarket_continuity.add_argument("--database-threads", type=int, default=1)
    parser_polymarket_continuity.add_argument("--json", action="store_true")
    parser_polymarket_continuity.set_defaults(func=handlers["polymarket-continuity"])

    parser_polymarket_ridge = subparsers.add_parser(
        "polymarket-ridge",
        help="fit and audit the frozen Round 9 causal ridge baseline",
        description=(
            "Reconstruct hash-bound causal actions from one confirmation-eligible "
            "Round 9 pipeline, select the frozen ridge and threshold candidates on "
            "validation, evaluate the untouched test partition exactly once, and "
            "persist the complete audit trail. This command grants no trading or "
            "profitability authority."
        ),
    )
    parser_polymarket_ridge.add_argument(
        "--database", default="data/polymarket-paper.duckdb"
    )
    parser_polymarket_ridge.add_argument(
        "--pipeline-report-sha256",
        required=True,
        help="immutable report digest from polymarket-action-value",
    )
    parser_polymarket_ridge.add_argument("--memory-limit", default="4GB")
    parser_polymarket_ridge.add_argument("--database-threads", type=int, default=1)
    parser_polymarket_ridge.add_argument("--json", action="store_true")
    parser_polymarket_ridge.set_defaults(func=handlers["polymarket-ridge"])

    parser_polymarket_mlp = subparsers.add_parser(
        "polymarket-mlp",
        help="fit and audit the frozen Round 9 nonlinear challenger",
        description=(
            "Load one fully materialized, development-passed Round 9 ridge report; "
            "fit the preregistered condition-balanced MLP ensemble; open its test "
            "partition only after the validation gates pass; and persist weights, "
            "traces, predictions, actions, equity, and market PnL. This command "
            "grants no foundation-AI, trading, or profitability authority."
        ),
    )
    parser_polymarket_mlp.add_argument(
        "--database", default="data/polymarket-paper.duckdb"
    )
    parser_polymarket_mlp.add_argument(
        "--ridge-report-sha256",
        required=True,
        help="immutable development-passed report digest from polymarket-ridge",
    )
    parser_polymarket_mlp.add_argument(
        "--compute-backend",
        choices=compute_backends,
        default="auto",
    )
    parser_polymarket_mlp.add_argument("--memory-limit", default="4GB")
    parser_polymarket_mlp.add_argument("--database-threads", type=int, default=1)
    parser_polymarket_mlp.add_argument("--json", action="store_true")
    parser_polymarket_mlp.set_defaults(func=handlers["polymarket-mlp"])

    parser_polymarket_model = subparsers.add_parser(
        "polymarket-model",
        help="run leakage-safe probability and execution research on prospective evidence",
        description=(
            "Fit a bounded residual around the Polymarket-implied probability with "
            "purged chronological BTC/ETH/SOL market groups, then compare it with "
            "the unchanged market baseline using full-resolution FOK paper replay. "
            "The resulting artifact has no live trading or profitability authority."
        ),
    )
    parser_polymarket_model.add_argument(
        "--database", default="data/polymarket-paper.duckdb"
    )
    parser_polymarket_model.add_argument("--run-id", default=None)
    parser_polymarket_model.add_argument("--cadence-ms", type=int, default=250)
    parser_polymarket_model.add_argument("--warmup-ms", type=int, default=5_000)
    parser_polymarket_model.add_argument(
        "--minimum-resolved-markets-per-asset", type=int, default=30
    )
    parser_polymarket_model.add_argument(
        "--allow-segmented-gaps",
        action="store_true",
        help=segmented_gaps_help,
    )
    parser_polymarket_model.add_argument(
        "--latency-ms",
        type=int,
        default=100,
        help="primary assumed network order latency used by causal full-depth replay",
    )
    parser_polymarket_model.add_argument(
        "--latency-stress-ms",
        default="50,100,250,500,1000",
        help="predeclared comma-separated network latencies for execution sensitivity",
    )
    parser_polymarket_model.add_argument(
        "--max-execution-observation-delay-ms",
        type=int,
        default=500,
        help=(
            "fail closed when no causal book update confirms simulated order arrival "
            "within this window"
        ),
    )
    parser_polymarket_model.add_argument(
        "--minimum-edge",
        default="0.02",
        help="minimum expected net payout per outcome contract after taker fees",
    )
    parser_polymarket_model.add_argument("--initial-capital", default="1000")
    parser_polymarket_model.add_argument(
        "--maximum-loss-fraction-per-market", default="0.005"
    )
    parser_polymarket_model.add_argument(
        "--maximum-loss-fraction-per-time-group", default="0.015"
    )
    polymarket_ai_group = parser_polymarket_model.add_mutually_exclusive_group()
    polymarket_ai_group.add_argument(
        "--enable-ai",
        dest="ai_enabled",
        action="store_true",
        help="run the gated local multibillion-parameter veto ablation",
    )
    polymarket_ai_group.add_argument(
        "--disable-ai",
        dest="ai_enabled",
        action="store_false",
        help="skip the gated local multibillion-parameter veto ablation",
    )
    parser_polymarket_model.set_defaults(ai_enabled=None)
    parser_polymarket_model.add_argument(
        "--ai-model",
        default=None,
        help="local AI model override; defaults to the persisted AI runtime model",
    )
    parser_polymarket_model.add_argument(
        "--ai-benchmark",
        default="docs/ai/risk-review/latest/comparison.json",
        help="frozen adversarial risk benchmark that must select the requested model",
    )
    parser_polymarket_model.add_argument("--ai-url", default="http://127.0.0.1:11434")
    parser_polymarket_model.add_argument("--ai-timeout", type=float, default=30.0)
    parser_polymarket_model.add_argument(
        "--ai-min-confidence", type=float, default=0.65
    )
    parser_polymarket_model.add_argument(
        "--ai-max-latency-seconds", type=float, default=15.0
    )
    parser_polymarket_model.add_argument(
        "--output",
        default=None,
        help="optional deterministic JSON artifact path",
    )
    parser_polymarket_model.add_argument("--memory-limit", default="1GB")
    parser_polymarket_model.add_argument("--database-threads", type=int, default=2)
    parser_polymarket_model.add_argument("--json", action="store_true")
    parser_polymarket_model.set_defaults(func=handlers["polymarket-model"])

    parser_polymarket_verify = subparsers.add_parser(
        "polymarket-verify",
        help="reconstruct a Polymarket model artifact from its source database",
        description=(
            "Independently rebuild features, the chronological split, deterministic "
            "model fit, held-out predictions, and every execution-latency scenario "
            "from the immutable recorder database. This command has no trading "
            "authority."
        ),
    )
    parser_polymarket_verify.add_argument("--artifact", required=True)
    parser_polymarket_verify.add_argument(
        "--database", default="data/polymarket-paper.duckdb"
    )
    parser_polymarket_verify.add_argument(
        "--output",
        default=None,
        help="optional deterministic source-verification JSON path",
    )
    parser_polymarket_verify.add_argument("--memory-limit", default="1GB")
    parser_polymarket_verify.add_argument("--database-threads", type=int, default=2)
    parser_polymarket_verify.add_argument("--json", action="store_true")
    parser_polymarket_verify.set_defaults(func=handlers["polymarket-verify"])

    parser_polymarket_publish = subparsers.add_parser(
        "polymarket-publish",
        help="publish hash-verified Polymarket model tables and charts",
        description=(
            "Validate one prospective experiment artifact and derive every current "
            "result table, chart, report, and integrity hash from it. Publication "
            "fails closed on provenance drift or unsupported claims."
        ),
    )
    parser_polymarket_publish.add_argument("--artifact", required=True)
    parser_polymarket_publish.add_argument(
        "--database",
        default="data/polymarket-paper.duckdb",
        help="immutable recorder database independently reconstructed before publication",
    )
    parser_polymarket_publish.add_argument(
        "--research-root",
        default="docs/model-research/polymarket",
    )
    parser_polymarket_publish.add_argument("--round", type=int, default=3)
    parser_polymarket_publish.add_argument(
        "--prior-round",
        default="docs/model-research/polymarket/round-002-prospective-pipeline-evidence.json",
    )
    parser_polymarket_publish.add_argument("--memory-limit", default="1GB")
    parser_polymarket_publish.add_argument("--database-threads", type=int, default=2)
    parser_polymarket_publish.add_argument("--json", action="store_true")
    parser_polymarket_publish.set_defaults(func=handlers["polymarket-publish"])

    parser_polymarket_paper = subparsers.add_parser(
        "polymarket-paper",
        help="inspect or execute BTC/ETH/SOL 5-minute paper orders on recorded evidence",
        description=(
            "Use the same durable ownership and reconciliation lifecycle as Binance "
            "paper trading against a validated prospective Polymarket recorder run. "
            "Strict gap-free replay is the default. This command has no authenticated "
            "or live-money order path."
        ),
        epilog=(
            "For status, select --position-id or --opening-intent-id to inspect "
            "the retained opening receipt from the original replay."
        ),
    )
    parser_polymarket_paper.add_argument(
        "--database", default="data/polymarket-paper.duckdb"
    )
    parser_polymarket_paper.add_argument("--run-id", default=None)
    parser_polymarket_paper.add_argument(
        "--action",
        choices=[
            "status",
            "resume",
            "pause",
            "open",
            "close",
            "settle",
            "stop",
            "run-model",
        ],
        default="status",
    )
    parser_polymarket_paper.add_argument(
        "--control-path",
        default=None,
        help="optional operator-state path; defaults beside the evidence database",
    )
    parser_polymarket_paper.add_argument("--event-id", default=None)
    parser_polymarket_paper.add_argument("--position-id", default=None)
    parser_polymarket_paper.add_argument("--opening-intent-id", default=None)
    parser_polymarket_paper.add_argument(
        "--outcome", choices=["Up", "Down"], default=None
    )
    parser_polymarket_paper.add_argument("--quantity", default=None)
    parser_polymarket_paper.add_argument("--limit-price", default=None)
    parser_polymarket_paper.add_argument("--latency-ms", type=int, default=None)
    parser_polymarket_paper.add_argument(
        "--artifact",
        default=None,
        help="source-verified model artifact required by --action run-model",
    )
    parser_polymarket_paper.add_argument(
        "--source-verification",
        default=None,
        help="independent source-reconstruction report required by --action run-model",
    )
    parser_polymarket_paper.add_argument(
        "--policy",
        choices=["auto", "baseline", "model", "ai"],
        default="auto",
        help="verified held-out policy used by --action run-model",
    )
    parser_polymarket_paper.add_argument(
        "--allow-unconfirmed-research",
        action="store_true",
        help=(
            "paper diagnostics only: admit an unconfirmed held-out policy while "
            "retaining all execution and stop safeguards"
        ),
    )
    parser_polymarket_paper.add_argument(
        "--output",
        default=None,
        help="optional atomic JSON report path for --action run-model",
    )
    parser_polymarket_paper.add_argument(
        "--max-execution-observation-delay-ms",
        type=int,
        default=500,
        help=(
            "fail closed when no causal book update confirms simulated order arrival "
            "within this window"
        ),
    )
    parser_polymarket_paper.add_argument(
        "--decision-delay-ms",
        type=int,
        default=0,
        help="measured model or AI review delay before order submission",
    )
    parser_polymarket_paper.add_argument(
        "--order-type",
        choices=["FAK", "FOK"],
        default="FAK",
        help="aggressive paper order fill policy",
    )
    parser_polymarket_paper.add_argument(
        "--allow-segmented-gaps",
        action="store_true",
        help=segmented_gaps_help,
    )
    parser_polymarket_paper.add_argument("--memory-limit", default="1GB")
    parser_polymarket_paper.add_argument("--database-threads", type=int, default=2)
    parser_polymarket_paper.add_argument("--json", action="store_true")
    parser_polymarket_paper.set_defaults(func=handlers["polymarket-paper"])
