from __future__ import annotations

import gzip
import sys
from decimal import Context, localcontext
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
_ARCHIVED_REVIEW_RECORDS = {
    "docs/AGENT_WORKFLOWS.md",
    "docs/CONTINUATION.md",
    "docs/review/2026-09-04/inflation-definition-pair/0-journal.jsonl",
    "docs/review/2026-09-04/inflation-definition-pair/0-raw.json",
    "docs/review/2026-09-04/inflation-definition-pair/1-journal.jsonl",
    "docs/review/2026-09-04/inflation-definition-pair/1-raw.json",
    "docs/review/2026-09-04/inflation-definition-pair/bls-aggregation-plan.json",
    "docs/review/2026-09-04/inflation-definition-pair/bls-aggregation-tool-extraction.json",
    "docs/review/2026-09-04/inflation-definition-pair/bls-source-plan.json",
    "docs/review/2026-09-04/inflation-definition-pair/bls-tool-extraction.json",
    "docs/review/2026-09-04/inflation-definition-pair/definitions.json",
    "docs/review/2026-09-04/inflation-definition-pair/plan.json",
    "docs/review/2026-09-04/inflation-definition-pair/review.json",
    "docs/review/2026-09-04/maker-execution-review-plan.json",
    "docs/review/2026-09-05/triangle-window/contract.json",
    "docs/review/2026-09-05/triangle-window/result.json",
    "docs/review/2026-09-08/mrna-topbook/contract.json",
    "docs/review/2026-09-08/mrna-topbook/futures-contract.json",
    "docs/review/2026-09-08/mrna-topbook/futures-journal.jsonl",
    "docs/review/2026-09-08/mrna-topbook/futures-result.json",
    "docs/review/2026-09-08/mrna-topbook/raw/futures.json",
    "docs/review/2026-09-08/mrna-topbook/raw/spot.json",
    "docs/review/2026-09-08/mrna-topbook/result.json",
    "docs/review/2026-09-08/mrna-topbook/spot-contract.json",
    "docs/review/2026-09-08/mrna-topbook/spot-journal.jsonl",
    "docs/review/2026-09-08/mrna-topbook/spot-result.json",
    "docs/review/2026-10-07/funding-mark-population/01-btcusdt-comparison-journal.jsonl",
    "docs/review/2026-10-07/funding-mark-population/01-btcusdt-comparison.json",
    "docs/review/2026-10-07/funding-mark-population/01-btcusdt-contract.json",
    "docs/review/2026-10-08/inventory-action-intent.json",
    "docs/review/2026-11-09/paired-inventory-cash/intent.json",
}
_ARCHIVED_REVIEW_RECORDS.update(
    f"docs/review/2026-09-05/triangle-window/book-{index:02d}.json"
    for index in range(12)
)
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(autouse=True)
def isolate_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))


@pytest.fixture(autouse=True)
def isolate_decimal_context():
    """Keep legacy research imports from changing another test's arithmetic."""
    with localcontext(Context()):
        yield


@pytest.fixture(scope="session")
def archived_source_checkout(tmp_path_factory: pytest.TempPathFactory):
    """Use local original Git objects without modifying the development checkout."""
    from tools.prepare_test_history import HISTORICAL_TEST_TIP

    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.upper().startswith("GIT_")
    }

    def git(directory: Path, *arguments: str) -> str:
        return subprocess.check_output(
            [
                "git",
                "--no-lazy-fetch",
                "--no-replace-objects",
                "-C",
                str(directory),
                *arguments,
            ],
            env=environment,
            encoding="utf-8",
            timeout=30,
        ).strip()

    objects = Path(
        git(ROOT, "rev-parse", "--path-format=absolute", "--git-path", "objects")
    )

    def checkout(revision: str, paths: tuple[str, ...] = ()) -> Path:
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("archived source checkout requires an exact Git revision")
        for name in paths:
            path = PurePosixPath(name)
            source = (
                path.parts
                and path.parts[0] in {"src", "tools"}
                and path.suffix == ".py"
            )
            test_source = (
                path.parts[:1] == ("tests",)
                and len(path.parts) == 2
                and path.name.startswith("test_")
                and path.suffix == ".py"
            )
            research_control = (
                path.parts[:2] == ("docs", "model-research")
                and "raw" not in path.parts[2:]
                and path.suffix == ".json"
            )
            if (
                ".." in path.parts
                or path.as_posix() != name
                or not (
                    source
                    or test_source
                    or research_control
                    or name in _ARCHIVED_REVIEW_RECORDS
                    or name in {".gitattributes", "pyproject.toml", "uv.lock"}
                )
            ):
                raise ValueError(
                    "archived checkout accepts declared source and research controls"
                )
        try:
            git(ROOT, "merge-base", "--is-ancestor", revision, "HEAD")
        except subprocess.CalledProcessError as exc:
            if exc.returncode != 1:
                raise
            git(ROOT, "merge-base", "--is-ancestor", revision, HISTORICAL_TEST_TIP)
        if paths:
            listing = git(
                ROOT, "--literal-pathspecs", "ls-tree", "-z", revision, "--", *paths
            )
            regular_files = set()
            for entry in filter(None, listing.split("\0")):
                metadata, name = entry.split("\t", 1)
                if metadata.split()[0] in {"100644", "100755"}:
                    regular_files.add(name)
            if regular_files != set(paths):
                raise ValueError("archived checkout requires exact regular Git files")
        directory = tmp_path_factory.mktemp("archived-source")
        git(directory, "init", "--quiet", "--template=", "--object-format=sha1")
        alternates = directory / ".git/objects/info/alternates"
        alternates.parent.mkdir(parents=True, exist_ok=True)
        alternates.write_text(f"{objects.as_posix()}\n", encoding="utf-8")
        git(directory, "config", "core.autocrlf", "false")
        git(directory, "update-ref", "--no-deref", "HEAD", revision)
        if paths:
            git(
                directory,
                "--literal-pathspecs",
                "restore",
                "--source",
                revision,
                "--staged",
                "--worktree",
                "--",
                *paths,
            )
        return directory

    return checkout


@pytest.fixture(scope="session")
def original_research_history(archived_source_checkout) -> Path:
    from tools.prepare_test_history import HISTORICAL_TEST_TIP

    return archived_source_checkout(HISTORICAL_TEST_TIP)


@pytest.fixture
def original_research_git(
    monkeypatch: pytest.MonkeyPatch, original_research_history: Path
) -> None:
    """Run Git provenance checks against the original ancestry."""
    for key in tuple(os.environ):
        if key.upper().startswith("GIT_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("GIT_DIR", str(original_research_history / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(original_research_history))
    monkeypatch.setenv("GIT_NO_LAZY_FETCH", "1")
    monkeypatch.setenv("GIT_NO_REPLACE_OBJECTS", "1")


@pytest.fixture
def use_archived_implementation(monkeypatch, archived_source_checkout):
    def use(runner, implementation, *, revision=None) -> None:
        paths = tuple(item["path"] for item in implementation["files"])
        source = archived_source_checkout(revision or implementation["commit"], paths)
        monkeypatch.setattr(runner, "ROOT", source)

    return use


@pytest.fixture
def archived_priority_registry(archived_source_checkout):
    relative = "docs/model-research/structural-edge-priority-registry-v1.json"

    def load(revision: str) -> dict[str, object]:
        root = archived_source_checkout(revision, (relative,))
        return json.loads((root / relative).read_text(encoding="utf-8"))

    return load


@pytest.fixture
def read_retained_binance_spot_source():
    exchange_info = "data/binance-spot-sor-liquidity-overlay-v1/raw/exchangeInfo.json"
    response_bytes = 17_532_885

    def read(relative: str) -> bytes:
        path = ROOT / relative
        if relative != exchange_info:
            return path.read_bytes()
        with gzip.open(path.with_suffix(".json.gz"), "rb") as stream:
            raw = stream.read(response_bytes + 1)
        assert len(raw) == response_bytes
        return raw

    return read


@pytest.fixture
def validate_archived_long_only_frontier(monkeypatch, archived_source_checkout):
    from tools import adjudicate_polymarket_exact_mlb_monotone_prefilter as resolver
    from tools import screen_polymarket_exact_negrisk_long_only_frontier as frontier

    def validate(contract: dict, path: Path, revision: str) -> None:
        relative = path.relative_to(ROOT)
        assert contract["contract_path"] == relative.as_posix()
        paths = tuple(item["path"] for item in contract["implementations"])
        source = archived_source_checkout(revision, paths)
        with monkeypatch.context() as context:
            context.setattr(resolver, "ROOT", source)
            frontier._validate_contract(contract, source / relative)

    return validate


@pytest.fixture(scope="session")
def archived_round27_source(archived_source_checkout) -> Path:
    """Materialize the source revision that matches Round 27's final remediation."""
    from simple_ai_trading import polymarket_round27_model_amendment as amendment
    from simple_ai_trading import polymarket_round27_model_contract as model
    from simple_ai_trading import polymarket_round27_stage1_capture as capture

    controls = {
        value.as_posix()
        for module in (amendment, model)
        for name, value in vars(module).items()
        if name.endswith("_RELATIVE_PATH") and isinstance(value, Path)
    }
    controls.update(path.as_posix() for path, _ in capture._LINEAGE_ARTIFACTS.values())
    ledger = json.loads(
        (ROOT / amendment._EFFECTIVE_SOURCE_LEDGER_RELATIVE_PATH).read_text(
            encoding="ascii"
        )
    )
    campaign = json.loads(
        (ROOT / model._STAGE1_CONTRACT_RELATIVE_PATH).read_text(encoding="ascii")
    )
    model_contract = json.loads(
        (ROOT / model.POLYMARKET_ROUND27_MODEL_CONTRACT_RELATIVE_PATH).read_text(
            encoding="ascii"
        )
    )
    paths = (
        controls
        | set(ledger["files_sha256"])
        | set(campaign["source_text_sha256"])
        | set(model_contract["source_text_sha256"])
    )
    return archived_source_checkout(
        "ec04b2f6a110c07212f4a709a5c10f61c7c4a84b", tuple(sorted(paths))
    )


_ROUND27_PREDECESSOR_TESTS = frozenset(
    {
        "test_polymarket_round28_contract_binding.py",
        "test_polymarket_round28_operator.py",
        "test_polymarket_round28_selection.py",
        "test_polymarket_round29_operator.py",
        "test_polymarket_round29_selection.py",
    }
)


@pytest.fixture(autouse=True)
def archived_round27_predecessor(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # These test files are themselves source-bound by the later studies.
    if request.path.name not in _ROUND27_PREDECESSOR_TESTS:
        return
    archived_round27_source = request.getfixturevalue("archived_round27_source")
    load_contract = request.module.load_round27_model_contract

    def load(repository: Path):
        root = archived_round27_source if repository.resolve() == ROOT else repository
        return load_contract(root)

    monkeypatch.setattr(request.module, "load_round27_model_contract", load)


def enroll_synthetic_binance_runtime(
    store,
    scope,
    *,
    execution=True,
    start=True,
    capital_policy=None,
    opening_policy_quote=None,
    execution_journal=None,
):
    """Construct explicit authority for an account with no real venue obligations."""
    from simple_ai_trading.binance_execution_storage import BinanceExecutionStorage
    from simple_ai_trading.binance_runtime_control import (
        BinanceRuntimeControl,
        RuntimeLeaseInterlock,
    )

    control = BinanceRuntimeControl(store.root / "binance_runtime_control.sqlite3")
    control.provision_storage()
    if execution:
        binding = BinanceExecutionStorage(
            store.opening_intents if execution_journal is None else execution_journal,
            control,
        )
        existing = binding.inspect()
        binding.provision(
            scope=scope,
            expected_snapshot_sha256=existing.get("journal_snapshot_sha256"),
        )
    if opening_policy_quote is not None:
        from simple_ai_trading.types import StrategyConfig

        if capital_policy is not None:
            raise ValueError("synthetic opening policy must be configured once")
        strategy = StrategyConfig()
        capital_policy = {
            "quote_asset": opening_policy_quote,
            "reference_cash_quote": "1000",
            "maximum_daily_loss_fraction": str(strategy.max_daily_loss_pct),
            "maximum_lifetime_loss_fraction": str(strategy.max_session_loss_pct),
            "maximum_settled_peak_drawdown_fraction": str(strategy.max_drawdown_limit),
            "maximum_consecutive_losses": strategy.max_consecutive_losses,
        }
    if capital_policy is not None:
        from simple_ai_trading.binance_capital_policy import (
            BinanceCapitalPolicy,
            BinanceCapitalPolicyStore,
        )

        policies = BinanceCapitalPolicyStore(
            store, control=control, execution_journal=execution_journal
        )
        observed = policies.inspect()
        policy = BinanceCapitalPolicy(
            schema_version="binance-capital-policy-v1",
            execution_scope_sha256=observed["execution_scope_sha256"],
            execution_store_id=observed["execution_store_id"],
            **capital_policy,
        )
        policies.activate(policy, expected_head_sha256=observed["head_sha256"])
    lease = ""
    if start:
        assert control.complete_stale_stop(exposure_closed=True)
        lease = control.acquire()
    return RuntimeLeaseInterlock(control, lease)


@pytest.fixture
def enrolled_binance_runtime(monkeypatch):
    from simple_ai_trading.binance_runtime_control import BINANCE_RUNTIME_LEASE_ENV

    def enroll(
        store,
        scope,
        *,
        execution=True,
        start=True,
        capital_policy=None,
        opening_policy_quote=None,
    ):
        authority = enroll_synthetic_binance_runtime(
            store,
            scope,
            execution=execution,
            start=start,
            capital_policy=capital_policy,
            opening_policy_quote=opening_policy_quote,
        )
        if start:
            monkeypatch.setenv(BINANCE_RUNTIME_LEASE_ENV, authority.lease_id)
        return authority

    return enroll


@pytest.fixture
def leave_position_recovery_pending(monkeypatch):
    from simple_ai_trading import position_transactions

    def interrupt_projection(*_args, **_kwargs):
        raise OSError("offline interruption before projection")

    def prepare(journal, scope):
        with position_transactions.position_transaction(
            journal, write=True
        ) as transaction:
            journal._prepare_scope(transaction, scope)
        with monkeypatch.context() as patch:
            patch.setattr(
                position_transactions, "write_bytes_atomic", interrupt_projection
            )
            with pytest.raises(ValueError, match="storage is unavailable"):
                with position_transactions.position_transaction(
                    journal, write=True, create=False
                ) as transaction:
                    transaction.replace(
                        {"open_positions.json": b"[]\n", "ledger.json": b"[]\n"}
                    )

    return prepare


@pytest.fixture
def process_resource_sample():
    """Observe only this test process; never inspect or alter another task."""
    import ctypes
    import os
    from ctypes import wintypes
    from simple_ai_trading import runtime_control

    if os.name != "nt":
        pytest.skip("Windows process resource counters")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.GetProcessHandleCount.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.DWORD),
    ]
    kernel.GetProcessHandleCount.restype = wintypes.BOOL

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t)
            for name in (
                "peak_working",
                "working",
                "peak_paged",
                "paged",
                "peak_nonpaged",
                "nonpaged",
                "pagefile",
                "peak_pagefile",
                "private",
            )
        ]

    kernel.K32GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(Counters),
        wintypes.DWORD,
    ]
    kernel.K32GetProcessMemoryInfo.restype = wintypes.BOOL

    def sample():
        process = kernel.GetCurrentProcess()
        handles = wintypes.DWORD()
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not kernel.GetProcessHandleCount(
            process, ctypes.byref(handles)
        ) or not kernel.K32GetProcessMemoryInfo(
            process, ctypes.byref(counters), counters.cb
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        return handles.value, len(runtime_control._LOCAL_LOCKS), counters.private

    return sample
