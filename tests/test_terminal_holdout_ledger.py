from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier

import pytest

from simple_ai_trading.model import TrainedModel
from simple_ai_trading.terminal_holdout_ledger import (
    LEDGER_SCHEMA_VERSION,
    RESERVATION_SCHEMA_VERSION,
    TerminalHoldoutLedger,
    TerminalHoldoutLedgerError,
    TerminalHoldoutReuseError,
    default_terminal_holdout_ledger_path,
    reservation_evidence_passed,
    terminal_model_fingerprint,
    terminal_result_fingerprint,
)

_DATASET_SHA = "1" * 64
_MODEL_SHA = "2" * 64
_RESULT_SHA = "3" * 64


def _model() -> TrainedModel:
    return TrainedModel(
        weights=[0.25, -0.5],
        bias=0.1,
        feature_dim=2,
        epochs=10,
        feature_means=[0.0, 0.0],
        feature_stds=[1.0, 1.0],
        meta_label_policy={"enabled": True, "threshold": 0.7},
    )


def _reserve(
    ledger: TerminalHoldoutLedger,
    *,
    symbol: str = "BTCUSDT",
    objective: str = "conservative",
    first_timestamp: int = 1_000,
    last_timestamp: int = 2_000,
    dataset_fingerprint: str = _DATASET_SHA,
    model_fingerprint: str = _MODEL_SHA,
    source_interval: dict[str, int] | None = None,
) -> dict[str, object]:
    return ledger.reserve(
        symbol=symbol,
        market_type="futures",
        objective=objective,
        first_timestamp=first_timestamp,
        last_timestamp=last_timestamp,
        rows=101,
        dataset_fingerprint=dataset_fingerprint,
        model_fingerprint=model_fingerprint,
        source_interval=source_interval,
    )


def test_default_terminal_ledger_path_honors_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = tmp_path / "governance.sqlite3"
    monkeypatch.setenv("SIMPLE_AI_TRADING_TERMINAL_LEDGER", str(expected))

    assert default_terminal_holdout_ledger_path() == expected


def test_terminal_model_fingerprint_excludes_later_governance_stamps() -> None:
    model = _model()
    initial = terminal_model_fingerprint(model)

    model.selection_risk = {"passed": True}
    model.execution_validation = {"accepted": True}
    assert terminal_model_fingerprint(model) == initial

    model.meta_label_policy["threshold"] = 0.8
    assert terminal_model_fingerprint(model) != initial
    with pytest.raises(TypeError, match="dataclass"):
        terminal_model_fingerprint(object())
    with pytest.raises(TypeError, match="dataclass"):
        terminal_model_fingerprint(TrainedModel)


def test_terminal_result_fingerprint_binds_result_but_excludes_reservation() -> None:
    report = {
        "schema_version": "terminal-holdout-v1",
        "passed": True,
        "score": 0.2,
        "result": {"realized_pnl": 10.0},
        "reservation": {"status": "reserved"},
    }
    initial = terminal_result_fingerprint(report)

    report["reservation"] = {"status": "complete"}
    assert terminal_result_fingerprint(report) == initial
    report["result"]["realized_pnl"] = 11.0
    assert terminal_result_fingerprint(report) != initial
    with pytest.raises(TypeError, match="mapping"):
        terminal_result_fingerprint(None)


def test_reservation_is_durable_and_matches_final_evidence(tmp_path: Path) -> None:
    path = tmp_path / "terminal.sqlite3"
    ledger = TerminalHoldoutLedger(path)

    reserved = _reserve(ledger)
    finalized = ledger.finalize(
        str(reserved["reservation_id"]),
        result_status="accepted",
        result_fingerprint=_RESULT_SHA,
    )

    assert reserved["schema_version"] == RESERVATION_SCHEMA_VERSION
    assert reserved["status"] == "reserved"
    assert finalized["status"] == "complete"
    assert finalized["result_status"] == "accepted"
    assert ledger.reservation(str(reserved["reservation_id"])) == finalized
    assert ledger.reservation("f" * 64) is None
    assert ledger.evidence_matches(finalized)
    assert reservation_evidence_passed(
        finalized,
        expected_dataset_fingerprint=_DATASET_SHA,
        expected_model_fingerprint=_MODEL_SHA,
        expected_result_fingerprint=_RESULT_SHA,
        expected_rows=101,
        expected_first_timestamp=1_000,
        expected_last_timestamp=2_000,
        expected_symbol="BTCUSDT",
        expected_market_type="futures",
        expected_objective="conservative",
    )
    with sqlite3.connect(path) as connection:
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
        assert connection.execute("PRAGMA synchronous").fetchone()[0] == 2
        metadata = dict(connection.execute("SELECT key, value FROM governance_metadata"))
    assert metadata["schema_version"] == LEDGER_SCHEMA_VERSION
    assert len(metadata["ledger_id"]) == 64


@pytest.mark.parametrize("result_status", ["accepted", "rejected", "evaluation_error"])
def test_finalized_or_failed_period_can_never_be_reused(
    tmp_path: Path,
    result_status: str,
) -> None:
    ledger = TerminalHoldoutLedger(tmp_path / f"{result_status}.sqlite3")
    reserved = _reserve(ledger)
    ledger.finalize(
        str(reserved["reservation_id"]),
        result_status=result_status,
        result_fingerprint=_RESULT_SHA,
    )

    with pytest.raises(TerminalHoldoutReuseError, match="previously reserved"):
        _reserve(
            ledger,
            first_timestamp=1_500,
            last_timestamp=2_500,
            dataset_fingerprint="3" * 64,
        )


def test_unfinalized_crash_reservation_blocks_reuse(tmp_path: Path) -> None:
    ledger = TerminalHoldoutLedger(tmp_path / "crash.sqlite3")
    _reserve(ledger)

    with pytest.raises(TerminalHoldoutReuseError):
        _reserve(
            ledger,
            first_timestamp=999,
            last_timestamp=1_001,
            dataset_fingerprint="4" * 64,
        )


def test_nonoverlap_and_distinct_symbol_or_objective_are_independent(tmp_path: Path) -> None:
    ledger = TerminalHoldoutLedger(tmp_path / "independent.sqlite3")
    _reserve(ledger)

    assert _reserve(
        ledger,
        first_timestamp=2_001,
        last_timestamp=3_000,
        dataset_fingerprint="5" * 64,
    )["status"] == "reserved"
    assert _reserve(
        ledger,
        symbol="ETHUSDT",
        dataset_fingerprint="6" * 64,
    )["status"] == "reserved"
    assert _reserve(
        ledger,
        objective="regular",
        dataset_fingerprint="7" * 64,
    )["status"] == "reserved"


@pytest.mark.parametrize("raw_window", [False, True])
def test_concurrent_overlap_allows_exactly_one_reservation(
    tmp_path: Path, raw_window: bool
) -> None:
    path = tmp_path / "concurrent.sqlite3"
    barrier = Barrier(2)

    def attempt(index: int) -> str:
        offset = 1_001 * index if raw_window else 0
        source_interval = (
            {"start_timestamp": 1_000, "end_timestamp": 3_001} if raw_window else None
        )
        barrier.wait(timeout=5.0)
        try:
            _reserve(
                TerminalHoldoutLedger(path),
                first_timestamp=1_000 + offset,
                last_timestamp=2_000 + offset,
                dataset_fingerprint=str(index + 8) * 64,
                source_interval=source_interval,
            )
            return "reserved"
        except TerminalHoldoutReuseError:
            return "rejected"

    with ThreadPoolExecutor(max_workers=2) as executor:
        outcomes = sorted(executor.map(attempt, (0, 1)))

    assert outcomes == ["rejected", "reserved"]


def test_raw_source_window_is_reserved_and_bound_to_evidence(tmp_path: Path) -> None:
    ledger = TerminalHoldoutLedger(tmp_path / "terminal.sqlite3")
    source_interval = {"start_timestamp": 900, "end_timestamp": 2_100}
    reserved = _reserve(ledger, source_interval=source_interval)

    with pytest.raises(TerminalHoldoutReuseError, match=r"timestamps=900\.\.2100"):
        _reserve(
            ledger,
            first_timestamp=2_101,
            last_timestamp=3_000,
            dataset_fingerprint="4" * 64,
            source_interval={"start_timestamp": 2_100, "end_timestamp": 3_100},
        )
    assert (
        _reserve(
            ledger,
            first_timestamp=2_101,
            last_timestamp=3_000,
            dataset_fingerprint="4" * 64,
            source_interval={"start_timestamp": 2_101, "end_timestamp": 3_100},
        )["status"]
        == "reserved"
    )

    finalized = ledger.finalize(
        str(reserved["reservation_id"]),
        result_status="accepted",
        result_fingerprint=_RESULT_SHA,
    )
    assert finalized["source_interval"] == source_interval
    assert ledger.reservation(str(reserved["reservation_id"])) == finalized
    assert ledger.evidence_matches(finalized)
    with pytest.raises(TerminalHoldoutReuseError, match="previously reserved"):
        _reserve(ledger, first_timestamp=2_090, last_timestamp=2_100)

    changed = finalized | {
        "source_interval": source_interval | {"end_timestamp": 2_120}
    }
    assert reservation_evidence_passed(changed)
    assert not reservation_evidence_passed(
        changed, expected_source_interval=source_interval
    )
    assert not ledger.evidence_matches(changed)
    del changed["source_interval"]
    assert not reservation_evidence_passed(changed)
    assert not reservation_evidence_passed(finalized | {"schema_version": "future"})
    assert not reservation_evidence_passed(
        finalized | {"schema_version": RESERVATION_SCHEMA_VERSION}
    )


def test_v1_upgrade_preserves_receipts_and_fences_open_old_connections(
    tmp_path: Path,
) -> None:
    path = tmp_path / "legacy 100% #review" / "terminal.sqlite3"
    ledger = TerminalHoldoutLedger(path)
    reserved = _reserve(ledger)
    finalized = ledger.finalize(
        str(reserved["reservation_id"]),
        result_status="accepted",
        result_fingerprint=_RESULT_SHA,
    )
    with sqlite3.connect(path) as old_connection:
        old_connection.executescript("""
            DROP TRIGGER terminal_holdout_require_source_policy;
            DROP TABLE terminal_holdout_source_windows;
            UPDATE governance_metadata SET value = 'terminal-holdout-ledger-v1'
            WHERE key = 'schema_version';
        """)
        original = path.read_bytes()
        assert ledger.reservation(str(reserved["reservation_id"])) == finalized
        assert ledger.evidence_matches(finalized)
        assert path.read_bytes() == original
        assert old_connection.execute(
            "SELECT name FROM sqlite_schema WHERE name = 'terminal_holdout_source_windows'"
        ).fetchone() is None
        assert old_connection.execute(
            "SELECT value FROM governance_metadata WHERE key = 'schema_version'"
        ).fetchone() == ("terminal-holdout-ledger-v1",)
        with pytest.raises(TerminalHoldoutReuseError):
            _reserve(
                ledger,
                first_timestamp=2_100,
                last_timestamp=3_000,
                dataset_fingerprint="4" * 64,
                source_interval={"start_timestamp": 2_000, "end_timestamp": 3_100},
            )
        _reserve(
            ledger,
            first_timestamp=2_100,
            last_timestamp=3_000,
            dataset_fingerprint="4" * 64,
            source_interval={"start_timestamp": 2_001, "end_timestamp": 3_100},
        )
        assert old_connection.execute(
            "SELECT value FROM governance_metadata WHERE key = 'schema_version'"
        ).fetchone() == (LEDGER_SCHEMA_VERSION,)
        with pytest.raises(
            sqlite3.IntegrityError, match="requires current source-window policy"
        ):
            old_connection.execute(
                """
                INSERT INTO terminal_holdout_reservations (
                    reservation_id, ledger_id, symbol, market_type, objective, first_timestamp,
                    last_timestamp, rows, dataset_fingerprint, model_fingerprint, status, reserved_at_ms
                ) SELECT ?, ledger_id, symbol, market_type, objective, 4000, 4100, rows,
                         ?, model_fingerprint, 'reserved', reserved_at_ms
                  FROM terminal_holdout_reservations WHERE reservation_id = ?
                """,
                ["5" * 64, "6" * 64, reserved["reservation_id"]],
            )
    assert ledger.reservation(str(reserved["reservation_id"])) == finalized
    assert ledger.evidence_matches(finalized)


def test_missing_source_record_cannot_reopen_a_v2_window(tmp_path: Path) -> None:
    path = tmp_path / "terminal.sqlite3"
    ledger = TerminalHoldoutLedger(path)
    reserved = _reserve(
        ledger, source_interval={"start_timestamp": 900, "end_timestamp": 2_100}
    )
    with sqlite3.connect(path) as connection:
        connection.execute("DELETE FROM terminal_holdout_source_windows")

    with pytest.raises(
        TerminalHoldoutLedgerError, match="source windows are incomplete"
    ):
        _reserve(ledger)
    with pytest.raises(TerminalHoldoutLedgerError, match="source windows are incomplete"):
        ledger.reservation(str(reserved["reservation_id"]))


def test_legacy_read_preserves_schema_without_result_fingerprint(tmp_path: Path) -> None:
    path = tmp_path / "legacy.sqlite3"
    ledger = TerminalHoldoutLedger(path)
    reserved = _reserve(ledger)
    with closing(sqlite3.connect(path)) as connection:
        connection.executescript("""
            DROP TRIGGER terminal_holdout_require_source_policy;
            DROP TABLE terminal_holdout_source_windows;
            ALTER TABLE terminal_holdout_reservations DROP COLUMN result_fingerprint;
            UPDATE governance_metadata SET value = 'terminal-holdout-ledger-v1'
            WHERE key = 'schema_version';
        """)
    original = path.read_bytes()

    assert ledger.reservation(str(reserved["reservation_id"])) == reserved
    assert path.read_bytes() == original


def test_read_can_verify_evidence_while_an_existing_rollback_writer_is_reserved(
    tmp_path: Path,
) -> None:
    path = tmp_path / "terminal.sqlite3"
    ledger = TerminalHoldoutLedger(path)
    reserved = _reserve(ledger)
    finalized = ledger.finalize(
        str(reserved["reservation_id"]),
        result_status="accepted",
        result_fingerprint=_RESULT_SHA,
    )

    with closing(sqlite3.connect(path)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        writer.execute("INSERT INTO governance_metadata VALUES ('test-only-key', 'value')")
        assert ledger.evidence_matches(finalized)
        assert writer.in_transaction


def test_read_rejects_wal_without_changing_the_journal_mode(tmp_path: Path) -> None:
    path = tmp_path / "terminal.sqlite3"
    ledger = TerminalHoldoutLedger(path)
    reserved = _reserve(ledger)
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        with pytest.raises(TerminalHoldoutLedgerError, match="rollback journal mode"):
            ledger.reservation(str(reserved["reservation_id"]))
        assert connection.execute("PRAGMA journal_mode").fetchone() == ("wal",)


@pytest.mark.parametrize("metadata_identity", [None, "f" * 64])
def test_reservation_reads_reject_missing_or_different_ledger_identity(
    tmp_path: Path, metadata_identity: str | None
) -> None:
    path = tmp_path / "terminal.sqlite3"
    ledger = TerminalHoldoutLedger(path)
    reserved = _reserve(ledger)
    finalized = ledger.finalize(
        str(reserved["reservation_id"]),
        result_status="accepted",
        result_fingerprint=_RESULT_SHA,
    )
    with closing(sqlite3.connect(path)) as connection, connection:
        if metadata_identity is None:
            connection.execute("DELETE FROM governance_metadata WHERE key = 'ledger_id'")
        else:
            connection.execute(
                "UPDATE governance_metadata SET value = ? WHERE key = 'ledger_id'",
                [metadata_identity],
            )
    original = path.read_bytes()

    assert not ledger.evidence_matches(finalized)
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"symbol": "DOGEUSDT"}, "unsupported"),
        ({"market_type": "margin"}, "market_type"),
        ({"objective": "experimental"}, "objective"),
        ({"first_timestamp": 3_000, "last_timestamp": 2_000}, "range"),
        ({"first_timestamp": 1_000.75}, "first timestamp must be an integer"),
        ({"last_timestamp": "2000"}, "last timestamp must be an integer"),
        ({"last_timestamp": 2**63}, "last timestamp must be an integer in the SQLite range"),
        ({"rows": 0}, "rows"),
        ({"rows": True}, "rows must be an integer"),
        ({"rows": 2**63}, "rows must be an integer in the SQLite range"),
        ({"dataset_fingerprint": "bad"}, "SHA-256"),
        ({"model_fingerprint": "bad"}, "SHA-256"),
        ({"source_interval": {"start_timestamp": 900}}, "fields"),
        (
            {"source_interval": {"start_timestamp": True, "end_timestamp": 2_100}},
            "integer",
        ),
        (
            {"source_interval": {"start_timestamp": 1_001, "end_timestamp": 2_100}},
            "enclose",
        ),
        (
            {"source_interval": {"start_timestamp": 900, "end_timestamp": 2**63}},
            "source end timestamp must be an integer in the SQLite range",
        ),
    ],
)
def test_invalid_reservation_contract_fails_closed(
    tmp_path: Path,
    updates: dict[str, object],
    message: str,
) -> None:
    payload: dict[str, object] = {
        "symbol": "BTCUSDT",
        "market_type": "spot",
        "objective": "conservative",
        "first_timestamp": 1_000,
        "last_timestamp": 2_000,
        "rows": 101,
        "dataset_fingerprint": _DATASET_SHA,
        "model_fingerprint": _MODEL_SHA,
    }
    payload.update(updates)

    path = tmp_path / "invalid.sqlite3"
    with pytest.raises(ValueError, match=message):
        TerminalHoldoutLedger(path).reserve(**payload)  # type: ignore[arg-type]
    assert not path.exists()


@pytest.mark.parametrize("offset", [0, 2**63 - 1 - 2_000])
def test_reservation_evidence_compares_exact_integer_bounds(tmp_path: Path, offset: int) -> None:
    ledger = TerminalHoldoutLedger(tmp_path / "terminal.sqlite3")
    first = offset + 1_000
    last = offset + 2_000
    reserved = _reserve(ledger, first_timestamp=first, last_timestamp=last)
    evidence = ledger.finalize(
        str(reserved["reservation_id"]),
        result_status="accepted",
        result_fingerprint=_RESULT_SHA,
    )

    assert reservation_evidence_passed(
        evidence, expected_rows=101, expected_first_timestamp=first, expected_last_timestamp=last
    )
    assert not reservation_evidence_passed(evidence, expected_rows=101.25)  # type: ignore[arg-type]
    assert not reservation_evidence_passed(evidence, expected_first_timestamp=first + 0.1)  # type: ignore[arg-type]
    assert not reservation_evidence_passed(evidence, expected_last_timestamp=str(last))  # type: ignore[arg-type]


def test_finalize_rejects_missing_invalid_and_repeated_reservations(tmp_path: Path) -> None:
    ledger = TerminalHoldoutLedger(tmp_path / "finalize.sqlite3")
    reserved = _reserve(ledger)

    with pytest.raises(ValueError, match="result_status"):
        ledger.finalize(
            str(reserved["reservation_id"]),
            result_status="unknown",
            result_fingerprint=_RESULT_SHA,
        )
    with pytest.raises(TerminalHoldoutLedgerError, match="does not exist"):
        ledger.finalize("f" * 64, result_status="accepted", result_fingerprint=_RESULT_SHA)
    ledger.finalize(
        str(reserved["reservation_id"]),
        result_status="accepted",
        result_fingerprint=_RESULT_SHA,
    )
    with pytest.raises(TerminalHoldoutLedgerError, match="already finalized"):
        ledger.finalize(
            str(reserved["reservation_id"]),
            result_status="accepted",
            result_fingerprint=_RESULT_SHA,
        )


def test_evidence_validation_and_database_match_reject_tampering(tmp_path: Path) -> None:
    ledger = TerminalHoldoutLedger(tmp_path / "tamper.sqlite3")
    reserved = _reserve(ledger)
    finalized = ledger.finalize(
        str(reserved["reservation_id"]),
        result_status="accepted",
        result_fingerprint=_RESULT_SHA,
    )

    for key, value in (
        ("dataset_fingerprint", "a" * 64),
        ("model_fingerprint", "b" * 64),
        ("result_fingerprint", "d" * 64),
        ("rows", 102),
        ("status", "reserved"),
        ("result_status", "rejected"),
        ("ledger_id", "c" * 64),
    ):
        tampered = dict(finalized)
        tampered[key] = value
        assert not ledger.evidence_matches(tampered)
        if key == "dataset_fingerprint":
            assert not reservation_evidence_passed(
                tampered,
                expected_dataset_fingerprint=_DATASET_SHA,
            )
        elif key == "model_fingerprint":
            assert not reservation_evidence_passed(
                tampered,
                expected_model_fingerprint=_MODEL_SHA,
            )
        elif key == "result_fingerprint":
            assert not reservation_evidence_passed(
                tampered,
                expected_result_fingerprint=_RESULT_SHA,
            )
        elif key == "rows":
            assert not reservation_evidence_passed(tampered, expected_rows=101)
        elif key in {"status", "result_status"}:
            assert not reservation_evidence_passed(tampered)
    assert not reservation_evidence_passed(None)
    assert not ledger.evidence_matches(None)


def test_recreated_database_cannot_validate_old_evidence(tmp_path: Path) -> None:
    path = tmp_path / "recreated.sqlite3"
    ledger = TerminalHoldoutLedger(path)
    reserved = _reserve(ledger)
    finalized = ledger.finalize(
        str(reserved["reservation_id"]),
        result_status="accepted",
        result_fingerprint=_RESULT_SHA,
    )
    path.unlink()

    assert TerminalHoldoutLedger(path).reservation(str(reserved["reservation_id"])) is None
    assert not TerminalHoldoutLedger(path).evidence_matches(finalized)
    assert not path.exists()


def test_schema_identity_mismatch_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "schema.sqlite3"
    ledger = TerminalHoldoutLedger(path)
    reserved = _reserve(ledger)
    with sqlite3.connect(path) as connection:
        connection.execute(
            "UPDATE governance_metadata SET value = 'future-schema' WHERE key = 'schema_version'"
        )

    with pytest.raises(TerminalHoldoutLedgerError, match="unsupported"):
        ledger.reservation(str(reserved["reservation_id"]))
