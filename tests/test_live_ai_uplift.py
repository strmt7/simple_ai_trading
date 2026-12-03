from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sqlite3

import pytest

from simple_ai_trading import cli
from simple_ai_trading.live_ai_assist import (
    LEGACY_LIVE_AI_ENTRY_AUDIT_SCHEMA_VERSION,
    LEGACY_LIVE_AI_ENTRY_CASE_SCHEMA_VERSION,
    LIVE_AI_ENTRY_AUDIT_SCHEMA_VERSION,
    LIVE_AI_ENTRY_CASE_SCHEMA_VERSION,
    LiveAIEntryDecision,
    build_live_ai_entry_case,
    load_live_ai_entry_audit,
)
from simple_ai_trading.live_ai_uplift import (
    assess_live_ai_shadow_uplift,
    load_one_second_trade_paths,
)
from simple_ai_trading.positions import ClosedTrade


_MODEL_DIGEST = "a" * 64
_MODEL_NAME = "qwen3:14b"
_MODEL_METADATA_DIGEST = "c" * 64
_MODEL_PARAMETER_COUNT = 14_000_000_000
_MODEL_PARAMETER_SIZE = "14.0B"
_TERMINAL_FINGERPRINT = "b" * 64
_DAY_MS = 86_400_000


def _approval_evidence() -> dict[str, object]:
    return {
        "risk": {"regime": "trend"},
        "proposal": {
            "after_cost_payoff": {
                "schema_version": "active-after-cost-payoff-evidence-v1",
                "available": True,
                "proposal_side": "LONG",
                "proposal_support_count": 1,
                "validated_support_count": 1,
                "minimum_supporting_validation_rows": 80,
                "minimum_supporting_validation_after_cost_edge_bps": 2.5,
                "proposal_value_weight_coverage": 1.0,
                "weighted_proposal_expected_after_cost_bps": 3.2,
            }
        },
        "cost_model": {
            "configured_round_trip_cost_floor_bps": 13.0,
            "model_gross_label_barrier_bps": 15.0,
        },
        "model_validation": {
            "available": True,
            "probability_calibration": {
                "sample_count": 128,
                "brier_after": 0.20,
                "ece_after": 0.10,
            },
            "selection_risk": {"passed": True, "effective_trials": 24},
            "labeling": {
                "available": True,
                "gross_label_barrier_bps": 15.0,
            },
            "terminal_holdout": {
                "passed": True,
                "accepted": True,
                "liquidation_events": 0,
                "mean_after_cost_sample_return_bps": 2.0,
                "bootstrap_lower_mean_return": 0.0001,
                "market_edge": {
                    "accepted": True,
                    "sample_count": 40,
                    "minimum_sample_count": 6,
                    "financial_sanity_allowed": True,
                },
            },
            "execution_validation": {
                "passed": True,
                "walk_forward_passed": True,
                "stress_passed": True,
                "temporal_passed": True,
                "portfolio_passed": True,
                "microstructure_passed": True,
                "microstructure_seconds": 1_728_000,
                "microstructure_sequence_gaps": 0,
            },
        },
    }


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
        allow_nan=False,
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _case(
    observed_at_ms: int,
    *,
    model_name: str = _MODEL_NAME,
    model_parameter_count: int = _MODEL_PARAMETER_COUNT,
    model_parameter_size: str = _MODEL_PARAMETER_SIZE,
):
    return build_live_ai_entry_case(
        symbol="BTCUSDT",
        market_type="futures",
        interval="15m",
        observed_at_ms=observed_at_ms,
        proposed_side="LONG",
        ml_confidence=0.7,
        maximum_risk_multiplier=0.4,
        model_name=model_name,
        model_digest=_MODEL_DIGEST,
        model_metadata_sha256=_MODEL_METADATA_DIGEST,
        model_parameter_count=model_parameter_count,
        model_parameter_size=model_parameter_size,
        terminal_model_fingerprint=_TERMINAL_FINGERPRINT,
        evidence=_approval_evidence(),
    )


def _decision(action: str) -> LiveAIEntryDecision:
    approved = action == "approve"
    return LiveAIEntryDecision(
        action=action,
        risk_multiplier=0.4 if approved else 0.0,
        confidence=0.8,
        reason_codes=("edge_after_costs",) if approved else ("drawdown_risk",),
        summary="Bounded synthetic reviewer evidence.",
        valid=True,
        response_sha256="c" * 64,
        observed_model_digest=_MODEL_DIGEST,
        model_residency_status="gpu_resident",
        prompt_tokens=100,
        output_tokens=20,
    )


def _record(
    case, decision, *, completed_at_ms: int, previous: str
) -> dict[str, object]:
    unsigned = {
        "schema_version": LIVE_AI_ENTRY_AUDIT_SCHEMA_VERSION,
        "previous_record_sha256": previous,
        "completed_at_ms": completed_at_ms,
        "latency_seconds": 0.5,
        "case": case.identity_payload() | {"case_id": case.case_id},
        "decision": decision.asdict(),
        "mode": "shadow_only",
        "trading_authority": False,
    }
    return unsigned | {"record_sha256": _canonical_sha256(unsigned)}


def _legacy_record(
    case,
    decision,
    *,
    completed_at_ms: int,
) -> tuple[dict[str, object], str]:
    legacy_case = case.identity_payload()
    legacy_case["schema_version"] = LEGACY_LIVE_AI_ENTRY_CASE_SCHEMA_VERSION
    for field in (
        "model_name",
        "model_metadata_sha256",
        "model_parameter_count",
        "model_parameter_size",
    ):
        legacy_case.pop(field)
    legacy_case_id = _canonical_sha256(legacy_case)
    unsigned = {
        "schema_version": LEGACY_LIVE_AI_ENTRY_AUDIT_SCHEMA_VERSION,
        "previous_record_sha256": "0" * 64,
        "completed_at_ms": completed_at_ms,
        "latency_seconds": 0.5,
        "case": legacy_case | {"case_id": legacy_case_id},
        "decision": decision.asdict(),
        "mode": "shadow_only",
        "trading_authority": False,
    }
    return unsigned | {"record_sha256": _canonical_sha256(unsigned)}, legacy_case_id


def _trade(
    case, *, opened_at_ms: int, pnl: float, action: str, index: int
) -> ClosedTrade:
    return ClosedTrade(
        id=f"trade-{index:03d}",
        symbol="BTCUSDT",
        market_type="futures",
        side="LONG",
        qty=1.0,
        entry_price=100.0,
        exit_price=100.0 + pnl,
        leverage=1.0,
        opened_at_ms=opened_at_ms,
        closed_at_ms=opened_at_ms + 1_000,
        realized_pnl=pnl,
        realized_pnl_pct=pnl / 100.0,
        fees=0.0,
        reason="model-exit",
        ai_review_mode="shadow_only",
        ai_review_case_id=case.case_id,
        ai_review_status={
            "approve": "shadow_approve",
            "veto": "shadow_veto",
            "cooldown": "shadow_cooldown",
        }[action],
    )


def _one_second_path(trade: ClosedTrade) -> tuple[dict[str, object], ...]:
    start_ms = trade.opened_at_ms // 1_000 * 1_000
    end_ms = trade.closed_at_ms // 1_000 * 1_000
    low = min(trade.entry_price, trade.exit_price)
    high = max(trade.entry_price, trade.exit_price)
    return tuple(
        {
            "timestamp_ms": timestamp_ms,
            "high": high,
            "low": low,
            "source": "synthetic-unit-test-only",
        }
        for timestamp_ms in range(start_ms, end_ms + 1_000, 1_000)
    )


def test_semantic_audit_loader_rejects_rehashed_risk_cap_violation(
    tmp_path: Path,
) -> None:
    case = _case(1_000)
    record = _record(
        case, _decision("approve"), completed_at_ms=2_000, previous="0" * 64
    )
    record["decision"]["risk_multiplier"] = 0.5
    unsigned = dict(record)
    unsigned.pop("record_sha256")
    record["record_sha256"] = _canonical_sha256(unsigned)
    path = tmp_path / "audit.jsonl"
    path.write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="risk bound"):
        load_live_ai_entry_audit(path)


@pytest.mark.parametrize(
    ("field", "count", "message"),
    [
        ("prompt_tokens", 0, "token telemetry is empty"),
        ("prompt_tokens", True, "token telemetry is not integral"),
        ("output_tokens", 3.75, "token telemetry is not integral"),
        ("prompt_tokens", "321", "token telemetry is not integral"),
    ],
)
def test_semantic_audit_loader_rejects_rehashed_invalid_provider_telemetry(
    tmp_path: Path,
    field: str,
    count: object,
    message: str,
) -> None:
    case = _case(1_000)
    record = _record(
        case, _decision("approve"), completed_at_ms=2_000, previous="0" * 64
    )
    record["decision"][field] = count
    unsigned = dict(record)
    unsigned.pop("record_sha256")
    record["record_sha256"] = _canonical_sha256(unsigned)
    path = tmp_path / "audit.jsonl"
    path.write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_live_ai_entry_audit(path)


@pytest.mark.parametrize(
    ("oversized", "message"),
    [(True, "record is too large at line 1"), (False, "blank record at line 1")],
)
def test_audit_reader_bounds_each_line_before_json_decoding(
    tmp_path, monkeypatch, oversized, message
):
    from io import StringIO
    from simple_ai_trading import live_ai_assist

    path = tmp_path / "audit.jsonl"
    path.touch()
    cap = live_ai_assist._MAX_AUDIT_RECORD_BYTES
    calls = []

    class BoundedReader(StringIO):
        def __iter__(self):
            pytest.fail("Audit lines must use an explicit read limit")

        def readline(self, size=-1):
            calls.append(size)
            assert size == cap + 1
            return super().readline(size)

    normal_open = Path.open

    def monitored_open(target, *args, **kwargs):
        if target == path:
            data = "{" + "é" * cap + "\n" if oversized else "\n"
            return BoundedReader(data)
        return normal_open(target, *args, **kwargs)

    monkeypatch.setattr(Path, "open", monitored_open)
    with pytest.raises(ValueError, match=message):
        load_live_ai_entry_audit(path)
    assert calls == [cap + 1]


def test_materializer_rejects_review_completed_after_entry() -> None:
    case = _case(1_000)
    record = _record(case, _decision("veto"), completed_at_ms=4_000, previous="0" * 64)
    trade = _trade(case, opened_at_ms=3_000, pnl=-1.0, action="veto", index=1)
    report = assess_live_ai_shadow_uplift(
        [trade],
        [record],
        initial_capital=1_000.0,
        model_name="qwen3:14b",
        model_parameters_b=14.0,
    )

    assert report["accepted"] is False
    assert report["causally_eligible_trades"] == 0
    assert report["rejection_counts"] == {"review_not_causally_available": 1}
    assert report["trading_authority"] is False
    assert report["profitability_claim"] is False


def test_legacy_audit_remains_readable_but_cannot_authorize_uplift() -> None:
    case = _case(1_000)
    record, legacy_case_id = _legacy_record(
        case,
        _decision("approve"),
        completed_at_ms=2_000,
    )
    trade = replace(
        _trade(case, opened_at_ms=3_000, pnl=1.0, action="approve", index=1),
        ai_review_case_id=legacy_case_id,
    )

    report = assess_live_ai_shadow_uplift(
        [trade],
        [record],
        initial_capital=1_000.0,
        model_name=_MODEL_NAME,
        model_parameters_b=14.0,
    )

    assert report["causally_eligible_trades"] == 0
    assert report["rejection_counts"] == {"legacy_model_identity_unbound": 1}
    assert report["accepted"] is False


def test_materializer_rejects_realized_only_drawdown_evidence() -> None:
    case = _case(1_000)
    record = _record(
        case, _decision("approve"), completed_at_ms=2_000, previous="0" * 64
    )
    trade = _trade(case, opened_at_ms=3_000, pnl=1.0, action="approve", index=1)
    report = assess_live_ai_shadow_uplift(
        [trade],
        [record],
        initial_capital=1_000.0,
        model_name="qwen3:14b",
        model_parameters_b=14.0,
    )

    assert report["accepted"] is False
    assert report["intratrade_path_evidence"]["verified"] is False
    assert "intratrade_path_missing" in report["reasons"]
    assert "intratrade_path_risk_not_verified" in report["reasons"]


@pytest.mark.parametrize(
    "model_name",
    (_MODEL_NAME, "private-finance:latest"),
)
def test_materializer_builds_bound_daily_pairs_and_can_clear_existing_gate(
    tmp_path: Path,
    model_name: str,
) -> None:
    records: list[dict[str, object]] = []
    trades: list[ClosedTrade] = []
    previous = "0" * 64
    start = 1_735_689_600_000
    for index in range(41):
        observed = start + index * 3 * _DAY_MS + 1_000
        completed = observed + 1_000
        opened = completed + 1_000
        is_loss = index < 31
        action = "approve" if index == 30 or not is_loss else "veto"
        pnl = -1.0 if is_loss else 2.0
        case = _case(observed, model_name=model_name)
        record = _record(
            case,
            _decision(action),
            completed_at_ms=completed,
            previous=previous,
        )
        records.append(record)
        previous = str(record["record_sha256"])
        trades.append(
            _trade(
                case,
                opened_at_ms=opened,
                pnl=pnl,
                action=action,
                index=index,
            )
        )
    path = tmp_path / "audit.jsonl"
    path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )
    verified_records = load_live_ai_entry_audit(path)
    intratrade_paths = {trade.id: _one_second_path(trade) for trade in trades}
    report = assess_live_ai_shadow_uplift(
        trades,
        verified_records,
        initial_capital=1_000.0,
        model_name=model_name,
        intratrade_paths=intratrade_paths,
        model_parameters_b=14.0,
    )

    assert report["candidate_trades"] == 41
    assert report["causally_eligible_trades"] == 41
    assert report["causal_coverage"] == 1.0
    assert report["audited_proposals"] == 41
    assert report["matched_proposal_outcomes"] == 41
    assert report["unmatched_proposal_outcomes"] == 0
    assert report["proposal_outcome_coverage"] == 1.0
    assert len(report["matched_periods"]) >= 90
    assert report["uplift"]["baseline"]["realized_pnl"] == pytest.approx(-11.0)
    assert report["uplift"]["ai"]["realized_pnl"] == pytest.approx(19.0)
    assert report["uplift"]["model_parameters_b"] == pytest.approx(14.0)
    assert report["intratrade_path_evidence"]["verified"] is True
    assert report["accepted"] is True
    assert len(report["report_sha256"]) == 64


def test_materializer_rejects_audited_proposal_without_baseline_outcome() -> None:
    first = _case(1_000)
    first_record = _record(
        first,
        _decision("approve"),
        completed_at_ms=2_000,
        previous="0" * 64,
    )
    second = _case(5_000)
    second_record = _record(
        second,
        _decision("veto"),
        completed_at_ms=6_000,
        previous=str(first_record["record_sha256"]),
    )
    trade = _trade(
        first,
        opened_at_ms=3_000,
        pnl=1.0,
        action="approve",
        index=1,
    )

    report = assess_live_ai_shadow_uplift(
        [trade],
        [first_record, second_record],
        initial_capital=1_000.0,
        model_name="qwen3:14b",
        intratrade_paths={trade.id: _one_second_path(trade)},
        model_parameters_b=14.0,
    )

    assert report["accepted"] is False
    assert report["audited_proposals"] == 2
    assert report["matched_proposal_outcomes"] == 1
    assert report["unmatched_proposal_outcomes"] == 1
    assert report["proposal_outcome_coverage"] == 0.5
    assert report["rejection_counts"]["counterfactual_outcome_missing"] == 1
    assert "ai_shadow_proposal_outcomes_incomplete" in report["reasons"]


def test_case_schema_constant_remains_bound_in_audit_fixture() -> None:
    assert _case(1_000).identity_payload()["schema_version"] == (
        LIVE_AI_ENTRY_CASE_SCHEMA_VERSION
    )


def test_one_second_path_loader_is_exact_and_read_only(tmp_path: Path) -> None:
    case = _case(1_000)
    trade = _trade(case, opened_at_ms=3_000, pnl=1.0, action="approve", index=1)
    database = tmp_path / "market.sqlite"
    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            CREATE TABLE candles (
                symbol TEXT NOT NULL,
                market_type TEXT NOT NULL,
                interval TEXT NOT NULL,
                open_time INTEGER NOT NULL,
                high REAL NOT NULL,
                low REAL NOT NULL,
                source TEXT NOT NULL
            )
            """
        )
        connection.executemany(
            "INSERT INTO candles VALUES (?, ?, '1s', ?, ?, ?, ?)",
            [
                ("BTCUSDT", "futures", 3_000, 100.5, 99.5, "verified-source"),
                ("BTCUSDT", "futures", 4_000, 101.5, 100.5, "verified-source"),
            ],
        )
    before = hashlib.sha256(database.read_bytes()).hexdigest()

    paths = load_one_second_trade_paths(database, [trade])

    assert paths[trade.id] == (
        {
            "timestamp_ms": 3_000,
            "high": 100.5,
            "low": 99.5,
            "source": "verified-source",
        },
        {
            "timestamp_ms": 4_000,
            "high": 101.5,
            "low": 100.5,
            "source": "verified-source",
        },
    )
    assert hashlib.sha256(database.read_bytes()).hexdigest() == before


def test_cli_writes_the_same_causal_uplift_report_used_by_windows(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    expected = {
        "accepted": False,
        "causal_coverage": 0.95,
        "causally_eligible_trades": 38,
        "candidate_trades": 40,
        "audited_proposals": 40,
        "matched_proposal_outcomes": 38,
        "matched_periods": [{} for _ in range(12)],
        "reasons": ["paired_observations<30"],
        "uplift": {},
        "trading_authority": False,
        "profitability_claim": False,
    }

    def fake_assessment(**kwargs: object) -> dict[str, object]:
        assert kwargs == {
            "positions_root": tmp_path / "positions",
            "audit_path": tmp_path / "reviews.jsonl",
            "market_db": tmp_path / "market.sqlite",
            "initial_capital": 10_000.0,
            "model_name": "qwen3:14b",
            "model_parameters_b": 14.0,
        }
        return expected

    monkeypatch.setattr(
        "simple_ai_trading.live_ai_uplift.assess_live_ai_shadow_uplift_paths",
        fake_assessment,
    )
    output = tmp_path / "uplift.json"
    result = cli.command_ai_uplift(
        argparse.Namespace(
            positions_root=str(tmp_path / "positions"),
            audit=str(tmp_path / "reviews.jsonl"),
            market_db=str(tmp_path / "market.sqlite"),
            starting_capital=10_000.0,
            model="qwen3:14b",
            model_parameters_b=14.0,
            output=str(output),
            json=False,
        )
    )

    assert result == 2
    assert json.loads(output.read_text(encoding="utf-8")) == expected
    rendered = capsys.readouterr().out
    assert (
        "coverage=95.0% eligible=38/40 proposal_outcomes=38/40 paired_days=12"
        in rendered
    )
    assert "trading_authority=false; profitability_claim=false" in rendered


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("valid", "true"),
        ("risk_multiplier", "0.4"),
        ("confidence", True),
        ("summary", {"text": "A structured object is not a summary."}),
    ],
)
def test_current_audit_loader_rejects_coerced_decision_fields(
    tmp_path, field, replacement
):
    case = _case(1_000)
    record = _record(
        case, _decision("approve"), completed_at_ms=2_000, previous="0" * 64
    )
    record["decision"][field] = replacement
    unsigned = dict(record)
    unsigned.pop("record_sha256")
    record["record_sha256"] = _canonical_sha256(unsigned)
    path = tmp_path / "audit.jsonl"
    path.write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="decision fields have invalid types"):
        load_live_ai_entry_audit(path)


def test_audit_loader_rejects_a_nonscalar_schema_marker(tmp_path):
    case = _case(1_000)
    record = _record(
        case, _decision("approve"), completed_at_ms=2_000, previous="0" * 64
    )
    record["schema_version"] = [record["schema_version"]]
    unsigned = dict(record)
    unsigned.pop("record_sha256")
    record["record_sha256"] = _canonical_sha256(unsigned)
    path = tmp_path / "audit.jsonl"
    path.write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="audit contract is invalid"):
        load_live_ai_entry_audit(path)
