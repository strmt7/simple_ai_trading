from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from simple_ai_trading import reconciliation
from simple_ai_trading.positions import OpenPosition, PositionsStore
from simple_ai_trading.reconciliation import exchange_exposures_from_account, reconcile_account_positions
from simple_ai_trading.types import RuntimeConfig


def _position(
    *,
    symbol: str = "BTCUSDC",
    side: str = "LONG",
    qty: float = 0.25,
    dry_run: bool = False,
    verified: bool = True,
) -> OpenPosition:
    position_id = f"{symbol}-{side}"
    return OpenPosition(
        id=position_id,
        symbol=symbol,
        market_type="futures",
        side=side,
        qty=qty,
        entry_price=100.0,
        leverage=2.0,
        opened_at_ms=1,
        notional=qty * 100.0,
        dry_run=dry_run,
        open_client_order_id=f"sait-o-{position_id}" if verified and not dry_run else "",
        open_exchange_order_id="12345" if verified and not dry_run else "",
        exchange_status="FILLED" if verified and not dry_run else "local",
    )


def test_reconcile_rejects_tolerance_outside_float_range(tmp_path: Path) -> None:
    store = PositionsStore(root=tmp_path)
    with pytest.raises(
        ValueError, match="quantity tolerance must be finite and nonnegative"
    ):
        reconcile_account_positions(
            {"positions": []},
            RuntimeConfig(market_type="futures"),
            store,
            quantity_tolerance=10**400,
        )
    assert list(tmp_path.iterdir()) == []


def test_reconcile_blocks_an_unrepresentable_exchange_notional(tmp_path: Path) -> None:
    account = {
        "positions": [
            {"symbol": "BTCUSDC", "positionAmt": "1e308", "entryPrice": "1e308"}
        ]
    }
    runtime = RuntimeConfig(market_type="futures")
    report = reconcile_account_positions(account, runtime, PositionsStore(tmp_path))

    assert not report.ok
    assert report.invalid_account_payload_count == 1
    assert report.exchange_exposures == []
    assert (
        report.mismatches[0].reason
        == "account_payload_invalid:futures_notional_outside_numeric_range"
    )
    json.dumps(report.asdict(), allow_nan=False)
    with pytest.raises(ValueError, match="futures_notional_outside_numeric_range"):
        exchange_exposures_from_account(account, runtime, [])
    assert list(tmp_path.iterdir()) == []


def test_reconcile_blocks_an_unrepresentable_local_quantity_total(
    tmp_path: Path,
) -> None:
    store = PositionsStore(tmp_path)
    first = replace(_position(), qty=1e308, entry_price=1.0, notional=1e308)
    second = replace(
        first,
        id="second",
        open_client_order_id="sait-o-second",
        open_exchange_order_id="23456",
    )
    store.record_open(first)
    store.record_open(second)
    retained = store.open_path.read_bytes()

    runtime = RuntimeConfig(market_type="futures")
    report = reconcile_account_positions({"positions": []}, runtime, store)

    assert not report.ok
    assert report.ledger_integrity_error_count == 1
    assert (
        report.mismatches[0].reason
        == "local_ledger_integrity_failed:quantity_outside_numeric_range:BTCUSDC:LONG"
    )
    json.dumps(report.asdict(), allow_nan=False)
    assert store.open_path.read_bytes() == retained


def test_reconcile_futures_matches_live_local_position(tmp_path: Path) -> None:
    store = PositionsStore(root=tmp_path)
    store.record_open(_position(qty=0.5))
    account = {
        "positions": [
            {"symbol": "BTCUSDC", "positionAmt": "0.50000000", "entryPrice": "100", "notional": "50"},
            {"symbol": "ETHUSDC", "positionAmt": "0", "entryPrice": "0"},
        ]
    }

    report = reconcile_account_positions(
        account,
        RuntimeConfig(symbol="BTCUSDC", symbols=("BTCUSDC",), market_type="futures"),
        store,
    )

    assert report.ok is True
    assert report.local_live_open_count == 1
    assert report.exchange_exposure_count == 1
    assert report.mismatches == []


@pytest.mark.parametrize(
    "damage,error",
    [
        ("duplicate_field", "open_positions_json_invalid_or_ambiguous"),
        ("duplicate_position", "duplicate_position_id"),
        ("overflow", "non_finite_number=qty"),
    ],
)
def test_reconciliation_rejects_ambiguous_or_unrepresentable_open_inventory(
    tmp_path, damage, error
):
    store = PositionsStore(tmp_path)
    position = asdict(_position())
    rows = [position]
    exchange_qty = "0.25"
    if damage == "duplicate_position":
        rows.append(position)
        exchange_qty = "0.5"
    if damage == "overflow":
        position["qty"] = 10**400
    body = json.dumps(rows)
    if damage == "duplicate_field":
        body = body.replace("[{", '[{"qty": 2, ', 1)
    store.open_path.write_text(body, encoding="utf-8")
    before = store.open_path.read_bytes()

    report = reconcile_account_positions(
        {"positions": [{"symbol": "BTCUSDC", "positionAmt": exchange_qty}]},
        RuntimeConfig(symbol="BTCUSDC", market_type="futures"),
        store,
    )
    assert report.ok is False
    assert report.local_live_open_count == 0
    assert report.exchange_exposure_count == 1
    assert report.ledger_integrity_error_count == 1
    assert len(report.mismatches) == 1
    assert any(error in mismatch.reason for mismatch in report.mismatches)
    assert store.open_path.read_bytes() == before
    assert not store.opening_intents.path.exists()


def test_reconciliation_separates_matching_quantities_in_different_markets(tmp_path):
    store = PositionsStore(tmp_path)
    store.record_open(replace(_position(), market_type="spot"))
    report = reconcile_account_positions(
        {"positions": [{"symbol": "BTCUSDC", "positionAmt": "0.25"}]},
        RuntimeConfig(symbol="BTCUSDC", market_type="futures"),
        store,
    )
    assert report.ok is False
    assert report.local_live_open_count == report.exchange_exposure_count == 1
    assert {mismatch.reason for mismatch in report.mismatches} == {
        "local_position_market_mismatch",
        "exchange_exposure_without_local_position",
    }


def test_reconcile_detects_exchange_only_futures_exposure(tmp_path: Path) -> None:
    store = PositionsStore(root=tmp_path)
    account = {"positions": [{"symbol": "BTCUSDC", "positionAmt": "-0.25", "entryPrice": "100", "notional": "-25"}]}

    report = reconcile_account_positions(
        account,
        RuntimeConfig(symbol="BTCUSDC", symbols=("BTCUSDC",), market_type="futures"),
        store,
    )

    assert report.ok is False
    assert len(report.mismatches) == 1
    mismatch = report.mismatches[0]
    assert mismatch.symbol == "BTCUSDC"
    assert mismatch.side == "SHORT"
    assert mismatch.reason == "exchange_exposure_without_local_position"
    assert mismatch.exchange_qty == 0.25


def test_reconcile_detects_local_only_live_position(tmp_path: Path) -> None:
    store = PositionsStore(root=tmp_path)
    store.record_open(_position(qty=0.1))

    report = reconcile_account_positions(
        {"positions": []},
        RuntimeConfig(symbol="BTCUSDC", symbols=("BTCUSDC",), market_type="futures"),
        store,
    )

    assert report.ok is False
    assert report.mismatches[0].reason == "local_position_without_exchange_exposure"
    assert report.mismatches[0].local_qty == 0.1


def test_reconcile_rejects_matching_live_position_without_bot_ownership(tmp_path: Path) -> None:
    store = PositionsStore(root=tmp_path)
    store.record_open(_position(qty=0.5, verified=False))
    account = {
        "positions": [
            {"symbol": "BTCUSDC", "positionAmt": "0.50000000", "entryPrice": "100", "notional": "50"},
        ]
    }

    report = reconcile_account_positions(
        account,
        RuntimeConfig(symbol="BTCUSDC", symbols=("BTCUSDC",), market_type="futures"),
        store,
    )

    reasons = [mismatch.reason for mismatch in report.mismatches]
    assert report.ok is False
    assert report.unverified_local_position_count == 1
    assert report.stale_local_position_count == 1
    assert "exchange_exposure_without_local_position" in reasons
    assert any(reason.startswith("local_position_without_bot_ownership:") for reason in reasons)


def test_reconcile_ignores_paper_positions_but_warns(tmp_path: Path) -> None:
    store = PositionsStore(root=tmp_path)
    store.record_open(_position(qty=0.1, dry_run=True))

    report = reconcile_account_positions(
        {"positions": []},
        RuntimeConfig(symbol="BTCUSDC", symbols=("BTCUSDC",), market_type="futures"),
        store,
    )

    assert report.ok is True
    assert report.local_paper_open_count == 1
    assert report.warnings == ["paper_positions_ignored=1"]


def test_reconcile_rejects_malformed_futures_account_payload(tmp_path: Path) -> None:
    store = PositionsStore(root=tmp_path)

    report = reconcile_account_positions(
        {"assets": [{"asset": "USDC", "availableBalance": "1000"}]},
        RuntimeConfig(symbol="BTCUSDC", symbols=("BTCUSDC",), market_type="futures"),
        store,
    )

    assert report.ok is False
    assert report.invalid_account_payload_count == 1
    assert report.warnings == ["futures_positions_missing_or_not_list"]
    assert report.mismatches[0].reason == "account_payload_invalid:futures_positions_missing_or_not_list"


def test_reconcile_rejects_malformed_spot_account_payload(tmp_path: Path) -> None:
    store = PositionsStore(root=tmp_path)

    report = reconcile_account_positions(
        {"positions": []},
        RuntimeConfig(symbol="BTCUSDC", symbols=("BTCUSDC",), market_type="spot", quote_asset="USDC"),
        store,
    )

    assert report.ok is False
    assert report.invalid_account_payload_count == 1
    assert report.warnings == ["spot_balances_missing_or_not_list"]
    assert report.mismatches[0].reason == "account_payload_invalid:spot_balances_missing_or_not_list"


def test_spot_reconciliation_rejects_an_unsupported_quote_scope(tmp_path: Path) -> None:
    store = PositionsStore(tmp_path)
    runtime = RuntimeConfig(market_type="spot", quote_asset="EUR")
    account = {"balances": [{"asset": "BTC", "free": "0.1", "locked": "0.05"}]}

    with pytest.raises(ValueError, match="spot_reconciliation_quote_unsupported"):
        exchange_exposures_from_account(account, runtime, [])

    result = reconcile_account_positions(account, runtime, store)

    assert not result.ok
    assert result.exchange_exposures == []
    assert result.external_exchange_exposure_count == 0
    assert result.invalid_account_payload_count == 0
    assert [item.reason for item in result.mismatches] == [
        "spot_reconciliation_quote_unsupported"
    ]
    assert result.warnings == ["spot_reconciliation_quote_unsupported"]


def test_spot_reconciliation_uses_one_account_validation(
    tmp_path: Path, monkeypatch
) -> None:
    store = PositionsStore(tmp_path)
    runtime = RuntimeConfig(market_type="spot", quote_asset="USDT")
    account = {"balances": [{"asset": "BTC", "free": "0.125", "locked": "0.125"}]}
    observations = []
    validate = reconciliation.account_quantity_rejection

    def record_validation(payload, market_type):
        observations.append((payload, market_type))
        return validate(payload, market_type)

    monkeypatch.setattr(reconciliation, "account_quantity_rejection", record_validation)

    report = reconcile_account_positions(account, runtime, store)

    assert observations == [(account, "spot")]
    assert report.symbols_checked == ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    assert [(item.symbol, item.qty) for item in report.exchange_exposures] == [
        ("BTCUSDT", 0.25)
    ]
    assert not report.ok
    assert report.external_exchange_exposure_count == 1


def test_reconcile_rejects_non_mapping_account_payload(tmp_path: Path) -> None:
    store = PositionsStore(root=tmp_path)

    report = reconcile_account_positions(
        ["not", "an", "account"],
        RuntimeConfig(symbol="BTCUSDC", symbols=("BTCUSDC",), market_type="futures"),
        store,
    )

    assert report.ok is False
    assert report.invalid_account_payload_count == 1
    assert report.warnings == ["account_payload_not_mapping"]
    assert report.mismatches[0].reason == "account_payload_invalid:account_payload_not_mapping"


def test_reconcile_rejects_corrupt_open_position_ledger(tmp_path: Path) -> None:
    store = PositionsStore(root=tmp_path)
    store.open_path.parent.mkdir(parents=True, exist_ok=True)
    store.open_path.write_text("{", encoding="utf-8")

    report = reconcile_account_positions(
        {"positions": []},
        RuntimeConfig(symbol="BTCUSDC", symbols=("BTCUSDC",), market_type="futures"),
        store,
    )

    assert report.ok is False
    assert report.local_open_count == 0
    assert report.ledger_integrity_error_count == 1
    assert report.warnings[0].startswith(
        "local_ledger_integrity_failed:open_positions_json_invalid"
    )
    assert report.mismatches[0].reason.startswith(
        "local_ledger_integrity_failed:open_positions_json_invalid"
    )


def test_reconcile_rejects_unknown_open_position_ledger_fields(tmp_path: Path) -> None:
    store = PositionsStore(root=tmp_path)
    store.open_path.parent.mkdir(parents=True, exist_ok=True)
    entry = asdict(_position(qty=0.5))
    entry["manual_qty_override"] = 0.5
    store.open_path.write_text(json.dumps([entry]), encoding="utf-8")

    report = reconcile_account_positions(
        {"positions": []},
        RuntimeConfig(symbol="BTCUSDC", symbols=("BTCUSDC",), market_type="futures"),
        store,
    )

    assert report.ok is False
    assert report.local_open_count == 0
    assert report.ledger_integrity_error_count == 1
    assert "unknown_fields=manual_qty_override" in report.mismatches[0].reason


def test_spot_account_exposure_uses_base_asset_for_runtime_symbols() -> None:
    exposures = exchange_exposures_from_account(
        {
            "balances": [
                {"asset": "BTC", "free": "0.2", "locked": "0.1"},
                {"asset": "USDC", "free": "1000", "locked": "0"},
                {"asset": "ALT", "free": "10", "locked": "0"},
            ]
        },
        RuntimeConfig(symbol="BTCUSDC", symbols=("BTCUSDC",), market_type="spot", quote_asset="USDC"),
        [],
    )

    assert len(exposures) == 1
    assert exposures[0].symbol == "BTCUSDC"
    assert exposures[0].side == "LONG"
    assert abs(exposures[0].qty - 0.3) < 1e-12
