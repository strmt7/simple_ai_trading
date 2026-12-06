from __future__ import annotations

import copy
from datetime import date, timedelta

import pytest

from simple_ai_trading.model_experiment import (
    ChoiceDomain,
    FidelityStage,
    FloatDomain,
    IntegerDomain,
    WindowPerformance,
    apply_successive_halving_stage,
    default_fidelity_stages,
    generate_latin_hypercube_design,
    plan_calendar_windows,
    tape_depth_candidate_design,
    validate_experiment_design_payload,
)


def test_latin_hypercube_is_deterministic_and_stratifies_each_continuous_margin() -> None:
    domains = (
        FloatDomain("learning_rate", 0.01, 0.09),
        IntegerDomain("minimum_leaf_rows", 64, 512, scale="log"),
        ChoiceDomain("feature_set", ("core", "cross_asset", "full")),
    )
    first = generate_latin_hypercube_design(domains, sampled_count=8, seed=41)
    repeated = generate_latin_hypercube_design(domains, sampled_count=8, seed=41)
    changed = generate_latin_hypercube_design(domains, sampled_count=8, seed=42)

    assert first == repeated
    assert first.design_sha256 == repeated.design_sha256
    assert first.design_sha256 != changed.design_sha256
    assert first.trial_burden == 8
    values = [candidate.parameter_map()["learning_rate"] for candidate in first.candidates]
    strata = {
        min(7, int((float(value) - 0.01) / (0.09 - 0.01) * 8))
        for value in values
    }
    assert strata == set(range(8))


def test_tape_depth_design_counts_anchors_and_all_sampled_trials() -> None:
    design = tape_depth_candidate_design("conservative", sampled_count=12, seed=7)

    assert design.anchor_count == 3
    assert design.sampled_count == 12
    assert design.trial_burden == 15
    assert len(design.candidates) == 15
    assert len({candidate.candidate_id for candidate in design.candidates}) == 15
    assert all(
        candidate.parameter_map()["risk_level"] == "conservative"
        for candidate in design.candidates
    )


def test_serialized_design_validation_rejects_candidate_and_fingerprint_drift() -> None:
    payload = tape_depth_candidate_design(
        "conservative",
        sampled_count=6,
        seed=7,
    ).asdict()

    validated = validate_experiment_design_payload(payload)
    assert validated["design_sha256"] == payload["design_sha256"]
    assert validated["trial_burden"] == 9

    changed_candidate = copy.deepcopy(payload)
    changed_candidate["candidates"][0]["parameters"]["horizon_seconds"] = 30  # type: ignore[index]
    with pytest.raises(ValueError, match="identity"):
        validate_experiment_design_payload(changed_candidate)

    changed_hash = copy.deepcopy(payload)
    changed_hash["design_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="fingerprint"):
        validate_experiment_design_payload(changed_hash)


def test_design_rejects_invalid_or_duplicate_anchors() -> None:
    domains = (ChoiceDomain("mode", ("a", "b")), FloatDomain("x", 0.1, 1.0))
    duplicate = {"mode": "a", "x": 0.5}
    with pytest.raises(ValueError, match="duplicate"):
        generate_latin_hypercube_design(
            domains,
            sampled_count=2,
            seed=1,
            anchors=(duplicate, duplicate),
        )
    with pytest.raises(ValueError, match="outside"):
        generate_latin_hypercube_design(
            domains,
            sampled_count=2,
            seed=1,
            anchors=({"mode": "invalid", "x": 0.5},),
        )


def test_calendar_window_plan_is_precommitted_spread_and_non_overlapping() -> None:
    first = date(2020, 1, 1)
    periods = [(first + timedelta(days=offset)).isoformat() for offset in range(120)]
    mapping = {symbol: periods for symbol in ("BTCUSDT", "ETHUSDT", "SOLUSDT")}

    windows = plan_calendar_windows(
        mapping,
        window_days=7,
        windows_per_symbol=3,
        seed=11,
    )
    repeated = plan_calendar_windows(
        mapping,
        window_days=7,
        windows_per_symbol=3,
        seed=11,
    )

    assert windows == repeated
    assert len(windows) == 9
    for symbol in mapping:
        selected = [item for item in windows if item.symbol == symbol]
        assert len(selected) == 3
        ranges = [
            (
                date.fromisoformat(item.first_period),
                date.fromisoformat(item.last_period),
            )
            for item in selected
        ]
        assert all((end - start).days == 6 for start, end in ranges)
        assert all(
            left[1] < right[0] or right[1] < left[0]
            for index, left in enumerate(ranges)
            for right in ranges[index + 1 :]
        )


def _stage() -> FidelityStage:
    return FidelityStage(
        name="screen",
        role="viability_screen",
        keep_fraction=0.50,
        minimum_survivors=1,
        minimum_windows=2,
        minimum_symbols=2,
        minimum_closed_trades=10,
        minimum_trades_per_day=1.0,
        minimum_window_pass_rate=0.50,
        minimum_expectancy_bps=0.0,
        minimum_profit_factor=1.0,
        maximum_drawdown_bps=100.0,
        maximum_consecutive_losses=5,
        maximum_side_share=0.80,
    )


def _performance(
    candidate_id: str,
    symbol: str,
    *,
    wins: float,
    losses: float,
    liquidation_events: int = 0,
    cost_coverage: float = 1.0,
    source_verified: bool = True,
) -> WindowPerformance:
    return WindowPerformance(
        candidate_id=candidate_id,
        stage_name="screen",
        window_id=f"{candidate_id}-{symbol}",
        symbol=symbol,
        calendar_days=2.0,
        closed_trades=10,
        winning_net_bps=wins,
        losing_net_bps_abs=losses,
        max_drawdown_bps=20.0,
        max_consecutive_losses=3,
        long_trades=5,
        short_trades=5,
        liquidation_events=liquidation_events,
        cost_model_coverage_ratio=cost_coverage,
        source_verified=source_verified,
    )


def test_successive_halving_applies_hard_risk_gates_and_counts_every_trial() -> None:
    design = generate_latin_hypercube_design(
        (FloatDomain("x", 0.0, 1.0),),
        sampled_count=6,
        seed=3,
    )
    candidates = design.candidates
    results: list[WindowPerformance] = []
    for index, candidate in enumerate(candidates):
        options = {"wins": 30.0 - index, "losses": 10.0}
        if index == 3:
            options["liquidation_events"] = 1
        if index == 4:
            options["cost_coverage"] = 0.99
        if index == 5:
            options.update({"wins": 5.0, "losses": 20.0})
        for symbol in ("BTCUSDT", "ETHUSDT"):
            results.append(_performance(candidate.candidate_id, symbol, **options))

    decision = apply_successive_halving_stage(
        _stage(),
        candidates,
        results,
        prior_trial_burden=7,
    )
    repeated = apply_successive_halving_stage(
        _stage(),
        candidates,
        results,
        prior_trial_burden=7,
    )

    assert decision == repeated
    assert decision.candidate_count == 6
    assert decision.window_evaluation_count == 12
    assert decision.cumulative_trial_burden == 13
    assert len(decision.survivor_ids) == 2
    assert decision.survivor_ids == tuple(
        candidate.candidate_id for candidate in candidates[:2]
    )
    assert decision.authorization == "research_only_no_trading_authority"
    assert decision.terminal_holdout_consumed is False
    assert "liquidation_events>0" in decision.diagnostics[3].reasons
    assert "execution_cost_coverage_incomplete" in decision.diagnostics[4].reasons
    assert decision.diagnostics[5].passed_hard_gates is False


def test_stage_rejects_duplicate_results_and_terminal_role() -> None:
    design = generate_latin_hypercube_design(
        (FloatDomain("x", 0.0, 1.0),),
        sampled_count=1,
        seed=3,
    )
    result = _performance(design.candidates[0].candidate_id, "BTCUSDT", wins=20.0, losses=5.0)
    with pytest.raises(ValueError, match="duplicate"):
        apply_successive_halving_stage(_stage(), design.candidates, [result, result])
    with pytest.raises(ValueError, match="terminal"):
        FidelityStage(
            **{**_stage().__dict__, "role": "terminal"},
        )


def test_default_fidelity_stages_preserve_risk_order_without_authority() -> None:
    conservative = default_fidelity_stages("conservative")
    regular = default_fidelity_stages("regular")
    aggressive = default_fidelity_stages("aggressive")

    assert [stage.role for stage in conservative] == [
        "viability_screen",
        "selection",
        "prequential",
        "full_validation",
    ]
    assert all(
        conservative[index].maximum_drawdown_bps
        < regular[index].maximum_drawdown_bps
        < aggressive[index].maximum_drawdown_bps
        for index in range(4)
    )


def test_calendar_window_planner_preserves_gaps_and_duplicate_periods():
    from simple_ai_trading.model_experiment import _contiguous_windows

    first = date(2020, 1, 1)
    periods = [
        (first + timedelta(days=offset)).isoformat()
        for offset in (8, 2, 1, 0, 1, 9, 10, 11, 20)
    ]
    expected = [(0, 2), (8, 10), (9, 11)]
    assert _contiguous_windows(periods, 3) == [
        (first + timedelta(days=left), first + timedelta(days=right))
        for left, right in expected
    ]
    windows = plan_calendar_windows(
        {"BTCUSDT": periods}, window_days=3, windows_per_symbol=2, seed=19
    )
    assert [(item.first_period, item.last_period) for item in windows] == [
        ("2020-01-01", "2020-01-03"),
        ("2020-01-09", "2020-01-11"),
    ]


def test_calendar_window_planner_handles_unrepresentable_candidate_end():
    from simple_ai_trading.model_experiment import _contiguous_windows

    periods = ("9999-12-30", "9999-12-31")
    assert _contiguous_windows(periods, 2) == [(date(9999, 12, 30), date.max)]
    assert _contiguous_windows(periods, 10**20) == []
    with pytest.raises(ValueError, match="too few contiguous periods"):
        plan_calendar_windows(
            {"BTCUSDT": periods}, window_days=3, windows_per_symbol=1, seed=1
        )


def test_calendar_window_planner_rejects_insufficient_nonoverlap():
    periods = ("2020-01-01", "2020-01-02", "2020-01-03")
    with pytest.raises(ValueError, match="cannot supply 2 non-overlapping windows"):
        plan_calendar_windows(
            {"BTCUSDT": periods}, window_days=2, windows_per_symbol=2, seed=1
        )


def test_experiment_evidence_uses_shared_exact_canonical_fingerprint():
    from simple_ai_trading.json_contract import canonical_json_sha256
    from simple_ai_trading.model_experiment import _canonical_sha256

    assert _canonical_sha256 is canonical_json_sha256


@pytest.mark.parametrize(
    "factory",
    [
        lambda: FloatDomain(True, 0.0, 1.0),
        lambda: FloatDomain("x", False, 1.0),
        lambda: FloatDomain("x", 0, 10**400),
        lambda: FloatDomain("x", 0.0, 1.0, scale=[]),
        lambda: IntegerDomain(1, 0, 3),
        lambda: IntegerDomain("x", False, 3),
        lambda: IntegerDomain("x", 0.0, 3),
        lambda: IntegerDomain("x", 0, 3, scale=[]),
        lambda: ChoiceDomain(False, ("x",)),
        lambda: ChoiceDomain("x", ["x"]),
        lambda: ChoiceDomain("x", (float("nan"),)),
        lambda: ChoiceDomain("x", ([],)),
        lambda: ChoiceDomain("x", (1, True)),
    ],
)
def test_experiment_native_domains_reject_coercive_registration(factory):
    with pytest.raises(ValueError):
        factory()


def test_experiment_native_domain_membership_preserves_choice_type():
    assert ChoiceDomain("choice", (1,)).accepts(1)
    assert not ChoiceDomain("choice", (1,)).accepts(True)
    assert not ChoiceDomain("choice", (1,)).accepts(1.0)
    assert ChoiceDomain("choice", (True,)).accepts(True)
    assert not ChoiceDomain("choice", (True,)).accepts(1)
    assert not ChoiceDomain("choice", ("1",)).accepts(1)
    assert not FloatDomain("x", 0, 1).accepts(True)
    assert not FloatDomain("x", 0, 1).accepts(10**400)
    assert not IntegerDomain("x", 0, 10).accepts(1.0)


@pytest.mark.parametrize(
    "options",
    [
        {"sampled_count": True},
        {"sampled_count": 1.0},
        {"sampled_count": "1"},
        {"seed": 1.0},
        {"seed": False},
    ],
)
def test_experiment_design_requires_native_generation_controls(options):
    with pytest.raises(ValueError, match="native integers"):
        generate_latin_hypercube_design(
            (FloatDomain("x", 0.0, 1.0),), **({"sampled_count": 1, "seed": 1} | options)
        )


def test_experiment_design_requires_registered_domains():
    with pytest.raises(ValueError, match="registered parameter domains"):
        generate_latin_hypercube_design((object(),), sampled_count=1, seed=1)


@pytest.mark.parametrize("risk", [True, 1, None])
def test_experiment_risk_profile_requires_native_string(risk):
    with pytest.raises(ValueError, match="native string"):
        tape_depth_candidate_design(risk)
    with pytest.raises(ValueError, match="native string"):
        default_fidelity_stages(risk)


@pytest.mark.parametrize(
    "change",
    [{"window_days": 2.0}, {"windows_per_symbol": True}, {"seed": "1"}],
)
def test_experiment_calendar_requires_native_controls(change):
    with pytest.raises(ValueError, match="native integer"):
        plan_calendar_windows(
            {"BTCUSDT": ["2020-01-01", "2020-01-02"]},
            **({"window_days": 2, "windows_per_symbol": 1, "seed": 1} | change),
        )


@pytest.mark.parametrize(
    "name, value",
    [
        ("seed", "7"),
        ("anchor_count", 3.0),
        ("sampled_count", "6"),
        ("trial_burden", 9.0),
    ],
)
def test_serialized_experiment_requires_exact_native_counts(name, value):
    payload = tape_depth_candidate_design(
        "conservative", sampled_count=6, seed=7
    ).asdict()
    payload[name] = value
    with pytest.raises(ValueError, match="native integers"):
        validate_experiment_design_payload(payload)


def test_serialized_experiment_requires_native_candidate_index():
    payload = tape_depth_candidate_design(
        "conservative", sampled_count=6, seed=7
    ).asdict()
    payload["candidates"][0]["design_index"] = False
    with pytest.raises(ValueError, match="candidate structure"):
        validate_experiment_design_payload(payload)


def _rehash_design(payload):
    from simple_ai_trading.json_contract import canonical_json_sha256

    payload["design_sha256"] = canonical_json_sha256(
        {
            name: payload[name]
            for name in ("contract", "seed", "sampling_method", "domains", "candidates")
        }
    )


@pytest.mark.parametrize(
    "domain",
    [
        {"name": 1, "choices": [1]},
        {"name": "x", "choices": [1, True]},
        {"name": "x", "choices": [{"not": "scalar"}]},
        {"name": "x", "choices": [1], "extra": 1},
        {"name": "x", "lower": False, "upper": 1, "scale": "linear"},
        {"name": "x", "lower": "0", "upper": 1, "scale": "linear"},
        {"name": "x", "lower": 0, "upper": 10**400, "scale": "linear"},
        {"name": "x", "lower": 0, "upper": 1, "scale": "log"},
    ],
)
def test_serialized_experiment_rejects_invalid_native_domain(domain):
    payload = generate_latin_hypercube_design(
        (ChoiceDomain("x", (1,)),), sampled_count=1, seed=1
    ).asdict()
    payload["domains"] = [domain]
    _rehash_design(payload)
    with pytest.raises(ValueError, match="domain"):
        validate_experiment_design_payload(payload)


def test_serialized_experiment_rejects_rehashed_cross_type_choice():
    from simple_ai_trading.json_contract import canonical_json_sha256

    payload = generate_latin_hypercube_design(
        (ChoiceDomain("x", (1,)),), sampled_count=1, seed=1
    ).asdict()
    candidate = payload["candidates"][0]
    candidate["parameters"]["x"] = True
    candidate["candidate_id"] = canonical_json_sha256(
        {"contract": payload["contract"], "parameters": candidate["parameters"]}
    )
    _rehash_design(payload)
    with pytest.raises(ValueError, match="outside a choice domain"):
        validate_experiment_design_payload(payload)


def test_serialized_experiment_rejects_numeric_candidate_outside_native_range():
    from simple_ai_trading.json_contract import canonical_json_sha256

    payload = generate_latin_hypercube_design(
        (FloatDomain("x", 0.0, 1.0),), sampled_count=1, seed=1
    ).asdict()
    candidate = payload["candidates"][0]
    candidate["parameters"]["x"] = 10**400
    candidate["candidate_id"] = canonical_json_sha256(
        {"contract": payload["contract"], "parameters": candidate["parameters"]}
    )
    _rehash_design(payload)
    with pytest.raises(ValueError, match="outside a numeric domain"):
        validate_experiment_design_payload(payload)


@pytest.mark.parametrize(
    "change",
    [
        {"name": True},
        {"role": []},
        {"minimum_survivors": True},
        {"minimum_windows": 2.0},
        {"minimum_symbols": -1},
        {"keep_fraction": float("nan")},
        {"keep_fraction": 0.0},
        {"minimum_window_pass_rate": 1.1},
        {"maximum_side_share": 0.4},
        {"minimum_trades_per_day": -1.0},
        {"minimum_profit_factor": -1.0},
        {"maximum_drawdown_bps": float("inf")},
        {"minimum_expectancy_bps": "0"},
    ],
)
def test_experiment_fidelity_stage_rejects_invalid_native_gates(change):
    with pytest.raises(ValueError):
        FidelityStage(**(_stage().__dict__ | change))


@pytest.mark.parametrize(
    "change",
    [
        {"calendar_days": "2"},
        {"winning_net_bps": 10**400},
        {"losing_net_bps_abs": float("nan")},
        {"max_drawdown_bps": True},
        {"closed_trades": 10.0},
        {"closed_trades": 2**63},
        {"max_consecutive_losses": 11},
        {"long_trades": 4},
        {"short_trades": False},
        {"liquidation_events": -1},
        {"source_verified": 1},
        {"error": False},
        {"candidate_id": True},
        {"symbol": " "},
    ],
)
def test_experiment_window_rejects_invalid_native_metrics(change):
    result = _performance("candidate", "BTCUSDT", wins=20.0, losses=5.0)
    with pytest.raises(ValueError):
        WindowPerformance(**(result.__dict__ | change)).validate()


@pytest.mark.parametrize(
    "change",
    [
        {"stage": {}},
        {"prior_trial_burden": True},
        {"prior_trial_burden": -1},
        {"candidates": [object()]},
        {"results": [{}]},
    ],
)
def test_experiment_stage_rejects_invalid_boundary_records(change):
    design = generate_latin_hypercube_design(
        (FloatDomain("x", 0.0, 1.0),), sampled_count=1, seed=3
    )
    result = _performance(
        design.candidates[0].candidate_id, "BTCUSDT", wins=20.0, losses=5.0
    )
    options = dict(stage=_stage(), candidates=design.candidates, results=[result])
    with pytest.raises(ValueError):
        apply_successive_halving_stage(**(options | change))


def test_experiment_stage_requires_native_candidate_digest():
    from dataclasses import replace

    design = generate_latin_hypercube_design(
        (FloatDomain("x", 0.0, 1.0),), sampled_count=1, seed=3
    )
    mutant = replace(
        design.candidates[0], candidate_id=design.candidates[0].candidate_id.upper()
    )
    with pytest.raises(ValueError, match="unique"):
        apply_successive_halving_stage(_stage(), (mutant,), ())


@pytest.mark.parametrize("failure", ["aggregate", "factor", "derived"])
def test_experiment_stage_rejects_nonfinite_derived_window_metrics(failure):
    design = generate_latin_hypercube_design(
        (FloatDomain("x", 0.0, 1.0),), sampled_count=1, seed=3
    )
    candidate = design.candidates[0]
    if failure == "aggregate":
        records = [
            _performance(candidate.candidate_id, symbol, wins=1e308, losses=1.0)
            for symbol in ("BTCUSDT", "ETHUSDT")
        ]
    elif failure == "factor":
        records = [
            _performance(candidate.candidate_id, "BTCUSDT", wins=1e308, losses=1e-308)
        ]
    else:
        first = _performance(candidate.candidate_id, "BTCUSDT", wins=20.0, losses=5.0)
        records = [WindowPerformance(**(first.__dict__ | {"calendar_days": 1e-309}))]
    with pytest.raises(ValueError, match="finite"):
        apply_successive_halving_stage(_stage(), design.candidates, records)


@pytest.mark.parametrize("unit", [True, "0.5", float("nan"), float("inf"), 10**400])
def test_experiment_domain_decode_requires_native_finite_unit(unit):
    for domain in (
        FloatDomain("float", 0.0, 1.0),
        IntegerDomain("integer", 0, 3),
        ChoiceDomain("choice", ("a", "b")),
    ):
        with pytest.raises(ValueError, match="finite native"):
            domain.decode(unit)


def test_experiment_domain_decode_retains_finite_extreme_interpolation():
    linear = FloatDomain("linear", -1e308, 1e308)
    assert linear.decode(0.5) == 0.0
    assert linear.decode(0.0) == -1e308
    assert linear.accepts(linear.decode(1.0))

    log = FloatDomain("log", 1e-300, 1e300, scale="log")
    assert log.decode(0.5) == pytest.approx(1.0)
    assert log.accepts(log.decode(0.0))
    assert log.accepts(log.decode(1.0))

    wide = IntegerDomain("wide", -(10**400), 10**400)
    assert wide.decode(0.5) == 0
    assert wide.decode(0.0) == wide.lower
    assert wide.accepts(wide.decode(1.0))

    with pytest.raises(ValueError, match="positive and finite"):
        IntegerDomain("log", 1, 10**400, scale="log")


def test_experiment_float_domain_rejects_absent_representable_sample():
    lower = 2**54 + 1
    upper = lower + 1
    with pytest.raises(ValueError, match="representable sampled value"):
        FloatDomain("no-float", lower, upper).decode(0.5)
    assert FloatDomain("near-float", lower, lower + 3).decode(0.0) == float(lower + 3)
    assert FloatDomain("near-float", 2**54, 2**54 + 1).decode(1.0) == float(2**54)


def test_experiment_domain_handles_rounded_log_upper_and_wide_integer_endpoint():
    import sys

    domain = FloatDomain("upper-log", 1e233, sys.float_info.max, scale="log")
    assert domain.accepts(domain.decode(1.0))
    assert FloatDomain("rounded-upper", 2**54, 2**54 + 3).decode(1.0) == float(2**54)


def test_experiment_domain_linear_integer_grid_retains_exact_endpoints():
    domain = IntegerDomain("linear", 1, 4)
    assert [domain.decode(unit) for unit in (-1.0, 0.25, 0.5, 1.0, 2.0)] == [
        1,
        2,
        3,
        4,
        4,
    ]
