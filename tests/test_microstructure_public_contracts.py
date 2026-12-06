"""Enforce documented public interfaces across the causal model stack."""

from __future__ import annotations

import ast
from importlib.util import find_spec
from pathlib import Path
import re

import pytest


_PUBLIC_MODULES = (
    "microstructure_data",
    "microstructure_validation",
    "microstructure_normalization",
    "microstructure_live",
    "microstructure_shadow",
    "microstructure_runtime",
    "microstructure_features",
    "microstructure_cache",
    "microstructure_warehouse",
    "microstructure_availability",
    "microstructure_model",
    "microstructure_action_policy",
    "microstructure_selective_action_policy",
    "microstructure_shared_action_policy",
    "microstructure_barriers",
    "microstructure_action_architecture",
    "microstructure_architecture",
    "microstructure_prequential",
    "microstructure_walkforward",
    "microstructure_signal_decay",
    "microstructure_outcome_lightgbm",
    "microstructure_outcome_mixture",
    "microstructure_shared_action_lightgbm",
    "microstructure_action_features",
    "microstructure_direction_screen",
    "microstructure_selective_action_lightgbm",
    "microstructure_three_action_lightgbm",
    "lightgbm_backend",
    "probability_calibration",
    "action_hurdle_analysis",
    "action_hurdle_tcn_model",
    "minute_logistic_mixture_tcn_model",
    "minute_logistic_mixture_analysis",
    "barrier_competing_risk_tcn_model",
    "barrier_competing_risk_analysis",
    "json_contract",
    "array_contract",
    "barrier_payoff_data",
    "stop_time_payoff_data",
    "derivatives_hurdle_data",
    "funding_cash_labels",
    "funding_cash",
    "stateful_cash_labels",
    "stateful_cash_replay",
    "stateful_turnover_model",
    "stateful_position_policy",
    "funding_cash_inventory",
    "distributional_tcn_model",
    "stable_distributional_tcn_model",
    "joint_distributional_tcn_model",
    "cost_aware_utility_tcn_model",
    "sequential_action_value_model",
    "impact_absorption_event_model",
    "impact_absorption_event_pretraining",
    "impact_absorption_event_training",
    "paired_action_lightgbm",
    "tape_depth_model",
    "cross_asset_cost_model",
    "cross_asset_cost_data",
    "tape_depth_features",
    "second_flow_data",
    "depth_stress_model",
    "price_discovery_evaluation",
    "tape_depth_cache",
    "price_discovery_model",
    "price_discovery_dataset",
    "price_discovery_spec",
    "tape_depth_prequential",
    "tape_depth_comparison",
    "tape_depth_execution",
    "tape_depth_execution_confirmation",
    "tape_depth_study",
    "model_experiment",
    "depth_stress_screen",
    "depth_stress_evaluation",
    "spot_perpetual_corpus",
    "spot_perpetual_flow",
    "polymarket_btc_history",
    "tick_warehouse_merge",
    "progress_heartbeat",
)
_FUNCTION_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef)


def _contracts(tree: ast.Module):
    for node in tree.body:
        if isinstance(node, _FUNCTION_TYPES) and not node.name.startswith("_"):
            yield node.name, node
        if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            for method in node.body:
                if isinstance(method, _FUNCTION_TYPES) and not method.name.startswith(
                    "_"
                ):
                    yield f"{node.name}.{method.name}", method


@pytest.mark.parametrize("module", _PUBLIC_MODULES)
def test_public_microstructure_contracts_document_every_argument_and_result(module):
    spec = find_spec(f"simple_ai_trading.{module}")
    assert spec and spec.origin
    tree = ast.parse(Path(spec.origin).read_text(encoding="utf-8"))
    checked = 0
    for name, node in _contracts(tree):
        checked += 1
        doc = ast.get_docstring(node)
        assert doc, f"{name}: missing public contract"
        args = [
            arg.arg
            for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
            if arg.arg not in {"self", "cls"}
        ]
        if node.args.vararg:
            args.append(node.args.vararg.arg)
        if node.args.kwarg:
            args.append(node.args.kwarg.arg)
        if args:
            assert "Args:" in doc.splitlines(), f"{name}: missing Args"
            for arg in args:
                assert re.search(rf"^\s+\*{{0,2}}{re.escape(arg)}:", doc, re.M), (
                    f"{name}: missing {arg} argument documentation"
                )
        if node.returns is not None and not (
            isinstance(node.returns, ast.Constant) and node.returns.value is None
        ):
            assert {"Returns:", "Yields:"} & set(doc.splitlines()), (
                f"{name}: missing result documentation"
            )
    assert checked > 0


def test_public_contract_module_inventory_has_no_duplicates() -> None:
    assert len(_PUBLIC_MODULES) == len(set(_PUBLIC_MODULES))
