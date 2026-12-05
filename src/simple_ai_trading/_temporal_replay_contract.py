"""Shared source admission for fixed hypothetical temporal replay events."""

from __future__ import annotations

from dataclasses import dataclass
import math
import sys
from typing import TYPE_CHECKING, Generic, Mapping, Protocol, Sequence, TypeVar

import numpy as np

from .cross_asset_cost_data import MINUTE_MS, SYMBOLS
from .derivatives_hurdle_data import EXECUTION_CHARGE_BPS

if TYPE_CHECKING:
    from .minute_logistic_mixture_tcn_model import MinuteTemporalDataset


class _ReplayTrade(Protocol):
    @property
    def trade_id(self) -> str: ...

    @property
    def candidate_id(self) -> str: ...

    @property
    def symbol(self) -> str: ...

    @property
    def symbol_index(self) -> int: ...

    @property
    def decision_index(self) -> int: ...

    @property
    def decision_time_ms(self) -> int: ...

    @property
    def exit_time_ms(self) -> int: ...

    @property
    def side(self) -> int: ...

    @property
    def horizon_minutes(self) -> int: ...

    @property
    def realized_signed_target_bps(self) -> float: ...


_TradeT = TypeVar("_TradeT", bound=_ReplayTrade)


@dataclass(frozen=True)
class _PreparedReplay(Generic[_TradeT]):
    trades: tuple[_TradeT, ...]
    admitted: tuple[tuple[_TradeT, float, int], ...]
    start_ms: int
    end_ms: int


def _prepare_fixed_replay(
    dataset: MinuteTemporalDataset,
    trades: Sequence[_TradeT],
    *,
    candidate_id: str,
    scenario: str,
    execution_charge_bps: float,
    trade_type: type[_TradeT],
    horizon_indexes: Mapping[int, int],
    step_ms: int,
    round_name: str,
) -> _PreparedReplay[_TradeT]:
    """Bind source outcomes and booking times before allocating a timeline."""
    if type(candidate_id) is not str or not candidate_id:
        raise ValueError(f"{round_name} candidate identity is invalid")
    if type(scenario) is not str or scenario not in {"base", "stress"}:
        raise ValueError(f"{round_name} replay scenario must be base or stress")
    if (
        type(execution_charge_bps) not in (int, float)
        or not 0.0 <= execution_charge_bps <= sys.float_info.max
    ):
        raise ValueError(
            f"{round_name} execution charge must be finite and nonnegative"
        )
    if scenario == "base" and abs(execution_charge_bps - EXECUTION_CHARGE_BPS) > 1e-6:
        raise RuntimeError(f"{round_name} target-to-replay identity failed")
    if not isinstance(trades, Sequence):
        raise ValueError(f"{round_name} trades must be an ordered sequence")
    trades = tuple(trades)
    evaluation_indices = np.flatnonzero(dataset.role_masks["viability"])
    if evaluation_indices.size == 0:
        raise ValueError(f"{round_name} replay has no evaluation timeline")
    start_ms = int(dataset.timestamps_ms[evaluation_indices[0]])
    free_at_ms = np.zeros(len(SYMBOLS), dtype=np.int64)
    seen_trade_ids: set[str] = set()
    admitted: list[tuple[_TradeT, float, int]] = []
    for trade in trades:
        if (
            type(trade) is not trade_type
            or type(trade.trade_id) is not str
            or not trade.trade_id
            or type(trade.candidate_id) is not str
            or type(trade.symbol) is not str
            or any(
                type(value) is not int
                for value in (
                    trade.symbol_index,
                    trade.decision_index,
                    trade.decision_time_ms,
                    trade.exit_time_ms,
                    trade.horizon_minutes,
                    trade.side,
                )
            )
            or trade.trade_id in seen_trade_ids
            or trade.candidate_id != candidate_id
            or trade.symbol_index < 0
            or trade.symbol_index >= len(SYMBOLS)
            or trade.symbol != SYMBOLS[trade.symbol_index]
            or trade.decision_index < 0
            or trade.decision_index >= dataset.timestamps
            or not dataset.role_masks["viability"][trade.decision_index]
            or trade.decision_time_ms
            != int(dataset.timestamps_ms[trade.decision_index])
            or trade.horizon_minutes not in horizon_indexes
            or trade.side not in (-1, 1)
        ):
            raise RuntimeError(f"{round_name} trade ownership contract failed")
        seen_trade_ids.add(trade.trade_id)
        source_target = float(
            dataset.signed_target_bps[
                trade.decision_index,
                trade.symbol_index,
                horizon_indexes[trade.horizon_minutes],
            ]
        )
        expected_exit = trade.decision_time_ms + (trade.horizon_minutes + 1) * MINUTE_MS
        if (
            not math.isfinite(source_target)
            or type(trade.realized_signed_target_bps) not in (int, float)
            or not -sys.float_info.max
            <= trade.realized_signed_target_bps
            <= sys.float_info.max
            or abs(source_target - trade.realized_signed_target_bps) > 1e-6
            or trade.exit_time_ms != expected_exit
            or trade.decision_time_ms < free_at_ms[trade.symbol_index]
        ):
            raise RuntimeError(f"{round_name} trade target or overlap contract failed")
        free_at_ms[trade.symbol_index] = trade.exit_time_ms
        net_bps = trade.side * source_target - execution_charge_bps
        expected_base = trade.side * source_target - EXECUTION_CHARGE_BPS
        if scenario == "base" and abs(net_bps - expected_base) > 1e-6:
            raise RuntimeError(f"{round_name} target-to-replay identity failed")
        if not math.isfinite(net_bps):
            raise RuntimeError(f"{round_name} trade net target must be finite")
        booked_time = ((expected_exit + step_ms - 1) // step_ms) * step_ms
        admitted.append((trade, net_bps, booked_time))

    latest_booked_time = max(
        (booked_time for _, _, booked_time in admitted),
        default=int(dataset.timestamps_ms[evaluation_indices[-1]]),
    )
    end_ms = max(int(dataset.timestamps_ms[evaluation_indices[-1]]), latest_booked_time)
    return _PreparedReplay(trades, tuple(admitted), start_ms, end_ms)
