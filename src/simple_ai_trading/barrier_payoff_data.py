"""Path-bounded long/short payoff targets from verified minute futures data."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Mapping

import numpy as np

from ._payoff_spec_contract import (
    _bounded_stop_widths,
    _finite_native_number,
    _require_payoff_source_digest,
    _validate_stop_width_spec,
)
from .array_contract import _ordered_millisecond_clock as _exact_payoff_clock
from .array_contract import _symbol_major_millisecond_grid
from .array_contract import stream_array_sha256 as _stream_array_sha256
from .json_contract import canonical_json_sha256 as _canonical_sha256
from .cross_asset_cost_data import MINUTE_MS, MinuteSeries, SYMBOLS
from .derivatives_hurdle_data import (
    DerivativesHurdleDataset,
    FundingState,
)
from .funding_cash_labels import (
    FundingCashLabelSeries,
    bind_funding_cash_panel,
    outward_float32,
)

if TYPE_CHECKING:
    from .minute_logistic_mixture_tcn_model import MinuteTemporalDataset


STOP_EVENT = 0
TIMEOUT_EVENT = 1
TAKE_PROFIT_EVENT = 2
EVENT_NAMES = ("stop_loss", "timeout", "take_profit")
SIDE_NAMES = ("short", "long")
REALIZED_VOLATILITY_FEATURE = "target_realized_volatility_60m_bps"


@dataclass(frozen=True)
class BarrierSpecification:
    horizon_minutes: int
    stop_volatility_multiple: float
    take_profit_to_stop_ratio: float
    minimum_stop_bps: float
    maximum_stop_bps: float
    round_trip_execution_charge_bps: float

    def validate(self) -> None:
        """Validate the frozen barrier specification.

        Raises:
            ValueError: Horizon, volatility, cost or stop/take bounds are invalid.
        """
        _validate_stop_width_spec(
            horizon_minutes=self.horizon_minutes,
            volatility_multiple=self.stop_volatility_multiple,
            minimum_stop_bps=self.minimum_stop_bps,
            maximum_stop_bps=self.maximum_stop_bps,
            execution_charge_bps=self.round_trip_execution_charge_bps,
            label="barrier",
        )
        if (
            not _finite_native_number(self.take_profit_to_stop_ratio)
            or self.take_profit_to_stop_ratio <= 1.0
        ):
            raise ValueError("take-profit/stop ratio must be finite and exceed one")
        if (
            self.take_profit_to_stop_ratio
            > float(np.finfo(np.float32).max) / self.maximum_stop_bps
        ):
            raise ValueError(
                "barrier take-profit width must fit positive float32 storage"
            )

    def asdict(self) -> dict[str, object]:
        """Serialize the barrier specification.

        Returns:
            Native mapping of the horizon, volatility multiple, widths and costs.
        """
        return asdict(self)


@dataclass(frozen=True)
class BarrierPayoffDataset:
    timestamps_ms: np.ndarray
    stop_bps: np.ndarray
    take_profit_bps: np.ndarray
    event_code: np.ndarray
    event_minute: np.ndarray
    price_return_bps: np.ndarray
    funding_cash_flow_bps: np.ndarray
    net_payoff_bps: np.ndarray
    gap_through_slippage_bps: np.ndarray
    ambiguous_stop_first: np.ndarray
    role_masks: Mapping[str, np.ndarray]
    specification: BarrierSpecification
    dataset_sha256: str
    funding_cash_provenance: Mapping[str, object] | None = None
    funding_cash_upper_bps: np.ndarray | None = None
    funding_cash_uncertain_events: np.ndarray | None = None

    @property
    def timestamps(self) -> int:
        """Count retained decision timestamps.

        Returns:
            Number of timestamps in the source grid.
        """
        return int(self.timestamps_ms.size)

    @property
    def rows(self) -> int:
        """Count retained time-symbol observations.

        Returns:
            Timestamp count multiplied by the frozen symbol count.
        """
        return self.timestamps * len(SYMBOLS)


def _funding_in_holding_window(
    state: FundingState,
    entry_time_ms: np.ndarray,
    exit_time_ms: np.ndarray,
) -> np.ndarray:
    rates_bps = state.event_rate.astype(np.float64, copy=False) * 10_000.0
    prefix = np.concatenate(([0.0], np.cumsum(rates_bps, dtype=np.float64)))
    after_entry = np.searchsorted(state.event_time_ms, entry_time_ms, side="right")
    through_exit = np.searchsorted(state.event_time_ms, exit_time_ms, side="right")
    return prefix[through_exit] - prefix[after_entry]


def _source_role_masks(
    source: DerivativesHurdleDataset,
    *,
    horizon_minutes: int,
    timestamps: int,
) -> dict[str, np.ndarray]:
    if horizon_minutes not in source.role_masks:
        raise ValueError(f"source has no {horizon_minutes}-minute role masks")
    symbol_count = len(SYMBOLS)
    roles: dict[str, np.ndarray] = {}
    for role in ("training", "early_stop", "calibration", "viability"):
        mask = source.role_masks[horizon_minutes].get(role)
        if (
            not isinstance(mask, np.ndarray)
            or mask.shape != (symbol_count * timestamps,)
            or mask.dtype.kind != "b"
            or np.ma.is_masked(mask)
        ):
            raise ValueError(f"barrier source role evidence is invalid: {role}")
        blocks = np.asarray(mask).reshape(symbol_count, timestamps)
        if not np.all(blocks == blocks[:1]):
            raise ValueError(f"barrier source role differs across symbols: {role}")
        roles[role] = blocks[0].copy()
        if not np.any(roles[role]):
            raise ValueError(f"barrier source role is empty: {role}")
    if any(
        np.any(roles[left] & roles[right])
        for left_index, left in enumerate(roles)
        for right in tuple(roles)[left_index + 1 :]
    ):
        raise ValueError("barrier chronological roles overlap")
    return roles


def _simulate_side(
    series: MinuteSeries,
    funding: FundingState,
    decision_indices: np.ndarray,
    stop_bps: np.ndarray,
    take_profit_bps: np.ndarray,
    *,
    side: int,
    specification: BarrierSpecification,
    funding_cash: FundingCashLabelSeries | None = None,
) -> tuple[np.ndarray, ...]:
    if side not in (-1, 1):
        raise ValueError("barrier side must be -1 or 1")
    horizon = specification.horizon_minutes
    entry_indices = decision_indices + 1
    timeout_indices = entry_indices + horizon
    if np.any(timeout_indices >= series.open.size):
        raise ValueError("barrier horizon exceeds the verified minute series")
    entry = series.open[entry_indices].astype(np.float64, copy=False)
    if side == 1:
        stop_price = entry * (1.0 - stop_bps / 10_000.0)
        take_price = entry * (1.0 + take_profit_bps / 10_000.0)
    else:
        stop_price = entry * (1.0 + stop_bps / 10_000.0)
        take_price = entry * (1.0 - take_profit_bps / 10_000.0)

    event_code = np.full(entry.size, TIMEOUT_EVENT, dtype=np.int8)
    event_minute = np.full(entry.size, horizon, dtype=np.int16)
    fill_price = series.open[timeout_indices].astype(np.float64, copy=True)
    gap_slippage = np.zeros(entry.size, dtype=np.float64)
    ambiguous = np.zeros(entry.size, dtype=bool)
    unresolved = np.ones(entry.size, dtype=bool)
    for offset in range(horizon):
        if not np.any(unresolved):
            break
        bar_indices = entry_indices + offset
        bar_open = series.open[bar_indices]
        if side == 1:
            stop_hit = unresolved & (series.low[bar_indices] <= stop_price)
            take_hit = unresolved & (series.high[bar_indices] >= take_price)
        else:
            stop_hit = unresolved & (series.high[bar_indices] >= stop_price)
            take_hit = unresolved & (series.low[bar_indices] <= take_price)
        both = stop_hit & take_hit
        ambiguous |= both
        if np.any(stop_hit):
            if side == 1:
                stop_fill = np.minimum(stop_price[stop_hit], bar_open[stop_hit])
                gap_slippage[stop_hit] = np.maximum(
                    0.0,
                    10_000.0 * (stop_price[stop_hit] - stop_fill) / entry[stop_hit],
                )
            else:
                stop_fill = np.maximum(stop_price[stop_hit], bar_open[stop_hit])
                gap_slippage[stop_hit] = np.maximum(
                    0.0,
                    10_000.0 * (stop_fill - stop_price[stop_hit]) / entry[stop_hit],
                )
            fill_price[stop_hit] = stop_fill
            event_code[stop_hit] = STOP_EVENT
            event_minute[stop_hit] = offset + 1
        take_only = take_hit & ~stop_hit
        if np.any(take_only):
            fill_price[take_only] = take_price[take_only]
            event_code[take_only] = TAKE_PROFIT_EVENT
            event_minute[take_only] = offset + 1
        unresolved &= ~(stop_hit | take_only)

    entry_time = series.open_time_ms[entry_indices]
    exit_time = entry_time + event_minute.astype(np.int64) * MINUTE_MS
    if funding_cash is None:
        funding_bps = _funding_in_holding_window(funding, entry_time, exit_time)
    else:
        if funding_cash.symbol != series.symbol:
            raise ValueError("barrier funding cash symbol differs from price series")
        funding_cash.validate_rate_state(funding)
        earliest_exit = np.where(
            event_code == TIMEOUT_EVENT, exit_time, exit_time - MINUTE_MS
        )
        cash = funding_cash.holding_bounds(
            entry_time, earliest_exit, exit_time, entry, side=side
        )
        # Preserve the debit/sign convention, using this side's adverse cash bound.
        funding_bps = -side * cash.lower_bps
    if side == 1:
        price_return_bps = 10_000.0 * (fill_price / entry - 1.0)
        net_payoff_bps = (
            price_return_bps
            - specification.round_trip_execution_charge_bps
            - funding_bps
        )
    else:
        price_return_bps = 10_000.0 * (1.0 - fill_price / entry)
        net_payoff_bps = (
            price_return_bps
            - specification.round_trip_execution_charge_bps
            + funding_bps
        )
    outputs = (
        event_code,
        event_minute,
        price_return_bps,
        funding_bps,
        net_payoff_bps,
        gap_slippage,
        ambiguous,
    )
    if not all(np.isfinite(value).all() for value in outputs[2:-1]):
        raise ValueError("barrier simulation produced nonfinite values")
    if funding_cash is not None:
        return outputs + (cash.upper_bps, cash.uncertain_events)
    return outputs


def build_barrier_payoff_dataset(
    panel: Mapping[str, MinuteSeries],
    funding: Mapping[str, FundingState],
    source: DerivativesHurdleDataset,
    temporal: MinuteTemporalDataset,
    specification: BarrierSpecification,
    *,
    funding_cash: Mapping[str, FundingCashLabelSeries] | None = None,
) -> BarrierPayoffDataset:
    """Build stop, take-profit and timeout outcomes with explicit funding semantics.

    Args:
        panel: Verified one-minute price observations keyed by frozen symbol.
        funding: Matching funding-rate states by symbol.
        source: Verified derivatives hurdle source and horizon role masks.
        temporal: Aligned temporal feature and timestamp grid containing causal
            volatility.
        specification: Validated horizon, barrier width, reward-risk and execution
            cost settings.
        funding_cash: Optional complete certified funding cash series matched to the
            rate states.

    Returns:
        Source-bound barrier outcomes, event minutes, payoffs, role masks and
        optional funding uncertainty bounds.

    Raises:
        ValueError: Source alignment, specification, funding coverage or derived
            values are invalid.
    """

    specification.validate()
    if set(panel) != set(SYMBOLS) or set(funding) != set(SYMBOLS):
        raise ValueError("barrier panel or funding symbols are incomplete")
    cash_provenance = bind_funding_cash_panel(funding_cash, funding)
    if REALIZED_VOLATILITY_FEATURE not in temporal.feature_names:
        raise ValueError("barrier volatility feature is absent")
    timestamps_ms = _exact_payoff_clock(temporal.timestamps_ms, "barrier")
    timestamps = timestamps_ms.size
    _require_payoff_source_digest(temporal.dataset_sha256, "barrier")
    if source.rows != timestamps * len(SYMBOLS) or temporal.timestamps != timestamps:
        raise ValueError("barrier source and temporal row counts differ")
    predecessor_clock = _symbol_major_millisecond_grid(
        source.decision_time_ms,
        source.symbol_index,
        rows=source.rows,
        symbol_count=len(SYMBOLS),
        label="barrier predecessor",
    )
    if not np.array_equal(predecessor_clock, timestamps_ms):
        raise ValueError("barrier predecessor clock differs from the temporal grid")
    predecessor_evidence = source.source_evidence.asdict()
    _require_payoff_source_digest(
        predecessor_evidence.get("source_certificate_sha256"),
        "barrier predecessor certificate",
    )
    if (
        not isinstance(temporal.source_evidence, Mapping)
        or predecessor_evidence != temporal.source_evidence
    ):
        raise ValueError("barrier predecessor evidence differs from the temporal grid")
    role_masks = _source_role_masks(
        source,
        horizon_minutes=specification.horizon_minutes,
        timestamps=timestamps,
    )
    volatility_index = temporal.feature_names.index(REALIZED_VOLATILITY_FEATURE)
    features = temporal.features
    if not isinstance(features, np.ndarray) or features.shape != (
        timestamps,
        len(SYMBOLS),
        len(temporal.feature_names),
    ):
        raise ValueError("barrier feature dimensions are invalid")
    stop_bps = _bounded_stop_widths(
        features[..., volatility_index],
        shape=(timestamps, len(SYMBOLS)),
        horizon_minutes=specification.horizon_minutes,
        volatility_multiple=specification.stop_volatility_multiple,
        minimum_stop_bps=specification.minimum_stop_bps,
        maximum_stop_bps=specification.maximum_stop_bps,
        label="barrier",
    )
    take_profit_bps = stop_bps * specification.take_profit_to_stop_ratio
    if not np.isfinite(stop_bps).all() or not np.isfinite(take_profit_bps).all():
        raise ValueError("barrier widths are nonfinite")

    shape = (timestamps, len(SYMBOLS), len(SIDE_NAMES))
    event_code = np.empty(shape, dtype=np.int8)
    event_minute = np.empty(shape, dtype=np.int16)
    price_return_bps = np.empty(shape, dtype=np.float32)
    funding_cash_flow_bps = np.empty(shape, dtype=np.float32)
    net_payoff_bps = np.empty(shape, dtype=np.float32)
    gap_through_slippage_bps = np.empty(shape, dtype=np.float32)
    ambiguous_stop_first = np.empty(shape, dtype=bool)
    cash_upper = None if funding_cash is None else np.empty(shape, dtype=np.float32)
    cash_uncertain = None if funding_cash is None else np.empty(shape, dtype=np.int64)
    for symbol_index, symbol in enumerate(SYMBOLS):
        series = panel[symbol]
        decision_indices = np.searchsorted(series.open_time_ms, timestamps_ms)
        if np.any(decision_indices >= series.open_time_ms.size) or not np.array_equal(
            series.open_time_ms[decision_indices], timestamps_ms
        ):
            raise ValueError(f"barrier decision timestamps differ for {symbol}")
        for side_index, side in enumerate((-1, 1)):
            outputs = _simulate_side(
                series,
                funding[symbol],
                decision_indices,
                stop_bps[:, symbol_index],
                take_profit_bps[:, symbol_index],
                side=side,
                specification=specification,
                funding_cash=None if funding_cash is None else funding_cash[symbol],
            )
            event_code[:, symbol_index, side_index] = outputs[0]
            event_minute[:, symbol_index, side_index] = outputs[1]
            price_return_bps[:, symbol_index, side_index] = outputs[2]
            funding_cash_flow_bps[:, symbol_index, side_index] = outputs[3]
            net_payoff_bps[:, symbol_index, side_index] = outputs[4]
            gap_through_slippage_bps[:, symbol_index, side_index] = outputs[5]
            ambiguous_stop_first[:, symbol_index, side_index] = outputs[6]
            if funding_cash is not None:
                funding_cash_flow_bps[:, symbol_index, side_index] = (
                    -side * outward_float32(-side * outputs[3], lower=True)
                )
                net_payoff_bps[:, symbol_index, side_index] = outward_float32(
                    outputs[4], lower=True
                )
                cash_upper[:, symbol_index, side_index] = outward_float32(
                    outputs[7], lower=False
                )
                cash_uncertain[:, symbol_index, side_index] = outputs[8]

    for symbol_index in range(len(SYMBOLS)):
        for side_index in range(len(SIDE_NAMES)):
            stopped = event_code[:, symbol_index, side_index] == STOP_EVENT
            taken = event_code[:, symbol_index, side_index] == TAKE_PROFIT_EVENT
            if np.any(stopped) and not np.all(
                price_return_bps[stopped, symbol_index, side_index]
                <= -stop_bps[stopped, symbol_index] + 1e-3
            ):
                raise RuntimeError("barrier stop payoff violates its price bound")
            if np.any(taken) and not np.allclose(
                price_return_bps[taken, symbol_index, side_index],
                take_profit_bps[taken, symbol_index],
                rtol=0.0,
                atol=1e-3,
            ):
                raise RuntimeError(
                    "barrier take-profit payoff violates its price bound"
                )

    streams = {
        "stop_bps": _stream_array_sha256(stop_bps, label="barrier-stop-bps"),
        "take_profit_bps": _stream_array_sha256(
            take_profit_bps, label="barrier-take-profit-bps"
        ),
        "event_code": _stream_array_sha256(event_code, label="barrier-event-code"),
        "event_minute": _stream_array_sha256(
            event_minute, label="barrier-event-minute"
        ),
        "net_payoff_bps": _stream_array_sha256(
            net_payoff_bps, label="barrier-net-payoff-bps"
        ),
    }
    if funding_cash is not None:
        streams["funding_cash_upper_bps"] = _stream_array_sha256(
            cash_upper, label="barrier-funding-cash-upper"
        )
        streams["funding_cash_uncertain_events"] = _stream_array_sha256(
            cash_uncertain, label="barrier-funding-cash-uncertain"
        )
    identity = _canonical_sha256(
        {
            "schema": "path-bounded-barrier-payoff-dataset-v1",
            "predecessor_dataset_sha256": temporal.dataset_sha256,
            "symbols": list(SYMBOLS),
            "specification": specification.asdict(),
            "streams": streams,
            **(
                {"funding_cash": cash_provenance} if cash_provenance is not None else {}
            ),
        }
    )
    return BarrierPayoffDataset(
        timestamps_ms=timestamps_ms.copy(),
        stop_bps=stop_bps.astype(np.float32),
        take_profit_bps=take_profit_bps.astype(np.float32),
        event_code=event_code,
        event_minute=event_minute,
        price_return_bps=price_return_bps,
        funding_cash_flow_bps=funding_cash_flow_bps,
        net_payoff_bps=net_payoff_bps,
        gap_through_slippage_bps=gap_through_slippage_bps,
        ambiguous_stop_first=ambiguous_stop_first,
        role_masks=role_masks,
        specification=specification,
        dataset_sha256=identity,
        funding_cash_provenance=cash_provenance,
        funding_cash_upper_bps=cash_upper,
        funding_cash_uncertain_events=cash_uncertain,
    )


__all__ = [
    "BarrierPayoffDataset",
    "BarrierSpecification",
    "EVENT_NAMES",
    "SIDE_NAMES",
    "STOP_EVENT",
    "TAKE_PROFIT_EVENT",
    "TIMEOUT_EVENT",
    "build_barrier_payoff_dataset",
]
