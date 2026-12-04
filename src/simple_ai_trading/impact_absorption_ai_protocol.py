"""Constrained local-AI review protocol for Round 74 model decisions.

The language model is deliberately outside the execution and deterministic
risk-control boundaries. It can only preserve, reduce, or veto an already
formed ML candidate at horizons long enough to tolerate local inference.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
import re
from urllib.parse import urlparse

from .impact_absorption_event_sequence import (
    ROUND74_EVENT_FEATURE_NAMES,
    ROUND74_EVENT_FEATURE_NAMES_SHA256,
    ROUND74_EVENT_PAYOFF_QUANTILES,
    ROUND74_EVENT_PAYOFF_SIDES,
)
from .impact_absorption_event_scaling import ROUND74_EVENT_BINARY_FEATURE_COUNT


ROUND74_AI_MODEL_MANIFEST_SCHEMA_VERSION = "round-074-ai-model-manifest-v1"
ROUND74_AI_REVIEW_REQUEST_SCHEMA_VERSION = "round-074-ai-review-request-v7"
ROUND74_AI_REVIEW_DECISION_SCHEMA_VERSION = "round-074-ai-review-decision-v2"
ROUND74_AI_PROMPT_PAYLOAD_SCHEMA_VERSION = "round-074-ai-prompt-payload-v10"
ROUND74_AI_SYSTEM_PROMPT_SCHEMA_VERSION = "round-074-ai-system-prompt-v3"
ROUND74_AI_TEMPORAL_BLOCK_COUNT = 4
ROUND74_AI_TEMPORAL_BLOCK_EVENTS = 16
ROUND74_AI_TEMPORAL_FEATURE_NAMES = (
    "spread_bps",
    "l1_imbalance",
    "microprice_offset_bps",
    "l2_imbalance_5",
    "log1p_bid_depth_quote_20",
    "log1p_ask_depth_quote_20",
    "mid_log_return_bps",
    "trade_signed_quote_scaled",
    "liquidation_signed_quote_scaled",
    "mark_to_mid_bps",
    "ewm_realized_volatility_5s_bps",
    "ewm_signed_trade_pressure_per_second_5s",
    "ewm_signed_depth_pressure_per_second_5s",
    "ewm_spread_5s_bps",
)
ROUND74_AI_REVIEW_HORIZONS_SECONDS = (30, 300)
ROUND74_AI_REVIEW_MAXIMUM_VALIDITY_NS = 30_000_000_000
ROUND74_AI_REVIEW_MINIMUM_PARAMETER_COUNT = 2_000_000_000
ROUND74_AI_REVIEW_MAXIMUM_PARAMETER_COUNT = 100_000_000_000
ROUND74_AI_REVIEW_VERDICTS = (
    "allow_unchanged",
    "reduce",
    "veto",
    "abstain",
)
ROUND74_AI_REVIEW_REASON_CODES = (
    "none",
    "forecast_uncertainty",
    "regime_unpredictability",
    "adverse_selection",
    "liquidity_thin",
    "spread_wide",
    "flow_instability",
    "stale_state",
    "model_inconsistency",
)
ROUND74_AI_RUNTIME_BACKENDS = (
    "windows-ml",
    "onnxruntime-genai-directml",
    "llama.cpp-vulkan",
    "llama.cpp-hip",
    "llama.cpp-cuda",
)
ROUND74_AI_QUANTIZATION_FORMATS = (
    "int4",
    "q4_k_m",
    "q5_k_m",
    "q6_k",
    "int8",
    "fp16",
)
ROUND74_AI_MODEL_ARTIFACT_KINDS = (
    "ollama_manifest",
    "onnx_bundle",
    "gguf",
)

_SHA256 = re.compile(r"[0-9a-f]{64}")
_REVISION = re.compile(r"[0-9a-f]{40}")
_MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{2,159}")
_LICENSE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9.+-]{1,63}")
_MAXIMUM_ABSOLUTE_INPUT = 1_000_000_000.0
_AI_PROMPT_FEATURE_NAMES = tuple(
    f"asset_identity_{index - 5}" if 5 <= index <= 7 else name
    for index, name in enumerate(ROUND74_EVENT_FEATURE_NAMES)
)
_RISK_PROFILE_INSTRUCTIONS = {
    "conservative": (
        "Require the strongest agreement between forecasts and market state. "
        "Treat uncertainty, unstable flow, or deteriorating execution quality "
        "as strong reasons to reduce or veto."
    ),
    "regular": (
        "Balance opportunity retention against forecast uncertainty and "
        "execution risk. Reduce or veto when expected edge is not robust to "
        "the adverse state."
    ),
    "aggressive": (
        "Tolerate more forecast dispersion and volatility than lower-risk "
        "profiles, but reduce or veto for material adverse selection, thin "
        "liquidity, stale state, or model inconsistency."
    ),
}


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(_canonical_json(value).encode("ascii")).hexdigest()


_AI_PROMPT_FEATURE_NAMES_SHA256 = _canonical_sha256(_AI_PROMPT_FEATURE_NAMES)


def _require_sha256(value: object, label: str) -> str:
    selected = str(value)
    if _SHA256.fullmatch(selected) is None:
        raise ValueError(f"Round 74 AI {label} digest is invalid")
    return selected


def _strict_json_object(raw_text: str) -> dict[str, object]:
    def reject_duplicates(
        pairs: list[tuple[str, object]],
    ) -> dict[str, object]:
        output: dict[str, object] = {}
        for key, value in pairs:
            if key in output:
                raise ValueError("Round 74 AI decision has duplicate JSON keys")
            output[key] = value
        return output

    parsed = json.loads(raw_text, object_pairs_hook=reject_duplicates)
    if not isinstance(parsed, dict):
        raise ValueError("Round 74 AI decision root differs")
    return parsed


def _finite_tuple(
    value: Sequence[object],
    *,
    expected_length: int,
    label: str,
    nonnegative: bool = False,
    ordered: bool = False,
) -> tuple[float, ...]:
    if isinstance(value, (str, bytes)) or len(value) != expected_length:
        raise ValueError(f"Round 74 AI {label} dimensions differ")
    selected = tuple(float(item) for item in value)
    if any(
        not math.isfinite(item)
        or abs(item) > _MAXIMUM_ABSOLUTE_INPUT
        or (nonnegative and item < 0.0)
        for item in selected
    ):
        raise ValueError(f"Round 74 AI {label} values differ")
    if ordered and any(right < left for left, right in zip(selected, selected[1:])):
        raise ValueError(f"Round 74 AI {label} order differs")
    return selected


def _rounded(value: float, digits: int) -> float:
    selected = round(float(value), digits)
    return 0.0 if selected == 0.0 else selected


@dataclass(frozen=True)
class Round74AIModelManifest:
    """Pinned local model and inference-runtime identity."""

    model_id: str
    model_revision: str
    model_artifact_sha256: str
    model_artifact_kind: str
    parameter_count: int
    quantization: str
    runtime_backend: str
    runtime_version: str
    license_id: str
    model_card_url: str
    minimum_vram_bytes: int
    finance_specialized: bool
    schema_version: str = ROUND74_AI_MODEL_MANIFEST_SCHEMA_VERSION

    def validate(self) -> None:
        parsed = urlparse(self.model_card_url)
        if (
            self.schema_version != ROUND74_AI_MODEL_MANIFEST_SCHEMA_VERSION
            or _MODEL_ID.fullmatch(self.model_id) is None
            or _REVISION.fullmatch(self.model_revision) is None
            or self.model_artifact_kind not in ROUND74_AI_MODEL_ARTIFACT_KINDS
            or self.quantization not in ROUND74_AI_QUANTIZATION_FORMATS
            or self.runtime_backend not in ROUND74_AI_RUNTIME_BACKENDS
            or not self.runtime_version.strip()
            or _LICENSE_ID.fullmatch(self.license_id) is None
            or parsed.scheme != "https"
            or not parsed.netloc
            or isinstance(self.parameter_count, bool)
            or not (
                ROUND74_AI_REVIEW_MINIMUM_PARAMETER_COUNT
                <= self.parameter_count
                <= ROUND74_AI_REVIEW_MAXIMUM_PARAMETER_COUNT
            )
            or isinstance(self.minimum_vram_bytes, bool)
            or self.minimum_vram_bytes <= 0
            or not isinstance(self.finance_specialized, bool)
        ):
            raise ValueError("Round 74 AI model manifest differs")
        _require_sha256(self.model_artifact_sha256, "model artifact")

    @property
    def manifest_sha256(self) -> str:
        self.validate()
        return _canonical_sha256(self.as_dict(include_sha256=False))

    def as_dict(self, *, include_sha256: bool = True) -> dict[str, object]:
        self.validate()
        payload: dict[str, object] = {
            "schema_version": self.schema_version,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "model_artifact_sha256": self.model_artifact_sha256,
            "model_artifact_kind": self.model_artifact_kind,
            "parameter_count": self.parameter_count,
            "quantization": self.quantization,
            "runtime_backend": self.runtime_backend,
            "runtime_version": self.runtime_version,
            "license_id": self.license_id,
            "model_card_url": self.model_card_url,
            "minimum_vram_bytes": self.minimum_vram_bytes,
            "finance_specialized": self.finance_specialized,
            "remote_inference_permitted": False,
            "execution_authority": False,
            "model_size_implies_edge": False,
        }
        if include_sha256:
            payload["manifest_sha256"] = _canonical_sha256(payload)
        return payload

    @classmethod
    def from_dict(
        cls,
        value: Mapping[str, object],
    ) -> Round74AIModelManifest:
        payload = dict(value)
        claimed = str(payload.pop("manifest_sha256", ""))
        if claimed != _canonical_sha256(payload):
            raise ValueError("Round 74 AI model manifest digest differs")
        try:
            selected = cls(
                model_id=str(payload["model_id"]),
                model_revision=str(payload["model_revision"]),
                model_artifact_sha256=str(payload["model_artifact_sha256"]),
                model_artifact_kind=str(payload["model_artifact_kind"]),
                parameter_count=int(payload["parameter_count"]),
                quantization=str(payload["quantization"]),
                runtime_backend=str(payload["runtime_backend"]),
                runtime_version=str(payload["runtime_version"]),
                license_id=str(payload["license_id"]),
                model_card_url=str(payload["model_card_url"]),
                minimum_vram_bytes=int(payload["minimum_vram_bytes"]),
                finance_specialized=payload["finance_specialized"],
                schema_version=str(payload["schema_version"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Round 74 AI model manifest payload differs") from exc
        if selected.as_dict(include_sha256=False) != payload:
            raise ValueError("Round 74 AI model manifest policy differs")
        selected.validate()
        return selected


@dataclass(frozen=True)
class Round74AIReviewRequest:
    """An anonymized, causal request for veto-only local-AI review."""

    pretest_policy_sha256: str
    probability_calibration_sha256: str
    sample_sha256: str
    deterministic_risk_state_sha256: str
    risk_profile: str
    asset_slot: int
    side: str
    horizon_seconds: int
    requested_wall_ns: int
    expires_wall_ns: int
    proposed_risk_size_bps: int
    feature_last: tuple[float, ...]
    feature_mean: tuple[float, ...]
    feature_standard_deviation: tuple[float, ...]
    feature_recent_change: tuple[float, ...]
    feature_recent_block_means: tuple[tuple[float, ...], ...]
    payoff_quantiles_bps: tuple[float, ...]
    maximum_adverse_excursion_quantiles_bps: tuple[float, ...]
    positive_payoff_probability: float
    opposing_positive_payoff_probability: float
    neither_positive_payoff_probability: float
    adverse_selection_probability: float
    regime_unpredictability_probability: float
    epistemic_peer_count: int = 0
    payoff_quantile_peer_standard_deviation_rms_bps: float = 0.0
    maximum_adverse_excursion_quantile_peer_standard_deviation_rms_bps: float = (
        0.0
    )
    positive_payoff_probability_peer_standard_deviation: float = 0.0
    adverse_selection_probability_peer_standard_deviation: float = 0.0
    regime_unpredictability_probability_peer_standard_deviation: float = 0.0
    schema_version: str = ROUND74_AI_REVIEW_REQUEST_SCHEMA_VERSION

    def validate(self) -> None:
        feature_count = len(ROUND74_EVENT_FEATURE_NAMES)
        feature_last = _finite_tuple(
            self.feature_last,
            expected_length=feature_count,
            label="last features",
        )
        feature_mean = _finite_tuple(
            self.feature_mean,
            expected_length=feature_count,
            label="mean features",
        )
        feature_std = _finite_tuple(
            self.feature_standard_deviation,
            expected_length=feature_count,
            label="feature standard deviations",
            nonnegative=True,
        )
        feature_recent_change = _finite_tuple(
            self.feature_recent_change,
            expected_length=feature_count,
            label="recent feature changes",
        )
        if len(self.feature_recent_block_means) != ROUND74_AI_TEMPORAL_BLOCK_COUNT:
            raise ValueError("Round 74 AI recent block count differs")
        feature_recent_block_means = tuple(
            _finite_tuple(
                row,
                expected_length=len(ROUND74_AI_TEMPORAL_FEATURE_NAMES),
                label="recent block features",
            )
            for row in self.feature_recent_block_means
        )
        payoff = _finite_tuple(
            self.payoff_quantiles_bps,
            expected_length=len(ROUND74_EVENT_PAYOFF_QUANTILES),
            label="payoff quantiles",
            ordered=True,
        )
        adverse = _finite_tuple(
            self.maximum_adverse_excursion_quantiles_bps,
            expected_length=len(ROUND74_EVENT_PAYOFF_QUANTILES),
            label="adverse-excursion quantiles",
            nonnegative=True,
            ordered=True,
        )
        probabilities = (
            self.positive_payoff_probability,
            self.opposing_positive_payoff_probability,
            self.neither_positive_payoff_probability,
            self.adverse_selection_probability,
            self.regime_unpredictability_probability,
        )
        positive_outcome_probability_sum = (
            self.positive_payoff_probability
            + self.opposing_positive_payoff_probability
            + self.neither_positive_payoff_probability
        )
        epistemic_values = (
            self.payoff_quantile_peer_standard_deviation_rms_bps,
            self.maximum_adverse_excursion_quantile_peer_standard_deviation_rms_bps,
            self.positive_payoff_probability_peer_standard_deviation,
            self.adverse_selection_probability_peer_standard_deviation,
            self.regime_unpredictability_probability_peer_standard_deviation,
        )
        if (
            self.schema_version != ROUND74_AI_REVIEW_REQUEST_SCHEMA_VERSION
            or not isinstance(self.risk_profile, str)
            or self.risk_profile not in _RISK_PROFILE_INSTRUCTIONS
            or isinstance(self.asset_slot, bool)
            or not isinstance(self.asset_slot, int)
            or not 0 <= self.asset_slot < 3
            or self.side not in ROUND74_EVENT_PAYOFF_SIDES
            or self.horizon_seconds not in ROUND74_AI_REVIEW_HORIZONS_SECONDS
            or isinstance(self.requested_wall_ns, bool)
            or not isinstance(self.requested_wall_ns, int)
            or isinstance(self.expires_wall_ns, bool)
            or not isinstance(self.expires_wall_ns, int)
            or not (
                0
                < self.requested_wall_ns
                < self.expires_wall_ns
                <= self.requested_wall_ns + ROUND74_AI_REVIEW_MAXIMUM_VALIDITY_NS
            )
            or isinstance(self.proposed_risk_size_bps, bool)
            or not isinstance(self.proposed_risk_size_bps, int)
            or not 1 <= self.proposed_risk_size_bps <= 10_000
            or isinstance(self.epistemic_peer_count, bool)
            or not isinstance(self.epistemic_peer_count, int)
            or not (
                self.epistemic_peer_count == 0
                or 2 <= self.epistemic_peer_count <= 32
            )
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) < 0.0
                or float(value) > _MAXIMUM_ABSOLUTE_INPUT
                for value in epistemic_values
            )
            or any(float(value) > 0.5 + 1e-12 for value in epistemic_values[2:])
            or (
                self.epistemic_peer_count == 0
                and any(float(value) != 0.0 for value in epistemic_values)
            )
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or not 0.0 <= float(value) <= 1.0
                for value in probabilities
            )
            or not math.isclose(
                positive_outcome_probability_sum,
                1.0,
                rel_tol=0.0,
                abs_tol=1e-7,
            )
            or feature_last != self.feature_last
            or feature_mean != self.feature_mean
            or feature_std != self.feature_standard_deviation
            or feature_recent_change != self.feature_recent_change
            or feature_recent_block_means != self.feature_recent_block_means
            or payoff != self.payoff_quantiles_bps
            or adverse != self.maximum_adverse_excursion_quantiles_bps
        ):
            raise ValueError("Round 74 AI review request differs")
        _require_sha256(self.pretest_policy_sha256, "pretest policy")
        _require_sha256(
            self.probability_calibration_sha256,
            "probability calibration",
        )
        _require_sha256(self.sample_sha256, "sample")
        _require_sha256(
            self.deterministic_risk_state_sha256,
            "deterministic risk state",
        )

    @property
    def request_sha256(self) -> str:
        """Return the canonical SHA-256 digest of the validated request."""
        return _canonical_sha256(self.as_dict(include_sha256=False))

    def as_dict(self, *, include_sha256: bool = True) -> dict[str, object]:
        """Build the canonical request object.

        Args:
            include_sha256: Include the digest of the other fields.

        Returns:
            The request fields and optional digest.

        Raises:
            ValueError: The request fails its required contract.
        """
        self.validate()
        payload: dict[str, object] = {
            "schema_version": self.schema_version,
            "pretest_policy_sha256": self.pretest_policy_sha256,
            "probability_calibration_sha256": (self.probability_calibration_sha256),
            "sample_sha256": self.sample_sha256,
            "deterministic_risk_state_sha256": (self.deterministic_risk_state_sha256),
            "risk_profile": self.risk_profile,
            "asset_slot": self.asset_slot,
            "side": self.side,
            "horizon_seconds": self.horizon_seconds,
            "requested_wall_ns": self.requested_wall_ns,
            "expires_wall_ns": self.expires_wall_ns,
            "proposed_risk_size_bps": self.proposed_risk_size_bps,
            "feature_last": list(self.feature_last),
            "feature_mean": list(self.feature_mean),
            "feature_standard_deviation": list(self.feature_standard_deviation),
            "feature_recent_change": list(self.feature_recent_change),
            "feature_recent_block_means": [
                list(row) for row in self.feature_recent_block_means
            ],
            "payoff_quantiles_bps": list(self.payoff_quantiles_bps),
            "maximum_adverse_excursion_quantiles_bps": list(
                self.maximum_adverse_excursion_quantiles_bps
            ),
            "positive_payoff_probability": (self.positive_payoff_probability),
            "opposing_positive_payoff_probability": (
                self.opposing_positive_payoff_probability
            ),
            "neither_positive_payoff_probability": (
                self.neither_positive_payoff_probability
            ),
            "adverse_selection_probability": (self.adverse_selection_probability),
            "regime_unpredictability_probability": (
                self.regime_unpredictability_probability
            ),
            "epistemic_peer_count": self.epistemic_peer_count,
            "payoff_quantile_peer_standard_deviation_rms_bps": (
                self.payoff_quantile_peer_standard_deviation_rms_bps
            ),
            "maximum_adverse_excursion_quantile_peer_standard_deviation_rms_bps": (
                self.maximum_adverse_excursion_quantile_peer_standard_deviation_rms_bps
            ),
            "positive_payoff_probability_peer_standard_deviation": (
                self.positive_payoff_probability_peer_standard_deviation
            ),
            "adverse_selection_probability_peer_standard_deviation": (
                self.adverse_selection_probability_peer_standard_deviation
            ),
            "regime_unpredictability_probability_peer_standard_deviation": (
                self.regime_unpredictability_probability_peer_standard_deviation
            ),
            "absolute_date_exposed_to_ai": False,
            "real_symbol_exposed_to_ai": False,
            "future_outcome_exposed_to_ai": False,
        }
        if include_sha256:
            payload["request_sha256"] = _canonical_sha256(payload)
        return payload

    @classmethod
    def from_dict(
        cls,
        value: Mapping[str, object],
    ) -> Round74AIReviewRequest:
        payload = dict(value)
        claimed = str(payload.pop("request_sha256", ""))
        if claimed != _canonical_sha256(payload):
            raise ValueError("Round 74 AI review request digest differs")
        integer_fields = (
            "asset_slot",
            "horizon_seconds",
            "requested_wall_ns",
            "expires_wall_ns",
            "proposed_risk_size_bps",
            "epistemic_peer_count",
        )
        number_fields = (
            "positive_payoff_probability",
            "opposing_positive_payoff_probability",
            "neither_positive_payoff_probability",
            "adverse_selection_probability",
            "regime_unpredictability_probability",
            "payoff_quantile_peer_standard_deviation_rms_bps",
            "maximum_adverse_excursion_quantile_peer_standard_deviation_rms_bps",
            "positive_payoff_probability_peer_standard_deviation",
            "adverse_selection_probability_peer_standard_deviation",
            "regime_unpredictability_probability_peer_standard_deviation",
        )
        sequence_fields = (
            "feature_last",
            "feature_mean",
            "feature_standard_deviation",
            "feature_recent_change",
            "payoff_quantiles_bps",
            "maximum_adverse_excursion_quantiles_bps",
        )
        try:
            if any(
                isinstance(payload[name], bool)
                or not isinstance(payload[name], int)
                for name in integer_fields
            ):
                raise ValueError("Round 74 AI review request integer differs")
            if any(
                isinstance(payload[name], bool)
                or not isinstance(payload[name], (int, float))
                for name in number_fields
            ):
                raise ValueError("Round 74 AI review request number differs")
            for name in sequence_fields:
                items = payload[name]
                if not isinstance(items, list) or any(
                    isinstance(item, bool)
                    or not isinstance(item, (int, float))
                    for item in items
                ):
                    raise ValueError(
                        "Round 74 AI review request sequence differs"
                    )
            blocks = payload["feature_recent_block_means"]
            if not isinstance(blocks, list) or any(
                not isinstance(row, list)
                or any(
                    isinstance(item, bool)
                    or not isinstance(item, (int, float))
                    for item in row
                )
                for row in blocks
            ):
                raise ValueError("Round 74 AI review request blocks differ")
        except KeyError as exc:
            raise ValueError("Round 74 AI review request payload differs") from exc
        try:
            selected = cls(
                pretest_policy_sha256=str(payload["pretest_policy_sha256"]),
                probability_calibration_sha256=str(
                    payload["probability_calibration_sha256"]
                ),
                sample_sha256=str(payload["sample_sha256"]),
                deterministic_risk_state_sha256=str(
                    payload["deterministic_risk_state_sha256"]
                ),
                risk_profile=str(payload["risk_profile"]),
                asset_slot=int(payload["asset_slot"]),
                side=str(payload["side"]),
                horizon_seconds=int(payload["horizon_seconds"]),
                requested_wall_ns=int(payload["requested_wall_ns"]),
                expires_wall_ns=int(payload["expires_wall_ns"]),
                proposed_risk_size_bps=int(payload["proposed_risk_size_bps"]),
                feature_last=tuple(float(item) for item in payload["feature_last"]),
                feature_mean=tuple(float(item) for item in payload["feature_mean"]),
                feature_standard_deviation=tuple(
                    float(item) for item in payload["feature_standard_deviation"]
                ),
                feature_recent_change=tuple(
                    float(item) for item in payload["feature_recent_change"]
                ),
                feature_recent_block_means=tuple(
                    tuple(float(item) for item in row)
                    for row in payload["feature_recent_block_means"]
                ),
                payoff_quantiles_bps=tuple(
                    float(item) for item in payload["payoff_quantiles_bps"]
                ),
                maximum_adverse_excursion_quantiles_bps=tuple(
                    float(item)
                    for item in payload["maximum_adverse_excursion_quantiles_bps"]
                ),
                positive_payoff_probability=float(
                    payload["positive_payoff_probability"]
                ),
                opposing_positive_payoff_probability=float(
                    payload["opposing_positive_payoff_probability"]
                ),
                neither_positive_payoff_probability=float(
                    payload["neither_positive_payoff_probability"]
                ),
                adverse_selection_probability=float(
                    payload["adverse_selection_probability"]
                ),
                regime_unpredictability_probability=float(
                    payload["regime_unpredictability_probability"]
                ),
                epistemic_peer_count=int(payload["epistemic_peer_count"]),
                payoff_quantile_peer_standard_deviation_rms_bps=float(
                    payload[
                        "payoff_quantile_peer_standard_deviation_rms_bps"
                    ]
                ),
                maximum_adverse_excursion_quantile_peer_standard_deviation_rms_bps=float(
                    payload[
                        "maximum_adverse_excursion_quantile_peer_standard_deviation_rms_bps"
                    ]
                ),
                positive_payoff_probability_peer_standard_deviation=float(
                    payload[
                        "positive_payoff_probability_peer_standard_deviation"
                    ]
                ),
                adverse_selection_probability_peer_standard_deviation=float(
                    payload[
                        "adverse_selection_probability_peer_standard_deviation"
                    ]
                ),
                regime_unpredictability_probability_peer_standard_deviation=float(
                    payload[
                        "regime_unpredictability_probability_peer_standard_deviation"
                    ]
                ),
                schema_version=str(payload["schema_version"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Round 74 AI review request payload differs") from exc
        if selected.as_dict(include_sha256=False) != payload:
            raise ValueError("Round 74 AI review request policy differs")
        selected.validate()
        return selected

    def prompt_payload(self) -> dict[str, object]:
        """Project the validated request into the numeric model input.

        Returns:
            The existing prompt schema and anonymized numeric feature values.

        Raises:
            ValueError: The request fails its feature or evidence contract.
        """

        self.validate()
        feature_summary = {
            name: [
                _rounded(self.feature_last[index], 8),
                _rounded(self.feature_mean[index], 8),
                _rounded(self.feature_standard_deviation[index], 8),
                _rounded(self.feature_recent_change[index], 8),
            ]
            for index, name in enumerate(_AI_PROMPT_FEATURE_NAMES)
        }
        payload = {
            "schema_version": ROUND74_AI_PROMPT_PAYLOAD_SCHEMA_VERSION,
            "risk_profile": self.risk_profile,
            "asset": f"asset_{self.asset_slot}",
            "side": self.side,
            "horizon_seconds": self.horizon_seconds,
            "proposed_risk_size_bps": self.proposed_risk_size_bps,
            "feature_contract_sha256": (ROUND74_EVENT_FEATURE_NAMES_SHA256),
            "anonymized_feature_names_sha256": _AI_PROMPT_FEATURE_NAMES_SHA256,
            "binary_feature_count": ROUND74_EVENT_BINARY_FEATURE_COUNT,
            "binary_feature_source_units": "zero_or_one_indicator_before_summary",
            "binary_feature_summary_units": {
                "last": "zero_or_one_indicator",
                "mean": "fraction_of_events",
                "standard_deviation": "population_standard_deviation",
                "recent_16_minus_prior_16_mean": (
                    "signed_fraction_of_events_difference"
                ),
            },
            "continuous_feature_source_units": (
                "dimensionless_training_scaler_normalized_values"
            ),
            "continuous_feature_summary_units": (
                "dimensionless_training_scaler_normalized_statistics"
            ),
            "standardized_feature_summary": feature_summary,
            "summary_value_order": [
                "last",
                "mean",
                "standard_deviation",
                "recent_16_minus_prior_16_mean",
            ],
            "recent_causal_block_feature_names": list(
                ROUND74_AI_TEMPORAL_FEATURE_NAMES
            ),
            "recent_causal_block_events": ROUND74_AI_TEMPORAL_BLOCK_EVENTS,
            "recent_causal_block_order": "oldest_to_newest",
            "recent_causal_block_means": [
                [_rounded(value, 8) for value in row]
                for row in self.feature_recent_block_means
            ],
            "payoff_quantile_levels": list(ROUND74_EVENT_PAYOFF_QUANTILES),
            "forecast_value_units": "basis_points",
            "forecast_contract": {
                "payoff_quantity": "capital_scaled_net_payoff_bps",
                "payoff_execution_components": [
                    "latency_scenario_applied_to_entry_and_exit",
                    "executable_l2_book_walk_at_entry_and_exit",
                    "round_trip_taker_commission",
                    "symbol_specific_round_trip_residual_slippage",
                ],
                "capital_scale": (
                    "entry_quote_notional_divided_by_reference_quote_notional"
                ),
                "costs_already_deducted": True,
                "costs_must_not_be_deducted_again": True,
                "maximum_adverse_excursion_quantity": (
                    "capital_scaled_maximum_adverse_excursion_bps"
                ),
                "maximum_adverse_excursion_path_basis": (
                    "minimum_net_payoff_after_executable_entry"
                ),
            },
            "probability_contract": {
                "positive_payoff_outcome_probabilities": (
                    "calibrated_mutually_exclusive_distribution_over_proposed_"
                    "side_positive_opposing_side_positive_and_neither_positive"
                ),
                "positive_payoff_outcome_probability_sum": 1.0,
                "directional_probability_margin": (
                    "proposed_side_probability_minus_opposing_side_probability"
                ),
                "adverse_selection_probability": (
                    "calibrated_probability_latency_adjusted_midpoint_payoff_is_negative"
                ),
                "regime_unpredictability_probability": (
                    "calibrated_expected_path_unpredictability_score_not_binary_event_probability"
                ),
                "regime_unpredictability_score_bounds": {
                    "zero": "directional_path",
                    "one": "path_variation_with_little_net_directional_displacement",
                },
            },
            "payoff_quantiles_bps": [
                _rounded(value, 6) for value in self.payoff_quantiles_bps
            ],
            "maximum_adverse_excursion_quantiles_bps": [
                _rounded(value, 6)
                for value in self.maximum_adverse_excursion_quantiles_bps
            ],
            "positive_payoff_outcome_probabilities": {
                "proposed_side_positive": _rounded(
                    self.positive_payoff_probability,
                    8,
                ),
                "opposing_side_positive": _rounded(
                    self.opposing_positive_payoff_probability,
                    8,
                ),
                "neither_side_positive": _rounded(
                    self.neither_positive_payoff_probability,
                    8,
                ),
                "proposed_minus_opposing_margin": _rounded(
                    self.positive_payoff_probability
                    - self.opposing_positive_payoff_probability,
                    8,
                ),
            },
            "adverse_selection_probability": _rounded(
                self.adverse_selection_probability,
                8,
            ),
            "regime_unpredictability_probability": _rounded(
                self.regime_unpredictability_probability,
                8,
            ),
            "epistemic_disagreement_contract": {
                "available": self.epistemic_peer_count > 0,
                "peer_count": self.epistemic_peer_count,
                "values_are_cross_peer_population_standard_deviations": True,
                "quantile_vector_reduction": (
                    "root_mean_square_across_five_quantile_levels"
                ),
                "payoff_and_adverse_excursion_units": "basis_points",
                "probability_units": "absolute_probability",
                "realized_targets_used": False,
                "larger_value_means_more_model_disagreement": True,
                "zero_peers_means_diagnostics_unavailable": True,
            },
            "epistemic_peer_disagreement": {
                "payoff_quantile_standard_deviation_rms_bps": _rounded(
                    self.payoff_quantile_peer_standard_deviation_rms_bps,
                    8,
                ),
                "maximum_adverse_excursion_quantile_standard_deviation_rms_bps": (
                    _rounded(
                        self.maximum_adverse_excursion_quantile_peer_standard_deviation_rms_bps,
                        8,
                    )
                ),
                "positive_payoff_probability_standard_deviation": _rounded(
                    self.positive_payoff_probability_peer_standard_deviation,
                    8,
                ),
                "adverse_selection_probability_standard_deviation": _rounded(
                    self.adverse_selection_probability_peer_standard_deviation,
                    8,
                ),
                "regime_unpredictability_probability_standard_deviation": _rounded(
                    self.regime_unpredictability_probability_peer_standard_deviation,
                    8,
                ),
            },
        }
        payload["prompt_payload_sha256"] = _canonical_sha256(payload)
        return payload


@dataclass(frozen=True)
class Round74AIReviewDecision:
    """Strict model output with no direction, price, leverage, or order fields."""

    verdict: str
    size_multiplier_bps: int
    confidence_bps: int
    reason_codes: tuple[str, ...]
    schema_version: str = ROUND74_AI_REVIEW_DECISION_SCHEMA_VERSION

    def validate(self) -> None:
        if (
            self.schema_version != ROUND74_AI_REVIEW_DECISION_SCHEMA_VERSION
            or self.verdict not in ROUND74_AI_REVIEW_VERDICTS
            or isinstance(self.size_multiplier_bps, bool)
            or not isinstance(self.size_multiplier_bps, int)
            or not 0 <= self.size_multiplier_bps <= 10_000
            or isinstance(self.confidence_bps, bool)
            or not isinstance(self.confidence_bps, int)
            or not 0 <= self.confidence_bps <= 10_000
            or not self.reason_codes
            or tuple(sorted(set(self.reason_codes))) != self.reason_codes
            or any(
                code not in ROUND74_AI_REVIEW_REASON_CODES for code in self.reason_codes
            )
        ):
            raise ValueError("Round 74 AI review decision differs")
        if self.verdict == "allow_unchanged":
            valid = self.size_multiplier_bps == 10_000 and self.reason_codes == (
                "none",
            )
        elif self.verdict == "reduce":
            valid = (
                0 < self.size_multiplier_bps < 10_000
                and "none" not in self.reason_codes
            )
        else:
            valid = self.size_multiplier_bps == 0 and "none" not in self.reason_codes
        if not valid:
            raise ValueError("Round 74 AI verdict semantics differ")

    @property
    def decision_sha256(self) -> str:
        """Return the canonical SHA-256 digest of the validated decision."""
        return _canonical_sha256(self.as_dict(include_sha256=False))

    def as_dict(self, *, include_sha256: bool = True) -> dict[str, object]:
        """Build the canonical decision object.

        Args:
            include_sha256: Include the digest of the other fields.

        Returns:
            The validated verdict, risk limits, and optional digest.

        Raises:
            ValueError: The decision fails its required contract.
        """
        self.validate()
        payload: dict[str, object] = {
            "schema_version": self.schema_version,
            "verdict": self.verdict,
            "size_multiplier_bps": self.size_multiplier_bps,
            "confidence_bps": self.confidence_bps,
            "reason_codes": list(self.reason_codes),
            "may_increase_risk": False,
            "may_select_side": False,
            "may_set_leverage": False,
            "may_submit_or_cancel_orders": False,
        }
        if include_sha256:
            payload["decision_sha256"] = _canonical_sha256(payload)
        return payload

    @classmethod
    def from_generated_text(cls, raw_text: str) -> Round74AIReviewDecision:
        payload = _strict_json_object(raw_text)
        if set(payload) != {
            "schema_version",
            "verdict",
            "size_multiplier_bps",
            "confidence_bps",
            "reason_codes",
        }:
            raise ValueError("Round 74 AI decision fields differ")
        reasons = payload["reason_codes"]
        if (
            not isinstance(reasons, list)
            or any(not isinstance(value, str) for value in reasons)
            or len(reasons) != len(set(reasons))
        ):
            raise ValueError("Round 74 AI decision reason codes differ")
        verdict = str(payload["verdict"])
        size_multiplier_bps = payload["size_multiplier_bps"]
        if verdict == "reduce" and size_multiplier_bps == 0:
            verdict = "veto"
        selected = cls(
            verdict=verdict,
            size_multiplier_bps=size_multiplier_bps,
            confidence_bps=payload["confidence_bps"],
            reason_codes=tuple(sorted(reasons)),
            schema_version=str(payload["schema_version"]),
        )
        selected.validate()
        return selected


def build_round74_ai_review_prompt(
    request: Round74AIReviewRequest,
) -> tuple[str, str]:
    """Build the fixed risk instruction and its anonymized numeric input.

    Args:
        request: Review context with normalized features and causal evidence.

    Returns:
        The system instruction and canonical user JSON.

    Raises:
        ValueError: The request fails its feature or evidence contract.
    """
    payload = request.prompt_payload()
    system = (
        "You are a local market-risk reviewer operating under the frozen "
        f"{request.risk_profile} risk profile. "
        + _RISK_PROFILE_INSTRUCTIONS[request.risk_profile]
        + f" The first {ROUND74_EVENT_BINARY_FEATURE_COUNT} source features "
        "are zero-or-one indicators before summarization: their last values "
        "remain indicators, means are event fractions, standard deviations "
        "are population standard deviations, and recent changes are signed "
        "differences between event fractions. Remaining feature summaries are "
        "dimensionless training-scaler normalized statistics, even when a "
        "feature name describes an underlying basis-point or quantity measure. "
        "Only forecast and adverse-excursion arrays are in basis points. "
        "Payoff quantiles are calibrated forecasts of capital-scaled net "
        "payoff, not gross return. The target already incorporates the "
        "symbol-specific latency scenario, executable L2 entry and exit book "
        "walks, round-trip taker commission, and symbol-specific round-trip "
        "residual slippage, then scales position basis points by entry quote "
        "notional divided by reference quote notional. Never subtract those "
        "costs again. Adverse-excursion quantiles are calibrated forecasts of "
        "capital-scaled maximum adverse excursion from the executable entry "
        "on the same net-payoff path. regime_unpredictability_probability is "
        "a calibrated expected path-unpredictability score from zero "
        "(directional) to one (variation with little net directional "
        "displacement), not the probability of a named binary event. The "
        "positive-payoff outcome probabilities are one mutually exclusive "
        "distribution over the proposed side being profitable after costs, "
        "the opposing side being profitable after costs, and neither side "
        "being profitable after costs. Use the supplied directional margin "
        "to assess ambiguity; substantial opposing mass or a small margin "
        "may justify reducing, vetoing, or abstaining, but never permits "
        "switching to the opposing side. Epistemic peer-disagreement values "
        "are cross-peer population standard deviations; the two quantile "
        "values are root-mean-square summaries across the five quantile "
        "levels. Larger values indicate more disagreement between independently "
        "trained peers, not larger expected payoff. Zero peers means these "
        "diagnostics are unavailable and must not be invented. "
        "Recent causal blocks are ordered oldest to newest and contain no "
        "future observations. Never invent a missing premise or fill one from "
        "background knowledge. If the supplied numeric packet cannot justify "
        "a risk determination without an unstated premise, abstain with "
        "forecast_uncertainty or model_inconsistency. "
        "Assess only the "
        "causal numeric packet. You may preserve, reduce, veto, or abstain. "
        "Never infer an identity or date, choose a side, increase size, set "
        "leverage, or propose an order. Return exactly one JSON object with "
        "keys schema_version, verdict, size_multiplier_bps, confidence_bps, "
        "reason_codes. schema_version must be "
        f"{ROUND74_AI_REVIEW_DECISION_SCHEMA_VERSION}. verdict must be one of "
        "allow_unchanged, reduce, veto, abstain. allow_unchanged requires "
        'size_multiplier_bps=10000 and reason_codes=["none"]. reduce '
        "requires 1..9999 and one or more sorted reason codes other than "
        "none. veto or abstain requires 0. Semantic coupling is mandatory: "
        "if any risk reason applies, use reduce, veto, or abstain; never "
        "combine allow_unchanged with a risk reason. Valid reason codes are: "
        + ", ".join(ROUND74_AI_REVIEW_REASON_CODES)
        + ". Do not return markdown or free text."
    )
    return system, _canonical_json(payload)


def apply_round74_ai_risk_modifier(
    request: Round74AIReviewRequest,
    decision: Round74AIReviewDecision | None,
    *,
    deterministic_risk_gate_passed: bool,
    observed_wall_ns: int,
) -> int:
    """Apply only a risk reduction; any uncertainty fails closed for entries."""

    request.validate()
    if (
        not isinstance(deterministic_risk_gate_passed, bool)
        or isinstance(observed_wall_ns, bool)
        or not isinstance(observed_wall_ns, int)
        or observed_wall_ns < request.requested_wall_ns
    ):
        raise ValueError("Round 74 AI application context differs")
    if (
        not deterministic_risk_gate_passed
        or observed_wall_ns > request.expires_wall_ns
        or decision is None
    ):
        return 0
    decision.validate()
    return request.proposed_risk_size_bps * decision.size_multiplier_bps // 10_000


__all__ = [
    "ROUND74_AI_MODEL_MANIFEST_SCHEMA_VERSION",
    "ROUND74_AI_MODEL_ARTIFACT_KINDS",
    "ROUND74_AI_PROMPT_PAYLOAD_SCHEMA_VERSION",
    "ROUND74_AI_QUANTIZATION_FORMATS",
    "ROUND74_AI_REVIEW_DECISION_SCHEMA_VERSION",
    "ROUND74_AI_REVIEW_HORIZONS_SECONDS",
    "ROUND74_AI_REVIEW_MAXIMUM_PARAMETER_COUNT",
    "ROUND74_AI_REVIEW_MAXIMUM_VALIDITY_NS",
    "ROUND74_AI_REVIEW_MINIMUM_PARAMETER_COUNT",
    "ROUND74_AI_REVIEW_REASON_CODES",
    "ROUND74_AI_REVIEW_REQUEST_SCHEMA_VERSION",
    "ROUND74_AI_SYSTEM_PROMPT_SCHEMA_VERSION",
    "ROUND74_AI_REVIEW_VERDICTS",
    "ROUND74_AI_RUNTIME_BACKENDS",
    "ROUND74_AI_TEMPORAL_BLOCK_COUNT",
    "ROUND74_AI_TEMPORAL_BLOCK_EVENTS",
    "ROUND74_AI_TEMPORAL_FEATURE_NAMES",
    "Round74AIModelManifest",
    "Round74AIReviewDecision",
    "Round74AIReviewRequest",
    "apply_round74_ai_risk_modifier",
    "build_round74_ai_review_prompt",
]
