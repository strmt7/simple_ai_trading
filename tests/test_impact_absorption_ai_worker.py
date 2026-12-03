from __future__ import annotations

from dataclasses import replace
import json
from multiprocessing import Pipe
import threading

import pytest

from simple_ai_trading.ai_runtime import OllamaResidencyReport
from simple_ai_trading.impact_absorption_ai_protocol import (
    ROUND74_AI_REVIEW_DECISION_SCHEMA_VERSION,
    Round74AIModelManifest,
    Round74AIReviewRequest,
    ROUND74_AI_TEMPORAL_BLOCK_COUNT,
    ROUND74_AI_TEMPORAL_FEATURE_NAMES,
)
from simple_ai_trading.impact_absorption_ai_worker import (
    ROUND74_AI_WORKER_ENDPOINT,
    ROUND74_AI_WORKER_SESSION_RESPONSE_SCHEMA_VERSION,
    Round74AIWorkerEnvelope,
    Round74AIWorkerResult,
    execute_round74_ai_worker,
    serve_round74_ai_worker_connection,
)
from simple_ai_trading.impact_absorption_event_sequence import (
    ROUND74_EVENT_FEATURE_NAMES,
)


WALL_NS = 1_800_000_000_000_000_000
MODEL_DIGEST = "d" * 64
METADATA_DIGEST = "e" * 64


def _manifest() -> Round74AIModelManifest:
    return Round74AIModelManifest(
        model_id="TheFinAI/Fino1-8B",
        model_revision="a" * 40,
        model_artifact_sha256=MODEL_DIGEST,
        model_artifact_kind="ollama_manifest",
        parameter_count=8_000_000_000,
        quantization="q6_k",
        runtime_backend="llama.cpp-vulkan",
        runtime_version="0.12.3",
        license_id="llama3.1",
        model_card_url="https://huggingface.co/TheFinAI/Fino1-8B",
        minimum_vram_bytes=8 * 1024**3,
        finance_specialized=True,
    )


def _request() -> Round74AIReviewRequest:
    count = len(ROUND74_EVENT_FEATURE_NAMES)
    return Round74AIReviewRequest(
        pretest_policy_sha256="1" * 64,
        probability_calibration_sha256="4" * 64,
        sample_sha256="2" * 64,
        deterministic_risk_state_sha256="3" * 64,
        risk_profile="conservative",
        asset_slot=0,
        side="long",
        horizon_seconds=30,
        requested_wall_ns=WALL_NS,
        expires_wall_ns=WALL_NS + 20_000_000_000,
        proposed_risk_size_bps=2_500,
        feature_last=tuple(0.0 for _ in range(count)),
        feature_mean=tuple(0.1 for _ in range(count)),
        feature_standard_deviation=tuple(0.2 for _ in range(count)),
        feature_recent_change=tuple(0.0 for _ in range(count)),
        feature_recent_block_means=tuple(
            tuple(0.0 for _ in ROUND74_AI_TEMPORAL_FEATURE_NAMES)
            for _ in range(ROUND74_AI_TEMPORAL_BLOCK_COUNT)
        ),
        payoff_quantiles_bps=(-5.0, -1.0, 2.0, 4.0, 7.0),
        maximum_adverse_excursion_quantiles_bps=(
            1.0,
            2.0,
            3.0,
            5.0,
            8.0,
        ),
        positive_payoff_probability=0.61,
        opposing_positive_payoff_probability=0.19,
        neither_positive_payoff_probability=0.20,
        adverse_selection_probability=0.27,
        regime_unpredictability_probability=0.18,
    )


def _envelope() -> Round74AIWorkerEnvelope:
    return Round74AIWorkerEnvelope(
        model_name="fino1:8b",
        endpoint=ROUND74_AI_WORKER_ENDPOINT,
        timeout_seconds=10.0,
        model_manifest=_manifest(),
        review_request=_request(),
    )


def _response() -> dict[str, object]:
    content = json.dumps(
        {
            "schema_version": ROUND74_AI_REVIEW_DECISION_SCHEMA_VERSION,
            "verdict": "reduce",
            "size_multiplier_bps": 5_000,
            "confidence_bps": 7_500,
            "reason_codes": ["forecast_uncertainty"],
        }
    )
    return {
        "model": "fino1:8b",
        "done": True,
        "done_reason": "stop",
        "message": {"role": "assistant", "content": content},
        "prompt_eval_count": 200,
        "eval_count": 40,
        "total_duration": 1_000,
        "load_duration": 100,
        "prompt_eval_duration": 300,
        "eval_duration": 600,
    }


def _residency(
    _endpoint: str,
    model: str,
    _timeout: float,
    expected_digest: str,
) -> OllamaResidencyReport:
    assert expected_digest == MODEL_DIGEST
    return OllamaResidencyReport(
        requested_model=model,
        status="gpu_resident",
        loaded_model=model,
        digest=MODEL_DIGEST,
        size_bytes=1_000,
        size_vram_bytes=1_000,
        vram_to_model_ratio=1.0,
    )


def _execute_for_session(
    envelope: Round74AIWorkerEnvelope,
) -> Round74AIWorkerResult:
    return execute_round74_ai_worker(
        envelope,
        post_json=lambda *_: _response(),
        provenance_resolver=lambda *_: (MODEL_DIGEST, METADATA_DIGEST),
        residency_inspector=_residency,
    )


def test_worker_session_reuses_one_process_and_binds_model_identity() -> None:
    parent, child = Pipe(duplex=True)
    completed: list[int] = []

    def serve() -> None:
        completed.append(
            serve_round74_ai_worker_connection(
                child,
                worker_executor=_execute_for_session,
            )
        )

    thread = threading.Thread(target=serve)
    thread.start()
    first = _envelope()
    second = replace(
        first,
        review_request=replace(
            first.review_request,
            sample_sha256="5" * 64,
        ),
    )
    for envelope in (first, second):
        parent.send_bytes(
            json.dumps(
                envelope.as_dict(),
                allow_nan=False,
                ensure_ascii=True,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("ascii")
        )
        response = json.loads(parent.recv_bytes().decode("ascii"))
        assert response["schema_version"] == (
            ROUND74_AI_WORKER_SESSION_RESPONSE_SCHEMA_VERSION
        )
        assert response["status"] == "ok"
        assert response["error_class"] is None
        result = Round74AIWorkerResult.from_dict(response["result"])
        assert result.request_sha256 == envelope.review_request.request_sha256
    parent.send_bytes(b"")
    thread.join(timeout=2.0)
    parent.close()

    assert not thread.is_alive()
    assert completed == [0]


def test_worker_session_rejects_model_identity_drift_and_terminates() -> None:
    parent, child = Pipe(duplex=True)
    completed: list[int] = []

    def serve() -> None:
        completed.append(
            serve_round74_ai_worker_connection(
                child,
                worker_executor=_execute_for_session,
            )
        )

    thread = threading.Thread(target=serve)
    thread.start()
    first = _envelope()
    for envelope in (first, replace(first, model_name="qwen3:8b")):
        parent.send_bytes(
            json.dumps(
                envelope.as_dict(),
                allow_nan=False,
                ensure_ascii=True,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("ascii")
        )
        response = json.loads(parent.recv_bytes().decode("ascii"))
    thread.join(timeout=2.0)
    parent.close()

    assert response["status"] == "error"
    assert response["result"] is None
    assert response["error_class"] == "ValueError"
    assert not thread.is_alive()
    assert completed == [2]


@pytest.mark.parametrize("suffix", ["", "/"], ids=["canonical", "trailing-slash"])
def test_worker_accepts_only_pinned_fully_gpu_resident_result(suffix) -> None:
    posted: list[tuple[str, dict[str, object]]] = []

    def post(
        url: str,
        payload: dict[str, object],
        _timeout: float,
    ) -> object:
        posted.append((url, payload))
        return _response()

    result = execute_round74_ai_worker(
        replace(_envelope(), endpoint=f"{ROUND74_AI_WORKER_ENDPOINT}{suffix}"),
        post_json=post,
        provenance_resolver=lambda *_: (
            MODEL_DIGEST,
            METADATA_DIGEST,
        ),
        residency_inspector=_residency,
    )
    restored = Round74AIWorkerResult.from_dict(result.as_dict())

    assert restored == result
    assert result.decision.verdict == "reduce"
    assert result.residency.fully_gpu_resident
    assert posted[0][0] == f"{ROUND74_AI_WORKER_ENDPOINT}/api/chat"
    request = posted[0][1]
    assert request["stream"] is False
    assert request["think"] is False
    assert request["options"]["num_ctx"] == 4096
    assert request["format"]["additionalProperties"] is False
    assert request["messages"][0]["role"] == "system"
    assert request["messages"][1]["role"] == "user"


@pytest.mark.parametrize(
    ("prompt_count", "output_count", "allowed"),
    [
        (3840, 256, True),
        (3841, 256, False),
        (200, 257, False),
        (0, 40, False),
        (200, 0, False),
        (None, 40, False),
        (200, None, False),
    ],
)
def test_worker_admits_only_complete_token_usage(
    prompt_count, output_count, allowed
) -> None:
    response = _response()
    for key, count in (
        ("prompt_eval_count", prompt_count),
        ("eval_count", output_count),
    ):
        if count is None:
            response.pop(key)
        else:
            response[key] = count
    residency_checks = []

    def inspect(*args):
        residency_checks.append(args)
        return _residency(*args)

    def execute():
        return execute_round74_ai_worker(
            _envelope(),
            post_json=lambda *_: response,
            provenance_resolver=lambda *_: (MODEL_DIGEST, METADATA_DIGEST),
            residency_inspector=inspect,
        )

    if allowed:
        result = execute()
        assert (result.prompt_eval_count, result.eval_count) == (3840, 256)
        assert len(residency_checks) == 1
    else:
        with pytest.raises(ValueError, match="token usage is outside"):
            execute()
        assert residency_checks == []


@pytest.mark.parametrize("generation_is_late", [False, True])
def test_worker_provider_phases_share_one_operation_window(generation_is_late):
    clock = [0.0]
    budgets = []
    envelope = replace(_envelope(), timeout_seconds=5.0)

    def provenance(_endpoint, _model, timeout):
        budgets.append(timeout)
        clock[0] = 2.0
        return MODEL_DIGEST, METADATA_DIGEST

    def post(_endpoint, _payload, timeout):
        budgets.append(timeout)
        clock[0] = 5.0 if generation_is_late else 4.5
        return _response()

    def inspect(endpoint, model, timeout, digest):
        budgets.append(timeout)
        clock[0] += 0.25
        return _residency(endpoint, model, timeout, digest)

    def execute():
        return execute_round74_ai_worker(
            envelope,
            post_json=post,
            provenance_resolver=provenance,
            residency_inspector=inspect,
            monotonic=lambda: clock[0],
        )

    if generation_is_late:
        with pytest.raises(TimeoutError, match="declared model review timed out"):
            execute()
        assert budgets == [5.0, 3.0]
    else:
        assert execute().decision.verdict == "reduce"
        assert budgets == [5.0, 3.0, 0.5]


@pytest.mark.parametrize("inventory_is_late", [False, True])
def test_ollama_provenance_shares_budget_between_inventory_and_metadata(
    monkeypatch, inventory_is_late
):
    from simple_ai_trading import impact_absorption_ai_worker as worker

    clock = [0.0]
    requests_seen = []
    model_name = _envelope().model_name
    metadata = {
        "model_info": {"general.parameter_count": 2_000_000_000},
        "details": {"parameter_size": "2B"},
    }

    def send(url, timeout, payload=None):
        requests_seen.append(
            (url.removeprefix(worker.ROUND74_AI_WORKER_ENDPOINT), timeout)
        )
        if payload is None:
            clock[0] = 1.0 if inventory_is_late else 0.75
            return {"models": [{"name": model_name, "digest": MODEL_DIGEST}]}
        assert payload == {"model": model_name, "verbose": False}
        return metadata

    monkeypatch.setattr(worker, "_provider_json", send)

    def resolve():
        return worker._real_provenance(
            worker.ROUND74_AI_WORKER_ENDPOINT,
            model_name,
            1.0,
            monotonic=lambda: clock[0],
        )

    if inventory_is_late:
        with pytest.raises(TimeoutError, match="declared model provenance timed out"):
            resolve()
        assert requests_seen == [("/api/tags", 1.0)]
    else:
        assert resolve() == (MODEL_DIGEST, worker._canonical_sha256(metadata))
        assert requests_seen == [("/api/tags", 1.0), ("/api/show", 0.25)]


def test_worker_rejects_artifact_drift_before_generation() -> None:
    generation_called = False

    def post(*_args: object) -> object:
        nonlocal generation_called
        generation_called = True
        return _response()

    with pytest.raises(ValueError, match="model artifact differs"):
        execute_round74_ai_worker(
            _envelope(),
            post_json=post,
            provenance_resolver=lambda *_: (
                "f" * 64,
                METADATA_DIGEST,
            ),
            residency_inspector=_residency,
        )

    assert generation_called is False


def test_worker_rejects_partial_or_cpu_residency() -> None:
    def cpu_residency(
        _endpoint: str,
        model: str,
        _timeout: float,
        _digest: str,
    ) -> OllamaResidencyReport:
        return OllamaResidencyReport(
            requested_model=model,
            status="cpu_only",
            loaded_model=model,
            digest=MODEL_DIGEST,
            size_bytes=1_000,
            size_vram_bytes=0,
            vram_to_model_ratio=0.0,
        )

    with pytest.raises(ValueError, match="full GPU"):
        execute_round74_ai_worker(
            _envelope(),
            post_json=lambda *_: _response(),
            provenance_resolver=lambda *_: (
                MODEL_DIGEST,
                METADATA_DIGEST,
            ),
            residency_inspector=cpu_residency,
        )


@pytest.mark.parametrize(
    "changed",
    [
        {"endpoint": "http://localhost:11434"},
        {"endpoint": "https://example.invalid"},
        {"timeout_seconds": 25.1},
        {"model_name": "fino1:8b bad"},
    ],
)
def test_worker_envelope_rejects_boundary_drift(
    changed: dict[str, object],
) -> None:
    with pytest.raises(ValueError, match="Round 74 AI worker"):
        replace(_envelope(), **changed).validate()


def test_worker_rejects_incomplete_or_wrong_model_response() -> None:
    response = _response()
    response["done_reason"] = "length"
    with pytest.raises(ValueError, match="incomplete"):
        execute_round74_ai_worker(
            _envelope(),
            post_json=lambda *_: response,
            provenance_resolver=lambda *_: (
                MODEL_DIGEST,
                METADATA_DIGEST,
            ),
            residency_inspector=_residency,
        )

    response = _response()
    response["model"] = "qwen3:8b"
    with pytest.raises(ValueError, match="model identity"):
        execute_round74_ai_worker(
            _envelope(),
            post_json=lambda *_: response,
            provenance_resolver=lambda *_: (
                MODEL_DIGEST,
                METADATA_DIGEST,
            ),
            residency_inspector=_residency,
        )


@pytest.mark.parametrize(
    "timeout", [True, "2", 10**400], ids=["boolean", "text", "outside-float-range"]
)
def test_worker_rejects_noncanonical_timeout_before_provider_access(timeout):
    envelope = replace(_envelope(), timeout_seconds=timeout)

    with pytest.raises(ValueError, match="worker timeout differs"):
        execute_round74_ai_worker(
            envelope,
            provenance_resolver=lambda *_args: pytest.fail("provider reached"),
        )


def test_worker_preserves_an_integer_timeout_in_the_envelope_digest():
    envelope = replace(_envelope(), timeout_seconds=2)

    restored = Round74AIWorkerEnvelope.from_dict(envelope.as_dict())

    assert restored.envelope_sha256 == envelope.envelope_sha256


@pytest.mark.parametrize("role", ["parent", "worker", "provenance", "residency"])
@pytest.mark.parametrize("response", ["complete", "redirect", "truncated"])
def test_round74_provider_admits_only_the_direct_local_response(
    monkeypatch, role, response
):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread

    from simple_ai_trading import impact_absorption_ai_runtime as runtime
    from simple_ai_trading import impact_absorption_ai_worker as worker

    requests_seen = []
    model_name = _envelope().model_name
    metadata = {
        "model_info": {"general.parameter_count": 2_000_000_000},
        "details": {"parameter_size": "2B"},
    }
    replies = {
        "/api/chat": {"done": True},
        "/api/ps": {"models": []},
        "/api/tags": {"models": [{"name": model_name, "digest": MODEL_DIGEST}]},
        "/api/show": metadata,
        "/different-route": {"done": True},
    }

    class LocalProvider(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.reply()

        def do_GET(self):
            self.reply()

        def reply(self):
            requests_seen.append((self.command, self.path))
            self.send_response(302 if response == "redirect" else 200)
            if response == "redirect":
                self.send_header("Location", "/different-route")
                content = b""
            else:
                content = json.dumps(replies[self.path]).encode("utf-8")
            announced_length = len(content) + int(response == "truncated")
            self.send_header("Content-Length", str(announced_length))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), LocalProvider) as server:
        server_thread = Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}
        )
        server_thread.start()
        origin = f"http://127.0.0.1:{server.server_port}"
        monkeypatch.setattr(runtime, "ROUND74_AI_WORKER_ENDPOINT", origin)
        monkeypatch.setattr(worker, "ROUND74_AI_WORKER_ENDPOINT", origin)
        monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
        monkeypatch.setenv("no_proxy", "")
        if role == "provenance":

            def call():
                return worker._real_provenance(origin, model_name, 1.0)

            expected_result = (MODEL_DIGEST, worker._canonical_sha256(metadata))
            expected_requests = [("GET", "/api/tags"), ("POST", "/api/show")]
        elif role == "residency":

            def call():
                return worker._real_residency(
                    origin, model_name, 1.0, MODEL_DIGEST
                ).status

            expected_result = "unloaded"
            expected_requests = [("GET", "/api/ps")]
        else:
            post = (
                runtime._post_provider_json if role == "parent" else worker._post_json
            )

            def call():
                return post(origin + "/api/chat", {"model": model_name}, 1.0)

            expected_result = {"done": True}
            expected_requests = [("POST", "/api/chat")]
        try:
            if response == "complete":
                assert call() == expected_result
            else:
                error = (
                    "provider request failed"
                    if response == "redirect"
                    else "provider response is incomplete"
                )
                with pytest.raises(ValueError, match=error):
                    call()
                expected_requests = expected_requests[:1]
            assert requests_seen == expected_requests
        finally:
            server.shutdown()
            server_thread.join()


@pytest.mark.parametrize(
    ("response_bytes", "maximum_bytes", "error"),
    [
        (b'{"done":true}', 8, "response is too large"),
        (b'{"broken":', 64, "response is invalid"),
    ],
    ids=["oversized", "invalid-json"],
)
def test_round74_provider_validates_complete_body(
    monkeypatch, response_bytes, maximum_bytes, error
):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from simple_ai_trading import impact_absorption_ai_worker as worker

    response = SimpleNamespace(
        status=200, length=0, read=lambda limit: response_bytes[:limit]
    )
    connection = SimpleNamespace(
        request=lambda *_args: None,
        getresponse=lambda: nullcontext(response),
        close=lambda: None,
    )
    monkeypatch.setattr(worker, "HTTPConnection", lambda *_args, **_kwargs: connection)
    monkeypatch.setattr(
        worker, "ROUND74_AI_WORKER_MAXIMUM_RESPONSE_BYTES", maximum_bytes
    )

    with pytest.raises(ValueError, match=error):
        worker._post_json(worker.ROUND74_AI_WORKER_ENDPOINT + "/api/chat", {}, 1.0)


def test_round74_provider_rejects_an_unknown_route_and_unavailable_connection(
    monkeypatch,
):
    from simple_ai_trading import impact_absorption_ai_worker as worker

    def connection_unavailable(*_args, **_kwargs):
        raise ConnectionRefusedError("synthetic connection failure")

    monkeypatch.setattr(worker, "HTTPConnection", connection_unavailable)
    with pytest.raises(ValueError, match="provider route differs"):
        worker._provider_json(
            worker.ROUND74_AI_WORKER_ENDPOINT + "/different-route", 1.0
        )
    with pytest.raises(ValueError, match="provider request failed"):
        worker._provider_json(worker.ROUND74_AI_WORKER_ENDPOINT + "/api/tags", 1.0)
